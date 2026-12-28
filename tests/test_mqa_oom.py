# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import unittest
from contextlib import nullcontext
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from weakref import ref


DSA = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/attention/current_dsa"
PLANNER = NS(**run_path(str(DSA / "mqa_request_split.py")))


def indexer_method(name, **namespace):
    path = DSA / "indexer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer"
    )
    method = next(n for n in owner.body if getattr(n, "name", "") == name)
    limit = next(n for n in tree.body if getattr(n, "name", "") == "_limit_hcu_mqa_budget")
    exec(compile(ast.Module([limit, method], []), str(path), "exec"), namespace)
    return namespace[method.name]


class MQABudgetTests(unittest.TestCase):
    def test_budget_and_cache(self):
        gib = 1024**3
        for total, free, initial, expected in [
            (64, 12, 2, 0.5),
            (96, 7, 2, 0.5),
            (96, 8, 2, 2),
            (144, 56, 2, 2),
            (64, 6, 0.25, 0.25),
        ]:
            with self.subTest(total=total, free=free, initial=initial):
                owner = NS(_mqa_logits_budget_bytes={})
                measure = Mock(return_value=int(initial * gib))
                info = Mock(return_value=(free * gib, total * gib))
                budget = indexer_method(
                    "_get_mqa_logits_budget_bytes",
                    get_is_capture_mode=lambda: False,
                    mqa_logits_budget_bytes=measure,
                    torch=NS(cuda=NS(mem_get_info=info)),
                    _is_hcu=True,
                    logger=Mock(),
                )
                self.assertEqual(budget(owner, 3), int(expected * gib))
                self.assertEqual(budget(owner, 3), int(expected * gib))
                measure.assert_called_once()
                info.assert_called_once_with(3)

    def test_capture_does_not_measure_or_cache(self):
        owner = NS(_mqa_logits_budget_bytes={})
        budget = indexer_method(
            "_get_mqa_logits_budget_bytes",
            get_is_capture_mode=lambda: True,
            mqa_logits_static_budget_bytes=lambda device_index: 1234,
        )
        self.assertEqual(budget(owner, 0), 1234)
        self.assertFalse(owner._mqa_logits_budget_bytes)

    def test_manual_budget_cannot_undo_oom_backoff(self):
        gib = 1024**3
        owner = NS(
            _mqa_logits_budget_bytes={0: gib // 4},
            _MQA_LOGITS_STATIC_SKIP_ELEMS=8_000_000,
            _MQA_LOGITS_TOTAL_MEM_FRACTION=0.3,
        )
        decision = indexer_method(
            "_legacy_mqa_logits_chunk_decision",
            envs=NS(SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=NS(get=lambda: 1)),
            get_is_capture_mode=lambda: False,
            torch=NS(cuda=NS(is_current_stream_capturing=lambda: False)),
            mqa_logits_free_mem_bytes=lambda device, **k: (
                12 * gib, (96 if device == 2 else 64) * gib
            ),
            MQA_LOGITS_BYTES_PER_ELEM=4,
            _is_hcu=True,
        )
        self.assertEqual(decision(owner, 4096, 32768, 0), (True, gib // 4))
        self.assertEqual(decision(owner, 8192, 32768, 1), (True, gib // 2))
        self.assertEqual(decision(owner, 8192, 32768, 2), (False, gib))


class OutOfMemoryError(RuntimeError):
    pass


class Scalar(int):
    def item(self):
        return int(self)


class Rows(list):
    device = NS(index=0)

    def __init__(self, values, dtype=None, tail=()):
        super().__init__(values)
        self.dtype = dtype
        self.shape = (len(self), *tail)

    def __getitem__(self, index):
        value = super().__getitem__(index)
        if isinstance(index, slice):
            return Rows(value, self.dtype, self.shape[1:])
        return value

    def __sub__(self, offset):
        return Rows(value - offset for value in self)

    def squeeze(self, dim):
        return Rows(self, self.dtype, self.shape[1:-1])

    def view(self, dtype):
        return Rows(self, dtype, self.shape[1:])

    to = view

    def data_ptr(self):
        return 0


class MQAOutOfMemoryTests(unittest.TestCase):
    def setUp(self):
        self.attempts = []
        self.completed = []
        self.output = [-1] * 9
        self.empty_cache = Mock()
        self.previous_logits = None

    def run_ragged(
        self, failures, *, grouped=False, chunked=True, int8_cache=False, capture=None,
        cached=None,
    ):
        batch = NS(extend_seq_lens_cpu=[4, 4], seq_lens_cpu=[Scalar(5), Scalar(7)])
        dtype = "bf16" if int8_cache else "fp8"
        offsets = Rows([0] * 4 + [5] * 4)
        lengths = Rows([2, 3, 4, 5, 4, 5, 6, 7])
        ends = Rows([2, 3, 4, 5, 9, 10, 11, 12])
        keys = Rows(range(12), dtype, (1, 1))
        scales = Rows(range(100, 112), tail=(1,))
        pool = NS(
            index_page_size=64,
            index_k_cache_mode="int8" if int8_cache else "fp8",
            get_index_k_scale_buffer=lambda *args: (keys, scales),
            dequantize_index_k_int8_paged=Mock(),
            get_index_k_continuous=lambda layer, n, start: keys[start : start + n],
        )

        def kernel(q, kv, weights, ks, ke, *, kv_scale, clean_logit):
            if self.previous_logits is not None:
                self.assertIsNone(self.previous_logits(), "previous logits still live")
            start, stop = q[0], q[-1] + 1
            self.attempts.append((start, stop))
            self.assertEqual(q, list(range(start, stop)))
            self.assertEqual(weights, [row + 20 for row in q])
            self.assertEqual(weights.dtype, "fp32")
            self.assertEqual(kv.dtype, dtype)
            lo, hi = 0, 12
            if grouped:
                lo, hi = (0, 5) if start < 4 else (5, 12)
            self.assertEqual(kv, keys[lo:hi])
            self.assertEqual(kv_scale, None if int8_cache else scales[lo:hi])
            self.assertEqual(ks, [offsets[row] - lo for row in q])
            self.assertEqual(ke, [ends[row] - lo for row in q])
            self.assertEqual(clean_logit, not grouped)
            if len(self.attempts) in failures:
                raise failures[len(self.attempts)]
            logits = Rows(q, "fp32", (len(kv),))
            logits.starts = ks
            self.previous_logits = ref(logits)
            return logits

        def transform(
            logits,
            topk,
            *,
            ks,
            ke_offset=lengths,
            topk_indices_offset_override=offsets,
            **kwargs,
        ):
            rows = logits
            self.assertEqual(ks, logits.starts)
            self.assertEqual(ke_offset, [lengths[row] for row in rows])
            self.assertEqual(
                topk_indices_offset_override, [offsets[row] for row in rows]
            )
            self.completed.extend(rows)
            return [
                base + length - 1
                for base, length in zip(topk_indices_offset_override, ke_offset)
            ]

        metadata = NS(
            get_page_table_64=lambda: [0, 5],
            get_indexer_kvcache_range=lambda: (offsets, ends),
            get_indexer_seq_len_cpu=lambda: batch.seq_lens_cpu,
            get_indexer_seq_len=lambda: batch.seq_lens_cpu,
            get_seqlens_expanded=lambda: lengths,
            get_token_to_batch_idx=lambda: None,
            topk_transform_method="ragged",
            topk_backend=NS(
                is_sgl_kernel=lambda: True, should_use_topk_v2=lambda: False
            ),
            force_unfused_topk=False,
            attn_metadata=NS(topk_indices_offset=offsets),
            mqa_request_slices=PLANNER.plan_mqa_request_slices(
                batch.extend_seq_lens_cpu, batch.seq_lens_cpu, 0
            ),
            topk_transform=transform,
        )
        budget = 4 * len(keys) * 4 if chunked else 0
        owner = NS(
            index_topk=1,
            _get_index_k_read_page_table=lambda pool, layer, table: table,
            _use_hcu_bf16_indexer_compute=lambda pool: int8_cache,
            _use_hcu_int8_index_cache=lambda pool: int8_cache,
            _legacy_mqa_logits_chunk_decision=lambda *args: (
                (chunked, budget) if cached is None else None
            ),
            _mqa_logits_budget_bytes={} if cached is None else {0: cached},
            hcu_glm_dsa_bf16_head_gates=True,
            num_init_tokens=0,
            num_local_tokens=0,
            _with_real_sm_count=nullcontext,
            _mask_init_and_local_tokens=lambda *args: None,
        )
        torch = NS(
            OutOfMemoryError=OutOfMemoryError,
            cuda=NS(
                is_current_stream_capturing=lambda: capture == "stream",
                empty_cache=self.empty_cache,
            ),
            float8_e4m3fn="fp8",
            float32="fp32",
            bfloat16="bf16",
            sum=lambda values: Scalar(sum(values)),
            max=max,
            cat=lambda values, dim: Rows(sum(values, []), "bf16", (1, 1)),
        )
        method = indexer_method(
            "_get_topk_ragged",
            TYPE_CHECKING=False,
            _is_hcu=True,
            _is_hip=False,
            _is_xpu=False,
            _is_fp8_fnuz=False,
            _HCU_MQA_REQUEST_SPLIT_LOGGED=False,
            logger=Mock(),
            torch=torch,
            get_token_to_kv_pool=lambda: pool,
            effective_forward_mode=lambda batch: NS(
                is_extend_without_speculative=lambda: True
            ),
            get_is_capture_mode=lambda: capture == "mode",
            envs=NS(
                SGLANG_DSA_MQA_SPLIT_BY_SEQ=NS(get=lambda: grouped),
                SGLANG_DSA_FUSE_TOPK=NS(get=lambda: True),
            ),
            IndexKCacheMode=NS(FP8_SCALED="fp8"),
            TopkTransformMethod=NS(RAGGED="ragged"),
            MQA_LOGITS_BYTES_PER_ELEM=4,
            iter_mqa_chunks=PLANNER.iter_mqa_chunks,
            mqa_logits_should_chunk=lambda **kwargs: (False, 0),
            _hcu_mqa_logits=kernel,
        )
        q = Rows(range(9), dtype, (1, 1))
        weights = Rows(range(20, 29), "bf16" if int8_cache else "fp32", (1, 1))
        result = method(owner, False, batch, 0, q, weights, metadata, self.output)
        self.assertIs(result, self.output)
        self.assertEqual(result, [1, 2, 3, 4, 8, 9, 10, 11, -1])
        self.assertEqual(self.completed, list(range(8)))

    def test_oom_retries_only_remaining_rows(self):
        self.run_ragged({2: OutOfMemoryError()})
        self.assertEqual(self.attempts, [(0, 4), (4, 8), (4, 6), (6, 8)])

    def test_small_matrix_respects_cached_backoff_without_measuring(self):
        self.run_ragged({}, cached=2 * 12 * 4)
        self.assertEqual(self.attempts, [(0, 2), (2, 4), (4, 6), (6, 8)])

    def test_oom_in_second_group_keeps_local_keys_and_global_offsets(self):
        self.run_ragged({2: OutOfMemoryError()}, grouped=True, chunked=False)
        self.assertEqual(self.attempts, [(0, 4), (4, 8), (4, 6), (6, 8)])

    def test_first_group_oom_replans_wider_following_group(self):
        self.run_ragged({1: OutOfMemoryError()}, grouped=True, chunked=False)
        self.assertEqual(
            self.attempts,
            [(0, 4), (0, 2), (2, 4), (4, 5), (5, 6), (6, 7), (7, 8)],
        )
        self.empty_cache.assert_called_once_with()

    def test_oom_preserves_bf16_keys_and_fp32_gates_for_int8_cache(self):
        self.run_ragged(
            {2: OutOfMemoryError()}, grouped=True, chunked=False, int8_cache=True
        )
        self.assertEqual(self.attempts, [(0, 4), (4, 8), (4, 6), (6, 8)])

    def test_full_matrix_oom_falls_back_to_smaller_chunks(self):
        self.run_ragged({1: OutOfMemoryError()}, chunked=False)
        self.assertEqual(self.attempts, [(0, 8), (0, 4), (4, 8)])

    def test_full_matrix_success_keeps_single_launch(self):
        self.run_ragged({}, chunked=False)
        self.assertEqual(self.attempts, [(0, 8)])

    def test_one_row_oom_propagates(self):
        final = OutOfMemoryError("one row")
        with self.assertRaises(OutOfMemoryError) as error:
            self.run_ragged({1: OutOfMemoryError(), 2: OutOfMemoryError(), 3: final})
        self.assertIs(error.exception, final)
        self.assertEqual(self.attempts, [(0, 4), (0, 2), (0, 1)])

    def test_other_runtime_error_propagates_without_retry(self):
        failure = RuntimeError("kernel failed")
        with self.assertRaises(RuntimeError) as error:
            self.run_ragged({1: failure})
        self.assertIs(error.exception, failure)
        self.assertEqual(self.attempts, [(0, 4)])
        self.empty_cache.assert_not_called()

    def test_capture_oom_propagates_without_retry_or_cache_release(self):
        for capture in ("mode", "stream"):
            with self.subTest(capture=capture):
                self.attempts.clear()
                failure = OutOfMemoryError()
                with self.assertRaises(OutOfMemoryError) as error:
                    self.run_ragged({1: failure}, capture=capture)
                self.assertIs(error.exception, failure)
                self.assertEqual(self.attempts, [(0, 4)])
                self.empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
