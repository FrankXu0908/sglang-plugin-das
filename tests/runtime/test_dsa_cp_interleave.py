# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU execution of the interleave boundary with the SGLang 1.0.0 sources on PYTHONPATH."""

import ast
import dataclasses
import os
import sys
import unittest
from contextlib import nullcontext
from importlib.util import find_spec
from itertools import accumulate
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS
from typing import NamedTuple
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2] / "hcu_sglang"
CURRENT = ROOT / "layers/attention/current_dsa"
HOST = Path(find_spec("sglang").origin).parent / "srt"
DSA = HOST / "layers/attention/dsa"
V4 = ROOT / "models/deepseek/current_v4/hcu_backend"
MODE = run_path(str(HOST / "model_executor/forward_mode.py"))["ForwardMode"]
TOPK = NS(PAGED=1, RAGGED=2)


def definitions(path, names, owner=None, **bindings):
    """Run the selected production definitions without importing device-only dependencies."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if owner:
        tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    wanted = set(names.split())
    nodes = [n for n in tree.body if getattr(n, "name", None) in wanted]
    assert {n.name for n in nodes} == wanted
    ns = {"torch": torch, "dataclass": dataclasses.dataclass, **bindings}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(future + nodes, []), str(path), "exec"), ns)
    return NS(**{name: ns[name] for name in wanted})


def split_lengths(lengths, rows, size, rank):
    owners = torch.arange(len(lengths)).repeat_interleave(lengths.long())[rank::size]
    ids, counts = owners.unique_consecutive(return_counts=True)
    assert len(ids) == rows
    return counts.int(), ids.int()


class InterleaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parallel = NS(
            attn_cp_size=8, attn_cp_rank=0, attn_cp_group=object(), dsa_prefill_cp_mode="round-robin-split"
        )

        def parallel():
            return cls.parallel

        cls.cp = NS(enable_cp_v2=Mock(), is_cp_v2_active=Mock())
        cls.cp.is_cp_active = cls.cp.is_cp_v2_active
        utils = NS(torch=torch, get_parallel=parallel, is_dsa_enable_prefill_cp=lambda: True)
        cls.kernel = Mock()
        cls.envs = NS(SGLANG_DSA_FUSE_TOPK=NS(get=lambda: True))
        cls.enterClassContext(
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.layers.attention.dsa": NS(utils=utils),
                    "sglang.srt.layers.attention.dsa.dsa_topk_backend": NS(TopkTransformMethod=TOPK),
                    "sglang.srt.layers.attention.dsa.kpool_fp8_index": cls.kernel,
                    "sglang.srt.layers.cp.padding": NS(get_cp_padding_align_size=lambda: 8),
                    "sglang.srt.layers.cp.utils": cls.cp,
                    "sglang.srt.runtime_context": NS(get_parallel=parallel),
                    "sglang.srt.utils.common": NS(ceil_align=lambda n, a: (n + a - 1) // a * a),
                    "sglang.srt.environ": NS(envs=cls.envs),
                    "sglang.srt.model_executor.runner": NS(get_is_capture_mode=lambda: False),
                    "sglang.kernels.ops.attention.dsa.cp_split": NS(dsa_cp_interleave_q_seqs=split_lengths),
                    "hcu_sglang.utils.detection": NS(is_hcu=lambda: True),
                },
            )
        )
        from hcu_sglang import dsa_utils as dsa

        cls.dsa = dsa
        sys.modules["sglang.srt.layers.attention.dsa.utils"] = dsa
        sys.modules["hcu_sglang.models.deepseek.current_v4.hcu_backend.compat"] = definitions(
            V4 / "compat.py",
            "dsa_cp_round_robin_split_data is_dsa_prefill_cp_round_robin_split",
            get_parallel=parallel,
            is_hcu=lambda: True,
            is_dsa_enable_prefill_cp=lambda: True,
        )
        from hcu_sglang.layers.attention.current_dsa import cp_helpers

        cls.helpers = cp_helpers
        cls.gather = Mock()
        gather = definitions(
            V4 / "hcu_cp_utils.py",
            "ContextParallelMetadata prepare_context_parallel_metadata "
            "cp_all_gather_rerange_output _interleave_cp_output",
            _use_inplace_cp_output=lambda *args: False,
            get_parallel=parallel,
            use_symmetric_memory=lambda group, disabled: nullcontext(),
            is_allocation_symmetric=lambda: False,
            attn_cp_all_gather_into_tensor=cls.gather,
        )
        sys.modules["hcu_sglang.models.deepseek.current_v4.hcu_backend.hcu_cp_utils"] = gather
        cls.legacy = definitions(
            ROOT / "layers/glm5_next_cp_utils.py",
            "_plain_cp_chunk_sizes prepare_glm5_next_context_parallel_metadata",
            prepare_context_parallel_metadata=gather.prepare_context_parallel_metadata,
        )
        cls.padding = definitions(
            HOST / "layers/cp/padding.py",
            "pad_logical_token_to_physical pad_local_rows",
            get_cp_padding_align_size=lambda: cls.parallel.attn_cp_size,
        )
        cls.strategy = Mock(
            shard_local_tokens=Mock(side_effect=cls.helpers.dsa_cp_round_robin_split_data),
            shard_per_request=Mock(side_effect=cls.helpers.dsa_cp_round_robin_split_q_seqs),
        )
        cls.strategy_for_batch = Mock(return_value=cls.strategy)
        cls.V2 = definitions(
            HOST / "layers/cp/interleave.py",
            "InterleaveContextParallelMetadata",
            **vars(definitions(HOST / "layers/cp/base.py", "BaseContextParallelMetadata")),
        ).InterleaveContextParallelMetadata
        cls.v2 = definitions(
            HOST / "layers/cp/interleave.py",
            "build_metadata",
            "InterleaveCPStrategy",
            InterleaveContextParallelMetadata=cls.V2,
        )
        interleave = definitions(
            HOST / "layers/cp/interleave.py",
            "is_interleave_extend interleave_rows_per_request",
            InterleaveContextParallelMetadata=cls.V2,
        )
        cp_kpool = definitions(
            HOST / "layers/cp/interleave_kpool.py",
            "materialize_compression_inputs local_query_inputs",
            get_parallel=parallel,
            get_cp_strategy=cls.strategy_for_batch,
            **vars(interleave),
        )
        sys.modules["sglang.srt.layers.cp.interleave_kpool"] = cp_kpool
        cls.load_backend(cp_kpool)
        cls.load_indexer()
        cls.load_mla()

    @classmethod
    def load_backend(cls, cp_kpool):
        from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
            effective_forward_mode,
        )

        cls.layout = Mock(return_value=(None, None, None))
        plan_torch = NS(**vars(torch))
        plan_torch.tensor = lambda *a, pin_memory=False, **kw: torch.tensor(*a, **kw)
        plan = definitions(
            DSA / "kpool_plan.py",
            "_KPoolCpuPlan _KPoolDecompose _decompose_compress _append_compress_rows "
            "_append_local_rows _kpool_cpu_plan _is_kpool_layout_enabled init_kpool_extend_metadata "
            "_kpool_plan_to_gpu _kpool_cp_owner_rank _get_ragged_scratch KPoolCpInfo "
            "PoolWriteRows TailWriteRows KPoolExtendPlan",
            torch=plan_torch,
            dataclasses=dataclasses,
            field=dataclasses.field,
            NamedTuple=NamedTuple,
            envs=cls.envs,
            is_npu=lambda: False,
            get_parallel=lambda: cls.parallel,
            INDEX_HEAD_DIM=128,
            dsa_use_prefill_cp=cls.dsa.dsa_use_prefill_cp,
            kpool_build_ragged_layout=cls.layout,
            _RAGGED_SCRATCH_K_U8=None,
            get_req_to_token_pool=lambda: cls.requests,
        )
        sys.modules["sglang.srt.layers.attention.dsa.kpool_plan"] = plan
        mixin = definitions(
            DSA / "dsa_backend_kpool.py",
            "_init_kpool_metadata",
            "DeepseekSparseAttnBackendKPoolMixin",
            local_query_inputs=cp_kpool.local_query_inputs,
            init_kpool_extend_metadata=plan.init_kpool_extend_metadata,
        )
        backend = definitions(
            CURRENT / "backend.py",
            "init_forward_metadata _cal_indexer_k_start_end _transform_table_1_to_real _pad_topk_indices",
            "DeepseekSparseAttnBackend",
            effective_forward_mode=effective_forward_mode,
            is_cp_active=cls.cp.is_cp_active,
            is_cuda=lambda: False,
            get_cp_strategy=cls.strategy_for_batch,
            accumulate=accumulate,
            _KPoolForwardInputs=NS,
            TopkTransformMethod=TOPK,
            DSAMetadata=definitions(CURRENT / "backend.py", "DSAMetadata").DSAMetadata,
            compute_cu_seqlens=lambda x: torch.nn.functional.pad(x.cumsum(0), (1, 0)),
            compute_dsa_seqlens=definitions(DSA / "utils.py", "compute_dsa_seqlens").compute_dsa_seqlens,
            pad_dsa_cache_seqlens=cls.dsa.pad_dsa_cache_seqlens,
            can_dsa_prefill_cp_round_robin_split=cls.helpers.can_dsa_prefill_cp_round_robin_split,
            dsa_cp_round_robin_split_data=cls.helpers.dsa_cp_round_robin_split_data,
            dsa_cp_round_robin_split_q_seqs=cls.helpers.dsa_cp_round_robin_split_q_seqs,
        )
        cls.Backend = type("Backend", (), {**vars(backend), **vars(mixin)})

    @classmethod
    def load_indexer(cls):
        from hcu_sglang.layers.attention.dsa_kpool_short import (
            ordered_short_sequence_indices,
        )

        pool = cls.pool = Mock(full_kv_pool=NS(use_int8_index_k_cache=True), index_page_size=64)
        pool.get_compress_tail_buffers.return_value = (torch.empty(8, 4), torch.empty(8, 4))
        pool.get_index_k_with_scale_buffer.return_value = torch.empty(512, 64)
        cls.logits = Mock()
        methods = definitions(
            DSA / "dsa_indexer_kpool.py",
            "_compress_write _compress_write_extend _forward_cuda_skip_logits "
            "_get_topk_ragged_kpool_plan _can_overlap_prefill",
            "IndexerKPool",
            F=torch.nn.functional,
            get_token_to_kv_pool=lambda: pool,
            _should_fuse_kpool_topk=lambda m: True,
            TopkTransformMethod=TOPK,
            _mqa_logits_row_chunks=lambda **kw: (slice(0, kw["num_rows"]),),
        )
        base = type(
            "IndexerKPool",
            (),
            dict(vars(methods), _full_topk_for_short_sequence=ordered_short_sequence_indices),
        )
        sys.modules["sglang.srt.layers.attention.dsa"].dsa_indexer_kpool = NS(
            IndexerKPool=base,
            torch=torch,
            TYPE_CHECKING=False,
            envs=cls.envs,
            is_cuda=lambda: True,
            get_token_to_kv_pool=lambda: pool,
            get_attn_backend=lambda: cls.backend,
        )
        cls.Indexer = run_path(str(CURRENT / "kpool_indexer.py"))["IndexerKPool"]

    @classmethod
    def load_mla(cls):
        cls.native = NS(
            torch=torch,
            _ENABLE_DSA_Q8KV8_BORN_FP8_Q=False,
            _SGLANG_EXPERIMENTAL_LORA_OPTI=False,
            is_kv_b_lora_active=lambda _: False,
            prepare_kv_for_attention=definitions(
                HOST / "layers/attention/dsa_backend.py",
                "prepare_kv_for_attention",
                dsa_use_prefill_cp=cls.dsa.dsa_use_prefill_cp,
                get_cp_strategy=cls.strategy_for_batch,
                is_cp_active=cls.cp.is_cp_active,
            ).prepare_kv_for_attention,
        )
        cls.prepare = definitions(
            ROOT / "models/deepseek/deepseek_v2/methods/attention.py", "forward_absorb_prepare", N1=cls.native
        ).forward_absorb_prepare

    def setUp(self):
        self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = False
        self.parallel.dsa_prefill_cp_mode = "round-robin-split"
        self.parallel.attn_cp_size = 8
        self.strategy.reset_mock()

    def batch(self, lengths, rank=0):
        self.parallel.attn_cp_rank = rank
        size = (sum(lengths) + 7) // 8 * 8
        return NS(
            forward_mode=MODE.EXTEND,
            input_ids=torch.arange(size),
            spec_info=None,
            global_num_tokens_cpu=[size],
            dp_padding_mode=NS(is_max_len=lambda: True),
            batch_size=len(lengths),
            attn_cp_metadata=None,
            positions=torch.arange(size),
            seq_lens=torch.tensor(lengths),
            seq_lens_cpu=torch.tensor(lengths),
            seq_lens_sum=sum(lengths),
            req_pool_indices=torch.tensor([5, 2, 7][: len(lengths)]),
            extend_prefix_lens_cpu=[0] * len(lengths),
            extend_seq_lens_cpu=lengths,
            extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        )

    def prepare_strategy(self, batch):
        batch.attn_cp_metadata = self.v2.build_metadata(
            NS(cp_size=8), sum(batch.extend_seq_lens_cpu), batch.extend_seq_lens_cpu
        )
        self.padding.pad_logical_token_to_physical(batch.attn_cp_metadata)

    def metadata(self, batch, method=TOPK.RAGGED, *, flash=True):
        backend = type(self).backend = self.Backend()
        type(self).requests = NS(req_to_token=torch.arange(8 * 4096).reshape(8, 4096))
        vars(backend).update(
            _clear_physical_kv_compact_plan=Mock(),
            _physical_kv_compact_model=False,
            device="cpu",
            req_to_token_pool=self.requests,
            use_mha=False,
            dsa_index_topk=2048,
            _legacy_cp_uneven_model=flash,
            dsa_index_kpool=4 if flash else 1,
            physical_page_size=64,
            _hcu_kpool_sparse_prefill=flash,
            set_dsa_prefill_impl=Mock(),
            dsa_prefill_impl="flashmla_sparse",
            get_topk_transform_method=lambda _: method,
            _build_topk_v2_plan=Mock(),
            get_device_int32_arange=torch.arange,
            _kpool_index_page_size=lambda: 64,
            _build_kpool_paged_mqa_schedule_metadata=lambda: False,
        )
        self.layout.reset_mock()
        backend.init_forward_metadata(batch)
        meta = backend.forward_metadata
        if not flash:
            self.layout.assert_not_called()
            return meta
        self.layout.assert_called_once()
        layout = self.layout.call_args.kwargs
        self.assertEqual(layout["total_q"], len(meta.dsa_seqlens_expanded))
        self.assertEqual(layout["ragged_q_len"].tolist(), meta.dsa_extend_seq_lens_list)
        torch.testing.assert_close(layout["full_page_table"], meta.real_page_table)
        backend.get_indexer_metadata = lambda *a: NS(
            attn_metadata=meta,
            get_seqlens_expanded=lambda: meta.dsa_seqlens_expanded,
            get_token_to_batch_idx=lambda: meta.token_to_batch_idx,
            topk_transform_method=method,
        )
        return meta

    def test_layout_and_padding(self):
        for n in (1, 4, 7, 8, 9, 30, 31, 32, 33):
            for rank in range(8):
                with self.subTest(n=n, rank=rank):
                    batch = self.batch([n], rank)
                    self.assertIsNone(batch.attn_cp_metadata)
                    self.assertEqual(self.dsa.can_dsa_cp_split(len(batch.input_ids), 8, True, batch), n >= 8)
                    self.check_split(batch, n >= 8)
                    meta = self.metadata(batch)
                    rows = list(range(1, n + 1))
                    if n >= 8:
                        rows = rows[rank::8]
                    self.assertEqual(meta.dsa_seqlens_expanded.tolist(), rows)
                    physical = len(batch.input_ids) // (8 if n >= 8 else 1)
                    self.assertEqual(
                        meta.dsa_cache_seqlens_int32.tolist(), rows + [0] * (physical - len(rows))
                    )

    def check_split(self, batch, expected, *, flash=True):
        for module in (self.dsa, self.helpers):
            self.assertEqual(
                module.can_dsa_prefill_cp_round_robin_split(batch, allow_legacy_uneven=flash), expected
            )

    def test_non_cp_and_strategy(self):
        batch = self.batch([31])
        batch.input_ids = batch.input_ids[:31]
        self.check_split(batch, False)
        self.cp.enable_cp_v2.return_value = True
        self.check_split(batch, False)
        self.cp.is_cp_active.return_value = True
        self.check_split(batch, True)
        self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = False
        batch = self.batch([32])
        for mode in (MODE.DECODE, MODE.DRAFT_EXTEND_V2, MODE.TARGET_VERIFY, MODE.IDLE):
            batch.forward_mode = mode
            self.check_split(batch, False)
            batch._original_forward_mode, batch.forward_mode = mode, MODE.EXTEND
            self.check_split(batch, False)
            batch._original_forward_mode = None
        batch.spec_info = NS(is_draft_input=lambda: True)
        self.check_split(batch, False)
        self.assertEqual(self.metadata(batch).dsa_extend_seq_lens_list, [32])
        batch.spec_info = None
        self.cp.enable_cp_v2.return_value = True
        self.check_split(batch, False, flash=False)
        self.check_split(batch, True)
        self.cp.enable_cp_v2.return_value = False
        self.parallel.attn_cp_size = 1
        self.check_split(batch, False)
        self.parallel.attn_cp_size = 8
        self.parallel.dsa_prefill_cp_mode = "in-seq-split"
        self.check_split(batch, False)

    def test_align_without_mlp_sync(self):
        batch = self.batch([32], 7)
        batch.global_num_tokens_cpu = None
        self.assertEqual(self.metadata(batch).dsa_cache_seqlens_int32.tolist(), [8, 16, 24, 32])

    def test_strategy_owns_split_and_compression(self):
        batch = self.batch([31], 7)
        batch.input_ids = batch.input_ids[:31]
        batch.positions = batch.positions[:31]
        batch.global_num_tokens_cpu = [31]
        self.prepare_strategy(batch)
        self.assertEqual(batch.attn_cp_metadata.per_rank_actual_token, [8] * 8)
        self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = True
        meta = self.metadata(batch, TOPK.PAGED)
        self.strategy.shard_per_request.assert_called_once()
        self.assertEqual(meta.dsa_cache_seqlens_int32.tolist(), [8, 16, 24] + [0] * 5)
        self.assertEqual(meta.kpool_extend_plan.seq_lens_expanded.tolist(), [8, 16, 24])
        x = batch.input_ids.float()[:, None]
        self.strategy.gather_kv_cache.return_value = torch.cat((x, 2 * x), dim=1)
        self.run_indexer(batch, 7, strategy=True)
        self.strategy.gather_kv_cache.assert_called_once()
        packed = self.strategy.gather_kv_cache.call_args.args[0]
        self.assertEqual(packed.shape, (8, 2))
        torch.testing.assert_close(packed[3:], torch.zeros(5, 2))

    def test_main_model_keeps_full_queries(self):
        batch = self.batch([31], 7)
        for module in (self.dsa, self.helpers):
            self.assertFalse(module.can_dsa_prefill_cp_round_robin_split(batch))
            self.assertTrue(module.can_dsa_prefill_cp_round_robin_split(self.batch([32], 7)))
        meta = self.metadata(batch, flash=False)
        self.assertEqual(meta.dsa_seqlens_expanded.tolist(), list(range(1, 32)))
        self.assertEqual(meta.dsa_cache_seqlens_int32.tolist(), list(range(1, 32)) + [0])
        self.assertEqual(self.dsa.cal_padded_tokens(batch), 32)

    @patch.dict(os.environ, {"SGLANG_DSA_KPOOL_DEBUG_BOUNDS": "1"})
    def test_legacy_compression_with_v2_enabled(self):
        self.cp.enable_cp_v2.return_value = True
        for active, size in ((True, 32), (False, 32), (True, 2056), (False, 2056)):
            with self.subTest(active=active, size=size):
                self.cp.is_cp_active.return_value = active
                self.strategy.reset_mock()
                batch = self.batch([size], 7)
                if active:
                    self.prepare_strategy(batch)
                meta = self.metadata(batch, TOPK.PAGED)
                self.assertEqual(self.strategy.shard_per_request.call_count, int(active))
                self.assertEqual(meta.kpool_extend_plan.writes.chunk_src.tolist(), list(range(0, size, 4)))
                self.pool.get_index_k_with_scale_buffer.reset_mock()
                with patch.object(
                    self.helpers, "gather_legacy_dsa_pair", wraps=self.helpers.gather_legacy_dsa_pair
                ) as gather_pair:
                    result = self.run_indexer(batch, 7)
                    gather_pair.assert_called_once()
                self.assertEqual(self.pool.get_index_k_with_scale_buffer.call_count, 2)
                self.strategy.gather_kv_cache.assert_not_called()
                rows = list(range(8, size + 1, 8))
                self.assertEqual(meta.kpool_extend_plan.seq_lens_expanded.tolist(), rows)
                if size == 32:
                    self.assertEqual(result.shape, (4, 2051))
                else:
                    self.logits.assert_called_once()
                    self.assertEqual(self.logits.call_args.kwargs["seq_lens"].tolist(), rows)
                    self.assertEqual(self.logits.call_args.kwargs["out_rows"], 257)

    def test_multi_request(self):
        for rank, counts, ids in [(0, [1, 3], [5, 7]), (7, [1, 2], [2, 7])]:
            meta = self.metadata(self.batch([3, 5, 23], rank), TOPK.PAGED)
            self.assertEqual(meta.dsa_extend_seq_lens_list, counts)
            self.assertEqual(meta.token_to_batch_idx.tolist(), [0] + [1] * counts[1])
            self.assertEqual(
                meta.kpool_extend_plan.ragged_paged_page_table_row_index.tolist(),
                [ids[0]] + [ids[1]] * counts[1],
            )
            self.assertEqual(meta.kpool_extend_plan.tails.req.tolist(), [5, 2, 7])
            ragged = self.metadata(self.batch([3, 5, 23], rank))
            selected = list(range(3) if rank == 0 else range(3, 8)) + list(range(8, 31))
            self.assertEqual(ragged.ragged_fresh_kv_rows.tolist(), selected)

    def collect(self, full, rank):
        def gather(output, local):
            torch.testing.assert_close(local, full[rank::8])
            output.copy_(torch.cat([full[i::8] for i in range(8)]))

        self.gather.reset_mock()
        self.gather.side_effect = gather

    def test_short_topk(self):
        for rank, rows in [(0, [1, 9, 17, 25]), (7, [8, 16, 24])]:
            batch = self.batch([31], rank)
            meta = self.metadata(batch)
            result = self.run_indexer(batch, rank)
            self.assertEqual(meta.dsa_seqlens_expanded.tolist(), rows)
            self.logits.assert_not_called()
            self.assertEqual(result.shape, (len(rows), 2051))
            padded = self.backend._pad_topk_indices(result, 4)
            self.assertEqual((padded >= 0).sum(1).tolist(), rows + [0] * (4 - len(rows)))
            self.assertEqual(padded.shape, (4, 2051))
            if rank == 7:
                self.assertTrue((padded[-1] == -1).all())
            with self.assertRaisesRegex(AssertionError, "topk_indices rows"):
                self.backend._pad_topk_indices(result, len(rows) - 1)

    def run_indexer(self, batch, rank, strategy=False):
        if not strategy:
            batch.attn_cp_metadata = self.legacy.prepare_glm5_next_context_parallel_metadata(
                len(batch.input_ids), rank, 8, batch
            )
        x = batch.input_ids.float()[:, None]
        self.collect(torch.cat((x, 2 * x), dim=1), rank)
        self.kernel.reset_mock()
        self.logits.reset_mock()
        indexer = self.Indexer()
        vars(indexer).update(
            index_topk=2048,
            index_kpool=4,
            index_kpool_compress=True,
            alt_stream=None,
            index_kpool_compress_gate=torch.tensor([[2.0]]),
            index_kpool_compress_ape=None,
            scale_fmt=None,
            block_size=128,
            _get_k_bf16=lambda x, p: x,
            _get_q_k_bf16=lambda q, x, *a, **kw: (q, x, None, None),
            _resolve_head_gate_weights=lambda x, *a: x[:, :, None],
            _get_index_k_read_buffer=Mock(),
            _kpool_topk_by_row_chunks=self.logits,
        )
        local = x[rank::8]
        positions = batch.positions[rank::8]
        if strategy:
            local = self.padding.pad_local_rows(local, batch.attn_cp_metadata, 0)
            positions = self.padding.pad_local_rows(positions, batch.attn_cp_metadata, 0)
            self.assertEqual(len(local), 8)
            self.assertEqual(len(positions), len(local))
        result = indexer._forward_cuda_impl(local, local[:, :, None], positions, batch, 0)
        if strategy:
            self.gather.assert_not_called()
        else:
            self.gather.assert_called_once()
        self.kernel.kpool_assemble_softmax_rotate_write_cache.assert_called_once()
        args = self.kernel.kpool_assemble_softmax_rotate_write_cache.call_args.kwargs
        n = sum(batch.extend_seq_lens_cpu)
        torch.testing.assert_close(args["chunk_k"], x[:n])
        torch.testing.assert_close(args["chunk_score"], 2 * x[:n])
        return result

    def test_long_plan(self):
        for rank, method in [(0, TOPK.RAGGED), (1, TOPK.PAGED), (7, TOPK.PAGED)]:
            batch = self.batch([2049, 1], rank)
            prefix = 4 if rank == 7 else 0
            batch.extend_prefix_lens_cpu[0] = prefix
            batch.seq_lens[0] += prefix
            batch.seq_lens_cpu[0] += prefix
            batch.seq_lens_sum += prefix
            meta = self.metadata(batch, method)
            plan = meta.kpool_extend_plan
            self.assertEqual(plan.writes.chunk_src.tolist(), list(range(0, 2048, 4)))
            self.assertEqual(plan.tails.chunk_src.tolist(), [2048, 2049])
            self.run_indexer(batch, rank)
            self.logits.assert_called_once()
            args = self.logits.call_args.kwargs
            self.assertEqual(args["out_rows"], 257)
            expected = (list(range(1 + prefix, 2050 + prefix)) + [1])[rank::8]
            self.assertEqual(args["seq_lens"].tolist(), expected)
            if method == TOPK.PAGED:
                self.assertEqual(args["page_table_row_index"].tolist(), ([5] * 2049 + [2])[rank::8])
            else:
                self.assertEqual(args["topk_offsets"].tolist(), [0] * len(expected))

    def test_mla(self):
        batch = self.batch([2049], 7)
        for rope, active in ((0, False), (1, False), (1, True)):
            self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = active
            batch.attn_cp_metadata = self.legacy.prepare_glm5_next_context_parallel_metadata(
                2056, 7, 8, batch
            )
            full = torch.arange(2056 * (2 + rope)).float().reshape(2056, 1, 2 + rope)
            self.collect(full, 7)
            local = full[7::8, 0]
            layer = NS(
                use_dsa=True,
                q_lora_rank=None,
                is_dcp_q_replicate_phase=lambda b: False,
                q_proj=lambda x: (x,),
                kv_a_proj_with_mqa=lambda x: (x,),
                kv_lora_rank=2,
                kv_a_layernorm=lambda x: x,
                num_local_heads=1,
                qk_head_dim=2 + rope,
                _split_q_nope_pe=lambda q, k: (q[..., :2], q[..., 2:], k[:, None, 2:]),
                use_deep_gemm_bmm=False,
                w_kc=torch.eye(2)[None],
                rotary_emb=None,
                _fuse_rope_for_trtllm_mla=lambda b: False,
                dcp_size=1,
            )
            _, pe, q, k, *_ = type(self).prepare(layer, batch.positions[7::8], local, batch, None)
            self.assertEqual(len(q), 257)
            self.strategy.materialize_full_mla_kv.assert_not_called()
            self.gather.assert_called_once()
            torch.testing.assert_close(torch.cat((k, pe), -1), full)
            self.gather.reset_mock()
            layer._fuse_rope_for_trtllm_mla = lambda b: True
            type(self).prepare(layer, batch.positions[7::8], local, batch, None)
            self.gather.assert_not_called()
            layer._fuse_rope_for_trtllm_mla = lambda b: False
            batch.attn_cp_metadata = None
            _, _, _, local_k, *_ = type(self).prepare(layer, batch.positions[7::8], local, batch, None)
            self.assertEqual(len(local_k), 257)
            self.gather.assert_not_called()
            layer.attn_mqa = object()
            batch.attn_cp_metadata = self.V2()
            self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = True
            self.strategy.materialize_full_mla_kv.return_value = (k, pe)
            type(self).prepare(layer, batch.positions[7::8], local, batch, None)
            self.strategy.materialize_full_mla_kv.assert_called_once()
            self.gather.assert_not_called()
            self.strategy.reset_mock()
            self.cp.enable_cp_v2.return_value = self.cp.is_cp_active.return_value = False


if __name__ == "__main__":
    unittest.main()
