# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Call-shape dispatch of the hook handlers that drifted across SGLang releases.

Every handler here is driven with both call shapes through stubs: the one
sglang v0.5.22/v0.5.23 use and the one v1.0.0 uses. The file therefore passes
unchanged on all three releases, in a container that has one of them on
PYTHONPATH. CPU only.
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

import hcu_sglang.disagg.decode as pd_decode
import hcu_sglang.disagg.utils as pd_utils
import hcu_sglang.distributed_backend as distributed_backend
import hcu_sglang.layers.engram_hash as engram_hash
import hcu_sglang.mem_cache.common as cache_common
import hcu_sglang.mem_cache.dsa_layer_split_integration as dsa_split
import hcu_sglang.mem_cache.dsv41_request_window as request_window
import hcu_sglang.mem_cache.glm5_layer_split as glm5_split
import hcu_sglang.mem_cache.hcu_host_pool as hcu_host_pool
import hcu_sglang.mem_cache.kv_cache_dtype as kv_cache_dtype
import hcu_sglang.models.minimax_m2 as minimax_m2
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams


@contextmanager
def device(module, hcu):
    with patch.object(module, "is_hcu", lambda: hcu):
        yield


class TestInitializeModelParallel(unittest.TestCase):
    def test_duplicate_tp_group_follows_the_release(self):
        calls = []

        def v0522(backend=None, duplicate_tp_group=False, **kwargs):
            calls.append((backend, duplicate_tp_group, kwargs))
            return "ok"

        def v100(backend=None, **kwargs):
            calls.append((backend, None, kwargs))
            return "ok"

        with device(distributed_backend, False):
            out = distributed_backend.around_initialize_model_parallel(
                v0522, backend="gloo", duplicate_tp_group=True, enable_symm_mem=True)
            self.assertEqual(out, "ok")
            self.assertEqual(calls[-1], ("gloo", True, {
                "enable_symm_mem": True, "recovered_rank": False,
                "rank_offset": 0, "max_world_size": None}))

            # v1.0.0 dropped the flag and no v1.0.0 caller asks for it; its
            # **kwargs catch-all must not read as taking it.
            out = distributed_backend.around_initialize_model_parallel(
                v100, backend="gloo", enable_symm_mem=True)
            self.assertEqual(calls[-1][0], "gloo")
            self.assertNotIn("duplicate_tp_group", calls[-1][2])

            with self.assertRaisesRegex(RuntimeError, "v0.5.22/v0.5.23"):
                distributed_backend.around_initialize_model_parallel(
                    v100, backend="gloo", duplicate_tp_group=True)


class TestMatchKvCache(unittest.TestCase):
    FIELDS = dict(
        device_prefix_len=2, last_device_node="d", last_host_node="h",
        best_match_node="b", host_hit_length=1, mamba_host_hit_length=0,
        swa_branching_seqlen=None, mamba_branching_seqlen=None,
        cache_protected_len=2,
    )

    def _request(self, kv):
        return types.SimpleNamespace(
            origin_input_ids=[1, 2, 3, 4], output_ids=[], extra_key=None,
            cache_salt=None, prefix_len=None, _compute_max_prefix_len=lambda n: n,
            swa_branching_seqlen=None, mamba_branching_seqlen=None, kv=kv,
        )

    def _match(self, result, kv, **methods):
        # A class per stub: the reprefill dispatch is cached per tree class.
        tree_cache = type("Tree", (), methods)()
        seen = {}

        def match_prefix(params):
            seen["params"] = params
            return result

        tree_cache.match_prefix = match_prefix
        req = self._request(kv)
        out = cache_common.match_kv_cache(
            req, tree_cache, [1, 2, 3, 4], cow_mamba=True, defer_cow_slot=True)
        return req, out, seen["params"]

    def test_one_swa_hit_per_request(self):
        # sglang v0.5.22/v0.5.23: one SWA host hit and a protected length.
        kv = types.SimpleNamespace(cache_protected_len=0)
        req, out, params = self._match(
            types.SimpleNamespace(**self.FIELDS, swa_host_hit_length=0), kv,
            swa_reprefill_tail_tokens=lambda self: 0)
        self.assertEqual(req.prefix_len, 2)
        self.assertEqual(req.swa_host_hit_length, 0)
        self.assertFalse(hasattr(req, "matched_window_host_hit_lengths"))
        self.assertEqual(kv.cache_protected_len, 2)
        self.assertEqual(req.num_matched_prefix_tokens, 3)

    def test_one_hit_per_window(self):
        # sglang v1.0.0: per-window hits and protect_prefix().
        protected = []
        kv = types.SimpleNamespace(protect_prefix=protected.append)
        req, out, params = self._match(
            types.SimpleNamespace(**self.FIELDS, window_host_hit_lengths={"swa": 0}), kv,
            window_reprefill_tail_tokens=lambda self, req=None: 0)
        self.assertEqual(req.prefix_len, 2)
        self.assertEqual(req.matched_window_host_hit_lengths, {"swa": 0})
        self.assertFalse(hasattr(req, "swa_host_hit_length"))
        self.assertEqual(protected, [2])

    def test_defer_cow_slot_reaches_the_release_params(self):
        kv = types.SimpleNamespace(protect_prefix=lambda n: None)
        result = types.SimpleNamespace(**self.FIELDS, window_host_hit_lengths={})
        _, _, params = self._match(
            result, kv, window_reprefill_tail_tokens=lambda self, req=None: 0)
        has_field = "defer_cow_slot" in {f.name for f in dataclasses.fields(MatchPrefixParams)}
        self.assertIs(getattr(params, "defer_cow_slot", None), True if has_field else None)
        self.assertIs(params.cow_mamba, True)
        self.assertEqual(list(params.key.token_ids), [1, 2, 3, 4])


class TestReprefillTailDispatch(unittest.TestCase):
    def test_method_and_arity_come_from_the_class(self):
        calls = []
        req = object()
        renamed = type("Renamed", (), {"window_reprefill_tail_tokens": lambda self, req=None: calls.append(("window", req)) or 7})
        official = type("Official", (), {"swa_reprefill_tail_tokens": lambda self: calls.append(("swa", None)) or 5})
        fork = type("Fork", (), {"swa_reprefill_tail_tokens": lambda self, req=None: calls.append(("fork", req)) or 3})
        self.assertEqual(cache_common._swa_reprefill_tail_tokens(renamed(), req), 7)
        self.assertEqual(cache_common._swa_reprefill_tail_tokens(official(), req), 5)
        self.assertEqual(cache_common._swa_reprefill_tail_tokens(fork(), req), 3)
        self.assertEqual(calls, [("window", req), ("swa", None), ("fork", req)])


class TestReleaseDispatch(unittest.TestCase):
    def test_row_and_state_slot_release_follow_the_release(self):
        pool = types.SimpleNamespace(free=lambda r: None, mamba_allocator=types.SimpleNamespace(free=lambda s: None))
        tree_cache = types.SimpleNamespace(req_to_token_pool=pool, token_to_kv_pool_allocator="alloc")
        calls = []

        def release_state_slot(req):
            # The release's own method frees the slot and clears the handle.
            calls.append("state")
            req.kv.mamba_pool_idx = None

        storage = types.SimpleNamespace(
            release_state_slot=release_state_slot,
            end_network_transfer=lambda r: calls.append("transfer"),
            release_row=lambda r: calls.append("row"),
        )
        with patch.object(cache_common, "kv_storage_of", lambda p, a: storage):
            req = types.SimpleNamespace(kv=types.SimpleNamespace(mamba_pool_idx=torch.tensor([9])))
            cache_common._release_state_slot(tree_cache, req)
            cache_common._end_network_transfer(tree_cache, req)
            cache_common._release_row(tree_cache, req)
        self.assertEqual(calls, ["state", "transfer", "row"])
        self.assertIsNone(req.kv.mamba_pool_idx)

        # sglang v0.5.22/v0.5.23 release through the pools and order no transfer.
        slots, rows = [], []
        pool.mamba_allocator.free = slots.append
        pool.free = rows.append
        with patch.object(cache_common, "kv_storage_of", None):
            req = types.SimpleNamespace(kv=types.SimpleNamespace(mamba_pool_idx=torch.tensor([9])))
            cache_common._release_state_slot(tree_cache, req)
            cache_common._end_network_transfer(tree_cache, req)
            cache_common._release_row(tree_cache, req)
        self.assertEqual(slots, [torch.tensor([[9]])])
        self.assertEqual(rows, [req])
        self.assertIsNone(req.kv.mamba_pool_idx)


class TestPdHandlers(unittest.TestCase):
    def test_alloc_for_decode_prealloc(self):
        allocator = types.SimpleNamespace(page_size=1, alloc=lambda n: f"alloc{n}")
        base = dict(
            req=types.SimpleNamespace(kv=types.SimpleNamespace()), fill_len=4,
            delta_len=4, prefix_len=0, total_prefix_len=0,
            prefix_indices=None, uses_swa_tail=False,
        )
        # sglang v0.5.22/v0.5.23: one SWA tail length.
        self.assertEqual(
            pd_decode.alloc_for_decode_prealloc(allocator, swa_tail_len=0, **base), "alloc4")
        self.assertEqual(base["req"].kv.kv_allocated_len, 4)
        # sglang v1.0.0: a storage first, then the window tails.
        with self.assertRaisesRegex(RuntimeError, "v0.5.22/v0.5.23"):
            pd_decode.alloc_for_decode_prealloc(
                "storage", allocator, window_tails={}, tree_cache=None, **base)

    def test_layer_ids_and_state_registration(self):
        pool = types.SimpleNamespace(
            get_kv_layer_ids=lambda: [0, 1], get_contiguous_buf_infos=lambda: [[0, 1]])
        self.assertEqual(
            pd_utils.build_kv_layer_ids(
                token_to_kv_pool=pool, draft_token_to_kv_pool=None,
                num_draft_entries=0, num_hidden_layers=2),
            [0, 1])
        with self.assertRaisesRegex(RuntimeError, "v0.5.22/v0.5.23"):
            pd_utils.build_kv_layer_ids(
                token_to_kv_pool=pool, draft_token_to_kv_pool=None,
                num_draft_entries=0, num_hidden_layers=2, storage=object())

        kv_args = types.SimpleNamespace(**{name: [] for name in (
            "state_types", "state_data_ptrs", "state_data_lens", "state_item_lens",
            "state_data_formats", "state_dim_per_tensor", "state_conv_shard_groups",
            "state_slice_outer_counts", "state_layer_ids")})
        pd_utils.append_state_component(kv_args, "k", [1], [2], [3], data_format="nhwc")
        self.assertEqual(kv_args.state_types, ["k"])
        self.assertEqual(kv_args.state_data_formats, ["nhwc"])
        with self.assertRaisesRegex(RuntimeError, "v0.5.22/v0.5.23"):
            pd_utils.append_state_component(
                kv_args, "k", [1], [2], [3], sub_pool="kv", wire_key="x")
        with self.assertRaisesRegex(RuntimeError, "v0.5.22/v0.5.23"):
            # a positional sub_pool must not be read as the data format
            pd_utils.append_state_component(kv_args, "k", [1], [2], [3], None, None, None, None, "kv")

    def test_pd_is_refused_on_the_kv_storage_release(self):
        from hcu_sglang.disagg.glm53_decode_radix import _refuse_pd_on_kv_storage_release

        _refuse_pd_on_kv_storage_release(types.SimpleNamespace(disaggregation_mode="null"))
        with patch("hcu_sglang.disagg.glm53_decode_radix.sglang_has_kv_storage", lambda: False):
            _refuse_pd_on_kv_storage_release(types.SimpleNamespace(disaggregation_mode="decode"))
        with patch("hcu_sglang.disagg.glm53_decode_radix.sglang_has_kv_storage", lambda: True):
            with self.assertRaisesRegex(ValueError, "v0.5.22/v0.5.23"):
                _refuse_pd_on_kv_storage_release(types.SimpleNamespace(disaggregation_mode="prefill"))


class TestHostPoolFactories(unittest.TestCase):
    def test_mamba_host_pool_keeps_pool_info_and_rewrites_layout(self):
        seen = []
        original = lambda pool, *args, **kwargs: seen.append((pool, args, kwargs)) or "host"
        pool = types.SimpleNamespace(_hcu_glm5_cache=True)
        with device(glm5_split, True):
            # sglang v0.5.23+ passes pool_info after the pool.
            out = glm5_split.around_mamba_host_pool(
                original, pool, "info", host_size=8, layout="layer_first")
            self.assertEqual(out, "host")
            self.assertEqual(
                seen[-1], (pool, ("info",), {"host_size": 8, "layout": "page_first_direct"}))
            # sglang v0.5.22 passes the pool alone.
            glm5_split.around_mamba_host_pool(original, pool, host_size=8, layout="layer_first")
            self.assertEqual(seen[-1][1:], ((), {"host_size": 8, "layout": "page_first_direct"}))
        with device(glm5_split, False):
            glm5_split.around_mamba_host_pool(original, pool, "info", host_size=8, layout="layer_first")
            self.assertEqual(seen[-1][2]["layout"], "layer_first")

    def test_layout_hcu_refuses_the_buffer_info_release(self):
        def by_pool(device_pool):
            return "pool_host"

        def by_info(buffer_info):
            return "info_host"

        with device(hcu_host_pool, True):
            self.assertIs(
                hcu_host_pool.around_get_mha_host_pool_cls(by_pool, "pool", layout="layout_hcu"),
                hcu_host_pool.MHATokenToKVPoolHostHCU)
            # sglang v0.5.23+ builds the host pool from a buffer_info.
            with self.assertRaisesRegex(RuntimeError, "v0.5.22"):
                hcu_host_pool.around_get_mha_host_pool_cls(by_info, "info", layout="layout_hcu")
            self.assertEqual(
                hcu_host_pool.around_get_mha_host_pool_cls(by_info, "info", layout="layer_first"),
                "info_host")
        with device(hcu_host_pool, False):
            self.assertEqual(hcu_host_pool.around_get_mha_host_pool_cls(by_info, "info"), "info_host")


class TestWindowLayout(unittest.TestCase):
    def test_zero_row_call_keeps_upstreams_layout(self):
        seen = []

        def original(req, pos, *, window, capacity, floor, num_groups, padded_rows=None, zero_row=None):
            seen.append((padded_rows, zero_row))
            return ("upstream", padded_rows, zero_row)

        # sglang v1.0.0 pads inside window_layout itself.
        with patch.object(request_window, "_IS_HCU", True):
            out = request_window.around_window_layout(
                original, "req", "pos", window=4, capacity=8, zero_row=True)
            self.assertEqual(out, ("upstream", None, True))
            self.assertEqual(seen[-1], (None, True))
        # Without zero_row the wrapper owns padded_rows, as before.
        with patch.object(request_window, "_IS_HCU", False):
            out = request_window.around_window_layout(
                original, "req", "pos", window=4, capacity=8, padded_rows=5)
            self.assertEqual(out, ("upstream", None, None))
            self.assertEqual(seen[-1], (None, None))


class TestKeywordPassthrough(unittest.TestCase):
    def test_gate_passes_the_image_rows_through(self):
        from sglang.srt.layers import engram

        seen = []
        x = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
        ids, image_token_id = torch.tensor([1, 2]), 7
        from hcu_sglang.environ import register_envs

        register_envs()
        with patch.object(engram, "_cuda_kernels", lambda t: False), \
                patch.dict(os.environ, {"SGLANG_HCU_OPT_ENGRAM_GATE": "0"}):
            # sglang v0.5.23+ passes input_ids/image_token_id; v0.5.22 does not.
            engram_hash.around_gate(lambda *a: seen.append(a) or "orig", x, x, x, x, 1e-6, 1e-6, ids, image_token_id)
            self.assertEqual(seen[-1][-2:], (ids, image_token_id))
            engram_hash.around_gate(lambda *a: seen.append(a) or "orig", x, x, x, x, 1e-6, 1e-6)
            self.assertEqual(len(seen[-1]), 6)

    def test_kv_cache_dtype_forwards_the_release_keywords(self):
        seen = []
        with device(kv_cache_dtype, False):
            out = kv_cache_dtype.around_configure_kv_cache_dtype(
                lambda **kwargs: seen.append(kwargs) or ("auto", None),
                server_args_kv_cache_dtype="auto", model_dtype=torch.bfloat16,
                is_draft_worker=False, is_dflash=False,
                speculative_draft_attention_backend="fa4", quant_config="q")
            self.assertEqual(out, ("auto", None))
            self.assertEqual(seen[-1]["quant_config"], "q")
            self.assertNotIn("model", seen[-1])

    def test_fp8_e5m2_draft_path_reads_model_dtype_from_the_release(self):
        # model_dtype is no longer a named parameter; the HCU fp8_e5m2 draft
        # path must still see it.
        base = dict(
            server_args_kv_cache_dtype="fp8_e5m2", model_dtype=torch.bfloat16,
            is_draft_worker=True, is_dflash=True,
            speculative_draft_attention_backend="fa4")
        with device(kv_cache_dtype, True):
            self.assertEqual(
                kv_cache_dtype.around_configure_kv_cache_dtype(None, **base),
                ("auto", torch.bfloat16))
            self.assertEqual(
                kv_cache_dtype.around_configure_kv_cache_dtype(
                    None, **dict(base, is_draft_worker=False)),
                (None, torch.float8_e5m2))

    def test_configurator_receives_the_draft_layout(self):
        self.assertEqual(
            dsa_split.around_init_configurator(lambda self, *a, **kw: (a, kw), object(), "layout", x=1),
            (("layout",), {"x": 1}))

    def test_graph_batch_alignment_forwards_cp_flag(self):
        seen = []

        def original(**kwargs):
            seen.append(kwargs)
            return 16

        with patch.object(minimax_m2, "is_hcu", lambda: False):
            self.assertEqual(
                minimax_m2.around_cuda_graph_batch_size_alignment(
                    original, gathered_buffer_required=None, include_cp_alignment=True), 16)
        self.assertEqual(seen[-1], {"gathered_buffer_required": None, "include_cp_alignment": True})
        with patch.object(minimax_m2, "is_hcu", lambda: True), \
                patch.object(minimax_m2, "_minimax_opt_enabled", lambda: True):
            minimax_m2.around_cuda_graph_batch_size_alignment(
                original, gathered_buffer_required=None, include_cp_alignment=True)
        self.assertEqual(seen[-1], {"gathered_buffer_required": True, "include_cp_alignment": True})

    def test_alignment_hook_targets_the_defining_module(self):
        target = minimax_m2._alignment_target()
        module_path, name = target.rsplit(".", 1)
        defining = importlib.import_module(module_path)
        # The callers hold a `from <defining module> import name` binding, which
        # the registry's patch propagation follows; a lazy alias would not do.
        self.assertIn(name, vars(defining))

    def test_around_lm_head_forwards_release_out_keyword(self):
        from hcu_sglang.layers import glm53_decode

        seen = []

        def orig_v0522(processor, hidden, lm_head, bias=None):
            seen.append(("v0522", bias))
            return "logits"

        def orig_v0523(processor, hidden, lm_head, bias=None, *, out=None):
            seen.append(("v0523", out))
            return "logits_out"

        proc = types.SimpleNamespace(config=object(), use_fp32_lm_head=False, rl_on_policy_target=None)
        with patch.object(glm53_decode, "hcu_gemm", lambda: None):
            self.assertEqual(glm53_decode.around_lm_head(orig_v0522, proc, "h", "w"), "logits")
            self.assertEqual(seen[-1], ("v0522", None))
            buf = object()
            self.assertEqual(
                glm53_decode.around_lm_head(orig_v0523, proc, "h", "w", out=buf),
                "logits_out",
            )
            self.assertEqual(seen[-1], ("v0523", buf))

    def test_deepep_capture_delegates_to_release_original_and_ends_capture(self):
        from hcu_sglang import deepep_graph

        events = []
        runner = types.SimpleNamespace(
            deepep_adapter=types.SimpleNamespace(capture_end=lambda: events.append("capture_end"))
        )

        def orig_v100(self, size, forward, variant_label=None, attention_variant=None):
            events.append(("orig_v100", size, variant_label))
            return "done"

        with device(deepep_graph, True):
            self.assertEqual(
                deepep_graph.around_capture(orig_v100, runner, 4, lambda: None, variant_label="v"),
                "done",
            )
        self.assertEqual(events, [("orig_v100", 4, "v"), "capture_end"])


if __name__ == "__main__":
    unittest.main()
