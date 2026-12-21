# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1] / "hcu_sglang/layers"


def load_function(path, name, **namespace):
    source = ROOT / path
    tree = ast.parse(source.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    tree.body = [ast.parse("from __future__ import annotations").body[0], fn]
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace[name]


class DeepSeekRoutingTests(unittest.TestCase):
    def test_flashmla_grid(self):
        kernel = MagicMock()
        ops = NS(create_flashmla_kv_indices_triton=kernel)
        launch = load_function("attention/hcu_mla_backend.py", "_create_flashmla_kv_indices",
                               _kv_indices=ops, PAGE_SIZE=64)

        def run(batch, width):
            launch(None, NS(numel=lambda: batch), None, None, NS(shape=(16, width)), 4096, width)

        run(0, 513)
        run(3, 0)
        kernel.__getitem__.assert_not_called()
        run(3, 513)
        kernel.__getitem__.assert_called_once_with((3,))
        ops.get_num_kv_index_blocks_flashmla = MagicMock(return_value=3)
        run(3, 513)
        ops.get_num_kv_index_blocks_flashmla.assert_called_once_with(513, 64)
        kernel.__getitem__.assert_called_with((3, 3))

    def test_biased_grouped_gate_width(self):
        class GateCalled(Exception):
            pass

        off = NS(get=lambda: False)
        env = NS(SGLANG_SIMULATE_UNIFORM_EXPERTS=off, SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=off)
        dispatch = NS(transform_select_experts_inputs=lambda **kw: (kw["router_logits"], kw["correction_bias"]))
        cfg = NS(top_k=9, use_grouped_topk=True, topk_group=4, num_expert_group=8,
                 renormalize=True, num_shared_topk_slots=1, custom_routing_function=None,
                 correction_bias=NS(dtype="fp32"), torch_native=False, routed_scaling_factor=1,
                 apply_routed_scaling_factor_on_output=False, scoring_func="sigmoid",
                 fused_shared_experts_scaling_factor=None)
        for aiter, per_rank, slots in [(False, False, 1), (True, False, 0), (False, True, 0)]:
            gate = MagicMock(side_effect=GateCalled)
            select = load_function(
                "moe/topk_source.py", "select_experts", _use_aiter=aiter,
                has_per_rank_fused_shared_slots=lambda n: per_rank, _simulated_expert_balance=False,
                expert_location_dispatch=dispatch, envs=env, torch=NS(float32="fp32"),
                biased_grouped_topk=gate,
            )
            with self.subTest(aiter=aiter, per_rank=per_rank), patch.dict(
                sys.modules, {"sglang.srt.layers.moe": NS(route_quant_handoff=MagicMock())}
            ):
                with self.assertRaises(GateCalled):
                    select(None, None, cfg)
                args = gate.call_args.kwargs
                self.assertEqual(args["num_fused_shared_experts"], slots)
                self.assertEqual(args["topk"] - slots, 8)

    def test_remap_only_excludes_present_shared_columns(self):
        class RemapCalled(Exception):
            pass

        remap = MagicMock(side_effect=RemapCalled)
        post = load_function(
            "moe/topk_source.py", "_post_process_topk_ids", _use_aiter=False,
            _is_hip=False, _is_hcu=False, _is_cuda=False,
            has_per_rank_fused_shared_slots=lambda n: True,
            get_moe_a2a_backend=lambda: NS(is_megamoe=lambda: False),
            capture_routed_experts_if_allowed=MagicMock(), topk_ids_logical_to_physical=remap,
        )
        cfg = NS(top_k=9, num_shared_topk_slots=1, fused_shared_experts_scaling_factor=None)
        for width in (8, 9):
            ids = MagicMock(shape=(2, width))
            ids.__getitem__.side_effect = lambda key: list(range(width))[key[1]]
            with self.subTest(width=width), self.assertRaises(RemapCalled):
                post(ids, None, cfg, None, 0)
            if width == 8:
                self.assertIs(remap.call_args.args[0], ids)
            else:
                self.assertEqual(remap.call_args.args[0], list(range(8)))
