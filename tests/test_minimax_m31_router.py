# SPDX-License-Identifier: Apache-2.0
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang import eplb, models
from hcu_sglang.layers.moe.minimax_router_gemv import minimax_router_gemv
from hcu_sglang.models import minimax_m31
from hcu_sglang.models import minimax_m31_router as router


class TestMiniMaxM31Router(unittest.TestCase):
    def test_worker_installs_missing_quant_fields_before_loading_weights(self):
        installed = Mock(side_effect=StopIteration)
        fields = SimpleNamespace(register_plugin_fields=installed)
        noop = SimpleNamespace(register_hooks=Mock())
        with (
            patch.dict(os.environ, {"SGLANG_PLUGINS": minimax_m31.ENTRY_POINT}, clear=True),
            patch.dict(sys.modules, {"hcu_sglang.environ": fields}),
            patch("hcu_sglang.hook_guard.register_once", side_effect=lambda fn: fn()),
            patch.multiple(
                models, minimax_m31_media_limits=noop, minimax_m31_reasoning_budget=noop,
                minimax_m31_request_policy=noop, create=True,
            ),
            self.assertRaises(StopIteration),
        ):
            minimax_m31.register()
        installed.assert_called_once_with()

    def test_worker_registers_batch_invariant_router_only_when_enabled(self):
        settings = {
            "SGLANG_PLUGINS": minimax_m31.ENTRY_POINT,
            "HCU_PLUGIN_MINIMAX_M31_QUANT": "0",
        }
        switch = "SGLANG_MINIMAX_BATCH_INVARIANT_ROUTER"
        legacy = "SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV"
        hook_module = SimpleNamespace(
            __name__="sglang.srt.plugins.hook_registry",
            HookType=SimpleNamespace(AROUND="around")
        )
        unrelated_hooks = SimpleNamespace(register_hooks=Mock())
        with (
            patch.multiple(
                models, minimax_m31_dspark=unrelated_hooks,
                minimax_m31_seq_lens=unrelated_hooks,
                minimax_m31_media_limits=unrelated_hooks,
                minimax_m31_reasoning_budget=unrelated_hooks,
                minimax_m31_request_policy=unrelated_hooks,
                create=True,
            ),
            patch.object(eplb, "minimax_m31", unrelated_hooks, create=True),
            patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hook_module}),
        ):
            for overrides, expected in (
                ({}, None),
                ({legacy: "1"}, False),
                ({switch: "1"}, True),
                ({switch: "1", legacy: "1"}, True),
                ({switch: "0"}, None),
                ({switch: "0", legacy: "1"}, False),
            ):
                with self.subTest(overrides=overrides):
                    hook_module.HookRegistry = registry = Mock()
                    with patch.dict(os.environ, settings | overrides, clear=True):
                        minimax_m31.register()
                        self.assertEqual(os.environ["SGLANG_HTTP_SERVER_APP_PATH"], "hcu_sglang.http_worker:app")
                    if expected is None:
                        registry.register.assert_not_called()
                    else:
                        registry.register.assert_called_once()
                        target, hook, kind = registry.register.call_args.args
                        self.assertTrue(target.endswith("MiniMaxM3MoE._compute_router_logits"))
                        self.assertIs(hook.func, router._compute_router_logits)
                        self.assertIs(hook.keywords["batch_invariant"], expected)
                        self.assertEqual(kind, "around")

    def test_worker_preserves_explicit_app_and_ignores_other_entry_points(self):
        for plugins in ("hcu", "hcu,hcu_minimax_m31", "hcu_minimax_m31"):
            env = {"SGLANG_PLUGINS": plugins, "SGLANG_HTTP_SERVER_APP_PATH": "custom:app"}
            with (
                self.subTest(plugins=plugins),
                patch.dict(os.environ, env, clear=True),
                patch("hcu_sglang.hook_guard.register_once", side_effect=lambda fn: fn()) as register,
                patch.dict(os.environ, {"HCU_PLUGIN_MINIMAX_M31_QUANT": "0"}),
                patch.dict(sys.modules, {
                    "sglang.srt.plugins.hook_registry": SimpleNamespace(HookRegistry=Mock(), HookType=Mock())
                }),
            ):
                minimax_m31.register()
                self.assertEqual(os.environ["SGLANG_HTTP_SERVER_APP_PATH"], "custom:app")
                self.assertEqual(register.call_count, int(plugins == "hcu_minimax_m31"))

    def test_invariant_mode_uses_the_fixed_reduction_for_small_and_large_batches(self):
        weight = self.fake_tensor((128, 6144))
        layer = SimpleNamespace(bf16_router_gemm=True, gate=SimpleNamespace(weight=weight))
        original = Mock()
        native = Mock()
        with (
            patch.object(torch.version, "hip", "test"),
            patch.object(router, "_is_gfx938", return_value=True),
            patch.object(router, "_lightop_router", return_value=native),
            patch.object(router, "minimax_router_gemv") as gemv,
        ):
            ordinary = self.fake_tensor((64, 6144))
            self.assertIs(router._compute_router_logits(original, layer, ordinary), native.forward.return_value)
            for rows in (1, 64, 144, 259, 518):
                states = self.fake_tensor((rows, 6144))
                with self.subTest(rows=rows):
                    result = router._compute_router_logits(original, layer, states, batch_invariant=True)
                    self.assertIs(result, gemv.return_value)
                    gemv.assert_called_with(states, weight, block_k=1024, num_warps=1, batch_invariant=True)
            original.assert_not_called()
            native.forward.assert_called_once_with(ordinary, weight)

    def test_unsupported_input_continues_to_use_the_model_router(self):
        states = self.fake_tensor((259, 6144), dtype=torch.float32)
        weight = self.fake_tensor((128, 6144))
        layer = SimpleNamespace(bf16_router_gemm=True, gate=SimpleNamespace(weight=weight))
        original = Mock()
        with patch.object(torch.version, "hip", "test"):
            result = router._compute_router_logits(original, layer, states, batch_invariant=True)
        self.assertIs(result, original.return_value)
        original.assert_called_once_with(layer, states)

    def test_hip_fixed_reduction_matches_padded_reference_across_batch_sizes(self):
        if not (torch.version.hip and torch.cuda.is_available() and router._is_gfx938(torch.device("cuda:0"))):
            self.skipTest("Requires a gfx938 GPU")

        generator = torch.Generator(device="cuda").manual_seed(1202)
        weight = torch.randn((128, 6144), dtype=torch.bfloat16, device="cuda", generator=generator)
        states = torch.randn((518, 6144), dtype=torch.bfloat16, device="cuda", generator=generator)
        states[1::3] = states[0]
        for rows in (1, 4, 8, 31, 64, 65, 144, 259, 387, 518):
            with self.subTest(rows=rows):
                batch = states[:rows]
                actual = minimax_router_gemv(batch, weight, block_k=1024, num_warps=1, batch_invariant=True)
                expected = torch.cat([
                    minimax_router_gemv(
                        torch.nn.functional.pad(part, (0, 0, 0, 64 - part.shape[0])),
                        weight, block_k=1024, num_warps=1,
                    )[:part.shape[0]]
                    for part in batch.split(64)
                ])
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(actual[1::3], actual[0].expand_as(actual[1::3])))

    @staticmethod
    def fake_tensor(shape, dtype=torch.bfloat16):
        return SimpleNamespace(
            shape=shape,
            device=torch.device("cuda:0"),
            dtype=dtype,
            is_cuda=True,
            dim=lambda: 2,
            is_contiguous=lambda: True,
            storage_offset=lambda: 0,
        )
