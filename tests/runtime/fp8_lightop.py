from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang import config
from hcu_sglang.layers.quantization import fp8_fallback as C
from hcu_sglang.multimodal_gen.runtime.layers.quantization import fp8 as D


class LightopFp8Tests(unittest.TestCase):
    def setUp(self):
        C._lightop_gemm.cache_clear()
        self.addCleanup(C._lightop_gemm.cache_clear)
        self.backend = patch.object(C, "_FP8_PER_TOKEN_PER_TENSOR_IMPL", "auto")
        self.backend.start()
        self.addCleanup(self.backend.stop)
        self.q = torch.ones((19, 32)).to(torch.float8_e4m3fn)
        self.w = torch.ones((64, 32)).to(torch.float8_e4m3fn).t()
        self.sa = torch.arange(1, 20, dtype=torch.float32).reshape(19, 1) / 128
        self.sw = torch.tensor(0.125)
        self.bias = torch.arange(64, dtype=torch.bfloat16) / 16
        self.args = (self.q, self.w, self.sa, self.sw, (17, 32), (1, 17, 64), self.bias, torch.bfloat16)

    def test_config_default_enable_and_invalid(self):
        key = config.FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.fp8_per_token_per_tensor_impl(), "auto")
        for mode in ("auto", "stock", "lightop"):
            with patch.dict(os.environ, {key: mode}):
                self.assertEqual(config.fp8_per_token_per_tensor_impl(), mode)
        with patch.dict(os.environ, {key: "typo"}):
            with self.assertRaises(ValueError):
                config.fp8_per_token_per_tensor_impl()

    def test_cpu_input_never_probes_device_or_imports_provider(self):
        original = Mock(return_value=object())
        with patch.object(C, "_supports_fp8", side_effect=AssertionError("GPU probe")), \
             patch.object(C, "_lightop_gemm", side_effect=AssertionError("provider import")):
            self.assertIs(D.around_fallback_scaled_mm(original, *self.args), original.return_value)
        original.assert_called_once_with(*self.args)

    def test_stock_does_not_inspect_lightop_support(self):
        original = Mock(return_value=object())
        with patch.object(C, "_FP8_PER_TOKEN_PER_TENSOR_IMPL", "stock"), \
             patch.object(C, "_lightop_supported", side_effect=AssertionError("support probe")):
            self.assertIs(D.around_fallback_scaled_mm(original, *self.args), original.return_value)

    def test_supported_call_trims_padding_and_preserves_scale_bias_identity(self):
        def provider(q, w, sa, sw, bias):
            self.assertEqual(q.shape, (17, 32))
            self.assertEqual(sa.shape, (17, 1))
            self.assertEqual(q.data_ptr(), self.q.data_ptr())
            self.assertEqual(sa.data_ptr(), self.sa.data_ptr())
            self.assertIs(w, self.w)
            self.assertIs(sw, self.sw)
            self.assertIs(bias, self.bias)
            return (((q.float() @ w.float()) * sa) * sw + bias).bfloat16()
        original = Mock(side_effect=AssertionError("stock path"))
        with patch.object(C, "_lightop_supported", return_value=True), \
             patch.object(C, "_lightop_gemm", return_value=provider):
            out = D.around_fallback_scaled_mm(original, *self.args)
        expected = ((32 * self.sa[:17]) * self.sw + self.bias).bfloat16().view(1, 17, 64)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        original.assert_not_called()

    def test_algorithm_error_propagates_without_changing_route(self):
        error = RuntimeError("No FP8 per-token/per-tensor BLASLt algorithm for M=17")
        provider = Mock(side_effect=error)
        original = Mock(return_value=object())
        with patch.object(C, "_lightop_supported", return_value=True), \
             patch.object(C, "_lightop_gemm", return_value=provider):
            for _ in range(2):
                with self.assertRaises(RuntimeError) as caught:
                    D.around_fallback_scaled_mm(original, *self.args)
                self.assertIs(caught.exception, error)
        self.assertEqual(provider.call_count, 2)
        original.assert_not_called()

    def test_runtime_errors_propagate(self):
        error = RuntimeError("invalid memory access")
        original = Mock(side_effect=AssertionError("error swallowed"))
        with patch.object(C, "_lightop_supported", return_value=True), \
             patch.object(C, "_lightop_gemm", return_value=Mock(side_effect=error)):
            with self.assertRaises(RuntimeError) as caught:
                D.around_fallback_scaled_mm(original, *self.args)
        self.assertIs(caught.exception, error)

    def test_auto_missing_package_or_old_api_uses_original(self):
        native = SimpleNamespace(_lmslimquant_hipblaslt_gemm_per_token_per_tensor=object())
        for spec, op, api in ((None, None, None),
                              (object(), SimpleNamespace(), SimpleNamespace()),
                              (object(), native, SimpleNamespace())):
            C._lightop_gemm.cache_clear()
            original = Mock(return_value=object())
            with patch.object(C, "_lightop_supported", return_value=True), \
                 patch.object(C, "find_spec", return_value=spec), \
                 patch.dict(sys.modules, {"lightop": SimpleNamespace(op=op, gemm_ops=api)}):
                self.assertIs(D.around_fallback_scaled_mm(original, *self.args), original.return_value)
            original.assert_called_once_with(*self.args)

    def test_explicit_lightop_missing_native_raises(self):
        with patch.object(C, "_FP8_PER_TOKEN_PER_TENSOR_IMPL", "lightop"), \
             patch.object(C, "find_spec", return_value=object()), \
             patch.dict(sys.modules, {"lightop": SimpleNamespace(op=SimpleNamespace())}):
            with self.assertRaisesRegex(RuntimeError, "rebuilding LightOp"):
                C._lightop_gemm()

    def test_auto_propagates_broken_import(self):
        import builtins
        original_import = builtins.__import__
        def load(name, *args, **kwargs):
            if name == "lightop":
                raise ImportError("native ABI mismatch")
            return original_import(name, *args, **kwargs)
        with patch.object(C, "find_spec", return_value=object()), \
             patch.object(builtins, "__import__", side_effect=load):
            with self.assertRaisesRegex(ImportError, "native ABI mismatch"):
                C._lightop_gemm()

    def test_diffusion_registration_defaults_to_auto(self):
        from sglang.srt.plugins.hook_registry import HookType
        target = "sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm"
        registry = Mock()
        with patch.dict(os.environ, {config.FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV: "stock"}):
            D.register_hooks(registry)
        self.assertNotIn(target, [c.args[0] for c in registry.register.call_args_list])
        for env in ({}, {config.FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV: "auto"},
                    {config.FP8_PER_TOKEN_PER_TENSOR_IMPL_ENV: "lightop"}):
            registry.reset_mock()
            with patch.dict(os.environ, env, clear=True):
                D.register_hooks(registry)
            matches = [c for c in registry.register.call_args_list if c.args[0] == target]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0].args[1:], (D.around_fallback_scaled_mm, HookType.AROUND))

    def test_supported_metadata_guards(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode(), patch.object(C, "_supports_fp8", return_value=True) as probe:
            q = torch.empty((19, 32), device="cuda", dtype=torch.float8_e4m3fn)
            w = torch.empty((64, 32), device="cuda", dtype=q.dtype).t()
            sa = torch.empty((19, 1), device="cuda")
            sw = torch.empty((), device="cuda")
            bias = torch.empty((64,), device="cuda", dtype=torch.bfloat16)
            args = [q, w, sa, sw, (17, 32), (1, 17, 64), bias, torch.bfloat16]
            self.assertTrue(C._lightop_supported(*args))
            probe.assert_called_once_with(q.device)
            probe.return_value = False
            self.assertFalse(C._lightop_supported(*args))
            probe.return_value = True
            for index, value in (
                (1, w.contiguous()), (2, sa.flatten()), (3, torch.empty((64,), device="cuda")),
                (6, bias.float()), (7, torch.float16), (5, (1, 16, 64)),
            ):
                bad = args.copy()
                bad[index] = value
                self.assertFalse(C._lightop_supported(*bad))

    def test_srt_and_diffusion_hooks_compose_without_duplicate_gemm(self):
        from hcu_sglang.layers.quantization import fp8 as Q
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        target = "sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm"
        for order in ((Q.around_fallback_scaled_mm, D.around_fallback_scaled_mm),
                      (D.around_fallback_scaled_mm, Q.around_fallback_scaled_mm)):
            provider = Mock(return_value=torch.zeros((17, 64), dtype=torch.bfloat16))
            original = Mock(side_effect=AssertionError("stock path"))
            with patch.object(C.N, "_apply_fallback_scaled_mm", original), \
                 patch("hcu_sglang.utils.detection.is_hcu", return_value=True), \
                 patch.object(C, "_lightop_supported", return_value=True), \
                 patch.object(C, "_lightop_gemm", return_value=provider):
                HookRegistry._apply_target(target, [(HookType.AROUND, hook, None) for hook in order])
                output = C.N._apply_fallback_scaled_mm(*self.args)
                self.assertEqual(output.shape, (1, 17, 64))
                self.assertEqual(provider.call_count, 1)


if __name__ == "__main__":
    unittest.main()
