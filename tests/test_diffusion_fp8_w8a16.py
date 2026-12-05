from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from hcu_sglang.config import DIFFUSION_FP8_WEIGHT_SCALE_ENV
    from hcu_sglang.multimodal_gen.runtime.layers.quantization import fp8 as Q


@unittest.skipIf(torch is None, "requires Torch")
class DiffusionFp8W8A16Tests(unittest.TestCase):
    def setUp(self):
        self.method = SimpleNamespace(use_marlin=False, block_quant=False)
        self.layer = SimpleNamespace(
            weight=torch.tensor(
                [[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]], dtype=torch.float32
            ).to(torch.float8_e4m3fn),
            weight_scale=torch.tensor([0.125], dtype=torch.float32),
        )
        self.original = Mock(return_value=object())

    def test_scaled_weights_bias_and_noncontiguous_batched_input(self):
        x = torch.arange(16, dtype=torch.bfloat16).reshape(2, 2, 4).transpose(1, 2)
        bias = torch.tensor([1.0, -2.0, 3.0], dtype=torch.bfloat16)
        before = self.layer.weight.view(torch.uint8).clone()
        with patch.object(Q, "_needs_w8a16", return_value=True):
            result = Q.around_apply(self.original, self.method, self.layer, x, bias)
            repeated = Q.around_apply(self.original, self.method, self.layer, x, bias)
        expected = torch.nn.functional.linear(
            x, (self.layer.weight.float() * 0.125).to(torch.bfloat16).t(), bias
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(repeated, expected, rtol=0, atol=0)
        torch.testing.assert_close(self.layer.weight.view(torch.uint8), before)
        self.assertEqual(set(vars(self.layer)), {"weight", "weight_scale"})
        self.original.assert_not_called()

    def test_empty_batch_without_bias(self):
        with patch.object(Q, "_needs_w8a16", return_value=True):
            output = Q.around_apply(
                self.original, self.method, self.layer, torch.empty(0, 2, dtype=torch.bfloat16)
            )
        self.assertEqual(output.shape, (0, 3))
        self.original.assert_not_called()

    def test_explicit_channelwise_uses_w8a16_without_native_fp8(self):
        weight = self.layer.weight
        self.layer.weight_scale = torch.tensor([[0.125], [0.25], [0.5]])
        self.layer._hcu_fp8_weight_scale = "per_channel"
        x = torch.ones(2, 4, 2, dtype=torch.bfloat16).transpose(0, 1)
        bias = torch.tensor([1, 2, 3], dtype=x.dtype)
        output = Q.around_apply(self.original, self.method, self.layer, x, bias)
        restored = (weight.t().float() * self.layer.weight_scale).to(x.dtype)
        torch.testing.assert_close(output, torch.nn.functional.linear(x, restored, bias))
        self.original.assert_not_called()
        self.assertIs(self.layer.weight, weight)

    def test_online_weight_loading_selects_granularity_from_config(self):
        method = SimpleNamespace(
            use_marlin=False, block_quant=False,
            quant_config=SimpleNamespace(is_checkpoint_fp8_serialized=False),
        )
        for mode, expected_mode, expected_scales in (
            ("auto", "per_channel", torch.tensor([[2.0], [4.0], [8.0]]) / 448),
            ("per_channel", "per_channel", torch.tensor([[2.0], [4.0], [8.0]]) / 448),
            ("per_tensor", "per_tensor", torch.tensor(8.0 / 448)),
            ("stock", None, None),
        ):
            with self.subTest(mode=mode):
                weight = torch.tensor([[1, -2], [-2, 4], [4, 8]], dtype=torch.bfloat16)
                layer = SimpleNamespace(weight=weight)
                self.original.reset_mock()
                with patch.dict(os.environ, {DIFFUSION_FP8_WEIGHT_SCALE_ENV: mode}), \
                     patch.object(Q, "_supports_fp8", side_effect=AssertionError("compute probe at load")), \
                     patch.object(Q, "find_spec", side_effect=AssertionError("compute provider at load")):
                    Q.around_process_weights_after_loading(self.original, method, layer)
                self.assertEqual(getattr(layer, "_hcu_fp8_weight_scale", None), expected_mode)
                if expected_mode is None:
                    self.original.assert_called_once_with(method, layer)
                else:
                    self.original.assert_not_called()
                    self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                    self.assertEqual(layer.weight.shape, (2, 3))
                    torch.testing.assert_close(layer.weight_scale, expected_scales)
                    torch.testing.assert_close(layer.weight.t().float() * layer.weight_scale, weight.float())

    def test_channelwise_fp8_uses_torch_when_lightop_is_unavailable(self):
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        weight = torch.ones((32, 16), dtype=torch.float8_e4m3fn)
        scale = torch.ones((32, 1))
        layer = SimpleNamespace(weight=weight.t(), weight_scale=scale,
                                _hcu_fp8_weight_scale="per_channel")
        scaled_mm = Mock(return_value=torch.ones(2, 32, dtype=x.dtype))
        with patch.object(Q, "_supports_fp8", return_value=True), \
             patch.object(Q, "_lightop_channelwise_gemm", return_value=None), \
             patch.object(torch, "_scaled_mm", scaled_mm):
            output = Q.around_apply(self.original, self.method, layer, x)
        self.assertIs(scaled_mm.call_args.args[1], layer.weight)
        torch.testing.assert_close(scaled_mm.call_args.kwargs["scale_b"], scale.t())
        self.assertEqual(output.shape, (2, 32))
        self.original.assert_not_called()

    def test_fp8_probe_runs_gemm_and_caches_per_device(self):
        Q._supports_fp8.cache_clear()
        self.addCleanup(Q._supports_fp8.cache_clear)

        def cpu_factory(factory):
            def create(*args, device, **kwargs):
                return factory(*args, **kwargs)
            return create

        device_a = torch.device("cuda", 0)
        device_b = torch.device("cuda", 1)
        scaled_mm = Mock(side_effect=[
            torch.full((128, 128), 16.0, dtype=torch.bfloat16),
            RuntimeError("torch._scaled_mm is only supported on ROCm MI300+"),
            RuntimeError("an unrelated GEMM error"),
        ])
        with patch.object(torch.version, "hip", "7.2"), \
             patch.object(torch.cuda, "device", side_effect=lambda _: nullcontext()) as guard, \
             patch.object(torch, "ones", side_effect=cpu_factory(torch.ones)), \
             patch.object(torch, "full", side_effect=cpu_factory(torch.full)), \
             patch.object(torch, "_scaled_mm", scaled_mm):
            for _ in range(2):
                self.assertTrue(Q._supports_fp8(device_a))
                self.assertFalse(Q._supports_fp8(device_b))
            self.assertFalse(Q._supports_fp8(torch.device("cpu")))
            with self.assertRaisesRegex(RuntimeError, "an unrelated GEMM error"):
                Q._supports_fp8(torch.device("cuda", 2))

        self.assertEqual([call.args[0] for call in guard.call_args_list], [
            device_a, device_b, torch.device("cuda", 2)
        ])
        self.assertEqual(scaled_mm.call_count, 3)
        call = scaled_mm.call_args_list[0]
        self.assertEqual(call.args[0].dtype, torch.float8_e4m3fn)
        self.assertEqual(call.args[1].stride(), (1, 128))
        self.assertEqual(call.kwargs["scale_a"].shape, (128, 1))
        self.assertEqual(call.kwargs["scale_b"].shape, (1, 128))

    def test_native_channelwise_failure_preserves_compute_route(self):
        self.layer.weight_scale = torch.tensor([[0.125], [0.25], [0.5]])
        self.layer._hcu_fp8_weight_scale = "per_channel"
        x = torch.ones(1, 2, dtype=torch.bfloat16)
        error = RuntimeError("No hipBLASLt channelwise GEMM algorithm")
        native = Mock(side_effect=error)
        modules = {
            "lightop.quant.fp8": SimpleNamespace(per_token_quant_fp8=Mock(
                return_value=(x.to(torch.float8_e4m3fn), torch.ones(1, 1))
            )),
        }
        with patch.dict(sys.modules, modules), \
             patch.object(Q, "_supports_fp8", return_value=True), \
             patch.object(Q, "_lightop_channelwise_gemm", return_value=native), \
             patch.object(Q, "_apply_w8a16") as w8a16:
            with self.assertRaises(RuntimeError) as caught:
                Q.around_apply(self.original, self.method, self.layer, x)
        self.assertIs(caught.exception, error)
        native.assert_called_once()
        w8a16.assert_not_called()
        self.original.assert_not_called()

    def test_hip_triton_dequant_matches_torch(self):
        if not torch.version.hip or not torch.cuda.is_available():
            self.skipTest("requires a HIP device")
        from hcu_sglang.kernels.ops.quantization.fp8_dequant_triton import (
            dequantize_e4m3fn,
        )

        codes = torch.arange(256, device="cuda", dtype=torch.int32).to(torch.uint8)
        codes = torch.cat((codes, codes[:3])).reshape(7, 37)
        weight = codes.view(torch.float8_e4m3fn)
        with torch.inference_mode():
            for value in (0.001674107, -0.125, 2**-149, torch.finfo(torch.float32).max):
                with self.subTest(scale=value):
                    scale = torch.tensor(value, device="cuda", dtype=torch.float32)
                    original = (weight.float() * scale).bfloat16()
                    restored = dequantize_e4m3fn(weight, scale)
                    self.assertTrue(torch.equal(restored.isnan(), original.isnan()))
                    finite_or_inf = ~original.isnan()
                    self.assertTrue(torch.equal(
                        restored.view(torch.int16)[finite_or_inf],
                        original.view(torch.int16)[finite_or_inf],
                    ))

    def test_marlin_and_block_preserve_effective_original(self):
        x = torch.ones(1, 2, dtype=torch.bfloat16)
        for flag in ("use_marlin", "block_quant"):
            with self.subTest(flag=flag):
                method = SimpleNamespace(use_marlin=flag == "use_marlin", block_quant=flag == "block_quant")
                with patch.object(Q, "_needs_w8a16", side_effect=AssertionError("unexpected probe")):
                    result = Q.around_apply(self.original, method, self.layer, x)
                self.assertIs(result, self.original.return_value)
                self.original.assert_called_with(method, self.layer, x, None)

    def test_other_devices_preserve_original(self):
        x = torch.ones(1, 2, dtype=torch.bfloat16)
        with patch.object(Q, "_needs_w8a16", return_value=False):
            result = Q.around_apply(self.original, self.method, self.layer, x)
        self.assertIs(result, self.original.return_value)

    def test_w8a16_uses_fp8_capability_on_the_input_device(self):
        supported, unsupported = torch.device("cuda", 0), torch.device("cuda", 1)
        with patch.object(torch.version, "hip", "7.2"), patch.object(
            Q, "_supports_fp8", side_effect=[True, False]
        ) as probe:
            self.assertFalse(Q._needs_w8a16(supported))
            self.assertTrue(Q._needs_w8a16(unsupported))
            self.assertFalse(Q._needs_w8a16(torch.device("cpu")))
        self.assertEqual([call.args[0] for call in probe.call_args_list], [supported, unsupported])

    def test_non_hip_does_not_probe_gpu(self):
        with patch.object(torch.version, "hip", None), patch.object(
            Q, "_supports_fp8", side_effect=AssertionError("unexpected probe")
        ):
            self.assertFalse(Q._needs_w8a16(torch.device("cuda", 0)))

    def test_unsupported_storage_dtype_shape_and_scale_keep_original(self):
        x = torch.ones(1, 2, dtype=torch.bfloat16)
        variants = [
            (self.layer, x.float()),
            (self.layer, torch.ones(1, 4, dtype=torch.bfloat16)),
            (SimpleNamespace(weight=self.layer.weight.float(), weight_scale=self.layer.weight_scale), x),
            (SimpleNamespace(weight=self.layer.weight, weight_scale=torch.ones(3)), x),
            (SimpleNamespace(weight=self.layer.weight, weight_scale=self.layer.weight_scale.to(torch.bfloat16)), x),
        ]
        with patch.object(Q, "_needs_w8a16", return_value=True):
            for layer, value in variants:
                with self.subTest(dtype=value.dtype, scale=layer.weight_scale.shape):
                    self.assertIs(
                        Q.around_apply(self.original, self.method, layer, value),
                        self.original.return_value,
                    )

    def test_compute_errors_propagate_without_trying_original(self):
        error = RuntimeError("GEMM failure")
        with patch.object(Q, "_needs_w8a16", return_value=True), patch.object(
            Q.F, "linear", side_effect=error
        ):
            with self.assertRaises(RuntimeError) as caught:
                Q.around_apply(self.original, self.method, self.layer, torch.ones(1, 2, dtype=torch.bfloat16))
        self.assertIs(caught.exception, error)
        self.original.assert_not_called()

    def test_original_errors_are_not_swallowed(self):
        self.original.side_effect = RuntimeError("original failure")
        with self.assertRaisesRegex(RuntimeError, "original failure"):
            Q.around_apply(self.original, self.method, self.layer, torch.ones(1, 2))

    def test_default_registers_weight_loading_apply_and_scaled_mm(self):
        source = Path(importlib.util.find_spec("sglang").origin).parent / "srt/plugins/hook_registry.py"
        spec = importlib.util.spec_from_file_location("fp8_test_hook_registry", source)
        hooks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hooks)
        registry = Mock()
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hooks}), \
             patch.dict(os.environ, {}, clear=True):
            Q.register_hooks(registry)
        self.assertEqual([call.args[0] for call in registry.register.call_args_list], [
            "sglang.multimodal_gen.runtime.layers.quantization.fp8.Fp8LinearMethod.apply",
            "sglang.multimodal_gen.runtime.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading",
            "sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm",
        ])
        args = registry.register.call_args_list[0].args
        self.assertEqual(args[0], "sglang.multimodal_gen.runtime.layers.quantization.fp8.Fp8LinearMethod.apply")
        self.assertIs(args[1], Q.around_apply)
        self.assertEqual(args[2].value, "around")


if __name__ == "__main__":
    unittest.main()
