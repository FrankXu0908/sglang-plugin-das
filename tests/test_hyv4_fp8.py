# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from hcu_sglang.layers.quantization.registry import LazySlimQuantCompressedTensorsMarlinConfig
from hcu_sglang.models import hyv4_fp8


class Hyv4Fp8Tests(unittest.TestCase):
    def test_channel_scales(self):
        for prefix in ("model.layers.1", "model.decoder"):
            for source, dest, channels in (
                ("gate_up_proj", "w13", 4096),
                ("down_proj", "w2", 6144),
            ):
                name = f"{prefix}.mlp.experts.{source}_scale"
                key = f"{prefix}.mlp.experts.{dest}_weight_scale"
                weight = SimpleNamespace(ndim=3, shape=(256, channels, 1))
                param = SimpleNamespace(shape=(32, channels, 1))
                params = {key: param}
                original = Mock(return_value=True)

                def load(model, weights):
                    return hyv4_fp8.around_fused_expert_tensor(original, name, weight, params)

                self.assertTrue(hyv4_fp8.load_weights(load, None, None))
                original.assert_called_once_with(name, weight, {key + "_inv": param})
                self.assertEqual(params, {key: param})
                load(None, None)
                self.assertIs(original.call_args.args[-1], params)

    def test_native_scales_and_non_channel_weights_pass_through(self):
        name = "mlp.experts.down_proj_scale"
        key = "mlp.experts.w2_weight_scale"
        for params, shape in (
            ({key: object(), key + "_inv": object()}, (256, 64, 1)),
            ({}, (256, 64, 1)),
            ({key: object()}, (256, 64, 32)),
            ({key: object()}, (256, 64)),
        ):
            weight = SimpleNamespace(ndim=len(shape), shape=shape)
            original = Mock()

            def load(model, weights):
                return hyv4_fp8.around_fused_expert_tensor(original, name, weight, params)

            hyv4_fp8.load_weights(load, None, None)
            self.assertIs(original.call_args.args[-1], params)

    def test_shape_error_resets_scope(self):
        params = {"mlp.experts.w2_weight_scale": SimpleNamespace(shape=(32, 64, 1))}
        weight = SimpleNamespace(ndim=3, shape=(256, 32, 1))
        original = Mock()

        def load(model, weights):
            return hyv4_fp8.around_fused_expert_tensor(
                original, "mlp.experts.down_proj_scale", weight, params
            )

        with self.assertRaisesRegex(ValueError, "channel scale shape mismatch"):
            hyv4_fp8.load_weights(load, None, None)
        load(None, None)
        self.assertIs(original.call_args.args[-1], params)

    def test_quantization_selection(self):
        select = LazySlimQuantCompressedTensorsMarlinConfig.override_quantization_method
        cfg = {"quant_method": "compressed-tensors", "format": "float-quantized"}
        self.assertEqual(select(cfg, "slimquant_marlin"), "compressed-tensors")
        self.assertIsNone(select(cfg, "other"))
        self.assertIsNone(select({"quant_method": "other"}, "slimquant_marlin"))
        for fmt in ("int-quantized", None):
            self.assertEqual(select(dict(cfg, format=fmt), "slimquant_marlin"), "slimquant_marlin")
