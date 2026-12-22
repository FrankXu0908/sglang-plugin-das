import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as marlin
from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import (
    SlimQuantW4A8Int8MarlinConfig as Config,
    _KimiMixedQKVG,
)


class KimiMixedTests(unittest.TestCase):
    def test_aiter_situ_epilogue(self):
        method = SimpleNamespace(moe_runner_config=SimpleNamespace(
            activation='situ', gemm1_alpha=4.0, gemm1_clamp_limit=25.0,
            routed_scaling_factor=1.0,
        ))
        layer = SimpleNamespace(
            w13_weight=torch.empty(2, 8, 4), w2_weight=torch.empty(2, 8, 2),
            w13_weight_scale=None, w2_weight_scale=None,
        )
        x = torch.zeros(1, 8, dtype=torch.bfloat16)
        dispatch = SimpleNamespace(hidden_states=x, topk_output=(torch.ones(1, 1), torch.zeros(1, 1), None))
        with (
            patch.object(marlin, 'get_parallel', return_value=SimpleNamespace(moe_ep_size=1)),
            patch('sglang.srt.layers.moe.utils.get_moe_runner_backend'),
            patch.object(marlin, '_lookup_aiter_w4a8_config', return_value=(True, object())) as lookup,
            patch.object(marlin, 'aiter_moe', return_value=x, create=True) as kernel,
        ):
            marlin.SlimQuantW4A8Int8AiterMoEMethod.apply(method, layer, dispatch)
            self.assertEqual(lookup.call_args.kwargs['activation'], 'situ')
            self.assertEqual(kernel.call_args.kwargs['activation'], 'situ')
            self.assertEqual(kernel.call_args.kwargs['gemm1_alpha'], 4.0)
            self.assertEqual(kernel.call_args.kwargs['gemm1_limit'], 25.0)

    def test_w4a8_tp_backend_selection(self):
        with (
            patch.object(marlin, '_use_int4_w4a8', True),
            patch.object(marlin, '_use_lightop_w4a8_marlin_moe', False),
            patch.object(marlin, '_use_aiter_moe', True),
            patch.object(marlin, '_ensure_aiter_w4a8_marlin_available') as aiter,
            patch.object(marlin, 'get_moe_a2a_backend') as a2a,
            patch.object(marlin, '_ensure_lightop_w4a8_triton_available') as triton,
            patch.object(marlin, '_ensure_lightop_w4a8_marlin_available') as lightop,
        ):
            resolve = marlin._resolve_w4a8_tpmoe_backend
            a2a.return_value.is_none.return_value = True
            self.assertEqual(resolve('auto'), 'aiter')
            aiter.assert_called_once_with()
            triton.assert_not_called()
            with patch.object(marlin, '_use_aiter_moe', False):
                self.assertEqual(resolve('auto'), 'triton')
            triton.assert_called_once_with()
            lightop.assert_not_called()
            self.assertEqual(resolve('lightop'), 'lightop')
            with patch.object(marlin, '_use_lightop_w4a8_marlin_moe', True):
                self.assertEqual(resolve('auto'), 'lightop')
            a2a.return_value.is_none.return_value = False
            self.assertEqual(resolve('auto'), 'lightop')

    def test_expert_only(self):
        args = dict(ignore=['re:.*self_attn.*', 're:.*shared_experts.*'])
        self.assertFalse(Config.from_config(args).experts_only_linear)
        cfg = Config.from_config(dict(args, hf_config={'architectures': ['KimiK3ForConditionalGeneration']}))
        self.assertTrue(cfg.experts_only_linear)
        self.assertFalse(cfg.kimi_mixed_qkvg)

    def test_mixed_gate(self):
        cfg = Config.from_config(dict(hf_config={'architectures': ['KimiK31ForConditionalGeneration']},
                                      modules_to_not_convert=['self_attn.g_proj']))
        self.assertTrue(cfg.kimi_mixed_qkvg)
        self.assertFalse(cfg.experts_only_linear)
        method = _KimiMixedQKVG()
        layer = torch.nn.Module()
        method.create_weights(layer, 2, [1, 1, 1, 1], 2, 4, torch.bfloat16,
                              weight_loader=lambda *args: None)
        layer.weight.data.copy_(torch.tensor([[4, -1], [5, -3], [-8, 6], [0.125, -0.25]]))
        layer.weight_scale.data.copy_(torch.tensor([[0.5], [0.25], [2.0], [99.0]]))
        method.process_weights_after_loading(layer)
        expected = torch.tensor([[2, -0.5], [1.25, -0.75], [-16, 12], [0.125, -0.25]], dtype=torch.bfloat16)
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
