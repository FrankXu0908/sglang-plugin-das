# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()


class MegaPreallocationTests(unittest.TestCase):
    def test_public_preallocation_uses_hcu_factory(self):
        from hcu_sglang.layers.moe import mega_moe as H
        from sglang.srt.layers.moe import mega_moe as N
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang.srt import runtime_context
        HookRegistry.reset()
        H.register_hooks()
        HookRegistry.apply_hooks()
        moe = object.__new__(DeepseekV2MoE)
        torch.nn.Module.__init__(moe)
        moe.experts = S(num_experts=384, _mega_moe_hcu_w4a8_weights=True)
        moe.config = S(num_experts_per_tok=6, hidden_size=7168, moe_intermediate_size=3072)
        moe.num_fused_shared_experts = moe.n_shared_experts = 1
        moe.mega_shared_l1_weights = None
        group = object()
        buffer = S(buffer=S(nbytes=16))
        with (
            patch.object(N, 'get_moe_a2a_backend', return_value=S(is_megamoe=lambda: True)),
            patch.object(N, '_use_amd_flydsl_mega_moe', return_value=False),
            patch.object(N, 'is_mega_moe_experts_ready', return_value=True),
            patch.object(N, '_is_mega_moe_localization_enabled', return_value=False),
            patch.object(runtime_context, 'get_parallel', return_value=S(moe_ep_group=S(device_group=group))),
            patch.dict(N._mega_moe_buffer.__globals__, {
                '_mega_moe_mma_type': lambda experts: 'fp8xfp4',
                '_get_mega_moe_symm_buffer': Mock(side_effect=AssertionError('unexpected upstream CUDA buffer factory')),
            }),
            patch.object(H, '_IS_HCU', True),
            patch.object(H, 'get_parallel', return_value=S(moe_ep_group=S(device_group=group))),
            patch.object(H, '_mega_moe_mma_type', return_value='fp8xfp4'),
            patch.object(H, 'get_hcu_mega_moe_runtime', return_value='megamoe'),
            patch.object(H, '_get_mega_moe_symm_buffer', return_value=buffer) as allocate,
        ):
            N.allocate_mega_moe_buffers(moe)
            self.assertIs(allocate.call_args.args[0], group)
            self.assertEqual(allocate.call_args.kwargs['runtime'], 'megamoe')
            self.assertEqual(allocate.call_args.kwargs['quant_mode'], 'w4a8')
            self.assertEqual(allocate.call_args.kwargs['num_topk'], 7)
            self.assertEqual(allocate.call_args.kwargs['num_shared_experts'], 0)

    def test_non_hcu_keeps_effective_original(self):
        from hcu_sglang.layers.moe import mega_moe as H
        original = Mock(return_value=object())
        moe = object()
        with patch.object(H, '_IS_HCU', False):
            self.assertIs(H.around_mega_moe_buffer(original, moe), original.return_value)
        original.assert_called_once_with(moe)


if __name__ == '__main__':
    unittest.main()
