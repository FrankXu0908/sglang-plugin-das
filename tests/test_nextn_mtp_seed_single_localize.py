# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.runtime.glm52_cpu_support import isolated_runtime


class NextNSeedTests(unittest.TestCase):
    def test_initial_ifb_extend_maps_selected_row_once(self):
        topk = torch.full((28, 2051), -1, dtype=torch.int32)
        logical = torch.arange(28, dtype=torch.int32)
        topk[-1, :28] = logical
        seed = torch.empty_like(topk[:1])
        slots = logical + 256
        hidden = torch.ones(28, 1)
        mode = NS(is_extend=lambda **kw: True, is_idle=lambda: False)
        batch = NS(
            forward_mode=mode,
            reuse_dsa_topk_indices=False,
            spec_info=NS(
                hidden_states=hidden,
                dsa_seed_topk_capture=seed,
                dsa_seed_topk_select=torch.tensor([27]),
            ),
        )

        def prepare(rows, forward_mode):
            self.assertIs(forward_mode, mode)
            result = rows.clone()
            valid = rows != -1
            result[valid] = slots.index_select(0, rows[valid].long())
            return result

        backend = NS(prepare_mtp_seed_indices=Mock(side_effect=prepare))
        context = NS(
            get_token_to_kv_pool=lambda: None, get_attn_backend=lambda: backend
        )
        mha = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha"
        modules = {
            "sglang.srt.model_executor.forward_context": context,
            "sglang.srt.model_executor.forward_batch_info": NS(
                ForwardMode=NS(EXTEND=mode)
            ),
            mha: NS(resolve_attn_backend=lambda batch: backend),
        }
        with isolated_runtime() as rt, patch.dict("sys.modules", modules):
            rt.nextn.D.get_disagg = lambda: NS(disaggregation_mode="null")
            rt.nextn.P.is_cp_active = lambda batch: False
            rt.nextn.P.cp_gather_after_forward = self.fail
            attention = rt.root / "hcu_sglang/layers/attention"
            rt.load(
                "hcu_sglang.layers.attention.current_dsa.forward_batch_utils",
                attention / "current_dsa/forward_batch_utils.py",
            )
            share = rt.load(
                "hcu_sglang.layers.attention.index_topk_share",
                attention / "index_topk_share.py",
            )
            native = rt.nextn.N
            native.IndexTopKShareState = share.IndexTopKShareState
            native.torch = torch
            native._is_npu = native._is_cuda = False
            native.ExitStack = ExitStack
            native.BumpAllocator = Mock()
            native.ReplicatedLinear = torch.nn.Linear
            native.get_parallel = lambda: NS(enable_dsa_cache_layer_split=False)
            native.get_global_expert_distribution_recorder = lambda: NS(
                disable_this_region=nullcontext
            )
            native.residual_batch = Mock()
            model = NS(
                rot_weight=None,
                enorm=torch.nn.Identity(),
                hnorm=torch.nn.Identity(),
                eh_proj=torch.nn.Identity(),
                decoder=Mock(return_value=(hidden, topk)),
                shared_head=NS(norm=None),
                hcu_native_draft_topk_seed=True,
            )
            rt.nextn.forward(model, None, None, batch, input_embeds=hidden)

        backend.prepare_mtp_seed_indices.assert_called_once()
        torch.testing.assert_close(seed[0, :28], slots)
        self.assertTrue((seed[0, 28:] == -1).all())
        torch.testing.assert_close(topk[-1, :28], logical)


if __name__ == "__main__":
    unittest.main()
