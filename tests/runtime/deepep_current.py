# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang.layers.moe import deepep_current as D

class DeepEPCurrentTests(unittest.TestCase):
    def test_int8_dispatch_retains_vendor_contract_through_adapter(self):
        calls = []
        packet = (object(), object(), object(), object(), object())
        class Buffer:
            def low_latency_dispatch(self, *args, **kwargs):
                raise AssertionError("INT8 entered upstream FP8 bridge")
        def native(buffer, *args, **kwargs):
            calls.append((buffer, args, kwargs))
            return packet
        Buffer.low_latency_dispatch._hcu_quant_type_dispatch = native
        buffer = Buffer()
        worker = SimpleNamespace(
            runner_backend=object(),
            quant_config={"hcu_w8a8_int8_dispatch": True}, use_fp8=True,
            use_nvfp4=False, return_recv_hook=False,
            num_max_dispatch_tokens_per_rank=128, comm_experts=192,
            _get_buffer=lambda topk, quant_group_size: buffer,
            _get_npu_mxfp_quantization_kwargs=lambda _: {},
        )
        x, ids, weights = torch.ones(1, 4096), torch.zeros(1, 8), torch.ones(1, 8)
        with patch.object(D, "_DEEPEP_LL_DISPATCH_USES_QUANT_TYPE", True), patch.object(
            D, "_deepep_precompile_tp_barrier"
        ), patch.object(D, "_is_hcu", True), patch.object(D, "use_groupgemm", True), patch.object(
            D, "_hcu_deepgemm_is_selected", return_value=True
        ) as selected:
            D._DeepEPDispatcherImplLowLatency._dispatch_core(worker, x, ids, weights)
        selected.assert_called_once_with(worker.runner_backend)
        self.assertIs(calls[0][0], buffer)
        self.assertIs(calls[0][1][0], x)
        self.assertIs(calls[0][1][2], weights)
        self.assertEqual(calls[0][2]["quant_type"], 1)
        self.assertFalse(calls[0][2]["fp8_round_scale"])

    def test_vendor_abi_keeps_weights_quant_type_and_scale_contract(self):
        x=torch.ones(2,8);ids=torch.tensor([[0,1],[1,0]]);weights=torch.full((2,2),.5);seen=[]
        def dispatch(**kw):seen.append(kw);return kw
        b=SimpleNamespace(low_latency_dispatch=dispatch)
        with patch.object(D,'_DEEPEP_LL_DISPATCH_USES_QUANT_TYPE',True):
            for fp8,ue8m0,qt,group in [(False,False,0,0),(True,False,2,0),(True,True,3,128)]:
                out=D._low_latency_dispatch_compat(b,x,ids,weights,128,256,use_fp8=fp8,use_nvfp4=False,input_global_scale=None,round_scale=False,use_ue8m0=ue8m0,async_finish=True,return_recv_hook=False)
                self.assertIs(out['x'],x);self.assertIs(out['topk_weight'],weights);self.assertEqual(out['quant_type'],qt);self.assertEqual(out['quant_group_size'],group)
            with self.assertRaises(RuntimeError):D._low_latency_dispatch_compat(b,x,ids,weights,128,256,use_fp8=False,use_nvfp4=True,input_global_scale=None,round_scale=False,use_ue8m0=False,async_finish=True,return_recv_hook=False)

    def test_channel_fp8_dispatch_requests_per_token_scales_through_bridge(self):
        calls = []
        packet = (object(), object(), object(), object(), object())
        buffer = SimpleNamespace(low_latency_dispatch=lambda *args, **kwargs: calls.append(kwargs) or packet)
        worker = SimpleNamespace(
            runner_backend=object(),
            quant_config={"hcu_legacy_groupgemm": True}, use_fp8=True,
            use_nvfp4=False, return_recv_hook=False,
            num_max_dispatch_tokens_per_rank=128, comm_experts=192,
            _get_buffer=lambda topk, quant_group_size: buffer,
            _get_npu_mxfp_quantization_kwargs=lambda _: {},
        )
        with patch.object(D, "_DEEPEP_LL_DISPATCH_USES_QUANT_TYPE", False), patch.object(
            D, "_deepep_precompile_tp_barrier"
        ), patch.object(D, "_is_hcu", True):
            D._DeepEPDispatcherImplLowLatency._dispatch_core(
                worker, torch.ones(1, 4096), torch.zeros(1, 8), torch.ones(1, 8)
            )
        self.assertEqual(calls[0]["quant_group_size"], 0)
        self.assertTrue(calls[0]["use_fp8"])
        self.assertFalse(calls[0]["use_ue8m0"])

    def test_hcu_deepgemm_requires_selected_backend_and_non_slimquant(self):
        for available,selected,quant,expected in [(True,True,'compressed-tensors',True),(True,False,'compressed-tensors',False),(False,True,'compressed-tensors',False),(True,True,'slimquant_w4a8_marlin',False)]:
            with patch.object(D,'_hcu_deepgemm_available',available),patch.object(D,'get_moe_runner_backend',return_value=SimpleNamespace(is_deep_gemm=lambda:selected)),patch.object(D,'get_model',return_value=SimpleNamespace(quantization=quant)):
                self.assertEqual(D._hcu_deepgemm_is_selected(),expected)

    def test_public_dispatcher_selects_owned_normal_and_low_latency(self):
        from sglang.srt.plugins.hook_registry import HookRegistry
        import sglang.srt.layers.moe.token_dispatcher.deepep as native
        HookRegistry.reset();D.register_hooks();HookRegistry.apply_hooks()
        layer=object.__new__(native.DeepEPDispatcher);layer.deepep_mode=D.DeepEPMode.AUTO;layer._normal_dispatcher=object();layer._low_latency_dispatcher=object();layer._active_dispatcher=None
        with patch.object(D,'get_is_extend_in_batch',return_value=True):self.assertIs(layer._get_impl(),layer._normal_dispatcher)
        with patch.object(D,'get_is_extend_in_batch',return_value=False):self.assertIs(layer._get_impl(),layer._low_latency_dispatcher)
        self.assertIs(D.DeepEPLLDispatchOutput,native.DeepEPLLDispatchOutput)

    def test_target_and_draft_reserve_one_buffer_for_max_layout(self):
        resources=SimpleNamespace(buffers={});group=SimpleNamespace(size=lambda:4)
        def hint(tokens,hidden,ranks,experts,num_topk=8,quant_group_size=0):return tokens*hidden*experts*num_topk
        with patch.object(D,'get_resources',return_value=resources),patch.object(D.Buffer,'get_low_latency_rdma_size_hint',side_effect=hint):
            D.DeepEPBuffer.register_low_latency_layout(group,128,64,256,8);state=D.DeepEPBuffer._state();size=state.low_latency_rdma_bytes
            D.DeepEPBuffer.register_low_latency_layout(group,128,64,64,4)
            self.assertIs(D.DeepEPBuffer._state(),state);self.assertEqual(state.low_latency_rdma_bytes,size);self.assertEqual(state.low_latency_num_qps,64)


    def test_shared_buffer_transitions_are_atomic(self):
        resources = SimpleNamespace(buffers={})
        group = SimpleNamespace(size=lambda: 2)
        buffer = SimpleNamespace(low_latency_mode=True, num_rdma_bytes=4096, clean_low_latency_buffer=Mock())
        mode = D.DeepEPMode
        B = D.DeepEPBuffer
        with (
            patch.object(D, "get_resources", return_value=resources),
            patch.object(D, "_is_hcu", True),
            patch.object(D, "_DEEPEP_LL_CLEAN_ACCEPTS_NUM_TOPK", True),
            patch.object(D.Buffer, "get_low_latency_rdma_size_hint", return_value=2048) as hint,
        ):
            state = B._state()
            state.__dict__.update(
                buffer=buffer, group=group, group_size=2, hidden_size=64, num_experts=16,
                num_topk=2, num_max_dispatch_tokens_per_rank=32,
                num_qps_per_rank=8, deepep_mode=mode.AUTO, normal_hidden_bytes=128,
            )
            a = B.get_low_latency_layout()
            b = a._replace(topk=3, quant_group_size=128)
            B.transition_dispatch_state(mode.LOW_LATENCY, a)
            buffer.clean_low_latency_buffer.assert_not_called()
            B.transition_dispatch_state(mode.NORMAL)
            B.transition_dispatch_state(mode.NORMAL)
            B.get_deepep_buffer(group, 64, 2, mode.AUTO, 32, 8, 1, dispatch_mode=mode.NORMAL)
            self.assertEqual(B.get_low_latency_layout(), a)
            buffer.clean_low_latency_buffer.assert_not_called()
            B.transition_dispatch_state(mode.LOW_LATENCY, b)
            B.transition_dispatch_state(mode.LOW_LATENCY, b)
            hint.assert_called_once_with(32, 64, 2, 16, num_topk=3, quant_group_size=128)
            buffer.clean_low_latency_buffer.assert_called_once_with(32, 64, 16, num_topk=3, quant_group_size=128)
            self.assertEqual(B.get_low_latency_layout(), b)
            for next_layout in (b._replace(topk=5), a):
                buffer.clean_low_latency_buffer.reset_mock()
                B.transition_dispatch_state(mode.LOW_LATENCY, next_layout)
                buffer.clean_low_latency_buffer.assert_called_once()
            B.transition_dispatch_state(mode.NORMAL)
            buffer.clean_low_latency_buffer.reset_mock()
            B.transition_dispatch_state(mode.LOW_LATENCY, a)
            buffer.clean_low_latency_buffer.assert_called_once_with(32, 64, 16, num_topk=2)
            hint.return_value = 8192
            with self.assertRaises(RuntimeError):
                B.transition_dispatch_state(mode.LOW_LATENCY, b)
            self.assertEqual(B.get_low_latency_layout(), a)
            hint.return_value = 2048
            buffer.clean_low_latency_buffer.side_effect = RuntimeError("native clean failed")
            B.transition_dispatch_state(mode.NORMAL)
            with self.assertRaisesRegex(RuntimeError, "native clean failed"):
                B.transition_dispatch_state(mode.LOW_LATENCY, b)
            self.assertEqual(B.get_low_latency_layout(), a)
            self.assertEqual(state.dispatch_mode, D.DeepEPDispatchMode.NORMAL)
            state.rail_only = True
            with self.assertRaisesRegex(RuntimeError, "normal"):
                B.transition_dispatch_state(mode.NORMAL)


if __name__ == "__main__":
    unittest.main()
