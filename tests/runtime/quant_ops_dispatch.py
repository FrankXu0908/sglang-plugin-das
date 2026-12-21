# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import torch
from hcu_sglang.layers.quantization import quant_ops as C
from lightop import op as O


class SmoothAsmDispatchTests(unittest.TestCase):
    def setUp(self):C._w8a8_smooth_asm_supported.cache_clear()
    def tearDown(self):C._w8a8_smooth_asm_supported.cache_clear()
    def args(self,m=17,n=128,k=256):
        return torch.ones(m,k,dtype=torch.int8),torch.ones(n,k,dtype=torch.int8).T,torch.ones(m,1),torch.ones(n,1)

    def test_empty_token_batch_returns_empty_output_without_launching_kernels(self):
        a,b,sa,sb=self.args(m=0,n=512,k=4096)
        for dtype in (torch.bfloat16,torch.float16):
            for bias,config in ((None,None),(torch.ones(512,dtype=dtype),[1,2,3])):
                with self.subTest(dtype=dtype,bias=bias is not None),patch.object(C,'_is_hcu',True),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('empty ASM launch')),patch.object(C.quant_ops,'triton_scaled_mm',side_effect=AssertionError('empty Triton launch')):
                    out=C.triton_scaled_mm(a,b,sa,sb,dtype,bias,config)
                    self.assertEqual(out.shape,(0,512));self.assertEqual(out.dtype,dtype);self.assertEqual(out.device,a.device)

    def test_architecture_probe_rejects_fatal_unsupported_or_unknown_and_caches(self):
        device=torch.device('cuda',0)
        for arch,result in [('gfx928',False),('gfx938:sramecc+',True),('',False)]:
            C._w8a8_smooth_asm_supported.cache_clear()
            with patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(gcnArchName=arch)) as props:
                self.assertEqual(C._w8a8_smooth_asm_supported(device),result);self.assertEqual(C._w8a8_smooth_asm_supported(device),result)
                self.assertEqual(props.call_count,1)
        C._w8a8_smooth_asm_supported.cache_clear()
        with patch.object(torch.cuda,'get_device_properties',side_effect=RuntimeError('probe')):
            self.assertFalse(C._w8a8_smooth_asm_supported(device))

    def test_source_slide_selection_and_complete_provider_contract(self):
        for m,n,tune in [(17,128,1),(240,768,1),(128,1536,1),(32,4096,9)]:
            a,b,sa,sb=self.args(m,n)
            out=torch.zeros(m,n,dtype=torch.bfloat16)
            with patch.object(C,'_is_hcu',True),patch.object(C,'_w8a8_smooth_asm_supported',return_value=True),patch.object(O,'gemm_w8a8_smooth_asm',return_value=out) as asm,patch.object(C.quant_ops,'triton_scaled_mm',side_effect=AssertionError('triton')):
                self.assertIs(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16),out)
            args=asm.call_args.args;self.assertIs(args[0],a);self.assertIs(args[1],b)
            self.assertEqual(args[4:],(None,torch.bfloat16,m,n,256,True,tune))

    def test_tuned_configuration_bias_partial_k_and_large_m_preserve_triton(self):
        variants=[(self.args(),torch.ones(128),None,0),(self.args(),None,[1,2,3],0),(self.args(k=128),None,None,1),(self.args(m=129,n=1536),None,None,0)]
        for (a,b,sa,sb),bias,config,direct in variants:
            kernel=Mock();kernel.return_value='triton'
            with patch.object(C,'_is_hcu',True),patch.object(C,'_w8a8_smooth_asm_supported',return_value=True),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('asm')),patch.object(C,'_lightop_triton_int8_mm',return_value=kernel),patch.object(C.quant_ops,'triton_scaled_mm',return_value='triton') as triton:
                self.assertEqual(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16,bias,config),'triton')
            self.assertEqual(kernel.call_count,direct);self.assertEqual(triton.call_count,1-direct)
            if direct:
                for received,expected in zip(kernel.call_args.args,(a,sa,b,sb,torch.bfloat16,config)):self.assertIs(received,expected)
            else:
                self.assertIs(triton.call_args.args[-2],bias);self.assertIs(triton.call_args.args[-1],config)

    def test_architecture_rejection_does_not_call_fatal_provider(self):
        a,b,sa,sb=self.args()
        with patch.object(C,'_is_hcu',True),patch.object(C,'_w8a8_smooth_asm_supported',return_value=False),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('fatal')),patch.object(C.quant_ops,'triton_scaled_mm',return_value='safe'):
            self.assertEqual(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16),'safe')

    def test_source_provider_exception_uses_original_triton_operands(self):
        a,b,sa,sb=self.args()
        with patch.object(C,'_is_hcu',True),patch.object(C,'_w8a8_smooth_asm_supported',return_value=True),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=RuntimeError('dispatch miss')),patch.object(C.quant_ops,'triton_scaled_mm',return_value='safe') as triton:
            self.assertEqual(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16),'safe')
        for received,expected in zip(triton.call_args.args[:4],[a,b,sa,sb]):self.assertIs(received,expected)

    def test_non_hcu_skips_asm(self):
        a,b,sa,sb=self.args()
        with patch.object(C,'_is_hcu',False),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('asm')),patch.object(C.quant_ops,'triton_scaled_mm',return_value='native'):
            self.assertEqual(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16),'native')

    def test_incomplete_k_tile_and_wider_than_16_tokens_skips_lightop_dispatcher(self):
        variants=[(192,None,None),(448,torch.ones(128),{'BLOCK_SIZE_M':16}),(320,torch.zeros(128),[1,2,3]),(128,None,None),(384,None,None)]
        for k,bias,config in variants:
            a,b,sa,sb=self.args(m=20,k=k);out=torch.zeros(20,128,dtype=torch.bfloat16);kernel=Mock(return_value=out)
            with patch.object(C,'_is_hcu',True),patch.object(C,'_lightop_triton_int8_mm',return_value=kernel),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('asm')),patch.object(C.quant_ops,'triton_scaled_mm',side_effect=AssertionError('dispatcher')):
                self.assertIs(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16,bias,config),out)
            self.assertEqual(kernel.call_count,1)
            for received,expected in zip(kernel.call_args.args,(a,sa,b,sb,torch.bfloat16,config)):self.assertIs(received,expected)
            self.assertEqual(len(kernel.call_args.args),6)
            self.assertTrue(bool((out==(bias.to(torch.bfloat16) if bias is not None else 0)).all()))

    def test_incomplete_k_tile_keeps_dispatcher_for_small_batches_complete_k_and_other_inputs(self):
        a,b,sa,sb=self.args(m=20,k=192);bias=torch.ones(128)
        variants=[(self.args(m=16,k=192),None,True,Mock()),(self.args(m=20,k=512),bias,True,Mock()),((a[None],b,sa,sb),None,True,Mock()),((a,b,sa,sb),None,False,Mock()),((a,b,sa,sb),None,True,None)]
        for (a,b,sa,sb),bias,hcu,kernel in variants:
            with patch.object(C,'_is_hcu',hcu),patch.object(C,'_lightop_triton_int8_mm',return_value=kernel),patch.object(C,'_w8a8_smooth_asm_supported',return_value=True),patch.object(O,'gemm_w8a8_smooth_asm',side_effect=AssertionError('asm')),patch.object(C.quant_ops,'triton_scaled_mm',return_value='dispatcher') as triton:
                self.assertEqual(C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16,bias),'dispatcher')
            if kernel is not None:kernel.assert_not_called()
            self.assertIs(triton.call_args.args[0],a)


if __name__=='__main__':unittest.main()
