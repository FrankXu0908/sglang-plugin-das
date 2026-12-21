from __future__ import annotations
import unittest
from unittest.mock import patch
import torch
from hcu_sglang.layers.quantization import quant_ops as C
from lightop import op as O


class SmoothAsmGpuTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5101)
        self.a=torch.randint(-100,101,(17,256),device='cuda',dtype=torch.int8)
        self.b=torch.randint(-31,32,(128,256),device='cuda',dtype=torch.int8).T
        self.sa=torch.linspace(.002,.01,17,device='cuda').reshape(17,1)
        self.sb=torch.linspace(.01,.1,128,device='cuda').reshape(128,1)
        self.assertTrue(C._is_hcu);self.assertTrue(C._w8a8_smooth_asm_supported(self.a.device))

    def reference(self,bias=None):
        out=(self.a.float()*self.sa)@(self.b.float()*self.sb.T)
        if bias is not None:out+=bias.float()
        return out.to(torch.bfloat16)

    def test_actual_small_m_asm_selected_and_numerically_correct(self):
        with patch.object(O,'gemm_w8a8_smooth_asm',wraps=O.gemm_w8a8_smooth_asm) as asm,patch.object(C.quant_ops,'triton_scaled_mm',wraps=C.quant_ops.triton_scaled_mm) as triton:
            out=C.triton_scaled_mm(self.a,self.b,self.sa,self.sb,torch.bfloat16)
        torch.cuda.synchronize();self.assertEqual(asm.call_count,1);self.assertEqual(triton.call_count,0)
        torch.testing.assert_close(out,self.reference(),rtol=.025,atol=.025)

    def test_bias_keeps_actual_triton_backend_and_fused_value(self):
        bias=torch.linspace(-.5,.5,128,device='cuda',dtype=torch.bfloat16)
        with patch.object(O,'gemm_w8a8_smooth_asm',wraps=O.gemm_w8a8_smooth_asm) as asm,patch.object(C.quant_ops,'triton_scaled_mm',wraps=C.quant_ops.triton_scaled_mm) as triton:
            out=C.triton_scaled_mm(self.a,self.b,self.sa,self.sb,torch.bfloat16,bias)
        torch.cuda.synchronize();self.assertEqual(asm.call_count,0);self.assertEqual(triton.call_count,1)
        torch.testing.assert_close(out,self.reference(bias),rtol=.025,atol=.025)

    def test_real_asm_graph_replay_reads_scale_updates(self):
        for _ in range(3):C.triton_scaled_mm(self.a,self.b,self.sa,self.sb,torch.bfloat16)
        torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=C.triton_scaled_mm(self.a,self.b,self.sa,self.sb,torch.bfloat16)
        for factor in [.5,1.75]:
            self.sa.mul_(factor);self.sb.mul_(factor)
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(out,self.reference(),rtol=.025,atol=.025)

    def test_incomplete_k_tile_and_wider_than_16_tokens_is_finite_and_correct(self):
        """Hy3 at TP8: the shared expert's down projection is N=4096, K=192 (1536 / 8); lightop's ASM kernel is wrong
        for incomplete 256-wide K tiles over batch widths that depend on N. (N, K, M, calls of the ASM kernel)"""
        points=[(4096,192,m,0) for m in (17,20,24,32)]+[(4096,320,24,0),(4096,448,24,0),(2048,192,64,0),(1024,384,64,0),(1536,192,96,0),(4096,512,20,1)]
        for n,k,m,asm_calls in points:
            a=torch.randint(-100,101,(m,k),device='cuda',dtype=torch.int8)
            b=torch.randint(-31,32,(n,k),device='cuda',dtype=torch.int8).T
            sa=torch.linspace(.002,.01,m,device='cuda').reshape(m,1)
            sb=torch.linspace(.001,.01,n,device='cuda').reshape(n,1)
            with self.subTest(n=n,k=k,m=m),patch.object(O,'gemm_w8a8_smooth_asm',wraps=O.gemm_w8a8_smooth_asm) as asm:
                out=C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16)
            torch.cuda.synchronize()
            self.assertEqual(asm.call_count,asm_calls)
            self.assertTrue(bool(torch.isfinite(out).all()),'N=%d K=%d M=%d: %d of %d values not finite'%(n,k,m,int((~torch.isfinite(out)).sum()),out.numel()))
            torch.testing.assert_close(out,((a.float()*sa)@(b.float()*sb.T)).to(torch.bfloat16),rtol=.025,atol=.025)

    def test_incomplete_k_tile_triton_path_replays_in_a_graph(self):
        a=torch.randint(-100,101,(20,192),device='cuda',dtype=torch.int8)
        b=torch.randint(-31,32,(4096,192),device='cuda',dtype=torch.int8).T
        sa=torch.linspace(.002,.01,20,device='cuda').reshape(20,1)
        sb=torch.linspace(.001,.01,4096,device='cuda').reshape(4096,1)
        for _ in range(3):C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16)
        torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=C.triton_scaled_mm(a,b,sa,sb,torch.bfloat16)
        for factor in [.5,1.75]:
            sa.mul_(factor);sb.mul_(factor)
            graph.replay();torch.cuda.synchronize()
            self.assertTrue(bool(torch.isfinite(out).all()))
            torch.testing.assert_close(out,((a.float()*sa)@(b.float()*sb.T)).to(torch.bfloat16),rtol=.025,atol=.025)


if __name__=='__main__':unittest.main()