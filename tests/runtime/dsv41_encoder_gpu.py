from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "explicit GPU opt-in required")
class EncoderKernelGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat
        bootstrap_aiter_compat()
        from hcu_sglang.environ import register_envs
        register_envs()
        from hcu_sglang.multimodal.dsv41 import vit, vit_graph
        cls.torch, cls.vit, cls.graph = torch, vit, vit_graph
        if not torch.cuda.is_available():
            raise RuntimeError("GPU opt-in requires a working device")

    def test_residual_norm_matches_bf16_add_then_fp32_norm(self):
        torch = self.torch
        norm = self.vit._VisionRMSNorm(128, fused=True).cuda()
        for rows in [1, 7, 33]:
            x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
            residual = torch.randn_like(x)
            actual, summed = norm.forward_add(x, residual)
            reference = (x + residual).float()
            expected = (reference * torch.rsqrt(reference.square().mean(-1, keepdim=True) + 1e-6) * norm.weight).to(x.dtype)
            torch.testing.assert_close(summed, x + residual, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_rotary_accepts_strided_qkv_and_replays_changed_inputs(self):
        torch = self.torch
        packed = torch.randn(7, 3 * 2 * 32, device="cuda", dtype=torch.bfloat16)
        q, k, _ = [part.reshape(7, 2, 32) for part in packed.chunk(3, dim=-1)]
        cos, sin = self.vit.get_vision_cos_sin(1, 7, 16, 10000)
        cos, sin = cos.cuda(), sin.cuda()
        for _ in range(3):
            self.vit._apply_rotary_triton(q, k, cos, sin)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_q, out_k = self.vit._apply_rotary_triton(q, k, cos, sin)
        for shift in [0., 1.5]:
            packed.add_(shift)
            graph.replay()
            torch.testing.assert_close(out_q, self.vit.apply_rotary(q, cos, sin), rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(out_k, self.vit.apply_rotary(k, cos, sin), rtol=1e-2, atol=1e-2)

    def test_bucket_graph_replays_current_inputs_rope_and_boundaries(self):
        torch, vit = self.torch, self.vit
        class Tower:
            rope_dim = 16
            patch_shape = (32,)
            patch_embed = S(proj=torch.nn.Linear(32, 64, device="cuda", dtype=torch.bfloat16))
            output_proj = torch.nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16)
            norm = vit._VisionRMSNorm(64, fused=True).cuda()

            def _packed_cos_sin(self, grids, device):
                tables = [vit.get_vision_cos_sin(h, w, self.rope_dim, 10000) for h, w in grids]
                return tuple(torch.cat([table[i] for table in tables]).to(device) for i in [0, 1])

            def _forward_layers(self, patches, cos, sin, metadata):
                q = self.patch_embed.proj(patches).reshape(-1, 2, 32)
                rotated, _ = vit._apply_rotary_triton(q, q, cos, sin)
                boundary = metadata.seq_lens[0].to(patches.dtype)
                return self.output_proj(self.norm(rotated.flatten(1))) + boundary

            def _forward_eager(self, patches, grids):
                cos, sin = self._packed_cos_sin(grids, patches.device)
                return self._forward_layers(patches, cos, sin, S(seq_lens=torch.tensor([h*w for h, w in grids], device=patches.device)))

        with patch.dict(os.environ, {"SGLANG_DSV41_VIT_CUDA_GRAPH_BUCKET_PATCHES": "16", "SGLANG_DSV41_VIT_CUDA_GRAPH_MAX_PATCHES": "16", "SGLANG_DSV41_VIT_CUDA_GRAPH_WARMUP_PACKS": "2:16"}):
            tower = Tower()
            runner = self.graph.DeepseekV41ViTCudaGraphRunner(tower)
            with torch.no_grad():
                runner.warmup()
                self.assertIn((2, 16), runner.graphs)
                for grids in [[(2, 3), (1, 3)], [(1, 2), (2, 3)]]:
                    patches = torch.randn(sum(h*w for h, w in grids), 32, device="cuda", dtype=torch.bfloat16)
                    actual = runner.run(patches, grids).clone()
                    expected = tower._forward_eager(patches, grids)
                    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
