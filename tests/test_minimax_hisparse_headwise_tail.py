import os
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Head-wise planning requires PyTorch") from exc


class TestHeadwiseTail(unittest.TestCase):
    def test_unequal_heads_partial_pages_and_padding(self):
        for width in (8, 7, 6, 4):
            with self.subTest(width=width):
                self._tail_case(width)

    def _tail_case(self, width):
        interpreter = os.getenv("TRITON_INTERPRET") == "1"
        if not interpreter and not (torch.version.hip and torch.cuda.is_available()):
            self.skipTest("Requires HIP or TRITON_INTERPRET=1")
        from hcu_sglang.layers.attention.minimax_hisparse_plan import stage_headwise_tail

        dev = "cpu" if interpreter else "cuda"
        budget = 32768
        prefixes = [31, 32, 124, 127, 128, 129, 110003, 200001, 67]
        n = len(prefixes)
        batch = torch.arange(1, n + 1, device=dev)
        batch[-1] = 1
        real = torch.tensor([n - 1], device=dev, dtype=torch.int32)
        ends = torch.tensor(prefixes, dtype=torch.int32)[:, None] + torch.arange(1, width + 1, dtype=torch.int32)
        device = torch.zeros((n + 1, budget + 128), dtype=torch.int64)
        top = torch.full((n * width, 4, 16), -1, dtype=torch.int32)
        indices = torch.full((n, width, 4, 2048), -1, dtype=torch.int32)
        k = torch.full((n * 1024, 4, 128), 11, dtype=torch.uint8)
        v = torch.full_like(k, 21)
        for row in range(n - 1):
            src = row * 1024 + 896
            device[row + 1, budget:budget+width] = torch.arange(src, src + width)
            for step in range(width):
                for h in range(4):
                    k[src+step, h] = row * 19 + h + step
                    v[src+step, h] = 249 - row * 19 - h - step
        expected_k, expected_v = k.clone(), v.clone()
        for row, prefix in enumerate(prefixes):
            for step in range(width):
                pos = prefix + step
                for h in range(4):
                    dst = row * 1024 + (1 + h + pos // 128 - prefix // 128) * 128 + pos % 128
                    for q in range(step, width):
                        ix = (q + h + pos // 128) % 16
                        top[row*width+q, h, ix] = pos // 128
                        indices[row, q, h, ix * 128 + pos % 128] = dst
                    if row < n - 1 and prefix % 32:
                        source = device[row+1, budget+step]
                        expected_k[dst, h] = k[source, h]
                        expected_v[dst, h] = v[source, h]
        k, v = k.to(dev), v.to(dev)
        args = (batch, real, top.to(dev).permute(1, 0, 2), ends.to(dev).flatten(),
                device.to(dev), budget, indices.to(dev), k, v)
        stage_headwise_tail(*args, width=width)
        if not interpreter:
            k.copy_(torch.full_like(k, 3))
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    stage_headwise_tail(*args, width=width)
                k.fill_(11)
                for row in range(n - 1):
                    src = row * 1024 + 896
                    k[src:src+width].copy_(expected_k[src:src+width])
                graph.replay()
            torch.cuda.current_stream().wait_stream(stream)
        self.assertTrue(torch.equal(k.cpu(), expected_k))
        self.assertTrue(torch.equal(v.cpu(), expected_v))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "Requires gfx938")
    def test_headwise_plan_respects_group_boundaries(self):
        for width in (8, 7, 6, 4):
            with self.subTest(width=width):
                self._group_case(width)

    def _group_case(self, width):
        from unittest.mock import patch
        from hcu_sglang.layers.attention.minimax_hisparse_plan import pack_verify_plan, stage_headwise_tail

        budget, stride = 49152, 49152 + 128
        reqs = torch.tensor([1, 2, 3, 1], device="cuda")
        real = torch.tensor([3], device="cuda", dtype=torch.int32)
        host = torch.arange(4 * 204800, device="cuda").view(4, -1) + 128
        slots = torch.arange(4 * stride, device="cuda").view(4, -1) + 128
        tags = torch.full((4, 1536), -1, dtype=torch.int64, device="cuda")
        pages = torch.full((16, 1600), -1, dtype=torch.int32, device="cuda")
        prefix = torch.tensor([200000, 110003, 199805, 78], dtype=torch.int32, device="cuda")
        ends = (prefix[:, None] + torch.arange(1, width + 1, dtype=torch.int32, device="cuda")).flatten()
        ids = torch.full((4 * width, 4, 16), -1, device="cuda", dtype=torch.int32)
        ids[:, :, 0] = ((ends - 1) // 128)[:, None]
        ids[:, :, 1] = (prefix.repeat_interleave(width) // 128)[:, None]
        ids[:, :, 2:6] = torch.arange(16, device="cuda").view(4, 4)
        top = ids.permute(1, 0, 2)
        k = torch.randint(0, 256, (4 * stride + 128, 4, 128), device="cuda", dtype=torch.uint8)
        v = torch.randint_like(k, high=256)
        with patch.dict(os.environ, {"M31_HISPARSE_HIP_STABLE_PLAN": "1", "M31_HISPARSE_REAL_HEADWISE": "1"}):
            plan = pack_verify_plan(reqs, real, top, ends, host, slots, tags, budget, pages,
                                    direct_verify_indices=True, headwise=True, width=width)
            stage_headwise_tail(reqs, real, top, ends, slots, budget, plan.indices, k, v, width=width)
        groups = plan.indices.view(-1, 32)
        self.assertTrue(torch.all((groups == -1) | (groups == groups[:, :1] + torch.arange(32, device="cuda"))))
        self.assertTrue(torch.all(plan.indices[-1] == -1))
        for i in range(3):
            for step in range(width):
                src = slots[reqs[i], budget + step]
                off = (int(prefix[i]) + step) % 128
                dst = plan.indices[i, step, :, off].long()
                self.assertTrue(torch.all(dst > 0))
                self.assertTrue(torch.all((dst == src) == (int(prefix[i]) % 32 == 0)))
                for buf in (k, v):
                    self.assertTrue(torch.equal(buf[dst, torch.arange(4, device="cuda")], buf[src]))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "Requires gfx938")
    def test_wide_stable_slots_and_replay(self):
        for width in (8, 7, 6, 4):
            with self.subTest(width=width):
                self._replay_case(width)

    def _replay_case(self, width):
        from unittest.mock import patch
        from hcu_sglang.layers.attention.minimax_hisparse_plan import pack_verify_plan

        budget = 384 * 128
        stride = budget + 128
        reqs = torch.tensor([1, 1], device="cuda")
        real = torch.tensor([1], dtype=torch.int32, device="cuda")
        host = torch.arange(2 * 131072, device="cuda").view(2, -1) + 128
        device = torch.arange(2 * stride, device="cuda").view(2, -1) + 128
        tags = torch.full((2, 4 * 384), -1, dtype=torch.int64, device="cuda")
        pages = torch.full((8, 1024), -1, dtype=torch.int32, device="cuda")
        ends = torch.arange(1, 2 * width + 1, device="cuda", dtype=torch.int32) + 110000
        choices = torch.arange(4 * 2 * width * 16, dtype=torch.int32, device="cuda").view(4, 2 * width, 16)
        ids = choices.clone()

        def plan():
            return pack_verify_plan(reqs, real, ids, ends, host, device, tags,
                                    budget, pages, direct_verify_indices=True, headwise=True, width=width)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch.dict(os.environ, {"M31_HISPARSE_HIP_STABLE_PLAN": "1", "M31_HISPARSE_REAL_HEADWISE": "1"}):
            with torch.cuda.stream(stream):
                ids.copy_(choices % (16 * width))
                plan()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = plan()
                for logical, expected in ((128, 128), (256, 128), (0, 0), (256, 0), (384, 128)):
                    ids.copy_(choices % (16 * width) + logical)
                    graph.replay()
                    self.assertEqual(out.miss_count.cpu().tolist(), [min(expected, 16 * width)] * 4 + [0] * 4)
                    self.assertTrue(torch.all(out.indices[1] == -1))
                    for head in range(4):
                        indices = out.indices[0, :, head, ::128].flatten().long()
                        self.assertTrue(torch.all(indices >= device[1, 0]))
                        self.assertTrue(torch.all(indices < device[1, budget]))
                        hot = (indices - device[1, 0]) // 128
                        self.assertTrue(torch.equal(tags[1].view(4, -1)[head, hot], ids[head, :width].flatten().long()))
                    if logical == 256 and width == 8:
                        self.assertTrue(torch.all(hot >= 256))
        torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    unittest.main()
