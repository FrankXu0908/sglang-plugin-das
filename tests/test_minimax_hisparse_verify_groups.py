import os
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("FP8 verification groups require PyTorch") from exc


class TestHiSparseVerifyGroups(unittest.TestCase):
    def test_mixed_history_and_scratch(self):
        interpreter = os.getenv("TRITON_INTERPRET") == "1"
        if not interpreter and not (torch.version.hip and torch.cuda.is_available()):
            self.skipTest("Set TRITON_INTERPRET=1 for the CPU planner check")
        from hcu_sglang.layers.attention.minimax_hisparse_plan import pack_verify_plan

        device = "cpu" if interpreter else "cuda"
        page, width, heads, top = 128, 8, 4, 16
        budget = page * width * heads * top
        prefixes = torch.tensor([31, 32, 33, 124, 128, 129, 257, 63], device=device)
        batch = len(prefixes)
        real = torch.tensor([batch - 1], dtype=torch.int32, device=device)
        reqs = torch.arange(1, batch + 1, device=device)
        reqs[-1] = reqs[0]
        host = torch.arange((batch + 1) * 512, device=device).view(batch + 1, 512) + page
        stride = budget + page
        slots = torch.arange((batch + 1) * stride, device=device).view(batch + 1, stride) + page
        tags = torch.full((batch + 1, 512), -1, dtype=torch.long, device=device)
        ends = torch.empty((batch, width), dtype=torch.int32, device=device)
        blocks = torch.full((batch, width, heads, top), -1, dtype=torch.int32, device=device)
        indices = torch.empty((batch, width, heads, top * page), dtype=torch.int32, device=device)

        def update():
            ends.copy_(prefixes[:, None] + torch.arange(1, width + 1, device=device))
            blocks[:, :, :, 0] = ((ends - 1) // page).unsqueeze(-1)
            blocks[:, :, :, 1] = (prefixes // page)[:, None, None]
            tags.fill_(-1)

        def plan():
            return pack_verify_plan(
                reqs, real, blocks.view(-1, heads, top).permute(1, 0, 2),
                ends.flatten(), host, slots, tags, budget, indices_output=indices,
                direct_verify_indices=True,
            )

        def check(p):
            self.assertEqual(p.indices.data_ptr(), indices.data_ptr())
            groups = p.indices.view(-1, 32)
            offsets = torch.arange(32, device=device)
            expected = groups[:, :1] + offsets
            self.assertTrue(torch.all((groups == -1) | (groups == expected)).item())
            self.assertFalse(torch.any((groups[:, :-1] < 0) & (groups[:, 1:] >= 0)).item())
            self.assertTrue(torch.all(p.indices[-1] == -1).item())
            self.assertEqual(int(p.verify_count[-1]), 0)
            for i in range(batch - 1):
                prefix = int(prefixes[i])
                source = slots[reqs[i], budget:budget + width]
                count = int(p.verify_count[i])
                if prefix % 32:
                    self.assertEqual(count, width)
                    self.assertTrue(torch.equal(p.verify_src[i, :count], source))
                    expected_tail = p.verify_dst[i, :count]
                else:
                    self.assertEqual(count, 0)
                    expected_tail = source
                for j in range(width):
                    actual = p.indices[i, j, :, (prefix + j) % page]
                    self.assertTrue(torch.all(actual == expected_tail[j]).item())
                    end = (prefix + j) % page + 1
                    self.assertTrue(torch.all(p.indices[i, j, :, end:page] == -1).item())

        update()
        check(plan())
        if not interpreter:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = plan()
        for step in (1, 3, 28):
            prefixes.add_(step)
            update()
            if interpreter:
                check(plan())
            else:
                graph.replay()
                check(captured)


if __name__ == "__main__":
    unittest.main()
