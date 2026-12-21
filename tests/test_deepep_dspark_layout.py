import runpy
import unittest
from pathlib import Path

import torch

_MODULE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/moe/dspark_layout.py"
remap = runpy.run_path(str(_MODULE))["remap_draft_routes"]


class DSparkLayoutTest(unittest.TestCase):
    def test_owner_and_local_id(self):
        for width in (8, 10):
            original = torch.arange(width * 16).view(-1, 1).expand(-1, 3)
            weights = torch.rand(original.shape)
            ids, w = remap(original, weights, width, 26, 6)
            self.assertTrue(torch.equal(ids[:, :3] // 26, original // width))
            self.assertTrue(torch.equal(ids[:, :3] % 26, original % width))
            self.assertTrue(torch.equal(w[:, :3], weights))
            self.assertTrue((ids[:, 3:] == -1).all())
            self.assertFalse(torch.count_nonzero(w[:, 3:]))
            self.assertTrue(ids.is_contiguous() and w.is_contiguous())

    def test_invalid_routes_and_empty_rank(self):
        for n in (0, 1, 5, 80):
            ids = torch.full((n, 3), -1, dtype=torch.int64)
            mapped, weights = remap(ids, torch.zeros(n, 3), 10, 26, 6)
            self.assertEqual(tuple(mapped.shape), (n, 6))
            self.assertTrue((mapped == -1).all())
            self.assertFalse(torch.count_nonzero(weights))

    def test_incompatible_topk(self):
        with self.assertRaises(ValueError):
            remap(torch.zeros(4, 4), torch.zeros(4, 4), 10, 26, 6)
