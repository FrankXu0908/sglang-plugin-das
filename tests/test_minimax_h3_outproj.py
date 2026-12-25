from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_outproj


class TestMiniMaxH3OutProj(unittest.TestCase):
    def test_only_backbone_outproj_uses_provider(self):
        out_proj = SimpleNamespace(weight=object(), _hcu_minimax_h3_outproj=True)
        other = SimpleNamespace(weight=out_proj.weight)
        original = Mock(return_value="original")
        method = object()
        x = object()
        apply = minimax_h3.around_unquantized_linear_apply
        with patch.object(minimax_h3_outproj, "try_outproj", return_value="fast") as provider:
            self.assertEqual(apply(original, method, out_proj, x), "fast")
            provider.assert_called_once_with(x, out_proj.weight, None)
            original.assert_not_called()
            self.assertEqual(apply(original, method, other, x), "original")
            provider.assert_called_once()
            original.assert_called_once_with(method, other, x, None)
            provider.return_value = None
            bias = object()
            self.assertEqual(apply(original, method, out_proj, x, bias=bias), "original")
            original.assert_called_with(method, out_proj, x, bias)

    def test_fallback_before_loading_provider(self):
        x = torch.empty((27312, 3584), device="meta", dtype=torch.bfloat16)
        w = torch.empty((5376, 3584), device="meta", dtype=torch.bfloat16)
        with patch.object(minimax_h3_outproj, "_load_library") as load:
            for a, b, bias in (
                (x, w, None),
                (x[:9456], w, None),
                (x[:18368], w, None),
                (x[:27199], w, None),
                (x, w[:2048], None),
                (x, w, object()),
                (x.float(), w, None),
            ):
                self.assertIsNone(minimax_h3_outproj.try_outproj(a, b, bias))
            load.assert_not_called()

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    def test_gfx936_dispatch(self):
        if minimax_h3_outproj.get_gcn_arch(0).split(":")[0] != "gfx936":
            self.skipTest("requires gfx936")
        with torch.no_grad():
            x = torch.randn((32768, 3584), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((5376, 3584), device="cuda", dtype=torch.bfloat16)
            apply = minimax_h3_outproj.try_outproj
            self.assertIsNone(apply(x[:18368], w, None))
            self.assertIsNone(apply(x[:27199], w, None))
            self.assertIsNone(apply(x, w, w[:, 0]))
            self.assertIsNone(apply(x.T.contiguous().T, w, None))
            for rows in (27200, 27312, 27296, 32768, 27200):
                with self.subTest(rows=rows):
                    actual = apply(x[:rows], w, None)
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual.shape, (rows, 5376))
                    ref = torch.nn.functional.linear(x[:rows], w)
                    error = torch.linalg.vector_norm(actual.float() - ref.float()) / torch.linalg.vector_norm(ref.float())
                    self.assertLess(float(error), 1e-4)
                    del actual, ref
