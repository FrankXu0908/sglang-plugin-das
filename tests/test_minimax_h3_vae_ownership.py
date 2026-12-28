import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from hcu_sglang.multimodal_gen import minimax_h3_vae as hooks


class MiniMaxH3VaeOwnershipTests(unittest.TestCase):
    def test_residual_cpu_delegates(self):
        original = Mock()
        tensors = (torch.zeros(2, 3), torch.zeros(2, 3), torch.ones(3))
        self.assertIs(hooks.around_scaled_residual_add(original, *tensors), original.return_value)
        original.assert_called_once_with(*tensors)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    def test_residual_precision_and_fallback(self):
        if hooks.get_gcn_arch(torch.cuda.current_device()).partition(":")[0] != "gfx936":
            self.skipTest("requires gfx936")
        original = Mock(side_effect=AssertionError("unexpected CUDA dispatch"))
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float16, torch.bfloat16):
                x = torch.randn(3, 11, 1025, device="cuda", dtype=dtype)
                scale = torch.randn(1025, device="cuda")
                residual = -(x * scale)
                out = hooks.around_scaled_residual_add(original, residual, x, scale)
                self.assertTrue(torch.equal(out.view(torch.int32), (residual + x * scale).view(torch.int32)))
                self.assertIsNone(hooks.around_scaled_residual_add(original, residual, x.flip(2), scale[1:]))
                self.assertIsNone(hooks.around_scaled_residual_add(original, residual, x, scale.to(dtype)))
                self.assertIsNone(hooks.around_scaled_residual_add(original, residual, x, scale.repeat(2)[::2]))
                with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                    self.assertIsNone(hooks.around_scaled_residual_add(original, residual, x, scale))

    def test_cpu_conversion_preserves_effective_baseline(self):
        pixels = np.empty((2, 8, 8, 3), dtype=np.uint8)
        original = Mock()
        with patch.object(hooks, "is_hcu", return_value=True):
            result = hooks.around_convert_numpy_to_tensor(original, pixels, "cpu")
        original.assert_called_once_with(pixels, "cpu")
        self.assertIs(result, original.return_value)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_decoded_pixels_match_on_device(self):
        frames = np.arange(4 * 8 * 8 * 3, dtype=np.uint8).reshape(4, 8, 8, 3)
        original = Mock(side_effect=AssertionError("unexpected fallback"))
        with patch.object(hooks, "is_hcu", return_value=True):
            for x in (frames, list(frames)):
                packed = hooks.around_convert_numpy_to_tensor(original, x, "cuda")
                expected = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float().div_(255)
                self.assertTrue(torch.equal(packed, expected))
                self.assertTrue(packed.is_contiguous())
