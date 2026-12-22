# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from hcu_sglang.layers.attention.linear import kda_hcu


def backend(name):
    return NS(is_triton=lambda: name == 'triton', is_flashkda=lambda: name == 'flashkda')


class TestFlashKDA(unittest.TestCase):
    def setUp(self):
        self.kernel = kda_hcu.HcuKDAKernel()
        self.triton = backend('triton')
        self.flash = backend('flashkda')
        self.kernel.configure_backends(self.triton, self.flash, self.triton)

    def test_prefill_only(self):
        for args in ((self.flash, self.triton, self.triton),
                     (self.triton, self.triton, self.flash),
                     (self.triton, backend('other'), self.triton)):
            with self.assertRaises(ValueError):
                self.kernel.configure_backends(*args)

    def inputs(self, device, lengths):
        n = sum(lengths)
        def sample(*shape):
            return torch.randn(*shape, device=device, dtype=torch.bfloat16) * 0.2
        return dict(
            q=sample(1, n, 2, 128), k=sample(1, n, 2, 128), v=sample(1, n, 2, 128),
            g=sample(1, n, 2, 128), beta=sample(n, 2), beta_is_raw=True,
            ssm_states=sample(4, 2, 128, 128), lower_bound=-5.0,
            A_log=torch.zeros(2, device=device), dt_bias=torch.zeros(256, device=device),
            cache_indices=torch.tensor([3, 1][:len(lengths)], device=device, dtype=torch.int32),
            query_start_loc=torch.tensor([0, *lengths], device=device).cumsum(0).int(),
            forward_batch=NS(forward_mode=NS(is_extend_without_speculative=lambda: True),
                             extend_seq_lens_cpu=lengths),
        )

    def test_raw_logits_and_fallback(self):
        args = self.inputs('cpu', [64])
        with patch.object(torch.cuda, 'is_current_stream_capturing', return_value=False) as capture, \
             patch.object(self.kernel.flash_prefill, '_flashkda_extend') as fused, \
             patch.object(kda_hcu, 'chunk_kda', create=True) as chunk:
            self.kernel.extend(**args)
            self.assertTrue(fused.call_args.kwargs['beta_is_raw'])
            torch.testing.assert_close(fused.call_args.args[4], args['beta'].unsqueeze(0))
            for override in (dict(lower_bound=None), dict(return_intermediate_state=True),
                             dict(beta_scale=2.0), dict(forward_batch=self.inputs('cpu', [63])['forward_batch'])):
                self.kernel.extend(**{**args, **override})
                expected = args['beta'].float().sigmoid() * override.get('beta_scale', 1.0)
                torch.testing.assert_close(chunk.call_args.kwargs['beta'], expected.unsqueeze(0))
            capture.return_value = True
            self.kernel.extend(**args)
            self.assertEqual(chunk.call_count, 5)
            fused.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), 'HCU required')
    def test_varlen_states(self):
        torch.manual_seed(78)
        args = self.inputs('cuda', [96, 128])
        ref = {k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()}
        baseline = kda_hcu.HcuKDAKernel()
        expected = baseline.extend(**ref)
        actual = self.kernel.extend(**args)
        self.assertTrue(self.kernel._logged_flash)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=.03, atol=.003)
        torch.testing.assert_close(args['ssm_states'].float(), ref['ssm_states'].float(), rtol=.03, atol=.003)


if __name__ == '__main__':
    unittest.main()
