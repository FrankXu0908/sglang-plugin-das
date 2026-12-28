import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.models import minimax_m31_dspark


class TestMiniMaxDSparkWarmup(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(
            decode_cuda_graph_captured=True,
            decode_cuda_graph_runner=SimpleNamespace(capture_bs=[1, 2, 4]),
        )
        self.worker = SimpleNamespace(
            _hosts_draft=True,
            draft_model_runner=self.runner,
            verify_num_draft_tokens=8,
            gamma=7,
            device="cpu",
        )
        self.mode = "decode"
        self.enabled = True
        self.runtime = SimpleNamespace(
            get_disagg=lambda: SimpleNamespace(disaggregation_mode=self.mode),
        )
        self.provider = "sglang.kernels.ops.speculative.dspark.dspark_verify_window"
        self.kernels = SimpleNamespace(
            triton=Mock(side_effect=lambda **values: values["draft_tokens"].clone()),
            torch=Mock(side_effect=lambda **values: values["draft_tokens"].clone()),
        )

    def _run(self):
        with (
            patch.dict(sys.modules, {
                "sglang.srt.runtime_context": self.runtime,
                self.provider: SimpleNamespace(BuildOutTokens=self.kernels),
            }),
            patch.object(minimax_m31_dspark, "_minimax_hip_dspark", return_value=self.enabled),
            patch.object(torch, "arange", wraps=torch.arange) as arange,
        ):
            result = minimax_m31_dspark._warmup_accept_output(None, self.worker)
        return result, arange.call_count

    def _assert_skipped(self):
        result, tensor_calls = self._run()
        self.assertIsNone(result)
        self.assertEqual(tensor_calls, 0)
        self.kernels.triton.assert_not_called()
        self.kernels.torch.assert_not_called()

    def test_eager_runner_with_captured_flag_does_not_require_capture_bs(self):
        self.runner.decode_cuda_graph_runner = SimpleNamespace()
        self._assert_skipped()

    def test_none_runner_is_not_graph_capture(self):
        self.runner.decode_cuda_graph_runner = None
        self._assert_skipped()

    def test_empty_capture_sizes_do_not_allocate_warmup_tensors(self):
        self.runner.decode_cuda_graph_runner.capture_bs = []
        self._assert_skipped()

    def test_uncaptured_runner_is_skipped(self):
        self.runner.decode_cuda_graph_captured = False
        self._assert_skipped()

    def test_non_draft_host_is_skipped(self):
        self.worker._hosts_draft = False
        self._assert_skipped()

    def test_unrelated_model_or_platform_is_skipped(self):
        self.enabled = False
        self._assert_skipped()

    def test_non_decode_roles_are_skipped(self):
        for mode in ("null", "prefill"):
            with self.subTest(mode=mode):
                self.mode = mode
                self._assert_skipped()

    def test_other_verify_shape_is_skipped(self):
        self.worker.verify_num_draft_tokens = 7
        self._assert_skipped()

    def test_eager_skip_does_not_import_optional_kernel(self):
        self.runner.decode_cuda_graph_runner = SimpleNamespace()
        with (
            patch.dict(sys.modules, {
                "sglang.srt.runtime_context": self.runtime,
                self.provider: None,
            }),
            patch.object(minimax_m31_dspark, "_minimax_hip_dspark", return_value=True),
        ):
            self.assertIsNone(minimax_m31_dspark._warmup_accept_output(None, self.worker))

    def test_graph_runner_preserves_full_warmup_range(self):
        result, tensor_calls = self._run()
        self.assertIsNone(result)
        self.assertEqual(tensor_calls, 2)
        self.assertEqual(self.kernels.triton.call_count, 4)
        self.assertEqual(self.kernels.torch.call_count, 4)
        for batch_size, invocation in enumerate(self.kernels.triton.call_args_list, 1):
            values = invocation.kwargs
            self.assertEqual(values["draft_tokens"].shape, (batch_size, 7))
            self.assertEqual(values["correct_len"].shape, (batch_size,))
            self.assertEqual(values["bonus"].shape, (batch_size,))
            self.assertEqual(values["verify_num_draft_tokens"], 8)
            self.assertEqual(values["gamma"], 7)

    def test_graph_kernel_mismatch_is_still_fatal(self):
        self.kernels.torch.side_effect = lambda **values: values["draft_tokens"] + 1
        with self.assertRaisesRegex(RuntimeError, "warmup mismatch at batch 1"):
            self._run()


if __name__ == "__main__":
    unittest.main()
