import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.models import minimax_m31_dspark as dspark


class TestMiniMaxDSparkDeepEP(unittest.TestCase):
    def setUp(self):
        self.arch = "MiniMaxM3SparseForConditionalGeneration"
        self.cfg = SimpleNamespace(
            moe_a2a_backend="deepep", attn_dp_size=8, quantization="slimquant_w4a8_marlin",
            hf_config=SimpleNamespace(architectures=[self.arch]),
        )
        resolver = SimpleNamespace(model_config_of=lambda x: x, resolving_view=lambda x: x)
        for guard in (
            patch.dict(sys.modules, {"sglang.srt.arg_groups.model_override_base": resolver}),
            patch.object(torch.version, "hip", "test"),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.baseline = ("none", "custom")

    def lookup(self, arch):
        return dspark._dspark_dp_a2a_backends(lambda _: self.baseline, arch)

    def test_resolver_preserves_existing_backends_and_scopes_architecture(self):
        def check(args):
            self.assertIs(args, self.cfg)
            self.assertIs(self.lookup("AnotherModel"), self.baseline)
            return self.lookup(self.arch)

        for arch in sorted(dspark._MINIMAX_ARCHES):
            self.arch = arch
            self.cfg.hf_config.architectures[0] = arch
            self.assertEqual(dspark._resolve_dspark(check, self.cfg), (*self.baseline, "deepep"))
            self.assertIs(self.lookup(arch), self.baseline)
        self.baseline = ("deepep", "custom")
        self.assertIs(dspark._resolve_dspark(check, self.cfg), self.baseline)

    def test_preserves_errors_and_resets_scope(self):
        def fail(args):
            self.assertIn("deepep", self.lookup(self.arch))
            raise ValueError("invalid draft model")

        with self.assertRaisesRegex(ValueError, "invalid draft model"):
            dspark._resolve_dspark(fail, self.cfg)
        self.assertIs(self.lookup(self.arch), self.baseline)

    def test_cp_prefill_uses_native_collective_without_nvlink_probe(self):
        name = "SGLANG_DSPARK_NVLINK_VOCAB_GATHER"
        self.cfg.attn_dp_size = 1
        self.cfg.attn_cp_size = 8
        self.cfg.disaggregation_mode = "prefill"
        for initial, expected in (({}, "0"), ({name: "1"}, "1")):
            with self.subTest(initial=initial), patch.dict(os.environ, initial, clear=True):
                self.assertEqual(dspark._resolve_dspark(lambda cfg: os.getenv(name), self.cfg), expected)
                self.assertIs(self.lookup(self.arch), self.baseline)
        for obj, changes in (
            (self.cfg, {"disaggregation_mode": "decode"}), (self.cfg, {"attn_cp_size": 1}),
            (self.cfg.hf_config, {"architectures": ["Other"]}), (torch.version, {"hip": None}),
        ):
            with self.subTest(changes=changes), patch.multiple(obj, **changes), patch.dict(os.environ, clear=True):
                self.assertIsNone(dspark._resolve_dspark(lambda cfg: os.getenv(name), self.cfg))

    def test_other_configurations_call_the_current_baseline(self):
        for obj, changes in (
            (self.cfg, {"attn_dp_size": 1}), (self.cfg, {"quantization": "fp8"}),
            (self.cfg, {"moe_a2a_backend": "none"}), (torch.version, {"hip": None}),
            (self.cfg.hf_config, {"architectures": ["AnotherModel"]}),
        ):
            with self.subTest(changes=changes), patch.multiple(obj, **changes):
                wrapped = Mock(side_effect=lambda _: self.lookup(self.arch))
                self.assertIs(dspark._resolve_dspark(wrapped, self.cfg), self.baseline)
                wrapped.assert_called_once_with(self.cfg)
