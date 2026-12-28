# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from hcu_sglang import configs
from hcu_sglang.models import dspark


class TestK3DSpark(TestCase):
    def test_depth_is_not_the_number_of_taps(self):
        raw = {
            "model_type": "k3_dspark",
            "architectures": ["K3DSparkModel"],
            "num_target_layers": 5,
            "target_num_hidden_layers": 93,
            "target_layer_ids": [2, 23, 47, 71, 89],
        }
        config = dspark.normalize_k3_config(raw)
        self.assertEqual(config["architectures"], ["DSparkDraftModel"])
        self.assertEqual(config["num_target_layers"], 93)
        self.assertEqual(config["target_layer_ids"], [2, 23, 47, 71, 89])
        self.assertEqual(config["block_size"], 7)
        self.assertEqual(
            config["dflash_config"], {"attention_mode": "mla", "causal": True}
        )
        self.assertEqual(raw["num_target_layers"], 5)
        self.assertNotIn("hcu_k3_dspark", raw)

    def test_only_rename_root_weights_without_copying(self):
        model = SimpleNamespace(config=SimpleNamespace(hcu_k3_dspark=True))
        tensor = object()
        names = [
            "context_proj.weight",
            "context_norm.weight",
            "final_norm.weight",
            "layers.0.final_norm.weight",
            "markov_head.weight",
        ]
        weights = ((name, tensor) for name in names)
        (owner, mapped), kwargs = dspark.before_k3_load_weights(model, weights)
        self.assertIs(owner, model)
        self.assertEqual(kwargs, {})
        expected = ["fc.weight", "hidden_norm.weight", "norm.weight", *names[3:]]
        self.assertEqual(list(mapped), [(name, tensor) for name in expected])

    def test_other_drafts_pass_through(self):
        model = SimpleNamespace(config=SimpleNamespace())
        weights = iter([("final_norm.weight", 1)])
        self.assertIsNone(dspark.before_k3_load_weights(model, weights))
        self.assertEqual(next(weights), ("final_norm.weight", 1))


class TestK31DSpark(TestCase):
    def setUp(self):
        self.raw = {
            "architectures": ["DSparkDraftModel"],
            "speculators_model_type": "dspark",
            "speculators_config": {
                "verifier": {"architectures": ["KimiK31ForConditionalGeneration"]}
            },
            "auto_map": {"": "config.DSparkSpeculatorConfig"},
            "transformer_layer_config": {
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "hidden_size": 7168,
                "sliding_window": 2048,
            },
            "target_hidden_size": None,
            "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
            "block_size": 7,
        }

    def test_native_config_and_weights(self):
        cfg = dspark.normalize_k31_config(self.raw)
        self.assertEqual(cfg["target_layer_ids"], [75, 79, 83, 87, 91])
        self.assertEqual(cfg["num_target_layers"], 93)
        self.assertEqual(cfg["target_num_hidden_layers"], 93)
        self.assertEqual(cfg["target_hidden_size"], 7168)
        self.assertEqual(cfg["sliding_window"], 2048)
        self.assertEqual(cfg["dflash_config"], {"causal": True})
        self.assertNotIn("auto_map", cfg)
        self.assertIn("auto_map", self.raw)
        self.assertNotIn("model_type", self.raw)
        model = SimpleNamespace(config=SimpleNamespace(**cfg))
        self.assertIsNone(dspark.before_k3_load_weights(model, iter(())))
        self.assertIsNone(dspark.normalize_k31_config(cfg))

    def test_parser_preserves_revision_and_runs_text_normalization(self):
        hf = Mock()
        hf.PretrainedConfig.get_config_dict.return_value = self.raw, {}
        text = Mock()
        original = Mock()
        with patch.dict(
            "sys.modules", {"transformers": hf, "sglang.srt.hf_transformers": text}
        ):
            cfg = configs.around_parse(
                original, object(), "draft", True, revision="rev"
            )
        hf.PretrainedConfig.get_config_dict.assert_called_once_with(
            "draft", revision="rev"
        )
        text.get_hf_text_config.assert_called_once_with(cfg)
        original.assert_not_called()
        self.assertEqual(cfg._name_or_path, "draft")

    def test_unrelated_verifier_is_ignored(self):
        self.raw["speculators_config"] = {"verifier": {"architectures": ["Other"]}}
        self.assertIsNone(dspark.normalize_k31_config(self.raw))

    def test_invalid_taps_are_rejected(self):
        for taps in ([], [0], [94]):
            self.raw["aux_hidden_state_layer_ids"] = taps
            with self.assertRaisesRegex(ValueError, "aux_hidden_state_layer_ids"):
                dspark.normalize_k31_config(self.raw)
