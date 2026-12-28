# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase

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
