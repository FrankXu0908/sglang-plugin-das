# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class Bf16NnWeightScopeTests(unittest.TestCase):
    def test_generic_quantization_does_not_prepack_bf16_weights(self):
        quantization_entry = ROOT / "hcu_sglang/layers/quantization/__init__.py"
        self.assertNotIn("bf16_nn", quantization_entry.read_text(encoding="utf-8"))
        contract = ROOT / "tests/contracts/hcu_source_alignment_targets.json"
        targets = json.loads(contract.read_text(encoding="utf-8"))["expected_hook_targets"]
        self.assertNotIn(
            "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod.process_weights_after_loading",
            targets,
        )

    def test_deepseek_prepares_nn_weights_after_load_and_ipc_attach(self):
        core = ROOT / "hcu_sglang/models/deepseek/current_v4/execution/core.py"
        tree = ast.parse(core.read_text(encoding="utf-8"))
        model = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                     and node.name == "DeepseekV4ForCausalLM")
        methods = {node.name: node for node in model.body if isinstance(node, ast.FunctionDef)}
        for entry in ("post_load_weights", "post_ipc_weight_load"):
            with self.subTest(entry=entry):
                self.assertTrue(any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "prepare_hcu_nn_weights"
                    for node in ast.walk(methods[entry])
                ))
