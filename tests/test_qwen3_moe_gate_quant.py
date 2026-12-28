# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


class _FakeQuantConfig:
    def __init__(self, name: str):
        self._name = name

    def get_name(self) -> str:
        return self._name


class Qwen3MoeGateQuantTests(unittest.TestCase):
    def _import_module(self):
        fake_hook_registry = SimpleNamespace(
            HookRegistry=Mock(),
            HookType=SimpleNamespace(REPLACE="REPLACE", AROUND="AROUND"),
        )
        fake_fused = SimpleNamespace(
            fused_rms_rotary_kv_store=Mock(),
            use_fused_rms_rotary=Mock(return_value=False),
        )
        fake_patch = SimpleNamespace(get_original_attr=Mock())
        with patch.dict(
            sys.modules,
            {
                "torch": Mock(),
                "sglang.srt.plugins.hook_registry": fake_hook_registry,
                "hcu_sglang.models.fused_rotary": fake_fused,
                "hcu_sglang.utils.module_patch": fake_patch,
            },
        ):
            sys.modules.pop("hcu_sglang.models.qwen.qwen3_moe", None)
            from hcu_sglang.models.qwen import qwen3_moe

            return qwen3_moe, fake_hook_registry

    def test_rebuilds_gate_with_quant_config_for_compressed_tensors_on_hcu(self):
        qwen3_moe, _ = self._import_module()
        initial_gate = object()
        rebuilt_gate = object()
        linear_cls = Mock(return_value=rebuilt_gate)
        add_prefix = Mock(return_value="model.layers.0.mlp.gate")

        def original(block, layer_id, config, quant_config=None, prefix=""):
            block.gate = initial_gate

        block = SimpleNamespace()
        config = SimpleNamespace(hidden_size=4096, num_experts=128)
        qc = _FakeQuantConfig("compressed_tensors")

        with (
            patch.object(qwen3_moe, "_is_hcu", return_value=True),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.layers.linear": SimpleNamespace(
                        ReplicatedLinear=linear_cls
                    ),
                    "sglang.srt.utils": SimpleNamespace(add_prefix=add_prefix),
                },
            ),
        ):
            qwen3_moe.around_sparse_moe_block_init(
                original, block, 0, config, quant_config=qc, prefix="model.layers.0.mlp"
            )

        self.assertIs(block.gate, rebuilt_gate)
        add_prefix.assert_called_once_with("gate", "model.layers.0.mlp")
        linear_cls.assert_called_once_with(
            4096,
            128,
            bias=False,
            quant_config=qc,
            prefix="model.layers.0.mlp.gate",
        )

    def test_leaves_gate_unchanged_for_other_quant_configs_or_non_hcu(self):
        qwen3_moe, _ = self._import_module()
        linear_cls = Mock()

        def original(block, layer_id, config, quant_config=None, prefix=""):
            block.gate = "original_gate"

        config = SimpleNamespace(hidden_size=4096, num_experts=128)
        cases = [
            (True, None),
            (True, _FakeQuantConfig("modelslim")),
            (True, _FakeQuantConfig("fp8")),
            (False, _FakeQuantConfig("compressed_tensors")),
        ]
        for hcu, qc in cases:
            with self.subTest(hcu=hcu, quant=qc.get_name() if qc else None):
                block = SimpleNamespace()
                with (
                    patch.object(qwen3_moe, "_is_hcu", return_value=hcu),
                    patch.dict(
                        sys.modules,
                        {
                            "sglang.srt.layers.linear": SimpleNamespace(
                                ReplicatedLinear=linear_cls
                            ),
                            "sglang.srt.utils": SimpleNamespace(add_prefix=Mock()),
                        },
                    ),
                ):
                    qwen3_moe.around_sparse_moe_block_init(
                        original, block, 0, config, quant_config=qc, prefix="mlp"
                    )
                self.assertEqual(block.gate, "original_gate")
        linear_cls.assert_not_called()

    def test_register_installs_gate_hook_only_on_hcu(self):
        qwen3_moe, hooks = self._import_module()
        with patch.object(qwen3_moe, "_is_hcu", return_value=True):
            qwen3_moe.register()
        self.assertEqual(hooks.HookRegistry.register.call_count, 2)
        hooks.HookRegistry.register.assert_any_call(
            qwen3_moe._MOE_INIT_TARGET,
            qwen3_moe.around_sparse_moe_block_init,
            hooks.HookType.AROUND,
        )

        hooks.HookRegistry.register.reset_mock()
        with patch.object(qwen3_moe, "_is_hcu", return_value=False):
            qwen3_moe.register()
        self.assertEqual(hooks.HookRegistry.register.call_count, 1)


if __name__ == "__main__":
    unittest.main()
