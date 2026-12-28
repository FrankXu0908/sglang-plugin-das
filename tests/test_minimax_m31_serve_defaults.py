# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.models import minimax_m31
from hcu_sglang.serve_defaults import apply_minimax_m31_serve_defaults

LAUNCH = "hcu_adapter.infra.minimax_m31_launch"


class TestMiniMaxDefaults(unittest.TestCase):
    def test_unmatched_or_older_adapter(self):
        for state in (None, SimpleNamespace(), SimpleNamespace(active_role="none")):
            with patch.dict(sys.modules, {LAUNCH: state}), patch.dict(os.environ, {}, clear=True):
                apply_minimax_m31_serve_defaults()
                self.assertEqual(dict(os.environ), {})

    def test_roles_and_precedence(self):
        for role in ("prefill", "decode"):
            state = SimpleNamespace(active_role=role)
            overrides = {
                "HCU_PLUGIN_MINIMAX_M31_DEEPEP": "0",
                "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
                "SGLANG_W4A8_TPMOE_BACKEND": "",
            }
            with patch.dict(sys.modules, {LAUNCH: state}), patch.dict(os.environ, overrides, clear=True):
                apply_minimax_m31_serve_defaults()
                apply_minimax_m31_serve_defaults()
                for key, value in overrides.items():
                    self.assertEqual(os.environ[key], value)
                self.assertEqual(os.environ["SGLANG_OPT_USE_BF16_ROUTER_GEMM"], "0")
                self.assertEqual(os.environ["HCU_PLUGIN_MINIMAX_M31_FLASHMLA"], "1")
                self.assertEqual(os.environ["SGLANG_USE_LIGHTOP_MINIMAX_QK_ROPE"],
                                 "1" if role == "prefill" else "0")
                self.assertEqual(os.environ["M31_STAGE1_GRAPH_MAX_KV_LEN"],
                                 "201088" if role == "prefill" else "111104")
                self.assertEqual("SGLANG_MINIMAX_FLASH_MLA_FP8_VERIFY_SPLITS" in os.environ, role == "decode")
                self.assertEqual("SGLANG_MINIMAX_CP_PACK_PREFILL_SEGMENTS" in os.environ, role == "prefill")
                for key in ("M31_HOST", "M31_PORT", "HIPBLASLT_TUNING_OVERRIDE_FILE",
                            "ROCSHMEM_ALLOWED_IBV_DEVICES", "HCU_AITER_AR", "HCU_PREFILL_CP"):
                    self.assertNotIn(key, os.environ)

    def test_explicit_router_modes(self):
        state = SimpleNamespace(active_role="decode")
        key = "SGLANG_OPT_USE_BF16_ROUTER_GEMM"
        fixed = "SGLANG_MINIMAX_BATCH_INVARIANT_ROUTER"
        for env, expected in (({key: "1"}, "1"), ({fixed: "1"}, "1"), ({key: "0", fixed: "1"}, "0")):
            with patch.dict(sys.modules, {LAUNCH: state}), patch.dict(os.environ, env, clear=True):
                apply_minimax_m31_serve_defaults()
                self.assertEqual(os.environ[key], expected)

    def test_entry_applies_before_hook_selection(self):
        state = SimpleNamespace(active_role="prefill")
        with (
            patch.dict(sys.modules, {LAUNCH: state}),
            patch.dict(os.environ, {"SGLANG_PLUGINS": minimax_m31.ENTRY_POINT}, clear=True),
            patch("hcu_sglang.hook_guard.register_once", side_effect=lambda fn: fn()),
            patch("hcu_sglang.models.minimax_m31_media_limits.register_hooks", side_effect=StopIteration),
            self.assertRaises(StopIteration),
        ):
            try:
                minimax_m31.register()
            finally:
                self.assertEqual(os.environ["SGLANG_W4A8_TPMOE_BACKEND"], "lightop")
