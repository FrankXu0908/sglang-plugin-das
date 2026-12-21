# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin registers nothing in a process that reaches no card.

Offline: stand-ins for what ``register()`` touches before the device question,
and a stop at the first module it registers hooks from.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import os
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import hcu_sglang

_IMPORT = builtins.__import__
_BEFORE_THE_DEVICE_QUESTION = [
    "hook_guard", "qwen4 defaults", "glm53 defaults", "aiter compat", "qwen36 defaults", "register_envs"]


class _ReachedRegistrations(Exception):
    """The import of the first module ``register()`` takes hooks from."""


def _stand_in(name, **attributes):
    module = ModuleType(name)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def _register(done, visible, environment=None):
    """Run ``register()`` with its SGLang-side steps stubbed; ``done`` lists what ran, in order."""

    def stopped_import(name, globals=None, locals=None, fromlist=(), level=0):
        registrations = name == "hcu_sglang" and fromlist and "batch_overlap" in fromlist
        if registrations or name.startswith("hcu_sglang.kimi31_day0"):
            raise _ReachedRegistrations(name)
        return _IMPORT(name, globals, locals, fromlist, level)

    def register_once(callback, *, guard_targets):
        """What the real register_once does once its guard is in place: run the callback."""
        done.append("hook_guard" if guard_targets else "hook guard, targets unguarded")
        callback()

    guard = _stand_in("hcu_sglang.hook_guard", register_once=register_once)
    modules = {
        # ``from hcu_sglang import hook_guard`` reads the package attribute, not sys.modules
        "hcu_sglang.hook_guard": guard,
        "hcu_sglang.serve_defaults": _stand_in(
            "hcu_sglang.serve_defaults",
            apply_qwen4_serve_defaults=lambda: done.append("qwen4 defaults"),
            apply_glm53_serve_defaults=lambda: done.append("glm53 defaults")),
        "hcu_sglang.compat.aiter": _stand_in(
            "hcu_sglang.compat.aiter", install_aiter_compat=lambda: done.append("aiter compat")),
        "hcu_sglang.environ": _stand_in(
            "hcu_sglang.environ",
            apply_qwen36_serve_defaults=lambda: done.append("qwen36 defaults"),
            register_envs=lambda: done.append("register_envs")),
        "hcu_sglang.utils.detection": _stand_in(
            "hcu_sglang.utils.detection",
            has_visible_device=lambda: done.append("device") or visible),
    }
    with patch.dict(sys.modules, modules), patch.object(builtins, "__import__", stopped_import), \
            patch.object(hcu_sglang, "hook_guard", guard, create=True), \
            patch.dict(os.environ, environment or {}, clear=False):
        try:
            hcu_sglang.register()
        except _ReachedRegistrations:
            done.append("registrations")


class RegisterWithoutDeviceTests(unittest.TestCase):
    def test_no_card_visible_stops_after_the_environment_fields(self):
        done = []
        with self.assertLogs("hcu_sglang", level="INFO") as logs:
            _register(done, visible=False)

        self.assertEqual(done, _BEFORE_THE_DEVICE_QUESTION + ["device"])
        self.assertEqual(logs.output, [
            "INFO:hcu_sglang:[hcu_sglang] no card is visible in this process: nothing to register"])

    def test_a_visible_card_registers_as_before(self):
        done = []
        _register(done, visible=True)

        self.assertEqual(done, _BEFORE_THE_DEVICE_QUESTION + ["device", "registrations"])

    def test_a_day0_build_without_a_card_registers_nothing_either(self):
        done = []
        with self.assertLogs("hcu_sglang", level="INFO"):
            _register(done, visible=False, environment={"HCU_KIMI31_DAY0": "1"})

        self.assertEqual(done, _BEFORE_THE_DEVICE_QUESTION + ["device"])

    def test_a_day0_build_with_a_card_registers_its_hooks(self):
        done = []
        _register(done, visible=True, environment={"HCU_KIMI31_DAY0": "1"})

        self.assertEqual(done, _BEFORE_THE_DEVICE_QUESTION + ["device", "registrations"])


class VisibleDeviceTests(unittest.TestCase):
    """The real device question, on whatever torch this machine has."""

    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch") is None:
            raise unittest.SkipTest("torch is not installed")
        cls.detection = importlib.import_module("hcu_sglang.utils.detection")

    def test_no_card_means_hidden_and_a_broken_answer_counts_as_visible(self):
        with patch.object(self.detection.torch.cuda, "device_count", return_value=0):
            self.assertFalse(self.detection.has_visible_device())
        with patch.object(self.detection.torch.cuda, "device_count", return_value=2):
            self.assertTrue(self.detection.has_visible_device())
        with patch.object(self.detection.torch.cuda, "device_count",
                          side_effect=RuntimeError("hipGetDeviceCount failed")):
            self.assertTrue(self.detection.has_visible_device())


if __name__ == "__main__":
    unittest.main()
