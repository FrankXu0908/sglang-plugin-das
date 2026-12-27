import copy
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from hcu_sglang.models import minimax_m31_request_policy as policy


def serving(model_path="test-models/MiniMax-M3.1-Flash-test", model_type="minimax_m3_vl", **values):
    return SimpleNamespace(
        tokenizer_manager=SimpleNamespace(model_config=SimpleNamespace(
            model_path=model_path, hf_config=SimpleNamespace(model_type=model_type))),
        default_chat_template_kwargs=values.pop("defaults", {}), **values)


def request(**values):
    result = dict(model="client-alias", thinking=None, reasoning_effort=None,
                  chat_template_kwargs=None, messages=[dict(role="user", content="hello")])
    result.update(values)
    return SimpleNamespace(**result)


class MiniMaxRequestPolicyTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {policy._POLICY_ENV: "auto"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_explicit_disabled_is_rejected_for_ifb_and_pd(self):
        for mode in ("null", "prefill", "decode"):
            for stream in (False, True):
                with self.subTest(mode=mode, stream=stream):
                    original = Mock(return_value=None)
                    service = serving(disaggregation_mode=mode)
                    payload = request(thinking=dict(type="disabled"), stream=stream)
                    self.assertIn("adaptive", policy._validate_request(original, service, payload))
                    original.assert_called_once_with(service, payload)

    def test_valid_thinking_and_efforts_remain_accepted(self):
        for thinking in (None, dict(type="adaptive"), dict(type="enabled")):
            for effort in (None, "low", "medium", "high", "xhigh", "max"):
                with self.subTest(thinking=thinking, effort=effort):
                    self.assertIsNone(policy._validate_request(lambda *args: None, serving(),
                        request(thinking=thinking, reasoning_effort=effort)))

    def test_unsupported_efforts_are_rejected_in_all_effective_sources(self):
        for effort in ("unknown", "ultra", "LOW", "", 0.5, False, ["high"], {"effort": "low"}):
            variants = [
                (serving(), request(reasoning_effort=effort)),
                (serving(), request(chat_template_kwargs=dict(reasoning_effort=effort))),
                (serving(defaults=dict(reasoning_effort=effort)), request()),
            ]
            for service, payload in variants:
                with self.subTest(effort=effort, defaults=service.default_chat_template_kwargs):
                    error = policy._validate_request(lambda *args: None, service, payload)
                    self.assertIn("reasoning_effort must be one of", error)

    def test_effective_valid_effort_overrides_unused_unsupported_values(self):
        for effort in policy._SUPPORTED_EFFORTS:
            with self.subTest(effort=effort):
                service = serving(defaults=dict(reasoning_effort="unsupported"))
                self.assertIsNone(policy._validate_request(lambda *args: None, service,
                    request(reasoning_effort=effort, chat_template_kwargs=dict(reasoning_effort="unknown"))))
                self.assertIsNone(policy._validate_request(lambda *args: None, service,
                    request(chat_template_kwargs=dict(reasoning_effort=effort))))

    def test_unsupported_effort_does_not_change_other_models_or_disabled_policy(self):
        for service in (serving(model_path="test-models/OtherModel"), serving(model_type="qwen3")):
            self.assertIsNone(policy._validate_request(lambda *args: None, service,
                request(reasoning_effort="ultra")))
        with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
            self.assertIsNone(policy._validate_request(lambda *args: None, serving(),
                request(reasoning_effort="ultra")))

    def test_disabled_aliases_are_rejected(self):
        options = [dict(thinking_mode="disabled"), dict(enable_thinking=False),
                   dict(thinking=False), dict(reasoning_effort="none"), dict(reasoning_effort="minimal")]
        for template_kwargs in options:
            with self.subTest(template_kwargs=template_kwargs):
                self.assertIsNotNone(policy._validate_request(lambda *args: None, serving(),
                    request(chat_template_kwargs=template_kwargs)))
        for effort in ("none", "minimal"):
            self.assertIsNotNone(policy._validate_request(lambda *args: None, serving(),
                request(reasoning_effort=effort)))

    def test_default_kwargs_cannot_silently_disable_thinking(self):
        for defaults in (dict(thinking_mode="disabled"), dict(enable_thinking=False),
                         dict(thinking=False), dict(reasoning_effort="none")):
            with self.subTest(defaults=defaults):
                self.assertIsNotNone(policy._validate_request(lambda *args: None,
                    serving(defaults=defaults), request()))

    def test_request_mode_and_effort_override_server_defaults(self):
        self.assertIsNone(policy._validate_request(lambda *args: None,
            serving(defaults=dict(thinking_mode="disabled")), request(thinking=dict(type="adaptive"))))
        self.assertIsNone(policy._validate_request(lambda *args: None,
            serving(defaults=dict(reasoning_effort="none")), request(reasoning_effort="high")))
        self.assertIsNone(policy._validate_request(lambda *args: None,
            serving(defaults=dict(reasoning_effort="none")), request(chat_template_kwargs=dict(reasoning_effort="high"))))
        self.assertIsNone(policy._validate_request(lambda *args: None, serving(),
            request(reasoning_effort="high", chat_template_kwargs=dict(reasoning_effort="none"))))

    def test_original_validation_and_exceptions_are_preserved(self):
        for error in ("Messages cannot be empty.", "Tool calls have no tool message.", "media failure"):
            self.assertEqual(policy._validate_request(lambda *args: error, serving(),
                request(thinking=dict(type="disabled"))), error)
        original = Mock(side_effect=RuntimeError("upstream failure"))
        with self.assertRaisesRegex(RuntimeError, "upstream failure"):
            policy._validate_request(original, serving(), request())

    def test_client_model_cannot_enable_or_bypass_scope(self):
        self.assertIsNone(policy._validate_request(lambda *args: None,
            serving(model_path="test-models/OtherModel"), request(model="MiniMax-M3.1-Flash", thinking=dict(type="disabled"))))
        self.assertIsNone(policy._validate_request(lambda *args: None,
            serving(model_type="qwen3"), request(thinking=dict(type="disabled"))))
        self.assertIsNotNone(policy._validate_request(lambda *args: None, serving(),
            request(model="pretend-other-model", thinking=dict(type="disabled"))))

    def test_auto_scope_is_narrow_and_recognizes_model_ids(self):
        for name in ("test-models/MiniMax-M3.1-Flash", "org/MiniMax-M3.1-Flash-channel", "test-models/minimax_m3_1_flash/", "MiniMax-M3.1-Flash-INT4"):
            with self.subTest(name=name):
                self.assertTrue(policy._enabled(serving(model_path=name)))
        for name in ("test-models/MiniMax-M3", "test-models/MiniMax-M3.1-Flashy", "test-models/other-MiniMax-M3.1-Flash", ""):
            with self.subTest(name=name):
                self.assertFalse(policy._enabled(serving(model_path=name)))
        self.assertFalse(policy._enabled(SimpleNamespace()))

    def test_explicit_scope_for_renamed_weights_is_not_generic(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "1"}):
            self.assertTrue(policy._enabled(serving(model_path="test-models/renamed")))
            self.assertFalse(policy._enabled(serving(model_type="qwen3")))

    def test_disable_returns_current_effective_baseline(self):
        original = Mock(return_value=None)
        with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
            self.assertIsNone(policy._validate_request(original, serving(), request(thinking=dict(type="disabled"))))
        self.assertEqual(original.call_count, 1)

    def test_inputs_and_defaults_are_not_mutated(self):
        service = serving(defaults=dict(reasoning_effort="high", thinking_mode="adaptive"))
        payload = request(thinking=dict(type="adaptive"), chat_template_kwargs=dict(reasoning_effort="low", custom=dict(nested=[1])))
        previous_payload = copy.deepcopy(vars(payload))
        previous_defaults = copy.deepcopy(service.default_chat_template_kwargs)
        self.assertIsNone(policy._validate_request(lambda *args: None, service, payload))
        self.assertEqual(vars(payload), previous_payload)
        self.assertEqual(service.default_chat_template_kwargs, previous_defaults)

    def test_invalid_policy_setting_fails_loudly(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "typo"}):
            with self.assertRaisesRegex(ValueError, policy._POLICY_ENV):
                policy.register_hooks()

    def test_registration_uses_one_shared_around_target(self):
        registry = SimpleNamespace(register=Mock())
        hook_type = SimpleNamespace(AROUND=object())
        module = SimpleNamespace(HookRegistry=registry, HookType=hook_type)
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": module}):
            policy.register_hooks()
            from hcu_sglang.models import minimax_m31_validation_errors
            registry.register.assert_has_calls([
                call("sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._validate_request",
                    policy._validate_request, hook_type.AROUND),
                call(minimax_m31_validation_errors._TARGET, minimax_m31_validation_errors._setup_http_server,
                    hook_type.AROUND)])
            self.assertEqual(registry.register.call_count, 2)
            registry.register.reset_mock()
            with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
                policy.register_hooks()
            registry.register.assert_not_called()


if __name__ == "__main__":
    unittest.main()
