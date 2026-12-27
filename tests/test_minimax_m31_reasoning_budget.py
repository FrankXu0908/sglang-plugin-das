from array import array
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from hcu_sglang.models import minimax_m31_reasoning_budget as policy


def processor(path="test-models/MiniMax-M3.1-Flash-test", family="minimax_m3_vl"):
    return SimpleNamespace(model_config=SimpleNamespace(model_path=path,
        hf_config=SimpleNamespace(model_type=family)))


def request(tokens, budget):
    return SimpleNamespace(output_ids=array("q", tokens), sampling_params=SimpleNamespace(max_new_tokens=budget),
        reasoning_tokens=0, _is_reasoning_over=False, _think_end_matcher=None,
        _think_end_match_len=0, _think_start_match_len=0, finished_len=None)


class ReasoningBudgetTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {policy._POLICY_ENV: "auto"})
        environment.start()
        self.addCleanup(environment.stop)

    def test_length_budget_filters_accepted_suffix(self):
        original = Mock(return_value="original result")
        owner = processor()
        req = request([11, 12, 13, 14, 15], 3)
        result = policy._update_reasoning_tokens(original, owner, req, [12, 13, 14, 15])
        original.assert_called_once_with(owner, req, [12, 13])
        self.assertEqual(result, "original result")
        self.assertEqual(list(req.output_ids), [11, 12, 13, 14, 15])

    def test_in_budget_list_identity_preserved(self):
        tokens = [1, 2]
        original = Mock()
        owner = processor()
        req = request(tokens, 2)
        policy._update_reasoning_tokens(original, owner, req, tokens)
        self.assertIs(original.call_args.args[-1], tokens)

    def test_scalar_prefill_unchanged(self):
        original = Mock()
        owner = processor()
        req = request([1], 1)
        policy._update_reasoning_tokens(original, owner, req, 1)
        original.assert_called_once_with(owner, req, 1)

    def test_zero_remaining_does_not_count_extra(self):
        original = Mock()
        owner = processor()
        req = request([1, 2, 3], 1)
        policy._update_reasoning_tokens(original, owner, req, [2, 3])
        original.assert_called_once_with(owner, req, [])

    def test_no_budget_preserves_original(self):
        original = Mock()
        owner = processor()
        req = request([1, 2], None)
        policy._update_reasoning_tokens(original, owner, req, [1, 2])
        original.assert_called_once_with(owner, req, [1, 2])

    def test_disabled_preserves_original(self):
        original = Mock()
        owner = processor()
        req = request([1, 2, 3], 1)
        with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
            policy._update_reasoning_tokens(original, owner, req, [1, 2, 3])
        original.assert_called_once_with(owner, req, [1, 2, 3])

    def test_other_model_is_not_changed(self):
        for owner in [processor(family="qwen3"), processor(path="test-models/OtherModel")]:
            original = Mock()
            req = request([1, 2, 3], 1)
            policy._update_reasoning_tokens(original, owner, req, [1, 2, 3])
            original.assert_called_once_with(owner, req, [1, 2, 3])

    def test_forced_renamed_model_still_requires_family(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "1"}):
            self.assertTrue(policy._enabled(processor(path="renamed")))
            self.assertFalse(policy._enabled(processor(path="renamed", family="other")))

    def test_invalid_configuration_fails(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "yes"}):
            with self.assertRaises(ValueError):
                policy.register_hooks()

    def test_changed_append_order_is_rejected(self):
        original = Mock()
        with self.assertRaises(RuntimeError):
            policy._update_reasoning_tokens(original, processor(), request([1, 2, 3], 1), [9, 8])
        original.assert_not_called()

    def test_negative_suffix_origin_is_rejected(self):
        with self.assertRaises(RuntimeError):
            policy._update_reasoning_tokens(Mock(), processor(), request([1], 0), [1, 2])

    def test_original_exception_is_not_hidden(self):
        with self.assertRaisesRegex(RuntimeError, "original"):
            policy._update_reasoning_tokens(Mock(side_effect=RuntimeError("original")),
                processor(), request([1, 2], 1), [1, 2])

    def test_register_around_hook(self):
        registry = SimpleNamespace(register=Mock())
        hooks = SimpleNamespace(HookRegistry=registry, HookType=SimpleNamespace(AROUND="around"))
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hooks}):
            policy.register_hooks()
        self.assertEqual(registry.register.call_args_list, [
            call(policy._TARGET, policy._update_reasoning_tokens, "around"),
            call(policy._FINISH_TARGET, policy._finish_reasoning_tokens, "around")])

    def test_stop_boundary_recounts_instead_of_clamping(self):
        req = request([1, 2, 3, 4], 20)
        seen = []
        def update(owner, value, tokens):
            seen.append(list(tokens))
            value.reasoning_tokens += sum(token != 1 for token in tokens)
        policy._update_reasoning_tokens(update, processor(), req, [1, 2, 3, 4])
        def finish(value, length):
            value.finished_len = length
            return "finish result"
        self.assertEqual(policy._finish_reasoning_tokens(finish, req, 2), "finish result")
        self.assertEqual(req.reasoning_tokens, 1)
        self.assertEqual(seen, [[1, 2, 3, 4], [1, 2]])
        self.assertFalse(hasattr(req, policy._CHECKPOINT))
        self.assertEqual(list(req.output_ids), [1, 2, 3, 4])

    def test_no_truncation_does_not_replay(self):
        req = request([1, 2], 20)
        update = Mock()
        policy._update_reasoning_tokens(update, processor(), req, [1, 2])
        policy._finish_reasoning_tokens(Mock(return_value="finish"), req)
        update.assert_called_once()
        self.assertFalse(hasattr(req, policy._CHECKPOINT))

    def test_other_requests_finish_is_unchanged(self):
        req = request([1], 20)
        finish = Mock(return_value="original")
        self.assertEqual(policy._finish_reasoning_tokens(finish, req, 1, option=True), "original")
        finish.assert_called_once_with(req, 1, option=True)

    def test_unconsumed_checkpoint_rejected(self):
        req = request([1, 2], 20)
        policy._update_reasoning_tokens(Mock(), processor(), req, [1, 2])
        with self.assertRaisesRegex(RuntimeError, "consumed"):
            policy._update_reasoning_tokens(Mock(), processor(), req, [1, 2])

    def test_finish_exception_is_not_hidden(self):
        req = request([1, 2], 20)
        policy._update_reasoning_tokens(Mock(), processor(), req, [1, 2])
        with self.assertRaisesRegex(RuntimeError, "finish failure"):
            policy._finish_reasoning_tokens(Mock(side_effect=RuntimeError("finish failure")), req)
        self.assertFalse(hasattr(req, policy._CHECKPOINT))

    def test_output_length_change_is_rejected(self):
        req = request([1, 2], 20)
        policy._update_reasoning_tokens(Mock(), processor(), req, [1, 2])
        req.output_ids.append(3)
        with self.assertRaisesRegex(RuntimeError, "unchanged"):
            policy._finish_reasoning_tokens(Mock(), req)

    def test_disabled_register_is_empty(self):
        with patch.dict(os.environ, {policy._POLICY_ENV: "0"}):
            policy.register_hooks()


if __name__ == "__main__":
    unittest.main()
