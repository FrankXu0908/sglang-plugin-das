from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hcu_sglang import cp_runtime, cp_token_counts
from hcu_sglang.environ import register_envs


@pytest.fixture(autouse=True)
def install_plugin_environment():
    register_envs()


@pytest.mark.parametrize("npu,musa,expected", [(False, False, True), (True, False, False), (False, True, False)])
def test_other_platforms_keep_v1_cp_contract(npu, musa, expected):
    with patch("hcu_sglang.utils.detection.is_hcu", return_value=False), \
            patch("sglang.srt.utils.is_npu", return_value=npu), \
            patch("sglang.srt.utils.is_musa", return_value=musa):
        assert cp_token_counts.enable_cp_v2() is expected


@pytest.mark.parametrize("architecture,strategy,enabled,expected", [
    ("MiniMaxM3SparseForCausalLM", "zigzag", True, True),
    ("MiniMaxM3SparseForConditionalGeneration", "zigzag", True, True),
    ("MiniMaxM3SparseForCausalLM", "interleave", True, False),
    ("MiniMaxM3SparseForCausalLM", "zigzag", False, False),
    ("Qwen3ForCausalLM", "zigzag", True, False),
])
def test_minimax_zigzag_cp_gate_is_model_scoped(architecture, strategy, enabled, expected):
    class Zigzag:
        pass

    with patch.object(cp_token_counts, "ZigzagCPStrategy", Zigzag), \
            patch.object(cp_token_counts, "get_cp_strategy", return_value=Zigzag() if strategy == "zigzag" else object()), \
            patch("sglang.srt.runtime_context.process_model_config", return_value=SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))), \
            patch.object(cp_token_counts, "get_parallel", return_value=SimpleNamespace(enable_prefill_cp=enabled)):
        assert cp_token_counts.is_minimax_m3_zigzag() is expected


@pytest.mark.parametrize("eligible,global_tokens,expected", [(True, [32], True), (False, [32], False), (True, [0], False)])
def test_hcu_cp_batch_reaches_strategy_without_removed_opt_in(eligible, global_tokens, expected):
    strategy = SimpleNamespace(can_apply=Mock(return_value=eligible))
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
        input_ids=list(range(187)), global_cp_num_tokens_cpu=global_tokens)
    with patch("hcu_sglang.utils.detection.is_hcu", return_value=True), \
            patch("sglang.srt.utils.is_npu", return_value=False), \
            patch("sglang.srt.utils.is_musa", return_value=False), \
            patch.object(cp_token_counts, "is_glm_dsa_interleave", return_value=False), \
            patch.object(cp_token_counts, "is_hyv4_interleave", return_value=False), \
            patch.object(cp_token_counts, "is_minimax_m3_zigzag", return_value=True), \
            patch.object(cp_runtime.C, "get_cp_strategy", return_value=strategy):
        assert cp_runtime.is_cp_active(batch) is expected
    if any(global_tokens):
        strategy.can_apply.assert_called_once_with(187, batch)
