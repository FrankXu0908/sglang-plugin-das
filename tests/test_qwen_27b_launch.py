# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from types import ModuleType

import pytest

from hcu_sglang import recipes
from hcu_sglang.serve_defaults import apply_qwen4_serve_defaults


DEFAULT_FLAGS = ("SGLANG_USE_CAUSAL_CONV1D", "SGLANG_USE_AITER_LINEAR_ATTN")


@pytest.fixture
def checkpoint(monkeypatch):
    detection = ModuleType("hcu_sglang.utils.detection")
    detection.is_hcu = lambda: True
    monkeypatch.setitem(sys.modules, detection.__name__, detection)
    # The launcher writes defaults into os.environ when re-exec is disabled.
    monkeypatch.setattr(os, "environ", {})
    return {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text", "dtype": "bfloat16",
            "hidden_size": 5120, "num_hidden_layers": 64, "intermediate_size": 17408,
        },
    }


def launch(path, config, *extra):
    (path / "config.json").write_text(json.dumps(config))
    return apply_qwen4_serve_defaults([
        "serve", "--model-path", str(path), "--tp-size", "2", "--attention-backend=fa3", *extra,
    ])


def channel(kind):
    return {
        "quant_method": "compressed-tensors",
        "config_groups": {"g": {
            "weights": {"num_bits": 8, "strategy": "channel", "type": kind},
            "input_activations": {
                "num_bits": 8, "strategy": "token", "type": kind, "dynamic": True,
            },
        }},
    }


@pytest.mark.parametrize("field,kind", [
    (None, None), ("quantization_config", "float"), ("compression_config", "float"),
    ("quantization_config", "int"), ("compression_config", "int"),
])
@pytest.mark.parametrize("flag", DEFAULT_FLAGS)
def test_27b_defaults(tmp_path, checkpoint, field, kind, capsys, flag):
    if field:
        checkpoint[field] = channel(kind)
    assert launch(tmp_path, checkpoint)[flag] == "1"
    assert os.environ[flag] == "1"
    assert f"{flag}=1(default)" in capsys.readouterr().err
    assert launch(tmp_path, checkpoint) == {}


@pytest.mark.parametrize("flag", DEFAULT_FLAGS)
def test_27b_override(tmp_path, checkpoint, monkeypatch, flag):
    monkeypatch.setattr(recipes, "_operator_config", lambda: {flag: "0"})
    assert launch(tmp_path, checkpoint)[flag] == "0"
    monkeypatch.setattr(recipes, "_operator_config", lambda: {flag: "1"})
    assert flag not in launch(tmp_path, checkpoint)
    assert os.environ[flag] == "0"


@pytest.mark.parametrize("changes", [
    {"hidden_size": 4096}, {"num_hidden_layers": 32}, {"intermediate_size": 8192},
    {"dtype": "float16"}, {"model_type": "qwen3_5_moe_text"},
    {"quantization_config": {"quant_method": "awq"}},
    {"compression_config": {"quant_method": "slimquant_w4a8"}},
])
def test_other_checkpoints(tmp_path, checkpoint, changes):
    checkpoint["text_config"].update(changes)
    assert not launch(tmp_path, checkpoint)


def test_incompatible_quantization(tmp_path, checkpoint):
    assert not launch(tmp_path, checkpoint, "--quantization=fp8")
    quant = channel("int")
    quant["config_groups"]["g"]["weights"]["num_bits"] = 4
    checkpoint["compression_config"] = quant
    assert not launch(tmp_path, checkpoint)


def test_no_hcu(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(sys.modules["hcu_sglang.utils.detection"], "is_hcu", lambda: False)
    assert not launch(tmp_path, checkpoint)


@pytest.mark.parametrize("flag", DEFAULT_FLAGS)
def test_reexec_uses_original_launch_once(tmp_path, checkpoint, monkeypatch, flag):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    args = ["serve", "--model=" + str(tmp_path), "--attention-backend", "fa3"]
    original = [sys.executable, "/bin/sglang", *args]
    monkeypatch.setattr(sys, "argv", original[1:])
    monkeypatch.setattr(sys, "orig_argv", original, raising=False)
    calls = []

    def record_exec(executable, argv, env):
        calls.append((executable, argv, env[flag], env[recipes.REEXEC_MARKER]))

    monkeypatch.setattr(os, "execve", record_exec)
    applied = apply_qwen4_serve_defaults()
    assert applied[flag] == "1"
    assert calls == [(sys.executable, original, "1", str(os.getpid()))]
    for key, value in applied.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(recipes.REEXEC_MARKER, str(os.getpid()))
    assert apply_qwen4_serve_defaults() == {}
    assert len(calls) == 1


def test_conflicting_or_incomplete_groups(tmp_path, checkpoint):
    checkpoint["compression_config"] = channel("int")
    checkpoint["quantization_config"] = channel("float")
    assert not launch(tmp_path, checkpoint)
    del checkpoint["quantization_config"]
    checkpoint["compression_config"]["config_groups"]["bad"] = None
    assert not launch(tmp_path, checkpoint)

@pytest.mark.parametrize("extra", [
    ["--attention-backend", "triton"], ["--disaggregation-mode=prefill"],
    ["--disaggregation-mode", "decode"], ["--decode-attention-backend=triton"],
    ["--prefill-attention-backend", "triton"],
])
def test_layout_requires_fa3_ifb(tmp_path, checkpoint, extra):
    assert "SGLANG_KV_LAYOUT_HCU_FA" not in launch(tmp_path, checkpoint, *extra)
    assert "SGLANG_KV_LAYOUT_HCU_FA" not in os.environ


def test_layout_does_not_select_fa3(tmp_path, checkpoint):
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    assert "SGLANG_KV_LAYOUT_HCU_FA" not in apply_qwen4_serve_defaults(["serve", str(tmp_path)])
    assert "SGLANG_KV_LAYOUT_HCU_FA" not in os.environ
