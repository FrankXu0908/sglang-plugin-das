# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from types import ModuleType

import pytest

from hcu_sglang import recipes
from hcu_sglang.serve_defaults import apply_qwen4_serve_defaults

HSA = "HSA_USERPTR_FOR_PAGED_MEM"
PIN = "SGLANG_PLE_PIN_MEMORY"
OFFLOAD = "--ple-offload-embedding"


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "dtype": "bfloat16",
            "num_hidden_layers": 40, "hidden_size": 2048, "num_experts": 256,
            "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "ple_layer_ids": [2], "ngram_vocab_size_base": 10_000_000,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def resolve(path, *options, inherited=None, configured=None):
    args = recipes.parse_launch_args(["serve", str(path), *options])
    selected = recipes.select_recipe(str(path), args)
    if selected is None:
        return {}, {}
    return recipes.resolve(selected[1], args, inherited=inherited or {}, configured=configured)


@pytest.mark.parametrize("backend", [[], ["--ple-offload-backend", "pinned"], ["--ple-offload-backend=pinned"]])
@pytest.mark.parametrize("view", [False, True])
def test_offload_preserves_existing_recipe(checkpoint, backend, view):
    if view:
        path = checkpoint / "config.json"
        config = json.loads(path.read_text())
        config["model_type"] = "qwen4_exp"
        config["text_config"].update(model_type="qwen4_exp_text", source_model_type="qwen4_moe")
        path.write_text(json.dumps(config))
    args = ["--disaggregation-mode=decode", "--moe-a2a-backend", "deepep"]
    baseline, _ = resolve(checkpoint, *args)
    env, sources = resolve(checkpoint, OFFLOAD, *backend, *args)
    assert HSA not in baseline
    assert env == {**baseline, HSA: "0"}
    assert sources[HSA] == "auto"
    assert env["SGLANG_HCU_QWEN4_KV_STORAGE"] == env["SGLANG_HCU_QWEN4_PD"] == "1"
    assert env["SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] == "256"


@pytest.mark.parametrize("args", [
    [], ["--ple-offload-backend=pinned"], ["--no-ple-offload-embedding"],
    [OFFLOAD, "--no-ple-offload-embedding"], [OFFLOAD, "--ple-offload-backend", "file"],
    [OFFLOAD, "--ple-offload-backend=file"], [OFFLOAD, "--dtype=float16"],
    [OFFLOAD, "--quantization=fp8"],
])
def test_no_implicit_hsa_setting(checkpoint, args):
    assert HSA not in resolve(checkpoint, *args)[0]


@pytest.mark.parametrize("change", [
    {"num_hidden_layers": 48}, {"ple_layer_ids": [1]}, {"model_type": "other"},
    {"quantization_config": {"quant_method": "fp8"}},
    {"compression_config": {"quant_method": "slimquant_w8a8"}},
    {"ple_embedding_dtype": "float8_e4m3fn"},
    {"ngram_vocab_size_base": 20_000_000},
])
def test_other_tables_and_precision(checkpoint, change):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["text_config"].update(change)
    path.write_text(json.dumps(config))
    assert HSA not in resolve(checkpoint, OFFLOAD)[0]


@pytest.mark.parametrize("hidden_size", [2048, 4096])
def test_other_model_using_ple(checkpoint, hidden_size):
    path = checkpoint / "config.json"
    config = json.loads(path.read_text())
    config["model_type"] = "qwen4_exp"
    config["text_config"].update(model_type="qwen4_exp_text", hidden_size=hidden_size)
    path.write_text(json.dumps(config))
    env, _ = resolve(checkpoint, OFFLOAD, "--tp-size=8")
    assert env["SGLANG_USE_LIGHTOP"] == "1"
    assert HSA not in env


@pytest.mark.parametrize("explicit,configured,value,source", [
    ({HSA: "1"}, {HSA: "0"}, "1", "explicit"),
    ({HSA: "0"}, {HSA: "1"}, "0", "explicit"),
    ({}, {HSA: "1"}, "1", "config"),
    ({PIN: " OFF "}, {}, None, None),
    ({}, {PIN: "off"}, None, None),
    ({PIN: "auto"}, {PIN: "off"}, "0", "auto"),
])
def test_override(checkpoint, explicit, configured, value, source):
    env, sources = resolve(checkpoint, OFFLOAD, inherited=explicit, configured=configured)
    assert (env.get(HSA), sources.get(HSA)) == (value, source)
    assert env["SGLANG_HCU_QWEN4_KV_STORAGE"] == "1"


def test_serve_reexec_once(checkpoint, monkeypatch, capsys):
    detection = ModuleType("hcu_sglang.utils.detection")
    detection.is_hcu = lambda: True
    monkeypatch.setitem(sys.modules, detection.__name__, detection)
    monkeypatch.setattr(recipes, "_operator_config", lambda: {})
    for key in (HSA, PIN, recipes.REEXEC_MARKER):
        monkeypatch.delenv(key, raising=False)
    args = ["--model-path", str(checkpoint), OFFLOAD]
    original = [sys.executable, "-m", "sglang.launch_server", *args]
    monkeypatch.setattr(sys, "argv", ["sglang/launch_server.py", *args])
    monkeypatch.setattr(sys, "orig_argv", original, raising=False)
    calls = []
    monkeypatch.setattr(os, "execve", lambda exe, argv, env: calls.append((argv, env)))
    assert apply_qwen4_serve_defaults()[HSA] == "0"
    (argv, env), = calls
    assert argv == original
    assert env[HSA] == "0"
    assert HSA not in os.environ
    assert HSA + "=0(auto)" in capsys.readouterr().err
    for key, value in env.items():
        if key not in os.environ:
            monkeypatch.setenv(key, value)
    assert apply_qwen4_serve_defaults() == {}
    assert len(calls) == 1
