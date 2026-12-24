# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Recipe resolver contracts (CPU only).

Covers the three properties the recipe resolver exists for and `setdefault`
could not express:

  1. precedence is explicit > config > auto > default,
  2. every value carries a traceable source, and
  3. a launch whose explicit request contradicts the recipe refuses to start.
"""

import json

import pytest

from hcu_sglang import recipes


def _fp8_config():
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {"model_type": "qwen4_exp_text", "dtype": "bfloat16"},
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "FP8_DYNAMIC": {
                    "weights": {"num_bits": 8, "strategy": "channel", "type": "float"},
                    "input_activations": {
                        "num_bits": 8, "strategy": "token",
                        "type": "float", "dynamic": True,
                    },
                }
            },
        },
    }


def _int8_config():
    cfg = _fp8_config()
    group = cfg["quantization_config"]["config_groups"]["FP8_DYNAMIC"]
    group["weights"]["type"] = "int"
    group["input_activations"]["type"] = "int"
    return cfg


def _bf16_config():
    cfg = _fp8_config()
    cfg.pop("quantization_config")
    return cfg


# --- identity -------------------------------------------------------------

def test_describe_checkpoint_classifies_families():
    assert recipes.describe_checkpoint(_fp8_config())["family"] == "channel_fp8"
    assert recipes.describe_checkpoint(_int8_config())["family"] == "channel_int8"
    assert recipes.describe_checkpoint(_bf16_config())["family"] is None


def test_identity_ignores_directory_name(tmp_path):
    """A renamed checkpoint must still match: identity comes from file content."""
    for name, cfg, want in (
        ("a", _fp8_config(), "qwen38-flash-next-channel-fp8.yaml"),
        ("a", _int8_config(), "qwen38-flash-next-channel-int8.yaml"),
        ("a", _bf16_config(), "qwen38-flash-next-bf16.yaml"),
    ):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg))
        got = recipes.select_recipe(str(d), {})
        assert got is not None, cfg
        assert got[0] == want


def test_unknown_checkpoint_matches_nothing(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert recipes.select_recipe(str(d), {}) is None


@pytest.mark.parametrize("model_path", [None, ""])
def test_missing_model_path_skips_checkpoint_matching(model_path, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_bf16_config()))
    monkeypatch.chdir(tmp_path)
    assert recipes.select_recipe(model_path, {}) is None


# --- precedence -----------------------------------------------------------

def test_precedence_order():
    recipe = {"env": {"K": "default", "ONLY_DEFAULT": "d"}}
    env, sources = recipes.resolve(
        recipe, {}, inherited={"K": "explicit"}, configured={"K": "config"})
    assert env["K"] == "explicit"
    assert sources["K"] == "explicit"
    assert sources["ONLY_DEFAULT"] == "default"


def test_config_beats_auto_and_default():
    recipe = {"env": {"K": "default"}, "auto": {"K": {"value": "auto"}}}
    env, sources = recipes.resolve(recipe, {}, inherited={}, configured={"K": "cfgy"})
    assert (env["K"], sources["K"]) == ("cfgy", "config")


def test_auto_beats_default():
    recipe = {"env": {"K": "default"}, "auto": {"K": {"value": "auto"}}}
    env, sources = recipes.resolve(recipe, {}, inherited={})
    assert (env["K"], sources["K"]) == ("auto", "auto")


def test_explicit_zero_is_not_overridden():
    """0 is a real choice, not 'unset' -- the classic setdefault trap."""
    recipe = {"env": {"SGLANG_USE_LIGHTOP": "1"}}
    env, sources = recipes.resolve(recipe, {}, inherited={"SGLANG_USE_LIGHTOP": "0"})
    assert env["SGLANG_USE_LIGHTOP"] == "0"
    assert sources["SGLANG_USE_LIGHTOP"] == "explicit"


def test_auto_rule_requires_matching_when():
    recipe = {"auto": {"X": {"when": {"moe_a2a_backend": "deepep"}, "value": "256"}}}
    assert recipes.resolve(recipe, {"moe_a2a_backend": "deepep"}, inherited={})[0]["X"] == "256"
    assert "X" not in recipes.resolve(recipe, {"moe_a2a_backend": "none"}, inherited={})[0]


def test_auto_rule_copies_an_arg():
    recipe = {"auto": {"X": {"value": {"arg": "kv_cache_dtype"}}}}
    env, _ = recipes.resolve(recipe, {"kv_cache_dtype": "fp8_e4m3"}, inherited={})
    assert env["X"] == "fp8_e4m3"


# --- traceability ---------------------------------------------------------

def test_format_sources_lists_every_key_with_origin():
    text = recipes.format_sources({"A": "1", "B": "2"}, {"A": "explicit", "B": "default"})
    assert "A=" in text and "(explicit)" in text
    assert "B=" in text and "(default)" in text


# --- conflict -------------------------------------------------------------

def test_require_args_rejects_wrong_tp():
    recipe = {"name": "bf16", "require": [{"args": {"tp_size": ["8"]}}]}
    with pytest.raises(recipes.RecipeError, match="requires --tp-size"):
        recipes.check_require(recipe, {"tp_size": "4"}, {}, {})


def test_require_args_accepts_matching_tp():
    recipe = {"name": "bf16", "require": [{"args": {"tp_size": ["8"]}}]}
    recipes.check_require(recipe, {"tp_size": "8"}, {}, {})


def test_require_env_rejects_wrong_value():
    recipe = {"name": "w4a8", "require": [{"env": {"HCU_W4A8_MOE": "native"}}]}
    with pytest.raises(recipes.RecipeError, match="HCU_W4A8_MOE=native"):
        recipes.check_require(recipe, {}, {"HCU_W4A8_MOE": "triton"}, {})


def test_bf16_recipe_requires_tp8():
    recipe = recipes.load_recipe("qwen38-flash-next-bf16.yaml")
    with pytest.raises(recipes.RecipeError):
        recipes.check_require(recipe, {"tp_size": "4"}, {}, {})


def test_w4a8_recipe_rejects_other_quantization(tmp_path):
    config = _bf16_config()
    config["compression_config"] = {"quant_method": "slimquant_w4a8"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = recipes.parse_launch_args(["--quantization=fp8"])
    assert recipes.select_recipe(str(tmp_path), args) is None


# --- argument scraping ----------------------------------------------------

def test_parse_args_reads_values_and_positional_model():
    args = recipes.parse_launch_args([
        "serve", "/models/X", "--tp-size", "8", "--moe-a2a-backend", "deepep",
        "--enable-dp-attention", "--ple-offload-embedding",
    ])
    assert args["model_path"] == "/models/X"
    assert args["tp_size"] == "8"
    assert args["moe_a2a_backend"] == "deepep"
    assert args["enable_dp_attention"] is True
    assert args["ple_offload_embedding"] is True


def test_parse_args_accepts_model_flag():
    args = recipes.parse_launch_args(["--model-path", "/m/y", "--tp-size", "4"])
    assert args["model_path"] == "/m/y"
    assert args["tp_size"] == "4"


# --- recipe files are well formed ----------------------------------------

def test_every_recipe_declares_match_and_env():
    for name in recipes.list_recipes():
        recipe = recipes.load_recipe(name)
        assert recipe.get("version") == 1, name
        assert recipe.get("name"), name
        assert isinstance(recipe.get("env"), dict), name
        assert recipe["env"] or recipe.get("auto"), name
        for key, rule in recipe.get("auto", {}).items():
            assert isinstance(rule, dict) and "value" in rule, f"{name}: missing value for {key}"
        assert recipe.get("match"), name
        for key, value in recipe["env"].items():
            assert isinstance(value, str), f"{name}: {key} must be a string"


def test_recipe_names_are_unique_and_safe():
    names = [recipes.load_recipe(n)["name"] for n in recipes.list_recipes()]
    assert len(names) == len(set(names))


def test_kimi_recipes_are_source_builtins():
    """Kimi operator defaults must not depend on a sidecar YAML file."""
    for name in ("kimi-k27-code-w4a16.yaml", "kimi-k3-w4a8.yaml"):
        assert name in recipes._BUILTIN_RECIPES
        assert recipes.load_recipe(name)["env"]


def test_w4a8_is_not_captured_by_the_bf16_recipe(tmp_path):
    """Regression: W4A8 reports family=null (quant selector is a CLI flag), so
    the BF16 recipe's `family: null` matched it first and the launch was then
    refused by BF16's tp8 requirement."""
    cfg = _bf16_config()  # same shape as the w4a8 checkpoint on disk
    d = tmp_path / "w4a8"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    args = recipes.parse_launch_args(
        ["serve", str(d), "--tp-size", "4", "--quantization", "slimquant_w4a8_marlin"])
    got = recipes.select_recipe(str(d), args)
    assert got is not None
    assert got[0] == "qwen38-flash-next-mixed-w4a8.yaml"


def test_bf16_still_matches_without_the_w4a8_flag(tmp_path):
    d = tmp_path / "bf16"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_bf16_config()))
    args = recipes.parse_launch_args(["serve", str(d), "--tp-size", "8"])
    got = recipes.select_recipe(str(d), args)
    assert got is not None
    assert got[0] == "qwen38-flash-next-bf16.yaml"


def test_env_not_ignores_unset_key():
    """`unset` and `0` mean the same thing; demanding an explicit 0 produced a
    false conflict on the INT8 recipe."""
    recipe = {"name": "int8",
              "require": [{"env_not": {"SGLANG_USE_FP8_W8A8_MOE": ["1", "true"]}}]}
    recipes.check_require(recipe, {}, {}, {})  # must not raise


def test_env_not_rejects_forbidden_value():
    recipe = {"name": "int8",
              "require": [{"env_not": {"SGLANG_USE_FP8_W8A8_MOE": ["1", "true"]}}]}
    with pytest.raises(recipes.RecipeError, match="contradicts this recipe"):
        recipes.check_require(recipe, {}, {"SGLANG_USE_FP8_W8A8_MOE": "1"}, {})


def test_env_not_allows_zero():
    recipe = {"name": "int8",
              "require": [{"env_not": {"SGLANG_USE_FP8_W8A8_MOE": ["1", "true"]}}]}
    recipes.check_require(recipe, {}, {"SGLANG_USE_FP8_W8A8_MOE": "0"}, {})


def test_int8_recipe_loads_with_env_not():
    recipe = recipes.load_recipe("qwen38-flash-next-channel-int8.yaml")
    recipes.check_require(recipe, {"tp_size": "4"}, {}, {})


@pytest.mark.parametrize("name", ["bf16", "channel-fp8", "channel-int8"])
def test_qwen38_v1_pd_uses_native_storage(name):
    recipe = recipes.load_recipe(f"qwen38-flash-next-{name}.yaml")
    args = recipes.parse_launch_args(["--tp-size", "8", "--disaggregation-mode", "prefill"])
    env, sources = recipes.resolve(recipe, args, inherited={})
    recipes.check_require(recipe, args, env, sources)
    assert env["SGLANG_HCU_QWEN4_KV_STORAGE"] == env["SGLANG_HCU_QWEN4_PD"] == "1"
    assert "SGLANG_HCU_QWEN4_W4A8" not in env
    assert "SGLANG_QWEN4_ROUTED_INT8" not in env


@pytest.mark.parametrize("name", ["bf16", "channel-fp8", "channel-int8"])
def test_qwen38_native_paged_decode_default_and_override(name):
    recipe = recipes.load_recipe(f"qwen38-flash-next-{name}.yaml")
    args = recipes.parse_launch_args(["--tp-size", "8" if name == "bf16" else "4"])
    key = "SGLANG_HCU_QSA_DECODE_IMPL"
    env, sources = recipes.resolve(recipe, args, inherited={})
    assert (env[key], sources[key]) == ("native-paged", "default")
    env, sources = recipes.resolve(recipe, args, inherited={key: "triton"})
    assert (env[key], sources[key]) == ("triton", "explicit")


def test_qwen4_35b_bf16_and_slimquant_release(tmp_path):
    decode_impl = "SGLANG_HCU_QSA_DECODE_IMPL"
    cfg = _bf16_config()
    cfg["text_config"].update(hidden_size=2048, num_experts=256)
    for model_type in ["qwen4_exp", "qwen4_moe"]:
        cfg["model_type"] = model_type
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        args = recipes.parse_launch_args(["--tp-size", "2", "--ep-size", "2", "--attn-dp-size", "2"])
        name, recipe = recipes.select_recipe(str(tmp_path), args)
        assert name == "qwen4-35b-a3b-bf16.yaml"
        assert recipe["env"]["SGLANG_ROCM_USE_AITER_MOE"] == "1"
        env, sources = recipes.resolve(recipe, args, inherited={})
        assert (env[decode_impl], sources[decode_impl]) == ("native-paged", "default")
        env, sources = recipes.resolve(recipe, args, inherited={decode_impl: "triton"})
        assert (env[decode_impl], sources[decode_impl]) == ("triton", "explicit")
    cfg["compression_config"] = {"quant_method": "slimquant_w8a8"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    name, recipe = recipes.select_recipe(str(tmp_path), args)
    assert name == "qwen38-flash-next-channel-int8.yaml"
    assert recipe["env"]["W8A8_SUPPORT_METHODS"] == "3"
    assert recipe["env"][decode_impl] == "native-paged"
