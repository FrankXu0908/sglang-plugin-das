# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

from hcu_sglang import configs
from hcu_sglang.models.qwen import released_config


def _released():
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"model_type": "qwen4_moe_text", "dtype": "bfloat16", "num_experts": 256},
        "vision_config": {"model_type": "qwen4_moe_vision", "depth": 24},
    }


def _flash_next():
    return {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {"model_type": "qwen4_exp_text", "dtype": "bfloat16"},
    }


def test_release_alias_matches_the_existing_qwen4_classes():
    original = _released()
    assert released_config.normalize_released_config(original) == {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "num_experts": 256,
            "source_model_type": "qwen4_moe",
        },
        "vision_config": {"model_type": "qwen4_exp", "depth": 24},
    }
    assert original == _released()
    assert released_config.normalize_released_config(_flash_next()) is None


def test_parse_routes_the_original_and_released_config(monkeypatch):
    raw = _released()
    original_calls = []
    input_kwargs = {"cache_dir": "/cache", "revision": "known"}

    def get_config_dict(model, **kwargs):
        assert model == "repo/model"
        assert kwargs == input_kwargs
        return raw, {"attn_implementation": "eager"}

    def from_dict(values, **kwargs):
        assert kwargs == {"attn_implementation": "eager"}
        return SimpleNamespace(values=values)

    def original(*args, **kwargs):
        original_calls.append((args, kwargs))
        return "original"

    transformers = ModuleType("transformers")
    transformers.PretrainedConfig = SimpleNamespace(get_config_dict=get_config_dict)
    plugin_config = ModuleType("sglang.srt.configs.qwen4_exp")
    plugin_config.Qwen4ExpConfig = SimpleNamespace(from_dict=from_dict)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "sglang.srt.configs.qwen4_exp", plugin_config)

    parser = object()
    config = configs.around_parse(
        original, parser, "repo/model", True, **input_kwargs
    )
    assert config._name_or_path == "repo/model"
    assert config.values["text_config"]["source_model_type"] == "qwen4_moe"
    assert original_calls == []

    raw = _flash_next()
    assert configs.around_parse(
        original, parser, "repo/model", True, **input_kwargs
    ) == "original"
    assert original_calls == [(
        (parser, "repo/model", True),
        {"revision": "known", "cache_dir": "/cache"},
    )]


def _slimquant_w8a8_ignore():
    return [
        r"re:.*self_attn\.o_proj(?:\.|$)",
        r"re:.*linear_attn\.out_proj(?:\.|$)",
        r"re:.*mlp\.gate(?:\.|$)",
        r"re:.*visual.*",
        r"re:^mtp\.fc_.*",
    ]


def _w8a8_released():
    """The shape of Qwen4-35B-A3B-w8a8-slimquant/config.json."""
    compression = {
        "activation_scheme": "dynamic",
        "ignore": _slimquant_w8a8_ignore(),
        "mixed_precision": {
            "experts": {
                "format": "int8-per-channel",
                "modules": ["model.language_model.layers.*.mlp.experts.gate_up_proj"],
                "scope": "per_channel",
                "weight_bits": 8,
            },
            "ngram_embedding": {
                "format": "int8",
                "modules": ["model.language_model.layers.*.ple.ple_embedding.ngram_embedding.shard_*"],
                "scope": "per_channel",
                "weight_bits": 8,
            },
            "w8a8_include": {
                "activation_bits": 8,
                "activation_scheme": "dynamic_per_token",
                "format": "int8-per-channel",
                "modules": ["model.language_model.layers.*.self_attn.q_proj"],
                "scope": "per_channel",
                "weight_bits": 8,
            },
        },
        "quant_method": "slimquant_w8a8",
    }
    return {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "num_experts": 256,
            "ple_embedding_dtype": "int8",
            "compression_config": compression,
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
        "compression_config": compression,
    }


def test_slimquant_w8a8_becomes_compressed_tensors_int8():
    original = _w8a8_released()
    normalized = released_config.normalize_released_config(original)

    assert original["compression_config"]["quant_method"] == "slimquant_w8a8"
    assert "compression_config" not in normalized
    assert "compression_config" not in normalized["text_config"]

    for container in (normalized, normalized["text_config"]):
        quant = container["quantization_config"]
        assert quant["quant_method"] == "compressed-tensors"
        assert quant["format"] == "int-quantized"
        default = quant["config_groups"]["default"]
        assert default["targets"] == ["Linear"]
        assert default["weights"]["num_bits"] == 8
        assert default["weights"]["strategy"] == "channel"
        assert default["weights"]["dynamic"] is False
        assert default["weights"]["symmetric"] is True
        assert default["input_activations"]["num_bits"] == 8
        assert default["input_activations"]["strategy"] == "token"
        assert default["input_activations"]["dynamic"] is True
        assert "re:.*ngram_embedding.*" in quant["config_groups"]["ngram_embedding"]["targets"]


def test_slimquant_w8a8_keeps_the_release_ignore_list():
    normalized = released_config.normalize_released_config(_w8a8_released())
    ignore = normalized["quantization_config"]["ignore"]
    for pattern in _slimquant_w8a8_ignore():
        assert pattern in ignore
    # PLE projections and convs stay bf16; only the ngram table is int8.
    assert r"re:.*\.ple\.(?!ple_embedding\.ngram_embedding\.).*" in ignore


def test_flash_next_int8_config_is_left_alone():
    """qwen4_exp checkpoints already carry a usable quantization_config."""
    flash = _flash_next()
    flash["quantization_config"] = {"quant_method": "compressed-tensors"}
    assert released_config.normalize_released_config(flash) is None


def test_other_quant_methods_are_not_rewritten():
    released = _released()
    released["text_config"]["compression_config"] = {
        "ignore": [],
        "mixed_precision": {},
        "quant_method": "slimquant_w4a8",
    }
    normalized = released_config.normalize_released_config(released)
    assert normalized["text_config"]["compression_config"]["quant_method"] == "slimquant_w4a8"
    assert "quantization_config" not in normalized["text_config"]
