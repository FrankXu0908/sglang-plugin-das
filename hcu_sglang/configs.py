"""HCU checkpoint normalization for the pinned official API."""

from __future__ import annotations

from hcu_sglang.utils.detection import is_hcu


def _per_channel_fp8_as_compressed_tensors(quant_config):
    """FP8-Channel checkpoints declare {"quant_method": "fp8", "is_per_channel": true}
    and store [out, 1] weight_scale_inv tensors, which the block/tensor Fp8Config
    cannot load. Serve them through the compressed-tensors W8A8-FP8 channel scheme
    (dynamic per-token activations) that the V4 FP8-Channel checkpoints use; the
    loader already maps weight_scale_inv onto its weight_scale parameters."""
    if not (
        isinstance(quant_config, dict)
        and quant_config.get("quant_method") == "fp8"
        and quant_config.get("is_per_channel")
        and quant_config.get("weight_block_size") is None
        and quant_config.get("activation_scheme", "dynamic") == "dynamic"
    ):
        return quant_config
    return {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": False,
                    "strategy": "channel",
                    "group_size": None,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "symmetric": True,
                    "dynamic": True,
                    "strategy": "token",
                    "group_size": None,
                },
            }
        },
        # wo_a ships in bf16 without a scale.
        "ignore": ["re:.*attn.wo_a.*"],
    }


def after_normalize_deepseek_v41_config(result, values):
    if is_hcu() and "quantization_config" in result:
        result = dict(result)
        result["quantization_config"] = _per_channel_fp8_as_compressed_tensors(
            result["quantization_config"]
        )
    return result


def around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    """Share one raw-config read and parser hook across released formats."""
    from transformers import PretrainedConfig

    from hcu_sglang.models.dspark import normalize_k31_config

    try:
        raw, unused = PretrainedConfig.get_config_dict(
            model, revision=revision, **kwargs
        )
    except OSError:
        return original(self, model, trust_remote_code, revision=revision, **kwargs)

    normalized = normalize_k31_config(raw)
    if normalized is not None:
        from sglang.srt.hf_transformers import get_hf_text_config
        from transformers import Qwen3Config

        config = Qwen3Config.from_dict(normalized, **unused)
        # Run the same RoPE compatibility normalization as the HF parser.
        get_hf_text_config(config)
    else:
        from importlib import import_module

        from hcu_sglang.models.qwen import released_config

        if raw.get("model_type") != released_config.MODEL_TYPE:
            return original(self, model, trust_remote_code, revision=revision, **kwargs)
        qwen4_exp = import_module("sglang.srt.configs.qwen4_exp")
        if hasattr(qwen4_exp, "normalize_qwen4_config_dict"):
            return original(self, model, trust_remote_code, revision=revision, **kwargs)
        normalized = released_config.normalize_released_config(raw)
        config = qwen4_exp.Qwen4ExpConfig.from_dict(normalized, **unused)
    config._name_or_path = str(model)
    return config


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.configs.deepseek_v41.normalize_deepseek_v41_config",
        after_normalize_deepseek_v41_config,
        HookType.AFTER,
    )
    if is_hcu():
        from hcu_sglang.models.qwen import released_config

        released_config.register_hooks()
        HookRegistry.register(
            "sglang.srt.hf_transformers.config.HfModelConfigParser.parse",
            around_parse,
            HookType.AROUND,
        )
