"""HCU checkpoint compatibility for DeepSeek V4 and Kimi K3 DSpark."""

from __future__ import annotations

from hcu_sglang.utils.detection import is_hcu

_K3_NAMES = {
    "context_proj.weight": "fc.weight",
    "context_norm.weight": "hidden_norm.weight",
    "final_norm.weight": "norm.weight",
}


def normalize_k3_config(raw):
    # Inferact counts feature taps in num_target_layers, not backbone depth.
    config = dict(raw)
    config.update(
        model_type="deepseek_v2",
        architectures=["DSparkDraftModel"],
        num_target_layers=raw["target_num_hidden_layers"],
        hcu_k3_dspark=True,
    )
    config.setdefault("block_size", 7)
    config.setdefault("hidden_act", "silu")
    config.setdefault("n_routed_experts", 0)
    config["dflash_config"] = {
        "attention_mode": "mla",
        "causal": True,
        **(raw.get("dflash_config") or {}),
    }
    return config


def before_k3_load_weights(model, weights):
    if not getattr(model.config, "hcu_k3_dspark", False):
        return None
    # Only rename top-level tensors; layer norms inside blocks are unrelated.
    remapped = ((_K3_NAMES.get(name, name), tensor) for name, tensor in weights)
    return (model, remapped), {}


def register_k3_config():
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if "k3_dspark" in CONFIG_MAPPING:
        return

    class K3DSparkConfig(CONFIG_MAPPING["deepseek_v2"]):
        model_type = "k3_dspark"

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            return CONFIG_MAPPING["deepseek_v2"].from_dict(
                normalize_k3_config(config_dict), **kwargs
            )

    AutoConfig.register("k3_dspark", K3DSparkConfig)


def before_load_weights(model, weights):
    if not is_hcu():
        return
    parameter_names = {name for name, _ in model.named_parameters()}
    model._dspark_scale_suffix = (
        "weight_scale"
        if any(name.endswith(".weight_scale") for name in parameter_names)
        else "weight_scale_inv"
    )
    return


def after_remap(mapped, model, name):
    del name
    if not is_hcu() or mapped is None:
        return mapped
    suffix = getattr(model, "_dspark_scale_suffix", "weight_scale_inv")
    if suffix != "weight_scale_inv":
        mapped = mapped.replace(".weight_scale_inv", f".{suffix}")
    return mapped


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    register_k3_config()
    HookRegistry.register(
        "sglang.srt.models.dspark.DSparkDraftMixin.load_weights",
        before_k3_load_weights,
        HookType.BEFORE,
    )

    target = "sglang.srt.models.deepseek_v4_dspark.DeepseekV4ForCausalLMDSpark"
    HookRegistry.register(
        f"{target}.load_weights",
        before_load_weights,
        HookType.BEFORE,
    )
    HookRegistry.register(
        f"{target}._remap_dspark_weight_name",
        after_remap,
        HookType.AFTER,
    )
