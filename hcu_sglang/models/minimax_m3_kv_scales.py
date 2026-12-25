from __future__ import annotations

import math
import re

import torch
from safetensors import safe_open

from hcu_sglang.utils.detection import is_hcu


_SCALE_KEY = re.compile(
    r"language_model\.model\.layers\.(\d+)\.self_attn\.(k_scale|v_scale)"
)


def load_kv_cache_scales(self, quantization_param_path: str) -> None:
    scales = {}
    with safe_open(quantization_param_path, framework="pt", device="cpu") as file:
        for key in file.keys():
            match = _SCALE_KEY.fullmatch(key)
            if match is None:
                raise ValueError(f"Unexpected MiniMax-M3 KV scale key: {key}")
            layer_id, name = int(match.group(1)), match.group(2)
            value = float(file.get_tensor(key).item())
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid MiniMax-M3 KV scale for {key}: {value}")
            scales[(layer_id, name)] = value

    layers = self.model.layers
    expected = {
        (layer_id, name)
        for layer_id in range(len(layers))
        for name in ("k_scale", "v_scale")
    }
    if scales.keys() != expected:
        raise ValueError(
            f"MiniMax-M3 KV scale keys differ from model layers: "
            f"missing={sorted(expected - scales.keys())}, "
            f"extra={sorted(scales.keys() - expected)}"
        )

    for layer_id, layer in enumerate(layers):
        attention = layer.self_attn.attn
        for name in ("k_scale", "v_scale"):
            scale_tensor = getattr(attention, name, None)
            if not isinstance(scale_tensor, torch.Tensor) or scale_tensor.numel() != 1:
                raise RuntimeError(f"MiniMax-M3 attention layer {layer_id} lacks {name}")
            value = scales[(layer_id, name)]
            with torch.no_grad():
                scale_tensor.fill_(value)
            setattr(attention, f"{name}_float", value)


def around_load_kv_cache_scales(original, *, model, kv_cache_dtype, device):
    architectures = getattr(getattr(model, "config", None), "architectures", None) or ()
    if "LlamaForCausalLMEagle3" in architectures:
        from sglang.srt.runtime_context import get_spec

        if get_spec().speculative_draft_kv_cache_dtype == "bf16":
            return None
    return original(model=model, kv_cache_dtype=kv_cache_dtype, device=device)


def register_hooks() -> None:
    if not is_hcu():
        return
    from sglang.srt.models.minimax_m3 import MiniMaxM3SparseForCausalLM
    from sglang.srt.models.minimax_m3_vl import (
        MiniMaxM3SparseForConditionalGeneration,
    )

    for model_class in (
        MiniMaxM3SparseForCausalLM,
        MiniMaxM3SparseForConditionalGeneration,
    ):
        if not hasattr(model_class, "load_kv_cache_scales"):
            model_class.load_kv_cache_scales = load_kv_cache_scales

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.load_kv_cache_scales",
        around_load_kv_cache_scales,
        HookType.AROUND,
    )
