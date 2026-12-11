# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections.abc import Generator
from inspect import signature

import torch
from safetensors import safe_open

from sglang.multimodal_gen.runtime.layers.quantization.fp8 import Fp8Config
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.quantization_utils import (
    inspect_comfy_quant_markers,
)

logger = init_logger(__name__)
_PACKED_QKV = re.compile(r"double_blocks\.(\d+)\.(img|txt)_attn\.qkv\.(.+)")


def around_quant_load_spec(original_fn, *args, **kwargs):
    bound = signature(original_fn).bind(*args, **kwargs)
    bound.apply_defaults()
    arguments = bound.arguments
    if (
        arguments["model_cls"].__name__ != "Flux2Transformer2DModel"
        or arguments["gguf_file"] is not None
        or arguments["checkpoint_quant_config"] is not None
        or arguments["server_args"].transformer_weights_path is None
    ):
        return original_fn(*args, **kwargs)
    quant_config = inspect_flux2_fp8_checkpoint(
        arguments["safetensors_list"], arguments["model_cls"].param_names_mapping
    )
    if quant_config is None:
        return original_fn(*args, **kwargs)
    arguments["checkpoint_quant_config"] = quant_config
    return original_fn(*bound.args, **bound.kwargs)


def prepare_transformer_load(arguments):
    if (
        arguments["model_cls"].__name__ != "Flux2Transformer2DModel"
        or arguments.get("weights_iterator") is not None
        or arguments["server_args"].transformer_weights_path is None
    ):
        return
    quant_config = arguments["init_params"].get("quant_config")
    if not isinstance(quant_config, Fp8Config) or not quant_config.is_checkpoint_fp8_serialized:
        return
    resolved, weights = prepare_flux2_fp8_checkpoint(
        arguments["weight_files"],
        arguments["model_cls"].param_names_mapping,
        arguments["init_params"]["config"],
    )
    if resolved is not None:
        arguments["weights_iterator"] = weights


def around_requantize(original_fn, weight, weight_scale, logical_widths):
    if (
        weight_scale.ndim == 1
        and weight_scale.numel() > 0
        and torch.equal(weight_scale, weight_scale[:1].expand_as(weight_scale))
    ):
        return weight_scale[0], weight
    return original_fn(
        weight=weight, weight_scale=weight_scale, logical_widths=logical_widths
    )


def register_hooks(registry=None):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        HookRegistry = registry
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.loader.transformer_load_utils."
        "resolve_transformer_quant_load_spec",
        around_quant_load_spec,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.quantization.fp8.requantize_with_max_scale",
        around_requantize,
        HookType.AROUND,
    )


def prepare_flux2_fp8_checkpoint(paths: list[str], param_names_mapping: dict, config):
    quant_config = inspect_flux2_fp8_checkpoint(paths, param_names_mapping)
    if quant_config is None:
        return None, None

    hidden_size = config.num_attention_heads * config.attention_head_dim
    logger.info("Converting packed FLUX.2 FP8 weights while loading")
    return quant_config, flux2_fp8_weights_iterator(
        paths,
        param_names_mapping,
        hidden_size=hidden_size,
        mlp_hidden_size=int(hidden_size * config.mlp_ratio),
    )


def inspect_flux2_fp8_checkpoint(
    paths: list[str], param_names_mapping: dict
) -> Fp8Config | None:
    packed_fp8 = False
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            serialized = (checkpoint.metadata() or {}).get("_quantization_metadata")
            if serialized is None:
                continue
            layers = json.loads(serialized).get("layers", {})
            packed_fp8 |= any(
                _PACKED_QKV.fullmatch(f"{prefix}.weight")
                and marker.get("format") == "float8_e4m3fn"
                for prefix, marker in layers.items()
            )
    if not packed_fp8:
        return None

    markers = inspect_comfy_quant_markers(paths)
    if not markers or any(
        marker.get("format") != "float8_e4m3fn" for marker in markers.values()
    ):
        raise ValueError("FLUX.2 packed FP8 requires float8_e4m3fn layer markers")

    activation_schemes = {marker["_activation_scheme"] for marker in markers.values()}
    if len(activation_schemes) != 1:
        raise ValueError("FLUX.2 FP8 layers must use the same activation scheme")

    mapper = get_param_names_mapping(param_names_mapping)
    ignored_layers = []
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                prefix, _, suffix = name.rpartition(".")
                tensor = checkpoint.get_slice(name)
                shape = tensor.get_shape()
                if suffix == "weight":
                    if prefix in markers:
                        if len(shape) != 2 or tensor.get_dtype() != "F8_E4M3":
                            raise ValueError(f"Expected a 2D FP8 weight for {name}")
                    elif len(shape) == 2 and tensor.get_dtype() in ("BF16", "F16", "F32"):
                        ignored_layers.append(mapper(name)[0].removesuffix(".weight"))
                elif suffix in ("input_scale", "weight_scale") and shape not in ([], [1]):
                    raise ValueError(f"FLUX.2 FP8 requires a scalar scale for {name}")

    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme=activation_schemes.pop(),
        ignored_layers=ignored_layers,
    )


def flux2_fp8_weights_iterator(
    paths: list[str], param_names_mapping: dict, *, hidden_size: int, mlp_hidden_size: int
) -> Generator[tuple[str, torch.Tensor], None, None]:
    mapper = get_param_names_mapping(param_names_mapping)
    for name, tensor in safetensors_weights_iterator(paths):
        qkv = _PACKED_QKV.fullmatch(name)
        if qkv:
            block, modality, suffix = qkv.groups()
            projections = (
                ("to_q", "to_k", "to_v")
                if modality == "img"
                else ("add_q_proj", "add_k_proj", "add_v_proj")
            )
            if suffix in ("weight", "bias"):
                expected_shape = (3 * hidden_size,)
                if suffix == "weight":
                    expected_shape += (hidden_size,)
                if tensor.shape != expected_shape:
                    raise ValueError(
                        f"FLUX.2 config expects {name} with shape {expected_shape}, "
                        f"got {tuple(tensor.shape)}"
                    )
                parts = tensor.split(hidden_size, dim=0)
            elif suffix in ("input_scale", "weight_scale"):
                parts = (tensor.reshape(1),) * 3
            else:
                raise ValueError(f"Unsupported FLUX.2 QKV tensor {name}")
            for projection, part in zip(projections, parts):
                yield f"transformer_blocks.{block}.attn.{projection}.{suffix}", part
            continue

        target = mapper(name)[0]
        if name in (
            "final_layer.adaLN_modulation.1.weight",
            "final_layer.adaLN_modulation.1.bias",
        ):
            if tensor.shape[0] != 2 * hidden_size:
                raise ValueError(
                    f"FLUX.2 config expects {name} with {2 * hidden_size} rows, "
                    f"got {tensor.shape[0]}"
                )
            first, second = tensor.split(hidden_size, dim=0)
            tensor = torch.cat((second, first), dim=0)
        prefix, _, suffix = target.rpartition(".")
        if prefix.endswith(".attn.to_qkv_mlp_proj"):
            widths = (hidden_size,) * 3 + (mlp_hidden_size,) * 2
        elif prefix.endswith((".ff.linear_in", ".ff_context.linear_in")):
            widths = (mlp_hidden_size,) * 2
        else:
            widths = ()
        if suffix in ("input_scale", "weight_scale"):
            tensor = tensor.reshape(1).expand(len(widths) or 1).clone()
        elif widths and suffix in ("weight", "bias") and tensor.shape[0] != sum(widths):
            raise ValueError(
                f"FLUX.2 config expects {name} with {sum(widths)} rows, "
                f"got {tensor.shape[0]}"
            )
        yield target, tensor
