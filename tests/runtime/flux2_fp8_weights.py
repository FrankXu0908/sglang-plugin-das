# SPDX-License-Identifier: Apache-2.0

import json
from functools import partial
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.flux import FluxArchConfig, FluxConfig
from sglang.multimodal_gen.runtime.layers.quantization import fp8
from hcu_sglang.multimodal_gen.loader.flux2_weights import (
    around_requantize,
    inspect_flux2_fp8_checkpoint,
    prepare_flux2_fp8_checkpoint,
)
from hcu_sglang.multimodal_gen.loader import flux2_weights as plugin
from sglang.multimodal_gen.runtime.models.dits.flux_2 import Flux2Transformer2DModel


def test_equal_weight_scales_preserve_fp8_bytes(monkeypatch):
    monkeypatch.setattr(fp8, "cutlass_fp8_supported", lambda: False)
    monkeypatch.setattr(fp8, "dispatch_w8a8_block_fp8_linear", lambda: None)
    monkeypatch.setattr(fp8, "_is_cuda", False)
    monkeypatch.setattr(fp8, "_is_fp8_fnuz", False)

    def unexpected_requantize(**kwargs):
        pytest.fail("Equal scales should preserve the original FP8 encoding")

    monkeypatch.setattr(
        fp8, "requantize_with_max_scale", partial(around_requantize, unexpected_requantize)
    )
    method = fp8.Fp8LinearMethod(
        fp8.Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="static")
    )
    layer = torch.nn.Module()
    encoded = torch.arange(24, dtype=torch.uint8).reshape(6, 4)
    layer.weight = torch.nn.Parameter(
        encoded.view(torch.float8_e4m3fn).clone(), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(torch.full((3,), 0.125))
    layer.input_scale = torch.nn.Parameter(torch.full((3,), 0.25))
    layer.logical_widths = [2, 2, 2]

    method.process_weights_after_loading(layer)

    assert torch.equal(layer.weight.t().view(torch.uint8), encoded)
    assert layer.weight_scale.ndim == 0 and layer.weight_scale.item() == 0.125
    assert layer.input_scale.ndim == 0 and layer.input_scale.item() == 0.25


def write_checkpoint(tmp_path, *, dynamic=False):
    tensors = {
        "double_blocks.0.img_attn.qkv.weight": torch.arange(48)
        .reshape(12, 4)
        .to(torch.float8_e4m3fn),
        "double_blocks.0.txt_attn.qkv.weight": torch.arange(48)
        .reshape(12, 4)
        .to(torch.float8_e4m3fn),
        "double_blocks.0.img_mlp.0.weight": torch.ones(
            24, 4, dtype=torch.float8_e4m3fn
        ),
        "single_blocks.0.linear1.weight": torch.ones(36, 4, dtype=torch.float8_e4m3fn),
        "double_blocks.0.img_attn.norm.query_norm.scale": torch.ones(
            2, dtype=torch.bfloat16
        ),
        "final_layer.adaLN_modulation.1.weight": torch.arange(32)
        .reshape(8, 4)
        .to(torch.bfloat16),
        "img_in.weight": torch.ones(2, 4, dtype=torch.bfloat16),
    }
    layers = {}
    for name in list(tensors):
        if tensors[name].dtype != torch.float8_e4m3fn:
            continue
        prefix = name.removesuffix(".weight")
        layers[prefix] = {"format": "float8_e4m3fn"}
        tensors[prefix + ".weight_scale"] = torch.tensor(0.125)
        if not dynamic:
            tensors[prefix + ".input_scale"] = torch.tensor(0.25)
    path = tmp_path / "model.safetensors"
    metadata = {
        "_quantization_metadata": json.dumps(
            {"format_version": "1.0", "layers": layers}
        )
    }
    save_file(tensors, path, metadata=metadata)
    return str(path), tensors, metadata


@pytest.mark.parametrize("dynamic", [False, True])
def test_config_preserves_activation_scales_and_bf16_layers(tmp_path, dynamic):
    path, _, _ = write_checkpoint(tmp_path, dynamic=dynamic)
    config = inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)
    assert config.is_checkpoint_fp8_serialized
    assert config.activation_scheme == ("dynamic" if dynamic else "static")
    assert set(config.ignored_layers) == {"norm_out.linear", "x_embedder"}


def test_iterator_splits_qkv_preserves_scales_and_swaps_output_modulation(tmp_path):
    path, source, _ = write_checkpoint(tmp_path)
    config = FluxConfig()
    config.update_model_arch(
        {"num_attention_heads": 2, "attention_head_dim": 2, "mlp_ratio": 3.0}
    )
    _, weights = prepare_flux2_fp8_checkpoint(
        [path], Flux2Transformer2DModel.param_names_mapping, config
    )
    converted = dict(weights)
    for modality, projections in (
        ("img", ("to_q", "to_k", "to_v")),
        ("txt", ("add_q_proj", "add_k_proj", "add_v_proj")),
    ):
        original = source[f"double_blocks.0.{modality}_attn.qkv.weight"]
        for projection, expected in zip(projections, original.chunk(3)):
            prefix = f"transformer_blocks.0.attn.{projection}"
            assert torch.equal(
                converted[prefix + ".weight"].view(torch.uint8),
                expected.view(torch.uint8),
            )
            torch.testing.assert_close(
                converted[prefix + ".weight_scale"], torch.tensor([0.125])
            )
            torch.testing.assert_close(
                converted[prefix + ".input_scale"], torch.tensor([0.25])
            )
    torch.testing.assert_close(
        converted["transformer_blocks.0.ff.linear_in.weight_scale"],
        torch.full((2,), 0.125),
    )
    torch.testing.assert_close(
        converted["single_transformer_blocks.0.attn.to_qkv_mlp_proj.input_scale"],
        torch.full((5,), 0.25),
    )
    output_modulation = source["final_layer.adaLN_modulation.1.weight"]
    torch.testing.assert_close(
        converted["norm_out.linear.weight"],
        torch.cat((output_modulation[4:], output_modulation[:4])),
    )
    assert "transformer_blocks.0.attn.norm_q.weight" in converted


def test_packed_dimensions_are_checked_against_model_config(tmp_path):
    path, _, _ = write_checkpoint(tmp_path)
    config = FluxConfig()
    config.update_model_arch(
        {"num_attention_heads": 3, "attention_head_dim": 2, "mlp_ratio": 3.0}
    )
    _, weights = prepare_flux2_fp8_checkpoint(
        [path], Flux2Transformer2DModel.param_names_mapping, config
    )
    with pytest.raises(ValueError, match=r"config expects .*qkv.weight"):
        list(weights)


def test_unquantized_and_preconverted_checkpoints_use_existing_loading(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file({"transformer_blocks.0.attn.to_q.weight": torch.ones(2, 4)}, path)
    assert inspect_flux2_fp8_checkpoint([str(path)], {}) is None
    assert prepare_flux2_fp8_checkpoint([str(path)], {}, FluxConfig()) == (None, None)
    save_file(
        {
            "transformer_blocks.0.attn.to_q.weight": torch.ones(
                2, 4, dtype=torch.float8_e4m3fn
            )
        },
        path,
        metadata={"quantization_config": json.dumps({"quant_method": "fp8"})},
    )
    assert inspect_flux2_fp8_checkpoint([str(path)], {}) is None
    assert prepare_flux2_fp8_checkpoint([str(path)], {}, FluxConfig()) == (None, None)


def test_missing_scale_fails_before_model_construction(tmp_path):
    path, tensors, metadata = write_checkpoint(tmp_path)
    del tensors["double_blocks.0.img_attn.qkv.weight_scale"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="missing checkpoint tensors"):
        inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)


def test_mixed_activation_schemes_are_rejected(tmp_path):
    path, tensors, metadata = write_checkpoint(tmp_path)
    del tensors["double_blocks.0.img_attn.qkv.input_scale"]
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="same activation scheme"):
        inspect_flux2_fp8_checkpoint([path], FluxArchConfig().param_names_mapping)


@pytest.fixture
def registered_hooks():
    from sglang.multimodal_gen.runtime.loader import transformer_load_utils
    from sglang.multimodal_gen.runtime.loader.component_loaders import transformer_loader
    from sglang.srt.plugins.hook_registry import HookRegistry, _propagate_patch

    original_spec = transformer_load_utils.resolve_transformer_quant_load_spec
    original_requant = fp8.requantize_with_max_scale
    cached = ModuleType("_flux2_fp8_cached_load_spec")
    cached.resolve = original_spec
    sys.modules[cached.__name__] = cached
    HookRegistry.reset()
    try:
        plugin.register_hooks()
        HookRegistry.apply_hooks()
        assert transformer_loader.resolve_transformer_quant_load_spec is cached.resolve
        assert cached.resolve is not original_spec
        yield cached.resolve
    finally:
        for module, name, original in (
            (transformer_load_utils, "resolve_transformer_quant_load_spec", original_spec),
            (fp8, "requantize_with_max_scale", original_requant),
        ):
            wrapped = getattr(module, name)
            setattr(module, name, original)
            _propagate_patch(wrapped, original, module)
        sys.modules.pop(cached.__name__)
        HookRegistry.reset()


def test_registered_quantization_and_iterator_reach_shared_loader(tmp_path, registered_hooks):
    path, _, _ = write_checkpoint(tmp_path)
    config = FluxConfig()
    config.update_model_arch(
        {"num_attention_heads": 2, "attention_head_dim": 2, "mlp_ratio": 3.0}
    )
    server_args = SimpleNamespace(
        transformer_weights_path=path,
        pipeline_config=SimpleNamespace(dit_precision="bf16", dit_config=config),
        nunchaku_config=None,
        quantization=None,
        quantization_ignored_layers=None,
        revision="test",
        tp_size=1,
        dit_cpu_offload=False,
        direct_gpu_weight_loading=False,
        text_encoder_cpu_offload=False,
    )
    kwargs = dict(
        hf_config={},
        server_args=server_args,
        safetensors_list=[path],
        component_model_path=str(tmp_path),
        model_cls=Flux2Transformer2DModel,
        cls_name="Flux2Transformer2DModel",
        arch_config=config.arch_config,
    )
    spec = registered_hooks(**kwargs)
    assert isinstance(spec.quant_config, fp8.Fp8Config)
    assert spec.quant_config.is_checkpoint_fp8_serialized
    init_params = {"config": config, "quant_config": spec.runtime_quant_config}
    arguments = dict(
        model_cls=Flux2Transformer2DModel,
        init_params=init_params,
        weight_files=[path],
        server_args=server_args,
    )
    plugin.prepare_transformer_load(arguments)
    converted = dict(arguments["weights_iterator"])
    assert converted["transformer_blocks.0.attn.to_q.weight"].shape == (4, 4)
    assert converted["single_transformer_blocks.0.attn.to_qkv_mlp_proj.input_scale"].shape == (5,)
    sentinel = iter(())
    arguments["weights_iterator"] = sentinel
    plugin.prepare_transformer_load(arguments)
    assert arguments["weights_iterator"] is sentinel
    server_args.quantization = "fp8"
    with pytest.raises(ValueError, match="per-layer metadata"):
        registered_hooks(**kwargs)


def test_registered_equal_scales_preserve_bytes_and_distinct_scales_delegate(registered_hooks):
    encoded = torch.arange(24, dtype=torch.uint8).reshape(6, 4)
    weight = encoded.view(torch.float8_e4m3fn)
    common, output = fp8.requantize_with_max_scale(weight, torch.full((3,), 0.125), [2, 2, 2])
    assert common.item() == 0.125
    assert output is weight
    scales = torch.tensor([0.125, 0.25, 0.5])
    original = Mock(return_value=object())
    assert plugin.around_requantize(original, weight, scales, [2, 2, 2]) is original.return_value
    original.assert_called_once_with(weight=weight, weight_scale=scales, logical_widths=[2, 2, 2])
