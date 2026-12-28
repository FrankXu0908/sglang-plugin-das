"""MiniMax-H3 HCU backend selection and QK-Norm compatibility."""

from __future__ import annotations

from typing import Any, Callable

import torch

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu

def around_apply_qk_norm(
    original: Callable[..., Any], q, k, q_norm, k_norm, head_dim: int
):
    if not is_hcu():
        return original(q, k, q_norm, k_norm, head_dim)
    if (
        q.is_cuda
        and q.dtype == k.dtype == torch.bfloat16
        and not torch.compiler.is_compiling()
        and get_gcn_arch(q.device.index).partition(":")[0] == "gfx936"
    ):
        from sglang.kernels.ops.layernorm.norm import can_use_fused_inplace_qknorm

        if can_use_fused_inplace_qknorm(head_dim, q.dtype):
            return original(q, k, q_norm, k_norm, head_dim)
    return q_norm(q), k_norm(k)


def after_dit_init(result, model, config, hf_config, quant_config=None, *args, **kwargs):
    if (
        not is_hcu()
        or quant_config is not None
        or not model.arch.checkpoint_uses_diffusers_layout
    ):
        return result

    preprocess = model.preprocess_loaded_state_dict
    length = model.arch.rope_inv_freq_len
    theta = hf_config.get("rope_theta", 10000.0)

    def with_rope(weights):
        seen = False
        for name, tensor in preprocess(weights):
            if name == "rope.inv_freq":
                seen = True
            yield name, tensor
        if not seen:
            powers = torch.tensor(
                [theta ** (i / length) for i in range(length)],
                dtype=torch.float32,
                device="cpu",
            )
            yield "rope.inv_freq", powers.reciprocal()

    model.preprocess_loaded_state_dict = with_rope
    return result


def after_post_load_weights(result: Any, model: Any) -> Any:
    if is_hcu():
        model._resolve_attention_backend_once()
        from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

        qkv = get_bool_env_var("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_QKV_GEMM", "true")
        fc1 = get_bool_env_var("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FC1_GEMM", "true")
        fc2 = get_bool_env_var("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FC2_GEMM", "true")
        for block in model.blocks:
            if qkv:
                block.attn.qkv_proj._hcu_minimax_h3_gemm = "qkv"
            if fc1:
                block.mlp.fc1._hcu_minimax_h3_gemm = "fc1"
            if fc2:
                block.mlp.fc2._hcu_minimax_h3_gemm = "fc2"
        if get_bool_env_var("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_OUTPROJ_HIPBLASLT", "true"):
            for block in model.blocks:
                block.attn.out_proj._hcu_minimax_h3_outproj = True
    return result


def around_unquantized_linear_apply(original, method, layer, x, bias=None):
    projection = getattr(layer, "_hcu_minimax_h3_gemm", None)
    if projection is not None:
        from hcu_sglang.multimodal_gen.minimax_h3_gemm import try_gemm

        output = try_gemm(projection, x, layer.weight, bias)
        if output is not None:
            return output
    if getattr(layer, "_hcu_minimax_h3_outproj", False):
        from hcu_sglang.multimodal_gen.minimax_h3_outproj import try_outproj

        output = try_outproj(x, layer.weight, bias)
        if output is not None:
            return output
    return original(method, layer, x, bias)


def after_video_request_extra_fields(
    fields: frozenset[str], _cls: type
) -> frozenset[str]:
    return fields | {"enable_spectrum", "spectrum_params", "teacache_params"}


def around_denoising_full_loop(original, stage, batch, server_args):
    if getattr(batch, "enable_teacache", False):
        from hcu_sglang.multimodal_gen.minimax_h3_teacache import request_scope

        with request_scope(batch, server_args):
            return _run_denoising_full_loop(original, stage, batch, server_args)
    return _run_denoising_full_loop(original, stage, batch, server_args)


def _run_denoising_full_loop(original, stage, batch, server_args):
    if not is_hcu():
        return original(stage, batch, server_args)

    from sglang.multimodal_gen.runtime.layers.usp import _A2A_STAGING_BUFFERS
    from sglang.multimodal_gen.runtime.platforms import current_platform

    from hcu_sglang.multimodal_gen.minimax_h3_ipc import request_scope

    try:
        with request_scope(stage):
            return original(stage, batch, server_args)
    finally:
        if _A2A_STAGING_BUFFERS:
            import torch

            device = current_platform.get_local_torch_device()
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                for key in tuple(_A2A_STAGING_BUFFERS):
                    if key[2] == index:
                        _A2A_STAGING_BUFFERS.pop(key, None)


def register_hooks(registry=None) -> None:
    from hcu_sglang.multimodal_gen import minimax_h3_quant_loader, minimax_h3_modulation

    minimax_h3_quant_loader.register_hooks(registry)
    minimax_h3_modulation.register_hooks(registry)

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if registry is not None:
        from hcu_sglang.multimodal_gen import minimax_h3_teacache

        HookRegistry = registry
        minimax_h3_teacache.register_hooks(registry, HookType)

    from hcu_sglang.multimodal_gen import minimax_h3_vae

    HookRegistry.register(
        "sglang.multimodal_gen.runtime.layers.linear.UnquantizedLinearMethod.apply",
        around_unquantized_linear_apply,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.configs.sample.minimax_h3."
        "MiniMaxH3SamplingParams.video_request_extra_fields",
        after_video_request_extra_fields,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages."
        "minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_full_loop",
        around_denoising_full_loop,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor."
        "VAEProcessor.convert_numpy_to_tensor",
        minimax_h3_vae.around_convert_numpy_to_tensor,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module."
        "try_fused_scaled_residual_add_exact",
        minimax_h3_vae.around_scaled_residual_add,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae."
        "AutoencoderKL.setup_forward",
        minimax_h3_vae.around_setup_forward,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_qk_norm",
        around_apply_qk_norm,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "MiniMaxH3DiTModel.__init__",
        after_dit_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
        "MiniMaxH3DiTModel.post_load_weights",
        after_post_load_weights,
        HookType.AFTER,
    )
