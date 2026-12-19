from functools import lru_cache

import torch

from .flux2_fusion_hooks import _active, _logger


@lru_cache(maxsize=1)
def _fa():
    try:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func
    except (ImportError, OSError) as error:
        _logger().warning("FLUX.2 FP8 FA unavailable: %s", error)
        return None
    return flash_attn_varlen_func


@lru_cache(maxsize=8)
def _offsets(device):
    return torch.tensor([0, 4608], device=device, dtype=torch.int32)


@lru_cache(maxsize=2)
def _report(stream):
    _logger().info("FLUX.2 %s stream fused QKV + FP8 FA active", stream)


def _eligible(module, x, freqs, prefix, single):
    if (
        not isinstance(x, torch.Tensor)
        or x.shape != (1, 4608 if single else 4096, 4096)
        or x.dtype != torch.bfloat16
        or prefix not in (0, 512)
        or not isinstance(freqs, torch.Tensor)
        or freqs.shape != (4608, 64)
        or freqs.dtype != torch.complex64
        or freqs.device != x.device
        or freqs.stride(-1) != 1
        or not _active(x)
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    from sglang.multimodal_gen.runtime.server_args.server_args import get_global_server_args

    args = get_global_server_args()
    if args.enable_torch_compile or args.attention_backend != "torch_sdpa":
        return False
    proj = module.to_qkv_mlp_proj if single else (
        module.to_qkv if module.use_fused_qkv else module.to_q
    )
    norms = [module.norm_q, module.norm_k]
    if not single:
        norms.extend([module.norm_added_q, module.norm_added_k])
    return (
        proj.weight.dtype == torch.float8_e4m3fn
        and module.local_heads == 32
        and all(
            n.variance_epsilon == 1e-6 and n.weight.shape == (128,)
            and n.weight.is_contiguous() and n.weight.device == x.device
            and n.weight.dtype == x.dtype for n in norms
        )
        and _fa() is not None
    )


def _attention(module, freqs, chunks):
    from .flux2_fusions import prepare_fp8_qkv

    output = torch.empty((3, 4608, 32, 128), dtype=torch.uint8, device=freqs.device)
    for tensors, length, base, q_norm, k_norm in chunks:
        if any(t.shape != (1, length, 4096) or t.device != freqs.device
               or t.dtype != torch.bfloat16 or t.stride(-1) != 1
               or t.stride(1) != tensors[0].stride(1) for t in tensors):
            return None
        q, k, v = (t.unflatten(-1, (32, 128)) for t in tensors)
        prepare_fp8_qkv(q, k, v, q_norm.weight, k_norm.weight,
                        freqs[base:base + length], output, base)
    q, k, v = output.view(torch.float8_e4m3fn).unbind(0)
    cu = _offsets(q.device)
    result = _fa()(q, k, v, cu, cu, 4608, 4608, softmax_scale=128 ** -0.5, causal=False)
    _report("single" if len(chunks) == 1 else "double")
    return result.reshape(1, 4608, 4096)


def around_double(original, module, hidden_states, encoder_hidden_states=None,
                  cos_sin_cache=None, complex_freqs=None, num_replicated_prefix=0,
                  attn_mask=None, attn_mask_meta=None):
    def fallback():
        return original(module, hidden_states, encoder_hidden_states, cos_sin_cache,
                        complex_freqs, num_replicated_prefix, attn_mask, attn_mask_meta)

    text = encoder_hidden_states
    if (attn_mask is not None or attn_mask_meta is not None
            or not isinstance(text, torch.Tensor) or text.shape != (1, 512, 4096)
            or text.dtype != torch.bfloat16 or text.device != hidden_states.device
            or not _eligible(module, hidden_states, complex_freqs, num_replicated_prefix, False)):
        return fallback()
    from sglang.multimodal_gen.runtime.models.dits.flux_2 import _get_qkv_projections

    projections = _get_qkv_projections(
        module, hidden_states, text, make_contiguous=not module.use_fused_qkv_epilogue
    )
    out = _attention(module, complex_freqs, (
        (projections[3:], 512, 0, module.norm_added_q, module.norm_added_k),
        (projections[:3], 4096, 512, module.norm_q, module.norm_k),
    ))
    if out is None:
        return fallback()
    text, image = out.split([512, 4096], dim=1)
    text = module.to_add_out(text)[0]
    return module.to_out[1](module.to_out[0](image)[0]), text


def around_single(original, module, hidden_states, attention_mask=None, cos_sin_cache=None,
                  complex_freqs=None, num_replicated_prefix=0, **kwargs):
    def fallback():
        return original(module, hidden_states, attention_mask, cos_sin_cache,
                        complex_freqs, num_replicated_prefix, **kwargs)

    if (attention_mask is not None or any(v is not None for v in kwargs.values())
            or not _eligible(module, hidden_states, complex_freqs, num_replicated_prefix, True)):
        return fallback()
    packed = module.to_qkv_mlp_proj(hidden_states)[0]
    qkv, mlp = packed.split([12288, packed.shape[-1] - 12288], dim=-1)
    out = _attention(module, complex_freqs, (
        (qkv.chunk(3, dim=-1), 4608, 0, module.norm_q, module.norm_k),
    ))
    if out is None:
        return fallback()
    mlp = module.mlp_act_fn(mlp)
    combined = None
    if module._enable_fp8_token_cat:
        from sglang.multimodal_gen.runtime.models.dits.flux_2 import try_flux2_token_cat_fp8

        combined = try_flux2_token_cat_fp8(out, mlp, module.to_out.input_scale)
    if combined is None:
        combined = torch.cat((out, mlp), dim=-1)
    return module.to_out(combined)[0]
