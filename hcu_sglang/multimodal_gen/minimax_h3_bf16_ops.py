import ctypes
import os
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch

from hcu_sglang.utils.detection import get_gcn_arch

_ACTIVE = ContextVar("hcu_minimax_h3_bf16_ops", default=False)
_WIDTH = 5376


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_name("h3_bf16_ops.so")
    if os.getenv("H3_BF16_OPS", "1") != "1" or not path.is_file():
        return None
    lib = ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
    ptr, integer, scalar = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.h3_adaln.argtypes = [ptr] * 8 + [integer, integer, scalar, ptr]
    lib.h3_gate.argtypes = [ptr] * 4 + [integer, integer, ptr]
    lib.h3_swiglu.argtypes = [ptr, integer, ptr]
    if hasattr(lib, "h3_swiglu_single"):
        lib.h3_swiglu_single.argtypes = [ptr, integer, ptr]
    lib.h3_qpack.argtypes = [ptr] * 8 + [integer, scalar, ptr]
    lib.h3_merge.argtypes = [ptr, ptr, integer, ptr]
    if hasattr(lib, "h3_qk_single"):
        lib.h3_qk_single.argtypes = [ptr] * 6 + [integer, scalar, ptr]
    return lib


def _eligible(x):
    return (
        _ACTIVE.get()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and torch.version.hip
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and 0 < x.shape[0] <= 100000
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.device.index == torch.cuda.current_device()
        and get_gcn_arch(x.device.index).partition(":")[0] == "gfx936"
        and not torch.cuda.is_current_stream_capturing()
        and _library() is not None
    )


def _bf16(t, device, shape):
    return (
        t.shape == shape and t.device == device and t.dtype == torch.bfloat16
        and t.data_ptr() % 16 == 0
    )


def _indices(t, x):
    return (
        t.shape == (x.shape[0],) and t.device == x.device
        and t.dtype == torch.int64 and t.is_contiguous()
    )


def _modulation(x, indices, other, *tables):
    if not _eligible(x) or x.shape[1] != _WIDTH or not _indices(indices, x):
        return False
    if other is not None and (
        not _bf16(other, x.device, x.shape) or not other.is_contiguous()
    ):
        return False
    table = tables[0]
    return (
        table.ndim == 2 and table.shape[1] == _WIDTH and table.shape[0] > 0
        and table.stride(1) == 1 and table.stride(0) % 8 == 0
        and _WIDTH <= table.stride(0) < (1 << 31)
        and table.shape[0] * table.stride(0) < (1 << 32)
        and all(_bf16(t, x.device, table.shape) and t.stride() == table.stride()
                for t in tables)
    )


def _launch(kernel, tensors, *args):
    stream = torch.cuda.current_stream().cuda_stream
    code = kernel(*(t.data_ptr() if t is not None else None for t in tensors), *args, stream)
    if code:
        raise RuntimeError(f"{kernel.__name__} HIP launch failed ({code})")


def _adaln(x, gate, other, weight, shift, scale, indices, eps):
    tables = (shift, scale) if gate is None else (shift, scale, gate)
    if (
        not _modulation(x, indices, other, *tables)
        or not _bf16(weight, x.device, (_WIDTH,))
        or not weight.is_contiguous()
        or not isinstance(eps, float)
    ):
        return None
    out = torch.empty_like(x)
    _launch(
        _library().h3_adaln, (x, gate, other, weight, shift, scale, indices, out),
        shift.stride(0) // 8, x.shape[0], eps,
    )
    if gate is not None:
        torch.autograd.graph.increment_version(x)
    return out


def around_adaln(original, x, weight, shift, scale, indices, eps):
    out = _adaln(x, None, None, weight, shift, scale, indices, eps)
    return original(x, weight, shift, scale, indices, eps) if out is None else out


def around_gate_adaln(original, x, gate, other, weight, shift, scale, indices, eps):
    out = _adaln(x, gate, other, weight, shift, scale, indices, eps)
    if out is None:
        return original(x, gate, other, weight, shift, scale, indices, eps)
    return out


def around_gate(original, x, gate, other, indices):
    if not _modulation(x, indices, other, gate):
        return original(x, gate, other, indices)
    _launch(_library().h3_gate, (x, other, gate, indices), gate.stride(0) // 8, x.shape[0])
    torch.autograd.graph.increment_version(x)
    return x


def around_swiglu(original, hidden, *, reuse_input):
    if not reuse_input or not _eligible(hidden) or hidden.shape[1] not in (14336, 28672):
        return original(hidden, reuse_input=reuse_input)
    kernel = _library().h3_swiglu
    if hidden.shape[1] == 28672:
        kernel = getattr(_library(), "h3_swiglu_single", None)
    if kernel is None:
        return original(hidden, reuse_input=reuse_input)
    _launch(kernel, (hidden,), hidden.shape[0])
    torch.autograd.graph.increment_version(hidden)
    return hidden[:, :hidden.shape[1] // 2]


def _qknorm_rope_single(x, q, k, v, q_weight, k_weight, cos_sin_cache, positions, eps):
    n, device = x.shape[0], x.device
    kernel = getattr(_library(), "h3_qk_single", None)
    if (
        kernel is None
        or not all(_bf16(t, device, (n, 56, 128)) and t.stride() == (21504, 128, 1)
                   for t in (q, k, v))
        or k.data_ptr() != q.data_ptr() + 56 * 128 * 2
        or v.data_ptr() != k.data_ptr() + 56 * 128 * 2
        or not all(_bf16(t, device, (128,)) and t.is_contiguous()
                   for t in (q_weight, k_weight))
        or not _bf16(cos_sin_cache, device, (n, 96))
        or not cos_sin_cache.is_contiguous()
        or not _indices(positions, x)
        or not isinstance(eps, float)
    ):
        return False
    _launch(kernel, (q, k, q_weight, k_weight, cos_sin_cache, positions), n, eps)
    torch.autograd.graph.increment_version((q, k))
    return True


def _pack(x, q, k, v, wq, wk, cache, positions, eps):
    from sglang.multimodal_gen.runtime.layers import usp

    n, device = x.shape[0], x.device
    if (
        not all(_bf16(t, device, (n, 28, 128)) and t.stride() == (10752, 128, 1)
                for t in (q, k, v))
        or not all(_bf16(t, device, (128,)) and t.is_contiguous() for t in (wq, wk))
        or not _bf16(cache, device, (n, 96))
        or not cache.is_contiguous()
        or not _indices(positions, x)
        or not isinstance(eps, float)
    ):
        return None
    packed = usp._a2a_staging_buffer("usp_packed_qkv_src", (4, n, 7, 384), x.dtype, device)
    _launch(_library().h3_qpack, (q, k, v, wq, wk, cache, positions, packed), n, eps)
    return packed


def _merge(parts):
    from sglang.multimodal_gen.runtime.layers import usp

    n = parts.shape[1]
    if parts.dtype != torch.bfloat16 or not parts.is_contiguous() or parts.data_ptr() % 16:
        return usp.usp_merge_heads(parts).reshape(n, 3584)
    out = parts.new_empty((n, 3584))
    _launch(_library().h3_merge, (parts, out), n)
    return out


def try_attend(attention, x, q, k, v, *, rope_cache, cu_seqlens, cu_seqlens_host,
               max_seqlen, subblock_sparse_query_block_mask, ulysses_active, ring_active):
    if (
        ring_active or rope_cache is None
        or subblock_sparse_query_block_mask is not None
        or not _eligible(x) or x.shape[1] != _WIDTH
    ):
        return None
    from sglang.multimodal_gen.runtime.layers import usp
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit

    if (
        not attention.prefix.startswith("blocks.")
        or attention._attention_backend_enum is not dit.AttentionBackendEnum.FA
        or attention.bcg_breakpoint and dit.is_in_breakable_cuda_graph()
    ):
        return None
    n = x.shape[0]
    if not ulysses_active:
        if attention.tp_size != 1 or not _qknorm_rope_single(
            x, q, k, v, attention.q_norm.weight, attention.k_norm.weight,
            *rope_cache, attention.q_norm.eps,
        ):
            return None
        out = dit._minimax_h3_attention_core_impl(
            attention, q, k, v, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen, ulysses_active=False, ring_active=False,
        )
        return out.reshape(n, 56 * 128)
    if (
        not attention._use_fused_qknorm_rope
        or attention._attention_impl is None
        or dit.envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS not in (-1, 0, 1)
        or usp.get_ulysses_parallel_world_size() != 4
    ):
        return None
    packed = _pack(
        x, q, k, v, attention.q_norm.weight, attention.k_norm.weight,
        *rope_cache, attention.q_norm.eps,
    )
    if packed is None:
        return None
    recv = usp._usp_all_to_all_single(packed, role="usp_packed_qkv_recv")
    q, k, v = recv.reshape(4 * n, 7, 384).split(128, dim=-1)
    out = attention._attention_impl.forward_varlen(
        q, k, v, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
        cu_seqlens_host=cu_seqlens_host,
    )
    parts = usp._usp_all_to_all_single(out.unsqueeze(1).contiguous(), role="usp_output")
    return _merge(parts.reshape(4, n, 1, 7, 128))


def register_hooks(registry, hook_type):
    prefix = "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
    for name, hook in (
        ("rmsnorm_indexed_scale_shift", around_adaln),
        ("indexed_gate_rmsnorm_scale_shift_", around_gate_adaln),
        ("indexed_gate_bf16_", around_gate),
        ("_silu_mul", around_swiglu),
    ):
        registry.register(prefix + name, hook, hook_type.AROUND)
