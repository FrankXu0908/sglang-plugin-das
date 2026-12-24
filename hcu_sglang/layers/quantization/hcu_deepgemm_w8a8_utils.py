from __future__ import annotations

import os

import torch

_INT8_DEEPGEMM_ASM_ENV = "SGLANG_INT8_DEEPGEMM_ASM"


def use_int8_deepgemm_asm() -> bool:
    return os.getenv(_INT8_DEEPGEMM_ASM_ENV, "0").lower() in ("1", "true")


def get_hcu_gfx_arch() -> str:
    if not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", props.name)
    return arch.split(":")[0].lower()


def is_hcu_pair32_int8() -> bool:
    return get_hcu_gfx_arch() in ("gfx936", "gfx938")


def _register_runtime_buffer(
    layer: torch.nn.Module, name: str, value: torch.Tensor
) -> None:
    if name in layer._buffers:
        layer._buffers[name] = value
        layer._non_persistent_buffers_set.add(name)
        return

    if hasattr(layer, name):
        delattr(layer, name)
    layer.register_buffer(name, value, persistent=False)


def _check_int8_weight(weight: torch.Tensor) -> tuple[int, int, int]:
    if weight.dim() != 3:
        raise ValueError(
            f"DeepGEMM W8A8 INT8 weight must be [E, N, K], got {tuple(weight.shape)}"
        )
    if weight.element_size() != 1:
        raise ValueError(f"DeepGEMM W8A8 INT8 weight must be 8-bit, got {weight.dtype}")
    return int(weight.size(0)), int(weight.size(1)), int(weight.size(2))


def _pack_w8a8_int8_asm_masked_weight(weight: torch.Tensor) -> torch.Tensor:
    experts, n, k = _check_int8_weight(weight)
    if n % 16 != 0 or k % 64 != 0:
        raise ValueError(f"N={n}, K={k} must satisfy N%16==0 and K%64==0")
    return (
        weight.contiguous()
        .reshape(experts, n // 16, 16, k // 64, 4, 16)
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view(experts, n // 16, k * 16)
    )


def prepare_w8a8_int8_deepgemm_weights(layer: torch.nn.Module) -> None:
    if getattr(layer, "_w8a8_int8_deepgemm_repacked", False):
        return
    if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight"):
        return

    arch = get_hcu_gfx_arch()
    use_asm = use_int8_deepgemm_asm()
    need_contiguous_layout = True
    need_masked_layout = False
    share_pair32_layout = False
    from sglang.srt.layers.moe.utils import get_deepep_mode

    deepep_mode = get_deepep_mode()
    if deepep_mode.is_normal() or use_asm or arch in ("gfx936", "gfx938"):
        need_contiguous_layout = deepep_mode.enable_normal()
        need_masked_layout = deepep_mode.enable_low_latency()
        from deepgemm import marlin_i8_contiguous_weight

        def pack_weight(weight: torch.Tensor) -> torch.Tensor:
            return marlin_i8_contiguous_weight(
                weight,
                shuffle_unique=0,
                low_memory=True,
            )

        if need_masked_layout:
            if use_asm:
                pack_masked_weight = _pack_w8a8_int8_asm_masked_weight
            elif need_contiguous_layout and arch in ("gfx936", "gfx938"):
                share_pair32_layout = True
                from deepgemm.group_gemm_weight_pack import (
                    pack_i8_weight_pair32 as pack_masked_weight,
                )
            else:
                from deepgemm.group_gemm_weight_pack import (
                    pack_i8_weight_pair32 as pack_masked_weight,
                )
    else:
        from deepgemm.m_group_gemm import (
            pack_int8_weight_enk_to_w6_low_latency as pack_weight,
        )

    layer._w8a8_int8_w13_weight_shape = tuple(layer.w13_weight.shape)
    layer._w8a8_int8_w2_weight_shape = tuple(layer.w2_weight.shape)

    with torch.no_grad():
        for name in ("w13", "w2"):
            weight = getattr(layer, f"{name}_weight")
            packed_contiguous = None
            packed_masked = None
            if share_pair32_layout:
                # configuration.md: the contiguous packing may rewrite the
                # input in place, so masked is always packed first. When the
                # contiguous wrapper also returns pair32 (newer DeepGEMM
                # unified both wrappers) the duplicate masked packing is
                # dropped and both consumers share one tensor; the pinned
                # gedf118 package returns a 3-D vendor layout instead and
                # the two layouts stay separate. Both buffer names register
                # the same tensor when sharing.
                packed_masked = pack_masked_weight(weight).detach()
                packed = pack_weight(weight).detach()
                if packed.ndim == 7:
                    packed_contiguous = packed
                    packed_masked = packed
                else:
                    packed_contiguous = packed
            else:
                if need_masked_layout:
                    packed_masked = pack_masked_weight(weight).detach()
                if need_contiguous_layout:
                    packed_contiguous = pack_weight(weight).detach()
            if packed_contiguous is not None:
                _register_runtime_buffer(
                    layer, f"{name}_weight_deepgemm", packed_contiguous
                )
            if packed_masked is not None:
                _register_runtime_buffer(
                    layer, f"{name}_weight_deepgemm_masked", packed_masked
                )
            delattr(layer, f"{name}_weight")
            del weight

    layer._w8a8_int8_deepgemm_repacked = True
    layer._w8a8_int8_deepgemm_arch = arch
    layer._w8a8_int8_deepgemm_asm = use_asm
    layer._w8a8_int8_deepgemm_has_contiguous = need_contiguous_layout
    layer._w8a8_int8_deepgemm_has_masked = need_masked_layout

    if torch.cuda.is_available():
        torch.cuda.empty_cache()



def run_w8a8_int8_contiguous_gemm(layer, a, b, output, m_indices):
    from deepgemm import m_grouped_i8_gemm_nt_contiguous

    return m_grouped_i8_gemm_nt_contiguous(
        a, b, output, m_indices, shuffle_unique=0,
    )
