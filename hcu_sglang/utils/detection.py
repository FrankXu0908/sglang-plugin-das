"""HCU hardware detection (plugin-internal)."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch


logger = logging.getLogger(__name__)

_SUPPORTED_ARCHS = ("gfx936", "gfx938", "gfx928", "gfx92a")
_FP8_ARCHS = ("gfx938",)


@lru_cache(maxsize=1)
def is_hcu() -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        props = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(props, "gcnArchName", "")
        if not gcn_arch:
            raise RuntimeError("HIP returned an empty gcnArchName for device 0")
        return any(gfx in gcn_arch for gfx in _SUPPORTED_ARCHS)
    except Exception as e:
        if torch.cuda.is_available():
            raise RuntimeError("Cannot determine the architecture of visible HIP device 0") from e
        logger.warning("HCU detection failed: %s", e)
        return False


@lru_cache(maxsize=1)
def is_hcu_native_fp8_supported() -> bool:
    if not is_hcu() or not torch.version.hip:
        return False
    gcn_arch = torch.cuda.get_device_properties(0).gcnArchName
    return any(gfx in gcn_arch for gfx in _FP8_ARCHS)


@lru_cache(maxsize=None)
def _supports_fp8(device: torch.device) -> bool:
    if not torch.version.hip or device.type != "cuda":
        return False

    with torch.cuda.device(device), torch.inference_mode():
        size = 128
        ones = torch.ones((size, size), dtype=torch.bfloat16, device=device)
        q = ones.to(torch.float8_e4m3fn)
        scale_a = torch.full((size, 1), 0.5, dtype=torch.float32, device=device)
        scale_b = torch.full((1, size), 0.25, dtype=torch.float32, device=device)
        try:
            output = torch._scaled_mm(
                q, q.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16
            )
        except NotImplementedError:
            return False
        except RuntimeError as exc:
            if any(marker in str(exc) for marker in (
                "torch._scaled_mm is only supported on",
                "HIPBLAS_STATUS_NOT_SUPPORTED",
                "CUBLAS_STATUS_NOT_SUPPORTED",
                "could not find valid hipblaslt solution",
            )):
                return False
            raise
        if not torch.all(output == size * 0.5 * 0.25).item():
            raise RuntimeError("FP8 channelwise GEMM capability probe returned an incorrect result")
    return True


def get_gcn_arch(device_id: int = 0) -> str:
    try:
        props = torch.cuda.get_device_properties(device_id)
        return getattr(props, "gcnArchName", "")
    except Exception:
        return ""
