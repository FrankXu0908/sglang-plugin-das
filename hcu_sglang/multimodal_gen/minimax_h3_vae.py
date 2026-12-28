from copy import copy

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu


def around_scaled_residual_add(original, residual, x, scale):
    import torch

    if not torch.version.hip or not residual.is_cuda:
        return original(residual, x, scale)
    if (
        torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or residual.dtype != torch.float32
        or x.dtype not in (torch.float16, torch.bfloat16)
        or scale.dtype != torch.float32
        or residual.device != x.device
        or residual.device != scale.device
        or residual.shape != x.shape
        or not x.numel()
        or scale.shape != (x.shape[-1],)
        or not all(t.is_contiguous() for t in (residual, x, scale))
        or get_gcn_arch(x.device.index).partition(":")[0] != "gfx936"
    ):
        return None

    import triton

    from hcu_sglang.multimodal_gen.minimax_h3_vae_residual import _scaled_residual_add

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        out = torch.empty_like(residual)
        _scaled_residual_add[(triton.cdiv(x.numel(), 1024),)](
            out, residual, x, scale, x.numel(), x.shape[-1], 1024
        )
        return out


def around_convert_numpy_to_tensor(original, numpy_array, device=None):
    if not is_hcu() or device is None:
        return original(numpy_array, device)

    import numpy as np
    import torch

    if torch.device(device).type != "cuda":
        return original(numpy_array, device)
    if isinstance(numpy_array, list):
        numpy_array = np.stack(numpy_array, axis=0)
    if (
        not isinstance(numpy_array, np.ndarray)
        or numpy_array.dtype != np.uint8
        or numpy_array.ndim != 4
    ):
        return original(numpy_array, device)

    frames = torch.from_numpy(numpy_array).to(device).permute(0, 3, 1, 2)
    return frames.to(torch.float32, memory_format=torch.contiguous_format).div_(255.0)


def around_setup_forward(original, model, **kwargs):
    if not is_hcu():
        return original(model, **kwargs)

    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
        AutoencoderKLLegacy,
    )

    if type(model) is not AutoencoderKLLegacy:
        return original(model, **kwargs)

    first_setup = not hasattr(model, "processor")
    result = original(model, **kwargs)
    if first_setup:
        default = model.transform
        inplace = copy(default)
        inplace.inplace = True
        model._hcu_default_transforms = (default, inplace)
    default, inplace = getattr(model, "_hcu_default_transforms", (None, None))
    model.processor._runtime_owned_transform = (
        inplace if model.transform is default else None
    )
    return result
