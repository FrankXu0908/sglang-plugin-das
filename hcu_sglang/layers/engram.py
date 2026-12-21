import ctypes
from functools import cache

from sglang.srt.distributed.device_communicators.cuda_wrapper import find_loaded_library

from hcu_sglang.utils.detection import is_hcu


def select_engram(config, default):
    if not is_hcu() or config.model_type != "deepseek_v41":
        return default
    from sglang.srt.layers import engram

    if not hasattr(engram, "resolve_engram_config"):
        return default
    q = engram._quant_config_to_dict(getattr(config, "quantization_config", None)) or {}
    if q.get("engram_embed_quant") != "int4":
        return default
    if (q.get("engram_embed_block_size"), q.get("engram_embed_scale_dtype")) != (32, "bf16"):
        raise ValueError("Expected INT4 Engram with block_size=32 and BF16 scale")
    from .engram_int4 import Int4Engram

    return Int4Engram


@cache
def _host_pointer_runtime():
    path = find_loaded_library("libgalaxyhip") or find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("HIP runtime is not loaded in the current process")
    lib = ctypes.CDLL(path)
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return lib


def around_registered_device_ptr(original_fn, host_ptr):
    if not is_hcu():
        return original_fn(host_ptr)
    device_ptr = ctypes.c_void_p()
    err = _host_pointer_runtime().hipHostGetDevicePointer(
        ctypes.byref(device_ptr), ctypes.c_void_p(host_ptr), 0
    )
    if err != 0 or not device_ptr.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed: {err}")
    return device_ptr.value


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.engram._registered_device_ptr",
        around_registered_device_ptr,
        HookType.AROUND,
    )

    if is_hcu():
        from .engram_hash import around_gate, around_hash_ids, around_torch_hash_ids
        from sglang.srt.layers import engram

        if hasattr(engram, "resolve_engram_config"):
            HookRegistry.register(
                "sglang.srt.layers.engram._sorted_host_reads", lambda device: False, HookType.REPLACE
            )
        else:
            from .engram_host import HcuEngramEmbedding

            HookRegistry.register(
                "sglang.srt.layers.engram.EngramEmbedding", HcuEngramEmbedding, HookType.REPLACE
            )
        HookRegistry.register(
            "sglang.srt.layers.engram.engram_hash_ids",
            around_hash_ids,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.engram.EngramHasher._torch_hash_ids",
            around_torch_hash_ids,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.layers.engram.engram_gate",
            around_gate,
            HookType.AROUND,
        )
