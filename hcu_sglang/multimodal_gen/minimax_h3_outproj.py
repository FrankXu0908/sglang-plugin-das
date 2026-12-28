import ctypes
import fcntl
from functools import lru_cache
import hashlib
import logging
import os
from pathlib import Path
import subprocess
import tempfile

import torch

from hcu_sglang.utils.detection import get_gcn_arch


@lru_cache(maxsize=1)
def _load_library():
    sdk = Path(os.environ.get("ROCM_PATH", "/opt/dtk"))
    source = Path(__file__).with_name("csrc") / "minimax_h3_outproj.cpp"
    header = sdk / "include/hipblaslt/hipblaslt.h"
    vendor = sdk / "lib/libhipblaslt.so"
    try:
        digest = hashlib.sha256()
        for path in (source, header, vendor):
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        cache = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/hcu_sglang"))
        directory = cache / "minimax_h3_outproj" / digest.hexdigest()
        binary = directory / "outproj.so"
        if not binary.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / "build.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not binary.is_file():
                    with tempfile.TemporaryDirectory(dir=directory) as tmp:
                        target = Path(tmp) / binary.name
                        command = [
                            "g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-D__HIP_PLATFORM_AMD__",
                            f"-I{sdk}/include", str(source), f"-L{sdk}/lib", "-lhipblaslt",
                            "-o", str(target),
                        ]
                        subprocess.run(command, check=True, capture_output=True, timeout=90)
                        target.replace(binary)
        library = ctypes.CDLL(str(binary))
        library.h3_outproj.argtypes = [ctypes.c_int, ctypes.c_int64] + [ctypes.c_void_p] * 4
        library.h3_outproj.restype = ctypes.c_int
        return library
    except (OSError, subprocess.SubprocessError, AttributeError) as error:
        logging.getLogger(__name__).warning("MiniMax H3 hipBLASLt unavailable: %s", error)
        return None


@lru_cache(maxsize=16)
def _supported_device(index):
    return get_gcn_arch(index).partition(":")[0] == "gfx936"


def try_outproj(x, weight, bias, *, out=None):
    if weight.shape == (5376, 7168):
        from hcu_sglang.multimodal_gen.minimax_h3_gemm import try_gemm

        return try_gemm("outproj", x, weight, bias, out=out)
    if (
        bias is not None
        or x.ndim != 2
        or x.shape[0] < 27200
        or x.shape[1] != 3584
        or weight.shape != (5376, 3584)
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not _supported_device(x.device.index)
    ):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        library = _load_library()
        if library is None:
            return None
        shape = (x.shape[0], weight.shape[0])
        if out is None:
            out = x.new_empty(shape)
        elif (out.shape != shape or out.dtype != x.dtype or out.device != x.device
              or not out.is_contiguous()):
            raise ValueError("Invalid MiniMax-H3 OutProj destination")
        status = library.h3_outproj(
            x.device.index, x.shape[0], x.data_ptr(), weight.data_ptr(), out.data_ptr(),
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status < 0:
            raise RuntimeError("MiniMax H3 hipBLASLt OutProj launch failed")
        return out if status else None
