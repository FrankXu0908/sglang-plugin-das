import ctypes
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from hcu_sglang.utils.detection import get_gcn_arch


_FLAGS = (
    "-O3", "-c", "--offload-arch=gfx936", "--genco", "--no-gpu-bundle-output", "-std=c++17",
    "-mllvm=-enable-latency-hack=true",
    "-mllvm=-mmac-latency=5",
    "-mllvm=-ds-load-store-latency=6",
    "-mllvm=-disable-machine-sink=True",
    "-mllvm=-check-valu-data-forward-hazards=0",
    "-mllvm=-disable-cluster-lds-memops=true",
    "-mllvm=-amdgpu-disable-backoff-barrier=false",
    "-mllvm=-support-768-vgprs=true",
)


@lru_cache(maxsize=1)
def _build():
    compiler = shutil.which("aicc")
    spec = importlib.util.find_spec("tilelang")
    if compiler is None or spec is None or not spec.origin:
        raise FileNotFoundError("aicc and TileLang HCU headers are required")
    include = Path(spec.origin).parent / "src"
    headers = include / "tl_templates/hcu"
    source = Path(__file__).with_name("csrc") / "minimax_h3_qkv.hip"
    version = subprocess.check_output([compiler, "--version"], stderr=subprocess.STDOUT, timeout=10)
    digest = hashlib.sha256(source.read_bytes())
    digest.update(repr((compiler, version, torch.version.hip, _FLAGS)).encode())
    for header in sorted(headers.rglob("*.h")):
        digest.update(header.read_bytes())
    cache = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/hcu_sglang"))
    directory = cache / "minimax_h3_qkv" / digest.hexdigest()
    binary = directory / "qkv.hsaco"
    if not binary.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not binary.is_file():
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    target = Path(tmp) / binary.name
                    command = [compiler, *_FLAGS, f"-I{include}", str(source), "-o", str(target)]
                    subprocess.run(command, check=True, capture_output=True, timeout=120)
                    target.replace(binary)
    return binary


@lru_cache(maxsize=None)
def _load_kernel(device_index):
    try:
        binary = _build()
        hip = ctypes.CDLL("libamdhip64.so")
        module, kernel = ctypes.c_void_p(), ctypes.c_void_p()
        status = hip.hipModuleLoad(ctypes.byref(module), os.fsencode(binary))
        if status:
            raise OSError(f"hipModuleLoad returned {status}")
        status = hip.hipModuleGetFunction(ctypes.byref(kernel), module, b"minimax_h3_qkv")
        if status:
            hip.hipModuleUnload(module)
            raise OSError(f"hipModuleGetFunction returned {status}")
        return hip, module, kernel
    except (OSError, subprocess.SubprocessError, AttributeError, ImportError, ValueError) as error:
        logging.getLogger(__name__).warning("MiniMax H3 QKV GEMM unavailable on %s: %s", device_index, error)
        return None


@lru_cache(maxsize=16)
def _supported_device(index):
    return get_gcn_arch(index).partition(":")[0] == "gfx936"


def try_qkv(x, weight, bias):
    if (
        bias is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim != 2
        or not 1024 <= x.shape[0] <= 32768
        or x.shape[0] % 16
        or x.shape[1] != 5376
        or weight.shape != (10752, 5376)
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != weight.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or not _supported_device(x.device.index)
        or (x.data_ptr() | weight.data_ptr()) & 15
    ):
        return None
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        loaded = _load_kernel(x.device.index)
        if loaded is None:
            return None
        hip, module, kernel = loaded
        rows = x.shape[0]
        out = x.new_empty((rows, 10752))
        ptr = ctypes.c_void_p
        args = (ptr(x.data_ptr()), ptr(weight.data_ptr()), ptr(out.data_ptr()), ctypes.c_int(rows))
        argv = (ptr * len(args))(*map(ctypes.addressof, args))
        stream = ptr(torch.cuda.current_stream(x.device).cuda_stream)
        status = hip.hipModuleLaunchKernel(
            kernel, 42, (rows + 255) // 256, 1, 512, 1, 1, 65536, stream, argv, None
        )
        if status:
            raise RuntimeError(f"MiniMax H3 QKV GEMM launch failed with HIP error {status}")
        return out
