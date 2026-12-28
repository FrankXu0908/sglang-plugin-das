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


_SHAPES = {"qkv": (10752, 5376), "fc1": (14336, 5376), "fc2": (5376, 7168)}
_SINGLE_SHAPES = {
    "qkv": (21504, 5376),
    "fc1": (28672, 5376),
    "fc2": (5376, 14336),
    "outproj": (5376, 7168),
}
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
    source = Path(__file__).with_name("csrc") / "minimax_h3_gemm.hip"
    digest = hashlib.sha256(source.read_bytes())
    digest.update(repr((compiler, torch.version.hip, _FLAGS)).encode())
    driver = Path(compiler).resolve()
    clang = driver.parents[1] / "aillvm/bin/clang++"
    for tool in (driver, clang):
        if tool.is_file():
            with tool.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    for header in sorted(headers.rglob("*.h")):
        digest.update(header.read_bytes())
    cache = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/hcu_sglang"))
    directory = cache / "minimax_h3_gemm" / digest.hexdigest()
    binary = directory / "gemm.hsaco"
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
def _load_kernels(device_index):
    try:
        binary = _build()
        hip = ctypes.CDLL("libamdhip64.so")
        module = ctypes.c_void_p()
        status = hip.hipModuleLoad(ctypes.byref(module), os.fsencode(binary))
        if status:
            raise OSError(f"hipModuleLoad returned {status}")
        kernels = {}
        single = tuple(name + "_single" for name in _SINGLE_SHAPES)
        for name in (*_SHAPES, "fc2_strided", *single, "fc2_single_strided"):
            kernel = ctypes.c_void_p()
            symbol = f"minimax_h3_{name}".encode()
            status = hip.hipModuleGetFunction(ctypes.byref(kernel), module, symbol)
            if status:
                hip.hipModuleUnload(module)
                raise OSError(f"hipModuleGetFunction({name}) returned {status}")
            kernels[name] = kernel
        return hip, module, kernels
    except (OSError, subprocess.SubprocessError, AttributeError, ImportError, ValueError) as error:
        logging.getLogger(__name__).warning("MiniMax H3 BF16 GEMM unavailable on %s: %s", device_index, error)
        return None


@lru_cache(maxsize=16)
def _supported_device(index):
    return get_gcn_arch(index).partition(":")[0] == "gfx936"


def try_gemm(projection, x, weight, bias, *, out=None):
    single = weight.shape == _SINGLE_SHAPES.get(projection)
    shape = _SINGLE_SHAPES[projection] if single else _SHAPES.get(projection)
    if shape is None:
        return None
    n, k = shape
    max_rows = 65536 if single else 32768
    if (
        bias is not None
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or x.ndim != 2
        or not 1024 <= x.shape[0] <= max_rows
        or x.shape[0] % 16
        or x.shape[1] != k
        or weight.shape != shape
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != weight.device
        or not weight.is_contiguous()
        or not _supported_device(x.device.index)
        or (x.data_ptr() | weight.data_ptr()) & 15
    ):
        return None
    if single:
        projection += "_single"
    if not x.is_contiguous():
        if projection not in ("fc2", "fc2_single") or x.stride() != (2 * k, 1):
            return None
        projection += "_strided"
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        loaded = _load_kernels(x.device.index)
        if loaded is None:
            return None
        hip, module, kernels = loaded
        rows = x.shape[0]
        if out is None:
            out = x.new_empty((rows, n))
        elif (
            out.shape != (rows, n) or out.device != x.device or out.dtype != x.dtype
            or not out.is_contiguous() or out.data_ptr() & 15
            or torch._C._overlaps(out, x) or torch._C._overlaps(out, weight)
        ):
            raise ValueError("Invalid MiniMax-H3 GEMM destination")
        ptr = ctypes.c_void_p
        args = (ptr(x.data_ptr()), ptr(weight.data_ptr()), ptr(out.data_ptr()), ctypes.c_int(rows))
        argv = (ptr * len(args))(*map(ctypes.addressof, args))
        stream = ptr(torch.cuda.current_stream(x.device).cuda_stream)
        status = hip.hipModuleLaunchKernel(
            kernels[projection], n // 256, (rows + 255) // 256, 1, 512, 1, 1, 65536, stream, argv, None
        )
        if status:
            raise RuntimeError(f"MiniMax H3 {projection} GEMM launch failed with HIP error {status}")
        return out
