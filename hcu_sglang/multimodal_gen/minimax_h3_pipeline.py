import ctypes as C
import os
from functools import lru_cache

import torch

from hcu_sglang.multimodal_gen import minimax_h3_gemm as gemm

_TILE = 256
_P = C.c_void_p
_I = C.c_int
_E = C.c_ulonglong


@lru_cache(maxsize=16)
def load_kernel(rank):
    loaded = gemm._load_kernels(rank)
    if loaded is None:
        return None
    hip, module, _ = loaded
    kernel = _P()
    if hip.hipModuleGetFunction(C.byref(kernel), module, b"minimax_h3_qkv_ready"):
        return None
    return hip, kernel


def enabled(plan, rows, lib):
    return (
        bool(plan)
        and 1024 <= rows <= 32768
        and os.getenv("H3_IPC_QKV_PIPELINE", "1") == "1"
        and hasattr(lib, "h3_ipc_qpack_ready")
        and all(getattr(b.attn.qkv_proj, "_hcu_minimax_h3_gemm", None) == "qkv" for b, _ in plan)
    )


def _check(code):
    if code:
        raise RuntimeError(f"MiniMax-H3 pipeline HIP error {code}")


@lru_cache(maxsize=None)
def _qkv_pack_stream(rank):
    return torch.cuda.Stream(device=rank, priority=-1)


class Pipeline:
    def __init__(self, ws, kernel):
        self.hip, self.kernel = kernel
        self.main = torch.cuda.current_stream()
        self.aux = _qkv_pack_stream(ws.rank)
        self.begin = torch.cuda.Event()
        self.end = torch.cuda.Event()
        self.ready = torch.empty((32768 // _TILE, 16), device=self.main.device, dtype=torch.int32)
        ws.lib.h3_ipc_qpack_ready.argtypes = [_P] * 8 + [_I, _I, C.c_float, _P, _E, _I, _P]

    def _start(self, x, weight, out):
        if not x.is_contiguous():
            raise RuntimeError("Unexpected MiniMax-H3 QKV input stride")
        rows = x.shape[0]
        columns = weight.shape[0] // _TILE
        self.ready.zero_()
        self.begin.record(self.main)
        args = (_P(x.data_ptr()), _P(weight.data_ptr()), _P(out.data_ptr()), _I(rows), _P(self.ready.data_ptr()))
        argv = (_P * len(args))(*map(C.addressof, args))
        _check(self.hip.hipModuleLaunchKernel(
            self.kernel, columns, (rows + _TILE - 1) // _TILE, 1,
            512, 1, 1, 65536, _P(self.main.cuda_stream), argv, None,
        ))
        self.aux.wait_event(self.begin)
        return columns

    def _join(self):
        self.end.record(self.aux)
        self.main.wait_event(self.end)

    def qkv(self, ws, attn, x, rope):
        weight = attn.qkv_proj.weight
        out = x.new_empty((x.shape[0], weight.shape[0]))
        columns = self._start(x, weight, out)
        q, k, v = out.chunk(3, dim=-1)
        inputs = (q, k, v, attn.q_norm.weight, attn.k_norm.weight, *rope)
        _check(ws.lib.h3_ipc_qpack_ready(
            *(t.data_ptr() for t in inputs), ws.destinations[0], ws.sp.rank,
            x.shape[0], attn.q_norm.eps, self.ready.data_ptr(), ws.timeout_ticks,
            columns, self.aux.cuda_stream,
        ))
        self._join()
