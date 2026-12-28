import ctypes as C
import logging
import os
import socket
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch
import torch.distributed as dist

from hcu_sglang.multimodal_gen import minimax_h3_bf16_ops as ops
from hcu_sglang.multimodal_gen import minimax_h3_pipeline as pipeline
from hcu_sglang.multimodal_gen.minimax_h3_gemm import try_gemm
from hcu_sglang.multimodal_gen.minimax_h3_outproj import try_outproj

_LOG = logging.getLogger(__name__)
_CURRENT = ContextVar("h3_ipc", default=None)
_TIMEOUT_MS = 60_000
_WIDTHS = (10752, 3584, 5376, 5376)
_P = C.c_void_p
_I = C.c_int


@lru_cache(maxsize=1)
def _native():
    lib = ops._library()
    if lib is None or not hasattr(torch._C, "_construct_storage_from_data_pointer"):
        return None
    signatures = {
        "alloc": [_P, _P, C.c_size_t, _I],
        "open": [_P, _P],
        "close": [_P, _I],
        "peer": [_I, _I],
        "clock_khz": [_I],
        "event": [_P],
        "destroy": [_P],
        "sync": [_P, _I, _I, C.c_ulonglong, C.c_ulonglong, _P, _P],
        "qpack": [_P] * 8 + [_I, _I, C.c_float, _P],
        "merge": [_P, _P, _I, _I, _P],
        "adaln": [_P] * 8 + [_I, _I, C.c_float, _P, _P],
        "gate": [_P] * 4 + [_I, _I, _P, _P],
    }
    for name, args in signatures.items():
        function = getattr(lib, "h3_ipc_" + name, None)
        if function is None:
            return None
        function.argtypes = args
    return lib


def _check(status):
    if status:
        raise RuntimeError(f"MiniMax-H3 HIP IPC failed ({status})")


def _groups(rank):
    return tuple(range(rank % 2, 8, 2)), (rank & ~1, rank | 1)


def _gather(group, payload):
    with torch.inference_mode(False):
        src = torch.tensor(list(payload), dtype=torch.uint8, device="cpu")
        dst = torch.empty(8 * len(payload), dtype=src.dtype, device="cpu")
        gather = getattr(dist, "all_gather_single", dist.all_gather_into_tensor)
        gather(dst, src, group=group)
        return [bytes(row) for row in dst.view(8, -1).tolist()]


def _agree(group, value):
    with torch.inference_mode(False):
        bounds = torch.tensor([value, -value], dtype=torch.int64, device="cpu")
        dist.all_reduce(bounds, op=dist.ReduceOp.MIN, group=group)
        minimum, negative_maximum = bounds.tolist()
        return minimum > 0 and minimum == -negative_maximum


class _Channel:
    def __init__(self, signals, offset, ranks, rank, timeout_ticks):
        self.timeout_ticks = timeout_ticks
        self.peers = (_P * 4)(*(signals[r] + offset for r in ranks))
        self.rank = ranks.index(rank)
        self.size = len(ranks)
        self.epoch = 0

    def wait(self, lib, event, stream):
        self.epoch += 1
        _check(lib.h3_ipc_sync(
            self.peers, self.rank, self.size, self.epoch, self.timeout_ticks, event, stream
        ))


class _Workspace:
    def __init__(self, lib, group, rank, stream, stage=None):
        self.stage = stage
        self.capacity = 0
        self.pending = []
        self.bypass = False
        self.lib = lib
        self.group = group
        self.rank = rank
        self.stream = stream
        self.event = _P()
        self.local = []
        self.mapped = []
        self.views = []
        self.blocks = 0
        self.pipeline = None
        self.pipeline_checked = False
        self.use_qkv_pipeline = False
        self.started = False

    def _allocate(self):
        khz = self.lib.h3_ipc_clock_khz(self.rank)
        if khz <= 0:
            raise RuntimeError("HIP wall clock frequency unavailable")
        self.timeout_ticks = khz * _TIMEOUT_MS
        handles = bytearray()
        for flags, size in enumerate((2 * self.capacity * sum(_WIDTHS), 2048)):
            ptr = _P()
            handle = C.create_string_buffer(128)
            status = self.lib.h3_ipc_alloc(C.byref(ptr), handle, size, flags)
            if ptr.value:
                self.local.append(ptr.value)
            _check(status)
            handles.extend(handle.raw)
        _check(self.lib.h3_ipc_event(C.byref(self.event)))
        torch.cuda.synchronize()
        return handles

    def _attach(self, handles):
        sp, tp = _groups(self.rank)
        data = {self.rank: self.local[0]}
        signals = {self.rank: self.local[1]}
        for r in sorted((set(sp) | set(tp)) - {self.rank}):
            for offset, table in ((0, data), (128, signals)):
                handle = C.create_string_buffer(handles[r][offset:offset + 128])
                ptr = _P()
                _check(self.lib.h3_ipc_open(C.byref(ptr), handle))
                self.mapped.append(ptr.value)
                table[r] = ptr.value
        self.sp = _Channel(signals, 0, sp, self.rank, self.timeout_ticks)
        self.tp = _Channel(signals, 1024, tp, self.rank, self.timeout_ticks)
        self.destinations = []
        self.remote = []
        offset = 0
        for i, width in enumerate(_WIDTHS):
            if i < 2:
                self.destinations.append((_P * 4)(*(data[r] + offset for r in sp)))
            else:
                self.remote.append(data[self.rank ^ 1] + offset)
            size = self.capacity * width * 2
            device = torch.device("cuda", self.rank)
            storage = torch._C._construct_storage_from_data_pointer(
                data[self.rank] + offset, device, size
            )
            tensor = torch.empty(0, dtype=torch.bfloat16, device=device)
            self.views.append(tensor.set_(storage, 0, (self.capacity, width), (width, 1)))
            offset += size

    def reserve(self, rows):
        if rows <= self.capacity:
            return True
        if self.started:
            self.close()
        self.capacity = rows
        if self.initialize():
            return True
        self.close()
        return False

    def initialize(self):
        self.started = True
        try:
            handles = self._allocate()
        except RuntimeError as exc:
            _LOG.warning("MiniMax-H3 IPC allocation unavailable: %s", exc)
            handles = None
        if not _agree(self.group, int(handles is not None)):
            return False
        all_handles = _gather(self.group, handles)
        try:
            self._attach(all_handles)
            attached = True
        except RuntimeError as exc:
            _LOG.warning("MiniMax-H3 IPC mapping unavailable: %s", exc)
            attached = False
        return _agree(self.group, int(attached))

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.capacity = 0
        self.views.clear()
        errors = [self.lib.h3_ipc_close(p, 0) for p in self.mapped]
        dist.barrier(group=self.group)
        errors.extend(self.lib.h3_ipc_close(p, 1) for p in self.local)
        if self.event.value:
            errors.append(self.lib.h3_ipc_destroy(self.event))
        self.local.clear()
        self.mapped.clear()
        self.event = _P()
        self.started = False
        for code in errors:
            _check(code)

    def attention(self, attention, hidden, kw):
        n = hidden.shape[0]
        if self.use_qkv_pipeline:
            self.pipeline.qkv(self, attention, hidden, kw["rope_cache"])
        else:
            qkv, _ = attention.qkv_proj(hidden)
            if qkv.shape != (n, 10752) or not qkv.is_contiguous() or qkv.dtype != hidden.dtype:
                raise RuntimeError("Unexpected MiniMax-H3 QKV layout")
            q, k, v = qkv.split(3584, dim=-1)
            ops._launch(
                self.lib.h3_ipc_qpack,
                (q, k, v, attention.q_norm.weight, attention.k_norm.weight, *kw["rope_cache"]),
                self.destinations[0], self.sp.rank, n, attention.q_norm.eps,
            )
        self.sp.wait(self.lib, self.event, self.stream)
        q, k, v = self.views[0][:n].view(4 * n, 7, 384).split(128, dim=-1)
        out = attention._attention_impl.forward_varlen(
            q, k, v, cu_seqlens=kw["cu_seqlens"], max_seqlen=kw["max_seqlen"],
            cu_seqlens_host=kw.get("cu_seqlens_host"),
        )
        if not ops._bf16(out, hidden.device, (4 * n, 7, 128)):
            raise RuntimeError("Unexpected MiniMax-H3 attention output")
        ops._launch(
            self.lib.h3_ipc_merge, (out.contiguous(),), self.destinations[1], self.sp.rank, n,
        )
        self.sp.wait(self.lib, self.event, self.stream)
        return self.views[1][:n]

    def project(self, proj, x, index):
        out = self.views[2 + index][:x.shape[0]]
        result = None
        if index == 0 and getattr(proj, "_hcu_minimax_h3_outproj", False):
            result = try_outproj(x, proj.weight, None, out=out)
        elif index == 1 and getattr(proj, "_hcu_minimax_h3_gemm", None) == "fc2":
            result = try_gemm("fc2", x, proj.weight, None, out=out)
        if result is None:
            proj.partial_into(x, out)
        self.tp.wait(self.lib, self.event, self.stream)
        return out

    def forward(self, block, x, params, kw):
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit

        shift, scale, gate, shift2, scale2, gate2 = params
        idx = kw["combined_indices"]
        h = ops._adaln(x, None, None, block.norm1.weight, shift, scale, idx, block.norm1.eps)
        attn = self.attention(block.attn, h, kw)
        partial = self.project(block.attn.out_proj, attn, 0)
        ops._launch(
            self.lib.h3_ipc_adaln,
            (x, gate, partial, block.norm2.weight, shift2, scale2, idx, h),
            gate.stride(0) // 8, x.shape[0], block.norm2.eps, self.remote[0],
        )
        torch.autograd.graph.increment_version(x)
        hidden, _ = block.mlp.fc1(h)
        activation = dit._silu_mul(hidden, reuse_input=True)
        partial = self.project(block.mlp.fc2, activation, 1)
        ops._launch(
            self.lib.h3_ipc_gate, (x, partial, gate2, idx),
            gate2.stride(0) // 8, x.shape[0], self.remote[1],
        )
        torch.autograd.graph.increment_version(x)
        self.blocks += 1
        return x


def _projections_ok(block, x):
    from sglang.multimodal_gen.runtime.layers.linear import (
        MergedColumnParallelLinear, RowParallelLinear, UnquantizedLinearMethod,
    )

    for proj, shape, row in (
        (block.attn.qkv_proj, (10752, 5376), False),
        (block.attn.out_proj, (5376, 3584), True),
        (block.mlp.fc1, (14336, 5376), False),
        (block.mlp.fc2, (5376, 7168), True),
    ):
        if (
            type(proj) is not (RowParallelLinear if row else MergedColumnParallelLinear)
            or type(proj.quant_method) is not UnquantizedLinearMethod
            or proj.bias is not None or proj.tp_size != 2
            or proj.tp_rank != x.device.index % 2
            or tuple(getattr(proj.tp_group, "ranks", ())) != _groups(x.device.index)[1]
            or proj._forward_hooks or proj._forward_pre_hooks
            or not ops._bf16(proj.weight, x.device, shape)
            or not proj.weight.is_contiguous()
            or (row and (not proj.input_is_parallel or not proj.reduce_results))
            or (not row and proj.gather_output)
        ):
            return False
    return True


def _parameters(block, x, kw):
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
    from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var

    if (
        type(block) is not dit.MiniMaxH3DiTBlock
        or not isinstance(x, torch.Tensor) or x.ndim != 2
        or not ops._ACTIVE.get() or x.shape[1] != 5376
        or not kw.get("ulysses_active") or kw.get("ring_active")
        or kw.get("subblock_sparse_query_block_mask") is not None
        or kw.get("rope_cache") is None or block.preserve_input_for_cache_dit
        or not block.mlp.reuse_fc1_activation
        or dit.envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS not in (-1, 0, 1)
        or get_bool_env_var("SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_DIT_QKNORM_ROPE_4HEADS", "false")
    ):
        return None
    a = block.attn
    if (
        type(a) is not dit.MiniMaxH3Attention or type(block.mlp) is not dit.MiniMaxH3MLP
        or not a._use_fused_qknorm_rope or not a.prefix.startswith("blocks.")
        or a._attention_backend_enum is not dit.AttentionBackendEnum.FA
        or a._attention_impl is None or (a.num_heads, a.head_dim) != (28, 128)
        or (a.bcg_breakpoint and dit.is_in_breakable_cuda_graph())
        or any(m._forward_hooks or m._forward_pre_hooks for m in (a, block.mlp))
    ):
        return None
    params = kw.get("adaln_params")
    if params is None and kw.get("block_adaln_params") is not None:
        params = kw["block_adaln_params"][block.layer_index]
    if params is None or len(params) != 6:
        return None
    idx = kw["combined_indices"]
    cache, pos = kw["rope_cache"]
    if (
        not ops._modulation(x, idx, None, *params)
        or not block._fuses_gate_norm2(x, params[2], x, params[3], params[4], idx)
        or not ops._bf16(cache, x.device, (x.shape[0], 96))
        or not cache.is_contiguous() or not ops._indices(pos, x)
        or not _projections_ok(block, x)
    ):
        return None
    for norm, width in ((a.q_norm, 128), (a.k_norm, 128), (block.norm1, 5376), (block.norm2, 5376)):
        if (
            not isinstance(norm.eps, float) or norm.weight is None
            or not ops._bf16(norm.weight, x.device, (width,)) or not norm.weight.is_contiguous()
        ):
            return None
    return params


def _supported(lib, rank):
    from sglang.multimodal_gen.runtime.distributed import parallel_state as ps

    sp, tp = _groups(rank)
    group = ps.get_sp_group()
    return (
        lib is not None and torch.cuda.device_count() == 8
        and torch.cuda.current_device() == rank
        and tuple(dist.get_process_group_ranks(group.ulysses_group)) == sp
        and tuple(ps.get_tp_group().ranks) == tp and group.ring_world_size == 1
        and all(lib.h3_ipc_peer(rank, r) for r in (*sp, *tp) if r != rank)
    )


@contextmanager
def request_scope(stage=None):
    if (
        not torch.version.hip or not dist.is_initialized() or dist.get_world_size() != 8
        or torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing()
    ):
        yield
        return
    from sglang.multimodal_gen.runtime.distributed import parallel_state as ps

    if ps.get_tp_group().world_size != 2 or ps.get_sp_group().ulysses_world_size != 4:
        yield
        return
    group = ps.get_world_group().cpu_group
    if not _agree(group, int(os.getenv("H3_IPC_COMM") == "1")):
        yield
        return
    rank = dist.get_rank()
    lib = _native()
    hostname = socket.gethostname().encode()[:256].ljust(256, b"\0")
    if not _agree(group, int(_supported(lib, rank))) or len(set(_gather(group, hostname))) != 1:
        _LOG.warning("MiniMax-H3 IPC unavailable for this deployment")
        yield
        return
    workspace = _Workspace(lib, group, rank, torch.cuda.current_stream().cuda_stream, stage)
    token = _CURRENT.set(workspace)
    try:
        yield
    finally:
        _CURRENT.reset(token)
        if workspace.started:
            workspace.close()
        if rank == 0:
            _LOG.info("MiniMax-H3 IPC completed %d blocks", workspace.blocks)


def _plan(stage, first, x, kw):
    transformer = getattr(stage, "transformer", None)
    model = getattr(transformer, "model", transformer)
    layers = getattr(model, "blocks", None)
    tables = kw.get("block_adaln_params")
    if (
        not layers or layers[0] is not first
        or tables is None or len(tables) != len(layers)
        or kw.get("adaln_params") is not None
    ):
        return []
    plan = []
    for index, layer in enumerate(layers):
        if (
            getattr(layer, "layer_index", None) != index
            or not getattr(layer, "_hcu_bf16_ops", False)
            or layer._forward_pre_hooks or layer._forward_hooks
        ):
            return []
        params = _parameters(layer, x, kw)
        if params is None:
            return []
        plan.append((layer, params))
    plan.reverse()
    return plan


def try_block(block, x, kw):
    workspace = _CURRENT.get()
    if (
        workspace is None or torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    if not workspace.pending:
        if workspace.bypass and block.layer_index != 0:
            return None
        plan = []
        if torch.cuda.current_stream().cuda_stream == workspace.stream:
            plan = _plan(workspace.stage, block, x, kw)
        use_qkv = pipeline.enabled(plan, x.shape[0], workspace.lib) if plan else False
        if use_qkv and not workspace.pipeline_checked:
            workspace.pipeline_checked = True
            kernel = pipeline.load_kernel(workspace.rank)
            if kernel is not None:
                try:
                    workspace.pipeline = pipeline.Pipeline(workspace, kernel)
                except (AttributeError, OSError, RuntimeError) as exc:
                    _LOG.warning("MiniMax-H3 QKV pipeline unavailable on rank %d: %s", workspace.rank, exc)
        workspace.use_qkv_pipeline = use_qkv and workspace.pipeline is not None
        key = (len(plan) << 32) | (workspace.use_qkv_pipeline << 24) | x.shape[0] if plan else 0
        workspace.bypass = not _agree(workspace.group, key)
        if workspace.bypass:
            return None
        if not workspace.reserve(x.shape[0]):
            _CURRENT.set(None)
            return None
        workspace.pending = plan
        workspace.hidden = x
    expected, params = workspace.pending.pop()
    if (
        expected is not block or workspace.hidden is not x
        or torch.cuda.current_stream().cuda_stream != workspace.stream
    ):
        raise RuntimeError("MiniMax-H3 IPC block sequence, hidden state or stream changed")
    if not workspace.pending:
        workspace.hidden = None
    return workspace.forward(block, x, params, kw)
