"""V4.1 Engram lookup for row-wise groups of 32, zero point 8."""
from functools import partial

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.srt.layers import engram


@triton.jit
def _lookup_int4(w_ptr, s_ptr, ids_ptr, out_ptr, lo, hi):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(ids_ptr + row).to(tl.int64)
    owned = (idx >= lo) & (idx < hi)
    local = tl.where(owned, idx - lo, 0).to(tl.int64)
    words = w_ptr.to(tl.int64).to(tl.pointer_type(tl.int32))
    scales = s_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    cols = tl.arange(0, 256)
    packed = tl.load(words + local * 32 + cols // 8, mask=owned, other=0)
    scale = tl.load(scales + local * 8 + cols // 32, mask=owned, other=0).to(tl.float32)
    value = ((packed >> (4 * (cols % 8))) & 15) - 8
    result = tl.where(owned, value.to(tl.float32) * scale, 0.0)
    tl.store(out_ptr + row * 256 + cols, result.to(tl.bfloat16))


def gather_int4(w_ptr, s_ptr, ids, out, lo, hi):
    assert ids.is_cuda and ids.is_contiguous() and ids.dtype in (torch.int32, torch.int64)
    assert out.device == ids.device and out.is_contiguous() and out.dtype == torch.bfloat16
    assert out.numel() == ids.numel() * 256
    if ids.numel():
        _lookup_int4[(ids.numel(),)](w_ptr, s_ptr, ids, out, lo, hi, num_warps=1)
    return out


class Int4EngramEmbedding(engram.EngramEmbedding):
    def __init__(self, num_embeddings, dim, layer_id, column_bounds):
        nn.Module.__init__(self)
        parallel = engram.get_parallel()
        self.tp_size = parallel.tp_size
        self.row_start, end = engram.shard_range(
            num_embeddings, column_bounds, parallel.tp_rank, self.tp_size
        )
        self.rows = end - self.row_start
        columns = len(column_bounds) - 1
        config = engram.resolve_engram_config(columns)
        if (
            dim != 256
            or self.rows < 1
            or config.placement != engram.EngramPlacement.CPU
            or config.replication != engram.EngramReplication.NONE
            or config.lookup == engram.EngramLookup.PEER_READ
        ):
            raise ValueError("INT4 Engram requires 256-wide per-rank CPU shards")

        self.dim = dim
        self.mxfp4 = False
        self.peer = None
        self.staged_by_scheduler = False
        self._sort_host_reads = False
        self.lookup = config.lookup
        self._cols_per_rank = engram.cols_per_rank(columns, self.tp_size)
        self._global_rows = num_embeddings
        self._layer_id = layer_id
        self._int4_loaded = set()
        self.row_bytes = self.dim // 2
        offset = self.rows * self.row_bytes
        nbytes = offset + self.rows * 16
        self.host_table = engram._HostTable(
            config.replication, nbytes, f"sglang_engram_{layer_id}", parallel.tp_group
        )
        raw = self.host_table.bytes[:nbytes]
        self.weight_packed = nn.Parameter(
            raw[:offset].view(torch.int32).view(self.rows, 32), requires_grad=False
        )
        self.weight_scale = nn.Parameter(
            raw[offset:].view(torch.bfloat16).view(self.rows, 8), requires_grad=False
        )
        self.weight_shape = nn.Parameter(
            torch.empty(2, dtype=torch.int64, device="cpu"), requires_grad=False
        )
        ptr = self.host_table.device_ptr
        self._host_table_ptrs = (ptr, ptr + offset)
        for key in ("weight_packed", "weight_scale", "weight_shape"):
            getattr(self, key).weight_loader = partial(self._load_int4, key)

    def _load_int4(self, key, param, src):
        expected = (2,) if key == "weight_shape" else (self._global_rows, param.shape[1])
        if key in self._int4_loaded or src.dtype != param.dtype or tuple(src.shape) != expected:
            raise ValueError(f"Invalid or duplicate INT4 Engram tensor {key} {src.shape} {src.dtype}")
        if key == "weight_shape":
            if src.tolist() != [self._global_rows, self.dim]:
                raise ValueError(f"Unexpected Engram shape {src.tolist()}")
            param.data.copy_(src)
        else:
            self._load_rows(param, src)
        self._int4_loaded.add(key)

    def finish_load(self, label):
        if self._int4_loaded != {"weight_packed", "weight_scale", "weight_shape"}:
            raise RuntimeError(f"Incomplete Engram INT4 {label}: {self._int4_loaded}")
        super().finish_load(label)
        engram.logger.info(
            "INT4 Engram loaded layer=%s start=%s rows=%s group=32 scale=bf16 lookup=%s",
            self._layer_id, self.row_start, self.rows, self.lookup,
        )

    def _owned_rows(self, indices):
        return gather_int4(
            *self._table_ptrs(),
            indices.reshape(-1).contiguous(),
            self.new_rows(indices),
            self.row_start,
            self.row_start + self.rows,
        )


class Int4Engram(engram.Engram):
    def __init__(self, config, layer_id, layout, quant_config=None, prefix="", *, image_token_id=None):
        nn.Module.__init__(self)
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.image_token_id = image_token_id
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        self.embed = Int4EngramEmbedding(
            layout.num_embeddings[self.layer_hash_index],
            layout.head_dim,
            layer_id,
            layout.column_bounds(self.layer_hash_index),
        )
        dim, hc_mult = config.hidden_size, config.hc_mult
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = engram.ReplicatedLinear(
            n_hash_cols * layout.head_dim,
            dim * (hc_mult + 1),
            bias=False,
            quant_config=quant_config,
            prefix=engram.add_prefix("wkv", prefix),
        )
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
