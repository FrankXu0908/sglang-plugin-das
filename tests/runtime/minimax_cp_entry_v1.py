from functools import partial
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from hcu_sglang.layers.attention import minimax_m31_cp as cp


def test_general_hcu_entry_installs_sparse_cp_hook():
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.attention.minimax_sparse_backend import MiniMaxSparseAttnBackend
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.layers.attention.minimax_sparse_backend.MiniMaxSparseAttnBackend.forward_extend"
    hooks = HookRegistry._hooks.get(target, [])
    assert any(kind == HookType.AROUND and isinstance(fn, partial)
               and fn.func is cp._prefill_cp for kind, fn, *_ in hooks)
    assert target in HookRegistry._patched
    assert callable(MiniMaxSparseAttnBackend.forward_extend)


def test_non_cp_preserves_v1_output_quantization_argument():
    original = Mock(return_value=object())
    backend, q, k, v, layer, batch = [object() for _ in range(6)]
    index = dict(idx_q=object(), idx_k=object(), idx_v=None)
    with patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=False):
        actual = cp._prefill_cp(original, backend, q, k, v, layer, batch,
                                False, **index, out_quant="fp8")
    assert actual is original.return_value
    original.assert_called_once_with(backend, q, k, v, layer, batch,
                                     False, **index, out_quant="fp8")


def test_real_backend_gathers_cp_rows_before_cache_write():
    import torch
    from sglang.srt.plugins import load_plugins

    load_plugins()
    from sglang.srt.layers.attention.minimax_sparse_backend import MiniMaxSparseAttnBackend

    q = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    k, v, idx_k = q + 10, q + 20, q + 30
    payload = torch.cat([x.flatten(1) for x in (k, v, idx_k)], dim=1)
    strategy = SimpleNamespace(name="zigzag", gather_kv_cache=Mock(
        return_value=torch.cat((payload, payload + 100), dim=0)))
    meta = SimpleNamespace(total_q_prev_tokens=1, total_q_next_tokens=1)
    for name, length in (("prev", 2), ("next", 4)):
        setattr(meta, f"cu_seqlens_q_{name}_tensor", torch.tensor([0, 1]))
        setattr(meta, f"kv_len_{name}_tensor", torch.tensor([length]))
        setattr(meta, f"actual_seq_q_{name}_tensor", torch.tensor([1]))
        setattr(meta, f"actual_seq_q_{name}_list", [1])
        setattr(meta, f"kv_len_{name}_list", [length])
    batch = SimpleNamespace(out_cache_loc=torch.tensor([7, 1, 9, 3]),
                            attn_cp_metadata=meta, req_pool_indices=torch.tensor([0]))
    cached = torch.zeros(10, 2, 2)
    writes = []
    def store(layer, loc, full_k, full_v, full_idx, idx_v, *scales):
        assert full_k.shape[0] == full_v.shape[0] == full_idx.shape[0] == loc.numel(), "global KV rows"
        torch.testing.assert_close(full_k, torch.cat((k, k + 100)))
        torch.testing.assert_close(full_v, torch.cat((v, v + 100)))
        torch.testing.assert_close(full_idx, torch.cat((idx_k, idx_k + 100)))
        writes.append(loc.clone())
    backend = MiniMaxSparseAttnBackend.__new__(MiniMaxSparseAttnBackend)
    backend.__dict__.update(
        is_npu=False, is_hip=False, _linear_verify=False, _loc_mapping=None,
        _is_sparse_kv_cached_by_fusion=lambda *args: False,
        disable_value_layer_ids={0},
        block_size_q=1, block_size_k=128, topk_blocks=16, init_blocks=1,
        local_blocks=1, score_type="max", page_size=128, req_to_token=object(),
        kv_pool=SimpleNamespace(set_fused_kv_index_buffer=store,
            get_kv_buffer=lambda _: (cached, cached), get_index_k_buffer=lambda _: cached),
    )
    layer = SimpleNamespace(layer_id=0, **{f"{name}_scale_float": 1.0
        for name in ("q", "k", "v", "idx_q", "idx_k", "idx_v")})
    with pytest.raises(AssertionError, match="global KV rows"):
        unwrap(MiniMaxSparseAttnBackend.forward_extend)(backend, q, k, v, layer,
            batch, idx_q=q, idx_k=idx_k, idx_v=None, out_quant="fp8")
    assert not writes
    kernel = Mock(side_effect=lambda **kw: (None, kw["q"].clone()))
    with patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=True), \
            patch("sglang.srt.layers.cp.utils.get_cp_strategy", return_value=strategy), \
            patch.object(cp, "try_store_cp_kv", return_value=None), \
            patch("sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse.minimax_sparse_prefill", kernel):
        idx_out, out = backend.forward_extend(q, k, v, layer, batch,
            idx_q=q, idx_k=idx_k, idx_v=None, out_quant="fp8")
    assert idx_out is None
    torch.testing.assert_close(out, q.flatten(1))
    assert len(writes) == 1
    assert kernel.call_count == 2
    torch.testing.assert_close(strategy.gather_kv_cache.call_args.args[0], payload)
