from types import SimpleNamespace as S

import torch

from hcu_sglang.mem_cache.cp_cache_layer_split.transfer import (
    match_transfer_entries, window_transfer_buf_infos,
)


def test_window_transfer_maps_one_request_slot_by_global_layer():
    def make_window(layer_ids, slots):
        capacity, page_size = 8, 4
        pages = 2 * slots + 1  # includes sink page
        return S(capacity=capacity, page_size=page_size, num_slots=slots,
                 state=S(kv_buffer=[torch.zeros((pages, 12), dtype=torch.uint8) for _ in layer_ids]),
                 tags=torch.full((len(layer_ids), slots * capacity + page_size), -1, dtype=torch.int64))

    import ctypes
    src_layers, dst_layers = [3, 4], list(range(8))
    source, dest = make_window(src_layers, 4), make_window(dst_layers, 9)
    for local, global_layer in enumerate(src_layers):
        source.state.kv_buffer[local][2:4].fill_(global_layer)
        source.tags[local, 8:16].fill_(100 + global_layer)
    src_ptrs, src_lens, src_items = window_transfer_buf_infos(source)
    dst_ptrs, dst_lens, dst_items = window_transfer_buf_infos(dest)
    assert src_lens == [n * 4 for n in src_items]
    assert dst_lens == [n * 9 for n in dst_items]
    def descriptors(layers):
        return [(family, layer) for family in ("kv", "tags") for layer in layers]
    for i, j in match_transfer_entries(descriptors(src_layers), descriptors(dst_layers), src_items, dst_items):
        ctypes.memmove(dst_ptrs[j] + 5 * dst_items[j], src_ptrs[i] + src_items[i], src_items[i])
    for layer, buffer in enumerate(dest.state.kv_buffer):
        expected = layer if layer in src_layers else 0
        assert torch.all(buffer[10:12] == expected)
        assert torch.all(buffer[:10] == 0) and torch.all(buffer[12:] == 0)
        assert torch.all(dest.tags[layer, 40:48] == (100 + layer if layer in src_layers else -1))
        assert torch.all(dest.tags[layer, :40] == -1) and torch.all(dest.tags[layer, 48:] == -1)


def test_dspark_window_replaces_only_target_paged_swa(monkeypatch):
    from hcu_sglang.disagg.protocol import StateType
    from hcu_sglang.mem_cache.cp_cache_layer_split import handshake
    from sglang.srt.disaggregation.base import conn
    import pytest

    monkeypatch.setattr(handshake, "get_spec", lambda: S(speculative_algorithm="DSPARK", speculative_num_draft_tokens=5))
    kv = S(mla_compression_ratios=[1, 2], kv_layer_ids=[], kv_item_lens=[], state_item_lens=[])
    for states in ([conn.StateType.SWA, conn.StateType.SWA], [StateType.DSV41_SWA_WINDOW, conn.StateType.SWA]):
        kv.state_types = states
        assert handshake.get_dsv41_spec_layout(kv)["state_types"] == [x.value for x in states]
    for states in ([StateType.DSV41_SWA_WINDOW], [StateType.DSV41_SWA_WINDOW, StateType.SWA, StateType.SWA]):
        kv.state_types = states
        with pytest.raises(RuntimeError, match="target and draft SWA state"):
            handshake.get_dsv41_spec_layout(kv)


def test_prefill_window_commit_on_owning_cp_rank_only():
    from unittest.mock import Mock
    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang.mem_cache.cp_cache_layer_split.deepseek_v4_pool import CpCacheLayerSplitDeepSeekV4TokenToKVPool
    from hcu_sglang.models.deepseek.current_v4.hcu_backend.backend import DeepseekV4AttnBackend

    pool = object.__new__(CpCacheLayerSplitDeepSeekV4TokenToKVPool)
    pool._swa_global_to_local = {5: 0}
    pool._is_layer_owned = lambda layer: layer == 5
    pool.cp_rank = 1
    pool.request_window = Mock()
    result = object()
    backend = S(token_to_kv_pool=pool, is_dspark_draft=False, _forward_attention=Mock(return_value=result))
    batch = S(forward_mode=S(is_idle=lambda: False))
    for layer_id in (0, 5):
        assert DeepseekV4AttnBackend.forward(backend, None, None, None, S(layer_id=layer_id), batch) is result
    assert backend._forward_attention.call_count == 2
    pool.request_window.commit.assert_called_once_with(0)
