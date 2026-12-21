from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.mem_cache import dsv41_request_window as hook_mod


class TestDsv41RequestWindowCache(unittest.TestCase):
    def test_prefetch_checks_each_owner_once_and_reset_invalidates(self):
        import sys
        from unittest.mock import Mock, patch

        layout = SimpleNamespace(history_valid=torch.tensor([False, True]),
                                 history_pos=torch.tensor([-1, 4]),
                                 history_loc=torch.tensor([0, 1]))
        src = torch.tensor([2, 0])
        win = SimpleNamespace(layout=layout, _history_src=lambda _: src,
                              tags=torch.tensor([[4, 0, 200], [3, 0, 201]]),
                              capacity=1, prepared=None)
        event = Mock()
        runtime = SimpleNamespace(get_is_capture_mode=lambda: False, _capturing=lambda: False)
        with patch.dict(sys.modules, {"sglang.srt.mem_cache": SimpleNamespace(dsv41_request_window=runtime)}), patch.object(
            torch.cuda, "Event", return_value=event
        ), patch.object(
            torch, "empty_like", side_effect=lambda t, **kw: torch.empty(t.shape, dtype=t.dtype)
        ):
            hook_mod.prepare_prefill_history(win)
        pending = win._pending_history
        pending.check(0)
        self.assertNotIn(0, pending.unread)
        with self.assertRaisesRegex(RuntimeError, "SWA history is missing"):
            pending.check(1)
        event.synchronize.assert_called_once()
        with patch.object(hook_mod, "_IS_HCU", True):
            hook_mod.around_reset(None, win, torch.tensor([0]))
        self.assertIsNone(win._pending_history)
        self.assertTrue(torch.all(win.tags[:, 0] == -1))

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_masked_replay_copy_preserves_invalid_workspace_rows(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        layout = KVLayout.V4
        page = 4
        size = page * (layout.data_bytes + layout.scale_bytes)
        src = torch.arange(size, device="cuda").to(torch.uint8).reshape(1, size)
        dst = torch.zeros_like(src)
        expected = torch.zeros_like(src)
        ids = torch.arange(3, device="cuda", dtype=torch.int32)
        live = torch.tensor([False, True, False], device="cuda")
        hook_mod.copy_packed_rows(src, expected, ids[1:2], ids[1:2], page_size=page, layout=layout)
        hook_mod.copy_packed_rows(src, dst, ids, ids, page_size=page, layout=layout, valid=live)
        torch.testing.assert_close(dst, expected)

    def test_40_layer_history_src_reused_once_per_step_and_bit_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.srt.mem_cache import dsv41_request_window as R

        class DummyPool:
            def __init__(self, rows, layers):
                self.size = rows
                self.kv_layout = "NHD"
                self.kv_buffer = [
                    torch.arange(rows * 4, device="cuda", dtype=torch.float32)
                    .view(rows, 4)
                    .clone()
                    for _ in range(layers)
                ]

        saved_copy = R.copy_packed_tokens
        saved_capturing = R._capturing
        saved_cap_mode = R.get_is_capture_mode
        calls = {"history_src": 0}
        copied_srcs = []

        def fake_copy(src_buf, dst_buf, src, loc, page_size, layout):
            copied_srcs.append(src.clone())

        cap_state = {"capturing": False, "mode": False}
        R.copy_packed_tokens = fake_copy
        R._capturing = lambda: cap_state["capturing"]
        R.get_is_capture_mode = lambda: cap_state["mode"]
        try:
            win = R.RequestWindow(DummyPool, num_slots=4, layers=40, page_size=1, capacity=16, workspace_rows=8)
            orig_history_src = win._history_src

            def counted_history_src(layout):
                calls["history_src"] += 1
                return orig_history_src(layout)

            win._history_src = counted_history_src
            layout = SimpleNamespace(
                size=8,
                history_valid=torch.ones(8, device="cuda", dtype=torch.bool),
                history_req=torch.zeros(8, device="cuda", dtype=torch.int64),
                history_pos=torch.arange(8, device="cuda", dtype=torch.int64),
                history_loc=torch.arange(8, device="cuda", dtype=torch.int64),
            )
            hook_mod.around_activate(
                R.RequestWindow.activate.__wrapped__
                if hasattr(R.RequestWindow.activate, "__wrapped__")
                else R.RequestWindow.activate,
                win,
                layout,
            )
            win.tags[:, :8] = layout.history_pos

            orig_buffer = (
                R.RequestWindow.buffer.__wrapped__
                if hasattr(R.RequestWindow.buffer, "__wrapped__")
                else R.RequestWindow.buffer
            )
            for layer in range(40):
                hook_mod.around_buffer(orig_buffer, win, layer)
            self.assertEqual(calls["history_src"], 1)
            for src in copied_srcs[1:]:
                self.assertTrue(torch.equal(src, copied_srcs[0]))

            cap_state["capturing"] = True
            hook_mod.around_buffer(orig_buffer, win, 0)
            self.assertEqual(calls["history_src"], 2)
        finally:
            R.copy_packed_tokens = saved_copy
            R._capturing = saved_capturing
            R.get_is_capture_mode = saved_cap_mode

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_only_live_history_is_copied_and_checked(self):
        from unittest.mock import patch
        from sglang.srt.mem_cache import dsv41_request_window as R

        positions = torch.arange(4, device="cuda")
        layout = SimpleNamespace(history_loc=positions, history_pos=positions,
                                 history_valid=positions.remainder(2) == 1)
        tags = positions.repeat(3, 1)
        win = SimpleNamespace(layout=layout, prepared=None, tags=tags,
                              state=SimpleNamespace(kv_buffer=[None] * 3, kv_layout=None),
                              workspace=SimpleNamespace(kv_buffer=[None]), page_size=1,
                              _history_src=lambda _: positions)
        hook_mod._clear_history_src_cache(win)
        with patch.object(R, "_capturing", return_value=False), patch.object(
            R, "get_is_capture_mode", return_value=False
        ), patch.object(R, "copy_packed_tokens") as copy_rows:
            tags[:, 0] = -1
            hook_mod.around_buffer(None, win, 0)
            self.assertEqual(copy_rows.call_args.args[2].tolist(), [1, 3])
            self.assertEqual(copy_rows.call_args.args[3].tolist(), [1, 3])
            tags[1, 3] = -1
            with self.assertRaisesRegex(RuntimeError, "SWA history is missing"):
                hook_mod.around_buffer(None, win, 1)
            hook_mod._clear_history_src_cache(win)
            layout.history_valid.zero_()
            copy_rows.reset_mock()
            hook_mod.around_buffer(None, win, 2)
            copy_rows.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_window_prefetch_uses_global_rows_and_history_extent(self):
        from unittest.mock import Mock, patch
        from hcu_sglang.mem_cache.cp_cache_layer_split import deepseek_v4_pool as P

        cls = P.CpCacheLayerSplitDeepSeekV4TokenToKVPool
        raw = torch.zeros((8, 3), device="cuda", dtype=torch.uint8)
        ids = torch.tensor([7, 17], device="cuda", dtype=torch.int32)
        win = SimpleNamespace(workspace=SimpleNamespace(kv_buffer=[raw]),
                              layout=SimpleNamespace(size=18), page_size=4)
        for rank in (0, 1):
            pool = SimpleNamespace(request_window=win, cp_rank=rank, wait_layer_transfer=Mock(),
                                   _clear_extra_read_state=Mock(), _get_layer_owner_rank=lambda _: 0,
                                   get_swa_raw_buffer=Mock(return_value=raw), _broadcast_slots=Mock())
            for ready, pages in ((None, 5), ((2, 0), 0), ((2, 5), 2), ((1, 0), 5)):
                pool._replicated_window_rows = ready
                pool._broadcast_slots.reset_mock()
                with patch.object(P, "get_pynccl_broadcast_comm", return_value=None):
                    cls.prefetch_swa_layer(pool, 2, ids)
                self.assertIs(cls.get_swa_key_buffer_radix(pool, 2), raw)
                self.assertIs(cls.remap_flat_token_ids_for_read(pool, 2, ids, family="swa"), ids)
                self.assertIsNone(pool._replicated_window_rows)
                if pages:
                    args = pool._broadcast_slots.start.call_args.args
                    self.assertEqual((args[0], args[1], args[2].shape[0], args[3]), ("swa", 2, pages, 0))
                else:
                    pool._broadcast_slots.start.assert_not_called()
            self.assertEqual(pool.get_swa_raw_buffer.call_count, 4 if rank == 0 else 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_dense_window_matches_floored_layout_with_padding(self):
        from sglang.srt.mem_cache import dsv41_request_window as R
        fn = getattr(R.window_layout, "__wrapped__", R.window_layout)
        req = torch.tensor([1, 1, 1, 7, 7], device="cuda")
        pos = torch.tensor([0, 1, 2, 32, 33], device="cuda")
        floor = torch.tensor([0, 0, 0, 32, 32], device="cuda")
        kwargs = dict(num_groups=2, padded_rows=8, floor=floor)
        ref = hook_mod.around_window_layout(fn, req, pos, **kwargs)
        out = hook_mod.around_window_layout(fn, req, pos, history_free=True, **kwargs)
        offset = ref.history_loc.numel()
        self.assertFalse(ref.history_valid.any().item())
        self.assertEqual(out.history_loc.numel(), 0)
        self.assertEqual(out.size, ref.size - offset)
        torch.testing.assert_close(out.write_loc, ref.write_loc - offset)
        torch.testing.assert_close(out.indices, (ref.indices - offset).clamp_min(-1))
        torch.testing.assert_close(out.lengths, ref.lengths)
        torch.testing.assert_close(out.commit_mask, ref.commit_mask)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_cold_interleaved_rows_use_per_request_workspace_offsets(self):
        from hcu_sglang.models.deepseek.current_v4.hcu_backend.sparse_prefill_utils import SparsePrefillChunkCache
        device = torch.device("cuda")
        lengths = torch.tensor([9, 11], dtype=torch.int32, device=device)
        local_pos = torch.tensor([2, 1, 9], dtype=torch.int32, device=device)
        local_lens = torch.tensor([1, 2], dtype=torch.int32, device=device)
        cache = SparsePrefillChunkCache.build(
            seq_lens=lengths, extend_seq_lens=lengths, query_lens=local_lens,
            query_pos=local_pos, req_pool_indices=torch.arange(2, device=device),
            req_to_token=None, full_to_swa=None, swa_window_size=128, swa_page_size=256,
            num_qo_tokens=3, max_seq_len=11, total_swa=20, seq_lens_cpu=[9, 11],
            compact_seq_lens_cpu=(9, 11), request_window_layout=SimpleNamespace(size=20),
            real_query_seq_lens=local_lens, implicit_window=True,
        )
        self.assertEqual(cache.c0_combined_lens.tolist(), [3, 2, 10])
        for row, expected in enumerate(([0, 1, 2], [9, 10], list(range(9, 19)))):
            self.assertEqual(cache.c0_combined_indices[row, :len(expected)].tolist(), expected)

    def test_window_layout_padded_rows_and_leading_rows(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.srt.mem_cache import dsv41_request_window as R

        if not hasattr(R.WindowLayout, "leading_rows"):
            R.WindowLayout.leading_rows = hook_mod._leading_rows
        device = torch.device("cuda")
        req = torch.tensor([0, 0, 1], device=device, dtype=torch.int64)
        pos = torch.tensor([10, 11, 20], device=device, dtype=torch.int64)
        orig_fn = (
            R.window_layout.__wrapped__
            if hasattr(R.window_layout, "__wrapped__")
            else R.window_layout
        )
        padded = hook_mod.around_window_layout(
            orig_fn, req, pos, window=128, capacity=256, num_groups=4, padded_rows=6
        )
        self.assertEqual(padded.req.numel(), 6)
        self.assertEqual(padded.size, padded.history_loc.numel() + 6)
        self.assertFalse(bool(padded.commit_mask[3:].any()))
        lead = padded.leading_rows(3)
        self.assertEqual(lead.req.numel(), 3)
        self.assertEqual(lead.write_loc.numel(), 3)

    @unittest.skipUnless(torch.cuda.is_available(), "requires a device")
    def test_cp_window_queries_keep_global_kv_ids_and_replay_floor(self):
        from unittest.mock import patch
        from hcu_sglang.environ import register_envs

        register_envs()
        from hcu_sglang.models.deepseek.current_v4.hcu_backend import backend
        from sglang.srt.mem_cache import dsv41_request_window as R

        device = torch.device("cuda")
        extend = torch.tensor([3, 7], device=device, dtype=torch.int32)
        seq = torch.tensor([133, 12], device=device, dtype=torch.int32)
        req = torch.tensor([0] * 3 + [1] * 7, device=device)
        positions = torch.tensor([130, 131, 132, *range(5, 12)], device=device)
        floor = torch.tensor([128] * 3 + [4] * 7, device=device)
        original = getattr(R.window_layout, "__wrapped__", R.window_layout)
        layout = hook_mod.around_window_layout(
            original, req, positions, floor=floor, num_groups=2, padded_rows=16,
        )
        pool = SimpleNamespace(full_to_swa_index_mapping=None, get_swa_key_page_size=lambda: 256)
        target = SimpleNamespace(forward_metadata=SimpleNamespace(late_layer_tail=None),
                                 token_to_kv_pool=pool, req_to_token=None, is_dsv41=True)
        batch = SimpleNamespace(seq_lens_cpu=seq.cpu(), seq_lens=seq, extend_seq_lens=extend,
                                extend_seq_lens_cpu=[3, 7], extend_start_loc=extend.cumsum(0)-extend,
                                req_pool_indices=torch.arange(2, device=device))
        for rank in range(8):
            rows = slice(rank, None, 8)
            core = SimpleNamespace(request_window_layout=layout, seq_lens_casual=layout.pos[rows].int()+1,
                                   swa_page_indices=layout.indices[rows], swa_topk_lengths=layout.lengths[rows])
            topology = SimpleNamespace(attn_cp_size=8, attn_cp_rank=rank)
            with patch.object(backend, "get_parallel", return_value=topology), patch.object(
                backend, "dsa_use_prefill_cp", return_value=True
            ):
                cache = backend.DeepseekV4AttnBackend._build_sparse_prefill_chunk_cache(
                    target, batch, core, num_qo_tokens=2,
                )
            torch.testing.assert_close(cache.swa_token_ids, torch.arange(layout.size, device=device, dtype=torch.int32))
            torch.testing.assert_close(cache.c0_combined_lens, layout.lengths[rows])
            torch.testing.assert_close(cache.c0_combined_indices[:, :128], layout.indices[rows])
