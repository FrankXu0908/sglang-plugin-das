import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3_ipc as ipc
from hcu_sglang.multimodal_gen import minimax_h3_modulation as modulation


class H3IPCTests(unittest.TestCase):
    def test_disabled_keeps_original(self):
        original = Mock(return_value=object())
        layer = SimpleNamespace(_hcu_bf16_ops=True)
        with patch.dict(os.environ, H3_IPC_COMM="0"), patch.object(ipc, "_native") as load:
            with ipc.request_scope():
                result = modulation.around_layer_forward(original, layer, "x", flag=1)
            self.assertIs(result, original.return_value)
            original.assert_called_once_with(layer, "x", flag=1)
            load.assert_not_called()

    def test_fc2_uses_ipc_destination_and_keeps_partial_fallback(self):
        ws = ipc._Workspace(object(), None, 0, 19)
        ws.tp = Mock()
        ws.views = [None, None, None, torch.empty(5, 3)]
        x = torch.empty(3, 4)
        for marked, accepted in ((False, False), (True, False), (True, True)):
            layer = SimpleNamespace(weight=object(), partial_into=Mock())
            if marked:
                layer._hcu_minimax_h3_gemm = "fc2"
            with patch.object(ipc, "try_gemm", side_effect=lambda *a, out: out if accepted else None) as gemm:
                out = ws.project(layer, x, 1)
            self.assertEqual(out.data_ptr(), ws.views[3].data_ptr())
            self.assertEqual(out.shape, (3, 3))
            if marked:
                gemm.assert_called_once_with("fc2", x, layer.weight, None, out=out)
            else:
                gemm.assert_not_called()
            if accepted:
                layer.partial_into.assert_not_called()
            else:
                layer.partial_into.assert_called_once_with(x, out)
            ws.tp.wait.assert_called_once_with(ws.lib, ws.event, ws.stream)
            ws.tp.reset_mock()

    def test_topology_and_epochs(self):
        addresses = {i: 0x10000 * (i + 1) for i in range(8)}
        sp, tp = ipc._groups(5)
        self.assertEqual(sp, (1, 3, 5, 7))
        self.assertEqual(tp, (4, 5))
        a = ipc._Channel(addresses, 0, sp, 5, 1500000000)
        b = ipc._Channel(addresses, 1024, tp, 5, 1500000000)
        self.assertEqual(a.peers[2], addresses[5])
        self.assertEqual(b.peers[1], addresses[5] + 1024)
        lib = Mock()
        lib.h3_ipc_sync.return_value = 0
        for channel in (a, a, b, b, a):
            channel.wait(lib, 13, 19)
        self.assertEqual((a.epoch, b.epoch), (3, 2))
        lib.h3_ipc_sync.assert_called_with(a.peers, 2, 4, 3, 1500000000, 13, 19)
        lib.h3_ipc_sync.return_value = 5
        with self.assertRaisesRegex(RuntimeError, "IPC failed"):
            a.wait(lib, 13, 19)

    def test_timeout_uses_device_wall_clock(self):
        lib = Mock()
        ws = ipc._Workspace(lib, "world", 3, 11)
        ws.capacity = 18384
        lib.h3_ipc_clock_khz.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "wall clock"):
            ws._allocate()
        lib.h3_ipc_alloc.assert_not_called()
        lib.h3_ipc_clock_khz.return_value = 25000
        lib.h3_ipc_alloc.return_value = lib.h3_ipc_event.return_value = 0
        with patch.object(torch.cuda, "synchronize"):
            ws._allocate()
        lib.h3_ipc_clock_khz.assert_called_with(3)
        self.assertEqual(ws.timeout_ticks, 1_500_000_000)
        sizes = [call.args[2] for call in lib.h3_ipc_alloc.call_args_list]
        self.assertEqual(sizes, [18384 * 2 * (10752 + 3584 + 5376 * 2), 2048])

    def test_reserve_grows_only_between_stacks(self):
        ws = ipc._Workspace(Mock(), "world", 0, 11)
        with patch.object(ws, "initialize", return_value=True) as init, patch.object(ws, "close") as close:
            self.assertTrue(ws.reserve(9440))
            ws.started = True
            self.assertTrue(ws.reserve(9440))
            self.assertTrue(ws.reserve(9000))
            init.assert_called_once()
            close.assert_not_called()
            self.assertTrue(ws.reserve(27328))
            self.assertEqual(ws.capacity, 27328)
            self.assertEqual(init.call_count, 2)
            close.assert_called_once()
            init.return_value = False
            self.assertFalse(ws.reserve(32769))
            self.assertEqual(close.call_count, 3)

    def _stack(self, count):
        layers = [
            SimpleNamespace(
                layer_index=i, _hcu_bf16_ops=True, _forward_hooks={}, _forward_pre_hooks={},
                attn=SimpleNamespace(qkv_proj=object()),
            )
            for i in range(count)
        ]
        stage = SimpleNamespace(transformer=SimpleNamespace(model=SimpleNamespace(blocks=layers)))
        ws = ipc._Workspace(Mock(), "world", 0, 11, stage)
        ws.forward = Mock(side_effect=lambda layer, x, params, kw: x)
        ws.reserve = Mock(return_value=True)
        token = ipc._CURRENT.set(ws)
        self.addCleanup(ipc._CURRENT.reset, token)
        for obj, name, result in (
            (torch.cuda, "is_current_stream_capturing", False),
            (torch.cuda, "current_stream", SimpleNamespace(cuda_stream=11)),
            (ipc, "_parameters", object()),
        ):
            context = patch.object(obj, name, return_value=result)
            context.start()
            self.addCleanup(context.stop)
        return ws, layers, {"block_adaln_params": ((),) * count}

    def test_one_vote_for_all_fifty_layers(self):
        ws, layers, kw = self._stack(50)
        with patch.object(ipc, "_agree", return_value=True) as vote:
            for n in (9440, 9457, 18384, 27328):
                x = torch.empty(n, 1)
                for layer in layers:
                    self.assertIs(ipc.try_block(layer, x, kw), x)
                vote.assert_called_once_with(ws.group, (50 << 32) | n)
                ws.reserve.assert_called_once_with(n)
                self.assertFalse(ws.pending)
                vote.reset_mock()
                ws.reserve.reset_mock()

    def test_pipeline_disagreement_vetoes_before_ipc(self):
        ws, layers, kw = self._stack(2)
        ws.pipeline = object()
        ws.pipeline_checked = True
        x = torch.empty(9456, 1)
        with patch.object(ipc.pipeline, "enabled", return_value=True), patch.object(
            ipc, "_agree", return_value=False
        ) as vote:
            for layer in layers:
                self.assertIsNone(ipc.try_block(layer, x, kw))
            vote.assert_called_once_with(ws.group, (2 << 32) | (1 << 24) | 9456)
        ws.reserve.assert_not_called()
        ws.forward.assert_not_called()

    def test_queue_failure_votes_for_original_ipc_once_per_request(self):
        for error in (AttributeError("duStreamGetHwQueue"), RuntimeError("shared queue")):
            ws, layers, kw = self._stack(2)
            x = torch.empty(9456, 1)
            with patch.object(ipc.pipeline, "enabled", return_value=True), patch.object(
                ipc.pipeline, "load_kernel", return_value=object()
            ), patch.object(ipc.pipeline, "Pipeline", side_effect=error) as create, patch.object(
                ipc, "_agree", return_value=True
            ) as vote, self.assertLogs(ipc._LOG, level="WARNING"):
                for _ in range(2):
                    for layer in layers:
                        self.assertIs(ipc.try_block(layer, x, kw), x)
                create.assert_called_once()
                self.assertEqual(vote.call_count, 2)
                vote.assert_called_with(ws.group, (2 << 32) | 9456)
            self.assertFalse(ws.use_qkv_pipeline)

    def test_missing_ready_kernel_keeps_original_ipc(self):
        ws, layers, kw = self._stack(2)
        x = torch.empty(9456, 1)
        with patch.object(ipc.pipeline, "enabled", return_value=True), patch.object(
            ipc.pipeline, "load_kernel", return_value=None
        ), patch.object(ipc, "_agree", return_value=True) as vote:
            for layer in layers:
                self.assertIs(ipc.try_block(layer, x, kw), x)
            vote.assert_called_once_with(ws.group, (2 << 32) | 9456)
        self.assertFalse(ws.use_qkv_pipeline)
        self.assertEqual(ws.forward.call_count, 2)

    def test_one_rank_vetoes_before_allocation(self):
        ws, layers, kw = self._stack(3)
        x = torch.empty(18384, 1)
        with patch.object(ipc.dist, "all_reduce", side_effect=lambda t, **kw: t[0].zero_()) as vote:
            for layer in layers:
                self.assertIsNone(ipc.try_block(layer, x, kw))
            vote.assert_called_once()
        ws.reserve.assert_not_called()
        ws.forward.assert_not_called()

    def test_last_layer_veto_falls_back_then_retries_next_stack(self):
        ws, layers, kw = self._stack(3)
        x = torch.empty(9456, 1)
        layers[-1]._hcu_bf16_ops = False
        with patch.object(ipc, "_agree", side_effect=lambda group, key: key > 0) as vote:
            for layer in layers:
                self.assertIsNone(ipc.try_block(layer, x, kw))
            vote.assert_called_once_with(ws.group, 0)
            ws.reserve.assert_not_called()
            layers[-1]._hcu_bf16_ops = True
            for layer in layers:
                self.assertIs(ipc.try_block(layer, x, kw), x)
            self.assertEqual(vote.call_count, 2)

    def test_mid_stack_order_change_cannot_fall_back_locally(self):
        ws, layers, kw = self._stack(3)
        x = torch.empty(9456, 1)
        with patch.object(ipc, "_agree", return_value=True) as vote:
            self.assertIs(ipc.try_block(layers[0], x, kw), x)
            with self.assertRaisesRegex(RuntimeError, "block sequence"):
                ipc.try_block(layers[2], x, kw)
            vote.assert_called_once()

    def test_partial_setup_releases_mappings_before_allocations(self):
        lib = Mock()
        lib.h3_ipc_close.return_value = lib.h3_ipc_destroy.return_value = 0
        ws = ipc._Workspace(lib, "world", 0, 11)
        ws.local = [101, 102]
        ws.mapped = [210, 211, 220]
        ws.event.value = 7
        with patch.object(torch.cuda, "synchronize"), patch.object(ipc.dist, "barrier") as barrier:
            ws.close()
        self.assertEqual(barrier.call_count, 2)
        calls = [args.args for args in lib.h3_ipc_close.call_args_list]
        self.assertEqual(calls, [(210, 0), (211, 0), (220, 0), (101, 1), (102, 1)])
        lib.h3_ipc_destroy.assert_called_once()

    def test_capture_does_not_enter_collectives(self):
        token = ipc._CURRENT.set(Mock())
        self.addCleanup(ipc._CURRENT.reset, token)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True), patch.object(
            ipc, "_agree"
        ) as vote:
            self.assertIsNone(ipc.try_block(None, None, {}))
            vote.assert_not_called()

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    def test_native_peer_layout_and_rounding(self):
        if ipc.ops.get_gcn_arch(torch.cuda.current_device()).partition(":")[0] != "gfx936":
            self.skipTest("requires gfx936")
        lib = ipc._native()
        if lib is None:
            self.skipTest("requires the IPC-enabled BF16 wheel")

        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

        def pointers(tensors):
            return (ipc._P * 4)(*(t.data_ptr() for t in tensors))

        n, rank, eps = 17, 2, 1e-5
        with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
            idx = torch.arange(n, device="cuda")
            q, k, v = rand(n, 3, 28, 128).unbind(1)
            inputs = (q, k, v, rand(128), rand(128), rand(n, 96), idx)
            packed = rand(4, n, 7, 384)
            peers = torch.zeros((4, 4, n, 7, 384), dtype=q.dtype, device=q.device)
            ipc.ops._launch(lib.h3_qpack, (*inputs, packed), n, eps)
            ipc.ops._launch(lib.h3_ipc_qpack, inputs, pointers(peers), rank, n, eps)
            self.assertTrue(torch.equal(peers[:, rank], packed))
            self.assertFalse(peers[:, :rank].count_nonzero().item())
            self.assertFalse(peers[:, rank + 1:].count_nonzero().item())

            heads = rand(4, n, 7, 128)
            merged = torch.zeros((4, n, 4, 7, 128), dtype=q.dtype, device=q.device)
            ipc.ops._launch(lib.h3_ipc_merge, (heads,), pointers(merged), rank, n)
            self.assertTrue(torch.equal(merged[:, :, rank], heads))

            x, local, remote, gate, shift, scale = (rand(n, 5376) for _ in range(6))
            norm = rand(5376)
            ref = x.clone()
            actual, expected = torch.empty_like(x), torch.empty_like(x)
            ipc.ops._launch(
                lib.h3_adaln, (ref, gate, local + remote, norm, shift, scale, idx, expected),
                672, n, eps,
            )
            ipc.ops._launch(
                lib.h3_ipc_adaln, (x, gate, local, norm, shift, scale, idx, actual),
                672, n, eps, remote.data_ptr(),
            )
            self.assertTrue(torch.equal(ref, x))
            self.assertTrue(torch.equal(expected, actual))
            ipc.ops._launch(lib.h3_gate, (ref, local + remote, gate, idx), 672, n)
            ipc.ops._launch(lib.h3_ipc_gate, (x, local, gate, idx), 672, n, remote.data_ptr())
            self.assertTrue(torch.equal(ref, x))
