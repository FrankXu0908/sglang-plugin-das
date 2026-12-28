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

    def test_one_rank_vetoes_before_allocation(self):
        layer = SimpleNamespace(layer_index=0)
        workspace = Mock(stream=11)
        token = ipc._CURRENT.set(workspace)
        self.addCleanup(ipc._CURRENT.reset, token)
        with patch.object(ipc, "_parameters", return_value=object()), patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ), patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=11)
        ), patch.object(ipc.dist, "all_reduce", side_effect=lambda t, **kw: t[0].zero_()):
            self.assertIsNone(ipc.try_block(layer, torch.empty(9456, 1), {}))
        workspace.initialize.assert_not_called()
        workspace.forward.assert_not_called()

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
