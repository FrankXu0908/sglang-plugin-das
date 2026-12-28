import ctypes as C
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3_pipeline as pipeline


class TestH3Pipeline(unittest.TestCase):
    def setUp(self):
        config = patch.dict(os.environ)
        config.start()
        self.addCleanup(config.stop)
        os.environ.pop("H3_IPC_QKV_PIPELINE", None)
        self.lib = SimpleNamespace(h3_ipc_qpack_ready=Mock())
        self.plan = []
        for _ in range(2):
            qkv = SimpleNamespace(_hcu_minimax_h3_gemm="qkv")
            self.plan.append((SimpleNamespace(attn=SimpleNamespace(qkv_proj=qkv)), None))

    def test_enabled_by_default_and_can_opt_out(self):
        self.assertTrue(pipeline.enabled(self.plan, 27296, self.lib))
        os.environ["H3_IPC_QKV_PIPELINE"] = "0"
        self.assertFalse(pipeline.enabled(self.plan, 27296, self.lib))
        os.environ["H3_IPC_QKV_PIPELINE"] = "1"
        self.assertTrue(pipeline.enabled(self.plan, 27296, self.lib))
        self.plan[-1][0].attn.qkv_proj = object()
        self.assertFalse(pipeline.enabled(self.plan, 27296, self.lib))

    def test_shape_and_symbols(self):
        for m in (1024, 1025, 1040, 9456, 9457, 18384, 27296, 27312, 32767, 32768):
            self.assertTrue(pipeline.enabled(self.plan, m, self.lib))
        for m in (0, 1008, 1023, 32769, 32784):
            self.assertFalse(pipeline.enabled(self.plan, m, self.lib))
        self.assertFalse(pipeline.enabled([], 9456, self.lib))
        self.assertFalse(pipeline.enabled(self.plan, 9456, object()))

    def test_pack_stream_is_fixed_per_device(self):
        pipeline._qkv_pack_stream.cache_clear()
        self.addCleanup(pipeline._qkv_pack_stream.cache_clear)
        hip = Mock()
        streams = [Mock(), Mock()]
        props = [SimpleNamespace(multi_processor_count=n) for n in (80, 64)]

        def create(handle, words, mask, flags):
            self.assertEqual(flags, 1)
            self.assertEqual(words, len(mask))
            self.assertEqual(list(mask), [0xFFFFFFFF] * 2 + ([0xFFFF] if words == 3 else []))
            C.cast(handle, C.POINTER(C.c_void_p))[0] = words
            return 0

        hip.duExtStreamCreateWithCUMask.side_effect = create
        with patch.object(pipeline.C, "CDLL", return_value=hip), patch.object(
            torch.cuda, "get_device_properties", side_effect=props
        ), patch.object(torch.cuda, "ExternalStream", side_effect=streams) as wrap:
            for rank, stream in enumerate(streams):
                self.assertIs(pipeline._qkv_pack_stream(rank), stream)
                wrap.assert_called_with(3 - rank, device=rank)
            self.assertIs(pipeline._qkv_pack_stream(0), streams[0])
            self.assertEqual(wrap.call_count, 2)

    def test_stream_handle_released_on_wrap_failure(self):
        hip = Mock()
        hip.duExtStreamCreateWithCUMask.return_value = 0
        with patch.object(pipeline.C, "CDLL", return_value=hip), patch.object(
            torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=80)
        ), patch.object(torch.cuda, "ExternalStream", side_effect=RuntimeError("wrap")):
            with self.assertRaisesRegex(RuntimeError, "wrap"):
                pipeline._qkv_pack_stream(3)
            hip.hipStreamDestroy.assert_called_once()

    def test_reject_shared_unverified_or_high_priority_queue(self):
        main = SimpleNamespace(cuda_stream=0)
        aux = SimpleNamespace(cuda_stream=123, priority=0)
        ws = SimpleNamespace(rank=0)
        hip = Mock()
        with patch.object(torch.cuda, "current_stream", return_value=main), patch.object(
            pipeline, "_qkv_pack_stream", return_value=aux
        ), patch.object(torch.cuda, "Event"):
            for status in (0, 3):
                hip.duStreamGetHwQueue.return_value = status
                with self.assertRaisesRegex(RuntimeError, "hardware queue" if status == 0 else "HIP error"):
                    pipeline.Pipeline(ws, (hip, None))
            aux.priority = -1
            with self.assertRaisesRegex(RuntimeError, "normal-priority"):
                pipeline.Pipeline(ws, (hip, None))

    def test_only_qkv_symbol_required(self):
        hip = Mock()
        module = object()
        self.addCleanup(pipeline.load_kernel.cache_clear)
        with patch.object(pipeline.gemm, "_load_kernels", return_value=(hip, module, {})):
            for status in (0, 1):
                pipeline.load_kernel.cache_clear()
                hip.hipModuleGetFunction.return_value = status
                self.assertEqual(pipeline.load_kernel(0) is None, bool(status))
                hip.hipModuleGetFunction.assert_called_once()
                self.assertEqual(hip.hipModuleGetFunction.call_args.args[1:], (module, b"minimax_h3_qkv_ready"))
                hip.reset_mock()

    def test_launch_uses_weight_width_and_ceil_rows(self):
        pipe = object.__new__(pipeline.Pipeline)
        pipe.ready = torch.empty(128, 16, dtype=torch.int32)
        pipe.main = SimpleNamespace(cuda_stream=11)
        pipe.begin = Mock()
        pipe.aux = Mock()
        pipe.hip = Mock()
        pipe.hip.hipModuleLaunchKernel.return_value = 0
        pipe.kernel = object()
        for n, width in ((1040, 5376), (27296, 10752)):
            x = torch.empty(n, 8)
            weight = torch.empty(width, 8)
            pipe.ready.fill_(2)
            self.assertEqual(pipe._start(x, weight, x), width // 256)
            args = pipe.hip.hipModuleLaunchKernel.call_args.args
            self.assertEqual(args[:4], (pipe.kernel, width // 256, (n + 255) // 256, 1))
            self.assertFalse(pipe.ready.any())
        with self.assertRaisesRegex(RuntimeError, "stride"):
            pipe._start(torch.empty(1040, 24)[:, :8], weight, x)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_partial_last_tile_packs_only_valid_rows(self):
        from hcu_sglang.multimodal_gen import minimax_h3_ipc as ipc

        rank = torch.cuda.current_device()
        lib = ipc._native()
        if not pipeline.gemm._supported_device(rank) or not hasattr(lib, "h3_ipc_qpack_ready"):
            self.skipTest("requires gfx936 and QKV IPC kernel")
        kernel = pipeline.load_kernel(rank)
        if kernel is None:
            self.skipTest("requires QKV GEMM kernel")
        n, eps = 1025, 1e-5
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(n, 5376, **opts)
            w = torch.randn(10752, 5376, **opts)
            wq, wk = torch.randn(2, 128, **opts)
            rope = (torch.randn(n, 96, **opts), torch.arange(n, device="cuda"))
            attn = SimpleNamespace(qkv_proj=SimpleNamespace(weight=w),
                                   q_norm=SimpleNamespace(weight=wq, eps=eps),
                                   k_norm=SimpleNamespace(weight=wk))
            peers = torch.zeros(4, 4, n, 7, 384, **opts)
            dst = (ipc._P * 4)(*(p.data_ptr() for p in peers))
            ws = SimpleNamespace(rank=rank, lib=lib, destinations=[dst], sp=SimpleNamespace(rank=2),
                                 timeout_ticks=lib.h3_ipc_clock_khz(rank) * ipc._TIMEOUT_MS)
            pipe = pipeline.Pipeline(ws, kernel)
            pipe.qkv(ws, attn, x, rope)
            ref = torch.nn.functional.linear(x, w).chunk(3, dim=-1)
            packed = torch.empty(4, n, 7, 384, **opts)
            ipc.ops._launch(lib.h3_qpack, (*ref, wq, wk, *rope, packed), n, eps)
            self.assertTrue(torch.equal(peers[:, 2], packed))
            self.assertFalse(peers[:, :2].count_nonzero().item())
            self.assertFalse(peers[:, 3].count_nonzero().item())

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_ready_counters_and_projection_output(self):
        rank = torch.cuda.current_device()
        if not pipeline.gemm._supported_device(rank):
            self.skipTest("requires gfx936")
        if pipeline.gemm._load_kernels(rank) is None:
            self.skipTest("requires aicc and TileLang HCU")
        kernel = pipeline.load_kernel(rank)
        self.assertIsNotNone(kernel)
        with torch.cuda.stream(torch.cuda.Stream()):
            ws = SimpleNamespace(lib=self.lib, rank=rank)
            pipe = pipeline.Pipeline(ws, kernel)
            self.assertEqual(pipe.aux.priority, 0)
            self.assertNotEqual(pipeline._queue_id(pipe.hip, pipe.main), pipeline._queue_id(pipe.hip, pipe.aux))
            self.assertIs(pipeline.Pipeline(ws, kernel).aux, pipe.aux)
            width, depth = pipeline.gemm._SHAPES["qkv"]
            weight = torch.randn(width, depth, device="cuda", dtype=torch.bfloat16)
            for n in (27296, 1040, 1025, 9457, 32767):
                x = torch.randn(n, depth, device="cuda", dtype=torch.bfloat16)
                ref = pipeline.gemm.try_gemm("qkv", x, weight, None)
                guarded = ref.new_full((n + 512, width), -1.5)
                out = guarded[256:-256]
                columns = pipe._start(x, weight, out)
                pipe._join()
                self.assertTrue(torch.equal(ref, out))
                self.assertTrue((guarded[:256] == -1.5).all().item())
                self.assertTrue((guarded[-256:] == -1.5).all().item())
                expected = torch.zeros_like(pipe.ready)
                expected[:(n + 255) // 256, 0] = columns
                self.assertTrue(torch.equal(pipe.ready, expected))
