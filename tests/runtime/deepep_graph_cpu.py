from __future__ import annotations

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as S
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
from sglang.srt.model_executor.runner_utils import deepep_adapter as native
from sglang.srt.plugins.hook_registry import HookRegistry

from hcu_sglang import deepep_graph as graph
from hcu_sglang.layers.moe import deepep_current as moe

BASE = [native.DeepEPCudaGraphRunnerAdapter]
Buffer = moe.DeepEPBuffer
Mode = moe.DeepEPMode


class DeepEPGraphCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = patch.object(graph, "is_hcu", return_value=True)
        device.start()
        cls.addClassCleanup(device.stop)
        if not hasattr(full.FullCudaGraphBackend.capture_one, "__wrapped__"):
            HookRegistry.reset()
            graph.register_hooks()
            HookRegistry.apply_hooks()
            assert set(HookRegistry._hooks) == HookRegistry._patched

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.object(graph.dist, "get_process_group_ranks", return_value=[0, 1])
        )
        stack.enter_context(
            patch.object(moe, "get_resources", return_value=S(buffers={}))
        )
        stack.enter_context(patch.object(moe, "_is_hcu", True))
        stack.enter_context(
            patch.object(moe, "_DEEPEP_LL_CLEAN_ACCEPTS_NUM_TOPK", True)
        )
        stack.enter_context(
            patch.object(
                moe.Buffer, "get_low_latency_rdma_size_hint", return_value=2048
            )
        )
        stack.enter_context(patch.object(full, "has_replay_hooks", return_value=False))
        stack.enter_context(patch.object(full, "graph_pool_capture_scope", nullcontext))
        stack.enter_context(patch.object(full, "graph_pool_replay_scope", nullcontext))
        stack.enter_context(patch.object(torch.cuda, "CUDAGraph", side_effect=Mock))
        self.events = []
        self.state = Buffer._state()
        self.state.__dict__.update(
            group=S(size=lambda: 2),
            group_size=2,
            hidden_size=64,
            num_experts=16,
            num_topk=2,
            num_max_dispatch_tokens_per_rank=32,
            num_qps_per_rank=8,
            deepep_mode=Mode.AUTO,
            buffer=S(
                low_latency_mode=True,
                num_rdma_bytes=4096,
                clean_low_latency_buffer=lambda *a, **kw: self.events.append(
                    ("clean", a, kw)
                ),
            ),
        )
        self.a = Buffer.get_low_latency_layout()
        self.b = self.a._replace(topk=3)
        self.backend = object.__new__(full.FullCudaGraphBackend)
        self.adapter = native.DeepEPCudaGraphRunnerAdapter()
        graph.after_resolve(self.backend, S(deepep_adapter=self.adapter))
        self.backend.__dict__.update(
            _cuda_graph_runner=S(deepep_adapter=self.adapter),
            _device_module=S(synchronize=Mock(), graph=lambda **kw: nullcontext()),
            _tp_group=Mock(),
            _precarve=S(measure=nullcontext, mint=Mock()),
            _pool=None,
            _capture_stream=None,
            _memory_saver_adapter=None,
            _reuse_output_buffer=False,
            _output_buffer=None,
            _graphs={},
            _outputs={},
            _capture_inputs={},
        )

    def capture(self, key, mode, layout, *, declared_extend=True):
        self.adapter.capture(declared_extend)

        def run():
            Buffer.transition_dispatch_state(mode, layout)
            Buffer.record_communication("dispatch", mode)
            Buffer.record_communication("combine", mode)
            return key.size

        self.backend.capture_one(key, run)
        self.backend._graphs[key].replay.side_effect = lambda: self.events.append(
            ("replay", key)
        )

    def test_class_alias_and_draft_extend_actual_dispatch(self):
        self.assertIs(
            native.DeepEPCudaGraphRunnerAdapter, graph.DeepEPCudaGraphRunnerAdapter
        )
        self.assertIsInstance(self.adapter, BASE[0])
        key = ShapeKey(4)
        self.capture(key, Mode.AUTO.resolve(False), self.a)
        Buffer.transition_dispatch_state(Mode.NORMAL)
        self.adapter.replay()
        self.adapter.replay()
        self.assertEqual(self.events, [])
        self.assertEqual(self.backend.replay(key, None), 4)
        self.assertEqual(self.state.dispatch_mode, moe.DeepEPDispatchMode.LOW_LATENCY)
        self.backend.replay(key, None)
        self.assertEqual(
            self.events,
            [
                ("clean", (32, 64, 16), {"num_topk": 2}),
                ("replay", key),
                ("replay", key),
            ],
        )

    def test_per_key_variant_recapture_and_normal_prefill(self):
        a, b = ShapeKey(4), ShapeKey(4, attention_variant="sparse")
        self.capture(a, Mode.LOW_LATENCY, self.a, declared_extend=False)
        self.capture(b, Mode.LOW_LATENCY, self.b)
        self.events.clear()
        self.backend.replay(a, None)
        self.backend.replay(b, None)
        self.assertEqual(
            [e[2]["num_topk"] for e in self.events if e[0] == "clean"], [2, 3]
        )
        self.capture(b, Mode.NORMAL, None)
        self.backend.replay(a, None)
        self.events.clear()
        self.backend.replay(b, None)
        self.assertEqual(self.state.dispatch_mode, moe.DeepEPDispatchMode.NORMAL)
        self.backend.replay(a, None)
        self.assertEqual(
            self.events,
            [("replay", b), ("clean", (32, 64, 16), {"num_topk": 2}), ("replay", a)],
        )
        self.backend.cleanup()
        self.assertEqual(self.backend._hcu_deepep_graphs, {})

    def test_no_communication_does_not_inherit_warmup_or_previous_capture(self):
        key = ShapeKey(3)
        self.capture(key, Mode.LOW_LATENCY, self.a)
        calls = iter([True, True, False])

        def forward():
            if next(calls):
                Buffer.record_communication("dispatch", Mode.NORMAL)

        self.backend.capture_one(key, forward)
        self.assertIsNone(self.backend._hcu_deepep_graphs[key])
        Buffer.transition_dispatch_state(Mode.NORMAL)
        self.backend.replay(key, None)
        self.assertEqual(self.events, [])
        self.assertEqual(self.state.dispatch_mode, moe.DeepEPDispatchMode.NORMAL)

    def test_graph_with_internal_clean_keeps_its_exit_layout(self):
        key = ShapeKey(4)

        def forward():
            for layout in (self.a, self.b):
                Buffer.transition_dispatch_state(Mode.LOW_LATENCY, layout)
                Buffer.record_communication("dispatch", Mode.LOW_LATENCY)
                Buffer.record_communication("combine", Mode.LOW_LATENCY)

        self.backend.capture_one(key, forward)
        Buffer.transition_dispatch_state(Mode.NORMAL)
        self.events.clear()
        self.backend.replay(key, None)
        self.assertEqual(self.events, [])
        self.assertEqual(Buffer.get_low_latency_layout(), self.b)
        self.assertEqual(self.state.dispatch_mode, moe.DeepEPDispatchMode.LOW_LATENCY)

    def test_capture_exception_and_stale_buffer_never_replay(self):
        key = ShapeKey(4)
        self.capture(key, Mode.LOW_LATENCY, self.a)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.backend.capture_one(key, Mock(side_effect=RuntimeError("failed")))
        self.assertIsNone(Buffer.capture_events.get())
        self.assertNotIn(key, self.backend._hcu_deepep_graphs)
        self.capture(key, Mode.LOW_LATENCY, self.a)
        self.state.buffer = object()
        with self.assertRaisesRegex(RuntimeError, "buffer changed"):
            self.backend.replay(key, None)
        self.backend._graphs[key].replay.assert_not_called()

    def test_non_hcu_preserves_wrapped_original(self):
        fn = Mock(return_value=42)
        with patch.object(graph, "is_hcu", return_value=False):
            self.assertEqual(
                graph.around_capture(fn, self.backend, "key", None, capture_inputs=7),
                42,
            )
        fn.assert_called_once_with(self.backend, "key", None, capture_inputs=7)


if __name__ == "__main__":
    unittest.main()
