# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack, nullcontext
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from hcu_sglang.layers.moe import deepep_current as D
from hcu_sglang.layers.moe import dsv41_prefill_graph as G


class UnifiedPrefillGraphTests(unittest.TestCase):
    def test_installed_loader_reaches_registered_arena_reservation(self):
        from hcu_sglang.models.deepseek.deepseek_v4.hooks import causal_lm
        from hcu_sglang.models.deepseek.deepseek_v4.methods import causal_lm as methods
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            maybe_precompile_model_kernels_after_loading,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.plugins.hook_registry import HookRegistry

        model = object.__new__(DeepseekV4ForCausalLM)
        events = []
        with (
            patch.object(causal_lm, "is_hcu", return_value=True),
            patch.dict(os.environ, {"SGLANG_HCU_DSV41_UNIFIED_PREFILL": "1"}),
            patch.object(G, "reserve_for_model", side_effect=lambda value: events.append(("arena", id(value)))),
            patch.object(methods, "precompile_kernels_after_loading",
                         lambda value: events.append(("base", id(value)))),
        ):
            HookRegistry.reset()
            try:
                causal_lm.register_hooks()
                HookRegistry.apply_hooks()
                maybe_precompile_model_kernels_after_loading(model, "cpu")
            finally:
                HookRegistry.reset()
        self.assertEqual(events, [("base", id(model)), ("arena", id(model))])

    def test_model_layer_boundary_and_shape_fallback(self):
        inner = NS(_dsv41_prefill_graphs=True)
        module = NS(
            experts=NS(dispatcher=NS(_inners=[inner])),
            gate=NS(e_score_correction_bias_vl=object()),
            is_hash=False,
        )
        cp = NS(ranks=list(range(8)))
        parallel = NS(attn_cp_size=8, moe_ep_size=8, tp_group=cp,
                      attn_cp_group=cp, moe_ep_group=cp)
        batch = NS(batch_size=1, extend_seq_lens_cpu=[32768],
                   forward_mode=NS(is_context_parallel_extend=lambda: True,
                                   is_extend_without_speculative=lambda: True),
                   contains_image_inputs=lambda: False,
                   moe_num_token_non_padded=lambda: None)
        x = NS(is_cuda=True, dtype=torch.bfloat16, device=NS(index=0),
               is_contiguous=lambda: True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(G, "get_parallel", return_value=parallel))
            stack.enter_context(patch.object(G, "get_exec", return_value=NS(moe=NS(enable_eplb=False))))
            recorder_type = type("Noop", (), {})
            stack.enter_context(patch.object(G, "_ExpertDistributionRecorderNoop", recorder_type))
            stack.enter_context(patch.object(G, "get_global_expert_distribution_recorder",
                                             return_value=recorder_type()))
            stack.enter_context(patch.object(G, "is_capturing", return_value=False))
            stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
            arena = NS(compute_only=False, fixed_dispatch=False, multi_tail=NS(rows=128))
            stack.enter_context(patch.dict(G._arenas, {0: arena}))
            normal_forward = stack.enter_context(patch.object(G, "_normal_forward", return_value="normal"))
            tail_forward = stack.enter_context(patch.object(G, "_tail_forward", return_value="ll"))
            for layer in range(40):
                module.layer_id = layer
                x.shape = (4096 if layer < 21 else 16, 5120)
                self.assertEqual(G.maybe_forward(module, x, batch), "normal" if layer < 21 else "ll")
                x.shape = (17, 5120)
                self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.batch_size = 6
            batch.extend_seq_lens_cpu = [6656] * 4 + [4096, 2048]
            count = NS(device=x.device, numel=lambda: 1)
            batch.moe_num_token_non_padded = lambda: count
            for layer, rows, selected in (
                (0, 4096, arena),
                (21, 4096, arena),
                (21, 16, arena.multi_tail),
                (39, 96, arena.multi_tail),
                (39, 128, arena.multi_tail),
            ):
                with self.subTest(layer=layer, rows=rows):
                    module.layer_id = layer
                    x.shape = (rows, 5120)
                    self.assertEqual(G.maybe_forward(module, x, batch), "normal")
                    normal_forward.assert_called_with(module, x, batch, count, inner, selected)
            x.shape = (129, 5120)
            self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.extend_seq_lens_cpu[-1] -= 1
            x.shape = (96, 5120)
            self.assertIsNone(G.maybe_forward(module, x, batch))
            module.layer_id = 21
            x.shape = (16, 5120)
            batch.batch_size = 1
            batch.extend_seq_lens_cpu = [32768]
            batch.moe_num_token_non_padded = lambda: None
            batch.contains_image_inputs = lambda: True
            self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.contains_image_inputs = lambda: False
            arena.compute_only = True
            module.forward_deepep = Mock(return_value="compute")
            self.assertEqual(G.maybe_forward(module, x, batch), "compute")
            module.forward_deepep.assert_called_once_with(x, batch)
            self.assertIsNone(module.experts._dsv41_compute_graph)
            self.assertFalse(module._dsv41_graph_active)
            arena.fixed_dispatch = True
            arena.tail = None
            normal_forward.reset_mock()
            tail_forward.return_value = None
            self.assertEqual(G.maybe_forward(module, x, batch), "compute")
            normal_forward.assert_not_called()
            arena.tail = object()
            self.assertEqual(G.maybe_forward(module, x, batch), "normal")
            normal_forward.assert_called_once_with(module, x, batch, None, inner, arena.tail)
            arena.multi_tail = NS(rows=128)
            batch.batch_size = 6
            batch.extend_seq_lens_cpu = [6656] * 4 + [4096, 2048]
            count = NS(device=x.device, numel=lambda: 1)
            batch.moe_num_token_non_padded = lambda: count
            module.layer_id = 0
            x.shape = (4096, 5120)
            self.assertEqual(G.maybe_forward(module, x, batch), "normal")
            normal_forward.assert_called_with(module, x, batch, count, inner, arena)
            module.layer_id = 21
            x.shape = (96, 5120)
            self.assertEqual(G.maybe_forward(module, x, batch), "normal")
            normal_forward.assert_called_with(module, x, batch, count, inner, arena.multi_tail)
            x.shape = (129, 5120)
            self.assertIsNone(G.maybe_forward(module, x, batch))
            x.shape = (96, 5120)
            batch.extend_seq_lens_cpu[-1] -= 1
            self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.batch_size = 1
            batch.extend_seq_lens_cpu = [32768]
            batch.moe_num_token_non_padded = lambda: None
            x.shape = (16, 5120)
            arena.compute_only = False
            module._dsv41_graph_active = True
            self.assertIsNone(G.maybe_forward(module, x, NS()))
            module._dsv41_graph_active = False
            parallel.moe_ep_group = NS(ranks=list(range(1, 9)))
            self.assertIsNone(G.maybe_forward(module, x, batch))

    def test_full_graph_replays_padded_batch_and_rejects_only_mismatching_shape(self):
        batch = NS(batch_size=2, forward_mode=object())
        num_experts = 48
        expert = NS(
            _hcu_slimquant_w4a8_contiguous_hipc=True,
            moe_runner_config=NS(swiglu_limit=10.0),
            w4a8_padded_intermediate_size=G.I,
            w13_weight_scale=NS(shape=(num_experts, 2 * G.I, 1)),
            w2_weight_scale=NS(shape=(num_experts, G.H, 1)),
        )
        normal = NS(num_local_experts=num_experts, quant_config={"hcu_w4a8_int8_dispatch": True})
        dispatcher = NS(_normal_dispatcher=normal, _get_impl=lambda: normal)
        arena = NS(
            num_local_experts=num_experts, rows=4, fixed_dispatch=False,
            fixed=torch.empty(4, 1), result=torch.empty(4, 1),
            count=None, stream=None, event=Mock(), pool=object(),
        )
        eager_calls = Mock()

        def forward(x, current_batch):
            if current_batch is batch:
                eager_calls(x)
                return x + (x.shape[0] == 1)
            return x

        module = NS(experts=expert, layer_id=21, forward_deepep=forward)
        graph = Mock()

        def capture(run, pool, result, *, eager_reference):
            self.assertIsNotNone(eager_reference)
            graph.replay.side_effect = lambda: result.copy_(run())
            graph.replay()
            return graph, result

        stream = NS(cuda_stream=1)
        with (
            patch.object(torch.cuda, "current_stream", return_value=stream),
            patch.object(G, "_normal_context", return_value=nullcontext(NS())),
            patch.object(G, "_warmup_capture", side_effect=capture) as warmup,
            patch.object(G, "_all_ranks_match", side_effect=bool),
        ):
            x = torch.tensor([[2.0], [3.0]])
            result = G._normal_forward(module, x, batch, torch.tensor(2), dispatcher, arena)
            torch.testing.assert_close(result, x)
            self.assertEqual(arena.fixed.flatten().tolist(), [2.0, 3.0, 0.0, 0.0])
            self.assertEqual(arena.count.item(), 2)
            result = G._normal_forward(module, x * 2, batch, torch.tensor(2), dispatcher, arena)
            torch.testing.assert_close(result, x * 2)
            self.assertEqual(eager_calls.call_count, 1)

            short = x[:1]
            result = G._normal_forward(module, short, batch, torch.tensor(1), dispatcher, arena)
            torch.testing.assert_close(result, short + 1)
            self.assertEqual(arena.count.item(), 1)
            self.assertIsNone(G._normal_forward(module, short, batch, torch.tensor(1), dispatcher, arena))
            result = G._normal_forward(module, x, batch, torch.tensor(2), dispatcher, arena)
            torch.testing.assert_close(result, x)
            batch.batch_size = 1
            single = torch.arange(4.0).view(4, 1)
            result = G._normal_forward(module, single, batch, torch.tensor(4), dispatcher, arena)
            torch.testing.assert_close(result, single)
            self.assertEqual(eager_calls.call_count, 2)
            warmup.assert_called_once()

    def test_tail_restores_dispatcher_on_failure(self):
        low = NS(num_max_dispatch_tokens_per_rank=32, _get_buffer=Mock())
        normal = object()
        dispatcher = object.__new__(D.DeepEPDispatcher)
        dispatcher._dsv41_prefill_graphs = True
        dispatcher._normal_dispatcher, dispatcher._low_latency_dispatcher = normal, low
        module = NS(experts=NS())
        self.assertIs(dispatcher._get_impl(), normal)
        with self.assertRaisesRegex(ValueError, "capture"):
            with G._tail_context(module, dispatcher):
                self.assertIs(dispatcher._get_impl(), low)
                self.assertEqual(low.num_max_dispatch_tokens_per_rank, 16)
                self.assertTrue(module.experts._dsv41_tail_graph)
                raise ValueError("capture")
        self.assertIs(dispatcher._get_impl(), normal)
        self.assertEqual(low.num_max_dispatch_tokens_per_rank, 32)
        self.assertFalse(module._dsv41_graph_active)
        self.assertFalse(module.experts._dsv41_tail_graph)
        low._get_buffer.assert_called_once()

    def test_constructor_scope_allocates_both_dispatchers(self):
        with (
            patch.object(D, "_is_hcu", True),
            patch.object(D, "should_use_aiter_runner", return_value=False),
            patch.object(D, "_DeepEPDispatcherImplNormal"),
            patch.object(D, "_DeepEPDispatcherImplLowLatency"),
            patch.object(G, "_prefill_graph_mode", return_value="full"),
            patch.object(torch.cuda, "current_device", return_value=0),
        ):
            kwargs = dict(
                group=NS(), router_topk=6, num_experts=384,
                num_local_experts=48, hidden_size=5120, deepep_mode=D.DeepEPMode.NORMAL,
            )
            with D.dsv41_prefill_dispatchers():
                graph = D.DeepEPDispatcher(**kwargs)
                wrong_width = D.DeepEPDispatcher(**{**kwargs, "hidden_size": 2048})
            with patch.object(G, "_prefill_graph_mode", return_value="compute"):
                with D.dsv41_prefill_dispatchers():
                    static64 = D.DeepEPDispatcher(
                        **{**kwargs, "num_experts": 448, "num_local_experts": 56}
                    )
                    wrong_layout = D.DeepEPDispatcher(**{**kwargs, "num_experts": 448})
            with patch.object(G, "_prefill_graph_mode", return_value=None):
                with D.dsv41_prefill_dispatchers():
                    unsupported = D.DeepEPDispatcher(**kwargs)
            plain = D.DeepEPDispatcher(**kwargs)
        self.assertIs(graph.deepep_mode, D.DeepEPMode.AUTO)
        self.assertTrue(hasattr(graph, "_low_latency_dispatcher"))
        self.assertIs(static64.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertTrue(static64._dsv41_prefill_graphs)
        self.assertFalse(hasattr(static64, "_low_latency_dispatcher"))
        self.assertIs(wrong_layout.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertFalse(wrong_layout._dsv41_prefill_graphs)
        self.assertIs(wrong_width.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertIs(unsupported.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertIs(plain.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertFalse(hasattr(plain, "_low_latency_dispatcher"))

    def test_graph_device_support(self):
        for device, archtag, cus, expected in (
            (0, "gfx936:sramecc+", 80, "full"),
            (1, "gfx938", 64, "compute"),
            (2, "gfx938", 72, None),
        ):
            props = NS(gcnArchName=archtag, multi_processor_count=cus)
            with patch.object(torch.cuda, "get_device_properties", return_value=props):
                self.assertEqual(G._prefill_graph_mode(device), expected)
                G._prefill_graph_mode.cache_clear()

    def test_compute_graph_preserves_eager_buffer_layout(self):
        with patch.object(torch.cuda, "Event"):
            arena = G._NormalArena("meta", 56, compute_only=True)
        self.assertEqual(arena.gemm_rows, 43008)
        self.assertEqual(arena.gemm_quant.shape, (43008, 2304))
        self.assertEqual(arena.gemm_scales.shape, (43008, 1))

    def test_compute_graph_replay_updates_indices_and_preserves_overflow_fallback(self):
        arena = NS(mi=torch.full((8,), 9, dtype=torch.int32), gemm_rows=8)
        graph = Mock()
        layer = NS(_dsv41_compute_graph=arena, _dsv41_compute_graph_entry=(6, graph))
        run = Mock()
        self.assertTrue(G.replay_contiguous_gemms(layer, torch.tensor([55, 0, 8]), run, None))
        self.assertEqual(arena.mi.tolist(), [55, 0, 8, -1, -1, -1, 9, 9])
        self.assertFalse(G.replay_contiguous_gemms(layer, torch.zeros(7), run, None))
        graph.replay.assert_called_once_with()
        run.assert_not_called()

    def test_fixed_dispatch_rejects_host_counts(self):
        with (
            patch.object(torch.cuda, "Event"),
            patch.object(G._NormalArena, "_compact"),
        ):
            arena = G._NormalArena("meta", 48)
        self.assertEqual(arena.cap, 199680)
        self.assertEqual(arena.a.shape, (arena.cap, 5120))
        buffer = Mock()
        buffer.get_dispatch_layout.return_value = (None, None, None, None, None)
        buffer.dispatch_scatter.return_value = (1, 2, 3, [], 4, 5)
        normal = NS(_get_buffer=lambda: buffer, async_finish=True)
        x = (torch.empty((4096, 5120), dtype=torch.int8, device="meta"),
             torch.empty((4096, 1), dtype=torch.float32, device="meta"))
        ids = torch.empty((4096, 6), dtype=torch.int64, device="meta")
        with patch.object(D.DeepEPConfig, "get_instance", return_value=NS(normal_dispatch_config=None)):
            self.assertEqual(arena.dispatch(normal, x, ids, None, None), (1, 2, 3, [], 5))
            self.assertEqual(buffer.get_dispatch_layout.call_args.args[1], 384)
            self.assertEqual(normal.handle, 4)
            args = buffer.dispatch_scatter.call_args.kwargs
            self.assertEqual((args["expert_alignment"], args["num_worst_tokens"]), (64, 32768))
            buffer.dispatch_scatter.return_value = (1, 2, 3, [64], 4, 5)
            with self.assertRaisesRegex(RuntimeError, "host expert counts"):
                arena.dispatch(normal, x, ids, None, None)

    def test_fixed_normal_dispatch_preserves_eager_alignment_and_combine(self):
        with (
            patch.object(torch.cuda, "Event"),
            patch.object(G._NormalArena, "_compact"),
        ):
            arena = G._NormalArena("meta", 56, compute_only=True, fixed_dispatch=True)
        self.assertEqual(arena.cap, 210944)
        buffer = Mock()
        arena.oi = torch.zeros((2, 6), dtype=torch.int32)
        reset_event, layout_event = object(), object()

        def capture_after_reset():
            self.assertTrue(torch.all(arena.oi == -1))
            return reset_event

        buffer.capture.side_effect = capture_after_reset
        buffer.get_dispatch_layout.return_value = (None, None, None, None, layout_event)
        buffer.dispatch_scatter.return_value = (1, 2, 3, [], 4, 5)
        buffer.combine.return_value = (6, None, 7)
        normal = NS(_get_buffer=lambda: buffer, async_finish=True)
        x = (
            torch.empty((4096, 5120), dtype=torch.int8, device="meta"),
            torch.empty((4096, 1), dtype=torch.float32, device="meta"),
        )
        ids = torch.empty((4096, 6), dtype=torch.int64, device="meta")
        config = NS(normal_dispatch_config=None, normal_combine_config=None)
        with patch.object(D.DeepEPConfig, "get_instance", return_value=config):
            arena.dispatch(normal, x, ids, None, object())
            buffer.capture.assert_called_once_with()
            self.assertIs(buffer.get_dispatch_layout.call_args.kwargs["previous_event"], reset_event)
            self.assertEqual(buffer.get_dispatch_layout.call_args.args[1], 448)
            args = buffer.dispatch_scatter.call_args.kwargs
            self.assertIs(args["previous_event"], layout_event)
            self.assertEqual((args["expert_alignment"], args["num_worst_tokens"]), (256, 32768))
            self.assertEqual(arena.combine(normal, arena.gathered, None), (6, 7))
        buffer.combine_gather.assert_not_called()

    def test_fixed_tail_dispatch_requires_capture_safe_provider(self):
        from hcu_sglang.layers.moe import deepep_fp8

        class LegacyBuffer:
            def dispatch(self, x, *, num_worst_tokens=0):
                pass

        class FixedBuffer:
            def dispatch(self, x, *, num_worst_tokens=0, num_recv_tokens_per_expert_as_cuda=False):
                pass

        for flags, exports, buffer_type, supported in (
            ((False, False), ("ep_scatter", "ep_build_m_indices"), FixedBuffer, False),
            ((True, True), (), FixedBuffer, False),
            ((True, False), ("ep_scatter",), LegacyBuffer, False),
            ((True, False), ("ep_scatter",), FixedBuffer, True),
            ((False, True), ("ep_build_m_indices",), FixedBuffer, True),
        ):
            with (
                self.subTest(flags=flags, exports=exports, buffer_type=buffer_type),
                patch.object(deepep_fp8, "_use_lightop_ep_scatter", flags[0]),
                patch.object(deepep_fp8, "_use_lightop_ep_moe_align", flags[1]),
                patch.object(deepep_fp8, "lightop_op", NS(**{name: Mock() for name in exports})),
            ):
                self.assertEqual(G._supports_fixed_tail_dispatch(buffer_type), supported)

    def test_fixed_tail_dispatch_uses_device_counts(self):
        with patch.object(torch.cuda, "Event"), patch.object(G._NormalArena, "_compact"):
            arena = G._NormalArena("meta", 56, fixed_dispatch=True, rows=16)
        buffer = Mock()
        normal = NS(_get_buffer=lambda: buffer, async_finish=True)
        counts = torch.empty((56,), dtype=torch.int32, device="meta")
        ids = torch.empty((16, 6), device="meta", dtype=torch.int64)
        x = (torch.empty((16, G.H), device="meta", dtype=torch.int8),
             torch.empty((16, 1), device="meta"))
        buffer.get_dispatch_layout.return_value = (None, None, None, None, None)
        buffer.dispatch.return_value = (x, ids, None, counts, object(), None)
        with patch.object(D.DeepEPConfig, "get_instance", return_value=NS(normal_dispatch_config=None)):
            arena.dispatch(normal, x, ids, None, None)
            args = buffer.dispatch.call_args.kwargs
            self.assertEqual(args["num_worst_tokens"], 128)
            self.assertTrue(args["num_recv_tokens_per_expert_as_cuda"])
            self.assertIs(arena.counts, counts)
            buffer.dispatch_scatter.assert_not_called()
            counts_long = counts.to(torch.int64)
            buffer.dispatch.return_value = (x, ids, None, counts_long, object(), None)
            arena.dispatch(normal, x, ids, None, None)
            self.assertIs(arena.counts, counts_long)
            buffer.dispatch.return_value = (x, ids, None, [256] * 56, object(), None)
            with self.assertRaisesRegex(RuntimeError, "device-side"):
                arena.dispatch(normal, x, ids, None, None)

    def test_fixed_normal_capture_checks_original_eager(self):
        result = torch.empty(1)
        eager = torch.tensor([1.0])
        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(torch.cuda, "CUDAGraph", return_value=Mock()),
            patch.object(torch.cuda, "graph", return_value=nullcontext()),
            patch.object(G, "get_parallel", return_value=NS(tp_group=NS(cpu_group=None))),
            patch.object(G.dist, "all_reduce"),
        ):
            graph, output = G._warmup_capture(
                lambda: torch.tensor([2.0]), None, result, eager_reference=eager
            )
            padded_graph, padded_output = G._warmup_capture(
                lambda: torch.tensor([1.0, 0.0]),
                None,
                torch.empty(2),
                eager_reference=eager,
            )
        self.assertIs(graph, False)
        self.assertIs(output, eager)
        self.assertIsNot(padded_graph, False)
        torch.testing.assert_close(padded_output[:1], eager)

    def test_contiguous_eager_releases_intermediates_before_down_allocation(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_w4a8

        x = torch.ones((2, 8), dtype=torch.int8)
        scales = torch.ones((2, 1))
        layer = NS(w13_weight=None, w13_weight_scale=torch.empty(1, 6),
                   w2_weight=None, w2_weight_scale=torch.empty(1, 8),
                   moe_runner_config=NS(swiglu_limit=None, activation="silu"))
        intermediates = []
        new_empty = torch.Tensor.new_empty

        def allocate(source, shape, **kwargs):
            if source is x and shape == (256, 8) and kwargs.get("dtype") == torch.bfloat16:
                self.assertEqual(len(intermediates), 3)
                self.assertTrue(all(ref() is None for ref in intermediates))
            return new_empty(source, shape, **kwargs)

        def gemm(inputs, weights, output, indices):
            if output.shape[1] == 6:
                intermediates.extend(weakref.ref(t) for t in (*inputs, output))
            output.fill_(2)

        def quantize(gateup):
            return torch.ones((256, 3), dtype=torch.int8), torch.ones((256, 1))

        def gather(down, ids, weights, indices, output):
            output.copy_(down[:len(x)])

        with (
            patch.object(torch.Tensor, "new_empty", new=allocate),
            patch.object(deepep_fp8, "get_offloader", return_value=NS(forbid_copy_engine_usage=True)),
            patch.object(deepep_fp8, "copy_list_to_gpu_no_ce"),
            patch.object(deepep_fp8, "_ep_scatter_with_optional_lightop", new=lambda *a, **kw: (None, None)),
            patch.object(deepep_fp8, "_ep_gather_with_optional_lightop", new=gather),
            patch("deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc", new=gemm),
            patch("lightop.activation.fuse_silu_mul_quant", new=quantize),
        ):
            output = deepep_w4a8.run_contiguous_moe_core(layer, (x, scales, None, None, [256]))
        torch.testing.assert_close(output.hidden_states, torch.full_like(x, 2, dtype=torch.bfloat16))

@unittest.skipUnless(torch.cuda.is_available(), "requires a device for workspace views and stream events")
class PrefillWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda", 0)
        self.arena = NS(
            a=torch.empty((256, G.H), dtype=torch.int8, device=self.device),
            scale=torch.empty((256, 1), device=self.device),
            down=torch.empty((256, G.H), dtype=torch.bfloat16, device=self.device),
            active=False, stream=None, event=torch.cuda.Event(),
        )
        self.arena.gate = self.arena.down.view(-1)[:256 * 2 * G.I].view(256, 2 * G.I)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(G._arenas, {0: self.arena}, clear=True))
        stack.enter_context(patch.object(G, "is_capturing", return_value=False))

    def test_contiguous_core_uses_workspace_and_returns_private_result(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_w4a8

        x = torch.ones((2, G.H), dtype=torch.int8, device=self.device)
        scales = torch.ones((2, 1), device=self.device)
        layer = NS(w13_weight=None, w13_weight_scale=torch.empty(1, 2 * G.I),
                   w2_weight=None, w2_weight_scale=torch.empty(1, G.H),
                   moe_runner_config=NS(swiglu_limit=None, activation="silu"))
        dispatch = (x, scales, None, None, [256])

        def scatter(x, scale, ids, counts, grouped, grouped_scale, rows, **kwargs):
            self.assertEqual(grouped.data_ptr(), self.arena.a.data_ptr())
            self.assertEqual(grouped_scale.data_ptr(), self.arena.scale.data_ptr())
            grouped.fill_(1)
            grouped_scale.fill_(1)
            return None, None

        def gemm(inputs, weights, output, indices):
            self.assertEqual(output.data_ptr(), self.arena.down.data_ptr())
            output.fill_(2)

        def gather(down, ids, weights, indices, output):
            self.assertTrue(self.arena.active)
            output.copy_(down[:len(x)])

        with (
            patch.object(deepep_fp8, "get_offloader", return_value=NS(forbid_copy_engine_usage=True)),
            patch.object(deepep_fp8, "copy_list_to_gpu_no_ce"),
            patch.object(deepep_fp8, "_ep_scatter_with_optional_lightop", side_effect=scatter),
            patch.object(deepep_fp8, "_ep_gather_with_optional_lightop", side_effect=gather),
            patch("deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc", side_effect=gemm),
            patch("lightop.activation.fuse_silu_mul_quant", return_value=(x, scales)),
        ):
            result = deepep_w4a8.run_contiguous_moe_core(layer, dispatch).hidden_states
        self.assertFalse(self.arena.active)
        self.arena.down.zero_()
        torch.testing.assert_close(result, torch.full_like(result, 2))

    def test_masked_core_keeps_combine_input_independent(self):
        from hcu_sglang.layers.moe import deepep_w4a8

        num_local_experts = 56
        x = torch.ones((num_local_experts, 2, G.H), dtype=torch.int8, device=self.device)
        scales = torch.ones((*x.shape[:-1], 1), device=self.device)
        layer = NS(w13_weight=None, w13_weight_scale=torch.empty((num_local_experts, 2 * G.I, 1)),
                   w2_weight=None, w2_weight_scale=torch.empty((num_local_experts, G.H, 1)),
                   moe_runner_config=NS(swiglu_limit=None, activation="silu"), dispatcher=NS())
        calls = []

        def gemm(inputs, weights, output, mask, expected):
            calls.append((output.data_ptr(), self.arena.active))
            output.fill_(len(calls))

        with (
            patch("deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc", side_effect=gemm),
            patch("lightop.activation.fuse_silu_mul_quant_ep", return_value=(x, scales)),
            patch.object(D, "record_combine_input_ready_event") as record_ready,
        ):
            counts = torch.full((num_local_experts,), 2, device=self.device, dtype=torch.int32)
            dispatch = (x, scales, None, None, counts, 2)
            output = deepep_w4a8.run_masked_moe_core(layer, dispatch).hidden_states
            record_ready.assert_called_once_with(layer.dispatcher, dispatch)
        self.assertEqual(calls, [(self.arena.down.data_ptr(), True), (output.data_ptr(), False)])
        self.assertNotEqual(output.data_ptr(), self.arena.down.data_ptr())
        self.arena.down.zero_()
        torch.testing.assert_close(output, torch.full_like(output, 2))

    def test_cp_view_orders_consumers_and_rejects_overlapping_leases(self):
        from sglang.srt import layers
        from sglang.srt.distributed.device_communicators import pynccl_allocator
        from sglang.srt.layers import dp_attention

        cp = NS(ranks=list(range(8)))
        parallel = NS(attn_cp_size=8, moe_ep_size=8, tp_group=cp,
                      attn_cp_group=cp, moe_ep_group=cp)
        x = torch.empty((8, 3 * G.H), dtype=torch.bfloat16, device=self.device)
        producer, consumer = (torch.cuda.Stream(device=self.device) for _ in range(2))
        with (
            patch.object(G, "get_parallel", return_value=parallel),
            patch.object(layers.moe, "is_tbo_enabled", return_value=False),
            patch.object(dp_attention, "is_allocation_symmetric", return_value=False),
            patch.object(pynccl_allocator, "is_symmetric_memory_enabled", return_value=False),
        ):
            with torch.cuda.stream(producer), G.reusable_cp_workspace(x, 8) as first:
                self.assertEqual(first.shape, (64, 3 * G.H))
                first.fill_(7)
                with G.reusable_cp_workspace(x, 8) as concurrent:
                    self.assertIsNone(concurrent)
            with torch.cuda.stream(consumer), G.reusable_cp_workspace(x, 8) as second:
                self.assertEqual(second.data_ptr(), first.data_ptr())
                observed = second.clone()
            consumer.synchronize()
            torch.testing.assert_close(observed, torch.full_like(observed, 7))
            with patch.object(G, "is_capturing", return_value=True), G.reusable_cp_workspace(x, 8) as capture:
                self.assertIsNone(capture)


if __name__ == "__main__":
    unittest.main()
