from __future__ import annotations

import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace as S
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from sglang.srt.managers.scheduler_components import dp_attn as dp
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as target
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
from sglang.srt.model_executor.runner_backend import utils as backends
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.speculative import eagle_draft_cuda_graph_runner as draft
from sglang.srt.speculative import eagle_draft_extend_cuda_graph_runner as extend

from hcu_sglang import decode_graph_sync as sync
from hcu_sglang import deepep_graph as graph
from hcu_sglang import graph_batch
from hcu_sglang.layers.moe import deepep_current as moe


class Exchange:
    def __init__(self, count):
        self.rows = [None] * count
        self.rank = threading.local()
        self.barrier = threading.Barrier(count, timeout=10)
        self.widths = []

    def size(self):
        return len(self.rows)

    def exchange(self, out, row, group):
        assert group is self
        self.rows[self.rank.index] = row
        if self.rank.index == 0:
            self.widths.append(row.numel())
        self.barrier.wait()
        out.copy_(torch.cat(self.rows))
        self.barrier.wait()


def runner(cls, sizes, width):
    if cls in (draft, extend):
        stage = "Draft" if cls is draft else "DraftExtend"
        cls = getattr(cls, f"EAGLE{stage}CudaGraphRunner")
    r = object.__new__(cls)
    r.capture_bs = sizes
    r.captured_req_width = width
    r.max_bs = max(sizes)
    r.disable_padding = r.require_mlp_tp_gather = False
    r.require_mlp_sync = True
    r.ragged_verify_mode = r.is_encoder_decoder = r.enable_two_batch_overlap = False
    r.record_nolora_graph = False
    r._verify_logits_processor = r.attention_graph_variants = (
        r.attention_variant_sizes
    ) = None
    r.deepep_adapter = graph.DeepEPCudaGraphRunnerAdapter()
    r.model_runner = S(device="cuda")
    r.backend = backends.resolve_decode_backend(r)
    r.backend._graphs = {ShapeKey(n): Mock() for n in sizes}
    r.backend._outputs = dict.fromkeys(r.backend._graphs)
    r.backend._hcu_deepep_graphs = dict.fromkeys(r.backend._graphs)
    return r


class Rank:
    def __init__(self, eagle=True):
        self.target = runner(target.DecodeCudaGraphRunner, [2, 4], 6 if eagle else 1)
        self.draft = runner(draft, [4], 1)
        self.extend = runner(extend, [4], 6)
        self.worker = S(
            cuda_graph_runner=self.draft,
            cuda_graph_runner_for_draft_extend=self.extend,
            speculative_num_steps=5,
            topk=1,
            speculative_num_draft_tokens=6,
            seed_dsa_topk_from_draft_extend=False,
        )
        self.draft.eagle_worker = self.worker
        self.model = self.target.model_runner = S(
            decode_cuda_graph_runner=self.target,
            prefill_cuda_graph_runner=None,
            model=object(),
            model_config=object(),
            spec_algorithm=S(
                is_eagle=lambda: eagle,
                is_standalone=lambda: False,
                is_frozen_kv_mtp=lambda: False,
                is_dspark=lambda: False,
                is_ngram=lambda: False,
            ),
            decode_num_tokens_per_req=lambda: 6 if eagle else 1,
        )
        sync.after_init(
            None,
            S(
                dp_attn_adapter=S(model_runner=self.model),
                draft_worker=S(_draft_worker=self.worker),
            ),
        )
        self.resources = S(buffers={})
        self.graph_decisions = []
        self.clean_events = []
        self.communication_sequence = []
        self.seed = True
        self.override = None
        self.compatible = True
        self.verify_width = 0
        self.after_prefill = False

    def schedule(self, size):
        mode = size if isinstance(size, ForwardMode) else ForwardMode.DECODE
        self.size = size if size is not None and mode is ForwardMode.DECODE else 0

        def make(m):
            return S(
                forward_mode=m,
                batch_size=lambda: 1 if m == ForwardMode.EXTEND else self.size,
                extend_num_tokens=16,
                extend_logprob_start_lens=[15],
                extend_lens=[16],
                prefix_lens=[0],
                encoder_swa_reset=None,
                return_logprob=False,
                input_embeds=None,
                reqs=[],
                inner_idle_batch=None,
                replace_embeds=self.override,
                beam_tail=None,
                spec_info=S(
                    cuda_graph_compatible=self.compatible,
                    is_verify_input=lambda: bool(self.verify_width),
                    num_tokens_per_req=self.verify_width,
                ),
                dp_spec_prefill_coordination_applied=False,
                draft_global_num_tokens=None,
            )

        vote = dp.DPShutdownVote(False)
        drain = dp.DPDrainColumn(0)
        batch = dp.prepare_mlp_sync_batch_raw(
            None if size is None else make(mode),
            model_runner=self.model,
            get_idle_batch=lambda: make(ForwardMode.IDLE),
            disable_cuda_graph=False,
            require_mlp_tp_gather=self.target.require_mlp_tp_gather,
            draft_require_mlp_tp_gather=self.draft.require_mlp_tp_gather,
            disable_overlap_schedule=False,
            offload_tags={"cpu"},
            shutdown_vote=vote,
            drain_column=drain,
        )
        self.drain = drain.rows
        self.batch = batch.inner_idle_batch if mode is ForwardMode.PREBUILT else batch

    def forward(self, r):
        fb = object.__new__(ForwardBatch)
        fb.batch_size = self.size
        fb.seq_lens = torch.ones(self.size)
        fb.forward_mode = self.batch.forward_mode
        fb.spec_info = fb.sampling_info = fb.beam = fb.replace_embeds = None
        fb.lora_ids = None
        fb.tbo_split_seq_index = 1
        fb.init_mlp_sync_metadata(
            self.batch, "cpu", is_draft_worker=r is not self.target
        )
        fb.spec_info = S(
            num_tokens_per_req=r.captured_req_width,
            dsa_topk_indices=1 if self.seed else None,
        )
        decision = r.can_run_graph(fb)
        assert decision == r.can_run_graph(fb)
        self.graph_decisions.append(decision)
        return fb

    def run_dispatch(self):
        x = torch.empty(self.size, self.impl.hidden_size)
        ids = torch.empty(self.size, self.impl.comm_topk, dtype=torch.int64)
        weights = torch.empty_like(ids, dtype=torch.float32)
        impl = self.dispatcher._get_impl()
        impl._dispatch_core(x, ids, weights)
        impl.combine_a(x, ids, weights)

    def communicate(self, r, name, stop=False):
        self.forward(r)
        events = self.communication_sequence
        if self.graph_decisions[-1]:
            key = r._make_graph_key(sync._bucket(r, self.size))
            r.deepep_adapter.replay()
            if stop:
                r.backend._graphs[key].replay.side_effect = None
            else:
                r.backend._graphs[key].replay.side_effect = lambda: events.extend(
                    [(name, "dispatch"), (name, "combine")]
                )
            r.backend.replay(key, None)
        elif stop:
            self.impl._get_buffer()
        else:
            self.phase = name
            self.run_dispatch()

    def two_rounds(self, size, group):
        def clean(*args, **kwargs):
            self.clean_events.append((args, kwargs))
            self.communication_sequence.append("clean")

        def dispatch(*args, **kwargs):
            self.communication_sequence.append((self.phase, "dispatch"))
            return None, None, (0, 0), None, None

        def combine(**kwargs):
            self.communication_sequence.append((self.phase, "combine"))
            return kwargs["x"], None, None

        state = moe.DeepEPBuffer._state()
        state.buffer = S(
            low_latency_mode=True,
            clean_low_latency_buffer=clean,
            low_latency_dispatch=dispatch,
            low_latency_combine=combine,
        )
        state.group = group
        state.deepep_mode = moe.DeepEPMode.AUTO
        state.hidden_size = 64
        state.num_experts = 16
        state.num_topk = 2
        state.num_max_dispatch_tokens_per_rank = 32
        state.dispatch_mode = moe.DeepEPDispatchMode.LOW_LATENCY
        self.impl = object.__new__(moe._DeepEPDispatcherImplLowLatency)
        self.impl.__dict__.update(
            group=group,
            hidden_size=64,
            params_bytes=2,
            deepep_mode=moe.DeepEPMode.AUTO,
            num_max_dispatch_tokens_per_rank=32,
            comm_experts=16,
            comm_topk=2,
            handle=None,
            use_fp8=False,
            use_nvfp4=False,
            return_recv_hook=False,
            quant_config={"hcu_w4a8_int8_dispatch": True},
            runner_backend=None,
            overlap_args=None,
            meta_overlap_args=None,
            device_module=Mock(),
            _combine_input_ready_event_pending=False,
        )
        self.dispatcher = object.__new__(moe.DeepEPDispatcher)
        self.dispatcher.deepep_mode = moe.DeepEPMode.AUTO
        self.dispatcher._low_latency_dispatcher = self.impl
        self.phase = "capture"
        for r in (self.draft, self.target, self.extend):
            r.deepep_adapter.capture(r is self.extend)

            for key in r.backend._graphs:
                self.size = key.size
                graph.around_capture(
                    lambda backend, k, run: run(), r.backend, key, self.run_dispatch
                )
                assert (
                    r.backend._hcu_deepep_graphs[key].mode == moe.DeepEPMode.LOW_LATENCY
                )
        self.communication_sequence.clear()
        if self.after_prefill:
            moe.DeepEPBuffer.transition_dispatch_state(moe.DeepEPMode.NORMAL)
        self.schedule(size)
        self.communicate(self.draft, "draft")
        self.communicate(self.target, "verify")
        self.communicate(self.extend, "extend")
        self.schedule(size)
        self.communicate(self.draft, "draft", stop=True)


class DecodeGraphSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        for module in (sync, graph):
            stack.enter_context(patch.object(module, "is_hcu", return_value=True))
        HookRegistry.reset()
        sync.register_hooks()
        if not hasattr(full.FullCudaGraphBackend.capture_one, "__wrapped__"):
            graph.register_hooks()
        HookRegistry.apply_hooks()
        assert set(HookRegistry._hooks) == HookRegistry._patched

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.parallel = S(num_dp_ranks=2, attn_tp_size=1, attn_cp_size=1)
        self.spec = S(speculative_use_rejection_sampling=False)
        self.disagg = S(disaggregation_mode="null")
        stack.enter_context(patch.object(sync, "get_disagg", return_value=self.disagg))
        config = S(
            graph=S(cuda_graph_config=None), features=S(enable_memory_saver=False)
        )
        stack.enter_context(patch.object(backends, "get_exec", return_value=config))
        stack.enter_context(
            patch.object(backends, "current_platform", S(is_out_of_tree=lambda: False))
        )
        stack.enter_context(
            patch.object(
                backends,
                "FullCudaGraphBackend",
                side_effect=lambda *a, **kw: object.__new__(full.FullCudaGraphBackend),
            )
        )
        for name in ("_is_hcu", "use_groupgemm", "_DEEPEP_LL_DISPATCH_USES_QUANT_TYPE"):
            stack.enter_context(patch.object(moe, name, True))
        stack.enter_context(patch.object(moe, "_is_npu", False))
        stack.enter_context(
            patch.object(moe, "get_is_extend_in_batch", return_value=False)
        )
        stack.enter_context(
            patch.object(moe, "_DEEPEP_LL_CLEAN_ACCEPTS_NUM_TOPK", True)
        )
        stack.enter_context(
            patch.object(moe, "_hcu_deepgemm_is_selected", return_value=False)
        )
        stack.enter_context(patch.object(moe, "_deepep_precompile_tp_barrier"))
        for module in (sync, dp):
            stack.enter_context(
                patch.object(module, "get_parallel", return_value=self.parallel)
            )
        for module in (sync, draft):
            stack.enter_context(
                patch.object(module, "get_spec", return_value=self.spec)
            )
        stack.enter_context(
            patch.object(
                sync, "get_moe_a2a_backend", return_value=S(is_deepep=lambda: True)
            )
        )
        stack.enter_context(
            patch.object(
                graph.dist,
                "get_process_group_ranks",
                side_effect=lambda g: list(range(g.size())),
            )
        )
        stack.enter_context(
            patch.object(target, "megakernel_can_run_graph", return_value=True)
        )
        stack.enter_context(patch.object(full, "has_replay_hooks", return_value=False))
        stack.enter_context(patch.object(full, "graph_pool_replay_scope", nullcontext))
        for name in (
            "world_dp_gather_enabled",
            "check_cuda_graph_backend",
            "_local_prefill_cuda_graph_vote",
            "_local_attention_pairs",
        ):
            stack.enter_context(patch.object(dp, name, return_value=False))
        stack.enter_context(patch.object(dp, "SchedulerRecvSkipper"))
        stack.enter_context(patch.object(dp, "_ENABLE_METRICS_DP_ATTENTION", False))
        tbo = stack.enter_context(
            patch.object(dp, "TboDPAttentionPreparer")
        ).return_value
        tbo.prepare_all_gather.return_value = False, ForwardMode.DECODE.value
        tbo.compute_output.return_value = None, None

    def run_ranks(self, ranks, sizes, action):
        group = Exchange(len(ranks))
        self.parallel.attn_cp_size = len(ranks) // len(sizes)
        self.parallel.tp_group = S(
            cpu_group=group, active_ranks_cpu=torch.ones(len(ranks))
        )

        def execute(index):
            group.rank.index = index
            rank = ranks[index]
            size = sizes[index // self.parallel.attn_cp_size]
            action(rank, size, group)

        with (
            patch.object(dp, "exchange_sync_rows", group.exchange),
            patch.object(
                moe,
                "get_resources",
                side_effect=lambda: ranks[group.rank.index].resources,
            ),
            ThreadPoolExecutor(max_workers=len(ranks)) as pool,
        ):
            list(pool.map(execute, range(len(ranks))))
        return group.widths

    def test_two_rounds_before_next_draft_dispatch(self):
        for sizes, expected in [
            ((2, 5), False),
            ((5, 2), False),
            ((5, 5), False),
            ((2, 3), True),
            ((4, 4), True),
            ((None, 5), False),
        ]:
            with self.subTest(sizes=sizes):
                dp0, dp1 = Rank(), Rank()
                widths = self.run_ranks([dp0, dp1], sizes, Rank.two_rounds)
                self.assertEqual(dp0.graph_decisions, dp1.graph_decisions)
                self.assertEqual(dp0.graph_decisions, [expected] * 4)
                self.assertEqual(dp0.clean_events, dp1.clean_events)
                self.assertEqual(dp0.clean_events, [])
                self.assertEqual(dp0.communication_sequence, dp1.communication_sequence)
                self.assertEqual(
                    dp0.communication_sequence,
                    [
                        (phase, op)
                        for phase in ("draft", "verify", "extend")
                        for op in ("dispatch", "combine")
                    ],
                )
                self.assertEqual(len(widths), 2)

    def test_two_rounds_from_normal_mode(self):
        for sizes in ((2, 5), (2, 3)):
            dp0, dp1 = Rank(), Rank()
            dp0.after_prefill = dp1.after_prefill = True
            self.run_ranks([dp0, dp1], sizes, Rank.two_rounds)
            self.assertEqual(dp0.graph_decisions, dp1.graph_decisions)
            self.assertEqual(dp0.clean_events, dp1.clean_events)
            self.assertEqual(dp0.clean_events, [((32, 64, 16), {"num_topk": 2})])
            self.assertEqual(dp0.communication_sequence, dp1.communication_sequence)
            self.assertEqual(
                dp0.communication_sequence[:2], ["clean", ("draft", "dispatch")]
            )

    def decisions(self, ranks, sizes, stages=("draft", "target", "extend")):
        def run(rank, size, group):
            rank.schedule(size)
            for name in stages:
                rank.forward(getattr(rank, name))

        widths = self.run_ranks(ranks, sizes, run)
        for rank in ranks[1:]:
            self.assertEqual(ranks[0].graph_decisions, rank.graph_decisions)
        return widths

    def test_non_representative_rank_key_and_communication_veto(self):
        for phase, expected in (
            ("target", [False] * 3),
            ("extend", [False] * 3),
            ("draft", [False, True, True]),
        ):
            ranks = [Rank() for _ in range(8)]
            getattr(ranks[-1], phase).backend._graphs.clear()
            self.decisions(ranks, (2, 3))
            self.assertEqual(ranks[0].graph_decisions, expected)
            self.assertEqual(ranks[0].drain, [0, 0])
        ranks = [Rank(), Rank()]
        ranks[1].extend.backend._hcu_deepep_graphs[ShapeKey(4)] = S(
            signature=19, buffer=None
        )
        self.decisions(ranks, (2, 3))
        self.assertEqual(ranks[0].graph_decisions, [False] * 3)

    def test_idle_prebuilt_and_local_counts(self):
        for idle in (None, ForwardMode.IDLE, ForwardMode.PREBUILT):
            for other in (2, 5):
                ranks = [Rank(), Rank()]
                self.decisions(ranks, (idle, other))
                self.assertEqual(ranks[0].graph_decisions, [other == 2] * 3)
                self.assertEqual(ranks[0].batch.global_num_tokens, [0])
                self.assertEqual(ranks[1].batch.draft_global_num_tokens, [other])

    def test_full_prefill_idle_eager_veto_before_local_counts(self):
        self.disagg.disaggregation_mode = "prefill"
        for backend, idle_eager, other, expected in (
            (dp.Backend.FULL, True, None, False),
            (dp.Backend.FULL, True, ForwardMode.EXTEND, True),
            (dp.Backend.FULL, False, None, True),
            (dp.Backend.BREAKABLE, True, None, True),
        ):
            with (
                self.subTest(backend=backend, idle_eager=idle_eager, other=other),
                patch.object(
                    dp,
                    "check_cuda_graph_backend",
                    side_effect=lambda phase, kind: (
                        phase == dp.Phase.PREFILL and kind == backend
                    ),
                ),
                patch.object(dp, "_local_prefill_cuda_graph_vote", return_value=True),
                patch.object(
                    dp.envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER,
                    "get",
                    return_value=idle_eager,
                ),
            ):
                ranks = [Rank(), Rank()]
                widths = self.run_ranks(
                    ranks, (ForwardMode.EXTEND, other), lambda r, n, g: r.schedule(n)
                )
                self.assertEqual(len(widths), 1)
                self.assertEqual(ranks[0].batch.global_num_tokens, [16])
                self.assertEqual(
                    ranks[1].batch.global_num_tokens, [0 if other is None else 16]
                )
                for rank in ranks:
                    self.assertEqual(rank.batch.can_run_dp_prefill_cuda_graph, expected)

    def test_eager_draft_extend_keeps_target_and_draft_graphs(self):
        for sizes in ((2, 3), (None, 2)):
            ranks = [Rank(), Rank()]
            for rank in ranks:
                rank.worker.cuda_graph_runner_for_draft_extend = None
            widths = self.decisions(ranks, sizes, ("draft", "target"))
            self.assertEqual(ranks[0].graph_decisions, [True, True])
            self.assertEqual(len(widths), 1)
            ranks[1].worker.cuda_graph_runner_for_draft_extend = ranks[1].extend
            self.decisions(ranks, sizes, ("draft", "target"))
            self.assertEqual(ranks[0].graph_decisions[-2:], [False, False])

    def test_main_only_sparse_exact_and_gathered(self):
        for gather, sizes, expected in (
            (False, (3, 4), False),
            (True, (3, 4), True),
            (True, (None, 4), True),
            (False, (None, 4), False),
            (True, (2, 5), False),
        ):
            ranks = [Rank(False), Rank(False)]
            for rank in ranks:
                rank.target.disable_padding = True
                rank.target.require_mlp_tp_gather = gather
            self.decisions(ranks, sizes, ("target",))
            self.assertEqual(ranks[0].graph_decisions, [expected])

    def test_seed_variant_width_and_runtime_veto(self):
        ranks = [Rank(), Rank()]
        for rank in ranks:
            rank.worker.seed_dsa_topk_from_draft_extend = True
            rank.target.record_nolora_graph = True
            rank.target.backend._graphs[ShapeKey(4, "nolora")] = Mock()
            rank.target.backend._hcu_deepep_graphs[ShapeKey(4, "nolora")] = None
        ranks[1].seed = False
        widths = self.decisions(ranks, (2, 3))
        self.assertEqual(ranks[0].graph_decisions, [False, False, True])
        self.assertEqual(len(widths), 3)
        for attr in ("captured_req_width", "capture_bs"):
            ranks = [Rank(), Rank()]
            setattr(ranks[1].extend, attr, 7 if attr == "captured_req_width" else [])
            self.decisions(ranks, (2, 3))
            self.assertEqual(ranks[0].graph_decisions, [False] * 3)

    def test_replacement_input_compatibility_and_recapture(self):
        ranks = [Rank(), Rank()]
        ranks[1].worker.cuda_graph_runner_for_draft_extend = None
        self.decisions(ranks, (2, 3))
        ranks[1].worker.cuda_graph_runner_for_draft_extend = ranks[1].extend
        ranks[1].compatible = False
        self.decisions(ranks, (2, 3))
        ranks[1].compatible = True
        self.decisions(ranks, (2, 3))
        ranks[0].override = object()
        self.decisions(ranks, (2, 3))
        self.assertEqual(
            ranks[0].graph_decisions,
            [False] * 3 + [False, True, True] + [True] * 3 + [False] * 3,
        )

    def test_sparse_buckets_from_different_request_pools(self):
        execution = S(
            graph=S(
                cuda_graph_config=S(decode=S(bs=[2, 7, 10])), torch_compile_max_bs=0
            ),
            overlap=S(enable_two_batch_overlap=False),
        )
        ranks = [Rank(False), Rank(False)]
        with (
            patch.object(graph_batch.N, "get_exec", return_value=execution),
            patch.object(
                graph_batch.N,
                "get_flags",
                return_value=S(capture=S(enable_torch_compile=False)),
            ),
            patch.object(
                graph_batch.N, "get_cuda_graph_batch_size_alignment", return_value=1
            ),
            patch.object(graph_batch.DllmConfig, "from_server_args", return_value=None),
        ):
            for rank, pool in zip(ranks, [3, 9]):
                rank.model.server_args = S()
                rank.model.req_to_token_pool = S(size=pool)
                sizes, _ = graph_batch.get_batch_sizes_to_capture(rank.model)
                rank.target = rank.model.decode_cuda_graph_runner = runner(
                    target.DecodeCudaGraphRunner, sizes, 1
                )
                rank.target.model_runner = rank.model
        self.assertEqual([r.target.capture_bs for r in ranks], [[2, 3], [2, 7, 9]])
        for sizes in [(3, 8), (4, 8), (2, 7)]:
            self.decisions(ranks, sizes, ("target",))
        self.assertEqual(ranks[0].graph_decisions, [True, False, True])

    def test_multi_step_uses_the_container_bucket_for_every_step(self):
        for gather in (False, True):
            for rotates in (False, True):
                ranks = [Rank(), Rank()]
                for rank in ranks:
                    rank.worker.draft_extend_attn_backend_list = [object(), object()]
                    rank.extend.require_mlp_tp_gather = gather
                    extra = runner(extend, [2, 4], 6)
                    rank.worker.cuda_graph_runner_for_draft_extend = S(
                        runners=[rank.extend, extra],
                        rotates_in_graph=rotates,
                        capture_bs=[4],
                        max_bs=4,
                        disable_padding=False,
                        require_mlp_tp_gather=gather,
                        captured_req_width=6,
                    )
                del (
                    ranks[0]
                    .worker.cuda_graph_runner_for_draft_extend.runners[1]
                    .backend._graphs[ShapeKey(4)]
                )
                widths = self.decisions(ranks, (2, 3), ("target", "extend"))
                self.assertEqual(ranks[0].graph_decisions, [rotates, rotates])
                self.assertEqual(len(widths), 1)

    def test_partial_attention_variants_and_repeated_planning(self):
        ranks = [Rank(False), Rank(False)]
        for rank in ranks:
            rank.target.attention_graph_variants = S(select=lambda _: "sparse")
            rank.target.attention_variant_sizes = {4}
        key = ShapeKey(4, attention_variant="sparse")
        for available in (False, True):
            if available:
                ranks[1].target.backend._graphs[key] = Mock()
                ranks[1].target.backend._hcu_deepep_graphs[key] = None
            widths = self.decisions(ranks, (2, 3), ("target", "target"))
            self.assertEqual(len(widths), 2)
        self.assertEqual(ranks[0].graph_decisions, [False, False, True, True])

    def test_verify_width_and_frozen_worker(self):
        ranks = [Rank(), Rank()]
        ranks[1].verify_width = 2
        self.decisions(ranks, (2, 3))
        self.assertEqual(ranks[0].graph_decisions, [False] * 3)
        for rank in ranks:
            rank.verify_width = 0
            rank.model.spec_algorithm.is_frozen_kv_mtp = lambda: True
            del rank.draft.eagle_worker
            del rank.worker.cuda_graph_runner_for_draft_extend
        self.decisions(ranks, (2, 3), ("target",))
        ranks[1].draft.backend._graphs.clear()
        self.decisions(ranks, (2, 3), ("target",))
        self.assertEqual(ranks[0].graph_decisions[-2:], [True, False])

    def test_missing_and_stale_records_block_replay(self):
        for record in (None, S(signature=0, buffer=object())):
            ranks = [Rank(), Rank()]
            records = ranks[0].target.backend._hcu_deepep_graphs
            if record is None:
                del records[ShapeKey(2)]
            else:
                records[ShapeKey(2)] = record
            self.decisions(ranks, (2, 3))
            self.assertEqual(ranks[0].graph_decisions, [False] * 3)

    def test_draft_vote_without_local_mlp_and_target_only_pipeline(self):
        ranks = [Rank(), Rank()]
        for rank in ranks:
            rank.draft.require_mlp_sync = False
        ranks[1].draft.backend._graphs.clear()
        self.decisions(ranks, (2, 3))
        self.assertEqual(ranks[0].graph_decisions, [False, True, True])
        for rank in ranks:
            rank.model._hcu_spec_worker._draft_worker = None
            rank.extend.backend._graphs.clear()
        self.decisions(ranks, (2, 3), ("target",))
        self.assertTrue(ranks[0].graph_decisions[-1])

    def test_dspark_moe_idle_and_active_use_same_admission(self):
        ranks = [Rank(), Rank()]
        for rank in ranks:
            rank.model.spec_algorithm.is_dspark = lambda: True
            rank.model._hcu_spec_worker = S(
                _draft_is_moe=True,
                draft_model_runner=S(
                    decode_cuda_graph_runner=rank.target,
                    decode_num_tokens_per_req=lambda: 6,
                ),
            )
            rank.target = rank.model.decode_cuda_graph_runner = runner(
                target.DecodeCudaGraphRunner, [4], 6
            )
            rank.target.model_runner = rank.model
        draft = ranks[1].model._hcu_spec_worker.draft_model_runner
        draft.decode_cuda_graph_runner.backend._graphs.clear()
        self.decisions(ranks, (None, 3), ("target",))
        self.assertFalse(ranks[0].graph_decisions[-1])
        for rank in ranks:
            fb = S()
            sync.after_dspark_metadata(None, S(_dp_moe_sync=True), fb, rank.batch)
            self.assertIs(fb._hcu_graph_sync, rank.batch._hcu_graph_sync)

    def test_dspark_prefill_skips_decode_draft_on_idle(self):
        self.disagg.disaggregation_mode = "prefill"
        ranks = [Rank(), Rank()]
        for rank in ranks:
            rank.model.spec_algorithm.is_dspark = lambda: True
            rank.model._hcu_spec_worker = S(_draft_is_moe=True)
        widths = self.run_ranks(
            ranks, (None, ForwardMode.EXTEND), lambda r, n, g: r.schedule(n)
        )
        self.assertEqual(len(widths), 1)
        self.assertTrue(ranks[0].batch.forward_mode.is_idle())
        self.assertFalse(ranks[0].batch.can_run_decode_cuda_graph)

    def test_dspark_eager_runner_must_match_across_ranks(self):
        self.disagg.disaggregation_mode = "decode"
        ranks = [Rank(), Rank()]
        for rank in ranks:
            rank.model.spec_algorithm.is_dspark = lambda: True
            rank.model._hcu_spec_worker = S(
                _draft_is_moe=True,
                draft_model_runner=S(
                    decode_cuda_graph_runner=S(can_run_graph=lambda batch: False),
                    decode_num_tokens_per_req=lambda: 6,
                ),
            )
        widths = self.decisions(ranks, (None, 3), ("target",))
        self.assertEqual(len(widths), 1)
        self.assertTrue(ranks[0].graph_decisions[-1])
        draft_model = ranks[1].model._hcu_spec_worker.draft_model_runner
        draft_model.decode_cuda_graph_runner = ranks[1].target
        self.decisions(ranks, (None, 3), ("target",))
        self.assertFalse(ranks[0].graph_decisions[-1])

    def test_resolving_a_new_backend_does_not_wrap_twice(self):
        r = Rank().draft
        original = r._hcu_local_can_run_graph
        r.model_runner = S(device="cuda")
        r.backend = backends.resolve_decode_backend(r)
        self.assertTrue(r.deepep_adapter._backend_managed)
        self.assertIs(original, r._hcu_local_can_run_graph)
        self.parallel.num_dp_ranks = 1
        self.assertFalse(hasattr(Rank().target, "_hcu_local_can_run_graph"))

    def test_skip_override_only_for_shared_groups(self):
        with patch.object(
            dp.envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER, "get", return_value=True
        ):
            self.assertFalse(dp.should_skip_scheduler_all_gather(2))
            self.assertTrue(dp.should_skip_scheduler_all_gather(1))


if __name__ == "__main__":
    unittest.main()
