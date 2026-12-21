# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests. Set SGLANG_SOURCE_ROOT to the unpacked 1.0.0 package root."""

from __future__ import annotations

import ast
import enum
import importlib
import os
import struct
import sys
import unittest
from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from http import HTTPStatus
from pathlib import Path
from types import FunctionType
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

from hcu_sglang.disagg import admission, pp_nextn
from hcu_sglang.disagg import kv_storage as kv
from hcu_sglang.disagg import storage_queues as q


@dataclass(frozen=True, kw_only=True)
class Region:
    ptrs: tuple
    lens: tuple
    item_lens: tuple
    layer_ids: tuple = ()
    dim_per_tensor: tuple = ()
    conv_shard_groups: tuple = ()
    slice_outer_counts: tuple = ()
    kv_layout: str | None = None


class Poll:
    Failed, Bootstrapping, WaitingForInput, Transferring, Success = range(5)


class State(str, enum.Enum):
    MAMBA = "mamba"
    DSA = "dsa"
    DSA_TAIL = "dsa_tail"
    SWA = "swa"


@dataclass(frozen=True)
class Entries:
    owner_view: object
    regions: dict
    wire_entries: tuple
    views: dict


class DSA:
    use_scaled_index_k_cache = False
    index_kpool = 1
    index_bytes_per_token = 256
    index_key_bytes_per_token = 128
    layer_router = NS(wrapped_view=lambda: None, sub_pool=lambda kind: None)
    kpool_use_compress = False

    def __init__(self, start, layers, owned=None):
        self.start_layer = start
        self.layer_num = layers
        self.layer_shard_enabled = owned is not None
        self.ids = list(range(start, start + layers)) if owned is None else owned

    def _is_layer_owned(self, layer):
        return layer in self.ids

    def get_index_k_cache_transfer_abi(self):
        return "bf16-page"

    def get_contiguous_buf_infos(self):
        return self.ids.copy(), [4096] * len(self.ids), [512] * len(self.ids)

    def get_state_buf_infos(self):
        return (
            [100 + i for i in self.ids],
            [2048] * len(self.ids),
            [256] * len(self.ids),
        )

    def get_kv_layer_ids(self):
        return self.ids

    get_state_layer_ids = get_kv_layer_ids

    def get_compress_tail_buf_infos(self):
        if not self.kpool_use_compress:
            return [], [], []
        n = 2 * self.layer_num
        return list(range(200, 200 + n)), [64] * n, [8] * n


def hybrid(inner):
    return NS(
        layer_router=NS(wrapped_view=lambda: inner, sub_pool=lambda kind: None),
        full_attention_layer_id_mapping={5: 0, 8: 1, 11: 2},
        full_kv_pool=inner,
        use_dsa=True,
        get_kv_layer_ids=lambda: [5, 8, 11],
        get_contiguous_buf_infos=inner.get_contiguous_buf_infos,
        get_state_buf_infos=lambda: ([12, 13], [128, 128], [16, 16]),
        get_state_dim_per_tensor=lambda: [4, 4],
        get_state_slice_outer_counts=lambda: [2, 1],
        get_state_conv_shard_groups=lambda: [None, None],
        get_state_layer_ids=lambda: [6, 6],
    )


def make_modules():
    other = type("OtherPool", (), {})
    utils = NS(KVPoll=Poll, _is_fake_transfer=lambda req: False)
    prefill = NS(KVPoll=Poll, maybe_release_metadata_buffer=Mock())
    return {
        "msgspec.structs": NS(replace=replace),
        "sglang.srt.disaggregation": NS(utils=utils, prefill=prefill),
        "sglang.srt.disaggregation.utils": utils,
        "sglang.srt.disaggregation.prefill": prefill,
        "sglang.srt.disaggregation.base.conn": NS(StateType=State, KVPoll=Poll),
        "sglang.srt.mem_cache.kv.decl": NS(Region=Region),
        "sglang.srt.mem_cache.kv.plan": NS(WireEntry=NS),
        "sglang.srt.mem_cache.kv.alloc.id_space": NS(IdSpaceKind=NS(SLIDING_WINDOW=1)),
        "sglang.srt.mem_cache.memory_pool": NS(
            DSATokenToKVPool=DSA,
            MiniMaxSparseKVPool=other,
            MHATokenToKVPool=other,
            MHATokenToKVPoolMXFP8=other,
        ),
        "sglang.srt.mem_cache.minimax_m3_nvfp4_pool": NS(MiniMaxM3Nvfp4KVPool=other),
        "sglang.srt.mem_cache.qsa_kv_pool": NS(QSATokenToKVPool=other),
        "sglang.srt.mem_cache.deepseek_v4_memory_pool": NS(
            DeepSeekV4TokenToKVPool=other
        ),
        "sglang.srt.hardware_backend.npu.memory_pool_npu": NS(
            NPUMLATokenToKVPool=other,
            NPUMHATokenToKVPool=other,
        ),
        "hcu_sglang.utils.detection": NS(
            is_hcu=lambda: True, sglang_has_kv_storage=lambda: True
        ),
    }


def request(rid="r", room=3):
    return NS(
        rid=rid,
        bootstrap_room=room,
        owner_list=None,
        origin_input_ids=list(range(10)),
        kv=Mock(kv_allocated_len=0, holds_kv=False, holds_mamba=False),
        lock=None,
        metadata_buffer_index=-1,
        pending_bootstrap=True,
        disagg_kv_sender=Mock(),
        finished_reason=None,
        return_logprob=False,
        return_sampling_mask=False,
        time_stats=Mock(),
        output_ids=[],
    )


def scheduler():
    return NS(
        attn_tp_cpu_group=None,
        attn_cp_cpu_group=None,
        processed_tokens_counter=12,
        handle_bootstrap_failure=Mock(),
        enable_hisparse=False,
        enable_lora=False,
        running_batch=NS(reqs=[]),
        enable_decode_hicache=False,
        kv_checksum_computer=None,
        enable_priority_scheduling=False,
        output_streamer=Mock(),
        request_retirer=Mock(),
    )


class StorageHooks(unittest.TestCase):
    def setUp(self):
        self.mods = make_modules()
        modules = patch.dict(sys.modules, self.mods)
        modules.start()
        self.addCleanup(modules.stop)

    def test_optional_admission_condition_still_votes(self):
        queue = NS(gloo_group=object())
        with patch.object(admission, "all_reduce_cpu_flags", return_value=[1]) as reduce:
            self.assertTrue(admission.vote(queue, None))
            reduce.assert_called_once_with([0], (queue.gloo_group,), maximum=True)

    def test_resolution_and_queue_bindings(self):
        radix = importlib.import_module("hcu_sglang.disagg.glm53_decode_radix")
        for mode in ("prefill", "decode", "null"):
            args = NS(disaggregation_mode=mode)
            previous = Mock(return_value="resolved")
            self.assertEqual(
                radix.resolve_pd_disaggregation(args, previous), "resolved"
            )
            previous.assert_called_once_with(args)
        registry = Mock()
        sys.modules["sglang.srt.plugins.hook_registry"] = NS(
            HookRegistry=registry, HookType=Mock()
        )
        importlib.import_module("hcu_sglang.disagg.integration").register_hooks()
        targets = {
            call.args[0].rsplit(".", 1)[-1]: call.args[1]
            for call in registry.register.call_args_list
        }
        for hook in (
            admission.move_preallocated,
            q.move_transferred,
            q.move_transferred_with_outcomes,
            q.move_bootstrapped,
            q.finalize_bootstrap,
            q.alloc_for_decode_prealloc,
            kv.setup_state_kv_args,
            kv.build_kv_layer_ids,
        ):
            self.assertIs(targets[hook.__name__], hook)
        self.assertTrue(
            {"pop_preallocated", "pop_transferred", "pop_bootstrapped"}.isdisjoint(
                targets
            )
        )

    def test_hybrid_index_and_compressed_tail_ownership(self):
        inner, draft = DSA(0, 3, [1, 2]), DSA(17, 1)
        inner.kpool_use_compress = True
        target = hybrid(inner)
        region = kv.after_owner_region(
            Region(ptrs=(1, 2), lens=(2, 2), item_lens=(1, 1)), target
        )
        self.assertEqual(region.layer_ids, (8, 11))
        entries = kv.after_static_entries(
            Entries(inner, {}, (), {}),
            target,
            draft_token_to_kv_pool=draft,
            total_kv_layers=16,
            state_pool=None,
        )
        self.assertEqual(entries.regions["state0"].layer_ids, (8, 11, 16))
        self.assertEqual(entries.regions["state0"].ptrs, (101, 102, 117))
        self.assertEqual(entries.regions["state1"].layer_ids, (8, 11, 8, 11))
        self.assertEqual(entries.regions["state1"].ptrs, (201, 202, 204, 205))
        draft.get_index_k_cache_transfer_abi = lambda: "int8-page"
        with self.assertRaisesRegex(ValueError, "layouts differ"):
            kv.after_static_entries(
                entries,
                target,
                draft_token_to_kv_pool=draft,
                total_kv_layers=16,
                state_pool=None,
            )

    def test_prealloc_rolls_back_only_fresh_resources(self):
        req, storage = request(), Mock()
        queue = NS(
            scheduler=scheduler(),
            gloo_group=None,
            tree_cache=Mock(),
            _storage=lambda: storage,
        )
        req.lock = "matched"

        def allocate(queue, req, *args):
            req.kv.holds_kv = req.kv.holds_mamba = True
            q.alloc_for_decode_prealloc(
                lambda *a, **k: [4, 5],
                storage,
                NS(page_size=2),
                req=req,
                fill_len=6,
                delta_len=2,
                prefix_len=2,
                total_prefix_len=4,
                prefix_indices=[7, 8],
                uses_swa_tail=True,
                window_tails={"swa": 4},
                tree_cache=queue.tree_cache,
            )
            return [4, 5]

        with (
            patch.object(q, "all_reduce_cpu_flags", side_effect=[[2, -2, 4, -4], [0]]),
            self.assertRaises(q.PreallocError),
        ):
            q.pre_alloc(allocate, queue, req, [7, 8], 2, 4)
        req.kv.commit_prealloc.assert_called_once_with(0)
        storage.free_tokens.assert_called_once_with([4, 5])
        storage.tree_sub_pool.assert_called_once_with("MAMBA")
        storage.release_state.assert_called_once_with(
            storage.tree_sub_pool.return_value, req
        )
        storage.release_row.assert_called_once_with(req)
        queue.tree_cache.unlock.assert_called_once_with("matched")
        self.assertIsNone(req.lock)
        req.kv.commit_prealloc.assert_called_once_with(0)

    def test_metadata_gate_and_reservation_rollback(self):
        req = request()
        polls = [Poll.Success]
        q.metadata_gate(
            Mock(),
            polls,
            [NS(req=req, metadata_buffer_index=2)],
            NS(bootstrap_room={(2, 0): NS(item=lambda: 77)}),
        )
        self.assertEqual(polls, [Poll.Failed])

        def reserve(req):
            req.metadata_buffer_index = 5
            return True

        queue = NS(
            scheduler=scheduler(),
            ensure_metadata_buffer=reserve,
            req_to_metadata_buffer_idx_allocator="slots",
        )
        with patch.object(q, "all_reduce_cpu_flags", return_value=[0]):
            self.assertFalse(q._reserve(queue, req))
        self.mods[
            "sglang.srt.disaggregation.prefill"
        ].maybe_release_metadata_buffer.assert_called_once_with(req, "slots")

    def test_order_and_missing_requests(self):
        a, b, c = request("a"), request("b"), request("c")
        dist = NS(ReduceOp=NS(MAX=1), all_reduce=Mock())

        def gather(out, local, group):
            out[:] = [[("b", 3), ("a", 3)], local]

        dist.all_gather_object = gather
        sys.modules["torch"] = NS(
            distributed=dist,
            int64=int,
            tensor=lambda *a, **k: NS(tolist=lambda: [3, -2, 5, -4]),
        )
        sys.modules["torch.distributed"] = dist
        self.assertEqual(
            q.consensus_align_queue_items([a, c, b], [NS(size=lambda: 2)]), [b, a]
        )

    def test_pp_cp_and_vp(self):
        batch, proxy = NS(positions=[1, 2]), object()
        self.assertEqual(
            pp_nextn.prepare_cp_inputs(None, batch, pp_proxy_tensors=proxy),
            (None, [1, 2], {"pp_proxy_tensors": proxy}),
        )
        with self.assertRaises(ValueError):
            pp_nextn.prepare_cp_inputs(None, batch)
        from hcu_sglang.speculative_vp import config

        view = NS(
            device="cuda",
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            attn_dp_size=4,
            enable_dp_lm_head=True,
            tp_size=4,
            attn_cp_size=1,
            pp_size=2,
            dcp_size=1,
        )
        with patch.dict(os.environ, {config.VP_SIZE_ENV: "4"}):
            with self.assertRaisesRegex(ValueError, "PP=1"):
                config.validate(view)
            view.pp_size, view.dcp_size = 1, 2
            with self.assertRaisesRegex(ValueError, "DCP=1"):
                config.validate(view)


def source(name):
    return Path(os.environ["SGLANG_SOURCE_ROOT"]) / "sglang" / "srt" / (name + ".py")


def functions(name, targets, **scope):
    path = source(name)
    module = ast.parse(path.read_text())
    body = []
    for target in targets.split():
        nodes = module.body
        for part in target.split("."):
            node = next(n for n in nodes if getattr(n, "name", None) == part)
            nodes = node.body
        node.decorator_list = []
        body.append(node)
    FunctionType(compile(ast.Module(body, []), str(path), "exec"), scope)()
    return NS(**scope)


def standalone(name):
    path = source(name)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(os.getenv("SGLANG_SOURCE_ROOT"), "requires unpacked SGLang 1.0.0")
class Release100(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.torch = importlib.import_module("torch")
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            cls.torch = None

    def setUp(self):
        self.mods = make_modules()
        modules = patch.dict(sys.modules, self.mods)
        modules.start()
        self.addCleanup(modules.stop)
        self.lists = standalone("managers/scheduler_components/request_list")
        self.utils = functions(
            "disaggregation/utils",
            "build_kv_layer_ids remap_draft_layer_ids _draft_entry_layer_ids "
            "build_transfer_entry_pairs setup_state_kv_args _wire_state_type append_state_component state_wire "
            "compute_mamba_state_slice_blocks compute_mamba_state_slice_byte_blocks "
            "should_send_replicated_state _apply_metadata_gate",
            deque=deque,
            Enum=enum.Enum,
            is_mla_backend=lambda owner: isinstance(owner, DSA),
            _nixl_kv_packable=lambda *a: False,
            KVPoll=Poll,
            _is_fake_transfer=lambda req: False,
        )
        self.mods["sglang.srt.disaggregation.utils"].__dict__.update(vars(self.utils))

    def bind_pd_hooks(self):
        registry = standalone("plugins/hook_registry")
        sys.modules["sglang.srt.plugins.hook_registry"] = registry
        kv.register_hooks()

        def bind(target, native):
            for kind, hook, _ in registry.HookRegistry._hooks["sglang.srt." + target]:
                native = registry._wrap_fn(native, hook, kind)
            return native

        return bind

    def test_actual_storage_and_wire(self):
        static = functions(
            "mem_cache/static_kv_storage",
            "_static_owner_region _static_state_entries StaticKVStorage.entry_wire_key "
            "StaticKVStorage.entry_sub_pool",
            _StaticStateEntries=Entries,
            WireEntry=NS,
            Region=Region,
            is_npu=lambda: False,
        )
        for target, expected in (
            (DSA(6, 4, [7, 9]), [7, 9]),
            (DSA(6, 4, []), []),
            (hybrid(DSA(0, 3, [1, 2])), [8, 11]),
        ):
            draft = DSA(26, 1)
            opts = {
                "draft_token_to_kv_pool": draft,
                "total_kv_layers": 16,
                "state_pool": None,
            }
            owner = kv.after_owner_region(static._static_owner_region(target), target)
            states = kv.after_static_entries(
                static._static_state_entries(target, **opts), target, **opts
            )
            storage = NS(
                owner="kv",
                view=lambda name, states=states: states.owner_view,
                regions=lambda name, *, part=None, owner=owner, states=states: (
                    owner if name == "kv" else states.regions[name]
                ),
                wire_entries=lambda states=states: states.wire_entries,
                entry_sub_pool=partial(static.entry_sub_pool, None),
                entry_wire_key=partial(static.entry_wire_key, None),
            )
            ids = kv.build_kv_layer_ids(
                self.utils.build_kv_layer_ids,
                token_to_kv_pool=target,
                draft_token_to_kv_pool=draft,
                num_draft_entries=1,
                num_hidden_layers=16,
                storage=storage,
            )
            self.assertEqual(ids, expected + [16])
            pairs = self.utils.build_transfer_entry_pairs(
                ids, list(range(17)), len(ids), 17
            )
            self.assertEqual(pairs, list(enumerate(ids)))
            for unified in (False, True):
                if unified:
                    storage.entry_sub_pool = lambda e: e.sub_pool
                    storage.entry_wire_key = lambda e: "wire/" + e.sub_pool
                args = NS()
                kv.setup_state_kv_args(
                    self.utils.setup_state_kv_args,
                    args,
                    storage,
                    draft,
                    16,
                    window_tails={"state0": 4096},
                )
                self.assertEqual(args.state_layer_ids[-1], expected + [16])
                self.assertEqual(args.state_types[-1], State.DSA)
                self.assertEqual(args.state_data_ptrs[-1][-1], 126)
                self.assertEqual(args.dsa_index_k_token_bytes, (256, 0))
                self.assertEqual(args.state_sub_pools[0], "state0" if unified else None)
                self.assertEqual(
                    args.state_wire_keys[0], "wire/state0" if unified else None
                )
                self.assertEqual(args.state_window_tails[0], 4096 if unified else None)
                self.assertEqual(
                    self.utils.state_wire(args)[0][1:],
                    ["wire/state0", 4096] if unified else [None],
                )
                if hasattr(target, "full_kv_pool"):
                    self.assertTrue(args.is_hybrid_mla_backend)
                    self.assertEqual(args.state_types[0], State.MAMBA)
                    self.assertEqual(args.state_layer_ids[0], [6, 6])
                    self.assertEqual(args.state_slice_outer_counts[0], [2, 1])

    def test_mooncake_kda_bytes_and_rank_filter(self):
        manager = NS(
            kv_args=NS(
                hcu_glm_dsa=True,
                engine_rank=1,
                state_types=[State.MAMBA, State.DSA],
                state_layer_ids=[[6, 6], [8]],
                state_data_ptrs=[[100, 300], [800]],
                state_item_lens=[[16, 16], [256]],
                state_dim_per_tensor=[[4, 4], []],
                state_slice_outer_counts=[[2, 1], []],
            ),
            pp_size=2,
            state_tp_size=2,
            _hcu_glm_cp_state=True,
            attn_cp_rank=1,
            _hcu_glm_layer_split=False,
            _transfer_data=Mock(return_value=0),
        )
        peer = NS(
            dst_tp_rank=0,
            dst_attn_tp_size=1,
            requires_dcp_relayout=False,
            dst_state_layer_ids=[[2, 6, 2, 6], [5, 8]],
            dst_state_data_ptrs=[[0, 500, 0, 700], [400, 600]],
            dst_state_item_lens=[[32] * 4, [256] * 2],
            dst_state_dim_per_tensor=[[8] * 4, []],
        )
        ok = Mock(return_value=(True, None))
        self.assertEqual(kv.validate_peer(ok, manager, peer), (True, None))
        sender = Mock()
        kv.send_extra(sender, manager, None, [[1], [7]], "executor", peer)
        self.assertEqual(sender.call_args.args[2], [[1], None])
        manager._hcu_glm_layer_split = True
        kv.send_extra(sender, manager, None, [[1], [7]], "executor", peer)
        self.assertEqual(sender.call_args.args[2], [[1], [7]])
        moon = functions(
            "disaggregation/mooncake/conn",
            "MooncakeKVManager._send_mamba_state_slice",
            logger=Mock(),
            build_transfer_entry_pairs=self.utils.build_transfer_entry_pairs,
            compute_mamba_state_slice_byte_blocks=self.utils.compute_mamba_state_slice_byte_blocks,
        )
        moon._send_mamba_state_slice(
            manager,
            NS(mooncake_session_id="peer"),
            [1],
            [100, 300],
            [16, 16],
            [4, 4],
            peer.dst_state_data_ptrs[0],
            [2],
            [32] * 4,
            [8] * 4,
            0,
            1,
            [None, None],
            [2, 1],
            [6, 6],
            [2, 6, 2, 6],
        )
        manager._transfer_data.assert_called_once_with(
            "peer", [(116, 572, 8), (124, 588, 8), (316, 780, 16)]
        )
        peer.dst_state_dim_per_tensor = []
        self.assertFalse(kv.validate_peer(ok, manager, peer)[0])
        del peer.dst_state_dim_per_tensor
        self.assertFalse(kv.validate_peer(ok, manager, peer)[0])

    def test_decode_window_delta_and_hisparse(self):
        torch = NS(int64=int, tensor=lambda v, **kwargs: v)
        native = functions(
            "disaggregation/decode",
            "alloc_for_decode_prealloc alloc_for_decode_prealloc_hisparse _evicted_by_caller",
            torch=torch,
            async_h2d=torch.tensor,
        )
        storage, req = Mock(), request()
        alloc = Mock(
            page_size=4,
            device="cpu",
            spec=["page_size", "device", "alloc_logical_only"],
        )
        prefix = Mock()
        prefix.__getitem__ = Mock(return_value=NS(to=lambda **kw: [77]))
        opts = {
            "req": req,
            "fill_len": 14,
            "delta_len": 6,
            "prefix_len": 4,
            "total_prefix_len": 8,
            "prefix_indices": prefix,
            "uses_swa_tail": True,
            "window_tails": {"short": 6, "long": 10},
            "tree_cache": "tree",
        }
        q.alloc_for_decode_prealloc(
            native.alloc_for_decode_prealloc, storage, alloc, **opts
        )
        call = storage.take_extend.call_args.kwargs
        self.assertEqual(
            (call["last_loc"], call["prefix_lens_cpu"], call["num_tokens"]),
            ([77], [8], 6),
        )
        self.assertEqual(
            (call["tree_cache"], call["window_tails"]), ("tree", opts["window_tails"])
        )
        self.assertTrue(call["receive"])
        self.assertEqual(
            [c.args for c in req.kv.set_evicted_seqlen.call_args_list],
            [("short", 8), ("long", 4)],
        )
        alloc.page_size = 1
        storage.take_tokens.return_value = None
        self.assertIsNone(
            q.alloc_for_decode_prealloc(
                native.alloc_for_decode_prealloc, storage, alloc, **opts
            )
        )
        req.kv.allocate_prealloc.assert_called_with(0)
        native.alloc_for_decode_prealloc_hisparse(
            alloc, req=req, fill_len=14, uses_swa_tail=False, swa_tail_len=0
        )
        self.assertEqual(
            alloc.alloc_logical_only.call_args.kwargs["extend_num_tokens"], 14
        )

    def test_bind_and_run_admission(self):
        self._run_admission(False)

    def test_streaming_session_extension_failure_releases_original_row(self):
        self._run_admission(True)

    def test_streaming_session_extension_peer_failure(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                self._run_admission(True, rank=rank)

    def _run_admission(self, failure, *, rank=None):
        storage = Mock()
        storage.acquire.return_value = [4]
        delta = list(range(64, 128)) if rank == 1 else None
        storage.take_tokens.return_value = delta
        registry = standalone("plugins/hook_registry")
        sys.modules["sglang.srt.plugins.hook_registry"] = registry
        q.register_hooks()
        mapping = {
            "disaggregation.decode": {},
            "disaggregation.prefill": {},
            "disaggregation.utils": {},
            "managers.scheduler_pp_mixin": {},
            "mem_cache.unified_radix_cache": {},
        }
        for path in registry.HookRegistry._hooks:
            name = path.removeprefix("sglang.srt.")
            module = next(key for key in mapping if name.startswith(key + "."))
            mapping[module][name[len(module) + 1 :]] = path
        for module, targets in mapping.items():
            native = functions(
                module.replace(".", "/"),
                " ".join(targets),
                move=self.lists.move,
                FINISH_ABORT=RuntimeError,
                pre_alloc_fill_len=lambda r: len(r.origin_input_ids),
                kv_storage_of=lambda *a: storage,
                _evicted_by_caller=None,
                ensure_mamba_capacity=lambda *a: True,
                get_disagg=lambda: NS(
                    disaggregation_decode_enable_radix_cache=failure,
                    disaggregation_decode_host_receive_threshold=1,
                ),
            )
            if module != "disaggregation.decode":
                continue
            for method in (
                "move_preallocated",
                "move_resumed",
                "allocate_host_staged",
                "_pre_alloc_host",
            ):
                admission._with_votes(getattr(native, method))
            decode = native
            target = targets["DecodePreallocQueue.move_preallocated"]
            cls = type("Queue", (), {"move_preallocated": native.move_preallocated})
            with patch.object(registry.pkgutil, "resolve_name", return_value=cls):
                registry.HookRegistry._apply_target(
                    target, registry.HookRegistry._hooks[target]
                )
            self.assertIsNot(cls.move_preallocated, native.move_preallocated)
        with self.subTest(failure=failure):
            entry = NS(
                req=request(),
                waiting_for_input=True,
                is_rebootstrap=False,
                kv_receiver=Mock(),
            )

            def wrapped(kind):
                return self.lists.IndexedReqList(kind, req_of=lambda dr: dr.req)

            queue = cls()
            queue.__dict__.update(
                queue=wrapped(self.lists.ListKind.PD_PREALLOC),
                pp_size=1,
                scheduler=scheduler(),
                gloo_group=None,
                _resolve_pending_reqs=Mock(),
                _update_handshake_waiters=Mock(),
                _uses_swa_tail_prealloc=lambda: False,
                _uses_swa_reservation=lambda: False,
                _allocatable_token_budgets=lambda **kw: 40,
                _hicache_pending_restore_tokens=lambda: 0,
                req_to_metadata_buffer_idx_allocator=NS(available_size=lambda: 2),
                req_to_token_pool=NS(available_size=lambda: 1),
                token_to_kv_pool_allocator=NS(state=None),
                tree_cache=Mock(),
                _required_alloc_tokens=lambda **kw: 10,
                _required_admission_tokens=lambda *a: 12,
                _pending_state_slots=lambda req: 0,
                _prealloc_demand=Mock(),
                _prealloc_reservation_fits=Mock(return_value=True),
                _pre_alloc=Mock(return_value=[1]),
                draft_kv_ring=None,
                _defer_publish=False,
                _publish_destination=Mock(),
                note_destinations_queued=Mock(),
            )
            queue.scheduler.enable_lora = None
            self.mods["sglang.srt.disaggregation.utils"].prepare_abort = Mock()
            if failure:
                req = entry.req
                req.origin_input_ids = list(range(128))
                req.session = NS(session_id="reuse", streaming=True)
                req.finished_len = None
                serving = NS(strip_thinking_cache=False)
                methods = functions(
                    "managers/schedule_batch",
                    "ReqKvInfo.commit_prealloc ReqKvInfo.allocate_prealloc "
                    "ReqKvInfo.mark_kv_released Req.owned_kv_len",
                    get_serving=lambda: serving,
                )
                req.kv = NS(
                    holds_kv=True,
                    is_kv_released=False,
                    req_pool_idx=4,
                    kv_committed_len=64,
                    kv_allocated_len=64,
                    cache_protected_len=0,
                    window_evicted_seqlens={},
                )
                for name in (
                    "commit_prealloc",
                    "allocate_prealloc",
                    "mark_kv_released",
                ):
                    setattr(req.kv, name, partial(getattr(methods, name), req.kv))
                req.owned_kv_len = partial(methods.owned_kv_len, req)
                queue._storage = lambda: storage
                queue._required_alloc_tokens = lambda fill_len, prefix_len: (
                    fill_len - prefix_len
                )
                queue.token_to_kv_pool_allocator.page_size = 1
                queue.req_to_token_pool.write = Mock()
                queue._match_prefix_and_lock = lambda r: NS(
                    prefix_indices=list(range(64)),
                    l1_prefix_len=64,
                    decode_prefix_len=64,
                )
                queue._window_tails = lambda n: {}
                queue._budgets_count_from_zero = lambda: False
                queue._radix_full_available = lambda: 128
                queue._radix_full_evictable = queue._radix_full_protected = lambda: 0
                queue._pre_alloc = partial(q.pre_alloc, decode._pre_alloc, queue)
                queue._alloc_for_decode_prealloc = partial(
                    q.alloc_for_decode_prealloc,
                    decode.alloc_for_decode_prealloc,
                    storage,
                )
                queue.tree_cache.logical_page_size = 1
                queue.tree_cache.claim_kv_row.return_value = False
                release = functions(
                    "mem_cache/common",
                    "release_kv_cache _release_overallocated_kv_indices",
                    kv_storage_of=lambda *a: storage,
                    get_spec=lambda: NS(speculative_algorithm=None),
                    get_serving=lambda: serving,
                )

                def retire(r, *, checkpoint):
                    storage.release_row.assert_not_called()
                    self.assertEqual(r.kv.kv_allocated_len, 64)
                    self.assertEqual(r.kv.kv_committed_len, 64)
                    release.release_kv_cache(r, queue.tree_cache, checkpoint=checkpoint)

                queue.scheduler.request_retirer.release.side_effect = retire
            self.lists.move([entry], queue.queue)
            dst = wrapped(self.lists.ListKind.PD_RECEIVING)
            if rank is None:
                good, bad = queue.move_preallocated(dst)
            else:
                with patch.object(
                    q, "all_reduce_cpu_flags", side_effect=[[1], [64, -64, 64, -64], [0]]
                ) as vote:
                    good, bad = queue.move_preallocated(dst)
                self.assertEqual(vote.call_args.args[0], [rank])
            if failure:
                self.assertEqual(bad, [entry])
                storage.take_tokens.assert_called_once_with(
                    64, make_room=None, receive=True
                )
                if rank == 1:
                    queue.req_to_token_pool.write.assert_called_with(
                        (4, slice(64, 128)), delta
                    )
                    storage.free_tokens.assert_called_once_with(delta)
                else:
                    storage.free_tokens.assert_not_called()
                queue.tree_cache.free_kv_row.assert_called_once_with(req.kv, [(0, 64)])
                storage.release_row.assert_called_once_with(req)
                self.assertEqual(req.kv.kv_committed_len, 64)
                self.assertEqual(req.kv.kv_allocated_len, 0)
                queue._publish_destination.assert_not_called()
                queue.scheduler.request_retirer.release.assert_called_once_with(
                    entry.req, checkpoint=False
                )
            else:
                self.assertEqual(good, [entry])
                self.assertIs(entry.req.owner_list, dst)
                queue._publish_destination.assert_called_once()

    def test_commit_and_deferred_failure(self):
        native = functions(
            "disaggregation/decode",
            "DecodeTransferQueue.move_transferred DecodeTransferQueue.move_transferred_with_outcomes "
            "DecodeTransferQueue._commit_transfer_to_req",
            move=self.lists.move,
            KVPoll=Poll,
            HiCacheRestoreResult=NS(FAILED=1),
            all_reduce_flags=lambda **kw: kw["flags"],
            HTTPStatus=HTTPStatus,
            torch=NS(distributed=NS(ReduceOp=NS(MAX=1))),
            logger=Mock(),
            _is_fake_transfer=lambda req: False,
            kv_storage_of=Mock(),
            end_network_transfer=Mock(),
            prepare_abort=Mock(),
            FINISH_ABORT=RuntimeError,
        )
        s = scheduler()
        s.batch_result_processor = Mock()
        queue = NS(
            queue=self.lists.IndexedReqList(
                self.lists.ListKind.PD_RECEIVING, req_of=lambda e: e.req
            ),
            gloo_group=None,
            scheduler=s,
            enable_staging=False,
            tree_cache=Mock(),
            _poll_with_metadata_gate=lambda: [Poll.Success, Poll.Failed],
            _is_host_destination=lambda dr: False,
            _unregister_staging_room=Mock(),
            metadata_buffers=Mock(),
            req_to_metadata_buffer_idx_allocator=Mock(),
            spec_algorithm=NS(is_none=lambda: False),
            _abort_failed_transfer=Mock(),
            _clean_hicache_prefetch_resources=Mock(),
            tp_rank=0,
            enable_deferred_kv_release=True,
            _record_transfer_failure=Mock(),
            _defer_release=Mock(),
            publish_pending_metadata=Mock(),
            _commit_hicache_local_restore_to_req=Mock(),
        )
        queue._commit_transfer_to_req = partial(native._commit_transfer_to_req, queue)
        queue.move_transferred_with_outcomes = partial(
            q.move_transferred_with_outcomes,
            native.move_transferred_with_outcomes,
            queue,
        )

        def scalar(n):
            return NS(item=lambda: n)

        queue.metadata_buffers.get_buf.return_value = (
            [scalar(98)],
            [scalar(i) for i in range(7)],
            *([None] * 7),
            "p",
            "k",
            "hidden",
            None,
            [scalar(3)],
        )
        queue.metadata_buffers.get_customized_info.return_value = None
        good, bad = (
            NS(
                req=request(str(i), i),
                metadata_buffer_index=i,
                kv_receiver=Mock(),
                is_rebootstrap=False,
                hicache_restore_status=0,
                awaiting_publish=False,
                pending_metadata=None,
            )
            for i in (3, 4)
        )
        self.lists.move([good, bad], queue.queue)
        dst = self.lists.IndexedReqList(self.lists.ListKind.WAITING)
        self.assertEqual(
            q.move_transferred(native.move_transferred, queue, dst), [good.req]
        )
        self.assertIs(good.req.owner_list, dst)
        self.assertEqual(
            s.batch_result_processor.commit_handoff_token.call_args.args, (good.req, 98)
        )
        self.assertEqual(
            (good.req.output_topk_index, good.req.hidden_states_tensor), ("k", "hidden")
        )
        queue._defer_release.assert_called_once_with(bad)
        queue.metadata_buffers.clear_slot.assert_called_once_with(3)
        queue.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)

    def test_pp_bootstrap_prepares_before_commit(self):
        native = functions(
            "disaggregation/prefill",
            "PrefillBootstrapQueue.finalize_bootstrap PrefillBootstrapQueue.ensure_metadata_buffer",
        )
        utils = self.mods["sglang.srt.disaggregation.utils"]
        utils._poll_with_failure_injection_pp = lambda senders: (
            [Poll.WaitingForInput] * len(senders)
        )
        frames = deque()
        utils.pp_sync_polls = lambda f, group, rank, *a: (
            frames.popleft() if rank else (frames.append(f) or f)
        )
        self.mods["sglang.srt.disaggregation.prefill"].move = self.lists.move

        class Store(dict):
            def collect(self, key):
                return [store.get(key) for store in stores]

        stores = [Store(), Store()]
        for failed in (False, True):
            stages = []
            for rank in range(2):
                req = request()
                req.disagg_kv_sender.pop_decode_prefix_len.return_value = 2
                if rank and failed:
                    req.disagg_kv_sender.init.side_effect = ValueError("sender failed")
                sched = scheduler()
                sched.pp_group = "pp"
                manager = NS(
                    request_status=stores[rank],
                    req_to_decode_prefix_len={3: 2},
                    is_dummy_cp_rank=False,
                )
                queue = NS(
                    queue=self.lists.IndexedReqList(self.lists.ListKind.PD_BOOTSTRAP),
                    pp_rank=rank,
                    pp_size=2,
                    pp_poll_send_window=None,
                    scheduler=sched,
                    kv_manager=manager,
                    _num_pages_to_send=lambda r, n: 2,
                    req_to_metadata_buffer_idx_allocator=NS(
                        available_size=lambda: 1, alloc=lambda: 4
                    ),
                )
                self.lists.move([req], queue.queue)
                queue.ensure_metadata_buffer = partial(
                    native.ensure_metadata_buffer, queue
                )
                queue.finalize_bootstrap = partial(
                    q.finalize_bootstrap, native.finalize_bootstrap, queue
                )
                dst = self.lists.IndexedReqList(self.lists.ListKind.WAITING)
                with patch.object(q.logger, "exception"):
                    self.assertEqual(q.move_bootstrapped(None, queue, dst), [])
                self.assertTrue(req.pending_bootstrap)
                stages.append((queue, req, dst))
            for queue, req, dst in stages:
                ready = q.move_bootstrapped(None, queue, dst)
                self.assertEqual(ready, [] if failed else [req])
                req.disagg_kv_sender.init.assert_called_once_with(2, 4)
                if failed:
                    queue.scheduler.handle_bootstrap_failure.assert_called_once_with(
                        req
                    )
                else:
                    self.assertFalse(req.pending_bootstrap)
                    self.assertIs(req.owner_list, dst)
            self.assertFalse(any(stores))

    def test_legacy_entry_points_accept_v1_without_changing_v0522(self):
        local = Path(__file__).resolve().parents[1] / "hcu_sglang" / "disagg"
        decode = functions(
            str(local / "decode"),
            "alloc_for_decode_prealloc",
            _NATIVE=functions(
                "disaggregation/decode", "alloc_for_decode_prealloc _evicted_by_caller"
            ),
        )
        utils = functions(
            str(local / "utils"),
            "build_kv_layer_ids append_state_component",
            _NATIVE=self.utils,
        )
        pool = DSA(2, 2)
        args = {
            "token_to_kv_pool": pool,
            "draft_token_to_kv_pool": None,
            "num_draft_entries": 0,
            "num_hidden_layers": 7,
        }
        self.assertEqual(utils.build_kv_layer_ids(**args), [2, 3])
        storage = NS(
            owner="kv",
            regions=lambda name: NS(layer_ids=(3,)),
            take_tokens=Mock(return_value=[6]),
        )
        self.assertEqual(utils.build_kv_layer_ids(**args, storage=storage), [3])
        fields = (
            "types",
            "data_ptrs",
            "data_lens",
            "item_lens",
            "dim_per_tensor",
            "conv_shard_groups",
            "slice_outer_counts",
            "layer_ids",
        )
        wire = NS(**{"state_" + f: [] for f in fields}, state_data_formats=[])
        utils.append_state_component(wire, "k", [1], [2], [3], data_format="nhwc")
        self.assertEqual(wire.state_data_formats, ["nhwc"])
        wire.state_sub_pools, wire.state_wire_keys = [], []
        utils.append_state_component(
            wire, "k", [1], [2], [3], None, None, None, None, "index", "dsa"
        )
        self.assertEqual(
            (wire.state_sub_pools, wire.state_wire_keys), (["index"], ["dsa"])
        )
        allocator = NS(page_size=1, alloc=lambda n: [8] * n)
        opts = {
            "req": request(),
            "fill_len": 1,
            "delta_len": 1,
            "prefix_len": 0,
            "total_prefix_len": 0,
            "prefix_indices": None,
            "uses_swa_tail": False,
        }
        self.assertEqual(
            decode.alloc_for_decode_prealloc(allocator, swa_tail_len=0, **opts), [8]
        )
        self.assertEqual(
            decode.alloc_for_decode_prealloc(
                storage, allocator, window_tails={}, **opts
            ),
            [6],
        )

    def test_hisparse_host_failure_frees_logical_allocation(self):
        req = request()
        storage = Mock()

        def acquire(reqs):
            req.kv.req_pool_idx = 1
            req.kv.holds_kv = True
            return [1]

        storage.acquire = acquire
        native = functions(
            "disaggregation/decode",
            "DecodePreallocQueue._pre_alloc alloc_for_decode_prealloc_hisparse",
            kv_storage_of=lambda *args: storage,
            pre_alloc_fill_len=lambda req: 10,
            is_swa_req_ring=lambda alloc: False,
            get_disagg=lambda: NS(disaggregation_decode_enable_radix_cache=False),
            torch=NS(int64=int, tensor=lambda v, **kw: v),
            async_h2d=lambda v, **kw: v,
        )
        registry = standalone("plugins/hook_registry")
        native._pre_alloc.__globals__["alloc_for_decode_prealloc_hisparse"] = (
            registry._wrap_fn(
                native.alloc_for_decode_prealloc_hisparse,
                q.after_hisparse_alloc,
                registry.HookType.AFTER,
            )
        )
        s = scheduler()
        s.enable_hisparse = True
        s.hisparse_coordinator = Mock()
        s.hisparse_coordinator.mem_pool_host.alloc_paged_token_slots.return_value = None
        alloc = NS(device="cpu", page_size=1, alloc_logical_only=lambda **kw: [8] * 10)
        queue = NS(
            scheduler=s,
            gloo_group=None,
            _storage=lambda: storage,
            tree_cache=Mock(),
            token_to_kv_pool_allocator=alloc,
            req_to_token_pool=Mock(),
            _required_alloc_tokens=lambda **kw: 10,
            _uses_swa_tail_prealloc=lambda: False,
            _window_tails=lambda n: {},
            _budgets_count_from_zero=lambda: False,
        )
        with (
            patch.object(q.logger, "exception"),
            self.assertRaises(q.PreallocError) as error,
        ):
            q.pre_alloc(native._pre_alloc, queue, req)
        self.assertIn("No decode destination", str(error.exception.__cause__))
        s.hisparse_coordinator.release_request.assert_called_once_with(req)
        storage.free_tokens.assert_called_once_with([8] * 10)
        storage.release_row.assert_called_once_with(req)

    def test_streaming_session_retry_after_peer_prealloc_failure(self):
        bind = self.bind_pd_hooks()
        session = functions(
            "session/streaming_session",
            "_is_streaming StreamingSession.take StreamingSession.borrowed_slot "
            "StreamingSession._lock_to_slot",
            SessionSlot=lambda **kw: NS(virtual_node=object(), **kw),
        )
        session.slots = {}
        session.borrowed_slot = partial(session.borrowed_slot, session)
        session._lock_to_slot = partial(session._lock_to_slot, session)
        session.take = partial(session.take, session)
        cache = NS(session=session, unlock=Mock())
        handoff = functions(
            "mem_cache/unified_radix_cache", "UnifiedRadixCache.maybe_hand_to_session"
        ).maybe_hand_to_session
        cache.maybe_hand_to_session = partial(
            bind(
                "mem_cache.unified_radix_cache.UnifiedRadixCache.maybe_hand_to_session",
                handoff,
            ),
            cache,
        )
        storage = Mock()

        def acquire(reqs):
            reqs[0].kv.holds_kv = True
            reqs[0].kv.req_pool_idx = 4
            return [4]

        storage.acquire = acquire
        native = functions(
            "disaggregation/decode",
            "DecodePreallocQueue._pre_alloc",
            kv_storage_of=lambda *a: storage,
            pre_alloc_fill_len=lambda req: 10,
            get_disagg=lambda: NS(disaggregation_decode_enable_radix_cache=False),
        )
        allocate = bind(
            "disaggregation.decode.DecodePreallocQueue._pre_alloc", native._pre_alloc
        )
        queue = NS(
            scheduler=scheduler(),
            gloo_group=None,
            _storage=lambda: storage,
            tree_cache=cache,
            token_to_kv_pool_allocator=NS(page_size=1),
            req_to_token_pool=Mock(),
            _required_alloc_tokens=lambda **kw: 10,
            _uses_swa_tail_prealloc=lambda: False,
            _window_tails=lambda n: {},
            _budgets_count_from_zero=lambda: False,
            _alloc_for_decode_prealloc=lambda *a, **kw: list(range(10)),
        )
        for success in (False, True):
            req = request()
            req.session = NS(session_id="retry", streaming=True)
            req.last_node = node = object()
            req.lock = lock = object()
            req.kv.kv_committed_len = 10

            def vote(flags, *args, **kwargs):
                if len(flags) == 4:
                    return flags
                self.assertEqual(flags, [1])
                self.assertEqual(session.slots, {})
                self.assertIs(req.lock, lock)
                return [int(success)]

            with patch.object(q, "all_reduce_cpu_flags", vote):
                if not success:
                    with self.assertRaises(q.PreallocError):
                        allocate(queue, req)
                    storage.release_row.assert_called_once_with(req)
                    cache.unlock.assert_called_once_with(lock)
                    self.assertIsNone(req.lock)
                    self.assertIs(req.last_node, node)
                    self.assertFalse(session.slots)
                else:
                    self.assertEqual(allocate(queue, req), list(range(10)))
                    self.assertIs(session.slots["retry"].kv, req.kv)
                    self.assertIs(session.slots["retry"].lock, lock)
                    self.assertIsNone(req.lock)
                    self.assertEqual(cache.unlock.call_count, 1)

    def test_mooncake_aux_uses_receiver_stride_for_seedless_prefill(self):
        bind = self.bind_pd_hooks()
        cfg = NS(
            disaggregation_transfer_backend="mooncake",
            disaggregation_enable_kv_checksum=False,
        )
        sys.modules["sglang.srt.runtime_context"] = NS(get_disagg=lambda: cfg)
        common = functions(
            "disaggregation/common/conn",
            "CommonKVManager.validate_aux_buffers",
            MetadataBuffers=NS(CUSTOMIZED_INFO_SLOTS=slice(6, 8)),
            get_disagg=lambda: cfg,
        )
        native = functions(
            "disaggregation/mooncake/conn",
            "MooncakeKVManager.build_receiver_registration_message "
            "KVArgsRegisterInfo.from_zmq MooncakeKVManager.send_aux",
            struct=struct,
            pack_int_lists=lambda *a: b"",
            unpack_int_lists=lambda *a: [],
            StagingRegisterInfo=NS(from_zmq_fields=Mock()),
            envs=NS(SGLANG_MOONCAKE_SEND_AUX_TCP=NS(get=lambda: False)),
        )
        init = bind(
            "disaggregation.common.conn.CommonKVManager.__init__", lambda manager: None
        )

        def manager(base, width):
            obj = NS(
                exchange_aux_item_lens=False,
                customized_info_enabled=False,
                kv_args=NS(
                    aux_data_ptrs=[base, base + 100000],
                    aux_item_lens=[width, 64],
                    kv_data_ptrs=[],
                    kv_item_lens=[],
                    kv_layer_ids=[],
                    engine_rank=0,
                    state_data_ptrs=[],
                    state_item_lens=[],
                    state_layer_ids=[],
                    draft_rows_dcp_collapsed=False,
                ),
                get_session_id=lambda: "peer",
                local_ip="localhost",
                rank_port=12,
                attn_tp_size=1,
                dcp_size=1,
                dcp_rank=0,
                enable_staging=False,
                enable_custom_mem_pool=False,
                _transfer_data=Mock(return_value=0),
            )
            init(obj)
            return obj

        sender, receiver = manager(1000, 64), manager(2000, 8192)
        msg = native.build_receiver_registration_message(receiver)
        peer = native.from_zmq(NS, msg)
        self.assertEqual(peer.dst_aux_item_lens, [8192, 64])
        common.validate_aux_buffers(sender, peer.dst_aux_ptrs, peer.dst_aux_item_lens)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            common.validate_aux_buffers(sender, peer.dst_aux_ptrs, None)
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            common.validate_aux_buffers(receiver, peer.dst_aux_ptrs, [64, 64])
        native.send_aux(
            sender,
            NS(dst_aux_index=3, mooncake_session_id="peer"),
            2,
            peer.dst_aux_ptrs,
            peer.dst_aux_item_lens,
        )
        sender._transfer_data.assert_called_once_with(
            "peer", [(1000 + 2 * 64, 2000 + 3 * 8192, 64), (101128, 102192, 64)]
        )

    def test_seedless_mtp_resets_only_missing_draft_history(self):
        torch = self.torch
        if torch is None:
            self.skipTest("requires torch")
        bind = self.bind_pd_hooks()
        spec = NS(
            speculative_algorithm="EAGLE",
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            speculative_num_draft_tokens=6,
            enable_multi_layer_eagle=False,
            speculative_use_rejection_sampling=True,
        )
        sys.modules["sglang.srt.runtime_context"] = NS(get_spec=lambda: spec)
        native = functions(
            "disaggregation/decode",
            "SchedulerDisaggregationDecodeMixin._verify_kv_checksums",
        )
        verify = bind(
            "disaggregation.decode.SchedulerDisaggregationDecodeMixin._verify_kv_checksums",
            native._verify_kv_checksums,
        )
        eagle = functions(
            "speculative/eagle_disaggregation",
            "build_eagle_disagg_draft_input pd_first_draft_proposal _requires_dsa_seed_for_cuda_graph",
            torch=torch,
            get_spec=lambda: spec,
            get_dsa_seed_metadata_dim=lambda cfg: 2,
            async_h2d_stack=lambda rows, device: torch.stack(rows).to(device),
            EagleDraftInput=NS,
            CaptureHiddenMode=NS(LAST="last"),
        )
        for scaled in (False, True):
            pool = DSA(26, 1)
            pool.page_size = page = 64
            pool.kv_buffer = [torch.full((7 * page, 1, 4), float("nan"))]
            index = (
                torch.full((7, page * 132), 255, dtype=torch.uint8)
                if scaled
                else torch.full((7, page, 1, 128), 255, dtype=torch.bfloat16)
            )
            pool.index_k_buffer = None if scaled else [index]
            pool.index_k_with_scale_buffer = [index] if scaled else None
            pool.use_scaled_index_k_cache = scaled
            pool.kpool_use_compress = True
            tails = [torch.ones(2, 4, 2) for _ in range(2)]
            pool.get_compress_tail_buffers = lambda layer: tails
            pool.rows_are_dcp_collapsed = False
            s = scheduler()
            s.disagg_decode_prealloc_queue = NS(
                draft_token_to_kv_pool=hybrid(pool),
                kv_manager=NS(kv_args=NS(hcu_glm_dsa=True)),
            )
            cold, warm = request(), request()
            for row, req in enumerate((warm, cold)):
                req.kv.req_pool_idx = row
                req.prefix_len = req.kv.cache_protected_len = page
                req.kv.kv_committed_len = 2 * page + 1
                req.output_ids = [7]
                req.output_topk_p = torch.zeros(16)
                req.output_topk_index = torch.zeros(16, dtype=torch.int64)
                req.hidden_states_tensor = torch.ones(4096, dtype=torch.bfloat16)
                req.output_dsa_topk_indices = None
            warm.output_topk_p[0] = 0.5
            warm.output_topk_index[0] = 9
            warm.output_dsa_topk_indices = torch.tensor([1, 2])
            pages = torch.arange(7 * page, dtype=torch.int32).view(7, page)
            table = pages[[[1, 2, 3], [1, 5, 4]], :].flatten(1)
            batch = NS(
                reqs=[warm, cold],
                device="cpu",
                enable_overlap=False,
                req_to_token_pool=NS(req_to_token=table),
                model_config=NS(hf_config=NS(), vocab_size=16),
            )
            verify(s, batch)
            info = eagle.build_eagle_disagg_draft_input(
                batch, torch.tensor([7, 7]), None
            )
            self.assertEqual(info.topk_index.tolist(), [[9], [7]])
            self.assertEqual(info.topk_p.tolist(), [[0.5], [1.0]])
            self.assertEqual(info.draft_probs[1, 7].item(), 1)
            self.assertFalse(info.cuda_graph_compatible)
            self.assertIsNone(info.dsa_topk_indices)
            self.assertTrue(info.hidden_states[0].eq(1).all())
            self.assertTrue(info.hidden_states[1].eq(0).all())
            self.assertEqual(warm.output_dsa_topk_indices.tolist(), [1, 2])
            cleared = torch.zeros(7 * page, dtype=torch.bool)
            cleared[5 * page : 6 * page] = True
            cleared[4 * page] = True
            self.assertTrue(pool.kv_buffer[0][cleared].eq(0).all())
            self.assertTrue(pool.kv_buffer[0][~cleared].isnan().all())
            self.assertTrue(index[[4, 5]].eq(0).all())
            self.assertTrue(index[[0, 1, 2, 3, 6]].eq(255).all())
            for tail in tails:
                self.assertTrue(tail[0].eq(1).all())
                self.assertTrue(tail[1].eq(0).all())
            cold.output_topk_p[0] = 0
            s.disagg_decode_prealloc_queue.draft_token_to_kv_pool = None
            with self.assertRaisesRegex(ValueError, "separate DSA draft"):
                verify(s, batch)

    def test_pp2_native_validation_and_relay(self):
        enable = Mock(return_value=False)
        check = functions(
            "arg_groups/validation_hook",
            "check_pipeline_parallel_compat",
            envs=NS(SGLANG_ENABLE_PP_SPEC=NS(get=enable)),
        ).check_pipeline_parallel_compat
        cfg = NS(
            pp_size=2,
            disable_overlap_schedule=True,
            speculative_algorithm=None,
            enable_multi_layer_eagle=False,
            disaggregation_mode="prefill",
            scheduler_recv_interval=1,
            min_free_slots_delay=None,
        )
        check(cfg)
        cfg.speculative_algorithm = "EAGLE"
        check(cfg)
        enable.return_value = True
        with self.assertRaises(AssertionError):
            check(cfg)
        enable.return_value = False
        cfg.disable_overlap_schedule = False
        with self.assertRaises(AssertionError):
            check(cfg)
        relay = functions(
            "managers/scheduler_pp_mixin",
            "SchedulerPPMixin._pp_prepare_tensor_dict",
            add_auxiliary_output_to_pp_tensors=Mock(),
        )._pp_prepare_tensor_dict
        result = NS(
            next_token_ids=[3],
            logits_output=None,
            routed_experts_output=None,
            next_draft_input=None,
        )
        batch = NS(spec_algorithm=NS(is_dspark=lambda: False), return_logprob=False)
        stage = NS(_pp_spec_relay=False)
        self.assertEqual(relay(stage, result, batch), {"next_token_ids": [3]})
        result.next_draft_input = Mock()
        fields = ("topk_p", "topk_index", "hidden_states", "dsa_topk_indices")
        for field in fields:
            getattr(result.next_draft_input, field).contiguous.return_value = field
        values = relay(stage, result, batch)
        self.assertEqual([values["draft_" + field] for field in fields], list(fields))
        meta = MagicMock()
        pp_nextn.clear_seedless_metadata(
            meta, NS(hidden_states_tensor=None, metadata_buffer_index=1)
        )
        meta.output_dsa_topk_indices.__getitem__.return_value.fill_.assert_called_once_with(
            -1
        )
        meta.output_hidden_states.__getitem__.return_value.zero_.assert_called_once()

    def test_pp_last_stage_embedding_and_group_scope(self):
        parallel = NS(
            pp_size=2,
            pp_group=NS(is_last_rank=True, is_first_rank=False),
            tp_group=NS(cpu_group="stage", world_size=2),
        )
        sys.modules["sglang.srt.runtime_context"] = NS(
            get_parallel=lambda: parallel,
            get_disagg=lambda: NS(disaggregation_mode="prefill"),
            get_spec=lambda: NS(speculative_algorithm="EAGLE"),
        )
        embed = NS(weight_loader=Mock())
        sys.modules["sglang.srt.model_loader.weight_utils"] = NS(
            default_weight_loader=Mock()
        )
        model = NS(
            pp_group=parallel.pp_group,
            named_parameters=lambda: [("model.embed_tokens.weight", embed)],
            config=NS(tie_word_embeddings=True),
            model=NS(embed_tokens=embed),
        )
        pp_nextn.after_glm_init(None, model)
        self.assertIs(model.lm_head, embed)
        received = pp_nextn.load_tail_embedding(
            lambda m, weights, draft: list(weights),
            model,
            [("model.embed_tokens.weight", 8), ("model.layers.9.weight", 9)],
        )
        embed.weight_loader.assert_called_once_with(embed, 8)
        self.assertEqual(received, [("model.layers.9.weight", 9)])

        def get_group(*args, **kwargs):
            return kwargs["cpu_group"]

        def init(*args):
            return pp_nextn.available_memory(
                get_group, "cuda", 0, distributed=True, cpu_group="world"
            )

        self.assertEqual(pp_nextn.draft_init(init, None, None, 0, 1, None), "stage")
        self.assertEqual(init(), "world")
        parallel.pp_group.is_last_rank = False
        with self.assertRaisesRegex(ValueError, "last prefill stage"):
            pp_nextn.draft_init(init, None, None, 0, 1, None)

    def test_pp2_draft_graph_budget_uses_target_stage_group(self):
        bind = self.bind_pd_hooks()
        stage = NS(cpu_group="tail-tp", world_size=8)
        parallel = NS(
            pp_size=2,
            pp_group=NS(is_last_rank=True),
            tp_group=stage,
            world_group=NS(cpu_group="world"),
            launch_world_size=16,
        )
        runtime = NS(
            get_parallel=lambda: parallel,
            get_disagg=lambda: NS(disaggregation_mode="prefill"),
            get_spec=lambda: NS(
                speculative_algorithm="EAGLE",
                speculative_moe_runner_backend="deep_gemm",
                speculative_moe_a2a_backend="none",
            ),
            envs=NS(SGLANG_DEEPGEMM_STANDARD_LAYOUT=NS(get=lambda: "auto")),
            logger=Mock(),
            get_available_gpu_memory=Mock(return_value=4),
        )
        sys.modules["sglang.srt.runtime_context"] = runtime
        sys.modules["sglang.srt.model_executor.model_runner_components"] = NS(
            cuda_graph_setup=runtime
        )
        sys.modules["sglang.srt.utils"] = NS(get_bool_env_var=Mock())
        setter = Mock(side_effect=lambda value: value)
        sys.modules["sglang.srt.layers.moe.moe_runner.deep_gemm"] = NS(
            set_masked_standard_layout_memory_budget=setter
        )
        graph = importlib.import_module("hcu_sglang.graph_setup")
        runner = NS(device="cuda", gpu_id=2, is_draft_worker=True, canary_manager=None)

        @contextmanager
        def draft_pp_context():
            with patch.object(parallel, "pp_size", 1):
                yield

        def init(*, capture_decode_cuda_graph):
            self.assertFalse(capture_decode_cuda_graph)
            self.assertEqual(parallel.pp_size, 1)
            graph.refresh_deep_gemm_layout_memory_budget(runner)
            graph.refresh_deep_gemm_layout_memory_budget(
                runner, only_if_initialized=True
            )

        runtime.get_exec = lambda: NS(moe=NS(ep_join_mode=None))
        native = functions(
            "speculative/eagle_worker_v2",
            "EagleDraftWorker.init_cuda_graphs",
            draft_pp_context=draft_pp_context,
            draft_tp_context=lambda layout: patch.object(parallel, "tp_group", layout),
            speculative_moe_backend_context=nullcontext,
            speculative_moe_a2a_backend_context=nullcontext,
            Phase=NS(PREFILL=1),
            Backend=NS(BREAKABLE=2),
            check_cuda_graph_backend=lambda *args: False,
        )
        capture = bind(
            "speculative.eagle_worker_v2.EagleDraftWorker.init_cuda_graphs",
            native.init_cuda_graphs,
        )
        worker = NS(
            draft_runner=runner,
            draft_worker=NS(init_cuda_graphs=init),
            parallel_layout=NS(cpu_group="draft", world_size=1),
            _capture_cuda_graphs=Mock(),
        )
        with patch.object(graph, "N", runtime):
            for size in (8, 1):
                stage.world_size = size
                runtime.get_available_gpu_memory.reset_mock()
                capture(worker)
                calls = runtime.get_available_gpu_memory.call_args_list
                self.assertEqual(len(calls), 2)
                for call in calls:
                    self.assertEqual(
                        call.kwargs, {"distributed": size > 1, "cpu_group": "tail-tp"}
                    )
                self.assertIsNone(pp_nextn._draft_group.get())
            setter.assert_called_with(4 << 30)
            worker._capture_cuda_graphs.side_effect = RuntimeError("capture")
            with self.assertRaisesRegex(RuntimeError, "capture"):
                capture(worker)
            self.assertIsNone(pp_nextn._draft_group.get())
            parallel.pp_size = 1
            graph.refresh_deep_gemm_layout_memory_budget(runner)
            self.assertEqual(
                runtime.get_available_gpu_memory.call_args.kwargs["cpu_group"], "world"
            )

    def test_interleave_last_rows_and_request_relative_seed(self):
        torch = self.torch
        if torch is None:
            self.skipTest("CPU Torch required to exercise native CP interleaving")
        rows = torch.tensor([[0, -1], [2, -1], [4, -1], [1, -1], [3, -1], [-1, -1]])
        native = functions(
            "layers/cp/interleave",
            "InterleaveCPStrategy._gather_interleaved_tensor",
            torch=torch,
            get_parallel=lambda: NS(attn_cp_group=None),
            is_allocation_symmetric=lambda: False,
            use_symmetric_memory=lambda *a, **kw: nullcontext(),
            attn_cp_all_gather_into_tensor=lambda out, chunk: out.copy_(rows),
        )
        batch = NS(
            forward_mode="extend",
            spec_info=NS(dsa_seed_topk_select=torch.tensor([1, 4])),
            attn_cp_metadata=NS(
                total_seq_lens=5,
                per_rank_actual_token=[3, 3],
                per_rank_logical_token=[3, 2],
                gather_index=None,
            ),
        )
        indices = native._gather_interleaved_tensor(
            NS(cp_size=2, cp_rank=1), rows[3:5], batch
        )
        self.assertEqual(indices[:, 0].tolist(), list(range(5)))
        sys.modules["sglang.srt.runtime_context"] = NS(
            get_disagg=lambda: NS(disaggregation_mode="prefill")
        )
        backend = NS(
            use_fused_topk=True,
            get_topk_transform_method=lambda mode: NS(name="RAGGED"),
            forward_metadata=NS(cu_seqlens_k=torch.tensor([0, 2, 5])),
        )
        sys.modules[
            "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha"
        ] = NS(resolve_attn_backend=lambda batch: backend)
        seed = torch.empty((2, 2), dtype=torch.int32)
        pp_nextn.write_seed(None, batch, seed, indices)
        self.assertEqual(seed.tolist(), [[1, -1], [2, -1]])
        self.assertEqual(indices[4].tolist(), [4, -1])

    def test_prefill_reservation_prefix_and_init_rollback(self):
        native = functions(
            "disaggregation/prefill",
            "PrefillBootstrapQueue.finalize_bootstrap PrefillBootstrapQueue.ensure_metadata_buffer "
            "SchedulerDisaggregationPrefillMixin.release_prefill_sender maybe_release_metadata_buffer",
        )
        for prefix, fail_init in ((0, False), (4, False), (4, True)):
            req = request()
            req.disagg_kv_sender.pop_decode_prefix_len.return_value = prefix
            if fail_init:
                req.disagg_kv_sender.init.side_effect = RuntimeError("test failure")
            sched = scheduler()
            slots = NS(
                available_size=lambda: 1, alloc=Mock(return_value=7), free=Mock()
            )
            sched.req_to_metadata_buffer_idx_allocator = slots
            sched.handle_bootstrap_failure.side_effect = partial(
                native.release_prefill_sender, sched, abort_sender=False
            )
            manager = NS(req_to_decode_prefix_len={3: prefix})
            queue = NS(
                scheduler=sched,
                kv_manager=manager,
                pp_size=1,
                req_to_metadata_buffer_idx_allocator=slots,
                _num_pages_to_send=lambda r, n: 10 - n,
            )
            queue.ensure_metadata_buffer = partial(native.ensure_metadata_buffer, queue)
            with patch.object(q.logger, "exception"):
                self.assertEqual(
                    q.finalize_bootstrap(native.finalize_bootstrap, queue, req),
                    not fail_init,
                )
            req.disagg_kv_sender.init.assert_called_once_with(10 - prefix, 7)
            slots.alloc.assert_called_once()
            if fail_init:
                slots.free.assert_called_once_with(7)
                self.assertEqual(req.metadata_buffer_index, -1)
                req.disagg_kv_sender.abort.assert_called_once()
            else:
                slots.free.assert_not_called()
                self.assertEqual(req.start_send_idx, prefix)
                self.assertFalse(req.pending_bootstrap)

    def test_mixed_weight_peers_and_pp_tail_pairing(self):
        args = NS(
            hcu_glm_dsa=True,
            state_types=[State.DSA_TAIL],
            state_data_ptrs=[[5, 7]],
            state_layer_ids=[[4, 4]],
            state_item_lens=[[16, 8]],
            quantization="w8a8_int8",
        )
        peer = NS(
            dst_state_data_ptrs=[[10, 20, 30, 40]],
            dst_state_layer_ids=[[2, 4, 2, 4]],
            dst_state_item_lens=[[16, 16, 8, 8]],
            quantization="slimquant_w4a8",
        )
        manager = NS(kv_args=args)
        self.assertEqual(
            kv.validate_peer(lambda *a: (True, None), manager, peer), (True, None)
        )
        send = Mock()
        kv.send_extra(send, manager, None, [[1]], None, peer)
        paired = send.call_args.args[-1]
        self.assertEqual(paired.dst_state_data_ptrs, [[20, 40]])
        self.assertEqual(paired.dst_state_item_lens, [[16, 8]])
        self.assertEqual(peer.dst_state_data_ptrs, [[10, 20, 30, 40]])
        peer.dst_state_item_lens[0][3] = 32
        self.assertFalse(kv.validate_peer(None, manager, peer)[0])
