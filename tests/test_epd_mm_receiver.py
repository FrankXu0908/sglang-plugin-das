from __future__ import annotations

import ast
import asyncio
import json
import os
import runpy
import socket
import sys
import threading
import time
import unittest
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from http import HTTPStatus
from pathlib import Path
from types import FunctionType, ModuleType
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from hcu_sglang.disagg import encoder_receiver

ROOT = Path(__file__).resolve().parents[1]
SOURCE = os.getenv("SGLANG_SOURCE_ROOT")
RECEIVER = "sglang.srt.disaggregation.encoder.receiver"
HOOKS = "sglang.srt.plugins.hook_registry"
LOCAL = threading.local()


class Group:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)
        self.cpu_group = NS(owner=self)
        self.barrier = threading.Barrier(len(self.ranks), timeout=5)
        self.values = {}

    def exchange(self, kind, value):
        LOCAL.events.append((kind, self.ranks))
        self.values[LOCAL.rank] = value
        self.barrier.wait()
        result = [self.values[r] for r in self.ranks]
        self.barrier.wait()
        return result

    def all_gather_object(self, value):
        return self.exchange("gather", value)


class Scalar(int):
    def item(self):
        return int(self)


def all_reduce(status, *, op, group):
    if op != "min":
        raise AssertionError(op)
    rows = group.owner.exchange("min", list(status))
    status[:] = [Scalar(min(column)) for column in zip(*rows)]


def topology(tp, dp, cp):
    width = tp // dp
    size = width // cp
    full = Group(range(tp))
    for base in range(0, tp, width):
        rows = [Group(range(i, i + size)) for i in range(base, base + width, size)]
        cols = [Group(range(base + i, base + width, size)) for i in range(size)]
        for i in range(width):
            yield NS(
                tp_size=tp,
                tp_rank=base + i,
                tp_group=full,
                pp_rank=0,
                nnodes=1,
                attn_dp_size=dp,
                attn_tp_size=size,
                attn_cp_size=cp,
                attn_tp_group=rows[i // size] if size != tp else full,
                attn_cp_group=cols[i % size] if cp != tp else full,
                enable_cp_tp_group_sharing=cp == tp and cp > 1,
            )


CASES = [
    (8, 1, 1, 8),
    (8, 1, 8, 8),
    (8, 8, 1, 1),
    (16, 16, 1, 1),
    (8, 2, 1, 4),
    (8, 2, 4, 4),
    (8, 2, 2, 4),
    (16, 2, 4, 8),
    (1, 1, 1, 1),
]


class PlacementTests(unittest.TestCase):
    def test_every_rank(self):
        context = NS(get_parallel=lambda: parallel)
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": context}):
            for tp, dp, cp, count in CASES:
                for parallel in topology(tp, dp, cp):
                    with self.subTest(tp=tp, dp=dp, cp=cp, rank=parallel.tp_rank):
                        receiver = NS(
                            **vars(parallel),
                            scheduler=object(),
                            encoder_transfer_backend="mooncake",
                        )
                        encoder_receiver.after_init(None, receiver)
                        self.assertEqual(receiver.tp_rank, parallel.tp_rank)
                        self.assertEqual(receiver.tp_size, count)
                        if dp == 1:
                            self.assertIs(receiver.tp_group, parallel.tp_group)
                        elif cp == 1:
                            self.assertIs(receiver.tp_group, parallel.attn_tp_group)
                        elif cp == count:
                            self.assertIs(receiver.tp_group, parallel.attn_cp_group)
                        else:
                            self.assertIs(receiver.tp_group.tp, parallel.attn_tp_group)
                            self.assertIs(receiver.tp_group.cp, parallel.attn_cp_group)

    def test_replica_two_stage_collectives_and_prior_hook(self):
        ranks = list(topology(8, 2, 2))
        dist = NS(all_reduce=all_reduce, ReduceOp=NS(MIN="min"))
        torch = NS(distributed=dist)
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}):
            active = range(4, 8)
            replicas = [
                encoder_receiver._AttentionReplica(
                    ranks[i].attn_tp_group, ranks[i].attn_cp_group
                )
                for i in active
            ]

            def base_process(receiver, status):
                torch.distributed.all_reduce(
                    status, op=dist.ReduceOp.MIN, group=receiver.tp_group.cpu_group
                )
                return status

            prior_calls = []

            def prior_hook_wrapper(receiver, status):
                prior_calls.append(receiver.tp_rank)
                return base_process(receiver, status)

            def run_rank(idx):
                LOCAL.rank = idx
                LOCAL.events = []
                replica = replicas[idx - 4]
                receiver = NS(tp_rank=idx, tp_group=replica)
                gathered = replica.all_gather_object(f"r{idx}")
                status = [Scalar(0 if idx == 5 else 1)]
                out = encoder_receiver.around_process(
                    prior_hook_wrapper, receiver, status
                )
                return gathered, out, list(LOCAL.events)

            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(run_rank, active))

            for idx, (gathered, out, events) in zip(active, results):
                self.assertEqual(gathered, ["r4", "r5", "r6", "r7"])
                self.assertEqual([int(v) for v in out], [0])
                self.assertEqual(
                    events,
                    [
                        ("gather", ranks[idx].attn_tp_group.ranks),
                        ("gather", ranks[idx].attn_cp_group.ranks),
                        ("min", ranks[idx].attn_tp_group.ranks),
                        ("min", ranks[idx].attn_cp_group.ranks),
                    ],
                )
            self.assertEqual(sorted(prior_calls), [4, 5, 6, 7])
            self.assertIs(dist.all_reduce, all_reduce)
            self.assertEqual(encoder_receiver._PATCH_DEPTH, 0)

    def test_replica_all_reduce_passthrough_and_exception_cleanup(self):
        ranks = list(topology(8, 2, 2))
        other_group = Group([0])
        seen = []

        def fake_all_reduce(tensor, op=None, group=None):
            seen.append((list(tensor), op, group))

        dist = NS(all_reduce=fake_all_reduce, ReduceOp=NS(MIN="min"))
        torch = NS(distributed=dist)
        replica = encoder_receiver._AttentionReplica(
            ranks[4].attn_tp_group, ranks[4].attn_cp_group
        )
        receiver = NS(tp_group=replica)

        def failing(rec):
            dist.all_reduce([7], "min", other_group.cpu_group)
            dist.all_reduce([9], "min", rec.tp_group.cpu_group)
            raise RuntimeError("boom")

        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                encoder_receiver.around_process(failing, receiver)
            self.assertIs(dist.all_reduce, fake_all_reduce)
            self.assertEqual(encoder_receiver._PATCH_DEPTH, 0)
            self.assertEqual(
                seen,
                [
                    ([7], "min", other_group.cpu_group),
                    ([9], "min", ranks[4].attn_tp_group.cpu_group),
                    ([9], "min", ranks[4].attn_cp_group.cpu_group),
                ],
            )


def definitions(path, namespace, names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    if {node.name for node in tree.body} != set(names):
        raise AssertionError(path)
    FunctionType(compile(tree, str(path), "exec"), namespace)()


@unittest.skipUnless(
    SOURCE, "set SGLANG_SOURCE_ROOT to the unpacked 1.0.0 package root"
)
class OfficialReceiverTests(unittest.TestCase):
    def setUp(self):
        srt = Path(SOURCE) / "sglang/srt"
        self.encoder = srt / "disaggregation/encoder"
        self.backend = "mooncake"
        self.runtime = NS(get_parallel=lambda: self.parallel)
        dist = NS(all_reduce=all_reduce, ReduceOp=NS(MIN="min"))
        torch = NS(distributed=dist, tensor=lambda data, **kw: list(data), int32=int)
        self.native = native = ModuleType(RECEIVER)
        options = NS(get=lambda: 60, is_set=lambda: False)
        native.__dict__.update(
            ABC=ABC,
            abstractmethod=abstractmethod,
            IntEnum=IntEnum,
            HTTPStatus=HTTPStatus,
            threading=threading,
            time=time,
            torch=torch,
            logger=Mock(),
            zmq=NS(Context=object, asyncio=NS(Context=lambda n: object()), PULL=1),
            get_zmq_socket_on_host=self.bind,
            get_local_ip_auto=lambda *a: "localhost",
            get_parallel=self.runtime.get_parallel,
            get_device=lambda: NS(gpu_id=0),
            get_serving=lambda: NS(host="localhost"),
            get_mooncake_transfer_engine=object,
            get_disagg=lambda: NS(
                encoder_transfer_backend=self.backend, encoder_urls=[]
            ),
            envs=NS(
                SGLANG_ENCODER_RECV_TIMEOUT=options,
                SGLANG_EMBEDDING_POOL_SIZE_MB=NS(get=lambda: 0, is_set=lambda: False),
            ),
            _ReceiveRegistrationRunner=str,
            TokenizedGenerateReqInput=NS,
            EncoderDispatchErrorReq=type("DispatchError", (), {}),
        )
        definitions(
            self.encoder / "receiver.py",
            vars(native),
            [
                "MMReceiverBase",
                "MMReceiverHTTP",
                "MMReceiverGrpc",
                "WaitingMMRequestBase",
                "WaitingMMRequestStatus",
                "WaitingZmqRequest",
                "WaitingZmqRequestGrpc",
                "WaitingRDMARequest",
                "create_mm_receiver",
                "_validate_transport_mode",
            ],
        )
        native._MM_RECEIVER_BY_MODE = {
            "http": native.MMReceiverHTTP,
            "grpc": native.MMReceiverGrpc,
        }
        native.MMReceiverBase.create_req = lambda self, req: req
        native.MMReceiverBase._drain_scheduler_embeddings = lambda self: None
        registry = ModuleType(HOOKS)
        vars(registry).update(
            runpy.run_path(str(srt / "plugins/hook_registry.py"), run_name=HOOKS)
        )
        modules = {
            HOOKS: registry,
            RECEIVER: native,
            "sglang.srt.runtime_context": self.runtime,
            "torch": torch,
            "torch.distributed": dist,
            "hcu_sglang.utils.detection": NS(
                is_hcu=lambda: True,
                sglang_has_kv_storage=lambda: True,
                use_qwen4_kv_storage=lambda: False,
            ),
            "hcu_sglang.disagg.integration": NS(register_hooks=lambda: None),
            "hcu_sglang.disaggregation_glm5": NS(register_hooks=lambda: None),
        }
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.disaggregation",
            "sglang.srt.disaggregation.encoder",
        ):
            modules[name] = ModuleType(name)
        context = patch.dict(sys.modules, modules)
        context.start()
        self.addCleanup(context.stop)
        runpy.run_path(str(ROOT / "hcu_sglang/disaggregation.py"))["register_hooks"]()
        hooks = registry.HookRegistry
        targets = {
            f"{RECEIVER}.MMReceiverBase.{method}"
            for method in ("__init__", "_process_waiting_requests")
        }
        hooks._hooks = {k: v for k, v in hooks._hooks.items() if k.startswith(RECEIVER)}
        self.assertEqual(set(hooks._hooks), targets)
        contract = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text()
        )
        self.assertTrue(targets <= set(contract["expected_hook_targets"]))
        hooks.apply_hooks()
        self.assertEqual(hooks._patched, targets)

    def bind(self, context, kind, host):
        sock = socket.socket()
        sock.bind((host, 0))
        self.addCleanup(sock.close)
        return sock.getsockname()[1], sock

    def create(self, parallel, scheduler=True, mode="http"):
        self.parallel = parallel
        receiver = self.native.create_mm_receiver(
            None, scheduler=object() if scheduler else None, transport_mode=mode
        )
        receiver.mm_processor = object()
        return receiver

    def test_unpatched_receiver_targets_all_replicas(self):
        parallel = list(topology(8, 8, 1))[3]
        base = self.native.MMReceiverBase
        with patch.object(base, "__init__", base.__init__.__wrapped__):
            receiver = self.create(parallel)
        req = NS(
            rid="image",
            need_wait_for_mm_inputs=True,
            encoder_urls=["encoder"],
            num_items_assigned={"image": [1]},
        )
        with (
            patch.object(self.native.WaitingRDMARequest, "send_encode_request"),
            patch.object(
                parallel.tp_group,
                "all_gather_object",
                side_effect=RuntimeError("wrong group"),
            ) as gather,
        ):
            with self.assertRaisesRegex(RuntimeError, "wrong group"):
                receiver.process_waiting_requests([req])
            gather.assert_called_once_with(None)
            self.assertEqual(receiver.waiting_by_rid["image"].receive_count, 8)

    def test_tokenizer_and_unrelated_transport(self):
        parallel = next(topology(8, 8, 1))
        tokenizer = self.create(parallel, scheduler=False)
        self.assertEqual(
            (tokenizer.tp_rank, tokenizer.tp_size, tokenizer.tp_group), (None, 8, None)
        )
        self.backend = "zmq_to_tokenizer"
        self.assertIs(self.create(parallel).tp_group, parallel.tp_group)

    def exercise(self, case, backend, outcome="success", mode="http"):
        tp, dp, cp, width = case
        self.backend = backend
        ranks = list(topology(tp, dp, cp))
        receivers = [self.create(p, mode=mode) for p in ranks]
        self.assertEqual([r.tp_rank for r in receivers], list(range(tp)))
        if backend == "zmq_to_scheduler":
            self.assertEqual(len({r.scheduler_embedding_port for r in receivers}), tp)
            self.assertEqual(len({r.registration_runner for r in receivers}), tp)
        native = self.native
        waiting = (
            native.WaitingRDMARequest
            if backend == "mooncake"
            else native.WaitingZmqRequestGrpc
            if mode == "grpc"
            else native.WaitingZmqRequest
        )
        status = native.WaitingMMRequestStatus

        def send(request):
            LOCAL.request = request
            request.release_resources = Mock(wraps=request.release_resources)
            request.status = status.SUCCESS
            if outcome == "start" and LOCAL.rank == tp - width + 1:
                raise ValueError("startup")
            if LOCAL.rank == tp - 1:
                if outcome == "fail":
                    request.status = status.FAIL
                    request.error_msg, request.error_code = "remote", 502
                if outcome in ("pending", "timeout"):
                    request.status = status.PENDING
                    request._try_recv_mm_data = lambda: None
                    if outcome == "timeout":
                        request.start_time = 0

        def process(i):
            LOCAL.rank, LOCAL.events = i, []
            req = NS(
                rid="image",
                need_wait_for_mm_inputs=True,
                encoder_urls=["encoder"],
                num_items_assigned={"image": [1]},
            )
            ready, aborted = receivers[i].process_waiting_requests([req])
            self.assertIs(LOCAL.request.recv_req, req)
            if outcome == "pending":
                self.assertEqual((ready, aborted), ([], []))
                self.assertEqual(receivers[i].waiting_list, [LOCAL.request])
                LOCAL.request.status = status.SUCCESS
                ready, aborted = receivers[i].process_waiting_requests([])
            return LOCAL.request, LOCAL.events, ready, aborted

        active = range(tp - width, tp)
        with (
            patch.object(waiting, "send_encode_request", send),
            ThreadPoolExecutor(width) as pool,
        ):
            results = list(pool.map(process, active))
        endpoints = []
        for i, (request, events, ready, aborted) in zip(active, results):
            self.assertIs(type(request), waiting)
            self.assertEqual(request.receive_count, width)
            endpoints.append((request.host_name, request.embedding_port))
            p = ranks[i]
            if dp == 1:
                groups = [p.tp_group]
            elif cp == 1:
                groups = [p.attn_tp_group]
            elif cp == width:
                groups = [p.attn_cp_group]
            else:
                groups = [p.attn_tp_group, p.attn_cp_group]
            gather = [("gather", g.ranks) for g in groups] if width > 1 else []
            expected = gather.copy()
            for _ in range({"start": 0, "pending": 2}.get(outcome, 1)):
                expected.extend(("min", g.ranks) for g in groups)
            if outcome == "fail":
                expected.extend(gather)
            self.assertEqual(events, expected)
            self.assertFalse(receivers[i].waiting_list)
            self.assertFalse(receivers[i].waiting_by_rid)
            if outcome in ("fail", "start", "timeout"):
                self.assertFalse(ready)
                self.assertEqual(len(aborted), 1)
                self.assertEqual(
                    request.release_resources.call_count,
                    2 if outcome == "timeout" and i == tp - 1 else 1,
                )
                if outcome == "start":
                    self.assertIn("rank 1: ValueError: startup", aborted[0][1])
                elif outcome == "timeout":
                    self.assertEqual(aborted[0][2], HTTPStatus.REQUEST_TIMEOUT)
                else:
                    self.assertEqual(aborted[0][1:], ("remote", 502))
            else:
                self.assertEqual(ready, [request.recv_req])
                self.assertFalse(aborted)
        self.assertEqual(len(set(endpoints)), width)
        return results[0][0].receive_count, endpoints

    def test_receive_topologies(self):
        for case in CASES:
            for backend in ("mooncake", "zmq_to_scheduler"):
                with self.subTest(case=case, backend=backend):
                    self.exercise(case, backend)

    def test_peer_errors_and_pending(self):
        for case in ((8, 2, 1, 4), (8, 2, 4, 4), (8, 2, 2, 4)):
            for outcome in ("fail", "start", "pending", "timeout"):
                with self.subTest(case=case, outcome=outcome):
                    self.exercise(case, "zmq_to_scheduler", outcome, mode="grpc")

    def test_encoder_release(self):
        async def check():
            server = {
                "asyncio": asyncio,
                "rid_lock": asyncio.Lock(),
                "cond_dict_lock": asyncio.Lock(),
                "rid_to_cond": {},
                "HTTPStatus": HTTPStatus,
                "logger": Mock(),
                "rid_to_receive_count": {},
                "rid_to_receive_endpoint": {},
                "SendDestination": NS(from_url=str),
            }
            definitions(
                self.encoder / "server.py",
                server,
                ["EncoderMetaRegistry", "_get_receive_condition"],
            )
            encoder = next(
                n
                for n in ast.parse((self.encoder / "server.py").read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "MMEncoder"
            )
            methods = [
                m
                for m in encoder.body
                if getattr(m, "name", "")
                in {"register_embedding_destinations", "send_with_url"}
            ]
            code = compile(
                ast.Module(body=methods, type_ignores=[]), "server.py", "exec"
            )
            FunctionType(code, server)()
            for case in ((8, 8, 1, 1), (8, 2, 2, 4)):
                count, endpoints = self.exercise(case, "mooncake")
                registry = server["EncoderMetaRegistry"](
                    wait_timeout=1, sweep_timeout=1
                )
                registry.on_release = AsyncMock()
                for i, endpoint in enumerate(endpoints):
                    await registry.note_send_done("part", count, str(endpoint))
                    if i < count - 1:
                        await registry.note_send_done("part", count, str(endpoint))
                        registry.on_release.assert_not_awaited()
                registry.on_release.assert_awaited_once_with("part")
                self.assertFalse(registry._rid_to_send_done)

                count, endpoints = self.exercise(case, "zmq_to_scheduler")
                rid = f"part-{count}"
                state = NS(
                    lifecycle_condition=asyncio.Condition(), release_requested=False
                )
                enc = NS(
                    req_states={rid: state},
                    send_timeout=1,
                    send_to_destination=AsyncMock(),
                    release_request=AsyncMock(),
                )
                for endpoint in endpoints:
                    await server["register_embedding_destinations"](
                        enc, rid, count, [str(endpoint)] * 2
                    )
                await server["send_with_url"](enc, rid)
                self.assertEqual(enc.send_to_destination.await_count, count)
                enc.release_request.assert_awaited_once_with(rid)

        asyncio.run(check())
