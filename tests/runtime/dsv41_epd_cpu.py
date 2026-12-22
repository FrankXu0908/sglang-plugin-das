from __future__ import annotations

import ast
import asyncio
import dataclasses
import gc
import hashlib
import importlib.util
from inspect import unwrap
import logging
import os
from pathlib import Path
import sys
import threading
import time
import types
import unittest
from array import array
from collections import defaultdict
from contextlib import contextmanager
from enum import Enum, auto
from http import HTTPStatus
from types import SimpleNamespace as S
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OFFICIAL = Path(os.environ["SGLANG_EPD_OFFICIAL_ROOT"]) / "python/sglang/srt"
PINNED_FILES = {
    "plugins/hook_registry.py": "0144d8c3e5ee294322894f88b8ad3bd49edad15c124650e4e834d0366815dc7d",
    "managers/schedule_batch.py": "c382bf0066d70e19b4b9e38c92ff0029d39996238f8f0685f4c1dadbfa4e8a96",
    "managers/mm_utils.py": "97e50fb1c38e374a21e9e092ffa7ebc1301247b43d7413498d7ca271a5178d71",
    "managers/mm_schedule.py": "817444fee604fb19a009485effaba37566c3816aeeda5a73381f9e5cf97e2673",
    "multimodal/deepseek_v41_image_processing.py": "4e9dd81161974df583959cdd977e7f10134a55598608fd1dcb18e08be35d3f65",
    "multimodal/encoder_preprocessing.py": "16ce42db23c82c43725633f58e9d462613f0b619409442ecc0ea1bd635eb7c3b",
    "disaggregation/encoder/receiver.py": "4ef520bb68608bbf45830a99b9ee9fd1a76defc6b8fb465c027a4b39d2651032",
    "disaggregation/encoder/server.py": "1b76693220949152dbe746f853d4fe97af440125fc35869593a75cc5865c1f5c",
    "disaggregation/encoder/runtime.py": "8ab09221dde6424c4976cdb5282c47fadd0d3bf162279e75d842954fd353e2c4",
    "disaggregation/encoder/http_server.py": "e6f577f09b9bfa531284317a58d996fa721393aa45565a0d790447ab45c0366a",
}
for relative, expected in PINNED_FILES.items():
    actual = hashlib.sha256((OFFICIAL / relative).read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Fixed official source drift: {relative}: {actual} != {expected}")


def module(name):
    if name in sys.modules:
        return sys.modules[name]
    if "." in name:
        parent, child = name.rsplit(".", 1)
        owner = module(parent)
    result = types.ModuleType(name)
    result.__path__ = []
    sys.modules[name] = result
    if "." in name:
        setattr(owner, child, result)
    return result


def selected(target, path, names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    if len(nodes) != len(names):
        raise AssertionError((path, names, [node.name for node in nodes]))
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(code)
    exec(compile(code, str(path), "exec"), target.__dict__)


def native(path, names=()):
    name = "sglang.srt." + path.removesuffix(".py").replace("/", ".")
    target = module(name)
    target.__dict__.update(torch=torch, nn=torch.nn, np=np, msgspec=msgspec, Enum=Enum, auto=auto,
                           dataclasses=dataclasses, defaultdict=defaultdict, asyncio=asyncio,
                           threading=threading, time=time, weakref=__import__("weakref"),
                           logging=logging, logger=logging.getLogger(name), HTTPStatus=HTTPStatus)
    if names:
        selected(target, OFFICIAL / path, names)
    return target


schedule = native("managers/schedule_batch.py")
schedule.MM_PAD_SHIFT_VALUE = 1_000_000
schedule._MM_HASH_MASK = (1 << 64) - 1
schedule.CudaIpcTensorTransportProxy = type("CudaIpcTensorTransportProxy", (), {})
schedule.RETAINED_CUDA_IPC_FEATURE_PROXY_KEY = "retained_proxy"
schedule.flatten_nested_list = lambda values: [x for part in values for x in (part if isinstance(part, list) else [part])]
selected(schedule, OFFICIAL / "managers/schedule_batch.py", ["Modality", "MultimodalInputFormat", "_compute_pad_value", "MultimodalDataItem", "MultimodalProcessorOutput", "MultimodalInputs"])
Modality, Item, Inputs = schedule.Modality, schedule.MultimodalDataItem, schedule.MultimodalInputs
req_types = module("sglang.srt.managers.req_types")
req_types.MultimodalDataItem = Item
req_types.MultimodalProcessorOutput = schedule.MultimodalProcessorOutput
module("sglang.srt.multimodal.modality").Modality = Modality
mm = native("managers/mm_utils.py", ["_scatter_mm_embedding", "embed_mm_inputs", "_embed_mm_inputs_with_split"])
mm.Modality = Modality
mm.flatten_nested_list = schedule.flatten_nested_list
mm.assert_int64_array = lambda values, name: None
mm_schedule = native("managers/mm_schedule.py", ["get_embedding_chunk", "_get_precomputed_embedding", "_slice_item_chunk", "_get_multimodal_mask", "_count_mm_tokens_in_extend", "_adjust_embedding_length", "get_embedding_and_mask"])
mm_schedule.host_offload_event = None
mm_schedule._is_npu = False
mm_schedule.maybe_assert_sum = lambda mask, expected, message: None
mm.get_embedding_and_mask = mm_schedule.get_embedding_and_mask


def local_embedding(embedder, items, sizes, prefixes, lengths, offsets, ids):
    spans = embedder(items)
    chunks = []
    for i, (prefix, length) in enumerate(zip(prefixes, lengths)):
        chunks.extend(mm_schedule._slice_item_chunk(spans[j], items[j], prefix, length) for j in range(sizes[i], sizes[i + 1]))
    return torch.cat(chunks), ids


mm_schedule._get_chunked_prefill_embedding = local_embedding
image_native = native("multimodal/deepseek_v41_image_processing.py")
exec(compile((OFFICIAL / "multimodal/deepseek_v41_image_processing.py").read_text(encoding="utf-8"), str(OFFICIAL / "multimodal/deepseek_v41_image_processing.py"), "exec"), image_native.__dict__)
preprocess_native = native("multimodal/encoder_preprocessing.py")
exec(compile((OFFICIAL / "multimodal/encoder_preprocessing.py").read_text(encoding="utf-8"), str(OFFICIAL / "multimodal/encoder_preprocessing.py"), "exec"), preprocess_native.__dict__)
context = module("sglang.srt.runtime_context")
context.get_mm = lambda: S(image_processor_backend="pil", disable_fast_image_processor=False)
weight_utils = module("sglang.srt.model_loader.weight_utils")
weight_utils.default_weight_loader = lambda parameter, value: parameter.data.copy_(value)
utils = module("sglang.srt.utils")
utils.CLIENT_MEDIA_EXCEPTIONS = (ValueError, UnidentifiedImageError)
registry_module = native("plugins/hook_registry.py")
exec(compile((OFFICIAL / "plugins/hook_registry.py").read_text(encoding="utf-8"), str(OFFICIAL / "plugins/hook_registry.py"), "exec"), registry_module.__dict__)
receiver = native("disaggregation/encoder/receiver.py", ["EmbeddingPool"])
tree = ast.parse((OFFICIAL / "disaggregation/encoder/receiver.py").read_text(encoding="utf-8"))
waiting_node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "WaitingMMRequestBase")
waiting_node.bases = []
waiting_node.body = [node for node in waiting_node.body if getattr(node, "name", None) in ("_bind_pool_slot_to_mm_inputs", "_cleanup_gpu_buffer", "release_resources", "_fail_and_release", "close_recv_socket")]
waiting_code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), waiting_node], type_ignores=[])
ast.fix_missing_locations(waiting_code)
receiver.WaitingMMRequestStatus = S(FAIL="fail")
exec(compile(waiting_code, "official-waiting", "exec"), receiver.__dict__)
server = native("disaggregation/encoder/server.py", ["MMError", "BadRequestError", "InternalError", "EncoderMetaRegistry"])
server_tree = ast.parse((OFFICIAL / "disaggregation/encoder/server.py").read_text(encoding="utf-8"))
encoder_node = next(node for node in server_tree.body if isinstance(node, ast.ClassDef) and node.name == "MMEncoder")
encoder_node.bases = []
encoder_node.body = [node for node in encoder_node.body if getattr(node, "name", None) == "_stage_errors"]
encoder_code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), encoder_node], type_ignores=[])
ast.fix_missing_locations(encoder_code)
server.EmbeddingData = lambda *args, **kwargs: S(**kwargs)
exec(compile(encoder_code, "official-stage-errors", "exec"), server.__dict__)
runtime = native("disaggregation/encoder/runtime.py")
http = native("disaggregation/encoder/http_server.py")
server.rid_lock = asyncio.Lock()
conditions = {}


async def receive_condition(rid):
    return conditions.setdefault(rid, asyncio.Condition())


server._get_receive_condition = receive_condition
server.encoder_metrics_collector = None


class Stats:
    def __init__(self):
        self.trace_ctx = S(abort=lambda **kw: None)

    def __getattr__(self, name):
        return lambda *args, **kw: None


runtime.__dict__.update(server_module=server, Modality=Modality, MMError=server.MMError,
                        EncoderReqTimeStats=Stats, validate_encode_request=lambda request: None,
                        _BATCHABLE_MODALITIES={Modality.IMAGE}, _record_pipeline_result=lambda *args: None)


async def release_failed(enc, rid, **kwargs):
    await enc.release_request(rid, **kwargs)


runtime._release_failed_request = release_failed
http.__dict__.update(server_module=server, MMError=server.MMError, encoder=None, encoder_scheduler=None,
                     dp_dispatcher=None, send_sockets=[], validate_encode_request=runtime.validate_encode_request)
http.app = FastAPI()
selected(http, OFFICIAL / "disaggregation/encoder/http_server.py", ["handle_encode_request", "handle_scheduler_receive_meta_data"])
from fastapi.responses import ORJSONResponse
http.ORJSONResponse = ORJSONResponse
http.launch_server = lambda *args: None
runtime.execute_encode_pipeline = lambda *args, **kwargs: None
runtime._dp_worker_handle_request = lambda *args, **kwargs: None
from hcu_sglang.disagg import encoder_errors, encoder_pool
from hcu_sglang.multimodal.dsv41 import encoder, processor, cp, epd


def configure_hooks():
    registry = registry_module.HookRegistry
    registry.reset()
    encoder_pool.register_hooks()
    encoder_errors.register_hooks()
    targets = set(registry._hooks)
    registry.apply_hooks()
    if targets != registry._patched:
        raise AssertionError(targets - registry._patched)
    http.launch_server(None)


configure_hooks()


class Processor:
    _check_placeholder_count = processor._check_placeholder_count
    _expand_image_spans = processor._expand_image_spans
    get_mm_data = processor.get_mm_data
    image_token_id = 9
    hf_config = S(hidden_size=4, model_type="deepseek_v41")


def make_pool(size=256):
    empty = torch.empty
    with patch.object(torch, "empty", side_effect=lambda *args, **kwargs: empty(*args, **{**kwargs, "device": "cpu"})):
        return receiver.EmbeddingPool(0, size)


def make_waiting(pool, slot_id):
    waiting = receiver.WaitingMMRequestBase()
    waiting.mm_processor = Processor()
    waiting.embedding_pool = pool
    waiting._pool_slot_id = slot_id
    waiting.embeddings_buffer = None
    waiting._mm_finalizer = None
    waiting.registration_future = None
    waiting.recv_socket = None
    return waiting


class Event:
    def __init__(self, ready=False):
        self.ready = ready

    def query(self):
        return self.ready


class EpdCpuTests(unittest.TestCase):
    def test_grid_spans_and_invalid_inputs(self):
        value = torch.arange(44, dtype=torch.float32).reshape(11, 4)
        output = Processor().get_mm_data([1, 9, 2, 9, 3], {Modality.IMAGE: value}, img_grid_thw=[[1, 2], [2, 1]])
        self.assertEqual([item.offsets for item in output.mm_items], [[(1, 5)], [(7, 12)]])
        self.assertEqual(output.input_ids, [1] + [9] * 5 + [2] + [9] * 6 + [3])
        self.assertEqual(output.mm_items[1].precomputed_embeddings.data_ptr(), value[5:].data_ptr())
        for grids, rows, width, prompt in (([[1, 2, 3]], 11, 4, [9, 9]), ([[0, 2]], 2, 4, [9]), ([[1.5, 2]], 6, 4, [9]), ([[1, 2]], 4, 4, [9]), ([[1, 2]], 6, 4, [9]), ([[1, 2]], 5, 3, [9]), ([[1, 2]], 5, 4, [1])):
            with self.subTest(grids=grids, rows=rows, width=width), self.assertRaises(ValueError):
                Processor().get_mm_data(prompt, {Modality.IMAGE: torch.zeros(rows, width)}, img_grid_thw=grids)

    def test_native_padding_and_model_ids_are_separate(self):
        from hcu_sglang.models.deepseek.current_v4.execution.mm_padding import pad_mm_tokens
        item = Item(modality=Modality.IMAGE, hash=123, pad_value=1_000_123, offsets=[(1, 3)])
        inputs = Inputs(mm_items=[item], im_token_id=9)
        original = array("q", [1, 9, 9, 9, 2])
        padded = pad_mm_tokens(original, inputs)
        self.assertEqual(list(original), [1, 9, 9, 9, 2])
        self.assertEqual(list(padded), [1, 1_000_123, 1_000_123, 1_000_123, 2])

    def test_encoder_preprocessing_and_span_consumer(self):
        config = S(vision_patch_size=2, vision_downsample_ratio=1, vision_max_wh_ratio=None,
                   vision_min_pixels=0, vision_max_n_token=100, hidden_size=4)
        owner = S(config=config)
        images = [Image.new("RGB", (4, 2), color=13), Image.new("RGB", (2, 4), color=17)]
        result = encoder.preprocess_mm_for_encoder(owner, images, Modality.IMAGE, {})
        self.assertIsInstance(result, preprocess_native.EncoderPreprocessOutput)
        self.assertEqual(result["grid_thws"].tolist(), [[1, 2], [2, 1]])
        self.assertEqual(result.item_sizes, [2, 2])
        owner.vision = lambda patches, h, w: torch.arange(h*w*4).reshape(h*w, 4)
        owner.aligner = lambda features, h, w: features
        owner.image_start = torch.full((4,), -1.)
        owner.image_end = torch.full((4,), -2.)
        owner.image_newline = torch.full((4,), -3.)
        owner.encoder_only = True
        owner.tp_size = 1
        local_vision, local_aligner = owner.vision, owner.aligner
        owner.vision = S(forward_packed=lambda patches, grids: torch.cat([torch.arange(h*w*4).reshape(h*w, 4) for h, w in grids]))
        owner.aligner = S(forward_packed=lambda features, grids: list(features.split([h*w for h, w in grids])))
        vit_fixture = types.ModuleType("hcu_sglang.multimodal.dsv41.vit")
        vit_fixture.MAX_PACKED_VIT_PATCHES = 65536
        selected(vit_fixture, ROOT / "hcu_sglang/multimodal/dsv41/vit.py", ["split_vit_pack_groups"])
        with patch.dict(sys.modules, {vit_fixture.__name__: vit_fixture}):
            spans = encoder.get_image_feature(owner, result.mm_items)
        self.assertEqual(spans.shape, (11, 4))
        torch.testing.assert_close(spans[:5], torch.tensor([[-1.]*4, [0.,1.,2.,3.], [4.,5.,6.,7.], [-3.]*4, [-2.]*4]))
        owner.encoder_only = False
        owner.vision, owner.aligner = local_vision, local_aligner
        self.assertEqual([span.shape[0] for span in encoder.get_image_feature(owner, result.mm_items)], [5, 6])
        owner.vision = None
        with self.assertRaises(ValueError):
            encoder.get_image_feature(owner, result.mm_items)

    def test_preprocessing_uses_executor_and_preserves_other_models(self):
        import concurrent.futures
        async def run():
            thread_id = threading.get_ident()
            seen = []
            async def load(items):
                return items
            def callback(items, modality, config, **kwargs):
                seen.append(threading.get_ident())
                return (items, modality)
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                owner = S(model_type="deepseek_v41", _flatten_and_load_images=load, vision_config={},
                          image_processor=None, use_image_processor_gpu=False, preproc_executor=executor)
                output = await epd.around_process_image_items(None, owner, ["image"], callback)
                self.assertEqual(output, (["image"], Modality.IMAGE))
                self.assertNotEqual(seen, [thread_id])
                self.assertEqual(epd.around_num_tokens(None, owner, [2, 3], Modality.IMAGE), 10)
                owner.model_type = "other"
                async def original(*args):
                    return "baseline"
                self.assertEqual(await epd.around_process_image_items(original, owner, [], callback), "baseline")
                self.assertEqual(epd.around_num_tokens(lambda *args: 77, owner, [], Modality.IMAGE), 77)
        asyncio.run(run())

    def test_filtered_mixed_batch_uses_official_split_and_scatter(self):
        a = Item(modality=Modality.IMAGE, offsets=[(1, 3)], pad_value=1_000_001, precomputed_embeddings=torch.full((3, 4), 20.))
        b = Item(modality=Modality.IMAGE, offsets=[(0, 1)], pad_value=1_000_002, feature=torch.full((2, 4), 30.))
        inputs = [None, Inputs(mm_items=[a]), Inputs(mm_items=[b])]
        ids = torch.tensor([1, 2, 3, 1_000_001, 1_000_001, 1_000_001, 1_000_002, 1_000_002])
        batch = S(mm_inputs=inputs, extend_prefix_lens_cpu=[0, 0, 0], extend_seq_lens_cpu=[2, 4, 2])
        embedding = torch.nn.Embedding(10, 4)
        owner = S(get_input_embeddings=lambda: embedding, get_image_feature=lambda items: [item.feature for item in items])
        output = encoder.prepare_mm_embeddings(owner, ids, batch)
        torch.testing.assert_close(output[:3], embedding(torch.tensor([1, 2, 3])))
        torch.testing.assert_close(output[3:6], torch.full((3, 4), 20.))
        torch.testing.assert_close(output[6:], torch.full((2, 4), 30.))
        self.assertEqual(ids.tolist(), [1, 2, 3, 1_000_001, 1_000_001, 1_000_001, 1_000_002, 1_000_002])

    def test_lease_survives_container_rebuild_and_gc_releases(self):
        pool = make_pool()
        slot = pool.try_alloc(256)[2]
        waiting = make_waiting(pool, slot)
        item = Item(modality=Modality.IMAGE, precomputed_embeddings=torch.zeros(3, 4), offsets=[(0, 2)])
        output = schedule.MultimodalProcessorOutput(mm_items=[item])
        waiting._bind_pool_slot_to_mm_inputs(output)
        replacement = Inputs(mm_items=output.mm_items)
        del output
        gc.collect()
        self.assertIsNone(pool.try_alloc(256))
        self.assertIn("_hcu_pool_slot_leases", item.__dict__)
        self.assertNotIn("_hcu_pool_slot_leases", item.model_specific_data)
        del item, replacement
        gc.collect()
        self.assertIsNotNone(pool.try_alloc(256))

    def test_lease_does_not_change_msgspec_wire(self):
        pool = make_pool()
        slot = pool.try_alloc(256)[2]
        item = Item(modality=Modality.IMAGE, offsets=[(0, 2)], precomputed_embeddings=[[1]*4]*3)
        encode = lambda: msgspec.msgpack.encode(item)
        before = encode()
        waiting = make_waiting(pool, slot)
        waiting._bind_pool_slot_to_mm_inputs(Inputs(mm_items=[item]))
        item.keep_device_embedding = False
        self.assertEqual(encode(), before)
        waiting.release_resources()
        waiting.release_resources()
        self.assertIsNotNone(pool.try_alloc(256))

    def test_chunk_consumption_and_abort_wait_for_all_streams(self):
        pool = make_pool()
        slot = pool.try_alloc(256)[2]
        waiting = make_waiting(pool, slot)
        item = Item(modality=Modality.IMAGE, offsets=[(1, 3)], precomputed_embeddings=torch.zeros(3, 4))
        inputs = Inputs(mm_items=[item])
        waiting._bind_pool_slot_to_mm_inputs(inputs)
        lease = item.__dict__["_hcu_pool_slot_leases"][0]
        first, second = Event(), Event()
        lease.mark_used(first, 0)
        lease.mark_used(second, 1)
        encoder_pool.release_consumed_pool_slots([inputs], [0], [3])
        self.assertTrue(lease._finalizer.alive)
        encoder_pool.release_consumed_pool_slots([inputs], [3], [1])
        waiting.release_resources()
        first.ready = True
        pool.release(slot)
        self.assertIsNone(pool.try_alloc(256))
        second.ready = True
        self.assertIsNotNone(pool.try_alloc(256))

    def test_deferred_slot_wakes_blocking_allocator(self):
        pool = make_pool()
        slot = pool.try_alloc(256)[2]
        event = Event()
        pool.release(slot, ready_event=event)
        result = []
        thread = threading.Thread(target=lambda: result.append(pool.alloc(256, timeout=1)))
        thread.start()
        time.sleep(0.08)
        self.assertFalse(result)
        event.ready = True
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsNotNone(result[0])

    def test_cp_remaps_before_sharding_and_restores_after_failure(self):
        ids = torch.tensor([1, 1_000_001, 2, 1_000_002])
        batch = S(input_ids=ids, positions=torch.arange(4), mm_inputs=[Inputs(mm_items=[object()])], forward_mode=S(is_target_verify=lambda: False))
        embeddings = torch.arange(16).reshape(4, 4).float()
        owner = S(config=S(model_type="deepseek_v41", image_token_id=9), supports_mm_embed=True,
                  _prepare_mm_embeddings=lambda values, fb: embeddings, pp_group=S(is_last_rank=True))
        native_cp = native("model_executor/runner/eager_runner.py")
        seen = []

        @contextmanager
        def shard(values, positions, fb, model_ids):
            seen.append(model_ids.tolist())
            fb.input_ids = model_ids[::2]
            yield values[::2], positions[::2], model_ids[::2]

        native_cp.cp_shard_model_inputs = shard
        native_cp.cp_gather_after_forward = lambda values, fb, stream: values.repeat_interleave(2, dim=0)
        native_cp.torch = S(cuda=S(current_stream=lambda: object()))
        owner.model = lambda *args, **kwargs: ((embeddings[::2], embeddings[::2] + 1), [embeddings[::2] + 2])
        owner.logits_from_body_output = lambda model_ids, output, fb: (model_ids, output)
        runner = S(model_runner=S(model=owner))
        result = cp.around_execute_extend_cp(lambda *args: self.fail(), runner, batch, {})
        self.assertEqual(seen, [[1, 9, 2, 9]])
        self.assertIs(batch.input_ids, ids)
        self.assertEqual(result[1][0][0].shape, (4, 4))
        self.assertEqual(result[1][1][0].shape, (4, 4))
        owner.model = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("body failure"))
        with self.assertRaisesRegex(RuntimeError, "body failure"):
            cp.around_execute_extend_cp(lambda *args: self.fail(), runner, batch, {})
        self.assertIs(batch.input_ids, ids)
        batch.forward_mode.is_target_verify = lambda: True
        owner.get_input_embeddings = lambda: lambda ids: embeddings
        self.assertIs(cp.prepare_cp_inputs(owner, batch)[0], ids)

    def test_role_constructor_uses_host_instance_and_excludes_lm_on_encoder(self):
        body = ast.parse((ROOT / "hcu_sglang/models/deepseek/current_v4/execution/core.py").read_text(encoding="utf-8"))
        cls = next(node for node in body.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4ForCausalLM")
        constructor = next(node for node in cls.body if getattr(node, "name", None) == "__init__")
        topology = next(node for node in body.body if getattr(node, "name", None) == "_supports_v41_vision_topology")
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), topology, constructor], type_ignores=[])
        ast.fix_missing_locations(code)
        Host = type("DeepseekV4ForCausalLM", (torch.nn.Module,), {})
        pp = S(world_size=1, is_last_rank=True)
        parallel = S(tp_size=1, attn_cp_size=1, pp_group=pp, enable_dp_lm_head=False)
        disagg = S(disaggregation_mode="null")
        calls = []
        model_cls = next(node for node in body.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekV4Model")
        model_init = next(node for node in model_cls.body if getattr(node, "name", None) == "__init__")
        hasher_node = next(node for node in model_init.body if isinstance(node, ast.If) and ast.unparse(node.test) == "self.engram_layout is not None")
        hasher_code = compile(ast.Module(body=[hasher_node], type_ignores=[]), "actual-engram-constructor", "exec")

        class Body(torch.nn.Module):
            start_layer = 0
            end_layer = 1
            layers = []

            def __init__(self, config, *args, **kwargs):
                super().__init__()
                calls.append("lm")
                self.engram_layout = object()
                exec(hasher_code, dict(EngramHasher=S(from_config=lambda cfg, layout, **kw: S(**kw)),
                                       supports_mm=encoder.supports_mm), dict(self=self, config=config))

        namespace = dict(nn=torch.nn, torch=torch, NativeDeepseekV4ForCausalLM=Host, _is_hcu=True,
                         _is_hip=False, _is_cuda=False, validate_roles=encoder.validate_roles, supports_mm=encoder.supports_mm,
                         logger=logging.getLogger(__name__),
                         get_disagg=lambda: disagg, get_parallel=lambda: parallel,
                         is_dsa_prefill_cp_round_robin_split=lambda: True,
                         wo_a_fp8_gemm_enabled=lambda cfg: False,
                         get_moe_a2a_backend=lambda: S(is_none=lambda: False, is_deepep=lambda: True,
                                                       is_megamoe=lambda: False),
                         SimpleNamespace=S, ViT=lambda cfg: torch.nn.Identity(), Aligner=lambda cfg: torch.nn.Identity(),
                         LazyValue=lambda fn: fn, DeepseekV4Model=Body, add_prefix=lambda name, prefix: name,
                         ParallelLMHead=lambda *args, **kw: torch.nn.Identity(), channelwise_int8=S(enabled=lambda *args: False),
                         channelwise_fp8=S(configure_checkpoint=lambda *args: None, enabled=lambda *args: False),
                         LogitsProcessor=lambda cfg: object(), get_attn_tp_context=lambda: S(init_context=lambda *args, **kwargs: None),
                         is_dsa_enable_prefill_cp=lambda: False)
        module("sglang.kernels.ops.attention.deepseek_v4_rope").set_batched_rope = lambda enabled: None
        exec(compile(code, "actual-causal-constructor", "exec"), namespace)
        Host.__init__ = namespace["__init__"]
        Host.determine_num_fused_shared_experts = lambda self: None
        encoder_vit = module("hcu_sglang.multimodal.dsv41.vit")
        class FixtureVision(torch.nn.Identity):
            def __init__(self, *args):
                super().__init__()
                self.warmup_calls = 0

            def warmup_cuda_graphs(self):
                self.warmup_calls += 1

        encoder_vit.ViT = FixtureVision
        encoder_vit.Aligner = lambda args: torch.nn.Identity()
        for role in ("encoder", "language", "decode", "prefill", "text_only"):
            disagg.disaggregation_mode = (
                "decode" if role == "decode" else
                "prefill" if role in ("prefill", "text_only") else "null"
            )
            parallel.attn_cp_size = 8 if disagg.disaggregation_mode == "prefill" else 1
            config = S(model_type="deepseek_v41", encoder_only=role == "encoder", language_only=role == "language",
                       language_model_only=role == "text_only",
                       vision_n_layers=1, image_token_id=9, hidden_size=4, vocab_size=16, tie_word_embeddings=False, q_lora_rank=2)
            owner = Host(config)
            self.assertEqual(owner.model is None, role == "encoder")
            self.assertEqual(owner.vision is not None, role in ("encoder", "prefill"))
            self.assertEqual(owner.supports_mm_embed, role != "decode" and role != "text_only")
            if role in ("language", "decode"):
                self.assertEqual(config.vision_n_layers, 0)
                self.assertEqual(owner.model.engram_hasher.image_token_id, 9, role)
            if role == "prefill":
                self.assertEqual(config.vision_n_layers, 1)
                self.assertEqual(owner.model.engram_hasher.image_token_id, 9)
        self.assertEqual(calls, ["lm"] * 4)
        supports_topology = namespace["_supports_v41_vision_topology"]
        self.assertTrue(supports_topology())
        with patch.dict(namespace, is_dsa_prefill_cp_round_robin_split=lambda: False):
            self.assertFalse(supports_topology())
        for name in ("none", "deepep", "megamoe", "other"):
            backend = S(is_none=lambda: name == "none", is_deepep=lambda: name == "deepep",
                        is_megamoe=lambda: name == "megamoe")
            with self.subTest(backend=name), patch.dict(namespace, get_moe_a2a_backend=lambda: backend):
                self.assertEqual(supports_topology(), name != "other")
                if name != "other":
                    config = S(model_type="deepseek_v41", encoder_only=False, language_only=False,
                               vision_n_layers=1, image_token_id=9, hidden_size=4, vocab_size=16,
                               tie_word_embeddings=False, q_lora_rank=2)
                    owner = Host(config)
                    self.assertIsNotNone(owner.vision)
                    self.assertEqual(owner.model.engram_hasher.image_token_id, 9)
        pp.world_size = 2
        self.assertFalse(supports_topology())
        pp.world_size = parallel.attn_cp_size = 1
        disagg.disaggregation_mode = "null"
        for config in (S(model_type="deepseek_v4", vision_n_layers=0),
                       S(model_type="deepseek_v41", vision_n_layers=0, language_model_only=True)):
            self.assertIsNone(Body(config).engram_hasher.image_token_id)
        selected_methods = [node for node in cls.body if getattr(node, "name", None) in ("get_input_embeddings", "set_dspark_layers_to_capture", "forward", "post_load_weights", "_prewarm_mhc_kernels", "load_weights", "wants_prefill_autotune", "autotune_prefill_kernels", "precompile_kernels_after_loading")]
        code.body = [code.body[0], *selected_methods]
        exec(compile(code, "actual-causal-lifecycle", "exec"), namespace)
        for method in selected_methods:
            setattr(Host, method.name, namespace[method.name])
        enc = Host(S(model_type="deepseek_v41", encoder_only=True, vision_n_layers=1, hidden_size=4))
        self.assertFalse(enc.wants_prefill_autotune())
        self.assertEqual(enc.autotune_prefill_kernels(4, dtype=torch.float32), 0)
        self.assertIsNone(enc.post_load_weights())
        self.assertEqual(enc.vision.warmup_calls, 1)
        self.assertIsNone(enc.post_load_weights(is_nextn=True))
        self.assertEqual(enc.vision.warmup_calls, 1)
        with patch.object(encoder, "load_encoder_weights", return_value={"vision.weight"}) as weight_loader:
            self.assertEqual(enc.load_weights([]), {"vision.weight"})
            weight_loader.assert_called_once_with(enc, [])
        self.assertEqual(enc.vision.warmup_calls, 2)
        with patch.object(encoder, "load_encoder_weights", side_effect=ValueError("missing weights")):
            with self.assertRaisesRegex(ValueError, "missing weights"):
                enc.load_weights([])
        self.assertEqual(enc.vision.warmup_calls, 2)
        self.assertIsNone(enc._prewarm_mhc_kernels())
        self.assertIsNone(enc.precompile_kernels_after_loading())
        with self.assertRaises(ValueError):
            enc.set_dspark_layers_to_capture([1])
        with self.assertRaises(ValueError):
            enc.forward(None, None, None)
        with self.assertRaises(AttributeError):
            enc.get_input_embeddings()
        from hcu_sglang.utils import detection
        proxy = types.ModuleType("epd_causal_methods")
        hook_names = ("__init__", "pad_input_ids", "set_dspark_layers_to_capture", "prepare_language_model_inputs", "forward", "post_load_weights", "_prewarm_mhc_kernels", "load_weights", "get_image_feature", "_prepare_mm_embeddings", "get_input_embeddings", "wants_prefill_autotune", "autotune_prefill_kernels", "precompile_kernels_after_loading")
        for node in cls.body:
            if getattr(node, "name", None) in (*hook_names, "preprocess_mm_for_encoder", "logits_from_body_output", "post_ipc_weight_load"):
                code.body = [code.body[0], node]
                exec(compile(code, "actual-hook-methods", "exec"), namespace)
                setattr(proxy, node.name, namespace[node.name])
        implementation = type("Implementation", (), {name: getattr(proxy, name) for name in (*hook_names, "preprocess_mm_for_encoder", "logits_from_body_output", "post_ipc_weight_load")})
        host_module = module("sglang.srt.models.deepseek_v4")
        host_module.DeepseekV4ForCausalLM = Host
        for name in hook_names:
            if not hasattr(Host, name):
                setattr(Host, name, lambda *args, **kwargs: None)
        core_name = "hcu_sglang.models.deepseek.current_v4.execution.core"
        methods_name = "hcu_sglang.models.deepseek.deepseek_v4.methods.causal_lm"
        registry = registry_module.HookRegistry
        registry.reset()
        with patch.dict(sys.modules, {core_name: S(DeepseekV4ForCausalLM=implementation), methods_name: proxy}), patch.object(detection, "is_hcu", return_value=True):
            from hcu_sglang.models.deepseek.deepseek_v4.hooks import causal_lm
            self.assertEqual(causal_lm.register_hooks(), len(hook_names) + 1)
            registry.apply_hooks()
            self.assertEqual(len(registry._patched), len(hook_names))
            hooked_encoder = Host(S(model_type="deepseek_v41", encoder_only=True, vision_n_layers=1, hidden_size=4))
            self.assertIsNone(hooked_encoder.model)
            self.assertTrue(hasattr(hooked_encoder, "preprocess_mm_for_encoder"))
            self.assertFalse(hooked_encoder.wants_prefill_autotune())
        for changes in (dict(encoder_only=True, language_only=True), dict(encoder_only=True, model_type="deepseek_v4"), dict(language_only=True, language_model_only=True)):
            config = S(model_type="deepseek_v41", vision_n_layers=1, **{key: value for key, value in changes.items() if key != "model_type"})
            config.model_type = changes.get("model_type", config.model_type)
            with self.assertRaises(ValueError):
                encoder.validate_roles(config)

    def test_encoder_weight_filter_is_strict(self):
        class Owner(torch.nn.Module):
            config = S(num_hidden_layers=1)
            remap_weight_name_to_dpsk_hf_format = staticmethod(lambda name, **kw: name)

            def __init__(self):
                super().__init__()
                self.image_start = torch.nn.Parameter(torch.zeros(4))

        owner = Owner()
        encoder.load_encoder_weights(owner, [("model.layers.0.weight", torch.ones(2)), ("image_start", torch.ones(4))])
        torch.testing.assert_close(owner.image_start, torch.ones(4))
        with self.assertRaisesRegex(ValueError, "Missing"):
            encoder.load_encoder_weights(owner, [])
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            encoder.load_encoder_weights(owner, [("vision.missing", torch.ones(4))])

    def test_staging_invalid_and_unmapped_pages(self):
        spec = importlib.util.spec_from_file_location("epd_staging", ROOT / "hcu_sglang/mem_cache/cp_cache_layer_split/staging.py")
        staging = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(staging)
        active = unwrap(staging.build_active_pages_mask)(torch.tensor([-1, 0, 7, 8, 99]), 2, 4)
        self.assertEqual(active.tolist(), [1, 0, 0, 1])
        indices = torch.tensor([-3, 0, 2, 7, 8, 99])
        remapped = unwrap(staging.remap_indices_to_staging)(indices, torch.tensor([3, 0]), 2, 4)
        self.assertEqual(remapped.tolist(), [-3, 2, -1, 1, -1, -1])
        pages = unwrap(staging.remap_page_table_to_staging)(torch.tensor([-2, 0, 1, 3, 4]), torch.tensor([3, 0]), 4)
        self.assertEqual(pages.tolist(), [-2, 1, -1, 0, -1])

    def test_graph_policy_rejects_mm_before_replay_admission(self):
        target = types.ModuleType("graph_policy")
        tree = ast.parse((ROOT / "hcu_sglang/prefill_graph_runner.py").read_text(encoding="utf-8"))
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and any(getattr(child, "name", None) == "can_replay_locally" for child in node.body))
        function = next(node for node in owner.body if getattr(node, "name", None) == "can_replay_locally")
        function.decorator_list = []
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function], type_ignores=[])
        ast.fix_missing_locations(code)
        exec(compile(code, "graph-policy", "exec"), target.__dict__)
        import inspect
        kwargs = {name: False for name, parameter in inspect.signature(target.can_replay_locally).parameters.items() if name != "self" and parameter.default is parameter.empty}
        kwargs["contains_mm_inputs"] = True
        self.assertFalse(target.can_replay_locally(S(is_dsv41_model=True), **kwargs))

    def test_architecture_alias_preserves_other_models(self):
        processors = module("sglang.srt.multimodal.processors.deepseek_v41")
        processors.DeepseekV41ImageProcessor = Processor
        config = S(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"])
        self.assertIs(epd.around_processor_cls(lambda *args: None, config), Processor)
        existing = object()
        self.assertIs(epd.around_processor_cls(lambda *args: existing, config), existing)
        config.model_type = "other"
        self.assertIsNone(epd.around_processor_cls(lambda *args: None, config))

    def test_epd_registration_applies_all_targets_and_keeps_cpu_gate(self):
        from hcu_sglang.utils import detection
        model = module("sglang.srt.models.deepseek_v4")
        Host = type("DeepseekV4ForCausalLM", (torch.nn.Module,), {})
        model.DeepseekV4ForCausalLM = Host
        base = native("multimodal/processors/base_processor.py")
        tree = ast.parse((OFFICIAL / "multimodal/processors/base_processor.py").read_text(encoding="utf-8"))
        base_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BaseMultimodalProcessor")
        base_class.bases = []
        base_class.body = [node for node in base_class.body if getattr(node, "name", None) in ("get_mm_data", "get_validated_mm_data", "_validate_precomputed_embedding_layout")]
        code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), base_class], type_ignores=[])
        ast.fix_missing_locations(code)
        exec(compile(code, "actual-base-processor", "exec"), base.__dict__)
        native_processor = native("multimodal/processors/deepseek_v41.py")
        native_processor.DeepseekV41ImageProcessor = type("DeepseekV41ImageProcessor", (base.BaseMultimodalProcessor,), {})
        processor_registry = native("managers/multimodal_processor.py")
        processor_registry.get_mm_processor_cls = lambda *args: None
        preprocessor = native("disaggregation/encoder/preprocessor.py")
        preprocessor.EncoderPreprocessor = type("EncoderPreprocessor", (), {
            "_process_image_items": lambda *args: None, "get_num_tokens": lambda *args: None,
        })
        pd_hook = native("arg_groups/pd_disaggregation_hook.py", ["handle_encoder_disaggregation"])
        eager = native("model_executor/runner/eager_runner.py")
        eager.EagerRunner = type("EagerRunner", (), {"_execute_extend_cp": lambda *args: None})
        overrides = module("sglang.srt.arg_groups.overrides")
        overrides.declare_resolution = lambda seed, owner, **kwargs: vars(seed).update(kwargs)
        overrides.model_config_of = lambda seed: S(hf_config=seed.hf_config)
        overrides.resolving_view = lambda seed: seed
        module("sglang.srt.arg_groups.model_hook").handle_language_model_only = lambda seed: None
        module("sglang.srt.arg_groups.validation_hook").validate_ib_devices = lambda devices: devices
        module("sglang.srt.server_args").resolve_encoder_transfer_backend = lambda *args: "zmq_to_scheduler"
        registry = registry_module.HookRegistry
        registry.reset()
        with patch.object(detection, "is_hcu", return_value=False):
            epd.register_hooks()
        self.assertFalse(registry._hooks)
        with patch.object(detection, "is_hcu", return_value=True):
            epd.register_hooks()
        targets = set(registry._hooks)
        registry.apply_hooks()
        self.assertEqual(registry._patched, targets)
        contract = __import__("json").loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(encoding="utf-8"))
        self.assertTrue(targets <= set(contract["expected_hook_targets"]), targets - set(contract["expected_hook_targets"]))
        owner = native_processor.DeepseekV41ImageProcessor()
        owner.hf_config = S(model_type="deepseek_v41", hidden_size=4)
        owner.image_token_id = 9
        output = owner.get_validated_mm_data([9], {Modality.IMAGE: torch.zeros(5, 4)}, img_grid_thw=[[1, 2]])
        self.assertEqual(output.input_ids, [9]*5)
        with patch.object(detection, "is_hcu", return_value=True):
            config = S(enable_prefix_mm_cache=False, encoder_only=True, language_only=False,
                       disaggregation_mode="null", encoder_urls=[], disaggregation_transfer_backend="zmq",
                       encoder_transfer_backend="zmq_to_scheduler", pp_size=1, tp_size=1,
                       hf_config=S(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41"))
            pd_hook.handle_encoder_disaggregation(config)
            for key, value in (("language_only", True), ("disaggregation_mode", "prefill"), ("pp_size", 2), ("tp_size", 2)):
                prior = getattr(config, key)
                setattr(config, key, value)
                with self.assertRaises(ValueError):
                    pd_hook.handle_encoder_disaggregation(config)
                setattr(config, key, prior)


class ErrorProtocolTests(unittest.TestCase):
    def setUp(self):
        encoder_errors.resolve_method.cache_clear()
        conditions.clear()
        server.meta_registry = S(_rid_to_meta={}, _touch=lambda rid: None)
        server.meta_registry.publish = types.MethodType(encoder_errors.resolve_method(server.__name__, "publish"), server.meta_registry)

        async def wait(rid):
            return server.meta_registry._rid_to_meta.get(rid)

        server.meta_registry.wait = wait
        self.released = []

        async def release(rid, **kwargs):
            self.released.append((rid, kwargs))

        self.enc = S(transfer_backend="mooncake", release_request=release, encode_dispatch_lock=asyncio.Lock())
        async def dispatched(enc, request, modality):
            return await enc.encode(**request)
        runtime._run_dispatched_encode = dispatched
        http.encoder = self.enc
        http.dp_dispatcher = None

    def test_metadata_rejects_invalid_fields_before_wait_or_dispatch(self):
        meta = dict(embedding_size=8, embedding_len=2, embedding_dim=4)
        server.meta_registry._rid_to_meta["ok"] = meta
        for dispatcher in (None, S()):
            http.dp_dispatcher = dispatcher
            encoder_errors.resolve_method.cache_clear()
            with TestClient(http.app) as client:
                for data, field in (
                    ({"part_idx": 0}, "req_id"),
                    ({"req_id": "", "part_idx": 0}, "req_id"),
                    ({"req_id": "ok"}, "part_idx"),
                    ({"req_id": "ok", "part_idx": -1}, "part_idx"),
                    ({"req_id": "ok", "part_idx": False}, "part_idx"),
                ):
                    with self.subTest(data=data, dp=dispatcher is not None):
                        response = client.post("/scheduler_receive_meta_data", json=data)
                        self.assertEqual(response.status_code, 400)
                        self.assertEqual(response.json()["status"], "error")
                        self.assertIn(field, response.json()["message"])
                        self.assertEqual(response.json()["req_id"], data.get("req_id"))
                if dispatcher is None:
                    data = {"req_id": "ok", "part_idx": 0}
                    response = client.post("/scheduler_receive_meta_data", json=data)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {**meta, **data})

    def test_http_encode_metadata_and_dp_errors_keep_status(self):
        cases = (
            (ValueError("bad media"), 400, "bad media", "bad media"),
            (NotImplementedError("video"), 400, "video", "video"),
            (TypeError("private encoder path"), 500, "Internal encoder error", "Internal encoder error"),
            (TimeoutError("slow"), 504, "encoder batch timed out", "slow"),
            (server.MMError("busy", 503), 503, "busy", "busy"),
            (server.MMError("public status 500", 500), 500, "public status 500", "public status 500"),
        )
        for error, expected, message, worker_message in cases:
            with self.subTest(error=error):
                async def encode(**kwargs):
                    raise error

                self.enc.encode = encode
                encoder_errors.resolve_method.cache_clear()
                with TestClient(http.app) as client:
                    request = {"req_id": str(expected), "modality": "image", "mm_items": ["image"], "num_parts": 1, "part_idx": 0}
                    response = client.post("/encode", json=request)
                    self.assertEqual(response.status_code, expected, response.text)
                    self.assertEqual(response.json(), {"status": "error", "message": message, "req_id": str(expected)})
                    response = client.post("/scheduler_receive_meta_data", json=request)
                    self.assertEqual(response.status_code, expected, response.text)
                    self.assertEqual(response.json()["message"], message)
                self.assertEqual(server.meta_registry._rid_to_meta[str(expected)]["error_code"], expected)
                sent = []

                async def send(socket, envelope):
                    sent.append(envelope)

                runtime.async_sock_send = send
                runtime.wrap_as_pickle = lambda envelope: envelope
                encoder_errors.resolve_method.cache_clear()
                asyncio.run(runtime._dp_worker_handle_request(self.enc, None, None, asyncio.Lock(), 0, dict(request), "encode"))
                self.assertEqual(sent[0]["_error_code"], expected)
                self.assertEqual(sent[0]["_error"], worker_message)

                async def dispatch(request):
                    return sent[0]

                with patch.object(http, "dp_dispatcher", S(dispatch=dispatch)):
                    encoder_errors.resolve_method.cache_clear()
                    with TestClient(http.app) as client:
                        response = client.post("/encode", json=request)
                        self.assertEqual(response.status_code, expected, response.text)
                        self.assertEqual(response.json()["message"], worker_message)
        self.assertEqual(len(self.released), 12)

    def test_staged_unexpected_error_is_generic_in_payload_and_http(self):
        enc = server.MMEncoder()
        enc.rank = 0
        staged = []
        enc._stage_embedding = staged.append
        internal_details = "private staged encoder path"

        async def encode(**kwargs):
            try:
                raise RuntimeError(internal_details)
            except RuntimeError as exc:
                return enc._stage_errors([kwargs], Modality.IMAGE, exc)[0]

        self.enc.encode = encode
        request = {"req_id": "staged", "modality": "image", "mm_items": ["image"], "num_parts": 1, "part_idx": 0}
        with self.assertLogs(server.logger, logging.ERROR) as logs, TestClient(http.app) as client:
            response = client.post("/encode", json=request)
            self.assertEqual(response.status_code, 500, response.text)
            self.assertEqual(response.json()["message"], "Internal encoder error")
            response = client.post("/scheduler_receive_meta_data", json=request)
            self.assertEqual(response.status_code, 500, response.text)
            self.assertEqual(response.json()["message"], "Internal encoder error")
        self.assertEqual(staged[0].error_msg, "Internal encoder error")
        self.assertIn(internal_details, "\n".join(logs.output))

    def test_batched_error_code_and_success_metadata(self):
        async def encode(**kwargs):
            return 0, 0, 0, "bad batch", 400

        self.enc.encode = encode
        request = {"req_id": "batch", "modality": "image", "mm_items": ["image"], "num_parts": 1, "part_idx": 0}
        with TestClient(http.app) as client:
            self.assertEqual(client.post("/encode", json=request).status_code, 400)
            self.assertEqual(client.post("/scheduler_receive_meta_data", json=request).status_code, 400)
        async def encode(**kwargs):
            return 64, 4, 4, None, None

        self.enc.encode = encode
        with TestClient(http.app) as client:
            self.assertEqual(client.post("/encode", json=request).status_code, 200)
            response = client.post("/scheduler_receive_meta_data", json=request)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["embedding_size"], 64)

    def test_registry_publishes_status_before_notifying(self):
        async def run():
            registry = server.EncoderMetaRegistry(wait_timeout=1, sweep_timeout=10)
            registry._ensure_sweeper = lambda: None
            registry.publish = types.MethodType(encoder_errors.resolve_method(server.__name__, "publish"), registry)
            waiter = asyncio.create_task(registry.wait("race"))
            await asyncio.sleep(0)
            await registry.publish("race", 0, 0, 0, error="bad", error_code=400)
            self.assertEqual((await waiter)["error_code"], 400)

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main(verbosity=2)
