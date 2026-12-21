from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = Path(os.environ["SGLANG_ENCODER_OFFICIAL_ROOT"]) / "python/sglang/srt"
sys.path.insert(0, str(ROOT))


def module(name, **values):
    result = sys.modules.get(name)
    if result is None:
        result = ModuleType(name)
        result.__path__ = []
        sys.modules[name] = result
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(module(parent), child, result)
    result.__dict__.update(values)
    return result


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(module(parent), child, result)
    return result


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(nodes) == len(names), names
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), "exec"), namespace)


class Projection(nn.Module):
    def __init__(self, input_size=None, output_size=None, hidden_size=None, head_size=None, total_num_heads=None, total_num_kv_heads=None, bias=True, **kwargs):
        super().__init__()
        width = (total_num_heads + 2 * total_num_kv_heads) * head_size if hidden_size is not None else output_size
        self.linear = nn.Linear(hidden_size if hidden_size is not None else input_size, width, bias=bias)

    def forward(self, x):
        return self.linear(x), None


class SegmentAttention(nn.Module):
    def __init__(self, head_dim, **kwargs):
        super().__init__()
        self.scale = head_dim ** -0.5

    def forward(self, q, k, v, forward_metadata, **kwargs):
        result = torch.empty_like(q)
        bounds = forward_metadata.cu_seqlens.tolist()
        for start, end in zip(bounds, bounds[1:]):
            scores = torch.einsum("thd,shd->hts", q[start:end].float(), k[start:end].float()) * self.scale
            result[start:end] = torch.einsum("hts,shd->thd", scores.softmax(-1), v[start:end].float()).to(q.dtype)
        return result


class NativeOp(nn.Module):
    def forward(self, *args, **kwargs):
        return self._forward_method(*args, **kwargs)


def fixture():
    import hcu_sglang
    module("sglang.srt")
    environ = load("sglang.srt.environ", OFFICIAL / "environ.py")
    for relative, expected in {
        "environ.py": "80017ce7326d2af4d331518f1c3a3d24f1a379c8193f59b2ffabd54017c21441",
        "layers/attention/vision.py": "a36f4c196bbcaa0c5389917671e0c445f25daa8cbbf6cb42ad1447c23e1a1427",
        "layers/layernorm.py": "98072d836e0c77312058521ee1015c80177b2c370da7408fd066eec61015ff21",
    }.items():
        if hashlib.sha256((OFFICIAL / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Fixed official source drift: {relative}")
    from hcu_sglang.utils import detection
    with patch.object(detection, "is_hcu", return_value=False):
        load("hcu_sglang.environ", ROOT / "hcu_sglang/environ.py").register_envs()
    norm_ns = dict(torch=torch, nn=nn, BaseFusedOp=NativeOp, _use_aiter=False)
    tree = ast.parse((OFFICIAL / "layers/layernorm.py").read_text(encoding="utf-8"))
    norm = next(node for node in tree.body if getattr(node, "name", None) == "RMSNorm")
    norm.body = [node for node in norm.body if getattr(node, "name", None) in {"__init__", "forward_native"}]
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), norm], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), "host-norm", "exec"), norm_ns)
    module("sglang.srt.layers.layernorm", RMSNorm=norm_ns["RMSNorm"])
    vision_ns = dict(torch=torch, nn=nn, F=F, math=math, lru_cache=lru_cache,
                     dataclasses=__import__("dataclasses"),
                     dist_utils=S(divide=lambda a, b: a // b),
                     get_parallel=lambda: S(attn_tp_size=1, attn_tp_rank=0),
                     get_mm=lambda: S(mm_attention_backend="triton_attn"),
                     get_exec=lambda: S(deterministic=S(rl_on_policy_target=None)),
                     print_info_once=lambda *args: None,
                     reject_attn_tp_shard_with_tp_reduce=lambda *args, **kwargs: None,
                     add_prefix=lambda name, prefix: name,
                     QKVParallelLinear=Projection, ColumnParallelLinear=Projection, RowParallelLinear=Projection,
                     QKV_BACKEND_IMPL={"triton_attn": SegmentAttention},
                     STRIDED_QKV_BACKENDS=frozenset({"triton_attn"}))
    definitions(OFFICIAL / "layers/attention/vision.py", {"VisionAttentionMetadata", "prepare_vision_attention_metadata", "VisionAttention", "VisionSdpaAttention"}, vision_ns)
    vision_ns["QKV_BACKEND_IMPL"]["sdpa"] = vision_ns["VisionSdpaAttention"]
    Host = vision_ns["VisionAttention"]
    Host._determine_attention_backend = lambda self, backend: "triton_attn"
    vision_module = module("sglang.srt.layers.attention.vision", **{name: vision_ns[name] for name in ["VisionAttention", "VisionAttentionMetadata", "prepare_vision_attention_metadata", "STRIDED_QKV_BACKENDS"]})
    class SiluAndMul(nn.Module):
        def forward(self, x):
            gate, up = x.chunk(2, dim=-1)
            return F.silu(gate) * up
    module("sglang.srt.layers.activation", SiluAndMul=SiluAndMul)
    module("triton", jit=lambda fn: fn, next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    module("triton.language", constexpr=int)
    module("sglang.srt.model_executor.runner_utils.pool", get_or_create_global_graph_memory_pool=lambda device: None,
           get_or_create_global_graph_capture_stream=lambda: None,
           graph_pool_capture_scope=nullcontext, graph_pool_replay_scope=nullcontext)
    module("sglang.srt.managers.schedule_batch", CudaIpcTensorTransportProxy=type("Proxy", (), {}))
    module("sglang.srt.multimodal.deepseek_v41_image_processing", GPU_PLAN_KEY="gpu_plan", materialize_image_gpu=lambda pixels, plan: pixels)
    with patch.object(detection, "is_hcu", return_value=False):
        vit = load("hcu_sglang.multimodal.dsv41.vit", ROOT / "hcu_sglang/multimodal/dsv41/vit.py")
    graph = load("hcu_sglang.multimodal.dsv41.vit_graph", ROOT / "hcu_sglang/multimodal/dsv41/vit_graph.py")
    encoder = load("hcu_sglang.multimodal.dsv41.encoder", ROOT / "hcu_sglang/multimodal/dsv41/encoder.py")
    return environ, vit, graph, encoder, vision_module


class EncoderOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env, cls.vit, cls.graph, cls.encoder, cls.vision_module = fixture()

    def setUp(self):
        torch.manual_seed(47)
        self.args = S(vision_dim=16, vision_n_heads=2, vision_inter_dim=24, vision_patch_size=1,
                      vision_n_layers=2, vision_rope_theta=10000, vision_downsample_ratio=2, dim=12)

    def test_real_host_constructor_admits_only_supported_strides(self):
        fused = self.vit.Attention(self.args, fused=True)
        native = self.vit.Attention(self.args, fused=False)
        self.assertTrue(fused.pass_strided_qkv)
        self.assertFalse(native.pass_strided_qkv)
        self.assertIsInstance(fused, self.vision_module.VisionAttention)

    def test_packed_tower_matches_separate_images_and_isolates_attention(self):
        tower = self.vit.ViT(self.args).eval()
        grids = [(2, 3), (3, 1)]
        first, second = torch.randn(6, 3, 1, 1), torch.randn(3, 3, 1, 1)
        with torch.no_grad():
            packed = tower.forward_packed(torch.cat([first, second]), grids)
            reference = torch.cat([tower(first, 2, 3), tower(second, 3, 1)])
            changed = tower.forward_packed(torch.cat([first, second + 7]), grids)
        torch.testing.assert_close(packed, reference, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(changed[:6], packed[:6], atol=2e-6, rtol=2e-6)
        self.assertFalse(torch.equal(changed[6:], packed[6:]))

    def test_sdpa_isolates_images_in_eager_forward(self):
        envs = self.env.envs
        with (
            envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True),
            patch.object(
                self.vision_module.VisionAttention, "_determine_attention_backend",
                return_value="sdpa",
            ),
        ):
            tower = self.vit.ViT(self.args).eval()
        grids = [(2, 3), (3, 1)]
        first, second = torch.randn(6, 3, 1, 1), torch.randn(3, 3, 1, 1)
        with torch.inference_mode():
            expected = torch.cat([tower(first, 2, 3), tower(second, 3, 1)])
            packed = tower.forward_packed(torch.cat([first, second]), grids)
            changed = tower.forward_packed(torch.cat([first, second + 7]), grids)
        torch.testing.assert_close(packed, expected, atol=0, rtol=0)
        torch.testing.assert_close(changed[:6], packed[:6], atol=0, rtol=0)
        self.assertFalse(torch.equal(changed[6:], packed[6:]))
        self.assertFalse(tower.cuda_graph_enabled)

    def test_aligner_packing_preserves_odd_grid_padding_and_order(self):
        aligner = self.vit.Aligner(self.args)
        images = [torch.randn(6, 16), torch.randn(3, 16)]
        actual = aligner.forward_packed(torch.cat(images), [(2, 3), (3, 1)])
        for value, image, (h, w) in zip(actual, images, [(2, 3), (3, 1)]):
            r = 2
            padded = F.pad(image.view(h, w, -1).permute(2, 0, 1), (0, -w % r, 0, -h % r))
            down = F.unfold(padded.unsqueeze(0), r, stride=r).squeeze(0).T
            expected = aligner.w2(F.gelu(aligner.w1(down)))
            torch.testing.assert_close(value, expected)

    def test_residual_rounding_and_cpu_fused_fallback(self):
        for dtype in [torch.float32, torch.bfloat16]:
            for fused in [False, True]:
                norm = self.vit._VisionRMSNorm(16, fused=fused)
                x, residual = torch.randn(5, 16).to(dtype), torch.randn(5, 16).to(dtype)
                result, summed = norm.forward_add(x, residual)
                expected_sum = x + residual
                expected = expected_sum.float() * torch.rsqrt(expected_sum.float().square().mean(-1, keepdim=True) + 1e-6)
                torch.testing.assert_close(result, expected.to(dtype), rtol=0, atol=0)
                torch.testing.assert_close(summed, expected_sum, rtol=0, atol=0)

    def test_residual_tower_matches_original_add_then_norm_order(self):
        tower = self.vit.ViT(self.args).to(dtype=torch.bfloat16)
        for norm in [tower.norm, *(block.norm1 for block in tower.blocks), *(block.norm2 for block in tower.blocks)]:
            norm.weight.data = norm.weight.float()
        patches = torch.randn(6, 3, 1, 1).bfloat16()
        cos, sin = tower._packed_cos_sin([(2, 3)], torch.device("cpu"))
        metadata = self.vision_module.prepare_vision_attention_metadata(torch.tensor([0, 6], dtype=torch.int32), torch.device("cpu"), max_seqlen=6)
        with torch.no_grad():
            x = tower.patch_embed(patches)
            for block in tower.blocks:
                x = x + block.attn(block.norm1(x), cos, sin, metadata)
                x = x + block.mlp(block.norm2(x))
            expected = tower.norm(x)
            actual = tower(patches, 2, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_encoder_public_entry_packs_once_and_returns_complete_spans(self):
        tower, aligner = self.vit.ViT(self.args), self.vit.Aligner(self.args)
        owner = S(vision=tower, aligner=aligner, tp_size=1, encoder_only=True,
                  config=S(vision_downsample_ratio=2, hidden_size=12),
                  image_start=torch.full((12,), 11.), image_end=torch.full((12,), 13.), image_newline=torch.full((12,), 17.))
        grids = [(2, 3), (3, 1)]
        items = [S(feature=torch.randn(h*w, 3, 1, 1), n_vit_h=h, n_vit_w=w, model_specific_data={}, reconstruct=Mock()) for h, w in grids]
        with torch.no_grad():
            expected = []
            for item, (h, w) in zip(items, grids):
                features = aligner(tower(item.feature, h, w), h, w).reshape((h+1)//2, (w+1)//2, 12)
                rows = torch.cat([features, owner.image_newline.expand(features.shape[0], 1, -1)], dim=1).flatten(0, 1)
                expected.append(torch.cat([owner.image_start[None], rows, owner.image_end[None]]))
            with patch.object(tower, "forward_packed", wraps=tower.forward_packed) as forward:
                actual = self.encoder.get_image_feature(owner, items)
                self.assertEqual(forward.call_count, 1)
            torch.testing.assert_close(actual, torch.cat(expected), atol=2e-6, rtol=2e-6)
        self.assertTrue(actual.is_contiguous())
        for item in items:
            item.reconstruct.assert_called_once_with(None, ipc_consumer_count=1)
        self.assertEqual(self.encoder.get_image_feature(owner, []).shape, (0, 12))
        owner.encoder_only = False
        item = S(precomputed_embeddings=torch.ones(3, 12))
        local = self.encoder.get_image_feature(owner, [item])
        self.assertIsInstance(local, list)
        self.assertIs(local[0], item.precomputed_embeddings)

    def test_ipc_borrow_is_released_when_packed_forward_fails(self):
        schedule = sys.modules["sglang.srt.managers.schedule_batch"]
        proxy = schedule.CudaIpcTensorTransportProxy()
        proxy.borrow_on_target_device = Mock(return_value=torch.zeros(4, 3, 1, 1))
        proxy.release_borrowed_on_current_stream = Mock()
        owner = S(encoder_only=True, tp_size=1, config=S(vision_downsample_ratio=2, hidden_size=12),
                  image_start=torch.zeros(12), vision=S(forward_packed=Mock(side_effect=RuntimeError("kernel"))), aligner=None)
        item = S(feature=proxy, n_vit_h=2, n_vit_w=2, model_specific_data={})
        with self.assertRaisesRegex(RuntimeError, "kernel"):
            self.encoder.get_image_feature(owner, [item])
        proxy.release_borrowed_on_current_stream.assert_called_once_with()

    def test_group_cap_keeps_single_oversize_image_and_order(self):
        groups = self.vit.split_vit_pack_groups([(2, 3), (3, 3), (1, 2)], max_patches=7)
        self.assertEqual([list(group) for group in groups], [[0], [1], [2]])
        self.assertEqual(self.vit.packed_cu_seqlens([(2, 3), (3, 1)]), [0, 6, 9])

    def test_graph_replay_refreshes_inputs_same_bucket_and_keeps_padding_separate(self):
        runner = self.graph.DeepseekV41ViTCudaGraphRunner(S(_packed_cos_sin=self.vit.ViT(self.args)._packed_cos_sin))
        runner.bucket = 16
        output = torch.zeros(16, 3, 1, 1)
        entry = self.graph._CapturedVitGraph(graph=Mock(), patches=torch.zeros_like(output),
                                            cos=torch.zeros(16, 1, 4), sin=torch.zeros(16, 1, 4),
                                            cu_seqlens=torch.zeros(4, dtype=torch.int32), output=output)
        entry.graph.replay.side_effect = lambda: output.copy_(entry.patches * 2)
        runner.graphs[(2, 16)] = entry
        for grids in [[(2, 3), (3, 1)], [(1, 2), (2, 2)]]:
            patches = torch.randn(sum(h*w for h,w in grids), 3, 1, 1)
            result = runner.run(patches, grids).clone()
            torch.testing.assert_close(result, patches * 2)
            self.assertEqual(entry.cu_seqlens.tolist(), self.vit.packed_cu_seqlens(grids) + [16])
        self.assertEqual(entry.graph.replay.call_count, 2)
        runner.vit._forward_eager = Mock(return_value="eager")
        self.assertEqual(runner.run(torch.zeros(17, 3, 1, 1), [(1, 17)]), "eager")
        self.assertEqual(entry.graph.replay.call_count, 2)

    def test_graph_warmup_caps_and_never_captures_in_serve_path(self):
        runner = self.graph.DeepseekV41ViTCudaGraphRunner(S(patch_shape=(3, 1, 1), patch_embed=S(proj=S(weight=torch.zeros(1)))))
        runner.capacity, runner.max_patches = 1, 64
        runner.bucket = 16
        runner._capture = Mock(return_value=object())
        with patch.dict(os.environ, {"SGLANG_DSV41_VIT_CUDA_GRAPH_WARMUP_PACKS": "1:32,1:32,2:48,1:96"}):
            runner.warmup()
        self.assertEqual(list(runner.graphs), [(1, 32)])
        self.assertEqual(runner._capture.call_count, 1)
        self.assertEqual(self.graph.padded_patch_count(32, 16), 48)
        self.assertEqual(sum(h*w for h,w in self.graph._warmup_grids((2, 48))), 47)
        with self.assertRaises(ValueError):
            self.graph._parse_warmup_packs("oops")

    def test_blas_initialization_and_forward_warmup_use_capture_stream(self):
        events = []
        state = S(current="origin", capturing=False)
        initialized = set()
        streams = {}

        class Stream:
            def __init__(self, name):
                self.name = name

            def wait_stream(self, other):
                events.append(("wait", self.name, other.name))

            def synchronize(self):
                self_check.assertFalse(state.capturing)
                events.append(("sync", self.name))

        self_check = self
        for name in ["origin", "capture", "implicit"]:
            streams[name] = Stream(name)

        @contextmanager
        def use_stream(stream):
            previous = state.current
            state.current = stream.name
            try:
                yield
            finally:
                state.current = previous

        @contextmanager
        def capture(graph, pool, stream=None):
            with use_stream(stream or streams["implicit"]):
                events.append(("capture", state.current))
                state.capturing = True
                try:
                    yield
                finally:
                    state.capturing = False

        def blas():
            if state.current not in initialized:
                if state.capturing:
                    raise RuntimeError("BLAS initialization not permitted when stream is capturing")
                initialized.add(state.current)
            events.append(("blas", state.current, state.capturing))

        def forward(patches, *args):
            blas()
            events.append(("forward", state.current, state.capturing))
            return patches + 1

        tower = S(rope_dim=4, _packed_cos_sin=self.vit.ViT(self.args)._packed_cos_sin,
                  _forward_layers=forward)
        runner = self.graph.DeepseekV41ViTCudaGraphRunner(tower)
        graph = S(replay=lambda: events.append(("replay", state.current)))
        pool = sys.modules["sglang.srt.model_executor.runner_utils.pool"]
        stream_getter = "get_or_create_global_graph_capture_stream"
        with patch.multiple(torch.cuda, memory_allocated=lambda *a: 0,
                            current_stream=lambda *a: streams[state.current],
                            current_blas_handle=blas, stream=use_stream,
                            synchronize=lambda *a: self.assertFalse(state.capturing),
                            CUDAGraph=lambda: graph, graph=capture), \
             patch.object(pool, stream_getter, return_value=streams["capture"]), \
             patch.object(self.graph, stream_getter, return_value=streams["capture"]):
            entry = runner._capture((1, 16), torch.zeros(15, 3, 1, 1), [(1, 15)])
        warmups = [event for event in events if event == ("forward", "capture", False)]
        self.assertEqual(len(warmups), 3)
        self.assertEqual([event for event in events if event[0] == "capture"], [("capture", "capture")])
        self.assertLess(events.index(("blas", "capture", False)), events.index(("capture", "capture")))
        self.assertIn(("wait", "capture", "origin"), events)
        self.assertIn(("wait", "origin", "capture"), events)
        self.assertEqual(state.current, "origin")
        self.assertIs(entry.graph, graph)

    def test_hcu_performance_features_require_opt_in(self):
        for name in (
            "SGLANG_DSV41_VIT_FUSED_KERNELS", "SGLANG_HCU_OPT_WO_A_TOKEN_MAJOR",
            "SGLANG_HCU_AUTO_NUMA_BIND", "SGLANG_HCU_FUSE_INDEX_Q_ROPE_PACK",
            "SGLANG_DSV41_INT8_SERVICE_OPT", "SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE",
            "SGLANG_HCU_DEEPEP_DSPARK_SHARED_LAYOUT", "SGLANG_HCU_DSV41_W4A8_HIPC_TUNING",
            "SGLANG_DSV41_HCU_INT8_INDEXER", "SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER",
        ):
            with self.subTest(name=name), patch.dict(os.environ):
                os.environ.pop(name, None)
                field = getattr(self.env.envs, name)
                self.assertIs(field.get(), False)
                os.environ[name] = "1"
                self.assertIs(field.get(), True)

    def test_environment_fields_use_real_host_descriptors_and_overrides(self):
        self.assertEqual(self.env.envs.SGLANG_DSV41_VIT_CUDA_GRAPH_BUCKET_PATCHES.get(), 256)
        with patch.dict(os.environ, {"SGLANG_DSV41_VIT_FUSED_KERNELS": "0", "SGLANG_DSV41_VIT_CUDA_GRAPH_CACHE_CAPACITY": "3"}):
            self.assertFalse(self.vit.ViT(self.args).blocks[0].norm1.use_add_kernel)
            self.assertEqual(self.graph.DeepseekV41ViTCudaGraphRunner(None).capacity, 3)


if __name__ == "__main__":
    unittest.main()
