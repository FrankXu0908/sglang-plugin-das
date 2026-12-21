from __future__ import annotations

import ast
from enum import Enum
import functools
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock

import torch


ROOT = Path(__file__).resolve().parents[2]
QUANT_SOURCE = Path(os.environ.get(
    "HCU_DSPARK_CT_SOURCE",
    ROOT / "hcu_sglang/layers/quantization/slimquant_w4a8_marlin.py",
))


def selected_class(path, name, names, namespace, base=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if getattr(node, "name", None) == name)
    cls.body = [node for node in cls.body if getattr(node, "name", None) in names]
    if len(cls.body) != len(names):
        raise AssertionError((name, names))
    cls.bases = [] if base is None else [ast.Name(id="FixtureBase", ctx=ast.Load())]
    namespace["FixtureBase"] = base
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


class Location:
    num_logical_experts = 128

    def __init__(self):
        self.calls = []

    def logical_to_all_physical(self, layer_id, expert_id, require_global_experts):
        self.calls.append((layer_id, expert_id, require_global_experts))
        return [{7: 88, 88: 7, 11: 35, 35: 11}.get(expert_id, expert_id)]


def fixture(*, rank=0, stage=0, tp_rank=0, tp_size=1, metadata=True,
            draft=True, global_experts=False, shared=0):
    location = Location() if metadata else None
    namespace = dict(torch=torch, Enum=Enum,
        get_global_expert_location_metadata=lambda: location,
        uses_per_rank_fused_shared_slots=lambda: False,
        _maybe_copy_weight_view_before_h2d=lambda value: value,
        _weight_layout_method=lambda layer: layer.quant_method,
        _is_hip=False, _is_cpu=False)
    for name in ("KTEPWrapperMethod", "UnquantizedFusedMoEMethod", "Fp8MoEMethod",
                 "ModelOptNvFp4FusedMoEMethod", "CompressedTensorsMxInt4MoE"):
        namespace[name] = type(name, (), {})
    official = os.environ.get("SGLANG_OFFICIAL_ROOT")
    package = (Path(official) / "python/sglang" if official else
               Path(importlib.util.find_spec("sglang").origin).parent)
    path = package / "srt/layers/moe/fused_moe_triton/layer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    enum = next(n for n in tree.body if getattr(n, "name", None) == "FusedMoeWeightScaleSupported")
    exec(compile(ast.Module(body=[enum], type_ignores=[]), str(path), "exec"), namespace)
    modern = any(isinstance(n, ast.FunctionDef) and n.name == "_weight_loader_expert_ids"
                 for n in ast.walk(tree))
    helpers = ({"_weight_loader_expert_ids", "_local_routed_expert_ids"} if modern
               else {"_weight_loader_physical"})
    native = selected_class(path, "FusedMoE", helpers | {
        "weight_loader", "_weight_loader_impl",
        "_map_global_expert_id_to_local_expert_id", "_load_gguf_weight",
        "_load_model_weight_or_group_weight_scale", "_load_per_channel_weight_scale",
        "_load_w13", "_load_w2", "_load_single_value",
    }, namespace)
    quant = selected_class(QUANT_SOURCE, "HCUW4A8Int8DeepEPMoEMethod", {
        "_load_compressed_weight", "create_weights",
    }, dict(torch=torch, functools=functools,
            set_weight_attrs=lambda p, attrs: p.__dict__.update(attrs)))()
    layer = torch.nn.Module()
    for name in vars(native):
        if callable(getattr(native, name)):
            setattr(layer, name, getattr(native, name).__get__(layer))
    if modern:
        layer.uses_expert_location = not draft
    layer._expert_storage_rank = rank
    layer._num_local_routed = 16
    layer._num_global_routed = 128
    layer._has_fused_shared = shared > 0
    layer.num_fused_shared_experts = shared
    layer.num_local_experts = 16 + shared
    layer.moe_ep_size = 8
    layer.layer_id = stage
    layer.moe_tp_rank = tp_rank
    layer.moe_tp_size = tp_size
    layer.quant_method = quant
    layer.scheme = None
    layer.quant_config = S(get_name=lambda: "compressed-tensors")
    layer.moe_runner_config = S(is_gated=True)
    layer.use_triton_kernels = False
    layer.use_flashinfer_trtllm_moe = False
    layer.use_padded_loading = False
    layer.use_presharded_weights = False
    layer._maybe_load_bf16_shared_expert_as_fp4 = Mock(return_value=False)
    layer._maybe_load_fp8_shared_expert_as_fp4 = Mock(return_value=False)
    original = Mock(wraps=layer.weight_loader)
    quant.create_weights(layer, 128 + shared if global_experts else 16 + shared,
                         16, 16 // tp_size, torch.bfloat16, weight_loader=original)
    if draft is not None:
        layer._skip_expert_location = draft
    if global_experts:
        for param in layer.parameters():
            param._sglang_require_global_experts = True
    for param in layer.parameters():
        param.data.fill_(-1)
    return S(layer=layer, location=location, original=original)


def checkpoint(expert, role, suffix):
    offset = expert * 1000 + {"w1": 0, "w3": 100, "w2": 200}[role]
    if suffix == "weight_scale":
        return ((torch.arange(16).float() + offset) / 1024).bfloat16().view(16, 1)
    return torch.arange(32, dtype=torch.int32).reshape(16, 2) + offset


def load_expert(f, expert, *, positional=False):
    for role in ("w1", "w3", "w2"):
        prefix = "w2" if role == "w2" else "w13"
        for suffix in ("weight_packed", "weight_scale"):
            param = getattr(f.layer, prefix + "_" + suffix)
            value = checkpoint(expert, role, suffix)
            if positional:
                param.weight_loader(param, value, prefix + "_" + suffix, role, expert)
            else:
                param.weight_loader(param, value, prefix + "_" + suffix,
                                    shard_id=role, expert_id=expert)


@unittest.skipUnless(os.environ.get("SGLANG_OFFICIAL_ROOT") or importlib.util.find_spec("sglang"),
                     "requires SGLang source")
class ExpertLoadingTests(unittest.TestCase):
    def assert_expert(self, f, expert, local):
        for role in ("w1", "w3", "w2"):
            for suffix in ("weight_packed", "weight_scale"):
                prefix = "w2" if role == "w2" else "w13"
                actual = getattr(f.layer, prefix + "_" + suffix)[local]
                expected = checkpoint(expert, role, suffix).t().contiguous()
                if role in ("w1", "w3"):
                    width = 16 // f.layer.moe_tp_size
                    actual = actual[:, :width] if role == "w1" else actual[:, width:]
                    expected = expected[:, width * f.layer.moe_tp_rank:
                                        width * (f.layer.moe_tp_rank + 1)]
                elif suffix == "weight_packed":
                    width = 2 // f.layer.moe_tp_size
                    expected = expected[width * f.layer.moe_tp_rank:
                                        width * (f.layer.moe_tp_rank + 1)]
                self.assertTrue(torch.equal(actual, expected), (expert, local, role, suffix))

    def test_draft_all_ep_ranks_and_stages_keep_logical_ids(self):
        for stage in (0, 2):
            for rank in range(8):
                with self.subTest(stage=stage, rank=rank):
                    f = fixture(rank=rank, stage=stage)
                    for expert in range(128):
                        load_expert(f, expert)
                    for expert in range(rank * 16, (rank + 1) * 16):
                        self.assert_expert(f, expert, expert % 16)
                    self.assertEqual(f.location.calls, [])

    def test_draft_tp_slices_weights_and_scales(self):
        for tp_rank in (0, 1):
            f = fixture(tp_rank=tp_rank, tp_size=2)
            load_expert(f, 7, positional=True)
            self.assert_expert(f, 7, 7)

    def test_target_preserves_effective_loader_and_remapping(self):
        for draft in (False, None):
            f = fixture(draft=draft)
            load_expert(f, 88)
            self.assert_expert(f, 88, 7)
            self.assertEqual(f.original.call_count, 6)
            self.assertEqual(len(f.location.calls), 6)

    def test_draft_then_target_does_not_change_global_metadata(self):
        f = fixture()
        load_expert(f, 7)
        self.assert_expert(f, 7, 7)
        f.layer._skip_expert_location = False
        if hasattr(f.layer, 'uses_expert_location'):
            f.layer.uses_expert_location = True
        load_expert(f, 88)
        self.assert_expert(f, 88, 7)
        self.assertEqual(len(f.location.calls), 6)

    def test_nonlocal_draft_and_empty_load_preserve_storage(self):
        f = fixture(rank=5)
        load_expert(f, 7)
        self.assertTrue(all(torch.all(p == -1) for p in f.layer.parameters()))
        self.assertEqual(f.location.calls, [])
        self.assertEqual(f.original.call_count, 6 if hasattr(f.layer, 'uses_expert_location') else 0)

    def test_absent_metadata_has_same_result(self):
        for draft in (False, True):
            f = fixture(rank=5, metadata=False, draft=draft)
            load_expert(f, 87)
            self.assert_expert(f, 87, 7)

    def test_global_parameter_keeps_global_id(self):
        f = fixture(global_experts=True)
        load_expert(f, 88)
        self.assert_expert(f, 88, 88)
        self.assertTrue(torch.all(f.layer.w13_weight_packed[7] == -1))

    def test_fused_shared_slot_still_uses_native_physical_loader(self):
        f = fixture(rank=5, shared=1)
        load_expert(f, 128)
        self.assert_expert(f, 128, 16)

    def test_real_draft_stage_sets_marker_after_parameter_creation(self):
        f = fixture(draft=None)

        class DecoderFixture:
            def __init__(self, **kwargs):
                self.mlp = S(experts=f.layer)

        stage_type = selected_class(ROOT / "hcu_sglang/speculative_dspark_worker.py",
            "DSparkV4StageMixin", {"__init__"},
            dict(_dspark_stage_config=lambda config: config), base=DecoderFixture)
        stage = stage_type(S(hidden_size=16, hc_pre_from_prev_sublayer=True),
                           layer_id=0, stage_id=1, num_stages=3, num_target_layers=3)
        self.assertIs(stage.mlp.experts, f.layer)
        self.assertTrue(f.layer._skip_expert_location)
        load_expert(f, 7)
        self.assert_expert(f, 7, 7)


if __name__ == "__main__":
    unittest.main()
