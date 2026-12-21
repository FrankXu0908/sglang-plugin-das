from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[2]
EXECUTION = "hcu_sglang.models.deepseek.current_v4.execution"


class Norm(torch.nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(size, dtype=torch.bfloat16))
        self.variance_epsilon = eps
        self.cast_x_before_out_mul = False
        self.variance_size_override = None


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def decoder_class(path, name, names, namespace, bases):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if getattr(n, "name", None) == name)
    cls.body = [n for n in cls.body if getattr(n, "name", None) in names]
    if len(cls.body) != len(names):
        raise AssertionError(names)
    cls.bases = [ast.Name(id=base, ctx=ast.Load()) for base in bases]
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, path, "exec"), namespace)
    return namespace[name]


@contextmanager
def runtime(official, *, hcu=True, enabled=True, invariant=False, deterministic=False):
    envs = S(SGLANG_HCU_HC_MIX_STATS_OPT=S(get=lambda: False),
        SGLANG_HCU_MEGA_MHC_OPT=S(get=lambda: enabled),
        SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=S(get=lambda: False))
    platform = S(is_sm100=False, is_sm90=False, is_blackwell=False)
    backend = S(mega_mhc_prepare_fn=Mock(side_effect=lambda fn: fn.clone() + 10))
    provider = Mock()
    entries = {
        "sglang.kernels.ops.layernorm.mhc": dict(mhc_combine=Mock()),
        "sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode": dict(
            MAX_ROWS=2048, mhc_post_combine_norm_decode=Mock()),
        "sglang.kernels.ops.quantization.fp8_kernel": dict(create_per_token_group_quant_fp8_output_scale=Mock()),
        "sglang.srt.model_executor.runner_utils.prefill_graph": dict(is_in_prefill_graph_scope=lambda: False),
        "sglang.kernels.ops.layernorm.mhc_mega": dict(mhc_mega_boundary=Mock()),
        "sglang.kernels.ops.layernorm.mhc_post_split_h": dict(mhc_post_split_h=Mock()),
        "sglang.srt.environ": dict(envs=envs),
        "sglang.srt.hardware_backend.npu.utils": dict(is_npu_arch35=lambda: False),
        "sglang.srt.layers.layernorm": dict(RMSNorm=Norm),
        "sglang.srt.layers.quantization.mxfp8_input": dict(Mxfp8SwizzledInput=type("Mxfp8Input", (), {}),
            deepgemm_mxfp8_linear_input=Mock(), deepgemm_pair_takes_flashinfer=Mock()),
        "sglang.srt.model_executor.forward_batch_info": dict(ForwardBatch=type("ForwardBatch", (), {})),
        "sglang.srt.model_executor.runner": dict(compile_in_capture_mode=lambda f: f),
        "sglang.srt.models.deepseek_v2": dict(MoEOutput=type("MoEOutput", (), {})),
        "sglang.srt.runtime_context": dict(get_platform=lambda: platform, get_forward=Mock(),
            get_parallel=lambda: S(attn_dp_size=1), get_exec=lambda: S(deterministic=S(
                enable_deterministic_inference=deterministic))),
        "sglang.srt.utils": dict(is_gfx95_supported=lambda: False,
            get_bool_env_var=lambda *a, **kw: False, is_hip=lambda: False,
            is_npu=lambda: False, is_xpu=lambda: False),
        "sglang.srt.batch_invariant_ops": dict(is_batch_invariant_mode_enabled=lambda: invariant),
        "hcu_sglang.utils.detection": dict(is_hcu=lambda: hcu, get_gcn_arch=lambda *a: "gfx936",
            is_hcu_native_fp8_supported=lambda: False),
        "hcu_sglang.kernels.mhc": dict(hcu_mega_mhc_backend=lambda: backend,
            hcu_mhc_mega_boundary=provider),
        "hcu_sglang.layers.row_fusion": dict(configure_dsv41_shared_fp8=lambda *a: None),
    }
    stubs = {}
    for name, values in entries.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            full = ".".join(parts[:i])
            if full not in stubs:
                stubs[full] = ModuleType(full)
                stubs[full].__path__ = []
            if i > 1:
                setattr(stubs[".".join(parts[:i - 1])], parts[i - 1], stubs[full])
        stubs[name].__dict__.update(values)
    native_name = "sglang.srt.models.deepseek_v4_mhc"
    plugin_name = EXECUTION + ".mhc"
    with patch.dict(sys.modules, {**stubs, native_name: None, plugin_name: None}):
        native = load_module(native_name, official)
        stubs["sglang.srt.models"].deepseek_v4_mhc = native
        mhc = load_module(plugin_name, ROOT / "hcu_sglang/models/deepseek/current_v4/execution/mhc.py")
        namespace = dict(torch=torch, Module=torch.nn.Module, mhc=mhc,
            RMSNorm=Norm, _is_hcu=hcu, _is_cuda=not hcu, _is_hip=False,
            envs=envs, get_platform=lambda: platform,
            _hip=S(init_decoder_layer=lambda *a: None,
                   opt_shared_expert_into_fused_silu_mul_quant=Mock()),
            add_prefix=lambda name, prefix: f"{prefix}.{name}", supports_mm=lambda cfg: False,
            deepseek_v2=S(DeepseekV2MoE=lambda **kw: torch.nn.Identity()),
            is_dsa_enable_prefill_cp=lambda: False,
            is_cross_layer_mhc_fusion_enabled=lambda: False,
            _is_fused_mhc_post_pre_enabled_xpu=lambda: False,
            MQALayer=lambda **kw: S(accepts_mxfp8_swizzled_input=lambda: False),
            make_hc_mixing_params=lambda mult, hidden: tuple(torch.nn.Parameter(torch.ones(shape))
                for shape in ((24, 20480),) * 2
                + ((mult * (2 + mult),),) * 2 + ((3,),) * 2))
        base = decoder_class("hcu_sglang/models/deepseek/current_v4/execution/core.py",
            "DeepseekV4DecoderLayerBase", ["__init__", "_build_self_attn",
                "_init_hyper_connections", "refresh_mhc_norm_weight_cache"], namespace, ["Module"])
        mixin = decoder_class("hcu_sglang/models/deepseek/current_v4/execution/platform_stage.py",
            "NonCudaDecoderMixin", ["__init__", "refresh_mhc_norm_weight_cache",
                "_init_boundaries", "bind_next"], dict(mhc=mhc), [])
        layer_type = type("PlatformDecoder", (mixin, base), {})
        config = S(hidden_size=4, hc_mult=2, hc_pre_from_prev_sublayer=True,
            hc_sinkhorn_iters=10, hc_eps=1e-6, rms_norm_eps=1e-6, model_type="deepseek_v41")
        yield S(mhc=mhc, native=native, backend=backend, provider=provider,
            layer_type=layer_type, config=config, hip=namespace["_hip"])


class MhcLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.official = Path(os.environ["SGLANG_MHC_OFFICIAL_ROOT"]) / "python/sglang/srt/models/deepseek_v4_mhc.py"
        expected = "452514802bfb0f296f64fa0677c2f302eb9a3634dfdff5b674b96d57290435c7"
        if hashlib.sha256(cls.official.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Pinned native mHC source differs")

    def test_small_cp_projection_keeps_existing_path_without_unified(self):
        ops = S(hc_mix_stats=None, hc_mix_stats_sinkhorn=None, hc_split_sinkhorn=None)
        lightop = S(hc_mix_stats_sinkhorn_bf16x3=Mock(return_value="bf16x3"),
                    hc_mix_stats_sinkhorn_deepgemm=Mock(return_value="deepgemm"))
        with runtime(self.official) as r, patch.dict(sys.modules, {
            "sglang.kernels.ops.layernorm.mhc": ops, "lightop": lightop,
        }):
            r.mhc._use_hcu_hc_mix_stats = True
            r.mhc.envs.SGLANG_DSV4_HC_BF16X3_MIN_ROWS = S(get=lambda: 128)
            hc = S(cfg=S(cp_prefill=True, sinkhorn_iters=10, rms_eps=1e-6, eps=1e-6),
                   tf32_parts=object(), bf16_parts=object(), scale=None, base=None)
            rows = torch.zeros(256, 2, 4, dtype=torch.bfloat16)
            self.assertEqual(r.mhc._mix_stats_impl(hc, rows), "bf16x3")
            r.mhc.get_bool_env_var = lambda name: name == "SGLANG_HCU_DSV41_UNIFIED_PREFILL"
            self.assertEqual(r.mhc._mix_stats_impl(hc, rows), "deepgemm")
            hc.cfg.cp_prefill = False
            self.assertEqual(r.mhc._mix_stats_impl(hc, rows), "bf16x3")

    def test_reload_keeps_packed_address_and_rebuilds_boundary(self):
        with runtime(self.official) as r:
            layer = r.layer_type(r.config, layer_id=0)
            r.hip.opt_shared_expert_into_fused_silu_mul_quant.assert_called_once_with(layer.mlp)
            layer.refresh_mhc_norm_weight_cache()
            packed = layer._hcu_mhc_ffn_packed
            self.assertIs(layer.ffn_hc.fn, layer.hc_ffn_fn)
            self.assertEqual(len(list(layer.named_parameters())), 8)
            layer._init_boundaries()
            boundary = layer.local_boundary
            with torch.no_grad():
                layer.hc_ffn_fn.add_(3)
            layer.refresh_mhc_norm_weight_cache()
            self.assertIs(layer._hcu_mhc_ffn_packed, packed)
            torch.testing.assert_close(packed, layer.hc_ffn_fn + 10)
            self.assertIsNone(layer.local_boundary)
            layer._init_boundaries()
            self.assertIsNot(layer.local_boundary, boundary)
            self.assertIs(layer.local_boundary.hc, layer.ffn_hc)
            self.assertEqual(r.backend.mega_mhc_prepare_fn.call_count, 2)

    def test_disabled_and_deterministic_modes_do_not_prepare(self):
        for options in (dict(enabled=False), dict(invariant=True), dict(deterministic=True)):
            with self.subTest(options=options), runtime(self.official, **options) as r:
                layer = r.layer_type(r.config, layer_id=0)
                layer.refresh_mhc_norm_weight_cache()
                self.assertIsNone(layer._hcu_mhc_ffn_packed)
                r.backend.mega_mhc_prepare_fn.assert_not_called()

    def test_native_types_and_non_hcu_refresh_remain_compatible(self):
        with runtime(self.official, hcu=False) as r:
            for name in ("HcConfig", "HcSubLayer", "HcNormed", "HcQuantized",
                         "AttnOutput", "HcPending", "HcState", "HcNextBoundary"):
                self.assertIs(getattr(r.mhc, name), getattr(r.native, name))
            layer = r.layer_type(r.config, layer_id=0)
            layer.refresh_mhc_norm_weight_cache()
            self.assertIs(type(layer.ffn_hc), r.native.HcSubLayer)
            self.assertFalse(hasattr(layer.ffn_hc, "fn_packed"))
            r.backend.mega_mhc_prepare_fn.assert_not_called()

    def test_loaded_weight_reaches_mega_boundary_and_next_combine(self):
        with runtime(self.official) as r:
            layer = r.layer_type(r.config, layer_id=0)
            layer.refresh_mhc_norm_weight_cache()
            layer._init_boundaries()
            pre = torch.tensor([[0.25, 0.75]])
            coefficients = (pre, torch.ones(1, 2), torch.eye(2)[None])
            rows = torch.ones(1, 4, dtype=torch.bfloat16)
            residual = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
            stats = tuple(t + 1 for t in coefficients)
            r.provider.return_value = (residual + 1, rows + 2, stats)
            mode = S(is_extend=lambda: False, is_decode=lambda: True)
            state = r.mhc.run_attn_post(layer.attn_hc, rows, residual,
                stats_stream=None, next=layer.local_boundary, world_size=1,
                precomputed=coefficients, mode=mode, fn_packed=layer._hcu_mhc_ffn_packed)
            self.assertIs(type(state), r.native.HcState)
            self.assertIs(type(state.input), r.native.HcNormed)
            self.assertIs(state.pre, pre)
            self.assertIs(state.stats, stats)
            self.assertIs(r.provider.call_args.kwargs["fn_packed"], layer._hcu_mhc_ffn_packed)
            with patch.object(r.mhc, "_combine", side_effect=AssertionError("repeated combine")):
                self.assertIs(r.mhc.combine(layer.ffn_hc, state), state.input.rows)

    def test_native_and_disabled_boundaries_fall_back(self):
        for hcu in (True, False):
            with self.subTest(hcu=hcu), runtime(self.official, hcu=hcu, enabled=False) as r:
                layer = r.layer_type(r.config, layer_id=0)
                layer.refresh_mhc_norm_weight_cache()
                layer._init_boundaries()
                rows = torch.ones(1, 4, dtype=torch.bfloat16)
                residual = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
                coefficients = (torch.ones(1, 2), torch.ones(1, 2), torch.eye(2)[None])
                with patch.object(r.mhc, "post", return_value=residual) as fallback:
                    state = r.mhc.run_attn_post(layer.attn_hc, rows, residual,
                        stats_stream=None, next=layer.local_boundary, world_size=1,
                        precomputed=coefficients,
                        mode=S(is_extend=lambda: False, is_decode=lambda: True))
                fallback.assert_called_once()
                self.assertIs(state.residual, residual)
                r.provider.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
