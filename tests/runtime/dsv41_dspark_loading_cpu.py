from __future__ import annotations

import ast
import builtins
from contextlib import contextmanager, nullcontext
import dis
import os
from pathlib import Path
import sys
import types
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get(
    "HCU_DSPARK_LOADING_SOURCE", ROOT / "hcu_sglang/speculative_dspark_worker.py"
))


class DeviceTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


class UnquantizedLinearMethod:
    pass


class MainProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros(3, 4, dtype=torch.bfloat16).as_subclass(DeviceTensor),
            requires_grad=False,
        )
        self.weight.weight_loader = weight_loader
        self.weight.loader_metadata = object()
        self.quant_method = UnquantizedLinearMethod()


class Stage(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.main_proj = MainProjection()
        self.main_norm = torch.nn.Identity()


class MarkovHead(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.markov_w2 = torch.nn.Linear(4, 8, bias=False)


def weight_loader(parameter, value):
    with torch.no_grad():
        parameter.copy_(value)


def unexercised_global(name):
    def fail(*args, **kwargs):
        raise AssertionError(f"Unexpected DSPARK fixture dependency: {name}")
    return fail


@contextmanager
def registered_runtime(*, mode="decode", enabled=False, lifecycle=False, hcu=True):
    class NativeDraft(torch.nn.Module):
        uses_own_vocab_modules = False

        def _assert_confidence_head_loaded(self, **kwargs):
            self.loaded_parameters = kwargs["loaded_params"]

    native = ModuleType("dspark_model_fixture")
    native.DeepseekV4ForCausalLMDSpark = NativeDraft
    worker = ModuleType("dspark_worker_fixture")
    worker.DSparkWorkerV2 = type("NativeWorker", (), {})
    injector = ModuleType("dspark_injector_fixture")
    injector.TargetHiddenKvInjector = type("NativeInjector", (), {})
    config_module = ModuleType("dspark_config_fixture")
    envs = S(**{name: S(get=lambda value=value: value) for name, value in {
        "SGLANG_DSPARK_FP32_LM_HEAD": False,
        "SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD": False,
        "SGLANG_OPT_USE_MULTI_STREAM_OVERLAP": False,
        "SGLANG_DSPARK_ENABLE_MULTI_STREAM": False,
        "SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK": enabled,
    }.items()})
    draft_config = S(
        require_markov=lambda: True,
        resolve_gamma=lambda **kwargs: 2,
        markov_rank=2,
        target_layer_ids=[0],
        num_target_layers=2,
    )
    namespace = dict(
        __name__="dspark_loading_fixture",
        torch=torch, nn=torch.nn, builtins=builtins, dis=dis, types=types,
        contextmanager=contextmanager, nullcontext=nullcontext,
        M=native, W=worker, I=injector, C=config_module, _REGISTERED=False,
        is_hcu=lambda: hcu, _is_hcu=hcu, _is_cuda=False, _is_npu=False,
        envs=envs, logger=Mock(), TpModelWorker=type("TpModelWorker", (), {}),
        DeepseekV4ForCausalLMDSpark=NativeDraft,
        is_shared_experts_fusion_disabled=lambda: True,
        sglang_has_kv_storage=lambda: True,
        parse_dspark_draft_config=lambda **kwargs: draft_config,
        get_dspark_sample_from_anchor=lambda config: False,
        model_parallel_is_initialized=lambda: False,
        get_disagg=lambda: S(disaggregation_mode=mode),
        use_empty_draft_model_for_pp_prefill=lambda **kwargs: lifecycle,
        add_prefix=lambda name, prefix: f"{prefix}.{name}" if prefix else name,
        DSparkV4Stage=Stage,
        DSparkV4MarkovHead=MarkovHead,
        build_dspark_v4_confidence_head=lambda **kwargs: torch.nn.Identity(),
        channelwise_int8=S(enabled=lambda *args: False),
        channelwise_fp8=S(configure_checkpoint=lambda *args: None, enabled=lambda *args: False),
        _dequant_fp8_wo_a_streaming=lambda values: values,
        DEEPSEEK_V4_STACKED_PARAMS_MAPPING=[], default_weight_loader=weight_loader,
    )
    for name in (
        "resolve_single_owner_pp_rank", "_is_context_only_pp_prefill_rank",
        "Fp8LinearMethod", "inverse_transform_scale_ue8m0", "transform_scale_ue8m0",
        "_BlockFp8LinearSlice", "DSparkV4StageMixin", "DSparkV4PlatformStage",
        "NonCudaDSparkMixin", "DeepseekV4PlatformDecoderLayer", "DSparkAttention",
    ):
        namespace[name] = unexercised_global(name)
    wanted = {
        "_ModelMethods", "_InjectorMethods", "_WorkerMethods",
        "_required_globals", "_bind", "register_hooks",
    }
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    nodes = [node for node in tree.body if getattr(node, "name", None) in wanted]
    if len(nodes) != len(wanted):
        raise AssertionError("Incomplete DSPARK loading source")
    module = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(SOURCE), "exec"), namespace)
    for owner in ("_ModelMethods", "_InjectorMethods", "_WorkerMethods"):
        for function in vars(namespace[owner]).values():
            if isinstance(function, types.FunctionType):
                for name in namespace["_required_globals"](function.__code__):
                    if name not in namespace and name not in vars(builtins):
                        namespace[name] = unexercised_global(name)
    fused_moe = ModuleType("sglang.srt.layers.moe.fused_moe_triton")
    fused_moe.FusedMoE = S(make_expert_params_mapping=lambda **kwargs: [])
    unquant = ModuleType("sglang.srt.layers.quantization.unquant")
    unquant.UnquantizedLinearMethod = UnquantizedLinearMethod
    registry = S(HookRegistry=S(register=Mock()), HookType=S(AROUND="around"))
    namespace["around_accept_and_finalize"] = Mock()
    with patch.dict(sys.modules, {
        fused_moe.__name__: fused_moe, unquant.__name__: unquant,
        "sglang.srt.plugins.hook_registry": registry,
    }):
        namespace["register_hooks"]()
        yield S(native=native, worker=worker, injector=injector,
                cls=NativeDraft, namespace=namespace)


def model_config():
    return S(n_shared_experts=0, n_routed_experts=0, num_hidden_layers=2,
             num_nextn_predict_layers=1, hc_mult=2, rms_norm_eps=1e-6,
             hc_eps=1e-6, vocab_size=8, hidden_size=4, model_type="deepseek_v41")


class DSparkLoadingTests(unittest.TestCase):
    def test_registered_decode_loader_calls_helper_with_optimization_disabled(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), registered_runtime(enabled=enabled) as runtime:
                model = runtime.cls(model_config())
                weight = model.stages[0].main_proj.weight
                initial_pointer = weight.data_ptr()
                expected = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
                model.load_weights([("mtp.0.main_proj.weight", expected)])
                self.assertTrue(torch.equal(weight, expected))
                self.assertEqual(weight.stride(), (4, 1))
                self.assertEqual(weight.data_ptr(), initial_pointer)
                self.assertEqual(model.loaded_parameters, {"stages.0.main_proj.weight"})

    def test_registered_prefill_loader_prepacks_and_keeps_parameter_contract(self):
        with registered_runtime(mode="prefill", enabled=True) as runtime:
            model = runtime.cls(model_config())
            weight = model.stages[0].main_proj.weight
            initial_pointer = weight.data_ptr()
            metadata = weight.loader_metadata
            expected = torch.arange(12, dtype=torch.bfloat16).view(3, 4)
            model.load_weights([("mtp.0.main_proj.weight", expected)])
            self.assertIs(model.stages[0].main_proj.weight, weight)
            self.assertIs(weight.weight_loader, weight_loader)
            self.assertIs(weight.loader_metadata, metadata)
            self.assertEqual(weight.stride(), (1, 3))
            self.assertNotEqual(weight.data_ptr(), initial_pointer)
            self.assertTrue(torch.equal(weight, expected))
            self.assertTrue(torch.equal(torch.ones(2, 4, dtype=torch.bfloat16) @ weight.T,
                                        torch.ones(2, 4, dtype=torch.bfloat16) @ expected.T))
            runtime.namespace["logger"].info.assert_called_once()

    def test_registered_prefill_loader_respects_flag_and_quantization(self):
        for enabled, quantized in ((False, False), (True, True)):
            with self.subTest(enabled=enabled, quantized=quantized), registered_runtime(
                mode="prefill", enabled=enabled
            ) as runtime:
                model = runtime.cls(model_config())
                if quantized:
                    model.stages[0].main_proj.quant_method = object()
                model.load_weights([])
                self.assertEqual(model.stages[0].main_proj.weight.stride(), (4, 1))
                runtime.namespace["logger"].info.assert_not_called()

    def test_lifecycle_only_model_bypasses_weight_iterator_and_prepack(self):
        with registered_runtime(mode="prefill", enabled=True, lifecycle=True) as runtime:
            model = runtime.cls(model_config())
            self.assertTrue(model.is_lifecycle_only)
            self.assertEqual(len(model.stages), 0)
            model.load_weights(unexercised_global("weight iterator"))
            self.assertFalse(hasattr(model, "loaded_parameters"))

    def test_vp_reload_guard_precedes_loading_and_prepack(self):
        with registered_runtime(mode="prefill", enabled=True) as runtime:
            model = runtime.cls(model_config())
            model._dspark_vp_weight_update_error = "restart before weight update"
            with self.assertRaisesRegex(RuntimeError, "restart before weight update"):
                model.load_weights(unexercised_global("weight iterator"))
            self.assertFalse(hasattr(model, "loaded_parameters"))

    def test_registration_preserves_native_identity_namespace_and_idempotence(self):
        with registered_runtime() as runtime:
            self.assertIs(runtime.native.DeepseekV4ForCausalLMDSpark, runtime.cls)
            before = runtime.cls.load_weights
            runtime.namespace["register_hooks"]()
            self.assertIs(runtime.cls.load_weights, before)
            self.assertIs(before.__globals__, vars(runtime.native))
            self.assertIs(runtime.cls._maybe_prepack_bf16_main_proj.__globals__, vars(runtime.native))
            self.assertEqual(runtime.cls._maybe_prepack_bf16_main_proj.__qualname__,
                             runtime.cls.__qualname__ + "._maybe_prepack_bf16_main_proj")


if __name__ == "__main__":
    unittest.main()
