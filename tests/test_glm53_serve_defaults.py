import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from types import SimpleNamespace as NS
from typing import cast
from unittest.mock import Mock, patch

from hcu_sglang.serve_defaults import apply_glm53_serve_defaults


def checkpoint(quant, flash=False):
    if quant in ("fp8", "w4a8"):
        kind = "float" if quant == "fp8" else "int"
        metadata = {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "experts": {
                    "targets": ["model.layers.0.mlp.experts"],
                    "weights": {
                        "type": kind,
                        "num_bits": 8 if kind == "float" else 4,
                        "strategy": "channel",
                        "dynamic": False,
                    },
                    "input_activations": {
                        "type": kind,
                        "num_bits": 8,
                        "strategy": "token",
                        "dynamic": True,
                    },
                }
            },
        }
    else:
        metadata = {"quant_method": quant}
    if flash:
        return {
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "hidden_size": 4096,
                "n_routed_experts": 288,
                "index_kpool": 4,
                "qk_rope_head_dim": 0,
                "compression_config": metadata,
            },
        }
    return {
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 78,
        "hidden_size": 6144,
        "n_routed_experts": 256,
        "quantization_config": metadata,
    }


class Glm53ServeDefaultsTests(unittest.TestCase):
    def setUp(self):
        self.source = os.getenv("SGLANG_SOURCE_ROOT")
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp) / "renamed-int8"
        self.path.mkdir()
        self.detection = NS(is_hcu=lambda: True)
        prev_detection = sys.modules.get("hcu_sglang.utils.detection")
        sys.modules["hcu_sglang.utils.detection"] = self.detection
        self.addCleanup(
            lambda: sys.modules.__setitem__("hcu_sglang.utils.detection", prev_detection)
            if prev_detection is not None
            else sys.modules.pop("hcu_sglang.utils.detection", None)
        )
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def apply(self, config, *args):
        (self.path / "config.json").write_text(json.dumps(config))
        return apply_glm53_serve_defaults(["--model-path", str(self.path), *args])

    def resolve_runner(self, config, a2a="deepep", runner="auto", hcu=True):
        view = NS(
            model_path=str(self.path),
            moe_a2a_backend=a2a,
            moe_runner_backend=runner,
            tp_size=8,
            speculative_moe_runner_backend=None,
        )
        self.resolve_moe(config, view, hcu)
        self.assertIsNone(view.speculative_moe_runner_backend)
        return view.moe_runner_backend

    def resolve_moe(self, config, view, hcu=True):
        runner = view.moe_runner_backend
        args = NS(moe_runner_backend=runner)
        model = NS(hf_config=NS(to_dict=lambda: config) if config else None)
        modules = {
            "sglang.srt.arg_groups.arg_utils": NS(is_record=Mock()),
            "sglang.srt.arg_groups.model_override_base": NS(
                resolving_view=lambda _: view, model_config_of=lambda _: model,
            ),
            "sglang.srt.arg_groups.overrides": NS(
                declare_resolution=lambda _, source, **kw: vars(view).update(kw),
            ),
            "sglang.srt.environ": NS(envs=Mock()),
            "sglang.srt.model_executor.cuda_graph_config": NS(Backend=Mock()),
        }
        with patch.dict(sys.modules, modules):
            hooks = import_module("hcu_sglang.server_args_hooks")
            with patch.object(hooks, "is_hcu", return_value=hcu):
                self.assertIs(hooks._moe_resolution(args, lambda record: record), args)
        self.assertEqual(args.moe_runner_backend, runner)

    def test_flash_ifb_deepep_nextn(self):
        cases = [
            ("GLM-5.3-Flash-W4A8-INT4", "slimquant_w4a8", {"quant_method": "slimquant_w4a8"}),
        ]
        for method in (None, "w8a8_int8", "compressed-tensors", "compressed_tensors"):
            metadata = checkpoint("w4a8")["quantization_config"]
            metadata["quant_method"] = method
            metadata["config_groups"]["experts"]["weights"]["num_bits"] = 8
            for quant in ({"quant_method": method}, metadata):
                cases.append(("GLM-5.3-Flash-W8A8-INT8", "w8a8_int8", quant))
        for name, method, quant in cases:
            config = checkpoint(method, flash=True)
            del config["text_config"]["compression_config"]
            config["quantization_config"] = quant
            argv = [
                "--model-path", "/models/" + name,
                "--quantization", method, "--moe-a2a-backend", "deepep",
                "--deepep-mode", "auto", "--tp-size", "8", "--dp-size", "1",
                "--attn-dp-size", "8", "--ep-size", "8",
                "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "5",
                "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "6",
            ]
            env = {"HCU_SLIMQUANT": "0"} if method == "slimquant_w4a8" else {}
            with self.subTest(quant=quant), patch.dict(os.environ, env, clear=True):
                with patch.object(Path, "read_text", autospec=True, return_value=json.dumps(config)) as read:
                    settings = apply_glm53_serve_defaults(argv)
                    read.assert_called_once_with(Path(argv[1]) / "config.json")
                self.assertEqual(settings["SGLANG_USE_DEEPGEMM_MOE"], "1")
                if env:
                    self.assertEqual(os.environ["HCU_SLIMQUANT"], "0")
                options = {k[2:].replace("-", "_"): v for k, v in zip(argv[::2], argv[1::2])}
                for draft in (None, "auto", "triton"):
                    view = NS(**options, moe_runner_backend="auto", speculative_moe_runner_backend=draft)
                    self.resolve_moe(config, view)
                    self.assertEqual(view.moe_runner_backend, "deep_gemm")
                    if draft is not None:
                        self.assertIsNotNone(view.speculative_moe_runner_backend)
                    if draft == "triton":
                        self.assertEqual(view.speculative_moe_runner_backend, draft)
                        continue
                    with self.draft_backend(view) as backend:
                        self.assertEqual(view.speculative_moe_runner_backend, "deep_gemm")
                        self.check_nextn_dispatch(view, config["quantization_config"], backend)

    @contextmanager
    def draft_backend(self, view):
        if not self.source:
            if view.speculative_moe_runner_backend is None:
                view.speculative_moe_runner_backend = view.moe_runner_backend
            yield NS(
                get_moe_runner_backend=lambda: NS(
                    is_deep_gemm=lambda: view.speculative_moe_runner_backend == "deep_gemm"
                ),
                get_moe_a2a_backend=lambda: NS(is_deepep=lambda: view.moe_a2a_backend == "deepep"),
            )
            return

        from tests.runtime.owned_models_cpu import load_definitions

        srt = Path(self.source) / "sglang/srt"
        flags = NS(moe=NS())
        view.deepep_config = view.moe_ascend_ops_config = view.speculative_moe_a2a_backend = None
        view.disable_flashinfer_cutlass_moe_fp4_allgather = False
        overlap = NS(enable_two_batch_overlap=False, enable_single_batch_overlap=False,
                     tbo_token_distribution_threshold=0)
        ctx = {
            "Enum": Enum, "contextmanager": contextmanager, "dataclass": dataclass,
            "get_flags": lambda: flags, "get_model": lambda: view, "get_spec": lambda: view,
            "get_exec": lambda: NS(moe=view, overlap=overlap), "register_post_process": lambda fn: fn,
        }
        load_definitions(srt / "arg_groups/overrides.py", ["_speculative_moe_runner_default"], ctx)
        vars(view).update(ctx["_speculative_moe_runner_default"](view))
        load_definitions(srt / "layers/moe/utils.py", [
            "MoeA2ABackend", "_MoeRunnerBackendPredicates", "MoeRunnerBackend", "DeepEPMode",
            "RegisteredMoeRunnerBackend", "resolve_moe_runner_backend", "AscendOpsConfig", "initialize_moe_config",
            "get_moe_runner_backend", "get_speculative_moe_runner_backend",
            "get_moe_a2a_backend", "get_speculative_moe_a2a_backend",
            "_default_speculative_a2a_backend", "speculative_moe_backend_context",
            "speculative_moe_a2a_backend_context",
        ], ctx)
        ctx["initialize_moe_config"]()
        flags.moe.speculative_context = False
        with ctx["speculative_moe_backend_context"](), ctx["speculative_moe_a2a_backend_context"]():
            yield NS(**ctx)

    def check_nextn_dispatch(self, view, metadata, backend):
        from hcu_sglang.layers import moe, quantization

        class Dispatcher:
            deepep_mode = NS(
                enable_normal=lambda: view.deepep_mode in ("auto", "normal"),
                enable_low_latency=lambda: view.deepep_mode in ("auto", "low_latency"),
            )
            quant_config = None

            def set_quant_config(self, config):
                self.quant_config = config

        current = NS(
            DeepEPDispatcher=Dispatcher, use_groupgemm=True,
            _DEEPEP_LL_DISPATCH_USES_QUANT_TYPE=True,
            DeepEPLLDispatchOutput=NS, DeepEPNormalDispatchOutput=NS,
            DeepEPLLCombineInput=NS, DeepEPNormalCombineInput=NS,
        )
        checker = NS(
            format_is_deepep_ll=lambda d: d.masked,
            format_is_deepep_normal=lambda d: not d.masked,
        )

        class QuantMethod:
            def __init__(self, config):
                self.quant_config = config

        class Int8Method(QuantMethod):
            pass

        class Int8Config:
            def get_quant_method(self, layer, prefix):
                return Int8Method(self)

        int8 = NS(W8A8Int8Config=Int8Config, W8A8Int8MoEMethod=Int8Method)
        if self.source:
            from tests.runtime.owned_models_cpu import load_definitions

            Dispatcher.deepep_mode = backend.DeepEPMode(view.deepep_mode)
            int8 = NS(**load_definitions(
                Path(self.source) / "sglang/srt/layers/quantization/w8a8_int8.py",
                ["W8A8Int8Config", "W8A8Int8MoEMethod"],
                {"QuantizationConfig": object, "FusedMoEMethodBase": object, "cast": cast,
                 "MappingProxyType": MappingProxyType, "List": list, "should_ignore_layer": lambda *args, **kwargs: False},
            ))

        modules = {name: Mock() for name in (
            "torch", "lightop", "lightop.activation", "deepgemm", "compressed_tensors.quantization",
            "sglang.srt.batch_overlap.single_batch_overlap", "sglang.srt.runtime_context",
            "sglang.srt.layers.offloader", "sglang.srt.layers.moe.moe_runner.deep_gemm",
            "sglang.srt.layers.moe.utils", "sglang.srt.model_executor.runner",
            "sglang.srt.layers.quantization.unquant", "sglang.srt.environ",
            "hcu_sglang.layers.moe.deepep_ep_kernels",
            "hcu_sglang.layers.quantization.hcu_deepgemm_w8a8_utils",
        )}
        modules.update({
            "sglang.srt.utils": Mock(get_bool_env_var=lambda key, default="0": os.getenv(key, default) == "1"),
            "sglang.srt.layers.moe": backend,
            "sglang.srt.layers.moe.token_dispatcher": NS(DispatchOutputChecker=checker),
            "sglang.srt.layers.moe.token_dispatcher.deepep": current,
            "sglang.srt.layers.linear": NS(LinearBase=type("LinearBase", (), {})),
            "sglang.srt.layers.moe.fused_moe_triton": NS(FusedMoE=NS),
            "sglang.srt.layers.quantization.base_config": NS(QuantizationConfig=object, FusedMoEMethodBase=object),
            "sglang.srt.layers.quantization.compressed_tensors.utils": NS(should_ignore_layer=lambda *args: False),
            "sglang.srt.layers.quantization.w8a8_int8": int8,
            "hcu_sglang.layers.moe.deepep_current": current,
            "hcu_sglang.layers.quantization.compressed_marlin": NS(SlimQuantCompressedTensorsMarlinConfig=type("Marlin", (), {})),
            "hcu_sglang.layers.quantization.slimquant_w4a8": NS(SlimQuantW4A8Int8MoEMethod=QuantMethod),
        })
        with (
            patch.dict(sys.modules, modules),
            patch.dict(vars(moe), deepep_current=current),
            patch.dict(vars(quantization)),
        ):
            self.assertTrue(import_module("hcu_sglang.layers.moe.deepgemm_int8").requested())
            hooks = import_module("hcu_sglang.layers.moe.deepep_fp8")
            w8 = import_module("hcu_sglang.layers.moe.deepep_int8")
            w4 = import_module("hcu_sglang.layers.moe.deepep_w4a8")
            slim = import_module("hcu_sglang.layers.quantization.slimquant_config")
            is_slim = view.quantization == "slimquant_w4a8"
            for mixed in ((False, True) if is_slim else (False,)):
                layer = NS(dispatcher=Dispatcher(), moe_runner_config=NS(activation="silu"))
                hipc = is_slim and not mixed
                if is_slim:
                    config = slim.SlimQuantW4A8Int8Config(dict(metadata, moe_int8_layers=[3] if mixed else []))
                    config.apply_weight_name_mapper(NS(apply_list=lambda xs: [x.replace("layers.3", "decoder") for x in xs]))
                else:
                    config = int8.W8A8Int8Config()
                layer.quant_method = config.get_quant_method(layer, "model.decoder.mlp.experts")
                self.assertIs(isinstance(layer.quant_method, int8.W8A8Int8MoEMethod), not hipc)
                hooks.around_ep_init(lambda layer, quant_config: None, layer, quant_config=config)
                self.assertIs(layer.use_int8_w8a8_deepgemm, not hipc)
                if hipc:
                    self.assertTrue(layer._hcu_slimquant_w4a8_hipc)
                    self.assertTrue(layer._hcu_slimquant_w4a8_contiguous_hipc)
                else:
                    self.assertTrue(layer.dispatcher.quant_config["hcu_w8a8_int8_dispatch"])
                for masked, layout in ((True, "masked"), (False, "contiguous")):
                    dispatch = NS(masked=masked, topk_ids=1, topk_weights=1)
                    target = f"run_{layout}_moe_core" if hipc else f"forward_groupgemm_w8a8_int8_{layout}"
                    with patch.object(w4 if hipc else w8, target) as kernel:
                        hooks.around_run_moe_core(Mock(side_effect=AssertionError), layer, dispatch)
                        kernel.assert_called_once_with(layer, dispatch)

    def test_flash_fp8_excludes_cli_int8(self):
        config = checkpoint("fp8", flash=True)
        settings = self.apply(config, "--quantization", "w8a8_int8", "--ep-size", "8",
                              "--moe-a2a-backend", "deepep")
        self.assertEqual(settings["SGLANG_USE_FP8_W8A8_MOE"], "1")
        self.assertNotIn("SGLANG_INT8_DEEPGEMM_ASM", settings)
        view = NS(
            model_path=str(self.path), quantization="w8a8_int8", moe_a2a_backend="deepep",
            moe_runner_backend="auto", speculative_moe_runner_backend="auto",
        )
        self.resolve_moe(config, view)
        self.assertEqual(view.moe_runner_backend, "auto")
        self.assertEqual(view.speculative_moe_runner_backend, "auto")

    def test_flash_runner_exclusions(self):
        for method in ("slimquant_w4a8", "w8a8_int8"):
            config = checkpoint(method, flash=True)
            self.assertEqual(self.resolve_runner(config), "deep_gemm")
            self.assertEqual(self.resolve_runner(config, hcu=False), "auto")
            self.assertEqual(self.resolve_runner(config, a2a="none"), "auto")
            self.assertEqual(self.resolve_runner(config, runner="triton"), "triton")
            other = checkpoint(method, flash=True)
            other["text_config"]["hidden_size"] = 6144
            self.assertEqual(self.resolve_runner(other), "auto")
            view = NS(
                model_path=str(self.path), moe_a2a_backend="deepep", moe_runner_backend="auto",
                speculative_moe_runner_backend="auto", speculative_moe_a2a_backend="none",
            )
            self.resolve_moe(config, view)
            self.assertEqual(view.moe_runner_backend, "deep_gemm")
            self.assertEqual(view.speculative_moe_runner_backend, "auto")
            view.speculative_moe_a2a_backend = "deepep"
            self.resolve_moe(config, view)
            self.assertEqual(view.speculative_moe_runner_backend, "deep_gemm")
            with patch.dict(os.environ, {"SGLANG_USE_DEEPGEMM_MOE": "0"}):
                self.assertEqual(self.resolve_runner(config), "auto")
        self.assertEqual(self.resolve_runner(checkpoint("slimquant_w4a8_marlin", True)), "auto")

    def test_glm53_deepep_runner_and_quant_method(self):
        config = checkpoint("w4a8")
        config["architectures"] = ["GlmMoeDsaForCausalLM"]
        quant = config["quantization_config"]
        quant["format"] = "pack-quantized"
        group = quant["config_groups"]["experts"]
        group["weights"].update(symmetric=True, actorder=None)
        group["input_activations"]["symmetric"] = True
        backend = Enum("Backend", {"DEEPEP": "deepep", "AUTO": "auto"})
        self.assertEqual(
            self.resolve_runner(config, backend.DEEPEP, backend.AUTO), "deep_gemm"
        )
        (self.path / "config.json").write_text(json.dumps(config))
        runner = self.resolve_runner(None)
        self.assertEqual(runner, "deep_gemm")
        self.assertEqual(self.resolve_runner(checkpoint("fp8")), "auto")

        scheme = {k: NS(**group[k]) for k in ("weights", "input_activations")}
        ct = NS(
            quant_format=quant["format"],
            target_scheme_map={},
            ignore=[],
            _add_fused_moe_to_target_scheme_map=Mock(),
            get_scheme_dict=Mock(return_value=scheme),
            _is_dynamic_token_w4a8=lambda w, a: (
                w.num_bits == 4 and a.num_bits == 8 and a.dynamic
            ),
        )
        moe = NS(
            get_deepep_mode=Mock(),
            get_moe_a2a_backend=lambda: NS(is_megamoe=lambda: False, is_deepep=lambda: True),
            get_moe_runner_backend=lambda: NS(is_deep_gemm=lambda: runner == "deep_gemm"),
        )
        modules = {
            "torch": Mock(), "torch.nn": Mock(), "torch.nn.functional": Mock(),
            "compressed_tensors": NS(
                CompressionFormat=NS(pack_quantized=NS(value="pack-quantized"))
            ),
            "compressed_tensors.quantization": NS(
                QuantizationStrategy=NS(CHANNEL="channel"),
                QuantizationType=NS(INT="int"),
            ),
            "sglang.srt.layers.moe.utils": moe,
            "sglang.srt.layers.moe.fused_moe_triton": NS(FusedMoE=NS),
            "sglang.srt.layers.quantization.base_config": NS(FusedMoEMethodBase=object),
            "sglang.srt.layers.utils": NS(set_weight_attrs=Mock()),
            "hcu_sglang.layers.quantization.w4a8_utils": NS(w4a8_weight_repack_impl=Mock()),
        }
        with patch.dict(sys.modules, modules):
            impl = import_module("hcu_sglang.layers.quantization.compressed_w4a8")
            method = impl.around_get_quant_method(
                Mock(side_effect=AssertionError), ct, NS(moe_ep_size=8),
                "model.layers.3.mlp.experts",
            )
            self.assertIsInstance(method, impl.HCUW4A8Int8DeepEPMoEMethod)
            self.assertFalse(method.use_mega_moe)

    def test_glm53_runner_exclusions(self):
        config = checkpoint("w4a8")
        for runner in ("triton", "aiter", "cutlass", "flashinfer_trtllm"):
            with self.subTest(runner=runner):
                self.assertEqual(self.resolve_runner(config, runner=runner), runner)
        self.assertEqual(self.resolve_runner(config, a2a="none"), "auto")
        self.assertEqual(self.resolve_runner(config, hcu=False), "auto")
        for other in (
            checkpoint("fp8"), checkpoint("w4a8", flash=True),
            dict(config, model_type="deepseek_v3"), dict(config, num_hidden_layers=77),
            dict(config, architectures=["DeepseekV3ForCausalLM"]),
        ):
            self.assertEqual(self.resolve_runner(other), "auto")
        group = config["quantization_config"]["config_groups"]["experts"]
        for changes in (
            {"num_bits": 8}, {"strategy": "group"}, {"symmetric": False}, {"actorder": "group"}
        ):
            with self.subTest(weights=changes), patch.dict(group["weights"], changes):
                self.assertEqual(self.resolve_runner(config), "auto")
        group["input_activations"]["dynamic"] = False
        self.assertEqual(self.resolve_runner(config), "auto")

    def test_tp_and_explicit_environment(self):
        os.environ["SGLANG_HCU_USE_LIGHTOP_ROPE"] = "0"
        settings = self.apply(checkpoint("w4a8"), "--tp-size=8")
        self.assertEqual(settings["SGLANG_W4A8_TPMOE_BACKEND"], "lightop")
        self.assertEqual(settings["SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE"], "1")
        self.assertEqual(settings["SGLANG_DSA_MQA_SPLIT_BY_SEQ"], "1")
        self.assertNotIn("SGLANG_HCU_USE_LIGHTOP_ROPE", settings)
        self.assertEqual(os.environ["SGLANG_HCU_USE_LIGHTOP_ROPE"], "0")
        self.assertEqual(apply_glm53_serve_defaults(["serve", str(self.path)]), {})

    def test_w4a8_roles(self):
        for role, backend in (
            ("prefill", "megamoe"),
            ("decode", "deepep"),
            ("null", "deepep"),
        ):
            with self.subTest(role=role), patch.dict(os.environ, clear=True):
                s = self.apply(
                    checkpoint("w4a8"),
                    "--disaggregation-mode",
                    role,
                    "--moe-a2a-backend=" + backend,
                    "--ep-size=8",
                )
                self.assertEqual(s["SGLANG_DSA_FUSE_TOPK"], "1")
                self.assertEqual(s["HCU_W4A8_MOE"], "native")
                if role == "prefill":
                    self.assertEqual(s["SGLANG_ENABLE_PP_SPEC"], "0")
                    self.assertEqual(s["MEGAMOE_DCU_PEER_MEMORY"], "ipc")
                    self.assertNotIn("SGLANG_USE_W4A8_MASKED_HIPC", s)
                else:
                    self.assertEqual(s["SGLANG_USE_W4A8_MASKED_HIPC"], "1")
                    self.assertNotIn("SGLANG_HCU_MEGA_MOE_RUNTIME", s)

    def test_dcp_and_fp8(self):
        config = checkpoint("fp8")
        s = self.apply(
            config, "--enable-dp-attention", "--dp-size=2", "--dcp-size", "4"
        )
        self.assertEqual(s["SGLANG_DSA_FUSE_TOPK"], "0")
        self.assertEqual(s["SGLANG_DISABLE_DSA_INDEXER_FUSION"], "1")
        self.assertEqual(s["SGLANG_GLM_HCU_GEMM"], "1")
        for pp in (1, 2):
            with self.subTest(pp=pp), patch.dict(os.environ, clear=True):
                s = apply_glm53_serve_defaults(
                    [
                        "--model-path=" + str(self.path),
                        "--disaggregation-mode=prefill",
                        f"--pp-size={pp}",
                    ]
                )
                self.assertEqual("SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD" in s, pp == 1)
                self.assertEqual(s["SGLANG_ENABLE_PP_SPEC"], "0")

    @unittest.skipUnless(os.getenv("SGLANG_SOURCE_ROOT"), "requires SGLang 1.0.0 sources")
    def test_channel_fp8_repack_requires_deepep_layer_and_backend(self):
        from functools import cached_property
        from itertools import product
        from runpy import run_path
        from typing import NamedTuple

        import torch

        from tests.runtime.owned_models_cpu import load_definitions

        layers = Path(self.source) / "sglang/srt/layers"
        environ = NS(**run_path(str(layers.parent / "environ.py")))
        with patch.dict(sys.modules, {"sglang.srt.environ": environ}):
            run_path("hcu_sglang/environ.py")["register_envs"]()
        strategy = NS(CHANNEL="channel", TOKEN="token", TENSOR="tensor", BLOCK="block")
        flags = NS(moe=NS(a2a_backend=None, runner_backend=None))
        ctx = {
            "torch": torch, "Enum": Enum, "cached_property": cached_property,
            "os": os,
            "envs": environ.envs,
            "NamedTuple": NamedTuple,
            "get_flags": lambda: flags,
            "CompressedTensorsMoEScheme": object, "QuantizationStrategy": strategy,
            "dataclass": dataclass, "MoeQuantInfo": object, "_use_aiter": False, "is_fp8_fnuz": lambda: False,
            "set_weight_attrs": Mock(), "eager_on_graph": lambda _: lambda fn: fn, "_is_hcu": True,
        }
        load_definitions(layers.parent / "utils/common.py", ["get_bool_env_var"], ctx)
        load_definitions(
            layers / "moe/utils.py",
            [
                "_MoeRunnerBackendPredicates", "MoeRunnerBackend", "MoeA2ABackend",
                "RegisteredMoeRunnerBackend",
                "get_moe_a2a_backend", "get_moe_runner_backend", "get_moe_weight_sizes",
            ],
            ctx,
        )
        load_definitions(layers / "moe/moe_runner/triton.py", ["TritonMoeQuantInfo"], ctx)
        load_definitions(layers / "moe/fused_moe_triton/layer.py", ["FusedMoE", "FusedMoeWeightScaleSupported"], ctx)
        load_definitions(layers / "moe/ep_moe/layer.py", ["DeepEPMoE"], ctx)
        load_definitions(
            layers / "quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py",
            ["CompressedTensorsW8A8Fp8MoE"], ctx,
        )
        load_definitions("hcu_sglang/layers/moe/backend_selection.py", ["will_use_aiter_moe"], ctx)
        load_definitions(layers / "moe/token_dispatcher/base.py", [
            "DispatchOutputFormat", "DispatchOutputChecker", "CombineInputFormat",
        ], ctx)
        load_definitions("hcu_sglang/layers/moe/deepep_current.py", [
            "DeepEPNormalDispatchOutput", "DeepEPLLDispatchOutput",
            "DeepEPNormalCombineInput", "DeepEPLLCombineInput",
        ], ctx)
        ctx["D"] = NS(
            DeepEPNormalCombineInput=ctx["DeepEPNormalCombineInput"],
            DeepEPLLCombineInput=ctx["DeepEPLLCombineInput"],
        )
        load_definitions("hcu_sglang/layers/moe/deepep_fp8.py", [
            "_hcu_legacy_channel_fp8_deepep_enabled", "around_ep_init",
            "_use_hcu_legacy_channel_fp8_deepep", "around_process_weights", "_register_runtime_buffer",
            "_prepare_dsv4_channel_fp8_deepgemm_weights", "get_deepgemm_marlin_weight_pack_fn",
            "_get_deepgemm_shuffle_unique", "around_run_moe_core",
            "forward_groupgemm_w8a8_fp8_contiguous", "forward_groupgemm_w8a8_fp8_masked",
        ], ctx)
        scheme_cls = ctx["CompressedTensorsW8A8Fp8MoE"]
        scheme_cls._register_runtime_buffer = ctx["_register_runtime_buffer"]
        scheme = scheme_cls(NS(strategy=strategy.CHANNEL), NS(strategy=strategy.TOKEN, dynamic=True))
        lightop_backend = ctx["RegisteredMoeRunnerBackend"]("lightop")
        modules = {
            "hcu_sglang.layers.moe.backend_selection": NS(will_use_aiter_moe=ctx["will_use_aiter_moe"]),
            "hcu_sglang.layers.moe.deepep_int8": NS(configure_layer=lambda layer, config: None),
            "sglang.srt.utils": NS(get_bool_env_var=ctx["get_bool_env_var"]),
            "sglang.srt.environ": environ,
            "sglang.srt.layers.moe.token_dispatcher": NS(DispatchOutputChecker=ctx["DispatchOutputChecker"]),
            "sglang.srt.layers.moe": NS(
                get_moe_a2a_backend=ctx["get_moe_a2a_backend"],
                get_moe_runner_backend=ctx["get_moe_runner_backend"],
            ),
            "sglang.srt.layers.moe.ep_moe.layer": NS(DeepEPMoE=ctx["DeepEPMoE"]),
            "sglang.srt.layers.moe.fused_moe_triton": NS(
                FusedMoeWeightScaleSupported=ctx["FusedMoeWeightScaleSupported"]
            ),
        }
        compat_hits = set()
        for name, backend, (runner, role), deepgemm, fp8, rocm, aiter, int4 in product(
            ("FusedMoE", "DeepEPMoE"),
            ("none", "mooncake", "deepep"),
            (
                ("auto", "null"), ("auto", "decode"), ("deep_gemm", "decode"),
                ("lightop", "null"), ("triton", "null"), ("aiter", "null"),
            ),
            (None, "0", "1"),
            (None, "0", "1"),
            (False, True),
            (False, True),
            (False, True),
        ):
            with (
                self.subTest(
                    layer=name, backend=backend, runner=runner, role=role,
                    deepgemm=deepgemm, fp8=fp8, rocm=rocm, aiter=aiter, int4=int4,
                ),
                patch.dict(sys.modules, modules),
                patch.dict(os.environ, clear=True),
            ):
                ep = 1 if backend == "none" else 8
                if deepgemm == fp8 == "1":
                    settings = self.apply(
                        checkpoint("fp8"), "--tp-size", "8", "--ep-size", str(ep), "--attn-dp-size", str(ep),
                        "--moe-a2a-backend", backend, "--disaggregation-mode", role,
                    )
                    self.assertEqual(settings["SGLANG_USE_DEEPGEMM_MOE"], "1")
                    self.assertEqual(settings["SGLANG_USE_FP8_W8A8_MOE"], "1")
                else:
                    if deepgemm is not None:
                        os.environ["SGLANG_USE_DEEPGEMM_MOE"] = deepgemm
                    if fp8 is not None:
                        os.environ["SGLANG_USE_FP8_W8A8_MOE"] = fp8
                os.environ["SGLANG_ROCM_USE_AITER_MOE"] = "1" if rocm else "0"
                if aiter or role == "decode":
                    os.environ["SGLANG_USE_AITER"] = "1" if aiter else "0"
                if int4 or role == "decode":
                    os.environ["SGLANG_INT4_WEIGHT"] = "1" if int4 else "0"
                flags.moe.a2a_backend = ctx["MoeA2ABackend"](backend)
                flags.moe.runner_backend = (
                    lightop_backend if runner == "lightop" else ctx["MoeRunnerBackend"](runner)
                )
                if backend == "deepep" and runner == "auto":
                    self.assertIs(ctx["will_use_aiter_moe"](), rocm or aiter or int4)
                auto = runner == "auto" and not (aiter or int4) and (not rocm or deepgemm == fp8 == "1")
                enabled = (
                    backend == "deepep" and "0" not in (deepgemm, fp8)
                    and (runner == "deep_gemm" or auto)
                )
                self.assertIs(ctx["_hcu_legacy_channel_fp8_deepep_enabled"](), enabled)
                with patch.dict(ctx, _is_hcu=False):
                    self.assertFalse(ctx["_hcu_legacy_channel_fp8_deepep_enabled"]())
                repack = name == "DeepEPMoE" and enabled
                ctx["get_disagg"] = Mock(return_value=NS(disaggregation_mode=role))
                contiguous, masked = Mock(side_effect=torch.clone), Mock(side_effect=torch.clone)
                sys.modules["deepgemm"] = NS(marlin_fp8_contiguous_weight=contiguous, marlin_fp8_masked_weight=masked)
                layer = object.__new__(ctx[name])
                torch.nn.Module.__init__(layer)
                layer.scheme = scheme
                layer.moe_ep_size, layer.moe_tp_size = ep, 8 // ep
                layer.moe_runner_config = NS(activation="silu", is_gated=True, gemm1_alpha=None, gemm1_clamp_limit=None)
                scheme.create_weights(layer, 16 // ep, 128, 64 // layer.moe_tp_size, torch.bfloat16)
                if name == "DeepEPMoE":
                    dispatch = {}
                    layer.dispatcher = NS(set_quant_config=dispatch.update)
                    ctx["around_ep_init"](lambda layer: None, layer)
                    self.assertIs(dispatch.get("hcu_legacy_groupgemm", False), repack)
                    self.assertIs(dispatch.get("hcu_w8a8_fp8_dispatch", False), repack)
                w13, w2 = layer.w13_weight, layer.w2_weight
                ctx["around_process_weights"](scheme_cls.process_weights_after_loading, scheme, layer)
                if not repack:
                    info = scheme.get_triton_quant_info(layer)
                    self.assertIs(info.w13_weight, w13)
                    self.assertIs(info.w2_weight, w2)
                    self.assertTrue(info.per_channel_quant)
                else:
                    self.assertFalse(hasattr(layer, "w13_weight"))
                    self.assertFalse(hasattr(layer, "w2_weight"))
                    self.assertEqual(layer.w13_weight_deepgemm.shape, w13.shape)
                    self.assertEqual(layer.w2_weight_deepgemm.shape, w2.shape)
                self.assertEqual(contiguous.call_count, 2 if repack and role == "null" else 0)
                self.assertEqual(masked.call_count, 2 if repack and role == "decode" else 0)
                if name == "DeepEPMoE":
                    self.check_channel_fp8_core(ctx, layer, role, repack)
                    if repack and runner == "auto" and rocm:
                        self.assertFalse(layer.deprecate_flag)
                        self.assertTrue(layer.use_fp8_w8a8)
                        self.assertFalse(layer.use_block_quant)
                        compat_hits.add(role)
                        for key, value in (
                            ("activation", "gelu"), ("gemm1_alpha", 1.0),
                            ("gemm1_clamp_limit", 1.0), ("local_shared_experts_without_dispatch", True),
                        ):
                            with patch.object(layer.moe_runner_config, key, value, create=True):
                                self.assertFalse(ctx["_use_hcu_legacy_channel_fp8_deepep"](layer))
                        with patch.object(scheme.weight_quant, "strategy", strategy.BLOCK):
                            self.assertFalse(ctx["_use_hcu_legacy_channel_fp8_deepep"](layer))
                        with patch.object(layer, "scheme", NS(weight_quant=scheme.weight_quant)):
                            self.assertFalse(ctx["_use_hcu_legacy_channel_fp8_deepep"](layer))
        self.assertEqual(compat_hits, {"null", "decode"})

    def check_channel_fp8_core(self, ctx, layer, role, repack):
        torch, dispatcher = ctx["torch"], ctx["D"]
        original = Mock()
        gemm = Mock()
        ids, weights = torch.zeros((1, 1), dtype=torch.int64), torch.ones((1, 1))
        layer.quant_method = layer.scheme
        layer.moe_runner_config.swiglu_limit = None
        if role == "decode":
            x, scales = torch.empty(2, 1, 128, dtype=torch.float8_e4m3fn), torch.ones(2, 1, 1)
            output = ctx["DeepEPLLDispatchOutput"](x, scales, ids, weights, torch.tensor([1, 0]), 1)
            sys.modules["deepgemm"].m_grouped_fp8_gemm_nt_masked = gemm
            ctx["fuse_silu_mul_fp8_quant_ep"] = Mock(return_value=(x[..., :64], scales))
            expected = dispatcher.DeepEPLLCombineInput
        else:
            x, scales = torch.empty(1, 128, dtype=torch.float8_e4m3fn), torch.ones(1, 1)
            output = ctx["DeepEPNormalDispatchOutput"](x, scales, ids, weights, [256, 0])
            ctx.update(
                get_offloader=lambda: NS(forbid_copy_engine_usage=True),
                copy_list_to_gpu_no_ce=torch.tensor,
                _ep_scatter_with_optional_lightop=Mock(return_value=(torch.zeros(256), ids)),
                _ep_gather_with_optional_lightop=Mock(),
                m_grouped_fp8_gemm_nt_contiguous=gemm,
                fuse_silu_mul_fp8_quant=Mock(return_value=(x.expand(256, 128)[:, :64], scales.expand(256, 1))),
            )
            expected = dispatcher.DeepEPNormalCombineInput
        result = ctx["around_run_moe_core"](original, layer, output)
        if not repack:
            original.assert_called_once_with(layer, output)
            self.assertIs(result, original.return_value)
            gemm.assert_not_called()
            return
        original.assert_not_called()
        self.assertIsInstance(result, expected)
        self.assertIs(result.topk_ids, ids)
        self.assertIs(result.topk_weights, weights)
        self.assertEqual(gemm.call_count, 2)
        self.assertIs(gemm.call_args_list[0].args[1][0], layer.w13_weight_deepgemm)
        self.assertIs(gemm.call_args_list[1].args[1][0], layer.w2_weight_deepgemm)

    def test_flash_fp8_tp8_and_pd(self):
        config = checkpoint("fp8", True)
        self.apply(config, "--encoder-only")
        self.assertNotIn("SGLANG_KDA_USE_TILELANG_VERIFY", os.environ)
        self.assertNotIn("W8A8_SUPPORT_METHODS", os.environ)
        for role in ("null", "prefill", "decode"):
            with self.subTest(role=role), patch.dict(os.environ, clear=True):
                s = apply_glm53_serve_defaults(
                    [
                        "serve",
                        str(self.path),
                        "--tp-size=8",
                        "--kv-cache-dtype=bf16",
                        "--disaggregation-mode",
                        role,
                    ]
                )
                self.assertEqual(s["SGLANG_DSA_KPOOL_LIGHTOP_TOPK"], "1")
                self.assertEqual("SGLANG_USE_DEEPGEMM_MOE" in s, role != "null")
                self.assertEqual(
                    "SGLANG_KDA_REPLAYSSM_DEFER_COMMIT" in s, role != "prefill"
                )
                self.assertEqual(
                    "SGLANG_KDA_USE_TILELANG_VERIFY" in s, role != "prefill"
                )

    def test_flash_integer_and_encoder(self):
        for method in ("w8a8_int8", "slimquant_w4a8"):
            config = checkpoint(method, True)
            config["quantization_config"] = config["text_config"].pop(
                "compression_config"
            )
            with self.subTest(method=method), patch.dict(os.environ, clear=True):
                s = self.apply(config, "--attn-dp-size=8", "--ep-size=8")
                self.assertEqual(s["SGLANG_REUSE_W8A8_INT8_EP_MOE_WORKSPACE"], "65536")
                self.assertNotIn("SGLANG_INT8_DEEPGEMM_ASM", s)
                self.assertNotIn("SGLANG_INT8_DEEPGEMM_ASM", os.environ)
                self.assertEqual("HCU_SLIMQUANT" in s, method == "slimquant_w4a8")
                self.assertNotIn("SGLANG_USE_FP8_W8A8_MOE", s)
            with patch.dict(os.environ, clear=True):
                s = self.apply(config, "--encoder-only")
                self.assertEqual(s["SGLANG_USE_LIGHTOP"], "1")
                self.assertNotIn("SGLANG_USE_DEEPGEMM_MOE", s)
                self.assertNotIn("SGLANG_INT8_DEEPGEMM_ASM", os.environ)
            for value in ("0", "1"):
                key = "SGLANG_INT8_DEEPGEMM_ASM"
                with self.subTest(method=method, value=value), patch.dict(
                    os.environ, {key: value}, clear=True
                ):
                    s = self.apply(config, "--disaggregation-mode=decode")
                    self.assertNotIn(key, s)
                    self.assertEqual(os.environ[key], value)

    def test_unrelated_model_dtype_or_device(self):
        self.assertEqual(self.apply({"model_type": "qwen4_exp"}), {})
        self.assertEqual(self.apply(checkpoint("unknown", True)), {})
        self.assertEqual(self.apply(dict(checkpoint("fp8"), num_hidden_layers=77)), {})
        self.detection.is_hcu = lambda: False
        self.assertEqual(self.apply(checkpoint("fp8")), {})
        self.assertEqual(dict(os.environ), {})

    def test_deepep_modes_and_explicit_dcp(self):
        for mode in ("normal", "auto", "low_latency"):
            with (
                self.subTest(mode=mode),
                patch.dict(os.environ, {"SGLANG_DSA_FUSE_TOPK": "1"}, clear=True),
            ):
                s = self.apply(
                    checkpoint("w4a8"),
                    "--moe-a2a-backend=deepep",
                    "--deepep-mode",
                    mode,
                    "--ep-size=8",
                    "--attn-dp-size=2",
                    "--dcp-size=4",
                )
                self.assertNotIn("SGLANG_DSA_FUSE_TOPK", s)
                self.assertEqual(os.environ["SGLANG_DSA_FUSE_TOPK"], "1")
                self.assertEqual("SGLANG_USE_W4A8_MASKED_HIPC" in s, mode != "normal")
                self.assertEqual(
                    "SGLANG_USE_W4A8_CONTIGUOUS_HIPC" in s, mode != "low_latency"
                )

    def test_encoder_without_language_quantization(self):
        config = checkpoint("w8a8_int8", True)
        del config["text_config"]["compression_config"]
        self.assertEqual(self.apply(config), {})
        options = self.apply(config, "--encoder-only")
        self.assertEqual(options["SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT"], "120")
        self.assertNotIn("SGLANG_KDA_USE_TILELANG_VERIFY", options)
        self.assertNotIn("SGLANG_USE_DEEPGEMM_MOE", options)

    def test_official_aliases_last_value_wins(self):
        from hcu_sglang.serve_defaults import _option

        for key, aliases in (
            ("--dcp-size", ["--decode-context-parallel-size"]),
            ("--ep-size", ["--ep", "--expert-parallel-size"]),
            ("--pp-size", ["--pp", "--pipeline-parallel-size"]),
            ("--tp-size", ["--tp", "--tensor-parallel-size"]),
            ("--model-path", ["--model"]),
        ):
            for alias in aliases:
                self.assertEqual(_option([key, "1", alias + "=4"], key), "4")
                self.assertEqual(_option([alias, "4", key + "=1"], key), "1")
        (self.path / "config.json").write_text(json.dumps(checkpoint("fp8")))
        result = apply_glm53_serve_defaults(
            [
                "--model-path",
                "missing",
                "--model",
                str(self.path),
                "--expert-parallel-size=8",
                "--pipeline-parallel-size",
                "2",
                "--disaggregation-mode=prefill",
                "--dcp-size=1",
                "--decode-context-parallel-size",
                "4",
            ]
        )
        self.assertEqual(result["SGLANG_DSA_FUSE_TOPK"], "0")
        self.assertNotIn("SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD", result)

    def test_flash_verify_and_defer_overrides(self):
        verify = "SGLANG_KDA_USE_TILELANG_VERIFY"
        defer = "SGLANG_KDA_REPLAYSSM_DEFER_COMMIT"
        for value in ("0", "off", "false", "YES", "1"):
            with patch.dict(os.environ, {verify: value}, clear=True):
                result = self.apply(checkpoint("fp8", True))
                self.assertEqual(os.environ[verify], value)
                self.assertEqual(defer in result, value in ("YES", "1"))
        with patch.dict(os.environ, {defer: "0"}, clear=True):
            self.apply(checkpoint("fp8", True))
            self.assertEqual(os.environ[defer], "0")
