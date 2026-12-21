import json
import os
import sys
import tempfile
import unittest
from enum import Enum
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace as NS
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
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(tmp) / "renamed-int8"
        self.path.mkdir()
        self.detection = NS(is_hcu=lambda: True)
        self.enterContext(
            patch.dict(sys.modules, {"hcu_sglang.utils.detection": self.detection})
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
        self.assertIsNone(view.speculative_moe_runner_backend)
        return view.moe_runner_backend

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
                self.assertEqual(s["SGLANG_INT8_DEEPGEMM_ASM"], "1")
                self.assertEqual("HCU_SLIMQUANT" in s, method == "slimquant_w4a8")
                self.assertNotIn("SGLANG_USE_FP8_W8A8_MOE", s)
            with patch.dict(os.environ, clear=True):
                s = self.apply(config, "--encoder-only")
                self.assertEqual(s["SGLANG_USE_LIGHTOP"], "1")
                self.assertNotIn("SGLANG_USE_DEEPGEMM_MOE", s)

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
