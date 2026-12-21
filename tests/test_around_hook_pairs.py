# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.abc
import importlib.util
import logging
import os
import subprocess
import sys
import unittest
from collections import defaultdict
from enum import Enum
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

ROOT = Path(__file__).resolve().parents[1]
HCU = "hcu"
MINIMAX = "hcu_minimax_m31"
OPTIONS = {
    HCU: (
        "SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION",
        "SGLANG_HCU_QWEN_GDN_RMS_INT8_FUSION",
        "SGLANG_HCU_QWEN_RMS_INT8_FUSION",
        "SGLANG_HCU_QWEN_RMS_FP8_FUSION",
        "SGLANG_HCU_QWEN_SILU_INT8_FUSION",
        "SGLANG_USE_FUSED_SILU_MUL_FP8_QUANT",
        "SGLANG_DCP_PACKED_TRANSFER",
        "SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD",
    ),
    MINIMAX: (
        "HCU_PREFILL_CP",
        "HCU_PLUGIN_MINIMAX_M31_FLASHMLA",
        "HCU_PLUGIN_MINIMAX_M31_HISPARSE",
        "SGLANG_OPT_USE_MINIMAX_ROUTER_GEMV",
        "M31_DIAG_DECODE",
        "SGLANG_MINIMAX_EPLB_PREFILL_ONLY",
        "SGLANG_USE_LIGHTOP_MINIMAX_QK_ROPE",
        "SGLANG_HISPARSE_HCU_PIN_HOST_KV",
    ),
}


class Dependency(MagicMock):
    __members__ = {"LIGHTOP": object()}

    def __getattr__(self, name):
        if name == "__qualname__":
            return "Stub"
        return super().__getattr__(name)

    def __mro_entries__(self, bases):
        class Base:
            def __init_subclass__(cls, **kwargs):
                pass

            def init_new(self, iteration_ids=None):
                pass

        return (Base,)


class CpuImports(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    packages = set(
        "aiohttp aiter causal_conv1d compressed_tensors deep_ep deepgemm flash_mla "
        "lightop mate msgspec numpy requests scipy sgl_kernel sglang torch torchaudio transformers triton zmq".split()
    )

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.packages or fullname in {
            "hcu_sglang.models.deepseek.current_v4.attention",
            "hcu_sglang.models.deepseek.current_v4.dspark",
        }:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)

    def exec_module(self, module):
        module.__file__ = module.__name__
        module.__getattr__ = Dependency().__getattr__
        module.__all__ = []
        module.DispatchOutput = module.CombineInput = object
        if module.__name__ == "sglang.srt.layers.moe.topk":
            module.TopK = type("TopK", (), {})


def setup_registry():
    spec = importlib.util.find_spec("sglang")
    sys.meta_path.insert(0, CpuImports())
    import_module("sglang.srt.layers.moe.topk")
    registry = import_module("sglang.srt.plugins.hook_registry")
    environ = import_module("sglang.srt.environ")
    if spec and spec.origin:
        root = Path(spec.origin).parent / "srt"
        for module, path in ((registry, "plugins/hook_registry.py"), (environ, "environ.py")):
            source = importlib.util.spec_from_file_location(module.__name__, root / path)
            source.loader.exec_module(module)
    else:

        class Registry:
            _hooks = defaultdict(list)

            @classmethod
            def register(cls, target, hook, hook_type="after", **kwargs):
                cls._hooks[target].append((hook_type, hook, None))

            @classmethod
            def reset(cls):
                cls._hooks.clear()

            @classmethod
            def _apply_target(cls, target, hooks):
                pass

            @classmethod
            def apply_hooks(cls):
                pass

        registry.HookRegistry = Registry

        class Fields:
            def __getattr__(self, key):
                from hcu_sglang.environ import _ENV_SPECS

                default = _ENV_SPECS.get(key, (None, False))[1]
                return Mock(
                    get=Mock(return_value=os.getenv(key) == "1" if key in os.environ else default)
                )

        environ.envs = Fields()
    return registry


def setup_hcu():
    from hcu_sglang.utils import detection

    detection.is_hcu = lambda: True
    utils = import_module("sglang.srt.utils")
    utils.get_bool_env_var = lambda key, default=False: (
        os.getenv(key, str(default)).lower() in ("true", "1")
    )
    import_module("sglang.srt.distributed.parallel_state")
    import_module("sglang.srt.models.qwen4_exp").VocabParallelEmbedding = object
    ds = import_module("sglang.srt.models.deepseek_v4_dspark")
    ds.torch = import_module("torch")
    ds.nn = ds.torch.nn
    ds.TpModelWorker = object

    from hcu_sglang.environ import register_envs

    register_envs()
    from hcu_sglang import speculative_dspark_worker as worker
    from hcu_sglang.layers.attention.linear import kda_backend
    from hcu_sglang.mem_cache import prefix_protocol

    # Only host-class rebinding needs the complete SGLang runtime.
    prefix_protocol._extend_schema = Mock()
    worker._bind = kda_backend._bind = lambda raw, *args: raw
    for module, names in (
        (worker.M, ["DeepseekV4ForCausalLMDSpark"]),
        (worker.W, ["DSparkWorkerV2"]),
        (kda_backend.K, ["KDAKernelDispatcher", "KDAAttnBackend"]),
        (kda_backend.H, ["MambaAttnBackendBase", "HybridLinearAttnBackend"]),
    ):
        for name in names:
            setattr(module, name, type(name, (), {}))


def probe(plugin, mode):
    os.environ.clear()
    os.environ["SGLANG_PLUGINS"] = plugin
    if mode == "options":
        os.environ.update(dict.fromkeys(OPTIONS[plugin], "1"))
        if plugin == HCU:
            os.environ["SGLANG_GEMM_BACKEND"] = "torch"
    if mode == "day0":
        os.environ["HCU_KIMI31_DAY0"] = "1"
    registry = setup_registry()
    if plugin == HCU and mode != "day0":
        setup_hcu()
    else:
        from hcu_sglang.utils import detection

        detection.is_hcu = lambda: True
    import hcu_sglang
    from hcu_sglang import hook_guard
    from hcu_sglang.models import minimax_m31

    check = unittest.TestCase()
    register = hcu_sglang.register if plugin == HCU else minimax_m31.register
    if plugin == MINIMAX:
        with patch.dict(os.environ, SGLANG_PLUGINS="hcu,hcu_minimax_m31"):
            minimax_m31.register()
        check.assertFalse(registry.HookRegistry._hooks)
    register()
    hooks = registry.HookRegistry._hooks
    before = {target: list(entries) for target, entries in hooks.items()}
    check.assertTrue(before)
    register()
    minimax_m31.register()
    check.assertEqual(hooks, before)

    logger = logging.getLogger(registry.__name__)
    check.assertTrue(any(isinstance(f, hook_guard._KnownPairFilter) for f in logger.filters))
    pairs = {}
    for target, entries in hooks.items():
        around = [fn for kind, fn, _ in entries if kind == registry.HookType.AROUND]
        if len(around) <= 1:
            continue
        check.assertIn(target, hook_guard.SAFE_AROUND_PAIRS)
        check.assertFalse(logger.filter(notice(target, [plugin] * len(around))), target)
        names = [fn.func if isinstance(fn, partial) else fn for fn in around]
        pairs[target] = [fn.__module__.split(".")[-1] for fn in names]
        if target.endswith(".prepare_paged_mha_query"):
            check.assertEqual(
                [fn.__name__ for fn in names],
                ["around_prepare_paged_mha_query", "prepare_paged_mha_query"],
            )

    expected = {
        (HCU, "default"): 10,
        (HCU, "options"): 15,
        (HCU, "day0"): 0,
        (MINIMAX, "default"): 0,
        (MINIMAX, "options"): 2,
    }
    check.assertEqual(len(pairs), expected[plugin, mode], pairs)
    if plugin == HCU and mode != "day0":
        # Where the host's MambaComponent carries the checkpoint state itself (v1.0.0 does), the plugin's
        # copies of it stay off and the host's methods run alone.
        from hcu_sglang.mem_cache.cpu_cache import host_carries_mamba_checkpoint_state

        around = [] if host_carries_mamba_checkpoint_state() else ["hcu_sglang.mem_cache.cpu_cache"]
        for method in ("build_external_linker_transfer", "update_external_linker_load"):
            target = "sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent." + method
            check.assertEqual(
                [
                    fn.__module__
                    for kind, fn, _ in hooks.get(target, ())
                    if kind == registry.HookType.AROUND
                ],
                around,
            )
        from hcu_sglang.layers.quantization.channelwise_fp8 import ChannelwiseFp8Method

        method = Mock(spec=ChannelwiseFp8Method)
        head = Mock(quant_method=method)
        inner = hooks[hook_guard._LM_HEAD][0][1]
        result = inner(Mock(), Mock(use_fp32_lm_head=True), None, head, out=None)
        check.assertIs(result, method.apply_with_output_dtype.return_value)
        modules = ["channelwise_fp8_heads", "glm53_decode"]
        if mode == "options":
            modules.append("hooks")
            original, buffer = Mock(), object()
            processor = Mock(use_fp32_lm_head=True)
            chain = original
            for kind, fn, _ in hooks[hook_guard._LM_HEAD]:
                if kind == registry.HookType.AROUND:
                    chain = partial(fn, chain)
            with patch("hcu_sglang.layers.gemm.hooks._provider_logits") as provider:
                check.assertIs(chain(processor, None, None, out=None), provider.return_value)
                provider.assert_called_once_with(None, None, None, True)
                original.assert_not_called()
            with patch("hcu_sglang.layers.gemm.hooks._provider_logits", return_value=None):
                legacy = Mock()
                hooks[hook_guard._LM_HEAD][-1][1](legacy, processor, None, None, out=None)
                legacy.assert_called_once_with(processor, None, None, None)
            result = chain(processor, None, None, out=buffer)
            check.assertIs(result, original.return_value)
            original.assert_called_once_with(processor, None, None, None, out=buffer)
        check.assertEqual(pairs[hook_guard._LM_HEAD], modules)
    if plugin == MINIMAX and mode == "options":
        check.assertEqual(
            pairs[hook_guard._M31_MOE],
            [
                "minimax_m31_prefill_overlap",
                "minimax_m31_decode_diagnostics",
            ],
        )

    def signature(entries):
        return [
            (kind, fn.__module__, fn.__qualname__)
            for kind, hook, _ in entries
            for fn in [hook.func if isinstance(hook, partial) else hook]
        ]

    for reset in (registry.HookRegistry.reset, hooks.clear):
        reset()
        check.assertFalse(registry.HookRegistry._hooks)
        register()
        restored = registry.HookRegistry._hooks
        check.assertEqual(set(restored), set(before))
        for target, entries in before.items():
            check.assertEqual(signature(restored[target]), signature(entries), target)


def notice(target, plugins):
    sources = ", ".join(f"plugin={name}, dist=hcu-sglang-plugin" for name in plugins)
    return logging.LogRecord(
        "sglang.srt.plugins.hook_registry",
        logging.WARNING,
        __file__,
        1,
        "Multiple AROUND hooks on '%s' (%d hooks, from: %s). If any AROUND hook "
        "skips calling original_fn, inner hooks will be bypassed.",
        (target, len(plugins), sources),
        None,
    )


class AroundHookTests(unittest.TestCase):
    def test_real_registration(self):
        for plugin, mode in (
            (HCU, "default"),
            (HCU, "options"),
            (HCU, "day0"),
            (MINIMAX, "default"),
            (MINIMAX, "options"),
        ):
            with self.subTest(plugin=plugin, mode=mode):
                result = subprocess.run(
                    [sys.executable, __file__, "--probe", plugin, mode],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(map(str, sys.path))},
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_failed_registration_recovers_after_reset_or_clear(self):
        from hcu_sglang import hook_guard

        for partial in (False, True):
            for method in ("reset", "clear"):
                with self.subTest(partial=partial, method=method):
                    class Registry:
                        _hooks = {}

                        @classmethod
                        def reset(cls):
                            cls._hooks = {}

                    def fail():
                        if partial:
                            Registry._hooks["target"] = [fail]
                        raise ValueError("registration failed")

                    def retry():
                        Registry._hooks.setdefault("target", []).append(retry)

                    module = Mock(HookRegistry=Registry)
                    with (
                        patch.object(hook_guard, "import_module", return_value=module),
                        patch.dict(os.environ, HCU_HOOK_GUARD="0"),
                    ):
                        with self.assertRaises(ValueError):
                            hook_guard.register_once(fail)
                        if partial:
                            with self.assertRaisesRegex(RuntimeError, "failed HCU"):
                                hook_guard.register_once(retry)
                        if method == "reset":
                            Registry.reset()
                        else:
                            Registry._hooks.clear()
                        hook_guard.register_once(retry)
                        self.assertEqual(Registry._hooks, {"target": [retry]})

    def test_reentrant_and_failed_registration_cannot_append_twice(self):
        from hcu_sglang import hook_guard

        registry = type("Registry", (), {})
        module = Mock(HookRegistry=registry, __name__="test.registry")
        calls = []

        def register():
            calls.append("partial")
            hook_guard.register_once(register)
            raise ValueError("failed midway")

        with (
            patch.object(hook_guard, "import_module", return_value=module),
            patch.dict(os.environ, HCU_HOOK_GUARD="0"),
        ):
            with self.assertRaisesRegex(ValueError, "failed midway"):
                hook_guard.register_once(register)
            with self.assertRaisesRegex(RuntimeError, "failed HCU"):
                hook_guard.register_once(register)
        self.assertEqual(calls, ["partial"])

    def test_unexpected_counts_sources_and_targets_remain_visible(self):
        from hcu_sglang import hook_guard

        filt = hook_guard._KnownPairFilter()
        target = "sglang.srt.model_executor.model_runner.ModelRunner.load_model"
        self.assertFalse(filt.filter(notice(target, [HCU] * 2)))
        self.assertTrue(filt.filter(notice(target, [HCU] * 3)))
        self.assertTrue(filt.filter(notice(target, [HCU, "other"])))
        self.assertTrue(filt.filter(notice(target + "_other", [HCU] * 2)))
        self.assertTrue(filt.filter(notice(hook_guard._LM_HEAD, [HCU] * 4)))
        self.assertTrue(filt.filter(notice(hook_guard._M31_MOE, [HCU] * 3)))
        self.assertTrue(filt.filter(notice(hook_guard._M31_MOE, [MINIMAX, "other"])))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(*sys.argv[2:])
    else:
        unittest.main()
