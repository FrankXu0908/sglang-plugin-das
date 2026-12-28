import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_gemm as gemm


class TestMiniMaxH3Gemm(unittest.TestCase):
    def test_independent_projection_switches(self):
        names = ("QKV_GEMM", "FC1_GEMM", "FC2_GEMM", "OUTPROJ_HIPBLASLT")
        for disabled in (None, *names):
            def enabled(name, default):
                return default == "true" and name != f"SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_{disabled}"

            attn = SimpleNamespace(qkv_proj=SimpleNamespace(), out_proj=SimpleNamespace())
            mlp = SimpleNamespace(fc1=SimpleNamespace(), fc2=SimpleNamespace())
            block = SimpleNamespace(attn=attn, mlp=mlp)
            model = SimpleNamespace(blocks=[block], _resolve_attention_backend_once=Mock())
            common = SimpleNamespace(get_bool_env_var=enabled)
            with patch.object(minimax_h3, "is_hcu", return_value=True), patch.dict(
                "sys.modules", {"sglang.multimodal_gen.runtime.utils.common": common}
            ):
                self.assertIs(minimax_h3.after_post_load_weights(model, model), model)
            model._resolve_attention_backend_once.assert_called_once_with()
            for name, layer in (("qkv", attn.qkv_proj), ("fc1", mlp.fc1), ("fc2", mlp.fc2)):
                expected = None if disabled == f"{name.upper()}_GEMM" else name
                self.assertEqual(getattr(layer, "_hcu_minimax_h3_gemm", None), expected)
            self.assertFalse(hasattr(attn.out_proj, "_hcu_minimax_h3_gemm"))
            self.assertEqual(
                getattr(attn.out_proj, "_hcu_minimax_h3_outproj", False), disabled != "OUTPROJ_HIPBLASLT"
            )

    def test_only_marked_projection_dispatches_and_can_decline(self):
        original = Mock(return_value="original")
        layer = SimpleNamespace(_hcu_minimax_h3_gemm="fc2", weight=object())
        other = SimpleNamespace(weight=layer.weight)
        method, x, bias = object(), object(), object()
        apply = minimax_h3.around_unquantized_linear_apply
        with patch.object(gemm, "try_gemm", side_effect=["fast", None]) as provider:
            self.assertEqual(apply(original, method, layer, x), "fast")
            original.assert_not_called()
            self.assertEqual(apply(original, method, other, x), "original")
            provider.assert_called_once_with("fc2", x, layer.weight, None)
            self.assertEqual(apply(original, method, layer, x, bias), "original")
            original.assert_called_with(method, layer, x, bias)
            provider.assert_called_with("fc2", x, layer.weight, bias)

    def test_cached_build_does_not_spawn_compiler(self):
        gemm._build.cache_clear()
        self.addCleanup(gemm._build.cache_clear)

        def compile_kernel(command, **kwargs):
            self.assertIn("--genco", command)
            Path(command[-1]).write_bytes(b"module")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            driver = root / "bin/aicc"
            clang = root / "aillvm/bin/clang++"
            for tool in (driver, clang):
                tool.parent.mkdir(parents=True)
                tool.write_bytes(b"v1")
            spec = SimpleNamespace(origin=str(root / "tilelang/__init__.py"))
            with (
                patch.dict(os.environ, TORCH_EXTENSIONS_DIR=tmp),
                patch.object(gemm.shutil, "which", return_value=str(driver)),
                patch.object(gemm.importlib.util, "find_spec", return_value=spec),
                patch.object(gemm.subprocess, "run", side_effect=compile_kernel) as run,
                patch.object(gemm.subprocess, "check_output") as probe,
            ):
                binary = gemm._build()
                gemm._build.cache_clear()
                self.assertEqual(gemm._build(), binary)
                run.assert_called_once()
                for count, tool in enumerate((driver, clang), 2):
                    gemm._build.cache_clear()
                    tool.write_bytes(b"v2")
                    rebuilt = gemm._build()
                    self.assertNotEqual(rebuilt, binary)
                    self.assertEqual(run.call_count, count)
                    binary = rebuilt
                probe.assert_not_called()

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_single_gpu_projection_shapes(self):
        if not gemm._supported_device(0) or shutil.which("aicc") is None:
            self.skipTest("requires gfx936 and aicc")
        if importlib.util.find_spec("tilelang") is None:
            self.skipTest("requires TileLang HCU")
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        with torch.cuda.stream(torch.cuda.Stream()):
            for name, (n, k) in gemm._SINGLE_SHAPES.items():
                w = torch.randn(n, k, **opts)
                x = torch.randn(1040, k * 2 if name == "fc2" else k, **opts)[:, :k]
                out = gemm.try_gemm(name, x, w, None)
                self.assertIsNotNone(out)
                ref = torch.nn.functional.linear(x, w)
                self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)), name)
                if name == "fc2":
                    dense = gemm.try_gemm(name, x.contiguous(), w, None)
                    self.assertTrue(torch.equal(dense.view(torch.int16), ref.view(torch.int16)))
                self.assertIsNone(gemm.try_gemm(name, x[:1023], w, None))
                self.assertIsNone(gemm.try_gemm(name, x, w, w[:, 0]))
                del out, ref, w, x

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_projection_tails_and_output_guards(self):
        if not gemm._supported_device(0) or not shutil.which("aicc") or not importlib.util.find_spec("tilelang"):
            self.skipTest("requires gfx936, aicc and TileLang HCU")
        opts = {"device": "cuda", "dtype": torch.bfloat16}
        with torch.cuda.stream(torch.cuda.Stream()):
            for tp, shapes in ((1, gemm._SINGLE_SHAPES), (2, gemm._SHAPES)):
                self.assertEqual(set(shapes), {"qkv", "fc1", "fc2"})
                for name, (n, k) in shapes.items():
                    weight = torch.randn(n, k, **opts)
                    for rows in (1025, 1031, 1032, 1039, 1279, 1281, 9457, 13656):
                        with self.subTest(tp=tp, name=name, rows=rows):
                            stride = 2 * k if name == "fc2" else k
                            x = torch.randn(rows, stride, **opts)[:, :k]
                            guarded = torch.full((rows + 512, n), -1.5, **opts)
                            dest = guarded[256:-256]
                            self.assertIs(gemm.try_gemm(name, x, weight, None, out=dest), dest)
                            ref = torch.nn.functional.linear(x, weight)
                            self.assertTrue(torch.equal(dest.view(torch.int16), ref.view(torch.int16)))
                            self.assertTrue((guarded[:256] == -1.5).all().item())
                            self.assertTrue((guarded[-256:] == -1.5).all().item())
                            if name == "fc2":
                                dense = gemm.try_gemm(name, x.contiguous(), weight, None)
                                self.assertTrue(torch.equal(dense.view(torch.int16), ref.view(torch.int16)))
                            del dest, guarded, x, ref
                    del weight

    def test_tp1_outproj_uses_original_linear(self):
        from hcu_sglang.multimodal_gen import minimax_h3_outproj

        weight = torch.empty((5376, 7168), device="meta", dtype=torch.bfloat16)
        x = torch.empty((13648, 7168), device="meta", dtype=torch.bfloat16)
        layer = SimpleNamespace(weight=weight, _hcu_minimax_h3_outproj=True)
        original = Mock(return_value="framework")
        method = object()
        self.assertIsNone(gemm.try_gemm("outproj", x, weight, None))
        with patch.object(gemm, "try_gemm") as custom, patch.object(minimax_h3_outproj, "_load_library") as lib:
            result = minimax_h3.around_unquantized_linear_apply(original, method, layer, x)
            self.assertEqual(result, "framework")
            original.assert_called_once_with(method, layer, x, None)
            custom.assert_not_called()
            lib.assert_not_called()

    def test_missing_toolchain_is_cached(self):
        gemm._load_kernels.cache_clear()
        self.addCleanup(gemm._load_kernels.cache_clear)
        with patch.object(gemm, "_build", side_effect=FileNotFoundError) as build:
            with self.assertLogs(gemm.__name__, level="WARNING"):
                for _ in range(2):
                    self.assertIsNone(gemm._load_kernels(0))
            build.assert_called_once()

    @torch.no_grad()
    def test_unsupported_inputs_skip_loader(self):
        x = torch.empty(32784, 5376, device="meta", dtype=torch.bfloat16)
        w = torch.empty(10752, 5376, device="meta", dtype=torch.bfloat16)
        with patch.object(gemm, "_load_kernels") as load:
            for a, b, bias in (
                (x[:9456], w, None), (x[:1008], w, None), (x[:9457], w, None),
                (x, w, None), (x[:9456, :512], w, None), (x[:9456], w[:1024], None),
                (x[:9456], w, object()), (x[:9456].float(), w, None),
            ):
                self.assertIsNone(gemm.try_gemm("qkv", a, b, bias))
            load.assert_not_called()

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_gfx936_dispatch(self):
        if not gemm._supported_device(0) or shutil.which("aicc") is None:
            self.skipTest("requires gfx936 and aicc")
        if importlib.util.find_spec("tilelang") is None:
            self.skipTest("requires TileLang HCU")
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(32784, 5376, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(10752, 5376, device="cuda", dtype=torch.bfloat16)
            with patch.object(gemm, "_load_kernels") as load:
                self.assertIsNone(gemm.try_gemm("qkv", x[:9456], w, w[:, 0]))
                self.assertIsNone(gemm.try_gemm("qkv", x[:9456].T.contiguous().T, w, None))
                self.assertIsNone(gemm.try_gemm("qkv", x.flatten()[1:1 + 9456 * 5376].view(9456, 5376), w, None))
                for rows in (1008, 32769, 32784):
                    self.assertIsNone(gemm.try_gemm("qkv", x[:rows], w, None))
                with torch.enable_grad():
                    self.assertIsNone(gemm.try_gemm("qkv", x[:9456], w, None))
                with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                    self.assertIsNone(gemm.try_gemm("qkv", x[:9456], w, None))
                load.assert_not_called()
            for rows in (32768, 27296, 18384, 9457, 9456, 1040, 1024):
                with self.subTest(rows=rows):
                    actual = gemm.try_gemm("qkv", x[:rows], w, None)
                    self.assertIsNotNone(actual)
                    ref = torch.nn.functional.linear(x[:rows], w)
                    self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
                    del actual, ref

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_fc1_fc2_with_inplace_swiglu_layout(self):
        if not gemm._supported_device(0) or shutil.which("aicc") is None:
            self.skipTest("requires gfx936 and aicc")
        if importlib.util.find_spec("tilelang") is None:
            self.skipTest("requires TileLang HCU")
        with torch.cuda.stream(torch.cuda.Stream()):
            opts = {"device": "cuda", "dtype": torch.bfloat16}
            x = torch.randn(9456, 5376, **opts)
            fc1 = torch.randn(14336, 5376, **opts)
            fc2 = torch.randn(5376, 7168, **opts)
            with patch.object(gemm, "_load_kernels") as load:
                self.assertIsNone(gemm.try_gemm("qkv", x, fc1, None))
                self.assertIsNone(gemm.try_gemm("fc2", x, fc1, None))
                self.assertIsNone(gemm.try_gemm("outproj", x, fc1, None))
                invalid = torch.empty(1040, 7184, **opts)[:, :7168]
                self.assertIsNone(gemm.try_gemm("fc2", invalid, fc2, None))
                load.assert_not_called()
            for rows in (9456, 9455, 1040, 1024):
                with self.subTest(rows=rows):
                    hidden = gemm.try_gemm("fc1", x[:rows], fc1, None)
                    expected = torch.nn.functional.linear(x[:rows], fc1)
                    self.assertTrue(torch.equal(hidden.view(torch.int16), expected.view(torch.int16)))
                    gate, up = hidden.chunk(2, dim=1)
                    gate.copy_(torch.nn.functional.silu(gate) * up)
                    self.assertEqual(gate.stride(), (14336, 1))
                    destination = torch.empty_like(x[:rows])
                    for invalid in (destination[:, :-1], destination.t(), hidden[:, :5376], gate):
                        with self.assertRaises(ValueError):
                            gemm.try_gemm("fc2", gate, fc2, None, out=invalid)
                    with self.assertRaises(ValueError):
                        gemm.try_gemm("fc2", gate, fc2, None, out=hidden.view(-1)[:rows * 5376].view(rows, 5376))
                    for activation in (gate, gate.contiguous()):
                        actual = gemm.try_gemm("fc2", activation, fc2, None)
                        result = gemm.try_gemm("fc2", activation, fc2, None, out=destination)
                        self.assertIs(result, destination)
                        self.assertTrue(torch.equal(result.view(torch.int16), actual.view(torch.int16)))
                        ref = torch.nn.functional.linear(activation, fc2)
                        self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
