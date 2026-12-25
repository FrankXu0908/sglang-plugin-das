import importlib.util
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_qkv as qkv


class TestMiniMaxH3QKV(unittest.TestCase):
    def test_independent_projection_switches(self):
        for enabled in (True, False):
            attn = SimpleNamespace(qkv_proj=SimpleNamespace(), out_proj=SimpleNamespace())
            model = SimpleNamespace(blocks=[SimpleNamespace(attn=attn)], _resolve_attention_backend_once=Mock())
            common = SimpleNamespace(get_bool_env_var=lambda name, default: enabled if "QKV" in name else not enabled)
            with patch.object(minimax_h3, "is_hcu", return_value=True), patch.dict(
                "sys.modules", {"sglang.multimodal_gen.runtime.utils.common": common}
            ):
                self.assertIs(minimax_h3.after_post_load_weights(model, model), model)
            model._resolve_attention_backend_once.assert_called_once_with()
            self.assertEqual(getattr(attn.qkv_proj, "_hcu_minimax_h3_qkv", False), enabled)
            self.assertEqual(getattr(attn.out_proj, "_hcu_minimax_h3_outproj", False), not enabled)

    def test_only_marked_projection_dispatches_and_can_decline(self):
        original = Mock(return_value="original")
        layer = SimpleNamespace(_hcu_minimax_h3_qkv=True, weight=object())
        other = SimpleNamespace(weight=layer.weight)
        method, x, bias = object(), object(), object()
        apply = minimax_h3.around_unquantized_linear_apply
        with patch.object(qkv, "try_qkv", side_effect=["fast", None]) as provider:
            self.assertEqual(apply(original, method, layer, x), "fast")
            original.assert_not_called()
            self.assertEqual(apply(original, method, other, x), "original")
            provider.assert_called_once_with(x, layer.weight, None)
            self.assertEqual(apply(original, method, layer, x, bias), "original")
            original.assert_called_with(method, layer, x, bias)
            provider.assert_called_with(x, layer.weight, bias)

    def test_missing_toolchain_is_cached(self):
        qkv._load_kernel.cache_clear()
        self.addCleanup(qkv._load_kernel.cache_clear)
        with patch.object(qkv, "_build", side_effect=FileNotFoundError) as build:
            with self.assertLogs(qkv.__name__, level="WARNING"):
                for _ in range(2):
                    self.assertIsNone(qkv._load_kernel(0))
            build.assert_called_once()

    @torch.no_grad()
    def test_unsupported_inputs_skip_loader(self):
        x = torch.empty(32784, 5376, device="meta", dtype=torch.bfloat16)
        w = torch.empty(10752, 5376, device="meta", dtype=torch.bfloat16)
        with patch.object(qkv, "_load_kernel") as load:
            for a, b, bias in (
                (x[:9456], w, None), (x[:1008], w, None), (x[:9457], w, None),
                (x, w, None), (x[:9456, :512], w, None), (x[:9456], w[:1024], None),
                (x[:9456], w, object()), (x[:9456].float(), w, None),
            ):
                self.assertIsNone(qkv.try_qkv(a, b, bias))
            load.assert_not_called()

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_gfx936_dispatch(self):
        if not qkv._supported_device(0) or shutil.which("aicc") is None:
            self.skipTest("requires gfx936 and aicc")
        if importlib.util.find_spec("tilelang") is None:
            self.skipTest("requires TileLang HCU")
        with torch.cuda.stream(torch.cuda.Stream()):
            x = torch.randn(32784, 5376, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(10752, 5376, device="cuda", dtype=torch.bfloat16)
            with patch.object(qkv, "_load_kernel") as load:
                self.assertIsNone(qkv.try_qkv(x[:9456], w, w[:, 0]))
                self.assertIsNone(qkv.try_qkv(x[:9456].T.contiguous().T, w, None))
                self.assertIsNone(qkv.try_qkv(x.flatten()[1:1 + 9456 * 5376].view(9456, 5376), w, None))
                for rows in (1008, 9457, 32784):
                    self.assertIsNone(qkv.try_qkv(x[:rows], w, None))
                with torch.enable_grad():
                    self.assertIsNone(qkv.try_qkv(x[:9456], w, None))
                with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                    self.assertIsNone(qkv.try_qkv(x[:9456], w, None))
                load.assert_not_called()
            for rows in (1024, 1040, 9456, 18384, 27296, 32768):
                with self.subTest(rows=rows):
                    actual = qkv.try_qkv(x[:rows], w, None)
                    self.assertIsNotNone(actual)
                    ref = torch.nn.functional.linear(x[:rows], w)
                    self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
                    del actual, ref
