import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3_bf16_ops as ops
from hcu_sglang.multimodal_gen import minimax_h3_modulation as modulation


class H3Bf16OpsTests(unittest.TestCase):
    def test_scope_is_limited_to_nonquantized_backbone(self):
        for prefix, quant, expected in (
            ("blocks.0", None, True), ("token_refiner.blocks.0", None, False),
            ("blocks.0", object(), False), ("final_layer", None, False),
        ):
            layer = SimpleNamespace()
            with patch.object(modulation, "is_hcu", return_value=True):
                modulation.after_layer_init(None, layer, None, quant, prefix=prefix)
            with self.assertRaisesRegex(RuntimeError, "stop"):
                def forward(block):
                    self.assertEqual(ops._ACTIVE.get(), expected)
                    raise RuntimeError("stop")
                modulation.around_layer_forward(forward, layer)
            self.assertFalse(ops._ACTIVE.get())

    def test_native_library_is_optional(self):
        for value, exists in (("0", True), ("1", False)):
            with patch.dict(os.environ, H3_BF16_OPS=value), patch.object(
                ops.Path, "is_file", return_value=exists
            ), patch.object(ops.ctypes, "CDLL") as load:
                self.assertIsNone(ops._library.__wrapped__())
                load.assert_not_called()

    def test_ineligible_inputs_do_not_launch(self):
        x = torch.empty((3, 5376), dtype=torch.bfloat16)
        table = x[:1]
        idx = torch.zeros(3, dtype=torch.long)
        original = Mock()
        token = ops._ACTIVE.set(True)
        self.addCleanup(ops._ACTIVE.reset, token)
        with torch.no_grad(), patch.object(ops, "_launch") as launch:
            ops.around_adaln(original, x, x[0], table, table, idx, 1e-5)
            ops.around_gate_adaln(original, x, table, x, x[0], table, table, idx, 1e-5)
            ops.around_gate(original, x, table, x, idx)
            ops.around_swiglu(original, x, reuse_input=False)
            self.assertEqual(original.call_count, 4)
            self.assertIsNone(ops.try_attend(
                None, x, x, x, x, rope_cache=None, cu_seqlens=None,
                cu_seqlens_host=None, max_seqlen=3, subblock_sparse_query_block_mask=None,
                ulysses_active=True, ring_active=False,
            ))
            launch.assert_not_called()

    def test_modulation_layout_guards(self):
        x = torch.empty((5, 5376), dtype=torch.bfloat16)
        table = torch.empty((3, 32256), dtype=x.dtype)
        a, b = table.chunk(6, 1)[:2]
        idx = torch.zeros(5, dtype=torch.long)
        with patch.object(ops, "_eligible", return_value=True):
            self.assertTrue(ops._modulation(x, idx, x, a, b))
            self.assertFalse(ops._modulation(x, idx.int(), x, a, b))
            self.assertFalse(ops._modulation(x, idx, x, a, b.contiguous()))
            self.assertFalse(ops._modulation(x, idx, x, table[:, 1:5377]))
            self.assertFalse(ops._modulation(x, idx, x.float(), a, b))

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    @torch.no_grad()
    def test_native_rounding_and_layout(self):
        if ops.get_gcn_arch(0).split(":")[0] != "gfx936" or ops._library() is None:
            self.skipTest("requires gfx936 and precompiled H3 BF16 ops")
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit

        token = ops._ACTIVE.set(True)
        self.addCleanup(ops._ACTIVE.reset, token)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

        n = 17
        indices = torch.arange(n, device="cuda") % 3
        w, x, y = rand(5376), rand(n, 5376), rand(n, 5376)
        shift, scale, gate = rand(3, 32256).chunk(6, 1)[:3]
        reject = Mock(side_effect=AssertionError("unexpected fallback"))
        first = ops.around_adaln(reject, x, w, shift, scale, indices, 1e-5)
        residual = ops.around_gate(reject, x.clone(), gate, y, indices)
        inp = x.clone()
        got = ops.around_gate_adaln(reject, inp, gate, y, w, shift, scale, indices, 1e-5)
        hidden = rand(n, 14336)
        act = ops.around_swiglu(reject, hidden.clone(), reuse_input=True)
        parts = rand(4, n, 1, 7, 128)
        merged = ops._merge(parts)
        q, k, v = rand(n, 3, 28, 128).unbind(1)
        q.fill_(1)
        k.fill_(-1)
        wq, wk = rand(128), rand(128)
        cache = rand(n, 96)
        cache[:, :48] = 0
        cache[:, 48:] = 1
        pos = torch.arange(n, device="cuda")
        packed = ops._pack(x, q, k, v, wq, wk, cache, pos, 1e-5)
        self.assertIsNone(ops._pack(x, q.contiguous(), k, v, wq, wk, cache, pos, 1e-5))
        for actual, weight in zip(packed.split(128, -1), (wq, -wk)):
            expected = torch.cat((-weight[48:96], weight[:48], weight[96:]))
            self.assertTrue(torch.equal(actual, expected.expand_as(actual)))
        self.assertTrue(torch.equal(packed[..., 256:], v.view(n, 4, 7, 128).transpose(0, 1)))
        ops._ACTIVE.set(False)
        self.assertTrue(torch.equal(
            first, dit.rmsnorm_indexed_scale_shift(x, w, shift, scale, indices, 1e-5)
        ))
        ref = dit.indexed_gate_rmsnorm_scale_shift_(
            x, gate, y, w, shift, scale, indices, 1e-5
        )
        self.assertTrue(torch.equal(x, inp))
        self.assertTrue(torch.equal(x, residual))
        self.assertTrue(torch.equal(ref, got))
        self.assertTrue(torch.equal(act, dit._silu_mul(hidden, reuse_input=True)))
        self.assertTrue(torch.equal(merged, parts.transpose(0, 1).reshape(n, -1)))
