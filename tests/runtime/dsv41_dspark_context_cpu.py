from __future__ import annotations

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch

from dsv41_decode_cpu import F

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def dspark_module(upstream_forward=None):
    names = (
        "sglang.srt.models.deepseek_v4_dspark",
        "sglang.srt.runtime_context",
        "sglang.srt.model_executor.forward_context",
        "hcu_sglang.layers.quantization.channelwise_int8",
        "hcu_sglang.layers.quantization.channelwise_fp8",
        "hcu_sglang.models.deepseek.current_v4.execution.wo_a",
        "hcu_sglang.models.deepseek.current_v4.attention",
        "hcu_sglang.mem_cache.hcu_v4_pool",
    )
    dependencies = {}
    for name in names:
        parts = name.split(".")
        for end in range(1, len(parts) + 1):
            prefix = ".".join(parts[:end])
            dependencies.setdefault(prefix, ModuleType(prefix))
    for name, module in dependencies.items():
        module.__path__ = []
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(dependencies[parent], child, module)
    state = S(sp_active=False)
    get_forward = Mock(return_value=state)
    dependencies["sglang.srt.runtime_context"].get_forward = get_forward
    backend = S(forward=Mock())
    dependencies["sglang.srt.model_executor.forward_context"].get_attn_backend = lambda: backend
    upstream = dependencies[names[0]]
    upstream.torch = torch
    upstream._is_npu = False
    upstream._PAD_NUM_HEADS = 2
    upstream._resolve_dspark_pool = lambda: S(uniform_fp8=False)
    upstream.apply_rotary_emb = Mock()
    if upstream_forward is not None:
        upstream.get_forward = upstream_forward
    attention = dependencies["hcu_sglang.models.deepseek.current_v4.attention"]
    attention.MqaAttentionBase = object
    attention._is_cuda = False
    dependencies["hcu_sglang.mem_cache.hcu_v4_pool"].DeepSeekV4TokenToKVPool = object
    dependencies["hcu_sglang.models.deepseek.current_v4.execution.wo_a"]._apply_wo_a_bf16_matmul = Mock()
    grouped = Mock()
    dependencies["hcu_sglang.layers.quantization.channelwise_int8"].grouped = grouped
    path = ROOT / "hcu_sglang/models/deepseek/current_v4/dspark.py"
    spec = importlib.util.spec_from_file_location("hcu_sglang.models.deepseek.current_v4.dspark", path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, dependencies):
        spec.loader.exec_module(module)
        yield module, state, get_forward, backend, grouped


def attention_fixture(module):
    layer = module.DSparkAttention.__new__(module.DSparkAttention)
    layer.rope_head_dim = 2
    layer.alt_streams = None
    layer.q_head_norm = False
    layer.n_local_heads = 2
    layer.head_dim = 4
    layer.attn = object()
    layer.n_local_groups = 1
    layer.o_lora_rank = 2
    layer.fuse_int8_small_ops = False
    layer.fuse_fp8_small_ops = False
    layer.wo_a_channelwise_fp8 = False
    layer._use_fast_kernel = False
    layer.wo_a_int8 = True
    layer.fuse_wo_b_int8 = True
    layer.freqs_cis = torch.ones(2, 2)
    layer.wo_a = S(weight=torch.ones(1, 2, 8))
    layer.wo_b = Mock(return_value=(torch.ones(2, 8), None))
    layer.kv_proj_only = Mock(return_value=torch.ones(2, 4))
    layer._store_block_kv = Mock()
    layer._compute_q = Mock(return_value=torch.ones(2, 2, 4))
    layer._local_attn_sink = Mock(return_value=None)
    return layer


class DSparkForwardContext(unittest.TestCase):
    def test_full_module_forward_without_upstream_context_export(self):
        with dspark_module() as (module, state, context, backend, grouped):
            layer = attention_fixture(module)
            batch = S(forward_mode=S(is_idle=lambda: False))
            carrier = F.Int8QuantizedInput(torch.ones(2, 2, dtype=torch.int8),
                                           torch.ones(2, 1), torch.bfloat16)
            for dtype in (torch.bfloat16, torch.float32):
                for fused in (True, False):
                    for sp_active in (False, True):
                        with self.subTest(dtype=dtype, fused=fused, sp_active=sp_active):
                            state.sp_active = sp_active
                            layer.fuse_wo_b_int8 = fused
                            backend.forward.return_value = torch.ones(2, 2, 4, dtype=dtype)
                            quantized = fused and dtype == torch.bfloat16 and not sp_active
                            projected = torch.ones(2, 1, 2, dtype=dtype)
                            grouped.return_value = carrier if quantized else projected
                            context.reset_mock()
                            result = layer.forward(torch.arange(2), torch.ones(2, 8), batch,
                                                   defer_all_reduce=True)
                            self.assertIs(result, layer.wo_b.return_value[0])
                            self.assertEqual(grouped.call_args.kwargs["quantize_output"], quantized)
                            value = layer.wo_b.call_args.args[0]
                            if quantized:
                                self.assertIs(value, carrier)
                            else:
                                torch.testing.assert_close(value, projected.flatten(1))
                            self.assertTrue(layer.wo_b.call_args.kwargs["skip_all_reduce"])
                            self.assertEqual(context.call_count, int(fused and dtype == torch.bfloat16))

    def test_canonical_context_overrides_upstream_alias(self):
        foreign = Mock(side_effect=AssertionError("unexpected upstream context"))
        with dspark_module(foreign) as (module, state, context, backend, grouped):
            layer = attention_fixture(module)
            backend.forward.return_value = torch.ones(2, 2, 4, dtype=torch.bfloat16)
            grouped.return_value = torch.ones(2, 1, 2)
            layer.forward(torch.arange(2), torch.ones(2, 8),
                          S(forward_mode=S(is_idle=lambda: False)))
            context.assert_called_once_with()
            foreign.assert_not_called()

    def test_idle_forward_does_not_read_context(self):
        with dspark_module() as (module, state, context, backend, grouped):
            layer = attention_fixture(module)
            result = layer.forward(torch.empty(0), torch.empty(0, 8),
                                   S(forward_mode=S(is_idle=lambda: True)))
            self.assertEqual(result.shape, (0, 8))
            context.assert_not_called()
            backend.forward.assert_not_called()
            grouped.assert_not_called()


if __name__ == "__main__":
    unittest.main()
