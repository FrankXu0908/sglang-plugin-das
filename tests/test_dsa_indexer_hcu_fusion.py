# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""HCU current_dsa Indexer must disable CUDA-only wk_weights_proj fusion.

On HCU the CUDA facade exposes ``_is_cuda=True`` alongside ``_is_hcu=True``.
``Indexer.__init__`` previously gated ``use_dsa_indexer_fusion`` on ``_is_cuda``
without excluding ``_is_hcu``, so GLM-5.3 built ``wk_weights_proj`` and omitted
``wk`` / ``weights_proj``, while every ``if _is_hcu:`` forward path calls
``self.wk(x)`` and ``self.weights_proj(x)``.
"""

from __future__ import annotations

import ast
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "hcu_sglang/layers/attention/current_dsa/indexer.py"
)


class PastProjections(Exception):
    """Raised once LayerNorm is reached after wk / wk_weights_proj creation."""


def _load_indexer_class(**namespace):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer"
    )
    cls.bases, cls.keywords, cls.decorator_list = [], [], []
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    ]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])),
            str(SOURCE),
            "exec",
        ),
        namespace,
    )
    return namespace["Indexer"]


def _build_indexer(*, is_cuda: bool, is_hcu: bool, disable_fusion: bool):
    created = {}

    def replicated_linear(*args, **kwargs):
        prefix = kwargs.get("prefix", "")
        created[prefix] = kwargs
        return NS(prefix=prefix, kwargs=kwargs)

    def stop_at_norm(*args, **kwargs):
        raise PastProjections

    fake_torch = NS(
        bfloat16="bf16",
        float32="fp32",
        cuda=NS(
            Stream=object,
            get_device_properties=lambda _idx: NS(
                gcnArchName="gfx938:sramecc+:xnack-",
                name="HCU",
                multi_processor_count=64,
            ),
        ),
    )
    fake_envs = NS(
        SGLANG_DISABLE_DSA_INDEXER_FUSION=NS(get=lambda: disable_fusion),
        SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=NS(get=lambda: True),
    )
    ns = {
        "Optional": __import__("typing").Optional,
        "Dict": __import__("typing").Dict,
        "Any": __import__("typing").Any,
        "QuantizationConfig": object,
        "torch": fake_torch,
        "_is_cuda": is_cuda,
        "_is_hcu": is_hcu,
        "_is_hip": False,
        "_use_aiter": False,
        "envs": fake_envs,
        "is_dsa_enable_prefill_cp": lambda: False,
        "resolve_num_sms": lambda: 64,
        "ceil_align": lambda x, a: ((x + a - 1) // a) * a,
        "get_parallel": lambda: NS(pp_size=1, pp_group=NS(is_last_rank=True)),
        "ReplicatedLinear": replicated_linear,
        "add_prefix": lambda name, prefix: f"{prefix}.{name}" if prefix else name,
        "LayerNorm": stop_at_norm,
        "RMSNorm": stop_at_norm,
    }
    indexer_cls = _load_indexer_class(**ns)

    fake_model_cfg_mod = types.ModuleType("sglang.srt.configs.model_config")
    fake_model_cfg_mod.is_glm_moe_dsa = lambda cfg: (
        getattr(cfg, "model_type", "") == "glm_moe_dsa"
    )
    fake_rotary_mod = types.ModuleType("hcu_sglang.layers.rotary")
    fake_rotary_mod._glm53_fp8_model = lambda _cfg: False
    fake_modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.configs": types.ModuleType("sglang.srt.configs"),
        "sglang.srt.configs.model_config": fake_model_cfg_mod,
        "hcu_sglang.layers.rotary": fake_rotary_mod,
    }
    inst = indexer_cls.__new__(indexer_cls)
    with patch.dict(sys.modules, fake_modules):
        try:
            indexer_cls.__init__(
                inst,
                hidden_size=6144,
                index_n_heads=32,
                index_head_dim=128,
                rope_head_dim=64,
                index_topk=2048,
                q_lora_rank=1536,
                max_position_embeddings=202752,
                rope_theta=1000000.0,
                layer_id=0,
                scale_fmt=None,
                is_neox_style=False,
                prefix="model.layers.0.self_attn.indexer",
                config=NS(model_type="glm_moe_dsa"),
            )
        except PastProjections:
            pass
    return inst, created


class DsaIndexerHcuFusionTests(unittest.TestCase):
    def test_hcu_disables_fusion_even_under_cuda_facade(self):
        inst, created = _build_indexer(
            is_cuda=True, is_hcu=True, disable_fusion=False
        )
        self.assertFalse(inst.use_dsa_indexer_fusion)
        self.assertTrue(hasattr(inst, "wk"))
        self.assertTrue(hasattr(inst, "weights_proj"))
        self.assertFalse(hasattr(inst, "wk_weights_proj"))
        self.assertIn("model.layers.0.self_attn.indexer.wk", created)
        self.assertIn("model.layers.0.self_attn.indexer.weights_proj", created)

    def test_non_hcu_cuda_keeps_fusion_when_env_not_disabled(self):
        inst, created = _build_indexer(
            is_cuda=True, is_hcu=False, disable_fusion=False
        )
        self.assertTrue(inst.use_dsa_indexer_fusion)
        self.assertTrue(hasattr(inst, "wk_weights_proj"))
        self.assertFalse(hasattr(inst, "wk"))
        self.assertFalse(hasattr(inst, "weights_proj"))
        self.assertIn("model.layers.0.self_attn.indexer.wk_weights_proj", created)

    def test_non_hcu_cuda_respects_disable_env(self):
        inst, _ = _build_indexer(is_cuda=True, is_hcu=False, disable_fusion=True)
        self.assertFalse(inst.use_dsa_indexer_fusion)
        self.assertTrue(hasattr(inst, "wk"))
        self.assertFalse(hasattr(inst, "wk_weights_proj"))


if __name__ == "__main__":
    unittest.main()
