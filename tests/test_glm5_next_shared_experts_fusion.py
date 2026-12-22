# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.runtime.owned_models_cpu import load_definitions

GLM = Path(__file__).resolve().parents[1] / "hcu_sglang/models/glm5_next"
TARGETS = (
    "ModelNextForCausalLM",
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
)
DRAFTS = ("Glm5NextForConditionalGenerationNextN", "Glm5NextForCausalLMNextN")


@unittest.skipUnless(os.getenv("SGLANG_SOURCE_ROOT"), "requires SGLang 1.0.0 sources")
class SharedExpertsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        srt = Path(os.environ["SGLANG_SOURCE_ROOT"]) / "sglang/srt"

        def build_layers(config, *args, **kwargs):
            return NS(
                start_layer=0,
                end_layer=config.num_hidden_layers,
                fusion_disabled=ctx["is_shared_experts_fusion_disabled"](),
            )

        ctx = cls.ctx = {
            "re": re,
            "nn": torch.nn,
            "torch": torch,
            "DeepseekV2WeightLoaderMixin": type("Weights", (), {}),
            "WeightsMapper": Mock(),
            "SharedExpertsConfig": NS,
            "logger": Mock(),
            "log_info_on_rank0": Mock(),
            "quant_blocks_shared_experts_fusion": lambda _: False,
            "is_sbo_enabled": lambda: False,
            "is_tbo_enabled": lambda: False,
            "is_deepep_class_backend": lambda: False,
            "get_moe_runner_backend": lambda: NS(is_gluon=lambda: False),
            "get_moe_a2a_backend": lambda: NS(is_deepep=lambda: False),
            "get_parallel": lambda: NS(
                moe_ep_size=1,
                tp_size=8,
                enable_dp_lm_head=False,
                pp_group=NS(is_last_rank=False),
            ),
            "get_model_architecture": lambda config: (config.model_class, None),
            "envs": NS(SGLANG_EMBEDDINGS_SPARSE_HEAD=NS(is_set=lambda: False)),
            "check_stage_producers": Mock(),
            "is_deepseek_dsa": Mock(),
            "add_prefix": Mock(),
            "ModelNextModel": build_layers,
            "DeepseekModelNextN": build_layers,
            "PPMissingLayer": Mock(),
            "ParallelLMHead": Mock(),
            "LogitsProcessor": Mock(),
            "LazyValue": Mock(),
            "is_dsa_enable_prefill_cp": lambda: False,
            "get_attn_tp_context": Mock(),
            "get_global_server_args": lambda: NS(mm_enable_dp_encoder=False),
            "FusedMoE": NS(make_expert_params_mapping=Mock(return_value=[])),
        }
        load_definitions(
            srt / "layers/moe/utils.py",
            [
                "resolve_shared_experts_config",
                "get_num_fused_shared_experts",
                "is_shared_experts_fusion_disabled",
            ],
            ctx,
        )
        load_definitions(srt / "model_loader/loader.py", ["_initialize_model"], ctx)
        load_definitions(
            srt / "models/deepseek_v2.py",
            ["DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"],
            ctx,
        )
        load_definitions(
            srt / "models/deepseek_nextn.py", ["DeepseekV3ForCausalLMNextN"], ctx
        )
        load_definitions(GLM / "visual.py", ["GlmVisualEncoderMixin"], ctx)
        load_definitions(GLM / "model.py", TARGETS, ctx)
        load_definitions(GLM / "nextn.py", DRAFTS, ctx)

    def setUp(self):
        self.moe = NS(
            disable_shared_experts_fusion=False,
            enforce_shared_experts_fusion=False,
            enable_waterfill=True,
        )
        self.scope = NS(shared_experts=None)
        self.scope.override = lambda **kw: patch.multiple(self.scope, **kw)
        self.ctx.update(
            get_exec=lambda: NS(moe=self.moe),
            get_model=lambda: self.scope,
            _is_hcu=True,
            _is_cuda=True,
            _device_sm=90,
        )
        self.config = NS(
            n_routed_experts=288,
            n_shared_experts=1,
            num_hidden_layers=47,
            q_lora_rank=None,
            num_nextn_predict_layers=1,
            mhc=False,
            vocab_size=32,
            hidden_size=16,
            rope_scaling=None,
        )
        self.constants = NS(_is_hcu=True)
        modules = patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.moe.utils": NS(**self.ctx),
                "hcu_sglang.models.deepseek.deepseek_v2.constants": self.constants,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

    def build(self, name, quant):
        config = NS(**vars(self.config), architectures=[name])
        if "Conditional" in name:
            config.text_config = NS(**vars(config))
        model = self.ctx["_initialize_model"](
            NS(model_class=self.ctx[name], hf_config=config),
            NS(draft_model_idx=None),
            quant,
        )
        self.assertIsNone(self.scope.shared_experts)
        self.assertEqual(
            model.model.fusion_disabled, model.shared_experts_config.fusion_disabled
        )
        return model

    def test_hcu_target_and_draft_split_even_if_fusion_requested(self):
        for name in TARGETS + DRAFTS:
            for quant in (
                "fp8",
                "int8",
                "compressed-tensors",
                "slimquant_w4a8",
                "slimquant_w4a8_marlin",
                None,
            ):
                for force in (False, True):
                    with self.subTest(model=name, quant=quant, force=force):
                        self.moe.enforce_shared_experts_fusion = force
                        qc = Mock() if quant else None
                        if qc:
                            qc.get_name.return_value = quant
                        model = self.build(name, qc)
                        layout = model.shared_experts_config
                        self.assertTrue(layout.fusion_disabled)
                        self.assertFalse(layout.use_waterfill)
                        self.assertEqual(layout.num_fused_shared_experts, 0)
                        self.assertEqual(model.num_fused_shared_experts, 0)

    def test_shared_weights_reach_only_the_owning_layer(self):
        for name in TARGETS + DRAFTS:
            with self.subTest(model=name):
                model = self.build(name, None)
                draft = name in DRAFTS
                prefix = "model.decoder" if draft else "model.layers.2"
                param = NS(weight_loader=Mock())
                model.named_parameters = Mock(
                    return_value=[
                        (prefix + ".mlp.shared_experts.gate_up_proj.weight", param)
                    ]
                )
                model.post_load_weights = Mock()
                source = "model.language_model" if "Conditional" in name else "model"
                weights = [
                    (f"{source}.layers.{i}.mlp.shared_experts.gate_proj.weight", i)
                    for i in (2, 47)
                ]
                model.load_weights(iter(weights))
                param.weight_loader.assert_called_once_with(
                    param, 47 if draft else 2, 0
                )
                mapping = self.ctx["FusedMoE"].make_expert_params_mapping
                self.assertEqual(mapping.call_args.kwargs["num_experts"], 288)

    def test_cuda_and_explicit_disable(self):
        self.ctx["_is_hcu"] = False
        self.constants._is_hcu = False
        for name in TARGETS + DRAFTS:
            for disabled in (False, True):
                with self.subTest(model=name, disabled=disabled):
                    self.moe.disable_shared_experts_fusion = disabled
                    model = self.build(name, None)
                    split = disabled or name in DRAFTS
                    self.assertEqual(model.shared_experts_config.fusion_disabled, split)
                    self.assertEqual(model.num_fused_shared_experts, int(not split))
                    self.assertEqual(
                        model.num_fused_shared_experts,
                        model.shared_experts_config.num_fused_shared_experts,
                    )

    def test_resolved_zero_wins_over_configured_one(self):
        self.scope.shared_experts = NS(
            fusion_disabled=False, num_fused_shared_experts=0
        )
        owner = NS(config=self.config)
        self.ctx["ModelNextForCausalLM"].determine_num_fused_shared_experts(owner)
        self.assertEqual(owner.num_fused_shared_experts, 0)
