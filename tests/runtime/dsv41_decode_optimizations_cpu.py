from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as S
from typing import NamedTuple
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from dsv41_decode_cpu import selected, methods, modules

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    spec = importlib.util.spec_from_file_location("decode_optimization_test", ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class DeviceTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def device_tensor(x):
    return x.as_subclass(DeviceTensor)


def vp_rank(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        helper = load("hcu_sglang/speculative_vp/dspark_projection.py")
        weight = torch.arange(48, dtype=torch.float32).view(12, 4) / 10
        draft = helper.DSparkLMHeadVocabParallel(full_weight=weight, vocab_size=12,
            vp_size=2, max_rows_per_rank=3, local_world_size=2, process_group=dist.group.WORLD)
        target = helper.DSparkLMHeadVocabParallel(full_weight=weight, vocab_size=12,
            vp_size=2, max_rows_per_rank=5, local_world_size=2, process_group=dist.group.WORLD,
            weight_shard_t=draft.weight_shard_t, workspace=draft)
        assert draft.local_hidden.data_ptr() == target.local_hidden.data_ptr()
        assert draft.full_logits.data_ptr() != target.full_logits.data_ptr()
        for rows in (rank + 1, 0 if rank == 0 else 3, 0):
            x = torch.arange(rows * 4, dtype=torch.float32).view(rows, 4) + rank
            logits = draft.project_logits(x)
            torch.testing.assert_close(logits, x @ weight.T)
            saved = logits.clone()
            target.project_logits(torch.ones(4, 4) * rank, padded_rows=4)
            torch.testing.assert_close(logits, saved)
        try:
            draft.reserve_workspace(6)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Shared scratch moved after use")
    finally:
        dist.destroy_process_group()


class DecodeOptimizations(unittest.TestCase):
    def test_vp_initialization_after_pool_sizing_shares_weights_and_guards_reload(self):
        head = torch.nn.Linear(4, 12, bias=False)
        head.tp_size, head.org_vocab_size, head.quant_method = 1, 12, None
        target = S(lm_head=head, model=S(embed_tokens=None),
                   logits_processor=S(use_fp32_lm_head=False))
        draft = S(lm_head=head, embed_tokens=None, draft_lm_head_vp=None)
        built = []

        class Projection:
            def __init__(self, **kw):
                built.append(kw)
                self.weight_shard_t = kw.get("weight_shard_t", torch.ones(4, 6))
                self.device = torch.device("cpu")

            @staticmethod
            def guard_online_weight_updates(*owners):
                for owner in owners:
                    owner._dspark_vp_weight_update_error = "restart"

        draft.enable_draft_lm_head_vp = lambda **kw: setattr(draft, "draft_lm_head_vp", Projection(**kw))
        runner = lambda model: S(model=model, req_to_token_pool=S(size=6), dtype=torch.bfloat16)
        worker = S(_hosts_draft=True, _is_lifecycle_only_pp_prefill_rank=False,
                   _draft_is_moe=True, _is_pd_prefill=False, draft_model=draft,
                   draft_model_runner=runner(draft), target_worker=S(model_runner=runner(target)),
                   gamma=4, verify_num_draft_tokens=5)
        ns = selected("hcu_sglang/speculative_vp/dspark.py", ["initialize_vp", "around_alloc", "before_weight_update"],
            os=os, get_exec=lambda: S(features=S(enable_memory_saver=False),
                graph=S(cuda_graph_config=S(decode=S(bs=[8])))),
            get_disagg=lambda: S(disaggregation_mode="decode"),
            get_parallel=lambda: S(pp_size=1, attn_cp_size=1, enable_dp_lm_head=True, tp_size=8, nnodes=1))
        deps = {"hcu_sglang.speculative_vp.config": S(vp_size=lambda: 8),
                "sglang.srt.layers.logits_processor": S(should_apply_lm_head_quant_method=lambda *a: False),
                "decode_vp_test.dspark_projection": S(DSparkLMHeadVocabParallel=Projection,
                                                       channelwise_lm_head_scale=lambda h: None)}
        ns.around_alloc.__globals__.update(__package__="decode_vp_test", initialize_vp=ns.initialize_vp)
        allocation = Mock(return_value="pool ready")
        with modules(**deps), patch.dict(os.environ, SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE="8"):
            self.assertEqual(ns.around_alloc(allocation, worker), "pool ready")
        allocation.assert_called_once_with(worker)
        self.assertEqual([kw["max_rows_per_rank"] for kw in built], [32, 40])
        self.assertIs(built[1]["workspace"], draft.draft_lm_head_vp)
        self.assertIs(built[1]["weight_shard_t"], draft.draft_lm_head_vp.weight_shard_t)
        self.assertEqual(head.weight.device.type, "meta")
        with self.assertRaisesRegex(RuntimeError, "restart"):
            ns.before_weight_update(S(model=target))

    def test_new_registrations_match_contract_and_int8_wrapper_delegates(self):
        registrations = []
        registry = S(register=lambda target, fn, kind: registrations.append((target, fn, kind)))
        hook_types = S(AROUND="around", BEFORE="before", AFTER="after")
        draft_cls = type("Draft", (), {})
        runner_cls = type("Runner", (), {name: lambda *a: None for name in (
            "update_weights_from_disk", "update_weights_from_tensor", "update_weights_from_distributed", "update_weights_from_ipc")})
        deps = {"sglang.srt.plugins.hook_registry": S(HookRegistry=registry, HookType=hook_types),
                "hcu_sglang.utils.detection": S(is_hcu=lambda: True),
                "sglang.srt.models.deepseek_v4_dspark": S(DeepseekV4ForCausalLMDSpark=draft_cls),
                "sglang.srt.model_executor.model_runner": S(ModelRunner=runner_cls),
                "decode_vp_test": S(dspark_sampler=S(around_sampler_call=Mock()),
                                    dspark_proposer=load("hcu_sglang/speculative_vp/dspark_proposer.py"))}
        cases = (
            ("hcu_sglang/speculative_vp/dspark.py", ("enable_draft_lm_head_vp", "around_compute_base_logits", "around_compute_base_logits_post_hc", "around_alloc", "around_compute_lm_head", "before_weight_update")),
            ("hcu_sglang/layers/quantization/compressed_w4a8.py", ("around_init", "around_get_quant_method", "around_invoke_fused_moe", "shared_experts_fusion_disable_reason")),
            ("hcu_sglang/layers/quantization/channelwise_int8.py", ("around_project_bias", "around_step_bias", "around_draft_lm_logits")),
        )
        with modules(**deps):
            for path, names in cases:
                ns = selected(path, ["register_hooks", *names], __package__="decode_vp_test", os=os, is_hcu=lambda: True)
                ns.register_hooks()
        contract = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text())
        self.assertFalse({target for target, _, _ in registrations} - set(contract["expected_hook_targets"]))
        markov = [fn for target, fn, _ in registrations if target.endswith("DSparkV4MarkovHead.project_bias")]
        self.assertEqual(len(markov), 1)
        markov[0].__globals__["ChannelwiseInt8Method"] = type("ChannelwiseInt8Method", (), {})
        baseline = Mock(return_value="effective baseline")
        head = S(markov_w2=S(quant_method=object()))
        with modules(decode_vp_test=S(channelwise_fp8=S(ChannelwiseFp8Method=type("Fp8", (), {})))):
            self.assertEqual(markov[0](baseline, head, torch.ones(1, 4)), "effective baseline")
        baseline.assert_called_once()

    def test_vp_real_two_rank_collectives_uneven_idle_and_shared_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            uri = (Path(directory) / "store").as_uri()
            mp.spawn(vp_rank, args=(uri,), nprocs=2, join=True)

    def test_vp_configuration_accepts_hcu_hip_and_rejects_bad_topology(self):
        config = load("hcu_sglang/speculative_vp/config.py")
        view = S(device="hip", speculative_algorithm="DSPARK", tp_size=8, attn_dp_size=8,
                 attn_cp_size=1, pp_size=1, nnodes=1, enable_dp_lm_head=True,
                 enable_lora=False, enable_fp32_lm_head=False)
        with modules(**{"hcu_sglang.utils.detection": S(is_hcu=lambda: True)}), patch.dict(
            os.environ, {config.VP_SIZE_ENV: "8", "SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE": "8"}
        ):
            self.assertEqual(config.validate(view), {})
            view.attn_cp_size = 2
            with self.assertRaises(ValueError):
                config.validate(view)
            view.attn_cp_size = 1
            os.environ["SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE"] = "4"
            with self.assertRaises(ValueError):
                config.validate(view)

    def test_sampler_preserves_native_noise_step_logits_and_confidence_contract(self):
        sampler = selected("hcu_sglang/speculative_vp/dspark_sampler.py", ["around_sampler_call"],
                           select_draft_hidden_without_anchor=Mock())
        logits = torch.arange(24.).view(4, 6)
        model = S(draft_lm_head_vp=object(), compute_base_logits=Mock(return_value=(logits, "tap")),
                  compute_confidence=Mock(return_value=(torch.ones(2, 2), torch.full((2, 2), 2.))))
        state = S(model=model, sample_from_anchor=True, query_token_num=2, gamma=2,
                  markov_head=object(), params=S(step_temperatures=torch.ones(2)),
                  _noise=object(), _tp_sync=object(), greedy_draft=False,
                  _step_logits=Mock(return_value=torch.empty(2, 2, 6)),
                  out=torch.zeros(4, dtype=torch.int64), confidence_out=torch.empty(2, 2),
                  confidence_raw_out=torch.empty(2, 2))
        sampler.around_sampler_call.__globals__["draft_markov_block"] = markov = Mock(
            return_value=(torch.tensor([[1, 2], [3, 4]]), None))
        hidden = device_tensor(torch.randn(4, 3))
        baseline = Mock()
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True), \
             patch.object(torch.Tensor, "item", side_effect=AssertionError("device read")), \
             patch.object(torch.Tensor, "tolist", side_effect=AssertionError("device read")), \
             patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device copy")):
            sampler.around_sampler_call(baseline, state, hidden, torch.tensor([7, 8, 9, 10]))
        model.compute_base_logits.assert_called_once_with(hidden, vp_padded_rows=4)
        self.assertIs(markov.call_args.kwargs["noise"], state._noise)
        self.assertIs(markov.call_args.kwargs["tp_sync"], state._tp_sync)
        torch.testing.assert_close(state.out, torch.tensor([1, 2, 3, 4]))
        torch.testing.assert_close(state.confidence_raw_out, torch.full((2, 2), 2.))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), \
             patch.object(torch.Tensor, "item", side_effect=AssertionError("device read")), \
             patch.object(torch.Tensor, "tolist", side_effect=AssertionError("device read")), \
             patch.object(torch.Tensor, "cpu", side_effect=AssertionError("device copy")):
            sampler.around_sampler_call(baseline, state, hidden, torch.tensor([7, 8, 9, 10]))
        self.assertIsNone(model.compute_base_logits.call_args.kwargs["vp_padded_rows"])
        model.draft_lm_head_vp = None
        sampler.around_sampler_call(baseline, state, hidden, torch.tensor([7, 8, 9, 10]))
        baseline.assert_called_once()

    def test_engram_verify_requires_block_abi_and_decode_avoids_history_gather(self):
        op = Mock(return_value=(torch.tensor([5]), torch.tensor([[1, 2, 3, 4]])))
        envs = S(SGLANG_HCU_OPT_ENGRAM_HASH_IDS=S(get=lambda: True))
        ns = selected("hcu_sglang/layers/engram_hash.py", ["_hash", "around_hash_ids"],
                      envs=envs, MODE_EXTEND=1, MODE_VERIFY=2, _provider=lambda: (op, True))
        values = dict(history=torch.zeros(1, 3, dtype=torch.int64), token_map=torch.arange(10),
                      multipliers=torch.ones(2, 4, dtype=torch.int64), primes=torch.ones(2, 3, 8, dtype=torch.int64),
                      offsets=torch.zeros(2, 24, dtype=torch.int64), pad_id=0, num_real=1, block=3)
        ids = device_tensor(torch.tensor([1, 2, 3]))
        original = Mock(return_value="baseline")
        result = ns.around_hash_ids(original, ids, torch.arange(3), mode=2, **values)
        self.assertEqual(op.call_args.kwargs, {"block": 3})
        self.assertIs(result[0], op.return_value[0])
        torch.testing.assert_close(result[1], op.return_value[1].int())
        original.assert_not_called()
        ns._hash.__globals__["_provider"] = lambda: (op, False)
        self.assertEqual(ns.around_hash_ids(original, ids, torch.arange(3), mode=2, **values), "baseline")
        values["history"] = S(index_select=Mock(side_effect=AssertionError("device gather")))
        self.assertEqual(ns.around_hash_ids(original, ids, torch.arange(3), mode=0,
                                           req_slots=torch.tensor([0]), **values), "baseline")

    def test_nn_cache_refresh_keeps_address_and_cold_capture_delegates(self):
        ns = selected("hcu_sglang/models/deepseek/current_v4/hcu_backend/bf16_fp32.py",
                      ["prepare_hcu_nn_weight", "_nn_operand", "around_unquantized_linear"], _HCU_ROCBLAS_NN_ENABLED=True,
                      _HCU_ROCBLAS_NN_MIN_OUT_FEATURES=128, _HCU_NN_WEIGHT_CACHE_ATTR="_nn_test")
        weight = device_tensor(torch.ones(128, 4, dtype=torch.bfloat16))
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
            first = ns.prepare_hcu_nn_weight(weight)
            pointer = first.data_ptr()
            weight.fill_(2)
            self.assertIs(ns.prepare_hcu_nn_weight(weight, refresh=True), first)
            self.assertEqual(first.data_ptr(), pointer)
            torch.testing.assert_close(first, weight.T)
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIsNone(ns.prepare_hcu_nn_weight(weight.clone()))
        x = device_tensor(torch.arange(8, dtype=torch.bfloat16).view(2, 4))
        baseline = Mock()
        deps = {"sglang.srt.layers.quantization": S(unquant=S(_use_aiter=False,
                    get_bf16_gemm_backend=lambda: S(is_cutedsl=lambda: False))),
                "hcu_sglang.models.deepseek.current_v4.hcu_backend.bf16_fp32": ns}
        real_mm = torch.mm
        with modules(**deps), patch.object(torch.cuda, "is_current_stream_capturing", return_value=False), patch.object(
            torch, "mm", side_effect=lambda a, b, **kw: real_mm(a, b)
        ):
            output = ns.around_unquantized_linear(baseline, object(), S(weight=weight), x)
            torch.testing.assert_close(output, x @ weight.T)
            baseline.assert_not_called()
            ns.around_unquantized_linear(baseline, object(), S(weight=weight), x, torch.ones(128))
            baseline.assert_called_once()

    def test_bf16_wo_a_writes_token_major_output_and_unsupported_rows_delegate(self):
        wrapper = selected("hcu_sglang/models/deepseek/current_v4/execution/wo_a.py",
            ["apply_wo_a_bf16_matmul"], is_hcu=lambda: True,
            envs=S(SGLANG_HCU_OPT_WO_A_TOKEN_MAJOR=S(get=lambda: True)))
        x = device_tensor(torch.ones(2, 8, 4096, dtype=torch.bfloat16))
        weight = torch.ones(8, 1024, 4096, dtype=torch.bfloat16)
        output = wrapper.apply_wo_a_bf16_matmul(x, weight, is_decode=True, fast_path=True)
        self.assertTrue(output.is_contiguous())
        torch.testing.assert_close(output, torch.full((2, 8, 1024), 4096, dtype=torch.bfloat16))
        original = Mock(return_value="baseline")
        with modules(**{"sglang.srt.models.deepseek_v4": S(_apply_wo_a_bf16_matmul=original)}):
            self.assertEqual(wrapper.apply_wo_a_bf16_matmul(x[:1], weight, is_decode=True, fast_path=True), "baseline")
            original.assert_called_once()

    def test_vp_int8_scale_detection_and_fp8_rejected_before_collectives(self):
        helper = load("hcu_sglang/speculative_vp/dspark_projection.py")
        method = type("ChannelwiseInt8Method", (), {})
        scale = torch.ones(12, 1)
        require_backend = Mock()
        deps = {
            "hcu_sglang.layers.quantization": S(channelwise_int8=S(ChannelwiseInt8Method=method)),
            "hcu_sglang.layers.quantization.dsv41_int8_service": S(require_int8_vp_backend=require_backend),
        }
        with modules(**deps):
            self.assertIs(helper.channelwise_lm_head_scale(
                S(quant_method=method(), weight_scale=scale)), scale)
            self.assertIsNone(helper.channelwise_lm_head_scale(S(quant_method=None)))
        require_backend.assert_called_once()
        ns = selected("hcu_sglang/speculative_vp/dspark.py", ["around_compute_base_logits_post_hc"])
        original = Mock(return_value="effective baseline")
        self.assertEqual(ns.around_compute_base_logits_post_hc(original, S(), torch.ones(1, 4)),
                         "effective baseline")
        original.assert_called_once()
        with patch.object(dist, "get_world_size", side_effect=AssertionError("unexpected collective")):
            for dtype in (torch.float8_e4m3fn, torch.bfloat16):
                with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "channelwise INT8"):
                    helper.DSparkLMHeadVocabParallel(
                        full_weight=torch.ones(12, 4).to(dtype), vocab_size=12,
                        vp_size=2, max_rows_per_rank=3, local_world_size=2,
                        weight_scale=scale, activation_dtype=torch.bfloat16)

    def test_w4a8_route_sets_layer_scheme_and_preserves_native_method_contract(self):
        weight = S(type="int", num_bits=4, strategy="channel", dynamic=False,
                   symmetric=True, actorder=None)
        activation = S(type="int", num_bits=8, strategy="token", dynamic=True, symmetric=True)
        scheme = dict(weights=weight, input_activations=activation)
        config = S(quant_format="pack-quantized", target_scheme_map={"w[123]": scheme}, ignore=("engram",),
                   _add_fused_moe_to_target_scheme_map=lambda: None,
                   get_scheme_dict=lambda *a: scheme)
        cls = type("FusedMoE", (), {})
        constructor = Mock(side_effect=lambda *a: S(args=a))
        native_method = Mock(side_effect=lambda cfg: S(quantization_config=cfg))
        ns = selected("hcu_sglang/layers/quantization/compressed_w4a8.py",
            ["_is_channel_w4a8_scheme", "_is_dsv41_config", "_projection_scheme", "around_get_quant_method"])
        deps = {"compressed_tensors": S(CompressionFormat=S(pack_quantized=S(value="pack-quantized"))),
                "hcu_sglang.utils.detection": S(is_hcu=lambda: True),
                "sglang.srt.layers.moe.fused_moe_triton": S(FusedMoE=cls),
                "sglang.srt.layers.moe.utils": S(get_moe_a2a_backend=lambda: S(is_none=lambda: True),
                    get_moe_runner_backend=lambda: S(is_triton=lambda: True)),
                "hcu_sglang.layers.quantization.compressed_w4a8_tp": S(HCUCompressedTensorsW4A8Int8DynamicMoE=constructor),
                "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors": S(CompressedTensorsFusedMoEMethod=native_method)}
        layer, original = cls(), Mock()
        with modules(**deps):
            result = ns.around_get_quant_method(original, config, layer, "model.layers.0.mlp.experts")
        self.assertIs(result.quantization_config, config)
        self.assertEqual(layer.scheme.args, (config, weight))
        constructor.assert_called_once_with(config, weight)
        original.assert_not_called()

    def test_w4a8_projection_mismatch_falls_back_before_provider_import(self):
        cls = type("FusedMoE", (), {})
        layer = cls()
        config = S(quant_format="pack-quantized", target_scheme_map={}, ignore=(),
                   _add_fused_moe_to_target_scheme_map=lambda: None,
                   get_scheme_dict=lambda layer, name: name)
        ns = selected("hcu_sglang/layers/quantization/compressed_w4a8.py",
                      ["_projection_scheme", "around_get_quant_method"],
                      _is_dsv41_config=lambda *_: True)
        for name in ("megamoe", "deepep", "triton"):
            backend = S(is_none=lambda: name == "triton", is_megamoe=lambda: name == "megamoe",
                        is_deepep=lambda: name == "deepep")
            deps = {
                "compressed_tensors": S(CompressionFormat=S(pack_quantized=S(value="pack-quantized"))),
                "hcu_sglang.utils.detection": S(is_hcu=lambda: True),
                "sglang.srt.layers.moe.fused_moe_triton": S(FusedMoE=cls),
                "sglang.srt.layers.moe.utils": S(get_moe_a2a_backend=lambda: backend,
                    get_moe_runner_backend=lambda: S(is_triton=lambda: True, is_deep_gemm=lambda: True)),
                "hcu_sglang.layers.quantization.slimquant_w4a8_marlin": None,
            }
            with self.subTest(backend=name), modules(**deps):
                original = Mock()
                result = ns.around_get_quant_method(original, config, layer, "experts")
                self.assertIs(result, original.return_value)
                original.assert_called_once_with(config, layer, "experts")
                self.assertFalse(hasattr(layer, "scheme"))

    def test_w4a8_launcher_passes_int8_rows_and_unsigned_packed_weights(self):
        launch = Mock()
        class Kernel:
            def __getitem__(self, grid):
                return launch
        ns = selected("hcu_sglang/layers/moe/ct_w4a8_triton.py", ["invoke_w4a8"],
            triton=S(cdiv=lambda a, b: (a + b - 1) // b),
            per_token_quant_int8=lambda x: (x.to(torch.int8), torch.ones(x.shape[0], 1)),
            fused_moe_kernel_gptq_awq=Kernel(), _is_hcu=True)
        a, b = torch.ones(3, 16), torch.full((2, 8, 8), 0x88, dtype=torch.uint8)
        ns.invoke_w4a8(a, b, None, torch.empty(3, 1, 8), None, torch.ones(2, 8, 1), None,
            torch.ones(3, 1), torch.zeros(3, 1, dtype=torch.int64), torch.arange(3),
            torch.zeros(1, dtype=torch.int32), torch.tensor([3]), False, 1,
            {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_N": 8, "BLOCK_SIZE_K": 16}, "bf16",
            False, False, False, True, False, False, True)
        self.assertEqual(launch.call_args.args[0].dtype, torch.int8)
        self.assertIs(launch.call_args.args[1], b)
        self.assertTrue(launch.call_args.kwargs["use_int4_w4a8"])
        self.assertEqual(b[0, 0, 0], 0x88)

    def test_mega_mhc_carries_old_pre_and_next_stats_to_consumer(self):
        path = "hcu_sglang/models/deepseek/current_v4/execution/mhc.py"
        ns = selected(path, ["HcNormed", "HcQuantized", "run_attn_post", "combine"],
            __package__="hcu_sglang.models.deepseek.current_v4.execution",
            NamedTuple=NamedTuple, HcState=lambda *a: S(residual=a[0], pre=a[1], input=a[2], stats=a[3]),
            _combine=Mock(side_effect=AssertionError("duplicate norm")),
            _is_hcu=True, _use_hcu_hc_mix_stats=False, AttnOutput=type("AttnOutput", (), {}),
            _compute_triplet=lambda *args: args[-1])
        pre = torch.tensor([[0.25, 0.75]])
        stats = (torch.ones(1, 2), torch.ones(1, 2), torch.eye(2)[None])
        normalized = torch.ones(1, 4, dtype=torch.bfloat16)
        provider = Mock(return_value=(torch.ones(1, 2, 4, dtype=torch.bfloat16), normalized, stats))
        hc = S(cfg=S(cp_prefill=False))
        next_hc = S(fn_packed=torch.ones(1), fn=object(), scale=object(), base=object(),
            norm=S(weight=object(), variance_epsilon=1e-6),
            cfg=S(rms_eps=1e-6, eps=1e-6, sinkhorn_iters=10))
        with modules(**{"hcu_sglang.kernels.mhc": S(hcu_mhc_mega_boundary=provider)}):
            state = ns.run_attn_post(hc, normalized, torch.zeros(1, 2, 4, dtype=torch.bfloat16),
                next=S(hc=next_hc), stats_stream=None, world_size=1, precomputed=(pre, stats[1], stats[2]),
                fn_packed=next_hc.fn_packed, mode=S(is_extend=lambda: False, is_decode=lambda: True))
        self.assertIs(state.pre, pre)
        self.assertIs(state.stats, stats)
        self.assertIs(provider.call_args.args[2], pre)
        self.assertIs(ns.combine(next_hc, state), normalized)

    def test_epd_env_validates_before_export_without_errexit(self):
        bash = os.environ.get("BASH_EXE") or shutil.which("bash")
        if not bash:
            self.skipTest("Set BASH_EXE to a Bash executable")
        script = ROOT / "examples/deepseek_v41_epd/env.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("rocblas/library", "hipblaslt/library", "sdk/lib", "sdk/include", "site/mooncake"):
                (root / folder).mkdir(parents=True)
            for path in ("sitecustomize.py", "config.json", "hipblaslt/tuning.txt", "wo_a_algo.json",
                         "prefill.pt", "decode.pt", "sdk/lib/libibverbs.so.1", "sdk/lib/libshca-rdmav34.so"):
                (root / path).write_bytes(b"test")
            env = dict(os.environ, PLUGIN_ROOT=ROOT.as_posix(), ADAPTER_ROOT=root.as_posix(),
                       PREFILL_HOST="prefill-host", DECODE_HOST="decode-host", ENCODER_HOST="encoder-host",
                       MODEL_PATH=root.as_posix(), BLAS_TUNING_ROOT=root.as_posix(), MOONCAKE_ROOT="",
                       PREFILL_EXPERT_LOCATION=(root / "prefill.pt").as_posix(),
                       DECODE_EXPERT_LOCATION=(root / "decode.pt").as_posix(), EPD_DRY_RUN="0",
                       CUDA_VISIBLE_DEVICES="untouched", EPD_DEVICES="0,1,2,3,4,5,6,7")
            env.pop("EPD_MODEL_PATH", None)
            command = ('set +e; source "$1"; epd_runtime_env "$2"; status=$?; '
                       'printf "%s" "$CUDA_VISIBLE_DEVICES"; exit "$status"')

            def run(role, **overrides):
                return subprocess.run([bash, "-c", command, "test", script.as_posix(), role],
                                      env={**env, **overrides}, capture_output=True, text=True, timeout=15)

            for overrides, expected in (
                (dict(EPD_DEVICES=""), "EPD_DEVICES"),
                (dict(EPD_DEVICES="0,1"), "EPD_DEVICES"),
                (dict(EPD_DEVICES="0,0,2,3,4,5,6,7"), "duplicate"),
                (dict(PREFILL_HOST=""), "PREFILL_HOST"),
                (dict(ADAPTER_ROOT="/missing"), "sitecustomize.py"),
                (dict(PLUGIN_ROOT="/missing"), "hcu_sglang/__init__.py"),
                (dict(MODEL_PATH="/missing"), "config.json"),
                (dict(BLAS_TUNING_ROOT="/missing"), "rocblas/library"),
                (dict(PREFILL_EXPERT_LOCATION="/missing.pt"), "missing.pt"),
                (dict(MOONCAKE_ROOT="/missing"), "libibverbs.so.1"),
            ):
                with self.subTest(expected=expected):
                    result = run("prefill", **overrides)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertEqual(result.stdout, "untouched")
            for role, overrides in (
                ("encoder", dict(EPD_DEVICES="3", BLAS_TUNING_ROOT="", MOONCAKE_ROOT=root.as_posix())),
                ("prefill", dict(MODEL_PATH="", EPD_MODEL_PATH=root.as_posix(), DECODE_EXPERT_LOCATION="")),
                ("decode", dict(ENCODER_HOST="", PREFILL_EXPERT_LOCATION="")),
            ):
                with self.subTest(role=role):
                    result = run(role, **overrides)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, overrides.get("EPD_DEVICES", env["EPD_DEVICES"]))

    def test_decode_shell_defaults_and_pinned_kernel_backend(self):
        bash = os.environ.get("BASH_EXE") or shutil.which("bash")
        if not bash:
            self.skipTest("Set BASH_EXE to a Bash executable")
        script = ROOT / "examples/deepseek_v41_epd/decode.sh"
        command = 'source "$1" --dry-run >/dev/null; env'
        for backend in (None, "torch"):
            env = dict(os.environ, MODEL_PATH="/models/test", ADAPTER_ROOT="/adapter",
                       PLUGIN_ROOT=ROOT.as_posix(), BLAS_TUNING_ROOT="/blas",
                       DECODE_EXPERT_LOCATION="/experts.pt", PREFILL_HOST="prefill-host",
                       DECODE_HOST="decode-host", EPD_CONFIG="/dev/null")
            env.pop("SGLANG_HACK_FLASHMLA_BACKEND", None)
            env.pop("SGLANG_DSV41_CHANNELWISE_FP8_RUNTIME", None)
            if backend is not None:
                env["SGLANG_HACK_FLASHMLA_BACKEND"] = backend
            result = subprocess.run([bash, "-c", command, "test", script.as_posix()],
                                    env=env, capture_output=True, text=True, check=True, timeout=15)
            values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
            self.assertEqual(values["SGLANG_HACK_FLASHMLA_BACKEND"], "kernel")
            self.assertEqual(values["HCU_PLUGIN_DRAFT_LM_HEAD_VP_SIZE"], "8")
            self.assertEqual(values["SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE"], "8")
            self.assertNotIn("SGLANG_DSV41_CHANNELWISE_FP8_RUNTIME", values)
            self.assertEqual(values["SGLANG_DSV41_INT8_SERVICE_OPT"], "1")
            self.assertEqual(values["SGLANG_USE_W4A8_MASKED_HIPC"], "1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
