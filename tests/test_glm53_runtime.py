from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from hcu_sglang.layers.attention.dsa_page import physical_page_size
from hcu_sglang.layers.quantization.registry import around_get_all_weights


def load_function(path, name, *, owner=None, **context):
    source = Path(__file__).resolve().parents[1] / "hcu_sglang" / path
    tree = ast.parse(source.read_text())
    if owner:
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == owner
        ]
    tree.body = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    exec(compile(tree, str(source), "exec"), context)
    return context[name]


class Glm53RuntimeTests(unittest.TestCase):
    def test_hisparse_jit_and_fallback(self):
        with patch.dict(
            sys.modules, {"hcu_sglang.utils.detection": NS(is_hcu=lambda: True)}
        ):
            from hcu_sglang.layers.attention import hisparse
        original = Mock()
        args = (528, 256, 2048, 4096)
        jit = Mock(side_effect=lambda *a, **kw: object())
        utils = NS(load_jit=jit, make_cpp_args=lambda *values: tuple(values))
        hisparse._sparse_module.cache_clear()
        self.addCleanup(hisparse._sparse_module.cache_clear)
        with patch.object(hisparse, "enabled", return_value=False):
            hisparse.around_sparse_module(
                original,
                *args,
                pass_through_device_locs=True,
                late_bound_host_base=True,
            )
            self.assertEqual(original.call_args.args[-2:], (True, True))
        with (
            patch.object(hisparse, "enabled", return_value=True),
            patch.dict(sys.modules, {"sglang.kernels.jit.utils": utils}),
        ):
            for device, host in (
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            ):
                flags = dict(pass_through_device_locs=device, late_bound_host_base=host)
                first = hisparse.around_sparse_module(original, *args, **flags)
                self.assertIs(
                    first, hisparse.around_sparse_module(original, *args, **flags)
                )
                self.assertEqual(jit.call_args.args[-2:], (device, host))
                self.assertIn(
                    f"{device}, {host})", jit.call_args.kwargs["cuda_wrappers"][0][1]
                )
            self.assertEqual(jit.call_count, 4)

    def test_logical_and_physical_pages(self):
        resolve = load_function(
            "server_args_hooks.py",
            "after_deepseek_family_overrides",
            is_hcu=lambda: True,
            Any=object,
        )
        cfg = NS(
            is_deepseek_dsa=lambda c: True, get_dsa_index_kpool=lambda c: c.index_kpool
        )
        with patch.dict(sys.modules, {"sglang.srt.configs.model_config": cfg}):
            for kpool, logical in ((1, 64), (4, 256)):
                for model in (
                    NS(index_kpool=kpool),
                    NS(text_config=NS(index_kpool=kpool)),
                ):
                    result = resolve({"page_size": 1}, NS(), model)
                    self.assertEqual(result["page_size"], logical)
                    self.assertEqual(physical_page_size(logical, kpool), 64)
        for size, kpool in ((64, 4), (257, 4), (256, 1), (64, 0)):
            with self.assertRaises(ValueError):
                physical_page_size(size, kpool)

    def test_slimquant_fusion(self):
        reason = load_function(
            "layers/quantization/compressed_w4a8.py",
            "shared_experts_fusion_disable_reason",
        )
        original = Mock(return_value="base")
        detection = NS(is_hcu=lambda: True)
        with patch.dict(sys.modules, {"hcu_sglang.utils.detection": detection}):
            for method in ("slimquant_w4a8", "slimquant_w4a8_marlin"):
                config = NS(get_name=Mock(return_value=method))
                self.assertIn("SlimQuant", reason(original, object, None, config))
            original.assert_not_called()
            detection.is_hcu = lambda: False
            self.assertEqual(reason(original, object, None, config), "base")

    def test_flash_filter_before_conversion(self):
        quant = type(
            "Config",
            (),
            {"__module__": "hcu_sglang.layers.quantization.slimquant_config"},
        )()
        quant.convert_weights = Mock(side_effect=list)
        names = [
            "model.layers.3.x",
            "model.language_model.layers.3.x",
            "model.layers.30.x",
            "model.visual.x",
            "visual.y",
        ]
        weights = [(name, i) for i, name in enumerate(names)]
        for package, module in (
            ("sglang.srt.models.", "glm5_next"),
            ("hcu_sglang.models.glm5_next.", "model"),
        ):
            for role, expected in (
                ("encoder_only", weights[3:]),
                ("language_only", weights[:3]),
                ("nextn", weights[:2]),
            ):
                is_draft = role == "nextn"
                suffix = (
                    ("glm5_next_nextn" if module == "glm5_next" else "nextn")
                    if is_draft
                    else module
                )
                cls = type(
                    "Glm5NextForConditionalGeneration" + ("NextN" if is_draft else ""),
                    (),
                    {"__module__": package + suffix},
                )
                model = cls()
                model.config = NS(num_hidden_layers=3)
                setattr(model, role, True)
                model.quant_config = quant
                result = around_get_all_weights(
                    Mock(return_value=iter(weights)), None, None, model
                )
                self.assertEqual(result, expected)
        self.assertEqual(quant.convert_weights.call_count, 6)

    def test_capture_skips_scaled_mm(self):
        torch = Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_current_stream_capturing.return_value = True
        gemm = Mock(return_value=object())
        fn = load_function(
            "layers/quantization/fp8_fallback.py",
            "_apply_fallback_scaled_mm",
            torch=torch,
            _is_hcu=True,
            _HIPBLASLT_UNSUPPORTED_FP8_SHAPES=set(),
            _try_lightop_scaled_mm=lambda *a: None,
            triton_scaled_mm=gemm,
            N=NS(_process_scaled_mm_output=lambda out, *a: out),
            TORCH_DEVICE_IDENTITY=object(),
        )
        x = NS(device=NS(type="cuda", index=0), shape=(3, 64), dtype="fp8")
        self.assertIs(fn(x, x, 1, 1, x.shape, x.shape, None, "bf16"), gemm.return_value)
        torch._scaled_mm.assert_not_called()

    def test_flash_dsa_route(self):
        config = NS(
            text_config=NS(
                hidden_size=4096,
                n_routed_experts=288,
                qk_rope_head_dim=0,
                index_kpool=4,
                compression_config={
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "linear": {
                            "weights": {
                                "type": "float",
                                "num_bits": 8,
                                "strategy": "channel",
                            },
                            "input_activations": {
                                "type": "float",
                                "num_bits": 8,
                                "strategy": "token",
                                "dynamic": True,
                            },
                        }
                    },
                },
            )
        )
        args = NS(
            kv_cache_dtype="bf16",
            dcp_size=1,
            disaggregation_mode="null",
            attn_cp_size=1,
            quantization="compressed_tensors",
        )
        context = dict(
            is_glm5_next_hcu=lambda c: True,
            get_glm5_next_runtime_args=lambda: args,
            get_dsa_index_kpool=lambda c: c.index_kpool,
            get_gcn_arch=lambda: "gfx936",
        )
        for name in (
            "_is_glm53_flash",
            "uses_glm5_flash_fp8_kpool",
            "uses_glm5_flash_integer_kpool",
            "use_glm5_native_dsa",
        ):
            context[name] = load_function("glm5_next_policy.py", name, **context)
        native = context["use_glm5_native_dsa"]
        self.assertTrue(native(config))
        args.kv_cache_dtype = "fp8_e4m3"
        self.assertFalse(native(config))
        config.text_config.compression_config = None
        for args.quantization in ("slimquant_w4a8", "w8a8_int8"):
            self.assertFalse(native(config))

    def test_deferred_slot_reuse(self):
        allocator = NS(_hcu_pending_resets=[])
        path = "layers/attention/linear/kda_deferred.py"
        alloc = load_function(path, "after_alloc")
        slots = Mock()
        self.assertIs(alloc(slots, allocator, 3), slots)
        alloc(None, allocator, 1)
        self.assertEqual(allocator._hcu_pending_resets, [slots])
        torch = Mock()
        torch.cat.return_value = 2
        pool = NS(
            _replayssm_pending_resets=allocator._hcu_pending_resets,
            replayssm_pending=[1, 2, 3],
        )
        load_function(path, "reset_pending", torch=torch)(pool)
        slots.record_stream.assert_called_once_with(
            torch.cuda.current_stream.return_value
        )
        self.assertEqual(pool.replayssm_pending, [1, 2, 0])
        self.assertEqual(allocator._hcu_pending_resets, [])

    def test_mhc_adapter_device(self):
        pre, post, device = object(), object(), object()
        adapter = Mock(return_value=(post, pre))
        for resolver in (adapter, None):
            resolve = load_function(
                "kernel_compat.py",
                "_native_mhc_functions",
                _load_native_mhc_functions=lambda: (pre, post, resolver),
            )
            self.assertEqual(resolve(device), (post, pre) if resolver else (pre, post))
        adapter.assert_called_once_with(device, pre, post)

    def test_slimquant_legacy_shared_and_routed_experts(self):
        import re

        torch = NS(int8="int8", bfloat16="bf16")
        convert = load_function(
            "layers/quantization/slimquant_config.py",
            "_convert_legacy_weights",
            torch=torch,
            re=re,
        )
        shared = "model.language_model.layers.5.mlp.shared_experts.gate_proj.weight"
        routed = "model.layers.5.mlp.experts.2.down_proj.weight"
        weight = NS(dtype="int8", shape=(2, 4), float=lambda: values)
        values = Mock()
        values.__mul__ = Mock(return_value=Mock())
        scale = NS(shape=(2, 1), float=lambda: 2)
        result = list(
            convert(
                None,
                [
                    (shared + "_scale", scale),
                    (routed, weight),
                    (routed + "_scale", scale),
                    (shared, weight),
                ],
            )
        )
        self.assertEqual(result[:2], [(routed, weight), (routed + "_scale", scale)])
        self.assertEqual(
            result[2], (shared, values.__mul__.return_value.to.return_value)
        )
        values.__mul__.return_value.to.assert_called_once_with("bf16")
        with self.assertRaises(ValueError):
            list(convert(None, [(shared, weight)]))

    def test_kda_precompile_uses_split_qkv_strides(self):
        class Layers(list):
            dtype = "torch.float32"

            def __init__(self, shape, stride):
                self.shape = shape
                super().__init__([NS(shape=shape[1:], stride=lambda i: stride)])

        cache = NS(
            replayssm_g=Layers((2, 32, 4, 6, 128), 3072),
            temporal=Layers((2, 32, 4, 128, 128), 65536),
            replayssm_rawv=Layers((2, 32, 4, 6, 128), 3072),
            replayssm_rawk=Layers((2, 32, 4, 6, 128), 3072),
            replayssm_beta=Layers((2, 32, 4, 6), 24),
        )
        pool = NS(
            mamba_cache=cache, use_hcu_kda_replayssm=True, replayssm_pending=object()
        )
        backend = NS(req_to_token_pool=NS(mamba_pool=pool), _model_runner=object())
        compile_fn = Mock()
        flags = NS(
            SGLANG_KDA_USE_TILELANG_VERIFY=NS(get=lambda: True),
            SGLANG_GLM5_NEXT_FUSE_QKVBFG=NS(get=lambda: False),
        )
        modules = {
            "sglang.srt.environ": NS(envs=flags),
            "sglang.srt.model_executor.runner.base_cuda_graph_runner": NS(
                get_batch_sizes_to_capture=Mock(return_value=([1, 4, 16], []))
            ),
            "hcu_sglang.layers.attention.linear.kda_kernels.kda_tilelang_verify": NS(
                precompile=compile_fn
            ),
        }
        with patch.dict(sys.modules, modules):
            load_function(
                "layers/attention/linear/kda_backend.py", "_precompile_tilelang_verify"
            )(backend, 8, 6)
        kw = compile_fn.call_args.kwargs
        self.assertEqual(kw["n_list"], [1, 4])
        self.assertEqual(
            [kw[k + "_stride"] for k in "abqkv"], [512, 4, 1536, 1536, 1536]
        )
        self.assertTrue(kw["defer"])

    def test_kpool_decode_and_verify_refresh_index_pages(self):
        import torch

        path = "layers/attention/glm5_next/kpool/"
        convert = Mock(side_effect=lambda pages, k: pages[:, ::k] // k)
        launch = Mock()
        update = load_function(
            path + "planner.py",
            "update_kpool_write_plan",
            is_cuda=lambda: False,
            is_hcu=lambda: True,
            _is_kpool_layout_enabled=load_function(
                path + "planner.py", "_is_kpool_layout_enabled"
            ),
            _get_aot_kpool_write_plan=lambda: launch,
            build_pooled_page_table_64=convert,
        )
        decode = load_function(
            path + "indexer.py",
            "_get_kpool_decode_metadata",
            is_hcu=lambda: True,
            torch=torch,
            build_pooled_page_table_64=convert,
        )
        transform = load_function(
            path + "../dsa_backend.py", "_transform_table_1_to_real", torch=torch
        )
        for width in (1, 4):
            plan = NS(
                paged_page_table=torch.empty((width, 1), dtype=torch.int32),
                req=None,
                write_start=None,
                tail_logical_start=None,
                write_loc=None,
                pool_seqlens_per_q=None,
                seqlens_per_q=None,
                max_closed_pools=1,
                pool_schedule_metadata=None,
            )
            md = NS(
                kpool_write_plan=plan,
                pooled_cache_seqlens_int32=None,
                pooled_paged_mqa_schedule_metadata=None,
            )
            addr = plan.paged_page_table.data_ptr()
            for page in (1, 7):
                tokens = (
                    torch.arange(256, dtype=torch.int32).repeat(width, 1) + page * 256
                )
                real = transform(NS(real_page_size=64, device="cpu"), tokens)
                expected = list(range(4 * page, 4 * page + 4))
                update(
                    md,
                    write_start=None,
                    req_pool_indices=None,
                    real_page_table=real,
                    pool_size=4,
                    real_page_size=64,
                    num_draft_tokens=width,
                    forward_mode=NS(
                        is_target_verify=Mock(return_value=width > 1),
                        is_decode_or_idle=Mock(return_value=width == 1),
                        is_draft_extend_v2=lambda: False,
                    ),
                )
                self.assertEqual(real.tolist(), [expected] * width)
                self.assertEqual(plan.paged_page_table.data_ptr(), addr)
                self.assertEqual(plan.paged_page_table.tolist(), [[page]] * width)
                self.assertEqual(launch.call_args.kwargs["slots_per_page"], 64)
                self.assertIs(
                    launch.call_args.kwargs["real_page_table"], plan.paged_page_table
                )
                if width == 1:
                    lens, pages, _ = decode(
                        NS(index_kpool=4),
                        NS(attn_metadata=md),
                        real,
                        torch.tensor([256]),
                        64,
                    )
                    self.assertEqual(lens.tolist(), [64])
                    self.assertEqual(pages.tolist(), [[page]])

    def test_kpool_prefill_slots(self):
        plan = NS(
            ragged_q_len=[],
            ragged_pool_pages=[],
            cu_pages_excl=[],
            cu_q_len_excl=[],
            total_pool_pages=0,
        )
        load_function(
            "layers/attention/glm5_next/kpool/planner.py", "_append_local_rows"
        )(plan, 4, 64, [1] * 4, [3, 256, 259, 260])
        self.assertEqual(plan.ragged_pool_pages, [0, 1, 1, 2])
        self.assertEqual(plan.cu_pages_excl, [0, 0, 1, 2])

    def test_flash_draft_without_legacy_dp_flag(self):
        args = NS(
            disaggregation_mode="null",
            nnodes=1,
            pp_size=1,
            attn_cp_size=1,
            attn_dp_size=8,
            ep_size=8,
            tp_size=8,
            speculative_algorithm="EAGLE",
        )
        worker = NS(
            draft_extend_attn_backend=NS(),
            topk=1,
            target_worker=NS(
                model_runner=NS(model_config=NS(hf_config=None), model=NS())
            ),
        )
        modules = {
            "sglang.srt.runtime_context": NS(
                get_spec=lambda: NS(speculative_use_rejection_sampling=False)
            ),
            "hcu_sglang.glm5_next_policy": NS(
                get_glm5_next_runtime_args=lambda: args,
                is_glm5_flash_channel_fp8=lambda *_: True,
            ),
            "hcu_sglang.layers.attention.current_dsa.backend": NS(
                DeepseekSparseAttnBackend=NS
            ),
            "hcu_sglang.speculative_vp.config": NS(vp_size=lambda: 1),
        }
        with patch.dict(sys.modules, modules):
            hook = load_function(
                "layers/attention/current_dsa/__init__.py",
                "after_init_draft_attention_backend",
            )
            hook(None, worker)
            self.assertTrue(worker.draft_extend_attn_backend.align_flash_draft_extend)
            worker.draft_extend_attn_backend = NS()
            args.attn_dp_size = 1
            hook(None, worker)
            self.assertFalse(
                hasattr(worker.draft_extend_attn_backend, "align_flash_draft_extend")
            )

    def test_glm_owned_slimquant_shared_experts(self):
        reason = load_function(
            "models/glm5_next/model.py",
            "shared_experts_fusion_disable_reason",
            owner="ModelNextForCausalLM",
            _is_hcu=True,
            _is_cuda=True,
            _device_sm=90,
            get_parallel=lambda: NS(moe_ep_size=1),
            get_moe_a2a_backend=lambda: NS(is_deepep=lambda: False),
        ).__func__
        config = NS(text_config=NS(n_shared_experts=1))
        for name in ("slimquant_w4a8", "slimquant_w4a8_marlin"):
            self.assertIn(
                "SlimQuant",
                reason(object, config, NS(get_name=Mock(return_value=name))),
            )
        self.assertIn("HCU", reason(object, config, NS(get_name=lambda: "fp8")))

    def test_nextn_normalizes_language_prefixes(self):
        load = load_function(
            "models/glm5_next/nextn.py",
            "load_weights",
            Glm5NextForCausalLM=NS(load_weights=lambda _, w, is_nextn: list(w)),
        )
        names = [
            "model.",
            "model.language_model.",
            "language_model.model.",
            "language_model.",
        ]
        weights = [(prefix + "layers.3.x", i) for i, prefix in enumerate(names)]
        weights.append(("language_model.layers.30.x", 99))
        self.assertEqual(
            load(NS(config=NS(num_hidden_layers=3)), iter(weights)),
            [("model.layers.3.x", i) for i in range(4)],
        )

    def test_slimquant_packing_blocks_online_updates(self):
        import torch

        pack = Mock(side_effect=lambda x: x + 1)
        layer = NS(w13_weight=torch.zeros(2), w2_weight=torch.zeros(2))
        process = load_function(
            "layers/quantization/slimquant_deepep.py",
            "process_weights_after_loading",
            torch=torch,
        )
        with patch.dict(sys.modules, {"deepgemm": NS(pack_w4a8_moe_hipc_weight=pack)}):
            process(None, layer)
            process(None, layer)
        self.assertEqual(pack.call_count, 2)
        self.assertIn("online weight updates", layer._derived_weight_cache_error)
        self.assertTrue(torch.equal(layer.w2_weight, torch.ones(2)))

    def test_deferred_pool_requires_supported_verify_without_tracking(self):
        path = "layers/attention/linear/kda_deferred.py"
        tile = Mock(return_value=True)
        flags = NS(
            SGLANG_KDA_REPLAYSSM_DEFER_COMMIT=NS(get=lambda: True),
            SGLANG_KDA_USE_TILELANG_VERIFY=NS(get=tile),
        )
        initialize = load_function(
            path, "initialize_pool", envs=flags, torch=Mock(),
            get_spec=lambda: NS(speculative_adaptive=False),
        )
        after = load_function(path, "after_init_mamba_pool", initialize_pool=initialize)
        kernel = "hcu_sglang.layers.attention.linear.kda_kernels.kda_tilelang_verify"
        with patch.dict(sys.modules, {kernel: NS(_HAS_TILELANG=True)}):
            for enabled, width, topk, tracking, lazy, expected in (
                (True, 4, 1, False, False, True),
                (False, 4, 1, False, False, False),
                (True, 1, 1, False, False, False),
                (True, 9, 1, False, False, False),
                (True, 4, 2, False, False, False),
                (True, 4, 1, True, False, False),
                (True, 4, 1, False, True, False),
            ):
                tile.return_value = enabled
                state = NS(
                    temporal=NS(shape=(2, 32), device="cpu"),
                    replayssm_rawv=NS(shape=(2, 32, 4, width, 128)),
                )
                pool = NS(use_hcu_kda_replayssm=True, mamba_cache=state, replayssm_request_ring=False)
                req = NS(
                    mamba_pool=pool,
                    mamba_allocator=NS(),
                    enable_mamba_extra_buffer=tracking,
                    enable_mamba_extra_buffer_lazy=lazy,
                )
                after(
                    None,
                    req,
                    speculative_num_draft_tokens=width,
                    speculative_eagle_topk=topk,
                )
                self.assertEqual(hasattr(pool, "replayssm_pending"), expected)
                self.assertEqual(
                    hasattr(req.mamba_allocator, "_hcu_pending_resets"), expected
                )

    def test_kda_immediate_commit_preserves_tracking(self):
        import torch

        immediate, park, scatter = Mock(), Mock(), Mock()
        tile = Mock(return_value=True)
        flags = NS(
            SGLANG_KDA_REPLAYSSM_DEFER_COMMIT=NS(get=lambda: True),
            SGLANG_KDA_USE_TILELANG_VERIFY=NS(get=tile),
        )
        commit = load_function(
            "layers/attention/linear/kda_replayssm.py",
            "commit_kda_replayssm_after_verify",
            torch=torch,
            set_kda_replayssm_pending=park,
        )
        modules = {
            "sglang.srt.environ": NS(envs=flags),
            "sglang.kernels.ops.mamba.mamba_state_scatter_triton": NS(
                fused_conv_window_scatter_with_mask=scatter
            ),
            "hcu_sglang.layers.attention.linear.kda_kernels.kda_replayssm_spec_decode": NS(
                commit_kda_replayssm_spec_all_layers=immediate
            ),
        }
        state = NS(
            replayssm_rawk=NS(shape=(1, 8, 4)),
            temporal=None,
            replayssm_g=None,
            replayssm_beta=None,
            conv=[0],
            intermediate_conv_window=[1],
        )
        with patch.dict(sys.modules, modules):
            for enabled, width, track in (
                (True, 4, None),
                (False, 4, None),
                (True, 9, None),
                (True, 4, 2),
            ):
                tile.return_value = enabled
                state.replayssm_rawv = NS(shape=(1, 8, 4, width, 128))
                immediate.reset_mock()
                scatter.reset_mock()
                commit(
                    spec_state=state,
                    state_batch_indices=torch.tensor([1]),
                    accept_lens=torch.tensor([2]),
                    last_correct_step_indices=1,
                    pending=torch.zeros(8),
                    use_hcu_kda=True,
                    mamba_track_indices=track,
                    mamba_steps_to_track=track,
                )
                deferred = enabled and width == 4 and track is None
                self.assertEqual(immediate.called, not deferred)
                self.assertEqual(park.call_args.args[-1].item(), 2 if deferred else 0)
                self.assertEqual(scatter.call_count, 2 if track else 1)

    def test_gather_disabled_keeps_tail_and_negative_padding(self):
        import torch

        path = "layers/attention/current_dsa/backend.py"
        resolve = load_function(path, "_resolve_kpool_tail_backend")
        check = load_function(path, "_check_kpool_tail_backend")
        sparse = Mock(return_value=(object(), None, None))
        dequant = Mock(return_value=torch.zeros(7, 1, 512))
        forward = load_function(
            path,
            "_forward_flashmla_sparse",
            torch=torch,
            _is_hcu=True,
            get_flashmla_op=lambda *a, **kw: sparse,
            dequantize_k_cache_paged=dequant,
        )
        flag = Mock()
        init = load_function(
            path,
            "_init_hcu_kpool",
            logger=Mock(),
            envs=NS(SGLANG_DSA_HCU_USE_LIGHTOP_DECODE_GATHER=flag),
        )
        args = NS(
            dcp_size=1,
            kv_cache_dtype="fp8_e4m3",
            disaggregation_mode="null",
            attn_cp_size=1,
        )
        lightop = Mock()
        for fp8 in (True, False):
            backend = NS(
                dsa_index_kpool=4,
                dsa_index_topk=4,
                dsa_decode_impl="flashmla_kv",
                dsa_kv_cache_store_fp8=True,
                kv_cache_dim=528,
                kv_lora_rank=512,
                physical_page_size=64,
            )
            policy = NS(
                uses_glm5_flash_fp8_kpool=Mock(return_value=fp8),
                uses_glm5_flash_integer_kpool=Mock(return_value=not fp8),
            )
            with patch.dict(
                sys.modules, {"hcu_sglang.glm5_next_policy": policy, "lightop": lightop}
            ):
                flag.get.return_value = True
                init(backend, args, None)
                self.assertIs(
                    backend._hcu_kpool_decode_gather,
                    lightop.op.decode_gather_and_up_convert_with_indices,
                )
                flag.get.return_value = False
                init(backend, args, None)
                self.assertIsNone(backend._hcu_kpool_decode_gather)
            backend._pad_hcu_kpool_indices = lambda x, backend=backend, **kw: (
                load_function(path, "_pad_hcu_kpool_indices", torch=torch)(
                    backend, x, **kw
                )
            )
            indices = torch.tensor([[20, 21, 22, 23, 41, 42, -1]], dtype=torch.int32)
            impl = resolve(backend, indices, "flashmla_kv")
            self.assertEqual(impl, "flashmla_sparse")
            check(backend, indices, impl, "decode")
            forward(
                backend,
                torch.zeros(1, 8, 512),
                torch.zeros(43, 1, 528, dtype=torch.uint8),
                512,
                indices,
                1.0,
            )
            self.assertEqual(
                dequant.call_args.args[1].tolist(), [20, 21, 22, 23, 41, 42, 0]
            )
            out = sparse.call_args.kwargs["indices"][0, 0]
            self.assertEqual(out[:7].tolist(), [0, 1, 2, 3, 4, 5, -1])
            self.assertTrue((out[7:] == -1).all())

    def test_dsa_pool_v100_flags_and_fp4_layout(self):
        import torch

        class Base:
            def __init__(
                self, size, page_size, dtype, rank, rope, layers, *args, **kwargs
            ):
                self.page_size, self.dtype, self.layer_num = page_size, dtype, layers
                self.start_layer = 0
                self.dsa_kv_cache_store_fp8 = (
                    kwargs["override_kv_cache_dim"] is not None
                )

        class Pool(Base):
            index_bytes_per_token_for = staticmethod(
                lambda dim, fp4: (dim // 2 if fp4 else dim) + 4
            )
            _init_kpool_compress_tail_buffers = Mock()
            _initialize_int8_index_k_workspace = Mock()
            _finalize_allocation_log = Mock()

        native = NS(
            DSATokenToKVPool=Pool,
            torch=torch,
            _is_cuda=True,
            _is_hip=False,
            is_xpu=lambda: False,
            _is_gfx95_supported=False,
            get_parallel=lambda: NS(attn_dcp_size=1),
            IndexKeyCache=Mock(),
        )
        mode = NS(BF16=1, FP8_SCALED=2, INT8_SCALED=3)
        cache = NS(
            IndexKCacheMode=mode,
            get_dsa_index_page_size=lambda *a, **kw: 64,
            resolve_dsa_index_k_cache_mode=lambda *a, **kw: mode.BF16,
        )
        path = "mem_cache/dsa_pool_methods.py"
        initialize = load_function(path, "__init__", N=native, K=cache, _is_hcu=True)
        Pool._create_index_key_cache = load_function(
            path, "_create_index_key_cache", N=native, K=cache
        )
        pool = Pool.__new__(Pool)
        pool._create_index_k_buffer = Mock()
        args = (pool, 128, 64, 512, torch.float8_e4m3fn, 0, 2, "cpu", 128, False)
        kernel = NS(attention_backend="hcu_mla")
        context = NS(get_exec=lambda: NS(kernel=kernel))
        with patch.dict(sys.modules, {"sglang.srt.runtime_context": context}):
            for dim, decode, raw in (
                (512, "dsa", True),
                (528, "dsa", False),
                (528, "hcu_mla", True),
            ):
                kernel.decode_attention_backend = decode
                initialize(*args, dim, kv_scale_ue8m0=True, fp8_cast_on_write=True)
                self.assertTrue(pool.kv_scale_ue8m0)
                self.assertEqual(pool.fp8_cast_on_write, raw)
                self.assertEqual(pool.index_bytes_per_token, 132)
        for kpool in (1, 4):
            with self.assertRaisesRegex(NotImplementedError, "FP4"):
                initialize(*args, 512, index_kpool=kpool, use_fp4_indexer=True)
        initialize = load_function(path, "__init__", N=native, K=cache, _is_hcu=False)
        layout = NS(PAGED_FP4_KEYS_WITH_SCALES="packed")
        with patch.dict(
            sys.modules,
            {"sglang.srt.mem_cache.device_pool_info": NS(IndexKeyLayout=layout)},
        ):
            initialize(*args, 512, use_fp4_indexer=True)
            self.assertEqual(pool.index_bytes_per_token, 68)
            self.assertIs(pool.index_key_cache, native.IndexKeyCache.return_value)
            self.assertFalse(pool.use_fp8_index_k_cache)
        with self.assertRaisesRegex(ValueError, "FP4"):
            initialize(*args, 512, index_kpool=4, use_fp4_indexer=True)

    def test_kda_uses_live_state_id_mapping(self):
        path = "layers/attention/linear/kda_backend.py"
        import torch

        prepare, triton = Mock(), Mock()

        class Base:
            # The copy is the v1.0.0 init text and runs whole: these stand in for
            # the host members it reads.
            def validate_mis_support(self, server_args):
                pass

            def get_cuda_graph_seq_len_fill_value(self):
                return 1

            def _replayssm_request_ring(self):
                return False

            def _fill_replayssm_ring_indices(self, bs, req_pool_indices, num_padding=0):
                return None

        init = load_function(
            path,
            "__init__",
            owner="_BaseMethods",
            MambaAttnBackendBase=Base,
            PAD_SLOT_ID=-1,
            STATE_PART="state",
            ForwardMetadata=NS,
            get_spec=lambda: NS(speculative_eagle_topk=0),
            get_memory=lambda: NS(enable_unified_memory=False),
            torch=torch,
            fused_replay_state_indices=triton,
            get_bool_env_var=lambda *a, **kw: True,
            prepare_fused_replay_state_indices=prepare,
        )
        router = NS(part_view=Mock(), part_indices=Mock())
        for holds, table in ((True, None), (True, [4, 3]), (False, None)):
            pool = NS(state_sub_pool=3, holds_state_slots=holds)
            runner = NS(
                server_args=None,
                device="cuda",
                is_draft_worker=False,
                req_to_token_pool=pool,
                token_to_kv_pool=NS(layer_router=router),
                runner_ids=NS(
                    state_ids=Mock(return_value=NS(read_v2p=table)),
                    request_ids=Mock(),
                ),
            )
            backend = Base()
            init(backend, runner)
            runner.runner_ids.state_ids.assert_called_once_with(3)
            expected = prepare.return_value if holds and table is None else triton
            self.assertIs(backend._fused_replay_state_indices, expected)
        replay = load_function(
            path,
            "_replay_metadata",
            owner="_BaseMethods",
            _refresh_handoff_rows=Mock(),
            _validate_mamba_replay_state_indices=False,
            ForwardMetadata=NS,
        )
        backend._fused_state_indices_ok = True
        pool.req_index_to_mamba_index_mapping = torch.tensor([0, 2])
        backend.req_to_token_pool = pool
        backend.replayssm_write_pos_list = None
        backend.state_indices_list = [torch.zeros(1)]
        backend.query_start_loc_list = [torch.zeros(2)]
        backend.cached_cuda_graph_decode_query_start_loc = torch.arange(2)
        mode = NS(is_target_verify=lambda: False, is_decode_or_idle=lambda: True)
        for value in (5, 9):
            backend._state_ids.read_v2p = torch.tensor([0, 3, value])
            replay(backend, 1, torch.tensor([1]), mode, None, None)
            self.assertIs(triton.call_args.kwargs["v2p"], backend._state_ids.read_v2p)

    def _kda_metadata(self, name):
        import torch

        path = "layers/attention/linear/kda_backend.py"
        method = load_function(
            path,
            name,
            owner="_BaseMethods",
            torch=torch,
            ForwardMetadata=NS,
            _refresh_handoff_rows=load_function(
                path, "_refresh_handoff_rows", torch=torch
            ),
            _validate_mamba_replay_state_indices=False,
        )
        backend = NS(
            device="cpu",
            topk=1,
            handoff_rows_list=[],
            req_to_token_pool=NS(get_mamba_indices=lambda rows: rows + 10),
            _translate_mamba_indices=lambda rows: rows,
            _has_cpu_prefill_track_metadata=lambda batch: False,
            _replayssm_request_ring=lambda: False,
            _fill_replayssm_ring_indices=lambda bs, req_pool_indices, num_padding=0: None,
        )
        mode = NS(
            is_decode_or_idle=lambda: False,
            is_extend=lambda **kwargs: True,
            is_draft_extend_v2=lambda: False,
            is_target_verify=lambda: True,
        )
        return method, backend, mode

    def test_kda_graph_verify_layout(self):
        import torch

        replay, backend, mode = self._kda_metadata("_replay_metadata")
        backend._fused_state_indices_ok = False
        ring = torch.empty(2, dtype=torch.int32)
        backend.replayssm_ring_indices_list = [None, ring]
        backend._fill_replayssm_ring_indices = Mock(return_value=ring)
        backend.replayssm_write_pos_list = None
        backend.state_indices_list = [None, torch.empty(2, dtype=torch.int32)]
        offsets = torch.empty(3, dtype=torch.int32)
        backend.query_start_loc_list = [None, offsets]
        backend.cached_cuda_graph_verify_query_start_loc = torch.arange(0, 9, 4)
        spec = NS(draft_token_num=4)

        def run(layout, padding=0, capture=False):
            meta = replay(
                backend,
                2,
                torch.tensor([3, 5]),
                mode,
                spec,
                None,
                num_padding=padding,
                in_capture=capture,
                mamba_track_indices=None,
                ragged_verify_layout=layout,
            )
            self.assertIs(meta.query_start_loc, offsets)
            self.assertIs(meta.replayssm_ring_indices, ring)
            self.assertEqual(backend._fill_replayssm_ring_indices.call_args.args[2], padding)
            return offsets.tolist()

        self.assertEqual(run(None, capture=True), [0, 4, 8])
        capped = NS(bs=2, cap=4, qo_indptr_device=torch.tensor([0, 2, 5]))
        self.assertEqual(run(capped), [0, 2, 5])
        pad = Mock(return_value=NS(qo_indptr_device=torch.tensor([0, 3, 3])))
        self.assertEqual(run(NS(bs=1, cap=None, padded_to_bucket=pad), 1), [0, 3, 3])
        pad.assert_called_once_with(padded_bs=2, cap=4)
        self.assertEqual(backend.handoff_rows_list[-1].tolist(), [3, -1])
        self.assertEqual(run(None, 1), [0, 4, 4])
        spec.ragged_verify_layout = capped
        self.assertEqual(run(None), [0, 2, 5])

    def test_kda_eager_verify_layout(self):
        import torch

        forward, backend, mode = self._kda_metadata("_forward_metadata")
        batch = NS(
            batch_size=2,
            req_pool_indices=torch.tensor([5, 7]),
            logical_forward_mode=mode,
            forward_mode=mode,
            mamba_track_indices=None,
            mamba_track_mask=None,
            extend_start_loc=None,
            extend_seq_lens=None,
            input_ids=torch.arange(8),
            spec_info=NS(draft_token_num=4),
            ragged_verify_layout=NS(qo_indptr_device=torch.tensor([0, 1, 4])),
        )
        backend._replayssm_request_ring = lambda: True
        backend._ring_ids = NS(ids=lambda rows: rows - 2)
        current = batch.ragged_verify_layout.qo_indptr_device
        meta = forward(backend, batch)
        self.assertEqual(meta.replayssm_ring_indices.tolist(), [3, 5])
        self.assertEqual(meta.mamba_cache_indices.tolist(), [15, 17])
        self.assertIs(meta.query_start_loc, current)
        legacy = NS(qo_indptr_device=torch.tensor([0, 3, 6]))
        batch.spec_info.ragged_verify_layout = legacy
        self.assertIs(forward(backend, batch).query_start_loc, current)
        batch.ragged_verify_layout = None
        self.assertIs(forward(backend, batch).query_start_loc, legacy.qo_indptr_device)
        del batch.ragged_verify_layout
        del batch.spec_info.ragged_verify_layout
        self.assertEqual(forward(backend, batch).query_start_loc.tolist(), [0, 4, 8])

    def test_kda_empty_batch_preserves_handoff_rows(self):
        import torch

        forward, backend, _ = self._kda_metadata("_forward_metadata")
        empty = torch.empty(0, dtype=torch.long)
        batch = NS(batch_size=0, seq_lens=empty, req_pool_indices=empty)
        for warm in (False, True):
            with self.subTest(warm=warm):
                rows = [torch.tensor([7], dtype=torch.int32)] if warm else []
                backend.handoff_rows_list = rows
                meta = forward(backend, batch)
                self.assertEqual(meta.query_start_loc.tolist(), [0])
                self.assertEqual(meta.query_start_loc.dtype, torch.int32)
                self.assertEqual(meta.mamba_cache_indices.shape, (0,))
                self.assertEqual(meta.mamba_cache_indices.dtype, torch.int32)
                self.assertEqual(meta.logical_num_tokens, 0)
                self.assertEqual([row.tolist() for row in rows], [[7]] if warm else [])

    def test_kda_commit_uses_forward_or_explicit_slots(self):
        import torch

        saved = NS(working=torch.tensor([7]), track=torch.tensor([6]), ring=torch.tensor([2]))
        reused = NS(working=torch.tensor([4]), track=torch.tensor([5]), ring=torch.tensor([1]))
        resolve, relay, fold = Mock(return_value=saved), Mock(return_value=reused), Mock()
        pool = NS(
            replayssm_spec_fold=True,
            replayssm_is_kda=True,
            use_hcu_kda=True,
            replayssm_request_ring=True,
            replayssm_cache_base=None,
            get_speculative_mamba2_params_all_layers=Mock(),
        )
        # The copy is the v1.0.0 text: it reads the pool through the layer router,
        # asks the built megakernel first and commits the PLE state after the fold.
        worker = NS(
            model_runner=NS(
                model_config=None,
                model=None,
                token_to_kv_pool=NS(layer_router=NS(part_view=lambda part: pool)),
                attn_backend=NS(forward_state_slots=resolve),
            )
        )
        batch = NS(forward_mode=NS(is_idle=lambda: False), mamba_track_indices=torch.tensor([1]))
        commit = load_function(
            "speculative_kda.py",
            "commit_mamba_states_after_verify",
            mambaish_config=Mock(),
            pp_spec_stable_rows_enabled=lambda: False,
            STATE_PART="state",
            built_megakernel=lambda model: None,
            SupportsRecurrentCommit=type("Built", (), {}),
        )
        modules = {
            "sglang.srt.speculative.spec_utils": NS(
                _verify_commit_step_indices=Mock(),
                relayed_commit_state_slots=relay,
            ),
            "sglang.srt.layers.attention.hybrid_linear_attn_backend": NS(
                commit_ple_states_after_verify=Mock()
            ),
            "hcu_sglang.layers.attention.linear.kda_replayssm": NS(
                commit_kda_replayssm_after_verify=fold
            ),
        }
        with patch.dict(sys.modules, modules):
            for slots, expected in ((None, saved), (reused, reused)):
                commit(worker, batch, torch.tensor([2]), torch.tensor([0]), 2, (1, 0), slots)
                kw = fold.call_args.kwargs
                self.assertEqual(kw["state_batch_indices"].item(), expected.working.item())
                self.assertEqual(kw["mamba_track_indices"].item(), expected.track.item())
                self.assertEqual(kw["ring_indices"].item(), expected.ring.item())
        resolve.assert_called_once_with(1, batch.mamba_track_indices)
        relay.assert_not_called()

    def test_kda_request_ring_uses_separate_rows(self):
        import torch

        path = "layers/attention/linear/"
        stage, launch = Mock(), Mock()
        triton = NS(next_power_of_2=lambda n: n, cdiv=lambda a, b: 1)
        recurrent = load_function(
            path + "kda_kernels/fused_sigmoid_gating_recurrent.py",
            "fused_sigmoid_gating_delta_rule_update",
            torch=torch,
            triton=triton,
            fused_sigmoid_gating_delta_rule_update_kernel_hcu={(1, 1, 1): stage},
        )
        slots, rows = torch.tensor([7]), torch.tensor([2])
        window = torch.zeros(1, 3, 1, 4, 8)
        state = NS(
            conv=[torch.empty(1, 1)],
            intermediate_conv_window=[torch.empty(1, 1)],
            temporal=torch.zeros(8, 1, 8, 8),
            replayssm_rawv=window[0],
            replayssm_rawk=window[0],
            replayssm_g=window[0],
            replayssm_beta=window[0, ..., 0],
        )
        verify = load_function(
            path + "kda_backend.py",
            "_hcu_forward_extend",
            causal_conv1d_update=lambda x, *a, **kw: x,
        )
        pool = NS(use_hcu_kda_replayssm=True, replayssm_request_ring=True)
        backend = NS(
            req_to_token_pool=NS(mamba_pool=pool),
            # the copy is the v1.0.0 text: the layer cache is the host's own read
            state_layer_cache=lambda layer_id: state,
            verify_intermediate_state_indices=torch.tensor([0]),
            forward_metadata=NS(
                query_start_loc=torch.tensor([0, 2]),
                mamba_cache_indices=slots,
                replayssm_ring_indices=rows,
                retrieve_next_token=None,
                retrieve_next_sibling=None,
                retrieve_parent_token=None,
            ),
        )
        layer = NS(
            layer_id=0,
            q_dim=8,
            k_dim=8,
            v_dim=8,
            head_q_dim=8,
            head_k_dim=8,
            head_v_dim=8,
            conv_weights=None,
            bias=None,
            A_log=None,
            dt_bias=None,
            lower_bound=-5.0,
        )
        batch = NS(forward_mode=NS(is_target_verify=lambda: True), spec_info=NS(draft_token_num=2))
        kernel = "hcu_sglang.layers.attention.linear.kda_kernels.fused_sigmoid_gating_recurrent"
        with patch.dict(
            sys.modules, {kernel: NS(fused_sigmoid_gating_delta_rule_update=recurrent)}
        ):
            verify(backend, layer, batch, torch.zeros(2, 24), torch.zeros(2, 8), torch.zeros(2, 1))
        self.assertIs(stage.call_args.kwargs["h0_indices"], slots)
        self.assertIs(stage.call_args.kwargs["ring_indices"], rows)
        self.assertTrue(stage.call_args.kwargs["DISABLE_STATE_UPDATE"])
        commit = load_function(
            path + "kda_kernels/kda_replayssm_spec_decode.py",
            "commit_kda_replayssm_spec_all_layers",
            torch=torch,
            triton=triton,
            kda_replayssm_exact_fold_kernel={(1, 1, 1): launch},
        )
        commit(
            checkpoint_state=torch.zeros(1, 8, 1, 8, 8),
            rawv_cache=window,
            rawk_cache=window,
            g_cache=window,
            beta_cache=torch.zeros(1, 3, 1, 4),
            ssm_state_indices=slots,
            ring_indices=rows,
            accept_lens=torch.tensor([2]),
        )
        self.assertIs(launch.call_args.args[5], slots)
        self.assertIs(launch.call_args.kwargs["ring_indices"], rows)

    def test_kda_adaptive_width_commits_immediately(self):
        import torch

        path = "layers/attention/linear/"
        flags = NS(
            SGLANG_KDA_REPLAYSSM_DEFER_COMMIT=NS(get=lambda: True),
            SGLANG_KDA_USE_TILELANG_VERIFY=NS(get=lambda: True),
            SGLANG_GLM5_NEXT_FUSE_QKVBFG=NS(get=lambda: False),
        )
        initialize = load_function(
            path + "kda_deferred.py",
            "initialize_pool",
            envs=flags,
            torch=torch,
            get_spec=lambda: NS(speculative_adaptive=True),
        )
        precompile = load_function(path + "kda_backend.py", "_precompile_tilelang_verify")
        commit = load_function(
            path + "kda_replayssm.py",
            "commit_kda_replayssm_after_verify",
            set_kda_replayssm_pending=Mock(),
        )
        window = torch.zeros(1, 8, 1, 4, 128)
        state = NS(
            temporal=torch.zeros(1, 8, 1, 128, 128),
            replayssm_rawv=window,
            replayssm_rawk=window,
            replayssm_g=window,
            replayssm_beta=window[..., 0],
            conv=[],
            intermediate_conv_window=[],
        )
        pool = NS(use_hcu_kda_replayssm=True, mamba_cache=state)
        backend = NS(req_to_token_pool=NS(mamba_pool=pool), _model_runner=None)
        compile_fn, fold = Mock(), Mock()
        kernels = "hcu_sglang.layers.attention.linear.kda_kernels."
        modules = {
            "sglang.srt.environ": NS(envs=flags),
            "sglang.srt.model_executor.runner.base_cuda_graph_runner": NS(
                get_batch_sizes_to_capture=lambda *a, **kw: ([1], [])
            ),
            "sglang.kernels.ops.mamba.mamba_state_scatter_triton": NS(
                fused_conv_window_scatter_with_mask=Mock()
            ),
            kernels + "kda_tilelang_verify": NS(_HAS_TILELANG=True, precompile=compile_fn),
            kernels + "kda_replayssm_spec_decode": NS(commit_kda_replayssm_spec_all_layers=fold),
        }
        with patch.dict(sys.modules, modules):
            initialize(pool, speculative_num_draft_tokens=4, speculative_eagle_topk=1)
            for width in (2, 4, 2):
                precompile(backend, 1, width)
                kw = compile_fn.call_args.kwargs
                self.assertEqual((kw["S"], kw["W"], kw["defer"]), (width, 4, False))
                commit(
                    spec_state=state,
                    state_batch_indices=torch.tensor([1]),
                    accept_lens=torch.tensor([width]),
                    last_correct_step_indices=width - 1,
                    use_hcu_kda=True,
                    pending=getattr(pool, "replayssm_pending", None),
                )
        self.assertEqual([c.kwargs["accept_lens"].item() for c in fold.call_args_list], [2, 4, 2])

    def test_kda_speculative_commit_requires_state_routing(self):
        import types

        path = "speculative_kda.py"
        commit = load_function(path, "commit_mamba_states_after_verify")
        for routed, relay in (
            (False, True),
            (True, False),
            (False, False),
            (True, True),
        ):
            with self.subTest(routed=routed, relay=relay):
                base = NS(state_layer_cache=Mock()) if routed else NS()
                utils = NS(
                    __builtins__=vars(sys.modules["builtins"]),
                    _verify_commit_step_indices=Mock(),
                    mambaish_config=Mock(return_value=None),
                )
                if relay:
                    utils.relayed_commit_state_slots = Mock()
                registry = NS(_hooks={}, register=Mock())
                modules = {
                    "sglang.srt.speculative.spec_utils": utils,
                    "sglang.srt.layers.attention.hybrid_linear_attn_backend": NS(
                        MambaAttnBackendBase=base
                    ),
                    "sglang.srt.plugins.hook_registry": NS(
                        HookRegistry=registry, HookType=NS(REPLACE="replace")
                    ),
                }
                register = load_function(
                    path,
                    "register_hooks",
                    types=types,
                    N=utils,
                    use_qwen4_kv_storage=lambda: False,
                    is_hcu=lambda: True,
                    _HOOK=None,
                    commit_mamba_states_after_verify=commit,
                )
                with patch.dict(sys.modules, modules):
                    register()
                    if not (routed and relay):
                        registry.register.assert_not_called()
                        continue
                    registry.register.assert_called_once()
                    _, hook, _ = registry.register.call_args.args
                    worker = NS(model_runner=NS(model_config=None))
                    hook(worker, None, None, None, 4)
                    utils.mambaish_config.assert_called_once_with(None)
