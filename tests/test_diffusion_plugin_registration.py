# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from hcu_sglang import multimodal_gen
from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_teacache, qknorm_rope

# release #188 routes the diffusion FP8 linear through HCU kernels unless the
# selector of a route answers "stock"; each route then adds one owned target.
FP8_WEIGHT_SCALE_ROUTE = (
    'sglang.multimodal_gen.runtime.layers.quantization.fp8.'
    'Fp8LinearMethod.process_weights_after_loading'
)
FP8_PER_TOKEN_QUANT_ROUTE = (
    'sglang.srt.layers.quantization.fp8_utils._apply_fallback_scaled_mm'
)
UNCONDITIONAL_TARGETS = {
    'diffusers.models.resnet.ResnetBlock2D.forward',
    'sglang.multimodal_gen.runtime.layers.quantization.fp8.requantize_with_max_scale',
    'sglang.multimodal_gen.runtime.models.dits.flux_2._defer_gated_residual',
    'sglang.multimodal_gen.runtime.models.dits.flux_2._flux2_gated_resnorm',
    'sglang.multimodal_gen.runtime.models.dits.flux_2._flux2_norm_modulate',
    'sglang.multimodal_gen.runtime.models.dits.flux_2._flux2_single_qk_rope',
    'sglang.kernels.ops.diffusion.rope.qknorm_rope_jit.can_use_fused_inplace_qknorm_rope',
    'sglang.kernels.ops.diffusion.rope.qknorm_rope_jit.fused_inplace_qknorm_rope',
    'sglang.multimodal_gen.configs.pipeline_configs.ltx_2.LTX2PipelineConfig.supports_dynamic_batching',
    'sglang.multimodal_gen.configs.pipeline_configs.wan.Wan2_2_T2V_A14B_Config.__post_init__',
    'sglang.multimodal_gen.configs.pipeline_configs.wan.Wan2_2_TI2V_5B_Config.__post_init__',
    'sglang.multimodal_gen.configs.pipeline_configs.wan.WanI2V480PConfig.__post_init__',
    'sglang.multimodal_gen.configs.sample.minimax_h3.MiniMaxH3SamplingParams._validate',
    'sglang.multimodal_gen.configs.sample.minimax_h3.MiniMaxH3SamplingParams.video_request_extra_fields',
    'sglang.multimodal_gen.configs.sample.sampling_params.SamplingParams.add_cli_args',
    'sglang.multimodal_gen.configs.sample.sampling_params.SamplingParams.from_pretrained',
    'sglang.multimodal_gen.configs.sample.sampling_params.SamplingParams.from_user_sampling_params_args',
    'sglang.multimodal_gen.runtime.layers.attention.backends.sparse_linear_attn.SparseLinearAttentionImpl.forward',
    'sglang.multimodal_gen.runtime.layers.attention.backends.sparse_linear_attn._initialize_linear_attention',
    'sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn.SubBlockSparseAttentionImpl._build_dense_impl',
    'sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn._get_subblock_sparse_attention_runner',
    'sglang.multimodal_gen.runtime.layers.attention.layer.LocalAttention.forward',
    'sglang.multimodal_gen.runtime.layers.attention.layer.USPAttention._forward_with_replicated_kv_prefix_split',
    'sglang.multimodal_gen.runtime.layers.attention.turbo_layer.MinimalA2AAttnOp.__init__',
    'sglang.multimodal_gen.runtime.layers.attention.turbo_layer.MinimalA2AAttnOp.forward',
    'sglang.multimodal_gen.runtime.layers.linear.UnquantizedLinearMethod.apply',
    'sglang.multimodal_gen.runtime.layers.quantization.fp8.Fp8LinearMethod.apply',
    'sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader.TransformerLoader.load_state_dict_model',
    'sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader.inspect_minimax_h3_safetensors',
    'sglang.multimodal_gen.runtime.loader.component_loaders.transformer_loader.resolve_transformer_quant_load_spec',
    'sglang.multimodal_gen.runtime.loader.fsdp_load.load_model_from_full_model_state_dict',
    'sglang.multimodal_gen.runtime.models.dits.ltx_2.LTX2Attention.forward',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3Attention.__init__',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3Attention._attend',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTBlock.__init__',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTBlock.forward',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._embed',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_predict_targets',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_record_targets',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel._h3_spectrum_requested',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.begin_spectrum_step',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.__init__',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3DiTModel.post_load_weights',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3FinalLayer.__init__',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3FinalLayer.forward',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.MiniMaxH3MLP.forward',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_qk_norm',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_gate',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_rmsnorm_scale_shift',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_scale_shift',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3._silu_mul',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.indexed_gate_bf16_',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.indexed_gate_rmsnorm_scale_shift_',
    'sglang.multimodal_gen.runtime.models.dits.minimax_h3.rmsnorm_indexed_scale_shift',
    'sglang.multimodal_gen.runtime.models.dits.qwen_image21.QwenImage21Attention.__init__',
    'sglang.multimodal_gen.runtime.models.dits.wanvideo.WanTransformer3DModel.__init__',
    'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module.try_fused_scaled_residual_add_exact',
    'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae.AutoencoderKL.setup_forward',
    'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor.VAEProcessor.convert_numpy_to_tensor',
    'sglang.multimodal_gen.runtime.pipelines_core.executors.pipeline_executor.PipelineExecutor.profile_execution',
    'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.text_connector.LTX2TextConnectorStage.forward',
    'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop.MiniMaxH3DenoiseBranch.forward_kwargs',
    'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_full_loop',
    'sglang.multimodal_gen.runtime.platforms.cuda.CudaPlatformBase.get_attn_backend_cls_str',
    'sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform.get_attn_backend_cls_str',
}


def fp8_routes(weight_scale='stock', per_token='stock'):
    """Pin the two selectors of the diffusion FP8 routes to fixed answers."""
    from hcu_sglang.multimodal_gen.runtime.layers.quantization import fp8
    stack = ExitStack()
    stack.enter_context(
        patch.object(fp8, 'diffusion_fp8_weight_scale', return_value=weight_scale))
    stack.enter_context(
        patch.object(fp8, 'fp8_per_token_per_tensor_impl', return_value=per_token))
    return stack


class DiffusionPluginRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.srt_calls = []
        self.diffusion_calls = []
        srt_calls, diffusion_calls = self.srt_calls, self.diffusion_calls

        class SrtRegistry:
            _hooks = defaultdict(list)

            @staticmethod
            def register(*args):
                srt_calls.append(args)
                SrtRegistry._hooks[args[0]].append((args[2], args[1], None))

        class DiffusionRegistry:
            _hooks = defaultdict(list)

            @staticmethod
            def register(*args):
                diffusion_calls.append(args)
                DiffusionRegistry._hooks[args[0]].append((args[2], args[1], None))

        self.srt = ModuleType('sglang.srt.plugins.hook_registry')
        self.srt.HookRegistry = SrtRegistry
        self.srt.HookType = type('HookType', (), {'AROUND': object(), 'AFTER': object(), 'REPLACE': object()})
        self.diffusion = ModuleType('sglang.multimodal_gen.runtime.platforms.plugins')
        self.diffusion.HookRegistry = DiffusionRegistry
        self.platforms = ModuleType('sglang.multimodal_gen.runtime.platforms')
        self.platforms.current_platform = SimpleNamespace(is_rocm=lambda: True)
        wan = ModuleType('sglang.multimodal_gen.runtime.models.dits.wanvideo')
        wan.WanTransformerBlock = type('WanTransformerBlock', (), {'_fused_qkv': lambda self, device: None})
        self.modules = patch.dict('sys.modules', {
            self.srt.__name__: self.srt,
            self.diffusion.__name__: self.diffusion,
            self.platforms.__name__: self.platforms,
            wan.__name__: wan,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_diffusion_callback_uses_only_its_owned_registry(self):
        with fp8_routes():  # the unconditional inventory; the routes have their own test below
            multimodal_gen.register()
        self.assertEqual(self.srt_calls, [])
        self.assertEqual(len(self.diffusion_calls), len(UNCONDITIONAL_TARGETS))
        targets = {call[0] for call in self.diffusion_calls}
        self.assertEqual(targets, UNCONDITIONAL_TARGETS)
        self.assertTrue(all(callable(call[1]) for call in self.diffusion_calls))

        self.assertIn(
            (
                "sglang.multimodal_gen.runtime.models.dits.minimax_h3."
                "MiniMaxH3DiTModel.begin_spectrum_step",
                minimax_h3_teacache.around_begin_step,
                self.srt.HookType.AROUND,
            ),
            self.diffusion_calls,
        )

    def test_flux2_fp8_fa_opt_in(self):
        with fp8_routes(), patch.dict("os.environ", SGLANG_HCU_FLUX2_FP8_FA="1"):
            multimodal_gen.register()
            multimodal_gen.register()
        prefix = "sglang.multimodal_gen.runtime.models.dits.flux_2."
        extra = {prefix + name + ".forward" for name in (
            "Flux2Attention", "Flux2ParallelSelfAttention"
        )}
        self.assertEqual({c[0] for c in self.diffusion_calls}, UNCONDITIONAL_TARGETS | extra)
        self.assertEqual(len(self.diffusion_calls), len(UNCONDITIONAL_TARGETS) + 2)
        for target, hook, _ in self.diffusion_calls:
            if target in extra:
                mask = object()
                kw = {"attn_mask": mask} if "Parallel" not in target else {"attention_mask": mask}
                self.assertIn(mask, hook(lambda *args: args, None, None, **kw))

    def test_flux2_fp8_fa_keeps_unsupported_inputs_on_original_path(self):
        import torch
        from hcu_sglang.multimodal_gen.flux2_fp8_fa import around_double, around_single

        x = torch.empty(1, 4608, 4096, dtype=torch.bfloat16, device="meta")
        freqs = torch.empty(4608, 64, dtype=torch.complex64, device="meta")
        original = lambda module, states, *args, **kwargs: states
        self.assertIs(around_single(original, None, x, complex_freqs=freqs), x)
        short = x[:, :1024]
        self.assertIs(around_single(original, None, short, complex_freqs=freqs), short)
        self.assertIs(around_double(original, None, short, x[:, :512], complex_freqs=freqs), short)

    def test_fp8_routes_join_the_owned_registry_unless_stock(self):
        for weight_scale, per_token, routes in (
            ('per_channel', 'auto', {FP8_WEIGHT_SCALE_ROUTE, FP8_PER_TOKEN_QUANT_ROUTE}),
            ('per_tensor', 'lightop', {FP8_WEIGHT_SCALE_ROUTE, FP8_PER_TOKEN_QUANT_ROUTE}),
            ('stock', 'auto', {FP8_PER_TOKEN_QUANT_ROUTE}),
            ('per_channel', 'stock', {FP8_WEIGHT_SCALE_ROUTE}),
            ('stock', 'stock', set()),
        ):
            with self.subTest(weight_scale=weight_scale, per_token=per_token):
                self.diffusion.HookRegistry._hooks.clear()
                self.diffusion_calls.clear()
                with fp8_routes(weight_scale, per_token):
                    multimodal_gen.register()
                targets = {call[0] for call in self.diffusion_calls}
                self.assertEqual(targets, UNCONDITIONAL_TARGETS | routes)
                self.assertEqual(self.srt_calls, [])
                self.assertTrue(all(callable(call[1]) for call in self.diffusion_calls))

    def test_h3_cache_hook_adds_video_request_fields(self):
        multimodal_gen.register()
        target = (
            "sglang.multimodal_gen.configs.sample.minimax_h3."
            "MiniMaxH3SamplingParams.video_request_extra_fields"
        )
        [(hook_type, hook, _)] = self.diffusion.HookRegistry._hooks[target]
        self.assertIs(hook_type, self.srt.HookType.AFTER)
        original = frozenset({"quality", "conditions"})
        self.assertEqual(
            hook(original, type),
            frozenset({"quality", "conditions", "enable_spectrum", "spectrum_params", "teacache_params"}),
        )

    def test_h3_qknorm_probe_is_scoped_to_gfx936_constructor(self):
        qknorm_rope.register_hooks(self.diffusion.HookRegistry)
        hooks = {target.rsplit(".", 1)[1]: hook for target, hook, _ in self.diffusion_calls}
        probe = hooks["can_use_fused_inplace_qknorm_rope"]
        attention_init = hooks["__init__"]

        def construct(attention):
            attention._use_fused_qknorm_rope = probe(lambda: True)

        with (
            patch.object(qknorm_rope, "is_hcu", return_value=True),
            patch.object(qknorm_rope.torch.cuda, "current_device", return_value=2),
            patch.object(qknorm_rope, "get_gcn_arch") as arch,
        ):
            for name, expected in (("gfx936:sramecc+", True), ("gfx938", False)):
                with self.subTest(arch=name):
                    arch.return_value = name
                    attention = SimpleNamespace()
                    attention_init(construct, attention)
                    self.assertIs(attention._use_fused_qknorm_rope, expected)
                    arch.assert_called_with(2)
                    self.assertFalse(probe(lambda: True))

            arch.return_value = "gfx936"
            attention = SimpleNamespace()
            attention_init(
                lambda obj: setattr(obj, "_use_fused_qknorm_rope", probe(lambda: False)),
                attention,
            )
            self.assertFalse(attention._use_fused_qknorm_rope)

            def failed_constructor(attention):
                construct(attention)
                raise ValueError("constructor failed")

            with self.assertRaisesRegex(ValueError, "constructor failed"):
                attention_init(failed_constructor, SimpleNamespace())
            self.assertFalse(probe(lambda: True))

        with patch.object(qknorm_rope, "is_hcu", return_value=False):
            attention = SimpleNamespace()
            attention_init(construct, attention)
            self.assertTrue(attention._use_fused_qknorm_rope)

    def test_existing_srt_registration_stays_in_the_srt_registry(self):
        minimax_h3.register_hooks()
        qknorm_rope.register_hooks()
        self.assertEqual(len(self.srt_calls), 23)
        self.assertLessEqual(
            {
                'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module.try_fused_scaled_residual_add_exact',
                'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae.AutoencoderKL.setup_forward',
                'sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor.VAEProcessor.convert_numpy_to_tensor',
                'sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising.MiniMaxH3DenoisingStage._run_full_loop',
            },
            {call[0] for call in self.srt_calls},
        )
        self.assertEqual(self.diffusion_calls, [])

    def test_registration_failure_is_not_hidden(self):
        def reject(*args):
            raise RuntimeError('diffusion registry rejected target')

        with patch.object(self.diffusion.HookRegistry, 'register', side_effect=reject):
            with self.assertRaisesRegex(RuntimeError, 'diffusion registry rejected target'):
                multimodal_gen.register()
        self.assertEqual(self.srt_calls, [])

    def test_two_entry_point_aliases_do_not_wrap_targets_twice(self):
        multimodal_gen.register()
        first = list(self.diffusion_calls)
        multimodal_gen.register()
        self.assertEqual(self.diffusion_calls, first)

    def test_oot_platform_does_not_register_rocm_only_backends(self):
        self.platforms.current_platform.is_rocm = lambda: False
        with fp8_routes():
            multimodal_gen.register()
        targets = {call[0] for call in self.diffusion_calls}
        self.assertNotIn(
            'sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform.get_attn_backend_cls_str',
            targets,
        )
        self.assertNotIn(
            'sglang.multimodal_gen.runtime.layers.attention.backends.aiter.AITerImpl.forward_varlen',
            targets,
        )
        self.assertIn(
            'sglang.multimodal_gen.runtime.layers.attention.turbo_layer.MinimalA2AAttnOp.forward',
            targets,
        )
        self.assertEqual(targets, UNCONDITIONAL_TARGETS - {
            'sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform.get_attn_backend_cls_str',
        })
        self.assertEqual(self.srt_calls, [])

    def test_registry_reset_allows_registration_again(self):
        with fp8_routes():
            multimodal_gen.register()
            self.diffusion.HookRegistry._hooks.clear()
            self.diffusion_calls.clear()
            multimodal_gen.register()
        self.assertEqual(len(self.diffusion_calls), len(UNCONDITIONAL_TARGETS))

    def test_foreign_hooks_on_the_same_target_are_preserved(self):
        target = 'sglang.multimodal_gen.runtime.models.dits.minimax_h3._apply_qk_norm'
        def foreign(original, *args):
            return original(*args)

        self.diffusion.HookRegistry.register(target, foreign, self.srt.HookType.AROUND)
        multimodal_gen.register()
        first = list(self.diffusion_calls)
        multimodal_gen.register()
        self.assertEqual(self.diffusion_calls, first)
        self.assertIs(self.diffusion.HookRegistry._hooks[target][0][1], foreign)
        self.assertEqual(len(self.diffusion.HookRegistry._hooks[target]), 2)


if __name__ == '__main__':
    unittest.main()
