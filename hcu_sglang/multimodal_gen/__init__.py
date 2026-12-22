"""HCU adaptations for SGLang multimodal generation."""


# anchor-baseline(②): main@5792cf6e loads diffusion hooks from a separate process-local registry.
def register() -> None:
    from hcu_sglang.compat.aiter import bootstrap_aiter_compat

    bootstrap_aiter_compat()
    from hcu_sglang.multimodal_gen.platform import install_wan_fsdp_qkv_storage_guard

    # Install before worker model construction. FSDP may replace Wan parameter
    # storage before post_load_weights() probes the zero-copy QKV view.
    install_wan_fsdp_qkv_storage_guard()
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry

    rocm_targets = {
        "sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform.get_attn_backend_cls_str",
    }

    class DiffusionRegistry:
        @staticmethod
        def register(target, hook, hook_type):
            if target in rocm_targets and not current_platform.is_rocm():
                return
            existing = HookRegistry._hooks.get(target, ())
            if any(item[0] == hook_type and item[1] is hook for item in existing):
                return
            HookRegistry.register(target, hook, hook_type)

    from importlib import import_module

    for name in (
        "wan_sla", "loader.integration", "config_compat",
        "profiling", "attention", "minimax_h3", "qknorm_rope", "runtime.layers.quantization.fp8",
        "runtime.layers.attention.local_attention", "flux2_fusion_hooks", "flux2_vae_fusion_hooks",
    ):
        import_module(f"hcu_sglang.multimodal_gen.{name}").register_hooks(
            DiffusionRegistry
        )


def register_legacy():
    # Hosts without the diffusion plugins module (older trees) still get
    # every module registered against the process-global SRT registry.
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec("sglang.multimodal_gen.runtime.platforms.plugins") is None:
        for name in (
            "wan_sla", "loader.integration", "config_compat",
            "profiling", "attention", "minimax_h3", "qknorm_rope",
        ):
            import_module(f"hcu_sglang.multimodal_gen.{name}").register_hooks(None)
