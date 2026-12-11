"""HCU adaptations for SGLang multimodal generation."""


from importlib import import_module
from importlib.util import find_spec


def _register(registry=None):
    for name in (
        "wan_sla", "loader.integration", "loader.flux2_weights", "platform", "config_compat",
        "profiling", "attention", "minimax_h3", "qknorm_rope", "runtime.layers.quantization.fp8",
        "runtime.layers.attention.local_attention",
    ):
        import_module(f"hcu_sglang.multimodal_gen.{name}").register_hooks(registry)


def register():
    from sglang.multimodal_gen.runtime.platforms import current_platform
    from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry

    rocm_targets = {
        "sglang.multimodal_gen.runtime.platforms.rocm.RocmPlatform.get_attn_backend_cls_str",
        "sglang.multimodal_gen.runtime.layers.attention.backends.aiter.AITerImpl.forward_varlen",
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

    _register(DiffusionRegistry)


def register_legacy():
    if find_spec("sglang.multimodal_gen.runtime.platforms.plugins") is None:
        _register()
