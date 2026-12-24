from hcu_sglang.utils.detection import is_hcu


def before_nextn_init(*args, **kwargs):
    from sglang.srt.models import deepseek_v4_nextn
    from hcu_sglang.models.deepseek.current_v4.execution.core import (
        DeepseekV4PlatformDecoderLayer,
    )

    if deepseek_v4_nextn.DeepseekV4DecoderLayer is DeepseekV4PlatformDecoderLayer:
        deepseek_v4_nextn._is_cuda = False


def register_hooks():
    if not is_hcu():
        return 0
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.models.deepseek.current_v4.execution import core, mhc

    HookRegistry.register("sglang.srt.models.deepseek_v4.DeepseekV4DecoderLayer", core.DeepseekV4PlatformDecoderLayer, HookType.REPLACE)
    HookRegistry.register(
        "sglang.srt.models.deepseek_v4_nextn.DeepseekV4ModelNextN.__init__",
        before_nextn_init,
        HookType.BEFORE,
    )
    for name in ("_mix_stats_impl", "post"):
        HookRegistry.register("sglang.srt.models.deepseek_v4_mhc." + name, getattr(mhc, name), HookType.REPLACE)
    return 4
