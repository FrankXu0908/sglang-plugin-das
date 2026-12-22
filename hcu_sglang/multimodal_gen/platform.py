"""HCU Diffusion compatibility helpers.

Platform selection is owned by the HCU adapter entry point. This plugin must
not replace it with a forced RocmPlatform.
"""



def install_wan_fsdp_qkv_storage_guard() -> None:
    """Let Wan skip fused-QKV probing after FSDP owns parameter storage.

    Wan's generic post_load_weights probe assumes ordinary persistent
    parameter storage. FSDP may already have replaced a parameter with a flat,
    sharded, or released storage view at this point. The upstream probe should
    treat that state as not fuseable and keep loading. This guard belongs in
    the plugin until the generic storage check is upstreamed to SGLang.
    """
    from sglang.multimodal_gen.runtime.models.dits.wanvideo import (
        WanTransformerBlock,
    )

    original = WanTransformerBlock._fused_qkv
    if getattr(original, "_hcu_fsdp_storage_guard", False):
        return

    def guarded(self, device):
        try:
            return original(self, device)
        except RuntimeError as exc:
            if "invalid python storage" not in str(exc):
                raise
            return None

    guarded._hcu_fsdp_storage_guard = True
    WanTransformerBlock._fused_qkv = guarded
