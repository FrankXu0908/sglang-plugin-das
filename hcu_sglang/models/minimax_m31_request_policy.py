import os
import re


_POLICY_ENV = "HCU_PLUGIN_MINIMAX_M31_REQUEST_POLICY"
_SUPPORTED_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _policy_setting():
    setting = os.getenv(_POLICY_ENV, "auto")
    if setting not in ("auto", "0", "1"):
        raise ValueError(f"{_POLICY_ENV} must be auto, 0 or 1, got {setting!r}")
    return setting


def _enabled(serving):
    setting = _policy_setting()
    if setting == "0":
        return False
    manager = getattr(serving, "tokenizer_manager", None)
    config = getattr(manager, "model_config", None)
    if getattr(getattr(config, "hf_config", None), "model_type", None) != "minimax_m3_vl":
        return False
    if setting == "1":
        return True
    model_path = getattr(config, "model_path", "")
    name = os.path.basename(os.path.normpath(str(model_path))).lower()
    return re.fullmatch(r"minimax[-_]m3[._-]1[-_]flash(?:[-_].*)?", name) is not None


def _thinking_error(thinking, effort, template_kwargs):
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        return "MiniMax-M3.1-Flash requires adaptive thinking; thinking.type=disabled is not supported."
    if template_kwargs.get("thinking_mode") == "disabled":
        return "MiniMax-M3.1-Flash does not support thinking_mode=disabled."
    if template_kwargs.get("enable_thinking") is False or template_kwargs.get("thinking") is False:
        return "MiniMax-M3.1-Flash does not support disabling thinking through template aliases."
    if effort in ("none", "minimal"):
        return "MiniMax-M3.1-Flash does not support reasoning_effort aliases that disable thinking."
    if effort is not None and effort not in _SUPPORTED_EFFORTS:
        return (
            "MiniMax-M3.1-Flash reasoning_effort must be one of "
            f"{', '.join(_SUPPORTED_EFFORTS)}, got {effort!r}."
        )
    return None


def _validate_request(original, serving, request):
    result = original(serving, request)
    if result is not None or not _enabled(serving):
        return result
    thinking = getattr(request, "thinking", None)
    template_kwargs = dict(getattr(request, "chat_template_kwargs", None) or {})
    nested_effort = template_kwargs.pop("reasoning_effort", None)
    effort = getattr(request, "reasoning_effort", None)
    if effort is None:
        effort = nested_effort
    error = _thinking_error(thinking, effort, template_kwargs)
    if error is not None:
        return error
    if isinstance(thinking, dict):
        template_kwargs.setdefault("thinking_mode", thinking.get("type"))
    for name, value in (getattr(serving, "default_chat_template_kwargs", None) or {}).items():
        template_kwargs.setdefault(name, value)
    if effort not in _SUPPORTED_EFFORTS:
        effort = template_kwargs.get("reasoning_effort")
    return _thinking_error(None, effort, template_kwargs)


def register_hooks():
    if _policy_setting() == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.entrypoints.openai.serving_chat.OpenAIServingChat._validate_request",
        _validate_request,
        HookType.AROUND,
    )
    from hcu_sglang.models import minimax_m31_validation_errors

    minimax_m31_validation_errors.register_hooks()
