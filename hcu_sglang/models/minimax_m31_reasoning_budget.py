import os
import re


_POLICY_ENV = "HCU_PLUGIN_MINIMAX_M31_REASONING_BUDGET"
_TARGET = "sglang.srt.managers.scheduler_components.batch_result_processor.SchedulerBatchResultProcessor._maybe_update_reasoning_tokens"
_FINISH_TARGET = "sglang.srt.managers.schedule_batch.Req.update_finish_state"
_CHECKPOINT = "_hcu_minimax_reasoning_checkpoint"
_STATE_FIELDS = ("reasoning_tokens", "_is_reasoning_over", "_think_end_matcher",
                 "_think_end_match_len", "_think_start_match_len")


def _setting():
    setting = os.getenv(_POLICY_ENV, "auto")
    if setting not in ("auto", "0", "1"):
        raise ValueError(f"{_POLICY_ENV} must be auto, 0 or 1, got {setting!r}")
    return setting


def _enabled(processor):
    setting = _setting()
    if setting == "0":
        return False
    config = processor.model_config
    if getattr(getattr(config, "hf_config", None), "model_type", None) != "minimax_m3_vl":
        return False
    if setting == "1":
        return True
    name = os.path.basename(os.path.normpath(str(getattr(config, "model_path", "")))).lower()
    return re.fullmatch(r"minimax[-_]m3[._-]1[-_]flash(?:[-_].*)?", name) is not None


def _update_reasoning_tokens(original, processor, req, next_token_id):
    if not _enabled(processor):
        return original(processor, req, next_token_id)
    budget = req.sampling_params.max_new_tokens
    tokens = next_token_id if isinstance(next_token_id, list) else [next_token_id]
    previous_length = len(req.output_ids) - len(tokens)
    if previous_length < 0 or (tokens and list(req.output_ids[-len(tokens):]) != tokens):
        raise RuntimeError("MiniMax reasoning budget hook requires an already-appended accepted token suffix")
    if hasattr(req, _CHECKPOINT):
        raise RuntimeError("MiniMax reasoning checkpoint must be consumed by update_finish_state")
    state = {field: getattr(req, field) for field in _STATE_FIELDS} if len(tokens) > 1 else None
    retained = len(tokens) if budget is None else max(0, min(len(tokens), budget - previous_length))
    accepted = next_token_id if retained == len(tokens) else tokens[:retained]
    result = original(processor, req, accepted)
    if state is not None:
        setattr(req, _CHECKPOINT, (original, processor, previous_length, retained, len(req.output_ids), state))
    return result


def _finish_reasoning_tokens(original, req, *args, **kwargs):
    checkpoint = getattr(req, _CHECKPOINT, None)
    if checkpoint is None:
        return original(req, *args, **kwargs)
    delattr(req, _CHECKPOINT)
    result = original(req, *args, **kwargs)
    updater, processor, previous_length, retained, accepted_length, state = checkpoint
    if len(req.output_ids) != accepted_length:
        raise RuntimeError("MiniMax finish hook requires unchanged accepted output length")
    finished_length = req.finished_len
    if finished_length is None or finished_length >= previous_length + retained:
        return result
    if finished_length < previous_length:
        raise RuntimeError("MiniMax finish boundary precedes the current accepted suffix")
    for field, value in state.items():
        setattr(req, field, value)
    committed = list(req.output_ids[previous_length:finished_length])
    if committed:
        updater(processor, req, committed)
    return result


def register_hooks():
    if _setting() == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, _update_reasoning_tokens, HookType.AROUND)
    HookRegistry.register(_FINISH_TARGET, _finish_reasoning_tokens, HookType.AROUND)
