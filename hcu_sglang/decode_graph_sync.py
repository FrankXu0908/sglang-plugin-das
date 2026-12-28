from __future__ import annotations

from bisect import bisect_left
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MethodType

import torch
from sglang.srt.layers.moe.utils import (
    get_moe_a2a_backend,
    get_speculative_moe_a2a_backend,
)
from sglang.srt.managers.scheduler_components import dp_attn as dp
from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec

from hcu_sglang.deepep_graph import communication_signature
from hcu_sglang.utils.detection import is_hcu


@dataclass
class _Round:
    model: object
    batch: object
    group: object
    phases: dict = field(default_factory=dict)
    gathered: list = field(default_factory=list)


_round = ContextVar("decode_graph_round", default=None)


def after_init(result, self):
    if self.draft_worker is not None and _shared_deepep(get_parallel().num_dp_ranks):
        self.dp_attn_adapter.model_runner._hcu_spec_worker = self.draft_worker


def _shared_deepep(num_dp_ranks):
    return num_dp_ranks > 1 and (
        get_moe_a2a_backend().is_deepep()
        or get_speculative_moe_a2a_backend().is_deepep()
    )


def around_skip(original, num_dp_ranks):
    return original(num_dp_ranks) and not _shared_deepep(num_dp_ranks)


def around_prepare(original, local_batch, model_runner, *args, **kwargs):
    parallel = get_parallel()
    if not _shared_deepep(parallel.num_dp_ranks):
        return original(local_batch, model_runner, *args, **kwargs)
    step = _Round(model_runner, local_batch, parallel.tp_group.cpu_group)
    token = _round.set(step)
    try:
        batch = original(local_batch, model_runner, *args, **kwargs)
    finally:
        _round.reset(token)
    if batch is not None:
        scheduled = (
            batch.inner_idle_batch if batch.forward_mode.is_prebuilt() else batch
        )
        if scheduled is not None:
            scheduled._hcu_graph_sync = (step.group, step.phases, {})
    return batch


def _bucket(runner, size):
    sizes = runner.capture_bs
    index = bisect_left(sizes, size)
    if index == len(sizes) or size > runner.max_bs:
        return None
    if runner.disable_padding and sizes[index] != size:
        return None
    return sizes[index]


def _signature(runner, key, batch=None):
    backend = runner.backend
    if not backend.can_run(batch, key):
        return None
    records = getattr(backend, "_hcu_deepep_graphs", None)
    if records is None or key not in records:
        return None
    record = records[key]
    if record is None:
        return 0
    from hcu_sglang.layers.moe.deepep_current import DeepEPBuffer

    if record.buffer is not DeepEPBuffer._state().buffer:
        return None
    return record.signature


def _phases(step):
    model = step.model
    spec = model.spec_algorithm
    outer = getattr(model, "_hcu_spec_worker", None)
    width = model.decode_num_tokens_per_req()
    if step.batch is not None and step.batch.forward_mode.is_decode():
        spec_info = step.batch.spec_info
        if (
            spec_info is not None
            and spec_info.is_verify_input()
            and spec_info.num_tokens_per_req > 0
        ):
            width = spec_info.num_tokens_per_req
    yield "target", model.decode_cuda_graph_runner, width
    if outer is None or get_disagg().disaggregation_mode == "prefill":
        return
    if spec.is_dspark() and outer._draft_is_moe:
        draft = outer.draft_model_runner
        yield (
            "dspark",
            draft.decode_cuda_graph_runner,
            draft.decode_num_tokens_per_req(),
        )
        return
    if not (spec.is_eagle() or spec.is_standalone()):
        return
    worker = outer._draft_worker
    if worker is None:
        return
    if spec.is_frozen_kv_mtp():
        yield "frozen", worker.cuda_graph_runner, worker.topk
        return
    if worker.speculative_num_steps > 1 and not hasattr(
        worker, "draft_extend_attn_backend_list"
    ):
        yield "draft", worker.cuda_graph_runner, worker.topk
    if (
        worker.speculative_num_steps == 0
        and dp.envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
    ):
        return
    extend = worker.cuda_graph_runner_for_draft_extend
    width = worker.speculative_num_draft_tokens + getattr(
        worker, "draft_extend_num_front_tokens", 0
    )
    yield "multi" if hasattr(extend, "runners") else "extend", extend, width


def _static_signature(phase, runner, bs):
    if phase != "multi":
        return _signature(runner, runner._make_graph_key(bs))
    runners = runner.runners[:1] if runner.rotates_in_graph else runner.runners
    signatures = []
    for item in runners:
        if item is None or item.captured_req_width != runner.captured_req_width:
            return None
        signature = _signature(item, item._make_graph_key(bs))
        if signature is None:
            return None
        signatures.append(signature)
    return tuple(signatures) or None


def _dynamic(runner, phase):
    if phase in ("multi", "frozen"):
        return False
    if runner.attention_graph_variants is not None:
        return True
    if phase in ("target", "dspark"):
        return (
            runner.ragged_verify_mode
            or runner.is_encoder_decoder
            or runner.enable_two_batch_overlap
            or runner.record_nolora_graph
            or runner._verify_logits_processor is not None
            or runner.model_runner.spec_algorithm.is_ngram()
        )
    return phase == "draft" and (
        runner.eagle_worker.seed_dsa_topk_from_draft_extend
        or get_spec().speculative_use_rejection_sampling
    )


def _local_vote(step, info):
    votes = {"decode": [], "draft": []}
    batch = step.batch
    if (
        info.can_run_decode_cuda_graph
        and info.num_tokens
        and (batch.replace_embeds is not None or batch.beam_tail is not None)
    ):
        info.can_run_decode_cuda_graph = False
    if not info.can_run_decode_cuda_graph:
        info.can_run_draft_cuda_graph = False
        return
    for phase, runner, width in _phases(step):
        column = "draft" if phase == "draft" else "decode"
        if not hasattr(runner, "capture_bs"):
            eager = runner is not None or phase == "extend"
            votes[column].append((phase, width, "eager" if eager else None))
            continue
        valid = bool(runner.capture_bs) and width == runner.captured_req_width
        dynamic = valid and _dynamic(runner, phase)
        if phase not in ("multi", "frozen"):
            step.phases[runner] = (phase, dynamic)
        signature = None
        if valid:
            gathered = runner.require_mlp_tp_gather
            if dynamic:
                if (
                    gathered
                    or _bucket(runner, info.num_tokens) is not None
                    or getattr(runner, "ragged_verify_mode", False)
                ):
                    signature = ("dynamic", gathered)
            elif gathered:
                table = {
                    bs: _static_signature(phase, runner, bs) for bs in runner.capture_bs
                }
                step.gathered.append((column, runner, table))
                signature = (runner.disable_padding, runner.max_bs, table)
            else:
                bs = _bucket(runner, info.num_tokens)
                if bs is not None:
                    signature = _static_signature(phase, runner, bs)
        votes[column].append((phase, width, signature))

    for column, phases in votes.items():
        flag = f"can_run_{column}_cuda_graph"
        if getattr(info, flag):
            valid = all(sig is not None for _, _, sig in phases)
            setattr(
                info, flag, max(2, communication_signature(phases)) if valid else 0
            )


def around_gather(original, self, *args, **kwargs):
    step = _round.get()
    if step is None:
        return original(self, *args, **kwargs)
    _local_vote(step, self)
    result = original(self, *args, **kwargs)
    if (
        self.can_run_prefill_cuda_graph
        and 0 in self.global_num_tokens
        and dp.envs.SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER.get()
        and dp.check_cuda_graph_backend(dp.Phase.PREFILL, dp.Backend.FULL)
    ):
        self.can_run_prefill_cuda_graph = False
    representatives = self.tp0_info_cpu
    width = representatives.size(1)
    ranks = self.num_dp_ranks * self.tp_size * self.cp_size
    if representatives.stride() != (self.tp_size * self.cp_size * width, 1):
        raise RuntimeError("Expected the complete scheduler gather backing the DP rows")
    rows = representatives.as_strided((ranks, width), (width, 1))
    for column, flag in (
        (2, "can_run_decode_cuda_graph"),
        (8, "can_run_draft_cuda_graph"),
    ):
        values = set(rows[:, column].tolist())
        values.discard(1)
        allowed = len(values) == 1 and 0 not in values
        setattr(self, flag, allowed)
        rows[:, column].ne_(0)
    for column, runner, table in step.gathered:
        bs = _bucket(runner, max(self.global_num_tokens))
        if table.get(bs) is None:
            setattr(self, f"can_run_{column}_cuda_graph", False)
    return result


def after_metadata(result, self, batch, *args, **kwargs):
    self._hcu_graph_sync = getattr(batch, "_hcu_graph_sync", None)


def after_dspark_metadata(result, self, forward_batch, batch):
    if self._dp_moe_sync:
        forward_batch._hcu_graph_sync = getattr(batch, "_hcu_graph_sync", None)


def _replay_key(runner, phase, batch):
    if phase in ("target", "dspark") and runner.ragged_verify_mode:
        layout = batch.ragged_verify_layout
        if layout is None:
            return None
        size = layout.graph_num_tokens
        bs = runner._ragged_capture_slots(size)
    else:
        raw = batch.seq_lens.numel() if phase == "extend" else batch.batch_size
        if runner.require_mlp_tp_gather:
            raw = max(batch.original_global_num_tokens_cpu)
        bs = size = _bucket(runner, raw)
        if bs is None:
            return None
    attention = runner._resolve_attention_variant(batch, bs)
    if phase in ("target", "dspark"):
        padded = runner._replay_pads_rows(
            raw_bs=batch.batch_size, bs=bs, is_ragged=runner.ragged_verify_mode
        )
        return runner._with_logits_variant(
            runner._make_graph_key(
                size, runner._resolve_lora_variant(batch), attention
            ),
            runner._resolve_logits_variant(batch, padded=padded),
        )
    if phase == "draft":
        if (
            runner.eagle_worker.seed_dsa_topk_from_draft_extend
            and not batch.forward_mode.is_idle()
            and batch.spec_info.dsa_topk_indices is None
        ):
            return None
        return runner._make_graph_key(bs, runner._sampling_variant(batch), attention)
    return runner._make_graph_key(bs, attention_variant=attention)


def after_resolve(backend, cuda_graph_runner):
    if not _shared_deepep(get_parallel().num_dp_ranks):
        return
    if not hasattr(cuda_graph_runner, "_hcu_local_can_run_graph"):
        cuda_graph_runner._hcu_local_can_run_graph = cuda_graph_runner.can_run_graph
        cuda_graph_runner.can_run_graph = MethodType(can_run_graph, cuda_graph_runner)


def can_run_graph(self, forward_batch):
    sync = getattr(forward_batch, "_hcu_graph_sync", None)
    if sync is None:
        return self._hcu_local_can_run_graph(forward_batch)
    group, phases, decisions = sync
    if not forward_batch.can_run_decode_cuda_graph:
        return False
    if self not in phases:
        return self._hcu_local_can_run_graph(forward_batch)
    phase, dynamic = phases[self]
    if phase == "draft" and not forward_batch.can_run_dp_draft_cuda_graph:
        return False
    if phase not in decisions:
        allowed = self._hcu_local_can_run_graph(forward_batch)
        if not dynamic:
            decisions[phase] = allowed
            return allowed
        signature = None
        if allowed:
            key = _replay_key(self, phase, forward_batch)
            if key is not None:
                signature = _signature(self, key, forward_batch)
                if signature is not None and self.require_mlp_tp_gather:
                    signature = communication_signature((key.size, signature))
        local = torch.tensor(
            [-1 if signature is None else signature], dtype=torch.int64, device="cpu"
        )
        rows = local.new_empty(group.size())
        dp.exchange_sync_rows(rows, local, group)
        decisions[phase] = signature is not None and bool((rows == signature).all())
    return decisions[phase]


def register_hooks():
    if not is_hcu() or not hasattr(dp, "DPShutdownVote"):
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.init_dp_attn_adapter",
        after_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler_components.dp_attn.prepare_mlp_sync_batch_raw",
        around_prepare,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler_components.dp_attn.should_skip_scheduler_all_gather",
        around_skip,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler_components.dp_attn.MLPSyncBatchInfo.all_gather",
        around_gather,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_mlp_sync_metadata",
        after_metadata,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner_backend.utils.resolve_decode_backend",
        after_resolve,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.speculative.dspark_components.dspark_draft.DraftBlockProposer._fill_dp_moe_sync_metadata",
        after_dspark_metadata,
        HookType.AFTER,
    )
