from __future__ import annotations

from contextlib import contextmanager
import threading


_PATCH_LOCK = threading.Lock()
_PATCH_DEPTH = 0
_ORIGINAL_ALL_REDUCE = None


class _ReplicaCpuGroup:
    def __init__(self, tp, cp):
        self.tp = tp
        self.cp = cp


class _AttentionReplica:
    def __init__(self, tp, cp):
        self.tp = tp
        self.cp = cp
        self.cpu_group = _ReplicaCpuGroup(tp.cpu_group, cp.cpu_group)

    def all_gather_object(self, value):
        row = self.tp.all_gather_object(value)
        return [item for items in self.cp.all_gather_object(row) for item in items]


@contextmanager
def _replica_all_reduce_context():
    import torch.distributed as dist

    global _PATCH_DEPTH, _ORIGINAL_ALL_REDUCE
    with _PATCH_LOCK:
        if _PATCH_DEPTH == 0:
            orig = dist.all_reduce
            _ORIGINAL_ALL_REDUCE = orig

            def _dispatch_all_reduce(tensor, *args, **kwargs):
                group = kwargs.get("group")
                if group is None and len(args) >= 2:
                    group = args[1]
                if isinstance(group, _ReplicaCpuGroup):
                    if "group" in kwargs:
                        orig(tensor, *args, **{**kwargs, "group": group.tp})
                        return orig(tensor, *args, **{**kwargs, "group": group.cp})
                    orig(tensor, args[0], group.tp, *args[2:], **kwargs)
                    return orig(tensor, args[0], group.cp, *args[2:], **kwargs)
                return orig(tensor, *args, **kwargs)

            dist.all_reduce = _dispatch_all_reduce
        _PATCH_DEPTH += 1
    try:
        yield
    finally:
        with _PATCH_LOCK:
            _PATCH_DEPTH -= 1
            if _PATCH_DEPTH == 0:
                dist.all_reduce = _ORIGINAL_ALL_REDUCE
                _ORIGINAL_ALL_REDUCE = None


def after_init(result, receiver, *args, **kwargs):
    if receiver.scheduler is None or receiver.encoder_transfer_backend not in (
        "mooncake",
        "zmq_to_scheduler",
    ):
        return result

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_dp_size == 1:
        return result
    receiver.tp_size = parallel.attn_tp_size * parallel.attn_cp_size
    if parallel.attn_cp_size == 1:
        receiver.tp_group = parallel.attn_tp_group
    elif parallel.attn_tp_size == 1:
        receiver.tp_group = parallel.attn_cp_group
    else:
        receiver.tp_group = _AttentionReplica(
            parallel.attn_tp_group, parallel.attn_cp_group
        )
    return result


def around_process(original, receiver, *args, **kwargs):
    if isinstance(receiver.tp_group, _AttentionReplica):
        with _replica_all_reduce_context():
            return original(receiver, *args, **kwargs)
    return original(receiver, *args, **kwargs)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    target = "sglang.srt.disaggregation.encoder.receiver.MMReceiverBase"
    HookRegistry.register(f"{target}.__init__", after_init, HookType.AFTER)
    HookRegistry.register(
        f"{target}._process_waiting_requests", around_process, HookType.AROUND
    )
