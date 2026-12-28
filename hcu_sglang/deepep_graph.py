# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""DeepEP capture/replay adapter — records the dispatch mode used during
capture and re-applies it during replay so DeepEP all-to-all has
consistent expert routing across the captured graph.
"""

from __future__ import annotations

from hashlib import blake2b
from typing import NamedTuple

import torch.distributed as dist
from sglang.srt.model_executor.runner_utils import deepep_adapter as A

from hcu_sglang.utils.detection import is_hcu


class DeepEPCudaGraphRunnerAdapter(A.DeepEPCudaGraphRunnerAdapter):
    _backend_managed = False

    def capture(self, is_extend_in_batch: bool) -> None:
        if not self._backend_managed:
            super().capture(is_extend_in_batch)

    def replay(self) -> None:
        if not self._backend_managed:
            super().replay()


def after_resolve(backend, cuda_graph_runner):
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend,
    )
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    cuda_graph_runner.deepep_adapter._backend_managed = isinstance(
        backend, (FullCudaGraphBackend, BreakableCudaGraphBackend)
    )


class GraphCommunication(NamedTuple):
    buffer: object
    mode: object
    layout: tuple | None
    signature: int
    final_state: tuple | None


def communication_signature(values):
    digest = blake2b(repr(values).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def around_capture(original, self, shape_key, forward_fn, *args, **kwargs):
    if not is_hcu():
        return original(self, shape_key, forward_fn, *args, **kwargs)
    from hcu_sglang.layers.moe.deepep_current import DeepEPBuffer

    if not hasattr(self, "_hcu_deepep_graphs"):
        self._hcu_deepep_graphs = {}
    self._hcu_deepep_graphs.pop(shape_key, None)
    events = []

    def run():
        events.clear()
        token = DeepEPBuffer.capture_events.set(events)
        try:
            return forward_fn()
        finally:
            DeepEPBuffer.capture_events.reset(token)

    result = original(self, shape_key, run, *args, **kwargs)
    record = None
    if events:
        first_op, mode, layout, _ = events[0]
        if first_op == "clean":
            mode = None
        final_state = events[-1][1:3]
        state = DeepEPBuffer._state()
        ranks = dist.get_process_group_ranks(state.group)
        record = GraphCommunication(
            state.buffer,
            mode,
            layout,
            communication_signature((ranks, events)),
            final_state if final_state != (mode, layout) else None,
        )
    self._hcu_deepep_graphs[shape_key] = record
    return result


def around_replay(original, self, shape_key, *args, **kwargs):
    record = self._hcu_deepep_graphs[shape_key] if is_hcu() else None
    if record is None:
        return original(self, shape_key, *args, **kwargs)
    from hcu_sglang.layers.moe.deepep_current import DeepEPBuffer

    if DeepEPBuffer._state().buffer is not record.buffer:
        raise RuntimeError("DeepEP buffer changed since graph capture")
    if record.mode is not None:
        DeepEPBuffer.transition_dispatch_state(record.mode, record.layout)
    result = original(self, shape_key, *args, **kwargs)
    if record.final_state is not None:
        DeepEPBuffer.transition_dispatch_state(*record.final_state, captured_clean=True)
    return result


def after_cleanup(result, self):
    if hasattr(self, "_hcu_deepep_graphs"):
        self._hcu_deepep_graphs.clear()


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.model_executor.runner_utils.deepep_adapter.DeepEPCudaGraphRunnerAdapter",
        DeepEPCudaGraphRunnerAdapter,
        HookType.REPLACE,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner_backend.utils.resolve_decode_backend",
        after_resolve,
        HookType.AFTER,
    )
    for backend in (
        "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.FullCudaGraphBackend",
        "sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend.BreakableCudaGraphBackend",
    ):
        HookRegistry.register(f"{backend}.capture_one", around_capture, HookType.AROUND)
        HookRegistry.register(f"{backend}.replay", around_replay, HookType.AROUND)
        HookRegistry.register(f"{backend}.cleanup", after_cleanup, HookType.AFTER)
