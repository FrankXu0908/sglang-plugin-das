# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from hcu_sglang.kernels import hc_parts_project as kernel
from hcu_sglang.models.deepseek.current_v4.execution import mhc

M, K = 4096, 256


def _weights(k=K, mix=24):
    return [torch.zeros((mix, k), dtype=torch.bfloat16) for _ in range(3)]


def _hc(parts=None):
    cfg = SimpleNamespace(cp_prefill=False, mult=4, sinkhorn_iters=20, rms_eps=1e-6, eps=1e-8)
    return SimpleNamespace(
        cfg=cfg,
        tf32_parts=parts if parts is not None else _weights(),
        bf16_parts=_weights(),
        scale=torch.ones(3),
        base=torch.zeros(24),
        fn=torch.zeros((24, K), dtype=torch.bfloat16),
    )


def test_supports_matches_the_live_prefill_shape():
    x = torch.zeros(M, K, dtype=torch.bfloat16)
    assert kernel.supports_hc_parts_project(x, _weights(), 4)

    assert not kernel.supports_hc_parts_project(x, _weights(), 2)
    assert not kernel.supports_hc_parts_project(x[:4095], _weights(), 4)
    assert not kernel.supports_hc_parts_project(
        torch.zeros(M, K + 1, dtype=torch.bfloat16).narrow(1, 0, K - 64), _weights(), 4
    )
    assert not kernel.supports_hc_parts_project(x.float(), _weights(), 4)
    assert not kernel.supports_hc_parts_project(x.T, _weights(), 4)
    assert not kernel.supports_hc_parts_project(x, _weights()[:2], 4)
    assert not kernel.supports_hc_parts_project(x, _weights(mix=25), 4)
    assert not kernel.supports_hc_parts_project(x, None, 4)


def test_prefill_takes_whole_k_projection_and_keeps_a_fallback():
    x = torch.zeros(M, K, 2, dtype=torch.bfloat16)
    triplet = (torch.ones(M, 4), torch.ones(M, 4), torch.ones(M, 4, 4))
    sliced = (torch.zeros(M, 4), torch.zeros(M, 4), torch.zeros(M, 4, 4))
    lightop = SimpleNamespace(
        hc_mix_stats_sinkhorn_bf16x3=lambda *a, **kw: sliced,
        hc_mix_stats_sinkhorn_deepgemm=lambda *a, **kw: sliced,
    )

    def run(supported, parts=None):
        with patch.object(mhc, "_use_hcu_hc_mix_stats", True), patch.object(
            mhc, "_use_hc_parts_project", True
        ), patch.object(
            mhc.envs.SGLANG_DSV4_HC_BF16X3_MIN_ROWS, "get", return_value=1
        ), patch(
            "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
            return_value=False,
        ), patch.dict(sys.modules, {"lightop": lightop}), patch.object(
            kernel, "supports_hc_parts_project", return_value=supported
        ), patch.object(
            kernel, "hc_parts_project", return_value=triplet
        ) as fast:
            return mhc._mix_stats_impl(_hc(parts), x), fast

    got, fast = run(True)
    assert got is triplet and fast.call_args.args[1:3][0] is not None
    assert fast.call_args.args[4:] == (20, 1e-6, 1e-8)

    got, fast = run(False)
    assert got is sliced and not fast.called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an HCU device")
def test_matches_the_sliced_reference_on_device():
    from lightop import hc_mix_stats_sinkhorn_bf16x3

    torch.manual_seed(0)
    x = torch.randn(M, 20480, device="cuda", dtype=torch.bfloat16)
    parts = [torch.zeros(24, 20480, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    for w in parts:
        w.normal_(0.0, 0.02)
    scale = torch.randn(3, device="cuda") * 0.1
    base = torch.randn(24, device="cuda") * 0.1
    args = (20, 1e-6, 1e-8)

    want = hc_mix_stats_sinkhorn_bf16x3(x, parts, scale, base, *args)
    got = kernel.hc_parts_project(x, parts, scale, base, *args)

    for a, b in zip(got, want):
        denom = b.abs().max().clamp_min(1e-6)
        assert ((a - b).abs().max() / denom).item() < 1e-2
