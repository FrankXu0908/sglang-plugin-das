from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_sglang.multimodal_gen import flux2_adaln, flux2_fusion_hooks
from hcu_sglang.utils.detection import get_gcn_arch


pytestmark = pytest.mark.skipif(
    not (torch.version.hip and get_gcn_arch(0).split(":", 1)[0] == "gfx936"),
    reason="requires gfx936",
)


def _tensor(shape, offset):
    elements = 1
    for dim in shape:
        elements *= dim
    return torch.randn(elements + offset, device="cuda", dtype=torch.bfloat16)[offset:].reshape(shape)


def _assert_bitexact(actual, expected):
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("rows", [16, 256, 512, 768, 1023, 1024, 1025, 1536, 4096, 4608])
@pytest.mark.parametrize("offset", [0, 4])
@torch.inference_mode()
def test_post_layernorm_modulate_bitexact(rows, offset):
    norm = torch.nn.LayerNorm(4096, eps=1e-6, elementwise_affine=False)
    for seed in (0, 1, 42, 1234):
        torch.manual_seed(seed)
        x = _tensor((1, rows, 4096), offset)
        if seed == 1234:
            x.mul_(0.125).add_(2)
        scale, shift = (_tensor((1, 1, 4096), offset) for _ in range(2))
        normalized = norm(x)
        actual = flux2_adaln.post_layernorm_modulate_gfx936(normalized, scale, shift)
        _assert_bitexact(actual, normalized * (1 + scale) + shift)


@torch.inference_mode()
def test_gfx936_dispatch_and_fallback(monkeypatch):
    from sglang.multimodal_gen.runtime.server_args import server_args

    monkeypatch.setattr(flux2_fusion_hooks, "_is_flux2_klein_9b", lambda: True)
    monkeypatch.setattr(server_args, "get_global_server_args", lambda: SimpleNamespace(num_gpus=1))
    flux2_fusion_hooks._gates.cache_clear()
    norm = torch.nn.LayerNorm(4096, eps=1e-6, elementwise_affine=False)
    original = Mock(side_effect=lambda norm, x, scale, shift: norm(x) * (1 + scale) + shift)
    native = Mock(wraps=flux2_adaln.post_layernorm_modulate_gfx936)
    monkeypatch.setattr(flux2_adaln, "post_layernorm_modulate_gfx936", native)

    try:
        x = _tensor((1, 512, 4096), 0)
        scale, shift = (_tensor((1, 1, 4096), 4) for _ in range(2))
        for _ in range(2):
            result = flux2_fusion_hooks.around_norm_modulate(original, norm, x, scale, shift)
            _assert_bitexact(result, norm(x) * (1 + scale) + shift)
            x.normal_()
        assert native.call_count == 2
        assert original.call_count == 1

        for small, row in ((x[:, :256], scale), (x, _tensor((1, 1, 4096), 1))):
            result = flux2_fusion_hooks.around_norm_modulate(original, norm, small, row, shift)
            _assert_bitexact(result, norm(small) * (1 + row) + shift)
        assert native.call_count == 2
        assert original.call_count == 3
    finally:
        flux2_fusion_hooks._gates.cache_clear()
