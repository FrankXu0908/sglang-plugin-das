import os
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hcu_sglang.layers.attention import flashattention_backend as hooks
from hcu_sglang.layers.attention import flashattention_interface as interface
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend


@pytest.mark.parametrize("arch,gfx,dtype,version,mla,enabled", [
    ("MiniMaxM3SparseForConditionalGeneration", "gfx938", torch.float8_e4m3fn, 3, False, True),
    ("Qwen3ForCausalLM", "gfx938", torch.float8_e4m3fn, 3, False, False),
    ("MiniMaxM3SparseForCausalLM", "gfx936", torch.float8_e4m3fn, 3, False, False),
    ("MiniMaxM3SparseForCausalLM", "gfx938", torch.bfloat16, 3, False, False),
    ("MiniMaxM3SparseForCausalLM", "gfx938", torch.float8_e4m3fn, 4, False, False),
    ("MiniMaxM3SparseForCausalLM", "gfx938", torch.float8_e4m3fn, 3, True, False),
])
def test_scalar_scale_gate_is_scoped_to_m3_fp8_fa3(arch, gfx, dtype, version, mla, enabled):
    backend = SimpleNamespace(fa_impl_ver=version, kv_cache_dtype=dtype, use_mla=mla,
        _fa_kernels={3: (None, None)})
    runner = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch])))
    with patch.object(hooks, "is_hcu", return_value=True), \
            patch("hcu_sglang.utils.detection.get_gcn_arch", return_value=gfx):
        hooks.around_init(lambda b, m: None, backend, runner)
    assert backend._hcu_m3_fp8_varlen is enabled


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_scalar_scale_context_preserves_native_arguments_and_lse(enabled, return_lse):
    q = torch.zeros(3, 8, 128, dtype=torch.float8_e4m3fn)
    k = torch.zeros(2, 128, 1, 128, dtype=q.dtype)
    layer = SimpleNamespace(k_scale_float=0.25, v_scale_float=0.125)
    backend = SimpleNamespace(_hcu_m3_fp8_varlen=enabled, forward_metadata=None)
    stats = torch.zeros(8, 3)
    raw = torch.full((3, 8, 128), 8., dtype=torch.bfloat16)

    def native(**kwargs):
        return (raw, stats) if kwargs.get("return_softmax_lse") else raw

    def forward(instance, query, key, value, attn_layer, batch):
        return interface.flash_attn_with_kvcache(query, key, value,
            cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
            cache_seqlens=torch.tensor([193], dtype=torch.int32),
            page_table=torch.tensor([[1, 0]], dtype=torch.int32),
            max_seqlen_q=3, softmax_scale=0.5, return_softmax_lse=return_lse,
            k_descale=torch.full((1, 1), 0.25), v_descale=torch.full((1, 1), 0.125))

    out = torch.empty_like(raw)
    with patch.object(hooks, "is_hcu", return_value=True), \
            patch.object(interface, "_layout_enabled", return_value=False), \
            patch("flash_attn.flash_attn_varlen_func", side_effect=native) as call:
        result = hooks.around_forward_extend(forward, backend, q, k, k, layer, None)
        if return_lse:
            result, lse = result
            assert lse is stats
        out.copy_(result)
    torch.testing.assert_close(out, torch.full_like(out, 1. if enabled else 8.))
    kwargs = call.call_args.kwargs
    assert kwargs["q"] is q and kwargs["k"] is k and kwargs["v"] is k
    assert kwargs["softmax_scale"] == (0.125 if enabled else 0.5)
    if enabled:
        assert kwargs["q_descale"] is kwargs["k_descale"] is kwargs["v_descale"] is None
    assert interface._varlen_scalar_descales.get() is None


def test_scalar_scale_context_resets_after_failure():
    layer = SimpleNamespace(k_scale_float=0.25, v_scale_float=0.125)
    backend = SimpleNamespace(_hcu_m3_fp8_varlen=True, forward_metadata=None)

    def fail(*args):
        assert interface._varlen_scalar_descales.get() == (0.25, 0.125)
        raise ValueError("probe")

    with patch.object(hooks, "is_hcu", return_value=True), pytest.raises(ValueError, match="probe"):
        hooks.around_forward_extend(fail, backend, None, None, None, layer, None)
    assert interface._varlen_scalar_descales.get() is None


def test_missing_static_scales_fail_before_changing_context():
    backend = SimpleNamespace(_hcu_m3_fp8_varlen=True,
        forward_metadata=SimpleNamespace(max_seq_len_k=197))
    previous = interface._current_max_seq_len_k
    with patch.object(hooks, "is_hcu", return_value=True), pytest.raises(RuntimeError, match="calibrated static"):
        hooks.around_forward_extend(lambda *args: None, backend, None, None, None, SimpleNamespace(), None)
    assert interface._varlen_scalar_descales.get() is None
    assert interface._current_max_seq_len_k == previous


@pytest.mark.skipif(os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") != "1", reason="explicit GPU opt-in required")
@pytest.mark.parametrize("patterned", [False, True])
def test_m3_paged_fp8_attention_uses_calibrated_scalar_scales(patterned):
    torch.manual_seed(731)
    device = "cuda"
    nq, nk = 65, 193
    q = (torch.randn(nq, 8, 128, device=device) * 0.6).bfloat16()
    k = (torch.randn(3, 128, 1, 128, device=device) * 12).to(torch.float8_e4m3fn)
    v = (torch.randn(3, 128, 1, 128, device=device) * 24).to(torch.float8_e4m3fn)
    table = torch.tensor([[2, 1]], device=device, dtype=torch.int32)
    if patterned:
        q.fill_(1.)
        key = torch.full(k.shape, -1., device=device)
        value = torch.zeros(v.shape, device=device)
        key[2, :64] = 1.
        value[2, :64] = 64.
        k, v = key.to(k.dtype), value.to(v.dtype)
    cuq = torch.tensor([0, nq], device=device, dtype=torch.int32)
    used = torch.tensor([nk], device=device, dtype=torch.int32)
    layer = SimpleNamespace(head_dim=128, k_scale=torch.tensor([0.03125], device=device),
        v_scale=torch.tensor([0.015625], device=device), k_scale_float=0.03125, v_scale_float=0.015625)
    backend = SimpleNamespace(_hcu_m3_fp8_varlen=True, fa_impl_ver=3, use_mla=False,
        kv_cache_dtype_str="fp8_e4m3", kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_is_mxfp8=False, forward_metadata=None)
    alpha = math.log(2.) / (256 * layer.k_scale_float) if patterned else 128**-0.5

    def forward(instance, query, key, value, attn_layer, batch):
        query, _, _, ks, vs = FlashAttentionBackend.prepare_paged_mha_query(instance,
            query, None, None, attn_layer, logical_batch_size=1, kv_head_num=1, is_prefill=True, ver=3)
        return interface.flash_attn_with_kvcache(query, key, value,
            cu_seqlens_q=cuq, cache_seqlens=used, page_table=table,
            max_seqlen_q=nq, max_seqlen_k=nk, softmax_scale=alpha,
            causal=True, k_descale=ks, v_descale=vs)

    actual = hooks.around_forward_extend(forward, backend, q, k, v, layer, None)
    keys = k[table[0].long()].float().flatten(0, 1)[:nk].expand(-1, 8, -1) * layer.k_scale_float
    values = v[table[0].long()].float().flatten(0, 1)[:nk].expand(-1, 8, -1) * layer.v_scale_float
    logits = torch.einsum("qhd,khd->hqk", q.to(k.dtype).float(), keys) * alpha
    mask = torch.arange(nk, device=device)[None, :] > torch.arange(nq, device=device)[:, None] + nk - nq
    logits.masked_fill_(mask[None], -torch.inf)
    expected = torch.einsum("hqk,khd->qhd", logits.softmax(-1), values)
    relative_rms = (actual.float()-expected).square().mean().sqrt() / expected.square().mean().sqrt()
    from flash_attn import flash_attn_varlen_func

    native = flash_attn_varlen_func(q=q.to(k.dtype), k=k, v=v, cu_seqlens_q=cuq,
        seqused_k=used, block_table=table, max_seqlen_q=nq, max_seqlen_k=nk,
        softmax_scale=alpha * layer.k_scale_float, causal=True, layout="bshd", fa_version=2)
    native = native * layer.v_scale_float
    torch.testing.assert_close(actual, native, rtol=0, atol=0)
    print("M3_FP8_FP32_ORACLE", patterned, relative_rms.item())
    if patterned:
        assert relative_rms.item() < 0.02, relative_rms.item()
        torch.testing.assert_close(actual.float(), expected, atol=0.003, rtol=0.05)
