from functools import partial
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_sglang.layers import engram as hooks
from sglang.srt.layers import engram


def config():
    return NS(
        model_type="deepseek_v41",
        hidden_size=16,
        hc_mult=2,
        rms_norm_eps=1e-6,
        quantization_config=dict(
            engram_embed_quant="int4",
            engram_embed_block_size=32,
            engram_embed_scale_dtype="bf16",
        ),
    )


def test_int4_selection(monkeypatch):
    cfg = config()
    native = engram.Engram
    monkeypatch.setattr(hooks, "is_hcu", lambda: False)
    assert hooks.select_engram(cfg, native) is native
    monkeypatch.setattr(hooks, "is_hcu", lambda: True)
    for kind in ("fp8", "mxfp4", "unknown"):
        cfg.quantization_config["engram_embed_quant"] = kind
        assert hooks.select_engram(cfg, native) is native
    for key, value in (("engram_embed_block_size", 64), ("engram_embed_scale_dtype", "fp16")):
        cfg = config()
        cfg.quantization_config[key] = value
        with pytest.raises(ValueError, match="block_size"):
            hooks.select_engram(cfg, native)


def build(monkeypatch, rank):
    cfg = config()
    layout = NS(
        layer_ids=(1,), num_embeddings=(5,), head_dim=256,
        column_bounds=lambda i: (0, 2, 5), n_heads=2, max_ngram_size=2,
    )
    mesh = NS(tp_rank=rank, tp_size=2, tp_group=None)
    cpu = engram.EngramConfig(placement="cpu", lookup="all_reduce")
    monkeypatch.setattr(engram, "get_parallel", lambda: mesh)
    monkeypatch.setattr(engram, "resolve_engram_config", lambda _: cpu)
    monkeypatch.setattr(engram, "ReplicatedLinear", lambda *args, **kw: torch.nn.Identity())
    cls = hooks.select_engram(cfg, engram.Engram)
    layer = cls(cfg, 1, layout, prefix="engram")
    assert isinstance(layer, engram.Engram)
    assert set(dict(layer.embed.named_parameters())) == {"weight_packed", "weight_scale", "weight_shape"}
    return layer.embed


def load(table, name, value):
    param = getattr(table, name)
    param.weight_loader(param, value)


def test_int4_shard_load(monkeypatch):
    def host(replication, size, name, group):
        return NS(replication=replication, bytes=torch.empty(size, dtype=torch.uint8),
                  device_ptr=4096, finish_load=lambda label: None)

    monkeypatch.setattr(hooks, "is_hcu", lambda: True)
    monkeypatch.setattr(engram, "_HostTable", host)
    table = build(monkeypatch, 1)
    assert (table.row_start, table.rows) == (2, 3)
    assert table._table_ptrs() == (4096, 4096 + 3 * 128)
    with pytest.raises(ValueError, match="shape"):
        load(table, "weight_shape", torch.tensor([3, 256]))
    with pytest.raises(ValueError, match="weight_scale"):
        load(table, "weight_scale", torch.ones(5, 8))
    packed = torch.arange(5 * 32, dtype=torch.int32).view(5, 32)
    scales = torch.arange(5 * 8, dtype=torch.bfloat16).view(5, 8)
    load(table, "weight_packed", packed)
    with pytest.raises(ValueError, match="duplicate"):
        load(table, "weight_packed", packed)
    with pytest.raises(RuntimeError, match="Incomplete"):
        table.finish_load("test")
    load(table, "weight_scale", scales)
    load(table, "weight_shape", torch.tensor([5, 256]))
    table.finish_load("test")
    assert torch.equal(table.weight_packed, packed[2:])
    assert torch.equal(table.weight_scale, scales[2:])


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_int4_owned_rows(monkeypatch, dtype):
    if not torch.cuda.is_available() or not hooks.is_hcu():
        pytest.skip("requires HCU")
    monkeypatch.setattr(engram, "drop_checkpoint_page_cache", lambda: (0, 0))
    monkeypatch.setattr(
        engram, "_registered_device_ptr",
        partial(hooks.around_registered_device_ptr, engram._registered_device_ptr),
    )
    q = torch.arange(5 * 256).view(5, 256) % 16
    packed = (q.view(5, 32, 8) << (torch.arange(8) * 4)).sum(-1).int()
    scales = torch.arange(1, 41, dtype=torch.bfloat16).view(5, 8)
    reference = ((q - 8) * scales.repeat_interleave(32, dim=1)).bfloat16()
    ids = torch.tensor([[4, 0, 2], [2, 3, 1]], dtype=dtype)
    result = torch.zeros(2, 3, 256, dtype=torch.bfloat16)
    for rank in (0, 1):
        table = build(monkeypatch, rank)
        load(table, "weight_scale", scales)
        load(table, "weight_shape", torch.tensor([5, 256]))
        load(table, "weight_packed", packed)
        table.finish_load("test")
        actual = table._owned_rows(ids.cuda()).cpu()
        assert not actual[(ids >= 2) if rank == 0 else (ids < 2)].any()
        result += actual
        assert table._owned_rows(ids[:0].cuda()).shape == (0, 3, 256)
    assert torch.equal(result, reference[ids])
