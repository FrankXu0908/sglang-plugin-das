# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from contextlib import ExitStack, nullcontext
from functools import cached_property
from runpy import run_path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
import torch.distributed.tensor

from tests.runtime import test_dsa_cp_interleave as interleave

HOST = interleave.HOST
ROOT = interleave.ROOT
MODE = interleave.MODE
definitions = interleave.definitions
GLM = "GlmMoeDsaForCausalLM"
FLASH = "Glm5NextForConditionalGeneration"


class GlmDsaAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = interleave.InterleaveTests
        cls.addClassCleanup(fixture.doClassCleanups)
        fixture.setUpClass()
        cls.runtime = fixture()
        cls.parallel = fixture.parallel
        cls.cp = cp = fixture.cp
        cls.config = NS(architectures=[GLM], index_topk=2048)
        cls.enterClassContext(patch.dict(os.environ))
        os.environ.pop("SGLANG_ENABLE_CP_V2", None)
        context = sys.modules["sglang.srt.runtime_context"]
        context.process_model_config = lambda: NS(hf_config=cls.config)
        fixture.dsa.U.process_model_config = context.process_model_config
        cls.opt_in = Mock(return_value=False)
        fixture.envs.SGLANG_ENABLE_CP_V2 = NS(get=cls.opt_in)
        sys.modules.update(
            {
                "sglang.srt.utils": NS(
                    is_musa=lambda: False, is_npu=lambda: False, get_bool_env_var=lambda name: False
                ),
                "sglang.srt.configs.model_config": definitions(
                    HOST / "configs/model_config.py", "_hf_arch is_glm_moe_dsa"
                ),
                "sglang.srt.arg_groups.choices": NS(add_cp_kv_layout_choices=None),
                "sglang.srt.layers.cp": NS(utils=cp),
                "sglang.srt.layers.dp_attention": NS(set_local_dp_buffer_len=Mock()),
                "sglang.srt.model_executor.forward_context": NS(get_token_to_kv_pool=lambda: None),
                "hcu_sglang.encoder_swa_replay": NS(replay_len=None, folded_replay_rows=None),
            }
        )
        base = NS(**run_path(str(HOST / "layers/cp/base.py")))
        sys.modules["sglang.srt.layers.cp.base"] = base
        strategy = definitions(
            HOST / "layers/cp/interleave.py",
            "InterleaveCPStrategy",
            ContextParallelStrategy=base.ContextParallelStrategy,
            ContextParallelStrategyKind=base.ContextParallelStrategyKind,
            CPAttentionBackendKind=base.CPAttentionBackendKind,
            InterleaveContextParallelMetadata=fixture.V2,
            pad_local_rows=fixture.padding.pad_local_rows,
        )
        sys.modules["sglang.srt.layers.cp.interleave"] = strategy
        cls.base = base
        cp.InterleaveCPStrategy = strategy.InterleaveCPStrategy
        zigzag = definitions(
            HOST / "layers/cp/zigzag.py",
            "ZigzagCPStrategy",
            ContextParallelStrategy=base.ContextParallelStrategy,
            ContextParallelStrategyKind=base.ContextParallelStrategyKind,
            CPAttentionBackendKind=base.CPAttentionBackendKind,
        )
        sys.modules["sglang.srt.layers.cp.zigzag"] = zigzag
        cp.ZigzagCPStrategy = zigzag.ZigzagCPStrategy
        cp.get_parallel = context.get_parallel
        cp.get_cp_strategy = base.get_cp_strategy
        cp.pad_logical_token_to_physical = fixture.padding.pad_logical_token_to_physical
        fixture.strategy_for_batch.side_effect = base.get_cp_strategy
        native = definitions(
            HOST / "layers/cp/utils.py",
            "_to_int_list is_cp_active cp_shard_hidden_states cp_shard_position_ids cp_interleave_input_ids",
            get_cp_strategy=cp.get_cp_strategy,
            get_parallel=cp.get_parallel,
            get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
        )
        cls.official_active = staticmethod(native.is_cp_active)
        cp._to_int_list = native._to_int_list
        cp.cp_shard_hidden_states = native.cp_shard_hidden_states
        cp.cp_shard_position_ids = native.cp_shard_position_ids
        cp.cp_interleave_input_ids = native.cp_interleave_input_ids
        cp.cp_gather_after_forward = Mock()
        counts = NS(**run_path(str(ROOT / "cp_token_counts.py")))
        sys.modules["hcu_sglang.cp_token_counts"] = counts
        cls.runner = NS(**run_path(str(ROOT / "cp_runtime.py")))
        cp.enable_cp_v2.side_effect = counts.enable_cp_v2
        cp.is_cp_active.side_effect = cls.runner.is_cp_active

    def setUp(self):
        self.opt_in.return_value = False
        self.opt_in.reset_mock()
        self.config.architectures = [GLM]
        self.config.quantization_config = None
        self.parallel.enable_dsa_cache_layer_split = False
        self.parallel.dsa_prefill_cp_mode = "round-robin-split"
        self.configure(4)

    def configure(self, size, enabled=True):
        self.parallel.attn_cp_size = size
        self.parallel.cp_strategy = "interleave"
        self.parallel.enable_prefill_cp = enabled
        self.base.init_cp_strategy(enable_prefill_cp=enabled, cp_size=size, cp_strategy="interleave")

    def batch(self, lengths, rank):
        batch = self.runtime.batch(lengths, rank)
        total = sum(lengths)
        batch.input_ids = torch.arange(total) + 1
        batch.positions = torch.arange(total)
        batch.global_num_tokens_cpu = [total]
        batch.global_cp_num_tokens_cpu = self.runner.cp_v2_dp_token_counts_for_strategy([0])
        return batch

    def check_active(self, batch, expected):
        self.assertEqual(self.cp.is_cp_active(batch), expected)
        self.assertEqual(self.runtime.helpers.can_dsa_prefill_cp_round_robin_split(batch), expected)

    def test_interleave_queries_match_indexer_on_every_rank(self):
        cases = [[n] for n in (33, 43, 44, 45, 48, 64, 3185)] + [[3, 5, 36], [7, 1, 40]]
        for size in (4, 8):
            self.configure(size)
            for lengths in cases:
                total = sum(lengths)
                expanded = torch.cat([torch.arange(1, n + 1) for n in lengths])
                covered = []
                for rank in range(size):
                    with self.subTest(size=size, lengths=lengths, rank=rank):
                        batch = self.batch(lengths, rank)
                        self.assertTrue(self.official_active(batch))
                        self.check_active(batch, True)
                        self.runner.prepare_cp_forward(batch)
                        meta = self.runtime.metadata(batch, flash=False)
                        ids = batch.input_ids
                        with self.runner.cp_shard_model_inputs(ids[:, None], batch.positions, batch, ids) as (
                            q,
                            pos,
                            local_ids,
                        ):
                            logical = len(range(rank, total, size))
                            physical = ((total + size * size - 1) // (size * size)) * size
                            self.assertEqual(len(q), physical)
                            self.assertEqual(len(meta.dsa_cache_seqlens_int32), physical)
                            self.assertEqual(
                                meta.dsa_seqlens_expanded.tolist(), expanded[rank::size].tolist()
                            )
                            valid = expanded[rank::size].clamp_max(self.config.index_topk)
                            self.assertEqual(
                                meta.dsa_cache_seqlens_int32.tolist(),
                                valid.tolist() + [0] * (physical - logical),
                            )
                            self.assertEqual(sum(meta.dsa_extend_seq_lens_list), logical)
                            ks, ke = meta.indexer_k_start_end
                            self.assertEqual((ke - ks).tolist(), expanded[rank::size].tolist())
                            self.assertEqual(len(meta.token_to_batch_idx), logical)
                            self.assertEqual(pos[:logical].tolist(), list(range(rank, total, size)))
                            self.assertEqual(q[:, 0].tolist(), local_ids.tolist())
                            covered.extend(local_ids[: len(ks)].tolist())
                self.assertEqual(sorted(covered), list(range(1, total + 1)))
        self.opt_in.assert_not_called()

    def test_44_token_ragged_topk_writes_every_logical_row(self):
        class IndexedCPU(torch.Tensor):
            device = torch.device("cpu:0")

        def logits(q, k, weights, ks, ke, **kwargs):
            self.assertEqual(q.flatten().tolist(), ke.tolist())
            return -(q.flatten()[:, None] - k[None, :]).abs()

        kernel = Mock(side_effect=logits)
        pool = NS(index_page_size=64, get_index_k_continuous=lambda _, n, table: torch.arange(1, n + 1))
        metadata_type = definitions(
            interleave.CURRENT / "dsa_indexer_metadata.py",
            "DSAIndexerMetadata",
            BaseIndexerMetadata=object,
            DSATopKBackend=NS(SGL_KERNEL=None),
            cached_property=cached_property,
        ).DSAIndexerMetadata
        indexer = definitions(
            interleave.CURRENT / "indexer.py",
            "_get_topk_ragged",
            "Indexer",
            TYPE_CHECKING=False,
            _is_hcu=True,
            _is_hip=False,
            _is_xpu=False,
            get_token_to_kv_pool=lambda: pool,
            effective_forward_mode=self.runtime.dsa.effective_forward_mode,
            envs=NS(SGLANG_DSA_MQA_SPLIT_BY_SEQ=NS(get=lambda: False)),
            _hcu_mqa_logits=kernel,
        )
        owner = NS(
            index_topk=1,
            _get_index_k_read_page_table=lambda _, layer, table: table,
            _use_hcu_bf16_indexer_compute=lambda _: True,
            _use_hcu_int8_index_cache=lambda _: False,
            _legacy_mqa_logits_chunk_decision=lambda *a: (False, None),
            _with_real_sm_count=nullcontext,
            _mask_init_and_local_tokens=lambda *a: None,
        )
        for bits, kind in ((4, "int"), (8, "float")):
            self.config.quantization_config = {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "weights": {"num_bits": bits, "type": kind},
                        "input_activations": {"num_bits": 8, "type": kind},
                    }
                },
            }
            recovered = torch.full((44,), -1)
            for rank in range(4):
                batch = self.batch([44], rank)
                self.check_active(batch, True)
                self.runner.prepare_cp_forward(batch)
                meta = self.runtime.metadata(batch, flash=False)
                metadata = metadata_type(meta, interleave.TOPK.RAGGED)
                q = self.cp.cp_shard_hidden_states(batch.input_ids[:, None, None], batch)
                with patch.object(
                    metadata_type,
                    "topk_transform",
                    lambda _, scores, k, ks: scores.argmax(dim=1, keepdim=True),
                ):
                    topk = indexer._get_topk_ragged(
                        owner, False, batch, 0, q.as_subclass(IndexedCPU), torch.ones_like(q), metadata
                    )
                self.assertEqual(tuple(topk.shape), (12, 1))
                self.assertEqual(topk[-1].item(), -1)
                recovered[rank::4] = topk[:11, 0]
            self.assertEqual(recovered.tolist(), list(range(44)))
        self.assertEqual(kernel.call_count, 8)

    def test_inactive_batches_cannot_fall_back_to_divisibility(self):
        self.check_active(self.batch([3], 0), False)
        batch = self.batch([44], 0)
        batch.global_cp_num_tokens_cpu = [0, 0]
        self.check_active(batch, False)
        self.assertEqual(len(self.runtime.metadata(batch, flash=False).dsa_seqlens_expanded), 44)
        for mode in (MODE.DECODE, MODE.IDLE, MODE.TARGET_VERIFY, MODE.DRAFT_EXTEND_V2):
            batch = self.batch([44], 0)
            batch.forward_mode = mode
            self.check_active(batch, False)
            batch._original_forward_mode, batch.forward_mode = mode, MODE.EXTEND
            self.check_active(batch, False)
        self.configure(4, enabled=False)
        self.check_active(self.batch([44], 0), False)
        self.configure(1)
        self.check_active(self.batch([44], 0), False)

    def test_legacy_models_keep_their_split_policy(self):
        self.configure(8)
        for arch in (
            FLASH,
            FLASH + "NextN",
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "DeepseekV3ForCausalLMNextN",
        ):
            with self.subTest(arch=arch):
                self.config.architectures = [arch]
                batch = self.runtime.batch([31], 7)
                self.assertFalse(self.cp.is_cp_active(batch))
                self.runtime.check_split(batch, arch.startswith(FLASH), flash=arch.startswith(FLASH))
                self.runtime.check_split(self.runtime.batch([32], 7), True, flash=arch.startswith(FLASH))
                if arch == FLASH:
                    meta = self.runtime.metadata(batch)
                    self.assertEqual(meta.dsa_cache_seqlens_int32.tolist(), [8, 16, 24, 0])
        self.config.architectures = ["DeepseekV32ForCausalLM"]
        self.opt_in.return_value = True
        self.check_active(self.batch([31], 7), True)

    def test_zigzag_keeps_the_existing_opt_in(self):
        self.parallel.cp_strategy = "zigzag"
        self.parallel.dsa_prefill_cp_mode = "in-seq-split"
        self.base.init_cp_strategy(enable_prefill_cp=True, cp_size=4, cp_strategy="zigzag")
        batch = self.batch([48], 0)
        self.assertFalse(self.cp.enable_cp_v2())
        self.assertEqual(batch.global_cp_num_tokens_cpu, [0])
        self.check_active(batch, False)

    def nextn_model(self, expected_rows):
        split = definitions(
            interleave.V4 / "hcu_cp_utils.py",
            "cp_split_and_rebuild_data cp_split_and_rebuild_position",
            get_parallel=self.cp.get_parallel,
        )
        legacy = Mock(wraps=split)
        legacy.cp_all_gather_rerange_output = Mock()
        share = run_path(str(ROOT / "layers/attention/index_topk_share.py"))
        native = NS(
            torch=torch,
            _is_npu=False,
            _is_cuda=False,
            ExitStack=ExitStack,
            BumpAllocator=Mock(),
            ReplicatedLinear=torch.nn.Linear,
            get_parallel=self.cp.get_parallel,
            IndexTopKShareState=share["IndexTopKShareState"],
            residual_batch=NS(start=Mock(), complete_output=lambda x, _: x, final_norm=lambda x, *_: x),
            get_global_expert_distribution_recorder=lambda: NS(disable_this_region=nullcontext),
        )
        nextn = definitions(
            ROOT / "models/deepseek/deepseek_nextn/methods/model.py",
            "enable_cp_v2 forward",
            N=native,
            D=self.runtime.dsa,
            P=self.cp,
            C=legacy,
        )

        def decode(pos, hidden, *args, **kwargs):
            self.assertEqual(len(hidden), expected_rows)
            self.assertEqual(len(pos), expected_rows)
            return hidden, hidden[:, :1]

        model = NS(
            rot_weight=None,
            enorm=torch.nn.Identity(),
            hnorm=torch.nn.Identity(),
            eh_proj=torch.nn.Identity(),
            decoder=Mock(side_effect=decode),
            shared_head=NS(norm=None),
        )
        self.cp.cp_gather_after_forward.reset_mock()
        return nextn, model, legacy

    def test_flash_nextn_still_splits_and_gathers_in_the_model(self):
        self.config.architectures = [FLASH + "NextN"]
        self.configure(8)
        batch = self.runtime.batch([32], 5)
        batch.attn_cp_metadata = self.runtime.legacy.prepare_glm5_next_context_parallel_metadata(
            32, 5, 8, batch
        )
        batch.spec_info = NS(hidden_states=batch.input_ids[:, None], dsa_seed_topk_capture=None)
        batch.reuse_dsa_topk_indices = False
        nextn, model, legacy = self.nextn_model(4)
        self.assertFalse(self.cp.is_cp_active(batch))
        with patch.object(torch.cuda, "current_stream", return_value=None):
            result = nextn.forward(
                model, batch.input_ids, batch.positions, batch, input_embeds=batch.input_ids[:, None]
            )
        legacy.cp_split_and_rebuild_data.assert_called_once()
        legacy.cp_split_and_rebuild_position.assert_called_once()
        model.decoder.assert_called_once()
        self.assertEqual(model.decoder.call_args.args[0].tolist(), [5, 13, 21, 29])
        legacy.cp_all_gather_rerange_output.assert_called_once()
        self.assertIs(result, legacy.cp_all_gather_rerange_output.return_value)
        self.cp.cp_gather_after_forward.assert_not_called()

    def test_nextn_decoder_receives_one_shard_and_restores_shared_state(self):
        self.config.architectures = [GLM + "NextN"]
        self.parallel.enable_dsa_cache_layer_split = True
        batch = self.batch([44], 3)
        ids = batch.input_ids
        previous = ids[:, None] + 100
        batch.spec_info = NS(
            hidden_states=previous,
            is_draft_input=lambda: True,
            dsa_topk_indices=None,
            dsa_seed_topk_capture=None,
        )
        batch.reuse_dsa_topk_indices = True
        self.check_active(batch, True)
        self.runner.prepare_cp_forward(batch)
        meta = self.runtime.metadata(batch, flash=False)
        prefetch = Mock()
        self.enterContext(patch.object(self.runtime.dsa, "maybe_prefetch_full_attention_kv", prefetch))
        nextn, model, legacy = self.nextn_model(len(meta.dsa_cache_seqlens_int32))
        with self.runner.cp_shard_model_inputs(ids[:, None], batch.positions, batch, ids) as (
            q,
            pos,
            local_ids,
        ):
            result = nextn.forward(model, local_ids, pos, batch, input_embeds=q)
            model.decoder.assert_called_once()
            self.assertEqual(len(result), len(meta.dsa_cache_seqlens_int32))
            self.assertEqual(result[:11, 0].tolist(), ids[3::4].tolist())
            self.assertEqual(result[:11, 1].tolist(), previous[3::4, 0].tolist())
            self.assertEqual(model.decoder.call_args.args[0][:11].tolist(), batch.positions[3::4].tolist())
            self.assertEqual(meta.dsa_seqlens_expanded.tolist(), ids[3::4].tolist())
        self.assertIs(batch.spec_info.hidden_states, previous)
        self.assertFalse(hasattr(batch, "input_ids_global"))
        prefetch.assert_called_once_with(batch, 0)
        self.assertEqual(legacy.mock_calls, [])
        self.cp.cp_gather_after_forward.assert_called_once()
        self.assertIs(batch.spec_info.dsa_topk_indices, self.cp.cp_gather_after_forward.return_value)

    def test_multirequest_ragged_fresh_kv_rows_align_with_topk_offsets(self):
        forward_extend = definitions(
            interleave.CURRENT / "backend.py",
            "forward_extend",
            "DeepseekSparseAttnBackend",
            effective_forward_mode=self.runtime.dsa.effective_forward_mode,
            TopkTransformMethod=interleave.TOPK,
            _is_hcu=True,
            _is_hip=False,
            envs=NS(
                SGLANG_DSA_HCU_REUSE_SORTED_TOPK=NS(get=lambda: False),
                SGLANG_DSA_FUSE_TOPK=NS(get=lambda: False),
            ),
            concat_mla_absorb_q_general=lambda q_nope, q_rope: torch.cat([q_nope, q_rope], dim=-1),
            _cat=torch.cat,
        ).forward_extend

        cases = [
            ([3, 40], 4, 3),
            ([3, 5, 36], 4, 3),
            ([7, 1, 40], 4, 0),
            ([3, 5, 36], 8, 0),
        ]
        for dsa_impl in ("flashmla_sparse", "triton_sparse_mla", "flashmla_sparse_q8"):
            for lengths, size, rank in cases:
                with self.subTest(dsa_impl=dsa_impl, lengths=lengths, size=size, rank=rank):
                    self.configure(size)
                    batch = self.batch(lengths, rank)
                    self.runner.prepare_cp_forward(batch)
                    backend = self.runtime.Backend()
                    requests = NS(req_to_token=torch.arange(8 * 4096).reshape(8, 4096))
                    captured = {}

                    def record(**kw):
                        captured.update(kw)
                        return kw.get("q_all", kw.get("q_nope"))

                    vars(backend).update(
                        _clear_physical_kv_compact_plan=Mock(),
                        _physical_kv_compact_model=False,
                        device="cpu",
                        req_to_token_pool=requests,
                        use_mha=False,
                        dsa_index_topk=2048,
                        _legacy_cp_uneven_model=False,
                        dsa_index_kpool=1,
                        physical_page_size=64,
                        _hcu_kpool_sparse_prefill=False,
                        set_dsa_prefill_impl=Mock(),
                        dsa_prefill_impl=dsa_impl,
                        get_topk_transform_method=lambda _: interleave.TOPK.RAGGED,
                        _build_topk_v2_plan=Mock(),
                        get_device_int32_arange=torch.arange,
                        _kpool_index_page_size=lambda: 64,
                        _build_kpool_paged_mqa_schedule_metadata=lambda: False,
                        hisparse_coordinator=None,
                        use_fused_topk=False,
                        _q8kv8_kv_cat_fusion=True,
                        token_to_kv_pool=NS(
                            dtype=torch.float8_e4m3fn,
                            get_key_buffer=lambda _: None,
                            set_mla_kv_buffer=Mock(),
                        ),
                        _resolve_kpool_tail_backend=lambda topk, impl, **kw: impl,
                        _check_kpool_tail_backend=Mock(),
                        _forward_flashmla_sparse=record,
                        _forward_triton_sparse_mla=record,
                        _forward_flashmla_sparse_q8kv8=record,
                    )
                    backend.init_forward_metadata(batch)
                    meta = backend.forward_metadata
                    self.assertIsNotNone(meta.ragged_fresh_kv_rows)

                    total = sum(lengths)
                    starts = [0]
                    for n in lengths:
                        starts.append(starts[-1] + n)
                    req_owner = [req_id for req_id, n in enumerate(lengths) for _ in range(n)]
                    local_pos = [pos for n in lengths for pos in range(n)]
                    rank_global = list(range(rank, total, size))
                    logical = len(rank_global)
                    physical = len(meta.dsa_cache_seqlens_int32)

                    local_topk = torch.tensor(
                        [[0, local_pos[g]] for g in rank_global], dtype=torch.int32
                    )
                    q_nope = torch.zeros(physical, 2, 4)
                    q_rope = torch.zeros(physical, 2, 2)
                    full_k = torch.arange(total, dtype=torch.float32).view(total, 1, 1).expand(total, 1, 4)
                    full_k_rope = torch.zeros(total, 1, 2)
                    layer = NS(
                        layer_id=0,
                        tp_q_head_num=2,
                        v_head_dim=4,
                        head_dim=6,
                        scaling=1.0,
                        is_cross_attention=False,
                    )

                    forward_extend(
                        backend,
                        q=q_nope,
                        k=full_k,
                        v=full_k,
                        layer=layer,
                        forward_batch=batch,
                        save_kv_cache=False,
                        q_rope=q_rope,
                        k_rope=full_k_rope,
                        topk_indices=local_topk,
                    )
                    kv_passed = captured.get("kv_cache", captured.get("kv_bf16"))
                    page_table = captured["page_table_1"]
                    self.assertIsNotNone(kv_passed)
                    self.assertEqual(kv_passed.shape[0], len(meta.ragged_fresh_kv_rows))
                    for row_idx, g in enumerate(rank_global):
                        expected_start = starts[req_owner[g]]
                        self.assertEqual(int(kv_passed[page_table[row_idx, 0], 0, 0].item()), expected_start)
                        self.assertEqual(int(kv_passed[page_table[row_idx, 1], 0, 0].item()), g)

        self.configure(4)
        all_hit = self.batch([4, 4], 0)
        self.runner.prepare_cp_forward(all_hit)
        self.assertIsNone(self.runtime.metadata(all_hit, flash=False).ragged_fresh_kv_rows)

        prefixed = self.batch([3, 40], 3)
        prefixed.extend_prefix_lens_cpu = [1, 0]
        prefixed.seq_lens_cpu = torch.tensor([4, 40])
        prefixed.seq_lens = torch.tensor([4, 40])
        prefixed.seq_lens_sum = 44
        self.runner.prepare_cp_forward(prefixed)
        prefixed_backend = self.runtime.Backend()
        vars(prefixed_backend).update(
            _clear_physical_kv_compact_plan=Mock(),
            _physical_kv_compact_model=False,
            device="cpu",
            req_to_token_pool=NS(req_to_token=torch.arange(8 * 4096).reshape(8, 4096)),
            use_mha=False,
            dsa_index_topk=2048,
            _legacy_cp_uneven_model=False,
            dsa_index_kpool=1,
            physical_page_size=64,
            _hcu_kpool_sparse_prefill=False,
            set_dsa_prefill_impl=Mock(),
            dsa_prefill_impl="flashmla_sparse",
            get_topk_transform_method=lambda _: interleave.TOPK.RAGGED,
            _build_topk_v2_plan=Mock(),
            get_device_int32_arange=torch.arange,
            _kpool_index_page_size=lambda: 64,
            _build_kpool_paged_mqa_schedule_metadata=lambda: False,
            token_to_kv_pool=NS(dtype=torch.float8_e4m3fn, size=8192, page_size=64),
        )
        prefixed_backend.init_forward_metadata(prefixed)
        self.assertIsNone(prefixed_backend.forward_metadata.ragged_fresh_kv_rows)


if __name__ == "__main__":
    unittest.main()
