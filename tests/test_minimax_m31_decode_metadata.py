# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention import minimax_m31_sparse as sparse


class TestMiniMaxDecodeMetadata(unittest.TestCase):
    def test_rebuild_after_each_forward_and_when_input_identity_changes(self):
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True),
            can_run_tbo=False,
        )
        seq_lens = torch.arange(129, 145)
        slots = torch.tensor([1] * 8 + [3] * 8)
        params = {
            "req_to_token": torch.zeros(4, 256, dtype=torch.int32),
            "max_seqlen": 256,
            "packed_queries": 8,
            "seq_lens": seq_lens,
            "slot_ids": slots,
        }

        def forward(_model, _ids, _pos, _batch):
            a = sparse._decode_plan(params, reuse=True)
            self.assertIs(sparse._decode_plan(params, reuse=True), a)
            self.assertIsNot(sparse._decode_plan(params, reuse=False), a)
            self.assertIsNot(sparse._decode_plan({**params, "slot_ids": slots.clone()}, reuse=True), a)
            self.assertEqual(a.slots.tolist(), [1, 3])
            self.assertEqual(a.k_end.dtype, torch.int32)
            torch.testing.assert_close(a.k_end, seq_lens.int())
            return a

        with patch.object(sparse, "_page_table", side_effect=lambda *args: Mock()) as build:
            a = sparse._model_forward(forward, None, None, None, batch)
            b = sparse._model_forward(forward, None, None, None, batch)
        self.assertEqual(build.call_count, 6)
        self.assertIsNot(a.table, b.table)
        self.assertIsNone(sparse._decode_metadata.get())

    def test_restore_hip_verify_initializes_each_backend(self):
        spec = SimpleNamespace(speculative_algorithm="DSPARK", speculative_eagle_topk=1)
        module = SimpleNamespace(get_spec=lambda: spec)

        def initialize(backend, config):
            self.assertIs(config, spec)
            backend._use_grouped_verify_indexer = False

        helper = SimpleNamespace(init_sparse_backend=Mock(side_effect=initialize))
        attention = SimpleNamespace(
            minimax_sparse_backend=module, minimax_sparse_backend_hip=helper,
        )
        modules = {
            "sglang.srt.layers.attention": attention,
            "sglang.srt.layers.attention.minimax_sparse_backend": module,
        }
        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "6.0"):
            for _ in range(2):
                backend = SimpleNamespace(is_hip=False)
                sparse._restore_hip_verify(None, backend, None)
                self.assertIs(module._hip, helper)
                self.assertFalse(backend._use_grouped_verify_indexer)
                self.assertTrue(backend.is_hip)
                sparse._restore_hip_verify(None, backend, None)
            self.assertEqual(helper.init_sparse_backend.call_count, 2)

    def test_restore_hip_verify_skips_non_dspark_and_rejects_branching(self):
        spec = SimpleNamespace(speculative_algorithm=None, speculative_eagle_topk=2)
        module = SimpleNamespace(get_spec=lambda: spec)
        modules = {
            "sglang.srt.layers.attention": SimpleNamespace(minimax_sparse_backend=module),
            "sglang.srt.layers.attention.minimax_sparse_backend": module,
        }
        backend = SimpleNamespace(is_hip=False)
        with patch.dict(sys.modules, modules), patch.object(torch.version, "hip", "6.0"):
            sparse._restore_hip_verify(None, backend, None)
            self.assertFalse(backend.is_hip)
            spec.speculative_algorithm = "DSPARK"
            with self.assertRaisesRegex(ValueError, "linear draft chain"):
                sparse._restore_hip_verify(None, backend, None)
            self.assertFalse(backend.is_hip)
            self.assertFalse(hasattr(module, "_hip"))
