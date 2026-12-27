# SPDX-License-Identifier: Apache-2.0
import ast
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.models import minimax_m31_dspark


class TestMiniMaxDSparkCommitScope(unittest.TestCase):
    def test_plugin_leaves_worker_constructor_and_commit_to_sglang(self):
        registry = Mock()
        module = SimpleNamespace(HookRegistry=registry, HookType=Mock())
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": module}):
            minimax_m31_dspark.register_hooks()
        targets = {call.args[0] for call in registry.register.call_args_list}
        worker = "sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2"
        self.assertNotIn(worker + ".__init__", targets)
        self.assertIn(worker + ".init_cuda_graphs", targets)

    def test_host_owns_exactly_one_draft_scope_for_unfolded_commit(self):
        if root := os.environ.get("SGLANG_ROOT"):
            package = Path(root) / "python" / "sglang"
        else:
            spec = importlib.util.find_spec("sglang")
            if spec is None or not spec.origin:
                self.skipTest("SGLang source is unavailable")
            package = Path(spec.origin).parent
        path = package / "srt/speculative/dspark_components/dspark_worker_v2.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        worker, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DSparkWorkerV2")
        decode, = (node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_decode")
        commit, = (
            call for call in ast.walk(decode) if isinstance(call, ast.Call)
            and ast.unparse(call.func) == "self._verify_executor.commit_hidden"
        )
        scopes = [
            stmt for stmt in ast.walk(decode) if isinstance(stmt, ast.With) and commit in ast.walk(stmt)
            for item in stmt.items if ast.unparse(item.context_expr) == "self._draft_context()"
        ]
        self.assertEqual(len(scopes), 1)
