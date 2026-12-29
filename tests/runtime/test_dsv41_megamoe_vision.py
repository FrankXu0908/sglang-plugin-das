import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2] / "hcu_sglang"
CORE = ROOT / "models/deepseek/current_v4/execution/core.py"
FLAG = "SGLANG_HCU_DSV41_DP8_MEGAMOE_VISION"


class MegaMoeVisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(CORE.read_text(encoding="utf-8"))
        topology = next(n for n in tree.body if getattr(n, "name", "") == "_supports_v41_vision_topology")
        model = next(n for n in tree.body if getattr(n, "name", "") == "DeepseekV4ForCausalLM")
        loader = next(n for n in model.body if getattr(n, "name", "") == "load_weights")
        guard = next(n for n in loader.body if isinstance(n, ast.If) and FLAG in ast.unparse(n.test))
        cls.topology = compile(ast.Module([topology], []), str(CORE), "exec")
        cls.guard = compile(ast.Module([guard], []), str(CORE), "exec")

    def setUp(self):
        self.parallel = S(pp_group=S(world_size=1), attn_cp_size=1, attn_dp_size=8,
                          tp_size=8, moe_ep_size=8)
        self.mode, self.backend, self.runtime = "null", "megamoe", "deep_gemm"
        self.opt_in = True
        self.cp_opt_in = False
        envs = S(SGLANG_HCU_DSV41_DP8_MEGAMOE_VISION=S(get=lambda: self.opt_in),
                 SGLANG_HCU_DSV41_CP8_MEGAMOE_VISION=S(get=lambda: self.cp_opt_in),
                 SGLANG_HCU_MEGA_MOE_RUNTIME=S(get=lambda: self.runtime))
        self.ns = dict(
            envs=envs, _is_hcu=True, _is_cuda=False, get_parallel=lambda: self.parallel,
            get_disagg=lambda: S(disaggregation_mode=self.mode),
            get_moe_a2a_backend=lambda: S(is_none=lambda: self.backend == "none",
                                         is_megamoe=lambda: self.backend == "megamoe",
                                         is_deepep=lambda: self.backend == "deepep"),
            is_dsa_prefill_cp_round_robin_split=lambda: True,
            self=S(config=S(model_type="deepseek_v41"), supports_mm_embed=True, vision=object()),
            is_nextn=False, unloaded_params=set(), log_info_on_rank0=Mock(), logger=None,
        )
        exec(self.topology, self.ns)
        self.allowed = self.ns["_supports_v41_vision_topology"]

    def test_opt_in(self):
        settings = ast.parse((ROOT / "environ.py").read_text(encoding="utf-8"))
        for flag in (FLAG, "SGLANG_HCU_DSV41_CP8_MEGAMOE_VISION"):
            with self.subTest(flag=flag):
                entry, = [
                    value
                    for node in ast.walk(settings) if isinstance(node, ast.Dict)
                    for key, value in zip(node.keys, node.values)
                    if isinstance(key, ast.Constant) and key.value == flag
                ]
                self.assertEqual(ast.unparse(entry), "(EnvBool, False)")
        self.assertTrue(self.allowed())
        self.opt_in = False
        self.assertFalse(self.allowed())

    def test_topology(self):
        for attr in ("tp_size", "attn_dp_size", "moe_ep_size", "attn_cp_size"):
            with self.subTest(attr=attr):
                old = getattr(self.parallel, attr)
                setattr(self.parallel, attr, 4)
                self.assertFalse(self.allowed())
                setattr(self.parallel, attr, old)
        self.parallel.pp_group.world_size = 2
        self.assertFalse(self.allowed())
        self.parallel.pp_group.world_size = 1
        self.runtime = "megamoe"
        self.assertFalse(self.allowed())

    def test_cp8_requires_separate_opt_in_and_interleave(self):
        self.parallel.attn_dp_size, self.parallel.attn_cp_size = 1, 8
        self.assertFalse(self.allowed())
        self.opt_in, self.cp_opt_in = False, True
        self.assertTrue(self.allowed())
        for attr in ("tp_size", "attn_dp_size", "moe_ep_size", "attn_cp_size"):
            with self.subTest(attr=attr):
                old = getattr(self.parallel, attr)
                setattr(self.parallel, attr, 4)
                self.assertFalse(self.allowed())
                setattr(self.parallel, attr, old)
        self.ns["is_dsa_prefill_cp_round_robin_split"] = lambda: False
        self.assertFalse(self.allowed())
        self.parallel.attn_dp_size, self.parallel.attn_cp_size = 8, 1
        self.assertFalse(self.allowed())

    def test_cp8_weight_guard(self):
        self.opt_in, self.cp_opt_in = False, True
        self.parallel.attn_dp_size, self.parallel.attn_cp_size = 1, 8
        self.ns["unloaded_params"] = {"aligner.weight"}
        with self.assertRaisesRegex(RuntimeError, "aligner.weight"):
            exec(self.guard, self.ns)
        self.ns["unloaded_params"] = set()
        exec(self.guard, self.ns)
        self.ns["log_info_on_rank0"].assert_called_once()

    def test_cp8_preserves_disaggregated_paths(self):
        self.parallel.attn_dp_size, self.parallel.attn_cp_size = 1, 8
        self.mode = "prefill"
        self.opt_in, self.cp_opt_in = False, False
        self.assertTrue(self.allowed())
        self.cp_opt_in = True
        self.assertTrue(self.allowed())
        self.mode = "decode"
        self.assertFalse(self.allowed())
        self.ns["self"].vision = None
        exec(self.guard, self.ns)
        self.ns["log_info_on_rank0"].assert_not_called()

    def test_cp8_runtime_and_pp(self):
        self.parallel.attn_dp_size, self.parallel.attn_cp_size = 1, 8
        self.opt_in, self.cp_opt_in = False, True
        self.runtime = "megamoe"
        self.assertFalse(self.allowed())
        self.runtime = "deep_gemm"
        self.parallel.pp_group.world_size = 2
        self.assertFalse(self.allowed())

    def test_existing_paths(self):
        for self.opt_in in (False, True):
            self.mode = "null"
            self.parallel.attn_cp_size = 1
            for self.backend in ("none", "deepep"):
                self.assertTrue(self.allowed())
            self.backend = "megamoe"
            self.parallel.attn_cp_size = 8
            self.assertFalse(self.allowed())
            self.mode = "prefill"
            self.assertTrue(self.allowed())
            self.parallel.attn_cp_size = 1
            self.mode = "decode"
            self.assertFalse(self.allowed())
        self.mode = "null"
        self.ns.update(_is_hcu=False, _is_cuda=True)
        self.assertTrue(self.allowed())

    def test_weights(self):
        for key in ("vision.patch.weight", "aligner.weight", "image_start",
                    "model.layers.0.mlp.gate.e_score_correction_bias_vl"):
            self.ns["unloaded_params"] = {key}
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "incomplete"):
                exec(self.guard, self.ns)
        self.ns["unloaded_params"] = set()
        self.ns["self"].vision = None
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            exec(self.guard, self.ns)
        self.ns["self"].vision = object()
        self.ns["self"].supports_mm_embed = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            exec(self.guard, self.ns)
        self.ns["self"].supports_mm_embed = True
        self.ns["log_info_on_rank0"].assert_not_called()
        exec(self.guard, self.ns)
        self.ns["unloaded_params"] = {"vision.patch.weight"}
        exec(self.guard, self.ns)
        self.ns["log_info_on_rank0"].assert_called_once()

    def test_guard_scope(self):
        self.ns["self"].vision = None
        self.opt_in = False
        exec(self.guard, self.ns)
        self.opt_in = True
        for self.mode in ("prefill", "decode"):
            exec(self.guard, self.ns)
        self.mode = "null"
        self.ns["is_nextn"] = True
        exec(self.guard, self.ns)
        self.ns["log_info_on_rank0"].assert_not_called()


if __name__ == "__main__":
    unittest.main()
