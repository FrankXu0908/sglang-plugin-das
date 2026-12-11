import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def load_function(path, name, scope):
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


class PagePolicyTests(unittest.TestCase):
    def resolve(
        self,
        *,
        hcu=True,
        kpool=4,
        dsa=True,
        quant="slimquant_w4a8",
        hidden_size=4096,
        model_type="glm5_next_text",
        nested_text_config=False,
    ):
        plugin = Path(__file__).resolve().parents[1] / "hcu_sglang"
        config = ModuleType("sglang.srt.configs.model_config")
        config.is_deepseek_dsa = lambda value: dsa
        config.get_dsa_index_kpool = lambda value: getattr(value, "index_kpool", 1)
        resolve = load_function(
            plugin / "server_args_hooks.py",
            "after_deepseek_family_overrides",
            {"is_hcu": lambda: hcu, "Any": object},
        )
        text_config = SimpleNamespace(
            model_type=model_type,
            hidden_size=hidden_size,
            n_routed_experts=288,
            qk_rope_head_dim=0,
            index_kpool=kpool,
        )
        hf_config = (
            SimpleNamespace(text_config=text_config)
            if nested_text_config
            else SimpleNamespace(
                model_type=model_type,
                hidden_size=hidden_size,
                n_routed_experts=288,
                qk_rope_head_dim=0,
                index_kpool=kpool,
                text_config=None,
            )
        )
        with patch.dict(sys.modules, {config.__name__: config}):
            return resolve({}, SimpleNamespace(quantization=quant), hf_config)

    def test_int4_pool4_has_physical_page64(self):
        result = self.resolve()
        self.assertEqual(result["page_size"], 256)
        self.assertEqual(result["page_size"] // 4, 64)

    def test_all_kpool4_dsa_configs_use_page256(self):
        for overrides in (
            {"model_type": "deepseek_v32"},
            {"quant": "compressed_tensors"},
            {"quant": "bfloat16"},
            {"quant": None},
            {"hidden_size": 6144},
        ):
            with self.subTest(**overrides):
                result = self.resolve(**overrides)
                self.assertEqual(result["page_size"], 256)
                self.assertEqual(result["page_size"] // 4, 64)

    def test_nested_text_config_kpool4_uses_page256(self):
        result = self.resolve(nested_text_config=True, kpool=4)
        self.assertEqual(result["page_size"], 256)
        self.assertEqual(result["page_size"] // 4, 64)

    def test_nonpooled_dsa_keeps_page64(self):
        self.assertEqual(self.resolve(kpool=1)["page_size"], 64)

    def test_non_hcu_and_non_dsa_do_not_override(self):
        self.assertEqual(self.resolve(hcu=False), {})
        self.assertEqual(self.resolve(dsa=False), {})


if __name__ == "__main__":
    unittest.main()
