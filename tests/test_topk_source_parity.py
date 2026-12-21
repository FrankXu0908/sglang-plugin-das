# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's copy of the router stays in step with the upstream router it is installed over.

``hcu_sglang/layers/moe/topk_source.py`` and ``hash_topk_source.py`` carry upstream's ``topk.py`` and
``hash_topk.py`` plus the HCU changes, and ``hcu_sglang/layers/moe/routing.py`` installs twelve of
their functions over the upstream module on HCU. The copy was upstream v0.5.22's file. Upstream
v1.0.0 replaced ``TopKConfig.num_fused_shared_experts`` with ``shared_experts`` and renamed
``precomputed_topk_postprocess_is_noop`` to ``can_postprocess_precomputed_topk``, so every MoE model
stopped in model construction on the release 1.0.0 image (``TypeError: TopKConfig.__init__() got an
unexpected keyword argument 'num_fused_shared_experts'``). The copy is rebuilt from the v1.0.0 files;
these tests read the installed upstream without importing it.
"""

import ast
import builtins
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
MOE = ROOT / "hcu_sglang" / "layers" / "moe"
ROUTING = MOE / "routing.py"
COPIES = {"topk_source": MOE / "topk_source.py", "hash_topk_source": MOE / "hash_topk_source.py"}
UPSTREAM_FILES = {"topk_source": "topk.py", "hash_topk_source": "hash_topk.py"}
# parameters the copy adds to a function it takes over; each keeps its default
HCU_PARAMETERS = {
    "_post_process_topk_ids": {"shared_experts_already_appended"},
    "grouped_topk_gpu": {"num_token_non_padded", "expert_location_dispatch_info"},
    "_biased_grouped_topk_postprocess": {"output_int64"},
    "biased_grouped_topk_gpu": {
        "num_token_non_padded",
        "expert_location_dispatch_info",
        "fused_shared_experts_scaling_factor",
    },
}
# types the copy takes from the upstream module instead of defining its own
SHARED_TYPES = (
    "TopKConfig",
    "TopKOutputChecker",
    "TopKOutputFormat",
    "TopKOutput",
    "StandardTopKOutput",
    "StandardTopKOutputPacked",
    "BypassedTopKOutput",
    "PackedTopKOutput",
)


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def dotted(tree, name):
    """the def/class node a dotted path in a module points at, or None"""
    node = ast.Module(body=tree.body, type_ignores=[])
    for part in name.split("."):
        node = next((n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part), None)
        if node is None:
            return None
    return node


def parameters(node):
    """(name, default) of every named parameter in call order, plus whether *args / **kwargs are taken"""
    args = node.args
    positional = [(arg.arg, None if default is None else ast.dump(default))
                  for arg, default in zip(args.posonlyargs + args.args, [None] * (len(args.posonlyargs + args.args) - len(args.defaults)) + args.defaults)]
    keyword = [(arg.arg, None if default is None else ast.dump(default)) for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    return positional + keyword, args.vararg is not None, args.kwarg is not None


def hook_targets():
    """(upstream target, copy module, copy attribute) of every hook routing.py registers"""
    tree = parse(ROUTING)
    targets = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "targets" for t in node.targets))
    rows = []
    for entry in targets.elts:
        target, implementation = entry.elts
        attribute = implementation
        parts = []
        while isinstance(attribute, ast.Attribute):
            parts.append(attribute.attr)
            attribute = attribute.value
        assert isinstance(attribute, ast.Name) and attribute.id in ("T", "H"), ast.dump(implementation)
        module = "topk_source" if attribute.id == "T" else "hash_topk_source"
        rows.append((target.value, module, ".".join(reversed(parts))))
    return rows


def names_of(node):
    """the plain names an assignment's right-hand side is made of, when it is only names"""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.IfExp):
        return names_of(node.body) + names_of(node.orelse)
    return []


def statements(body):
    """every node of a scope's statements, not descending into a nested function, class or lambda"""
    for node in body:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                yield from statements([child])


def keyword_mismatches(tree):
    """(scope, line, call, callee, arguments) of the calls that reach a function or class of the
    module itself -- by its name or through a name it was assigned to in the same scope -- and
    pass it a keyword it does not take, or more positional arguments than it has"""
    defined = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}

    def takes(node):
        """(parameter names, takes *args, takes **kwargs, number of positional parameters) of a
        function or of a class's constructor"""
        if isinstance(node, ast.ClassDef):
            node = next((m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
            if node is None:
                return set(), False, False, 0
        args = node.args
        positional = [a.arg for a in args.posonlyargs + args.args]
        return (set(positional) | {a.arg for a in args.kwonlyargs}, args.vararg is not None,
                args.kwarg is not None, len(positional))

    def parameters_of(function):
        return [a.arg for a in function.args.posonlyargs + function.args.args + function.args.kwonlyargs]

    scopes = [("<module>", tree.body, ())]
    for owner, node in defined.items():
        if isinstance(node, ast.FunctionDef):
            scopes.append((owner, node.body, parameters_of(node)))
        else:
            scopes.extend((owner + "." + method.name, method.body, parameters_of(method))
                          for method in node.body if isinstance(method, ast.FunctionDef))
    found = []
    for scope, body, parameters in scopes:
        assigned = {}
        for node in statements(body):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                assigned.setdefault(node.targets[0].id, set()).update(names_of(node.value))

        def reaches(name, seen=()):
            """the module's own functions a name can be at a call"""
            if name in defined:
                return [name]
            if name in parameters or name not in assigned or name in seen:
                return []
            return sorted({reached for target in assigned[name] for reached in reaches(target, seen + (name,))})

        for node in statements(body):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            passed = [keyword.arg for keyword in node.keywords if keyword.arg]
            starred = any(isinstance(argument, ast.Starred) for argument in node.args)
            for name in reaches(node.func.id):
                keywords, any_positional, any_keyword, positional = takes(defined[name])
                unknown = [] if any_keyword else sorted(set(passed) - keywords)
                too_many = not any_positional and not starred and len(node.args) > positional
                if unknown or too_many:
                    found.append((scope, node.lineno, node.func.id, name,
                                  unknown or ["%d positional arguments" % len(node.args)]))
    return found


class Bound:
    """names a module and each of its functions bind"""

    def __init__(self, tree):
        self.module = set()
        for node in ast.walk(tree):
            self.module.update(self.bound_in(node))
        self.functions = []
        self._collect(tree.body)

    @staticmethod
    def bound_in(node):
        names = set()
        for inner in ast.walk(node):
            if isinstance(inner, (ast.Import, ast.ImportFrom)):
                names.update((a.asname or a.name).split(".")[0] for a in inner.names)
            elif isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(inner.name)
            elif isinstance(inner, ast.Name) and isinstance(inner.ctx, (ast.Store, ast.Del)):
                names.add(inner.id)
            elif isinstance(inner, ast.arg):
                names.add(inner.arg)
            elif isinstance(inner, ast.ExceptHandler) and inner.name:
                names.add(inner.name)
            elif isinstance(inner, (ast.Global, ast.Nonlocal)):
                names.update(inner.names)
        return names

    def _collect(self, nodes):
        """functions outside any other function, at any statement depth (module, class, if/try blocks)"""
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                self.functions.append((getattr(node, "name", "<lambda>"), node, self.bound_in(node)))
            else:
                self._collect([child for child in ast.iter_child_nodes(node) if isinstance(child, ast.stmt)])

    def unbound_loads(self, tree):
        """(scope, line, name) of every name read neither the scope nor the module binds"""
        builtins_set = set(dir(builtins))
        found = []
        scopes = [("<module>", list(tree.body), set())] + [(name, [node], local) for name, node, local in self.functions]
        for scope, nodes, local in scopes:
            for node in nodes:
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                        if inner.id not in local and inner.id not in self.module and inner.id not in builtins_set:
                            found.append((scope, inner.lineno, inner.id))
        return found


class RouterCopyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream router is unknown")
        cls.upstream_dir = Path(next(iter(spec.submodule_search_locations))) / "srt" / "layers" / "moe"
        cls.upstream = {name: parse(cls.upstream_dir / UPSTREAM_FILES[name]) for name in COPIES}
        cls.copy = {name: parse(path) for name, path in COPIES.items()}

    def functions(self, module):
        """dotted names of the functions the copy and upstream both define"""
        names = []
        for node in self.copy[module].body:
            if isinstance(node, ast.FunctionDef):
                names.append(node.name)
            elif isinstance(node, ast.ClassDef):
                names.extend(node.name + "." + m.name for m in node.body if isinstance(m, ast.FunctionDef))
        return [n for n in names if dotted(self.upstream[module], n) is not None]

    def test_copy_takes_what_upstream_takes_plus_the_hcu_parameters(self):
        checked = set()
        for module in self.copy:
            for name in self.functions(module):
                ours, vararg, kwarg = parameters(dotted(self.copy[module], name))
                upstream, upstream_vararg, upstream_kwarg = parameters(dotted(self.upstream[module], name))
                added = set(HCU_PARAMETERS.get(name.split(".")[-1], ()))
                self.assertEqual([(n, d) for n, d in ours if n not in added], upstream,
                                 "%s in hcu_sglang/layers/moe/%s.py is behind %s: rebuild it from the upstream file"
                                 % (name, module, self.upstream_dir / UPSTREAM_FILES[module]))
                self.assertEqual((vararg, kwarg), (upstream_vararg, upstream_kwarg), name)
                self.assertEqual([n for n, _ in ours if n in added], sorted(added, key=[n for n, _ in ours].index),
                                 "%s: HCU parameters %s are gone" % (name, sorted(added)))
                for parameter, default in ours:
                    if parameter in added:
                        self.assertIsNotNone(default, "%s: HCU parameter %s keeps its default" % (name, parameter))
                checked.add((module, name))
        for _, module, attribute in hook_targets():
            self.assertIn((module, attribute), checked, "the hook %s.%s was not compared with upstream" % (module, attribute))

    def test_hook_targets_exist_upstream_and_in_the_copy(self):
        rows = hook_targets()
        self.assertEqual(len(rows), 12)
        for target, module, attribute in rows:
            self.assertIsNotNone(dotted(self.upstream[module], target.split("moe.")[-1].split(".", 1)[-1]),
                                 "%s: upstream %s has no such target any more" % (target, self.upstream_dir / UPSTREAM_FILES[module]))
            node = dotted(self.copy[module], attribute)
            self.assertIsNotNone(node, "hcu_sglang/layers/moe/%s.py has no %s" % (module, attribute))
            self.assertIsInstance(node, (ast.FunctionDef, ast.AsyncFunctionDef), attribute)

    def test_hook_targets_are_declared(self):
        declared = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(encoding="utf-8"))
        for target, _, _ in hook_targets():
            self.assertIn(target, declared["expected_hook_targets"])

    def test_copy_builds_topk_config_from_fields_upstream_has(self):
        module = "topk_source"
        fields = {node.target.id for node in dotted(self.upstream[module], "TopKConfig").body if isinstance(node, ast.AnnAssign)}
        used = set()
        for node in ast.walk(self.copy[module]):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TopKConfig":
                used.update(kw.arg for kw in node.keywords)
        self.assertTrue(used, "the copy builds a TopKConfig")
        self.assertLessEqual(used, fields, "hcu_sglang/layers/moe/topk_source.py passes a TopKConfig field upstream %s does not have" % self.upstream_dir)

    def test_copy_reads_only_topk_config_attributes_upstream_has(self):
        module = "topk_source"
        config = dotted(self.upstream[module], "TopKConfig")
        members = {node.target.id for node in config.body if isinstance(node, ast.AnnAssign)}
        members.update(node.name for node in config.body if isinstance(node, ast.FunctionDef))
        read = {node.attr for node in ast.walk(self.copy[module]) if isinstance(node, ast.Attribute)
                and (isinstance(node.value, ast.Name) and node.value.id == "topk_config"
                     or isinstance(node.value, ast.Attribute) and node.value.attr == "topk_config")}
        self.assertLessEqual(read, members, "hcu_sglang/layers/moe/topk_source.py reads a TopKConfig attribute upstream %s does not have" % self.upstream_dir)

    def test_shared_types_come_from_upstream_and_exist_there(self):
        module = "topk_source"
        aliases = {node.targets[0].id: node.value.attr for node in self.copy[module].body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) and node.value.value.id == "N"}
        for name in SHARED_TYPES:
            self.assertEqual(aliases.get(name), name, "hcu_sglang/layers/moe/topk_source.py must take %s from the upstream module" % name)
            self.assertIsNotNone(dotted(self.upstream[module], name), "upstream %s has no %s" % (self.upstream_dir / "topk.py", name))

    def test_copy_reads_no_name_it_does_not_bind(self):
        for module, tree in self.copy.items():
            self.assertEqual(Bound(tree).unbound_loads(tree), [], "hcu_sglang/layers/moe/%s.py reads a name upstream renamed" % module)

    def test_copy_passes_only_what_its_own_callees_take(self):
        """SGLang 1.0 renamed a local of select_experts and the copy follows it; a keyword still has
        to name the callee's parameter. The callees are reached through names they were assigned
        to, so this follows the assignments"""
        for module, tree in self.copy.items():
            self.assertEqual(keyword_mismatches(tree), [],
                             "hcu_sglang/layers/moe/%s.py calls one of its own functions with an argument it does not take"
                             % module)


if __name__ == "__main__":
    unittest.main()
