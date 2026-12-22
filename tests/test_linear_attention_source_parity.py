# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The linear attention copies must be the host's methods plus the HCU lines, nothing else.

hcu_sglang/layers/attention/linear/kda_backend.py holds copies of methods of the host's KDA and hybrid-linear
backends; register_hooks() binds each into the host module's namespace (types.FunctionType(code, vars(module))), so
the copies read host names plain, and every KDA forward, hybrid-linear metadata build and MTP state commit runs
through them. hcu_sglang/speculative_kda.py and kda_replayssm.py are bound or called the same way; gdn_source.py
replaces the GDN backend's forward_decode. The copies were cut from SGLang v0.5.22; on a v1.0.0 host they read state
the host no longer keeps (mamba2_layer_cache, the per-slot replay ring) and kept the host's new state-slot and ring
code out. They are now rebuilt on the host's text, so this test pins what each copy may add (HCU_LINES) and what it
may leave out (HOST_LINES_DROPPED); a copy that drifts from its host by any other line turns this red, as does a
host parameter the copy no longer takes, a name a bound copy reads that neither the host module nor the plugin
binds, or one of the overrides the host now carries being declared or bound again.
"""

import ast
import builtins
import collections
import dis
import importlib
import textwrap
import types
import unittest
from pathlib import Path

KDA = "hcu_sglang/layers/attention/linear/kda_backend.py"
KDA_MODULE = "sglang.srt.layers.attention.linear.kda_backend"
HYB_MODULE = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
GDN_MODULE = "sglang.srt.layers.attention.linear.gdn_backend"
# copy (plugin file, qualname) -> the host method it replaces (host module, qualname)
COPIES = {
    (KDA, "_DispatcherMethods.__init__"): (KDA_MODULE, "KDAKernelDispatcher.__init__"),
    (KDA, "_KdaMethods.__init__"): (KDA_MODULE, "KDAAttnBackend.__init__"),
    (KDA, "_KdaMethods.init_forward_metadata"): (KDA_MODULE, "KDAAttnBackend.init_forward_metadata"),
    (KDA, "_KdaMethods.forward_decode"): (KDA_MODULE, "KDAAttnBackend.forward_decode"),
    (KDA, "_KdaMethods.forward_extend"): (KDA_MODULE, "KDAAttnBackend.forward_extend"),
    (KDA, "_KdaMethods.supports_prefill_graph_extend"):
        (KDA_MODULE, "KDAAttnBackend.supports_prefill_graph_extend"),
    (KDA, "_BaseMethods.__init__"): (HYB_MODULE, "MambaAttnBackendBase.__init__"),
    (KDA, "_BaseMethods._forward_metadata"): (HYB_MODULE, "MambaAttnBackendBase._forward_metadata"),
    (KDA, "_BaseMethods.init_forward_metadata_capture_cpu_graph"):
        (HYB_MODULE, "MambaAttnBackendBase.init_forward_metadata_capture_cpu_graph"),
    (KDA, "_BaseMethods._replay_metadata"): (HYB_MODULE, "MambaAttnBackendBase._replay_metadata"),
    (KDA, "_HybridMethods.forward"): (HYB_MODULE, "HybridLinearAttnBackend.forward"),
    (KDA, "_HybridMethods.update_mamba_state_after_mtp_verify"):
        (HYB_MODULE, "HybridLinearAttnBackend.update_mamba_state_after_mtp_verify"),
    ("hcu_sglang/layers/attention/linear/gdn_source.py", "forward_decode"): (GDN_MODULE, "GDNAttnBackend.forward_decode"),
    ("hcu_sglang/speculative_kda.py", "commit_mamba_states_after_verify"):
        ("sglang.srt.speculative.spec_utils", "commit_mamba_states_after_verify"),
    ("hcu_sglang/layers/attention/linear/kda_replayssm.py", "commit_kda_replayssm_after_verify"):
        ("sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode", "commit_kda_replayssm_after_verify"),
}

HCU_LINES = {
    "_DispatcherMethods.__init__": [
        "f\"verify_impl={getattr(self.verify_kernel, 'verify_impl_name', 'native')} \"",
    ],
    "_KdaMethods.__init__": [
        "self.hcu_kernel.configure_backends(decode_backend, prefill_backend, verify_backend)",
        "and envs.SGLANG_OPT_FUSED_KDA_VERIFY.get()",
        "else:",
        "from hcu_sglang.layers.attention.linear.kda_hcu import HcuKDAKernel",
        # #307: Kimi K3 / K3.1 keep a raw gate and beta on the state-routed runtime
        "hf = getattr(getattr(model_runner, \"model_config\", None), \"hf_config\", None)",
        "if not self.use_hcu_kda and self._can_fuse_accept_state(verify_backend):",
        "if self.use_hcu_kda:",
        "if self.use_hcu_kda:",
        "not self.use_hcu_kda",
        "self._kimi_raw_beta = getattr(hf, \"model_type\", None) in (\"kimi_k3\", \"kimi_k31\") and hasattr(self, \"state_layer_cache\")",
        "self.hcu_kernel = HcuKDAKernel()",
        "self.hcu_kernel = None",
        "self.kernel_dispatcher = None",
        "self.supports_ragged_verify_graph = False",
        "self.use_hcu_kda = self.req_to_token_pool.mamba_pool.use_hcu_kda",
        "super(KDAAttnBackend, self).__init__(model_runner)",
    ],
    "_KdaMethods.init_forward_metadata": [
        "and self.kernel_dispatcher.extend_kernel.uses_state_checkpoints",
        "and self.kernel_dispatcher.extend_kernel.wants_int64_query_start_loc",
        "self._translate_mamba_indices(forward_batch.mamba_track_indices)[",
        "self.kernel_dispatcher is not None",
        "self.kernel_dispatcher is not None",
        "super(KDAAttnBackend, self).init_forward_metadata(forward_batch)",
    ],
    "_KdaMethods.forward_decode": [
        ")",
        "if self.use_hcu_kda:",
        "layer, forward_batch, mixed_qkv, a, b, **kwargs",
        "qkv = _run_causal_conv1d_update(",
        "return self._hcu_forward_decode(",
        # #301: an empty batch (idle rank) gets a zero output instead of touching the state
        "empty_output = _maybe_empty_kda_output(forward_batch, mixed_qkv, layer)",
        "if empty_output is not None:",
        "return empty_output",
    ],
    "_KdaMethods.forward_extend": [
        ")",
        ")",
        ").transpose(0, 1)",
        ").transpose(0, 1)",
        ").transpose(0, 1)",
        "activation=\"silu\",",
        "activation=\"silu\",",
        "activation=\"silu\",",
        "cache_indices=cache_indices,",
        "cache_indices=cache_indices,",
        "cache_indices=cache_indices,",
        "conv_states=k_conv_state,",
        "conv_states=q_conv_state,",
        "conv_states=v_conv_state,",
        "else:",
        "else:",
        "has_initial_state = forward_batch.extend_prefix_lens > 0",
        "has_initial_state=has_initial_state,",
        "has_initial_state=has_initial_state,",
        "has_initial_state=has_initial_state,",
        "if _hcu_causal_conv1d_fn is not None:",
        "if layer.bias is not None:",
        "if self.use_hcu_kda:",
        "k = _run_causal_conv1d_fn(",
        "k,",
        "k_bias,",
        "k_conv_weight,",
        "layer, forward_batch, mixed_qkv, a, b, **kwargs",
        "q = _run_causal_conv1d_fn(",
        "q,",
        "q, k, v = mixed_qkv.transpose(0, 1).split(splits, dim=0)",
        "q_bias,",
        "q_bias, k_bias, v_bias = None, None, None",
        "q_bias, k_bias, v_bias = layer.bias.split(splits, dim=0)",
        "q_conv_state, k_conv_state, v_conv_state = conv_states.split(splits, dim=-2)",
        "q_conv_weight,",
        "q_conv_weight, k_conv_weight, v_conv_weight = layer.conv_weights.split(",
        "query_start_loc=query_start_loc,",
        "query_start_loc=query_start_loc,",
        "query_start_loc=query_start_loc,",
        "return self._hcu_forward_extend(",
        "seq_lens_cpu=forward_batch.extend_seq_lens_cpu,",
        "seq_lens_cpu=forward_batch.extend_seq_lens_cpu,",
        "seq_lens_cpu=forward_batch.extend_seq_lens_cpu,",
        "splits = [layer.q_dim, layer.k_dim, layer.v_dim]",
        "splits, dim=0",
        "v = _run_causal_conv1d_fn(",
        "v,",
        "v_bias,",
        "v_conv_weight,",
        # #301: an empty batch (idle rank) gets a zero output instead of touching the state
        "empty_output = _maybe_empty_kda_output(forward_batch, mixed_qkv, layer)",
        "if empty_output is not None:",
        "return empty_output",
    ],
    "_KdaMethods.supports_prefill_graph_extend": [
        # the HCU path runs its own kernel without a dispatcher
        "if self.kernel_dispatcher is None:",
        "return False",
    ],
    "_HybridMethods.forward": [
        # #301: GLM-5.3 may hand the linear branch a tuple on an idle batch
        "if isinstance(mixed_qkv, tuple):",
        "mixed_qkv = mixed_qkv[0]",
    ],
    "_BaseMethods.__init__": [
        "\"SGLANG_USE_FUSED_REPLAY_STATE_INDICES\", default=\"false\"",
        ")",
        ")",
        "):",
        "and get_bool_env_var(",
        # #301: the prepared variant reproduces the identity mapping only
        "and self._state_ids.read_v2p is None",
        "if (",
        "self._fused_replay_state_indices = fused_replay_state_indices",
        "self._fused_replay_state_indices = prepare_fused_replay_state_indices(",
        "self._fused_state_indices_ok",
        "self.device",
        "self.handoff_rows_list = []",
        "super(MambaAttnBackendBase, self).__init__()",
    ],
    "_BaseMethods._forward_metadata": [
        "_refresh_handoff_rows(self, bs, forward_batch.req_pool_indices)",
        "logical_mode = forward_batch.logical_forward_mode",
        # #301: an empty batch (bs == 0) gets empty metadata before the handoff refresh (#301 reaches the class
        # through its own alias of the metadata module; this copy, like the host's own returns, names it plain)
        "if bs == 0:",
        "return ForwardMetadata(",
        "query_start_loc=forward_batch.seq_lens.new_zeros(1, dtype=torch.int32),",
        "mamba_cache_indices=forward_batch.req_pool_indices.new_empty(0, dtype=torch.int32),",
        "logical_num_tokens=0,",
        ")",
        # #301: a layout only spec_info carries is read from there; a batch without the attribute gets the
        # evenly spaced one
        "ragged_layout = getattr(forward_batch, \"ragged_verify_layout\", None)",
        "if ragged_layout is None:",
        "ragged_layout = getattr(",
        "forward_batch.spec_info, \"ragged_verify_layout\", None",
        ")",
    ],
    "_BaseMethods.init_forward_metadata_capture_cpu_graph": [
        "_refresh_handoff_rows(self, bs, req_pool_indices)",
    ],
    "_BaseMethods._replay_metadata": [
        "_refresh_handoff_rows(self, bs, req_pool_indices, num_padding)",
        "mamba_indices = self._fused_replay_state_indices(",
        # #301: as in _forward_metadata
        "if ragged_verify_layout is None:",
        "ragged_verify_layout = getattr(spec_info, \"ragged_verify_layout\", None)",
    ],
    "_HybridMethods.update_mamba_state_after_mtp_verify": [
        ")",
        ")",
        ")",
        ")",
        ")",
        ")",
        ")",
        "_scatter_conv_windows(",
        "_scatter_track_rows(",
        "and handoff_rows is not None)",
        "commit.launch(",
        "committed = self.commit_handoff(",
        "disable_radix_cache=get_memory().disable_radix_cache,",
        "else:",
        "else:",
        "from hcu_sglang.layers.attention.linear.gdn_ssm_replay import commit",
        "from hcu_sglang.layers.attention.linear.kda_replayssm import (",
        "from sglang.srt.runtime_context import get_memory",
        "gdn_commit.fail_handoff(linear)",
        "gdn_commit.fail_handoff(linear)",
        "gdn_commit.resync_plain(",
        "handoff_active = (gdn_commit.step_was_handoff(linear)",
        "handoff_rows = None",
        "handoff_rows = req_pool_indices[:request_number]",
        "handoff_rows,",
        "if committed:",
        "if gdn_commit.enabled() and req_pool_indices is not None:",
        "if getattr(mamba_pool, \"gdn_ssm_replay\", False):",
        "if handoff_active and not replay_ok:",
        "if handoff_active:",
        "int(mamba_caches.intermediate_ssm.shape[2]), request_number,",
        "last_correct_step_indices,",
        "last_correct_step_indices,",
        "linear = self.linear_attn_backend",
        "linear,",
        "linear, handoff_rows, state_indices_tensor, mamba_caches,",
        "linear, mamba_caches, handoff_rows, last_correct_step_indices,",
        "mamba_caches, mamba_track_indices, mamba_steps_to_track,",
        "mamba_caches, state_indices_tensor, last_correct_step_indices",
        "mamba_pool, state_indices_tensor, last_correct_step_indices,",
        "mamba_steps_to_track,",
        "mamba_steps_to_track,",
        "mamba_track_indices,",
        "mamba_track_indices,",
        "mamba_track_indices, mamba_steps_to_track,",
        "replay_ok = gdn_commit.compensate_from_stash(",
        "return",
        "self._update_ple_state_after_mtp_verify(",
        "src_indices_raw,",
        "src_indices_raw,",
        "ssm_src_rows=handoff_rows,",
        "ssm_steps=gdn_commit.track_scatter_steps(linear),",
        "state_indices=state_indices_tensor,",
        "state_indices_tensor,",
        "use_hcu_kda=mamba_pool.use_hcu_kda,",
        # #301: GLM-5.3 parks the accept lengths for the next verify (deferred commit)
        "pending=getattr(mamba_pool, \"replayssm_pending\", None),",
    ],
    "forward_decode": [
        "if eligible and not _use_hcu_causal_conv1d:",
        "mixed_qkv = conv_update(",
    ],
    "commit_mamba_states_after_verify": [
        "from hcu_sglang.layers.attention.linear.kda_replayssm import (",
        "use_hcu_kda=mamba_pool.use_hcu_kda,",
        # #301: GLM-5.3 parks the accept lengths for the next verify (deferred commit)
        "pending=getattr(mamba_pool, \"replayssm_pending\", None),",
    ],
    "commit_kda_replayssm_after_verify": [
        ")",
        ")",
        "accept_lens=accept_lens,",
        "beta_cache=spec_state.replayssm_beta,",
        "checkpoint_state=spec_state.temporal,",
        "commit_hcu_kda(",
        "commit_kda_replayssm_spec_all_layers as commit_hcu_kda,",
        "else:",
        "from hcu_sglang.layers.attention.linear.kda_kernels.kda_replayssm_spec_decode import (",
        "g_cache=spec_state.replayssm_g,",
        "elif use_hcu_kda:",
        "mamba_steps_to_track=mamba_steps_to_track,",
        "mamba_track_indices=mamba_track_indices,",
        "null_block_id=null_block_id,",
        "rawk_cache=spec_state.replayssm_rawk,",
        "rawv_cache=spec_state.replayssm_rawv,",
        # #316: the HCU fold kernel takes the ring rows itself, so it runs under a request-level ring too
        "ring_indices=ring_indices,",
        "ssm_state_indices=state_batch_indices,",
        "use_hcu_kda: bool = False,",
        # #301: the deferred commit parks the accept lengths for the next verify; the ring guard of this
        # branch joins it (a request-level ring passed: the fold runs now, none deferred)
        "pending: torch.Tensor | None = None,",
        "from sglang.srt.environ import envs",
        "defer = (",
        "pending is not None",
        "and use_hcu_kda",
        "and envs.SGLANG_KDA_REPLAYSSM_DEFER_COMMIT.get()",
        "and envs.SGLANG_KDA_USE_TILELANG_VERIFY.get()",
        "and 2 <= L <= 8",
        "and mamba_track_indices is None",
        "and mamba_steps_to_track is None",
        "and ring_indices is None",
        ")",
        ")",
        ")",
        "if pending is not None and not defer:",
        "set_kda_replayssm_pending(",
        "pending, state_batch_indices.contiguous(), torch.zeros_like(accept_lens)",
        "if defer:",
        "set_kda_replayssm_pending(",
        "pending, state_batch_indices.contiguous(), accept_lens.contiguous()",
    ],
}

HOST_LINES_DROPPED = {
    "_DispatcherMethods.__init__": [],
    "_KdaMethods.__init__": [
        "envs.SGLANG_OPT_FUSED_KDA_VERIFY.get()",
        "if self._can_fuse_accept_state(verify_backend):",
        "super().__init__(model_runner)",
    ],
    "_KdaMethods.init_forward_metadata": [
        "forward_batch.mamba_track_indices[",
        "self.kernel_dispatcher.extend_kernel.uses_state_checkpoints",
        "self.kernel_dispatcher.extend_kernel.wants_int64_query_start_loc",
        "super().init_forward_metadata(forward_batch)",
    ],
    "_KdaMethods.forward_decode": [
        "qkv = causal_conv1d_update(",
    ],
    "_KdaMethods.forward_extend": [],
    "_KdaMethods.supports_prefill_graph_extend": [],
    "_BaseMethods.__init__": [
        "super().__init__()",
    ],
    "_BaseMethods._forward_metadata": [
        "ragged_layout = forward_batch.ragged_verify_layout",
    ],
    "_BaseMethods.init_forward_metadata_capture_cpu_graph": [],
    "_BaseMethods._replay_metadata": [
        "mamba_indices = fused_replay_state_indices(",
    ],
    "_HybridMethods.forward": [],
    "_HybridMethods.update_mamba_state_after_mtp_verify": [
        "from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (",
    ],
    "forward_decode": [
        "if eligible:",
        "mixed_qkv = causal_conv1d_update(",
    ],
    "commit_mamba_states_after_verify": [
        "from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (",
    ],
    "commit_kda_replayssm_after_verify": [],
}

# written by HCU alone; the host has no counterpart to compare against (init_cuda_graph_state and
# _precompile_tilelang_verify are #301's: the first calls the base method through super() and precompiles, the
# second is new)
HCU_ONLY = {
    "_KdaMethods._hcu_forward_decode",
    "_KdaMethods._hcu_forward_extend",
    "_KdaMethods.init_cuda_graph_state",
    "_KdaMethods._precompile_tilelang_verify",
    "_HybridMethods.commit_handoff",
}
# copies of v0.5.22 that the v1.0.0 host carries itself: no longer declared in the plugin, no longer bound
# (HybridLinearAttnBackend.forward is back among the copies: #301 gave it a line of its own)
NOT_BOUND = {
    "HybridLinearAttnBackend.get_indexer_metadata",
    "HybridLinearAttnBackend.init_forward_metadata_capture_cpu_graph",
}
# gdn_source.py wraps the host method instead of copying it: its parameters must still take everything the host
# method takes (after `original`, for the AROUND hook)
WRAPPERS = {
    "forward_extend": ("GDNAttnBackend.forward_extend", False),
    "_convolve_prefill": ("GDNAttnBackend._convolve_prefill", True),
}
HCU_ONLY_PARAMETER = {"commit_kda_replayssm_after_verify": "use_hcu_kda"}


def plugin_root_of(path):
    """The tree root of a plugin file: the first parent directory that holds the hcu_sglang package."""
    return next(p for p in Path(path).resolve().parents if (p / "hcu_sglang").is_dir())


def source_of(path, qualname):
    """Dedented source of a function or a class method a file declares."""
    text = Path(path).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == qualname.split(".")[0])
    for attr in qualname.split(".")[1:]:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == attr)
    lines = text.splitlines()
    start = min([d.lineno for d in node.decorator_list] + [node.lineno])
    return textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))


def lines_of(text):
    """Non-blank, non-comment lines of a method."""
    return collections.Counter(s for s in (line.strip() for line in text.splitlines()) if s and not s.startswith("#"))


def parameters_of(source):
    args = ast.parse(source).body[0].args
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    names.update(a.arg for a in (args.vararg, args.kwarg) if a)
    return names


def module_bound_names(path):
    """Names a module binds at module level, conditional imports included; what its functions and
    classes bind in their own scopes is not among them."""
    names = set()

    def visit(statements):
        for node in statements:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)  # the statement binds the name; the body is another scope
            elif isinstance(node, ast.ImportFrom):
                names.update(a.asname or a.name for a in node.names)
            elif isinstance(node, ast.Import):
                names.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            elif isinstance(node, (ast.AnnAssign, ast.For, ast.AsyncFor)):
                if node.target is not None:
                    names.update(n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if item.optional_vars is not None:
                        names.update(n.id for n in ast.walk(item.optional_vars) if isinstance(n, ast.Name))
            # the branches of a module-level if, try or with are module level too
            for field in ("body", "orelse", "finalbody"):
                if isinstance(getattr(node, field, None), list):
                    visit(getattr(node, field))
            for handler in getattr(node, "handlers", None) or []:
                visit(handler.body)

    visit(ast.parse(Path(path).read_text(encoding="utf-8")).body)
    return names


def required_globals(code):
    """Global names a code object loads, nested code included: what kda_backend._bind() demands."""
    names = {op.argval for op in dis.get_instructions(code) if op.opname == "LOAD_GLOBAL"}
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= required_globals(constant)
    return names


class LinearAttentionCopyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import hcu_sglang.layers.attention.linear.kda_backend as kda_backend
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.layers.attention.linear.kda_backend cannot be imported: %s" % exc)
        cls.kda_file = Path(kda_backend.__file__).resolve()
        cls.plugin_root = plugin_root_of(cls.kda_file)
        cls.copy = {}
        for (path, qualname), (host_module, host_qualname) in COPIES.items():
            # read both from their files: hooks already applied in this process would hand back the copy itself
            cls.copy[qualname] = (source_of(cls.plugin_root / path, qualname), source_of(importlib.import_module(host_module).__file__, host_qualname))

    def bound(self):
        """Plugin class methods ("_KdaMethods.forward_decode") register_hooks() binds into a host class."""
        tree = ast.parse(self.kda_file.read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks")
        bound = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List)):
                names = {e.elts[0].value for e in node.iter.elts}
                for call in ast.walk(node):
                    # _bind(vars(_KdaMethods)[name], K, K.KDAAttnBackend, name, decorators)
                    arg = call.args[0] if isinstance(call, ast.Call) and call.args else None
                    if isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Call) and arg.value.func.id == "vars":
                        bound |= {"%s.%s" % (arg.value.args[0].id, name) for name in names}
        return bound

    def test_every_copy_is_the_host_method_plus_its_hcu_lines(self):
        for (path, qualname), _ in COPIES.items():
            with self.subTest(copy=qualname):
                copy, host = self.copy[qualname]
                self.assertEqual(lines_of(copy) - lines_of(host), collections.Counter(HCU_LINES[qualname]))
                self.assertEqual(lines_of(host) - lines_of(copy), collections.Counter(HOST_LINES_DROPPED[qualname]))

    def test_the_tables_name_exactly_the_copies(self):
        self.assertEqual(set(HCU_LINES), {qualname for _, qualname in COPIES})
        self.assertEqual(set(HOST_LINES_DROPPED), set(HCU_LINES))

    def test_every_host_parameter_is_still_accepted(self):
        for qualname in HCU_LINES:
            with self.subTest(copy=qualname):
                copy, host = self.copy[qualname]
                extra = {HCU_ONLY_PARAMETER[qualname]} if qualname in HCU_ONLY_PARAMETER else set()
                self.assertLessEqual(parameters_of(host), parameters_of(copy) - extra)

    def test_register_hooks_binds_exactly_the_declared_copies(self):
        declared = {qualname for (path, qualname) in COPIES if path == KDA} | HCU_ONLY
        self.assertEqual(self.bound(), declared)

    def test_the_overrides_the_host_carries_are_neither_declared_nor_bound(self):
        host = importlib.import_module(HYB_MODULE)
        for qualname in NOT_BOUND:
            with self.subTest(method=qualname):
                self.assertNotIn(qualname, self.bound())
                self.assertTrue(hasattr(getattr(host, qualname.split(".")[0]), qualname.split(".")[1]))
        tree = ast.parse(self.kda_file.read_text(encoding="utf-8"))
        declared = {(n.name, m.name) for n in tree.body if isinstance(n, ast.ClassDef) for m in n.body if isinstance(m, ast.FunctionDef)}
        for qualname in NOT_BOUND | {"Mamba2Metadata.prepare_mixed"}:
            self.assertNotIn(qualname.split(".")[1], {m for c, m in declared if c in ("_HybridMethods", "_MetadataMethods")})
        self.assertNotIn("_MetadataMethods", {c for c, _ in declared})

    def test_every_global_the_bound_copies_read_is_bound(self):
        """What _bind() demands, checked before it runs: the host modules, the plugin module and builtins."""
        available = module_bound_names(self.kda_file) | set(dir(builtins))
        for module in (KDA_MODULE, HYB_MODULE):
            available |= module_bound_names(importlib.import_module(module).__file__)
        module = compile(self.kda_file.read_text(encoding="utf-8"), str(self.kda_file), "exec")
        for qualname in sorted(self.bound()):
            class_name, name = qualname.split(".")
            with self.subTest(copy=qualname):
                cls = next(c for c in module.co_consts if isinstance(c, types.CodeType) and c.co_name == class_name)
                code = next(c for c in cls.co_consts if isinstance(c, types.CodeType) and c.co_name == name)
                self.assertEqual(sorted(required_globals(code) - available), [])
        speculative = compile((self.plugin_root / "hcu_sglang/speculative_kda.py").read_text(encoding="utf-8"), "speculative_kda.py", "exec")
        code = next(c for c in speculative.co_consts if isinstance(c, types.CodeType) and c.co_name == "commit_mamba_states_after_verify")
        available |= module_bound_names(importlib.import_module("sglang.srt.speculative.spec_utils").__file__)
        self.assertEqual(sorted(required_globals(code) - available), [])

    def test_the_gdn_wrappers_still_take_what_the_host_methods_take(self):
        import hcu_sglang.layers.attention.linear.gdn_source as gdn_source

        host_file = importlib.import_module(GDN_MODULE).__file__
        for name, (host_qualname, has_original) in WRAPPERS.items():
            with self.subTest(wrapper=name):
                params = parameters_of(source_of(gdn_source.__file__, name)) - ({"original"} if has_original else set())
                self.assertLessEqual(parameters_of(source_of(host_file, host_qualname)), params)

    def test_the_kda_fold_commit_passes_its_hcu_flag_and_the_host_ring(self):
        for qualname in ("_HybridMethods.update_mamba_state_after_mtp_verify", "commit_mamba_states_after_verify"):
            self.assertIn("use_hcu_kda=mamba_pool.use_hcu_kda,", self.copy[qualname][0])
            self.assertIn("ring_indices=ring_indices,", self.copy[qualname][0])
        fold = self.copy["commit_kda_replayssm_after_verify"][0]
        self.assertIn("elif use_hcu_kda:", fold)
        self.assertIn("and ring_indices is None", fold)
        # #316: the HCU fold kernel is given the ring rows, as the host text's fold is
        self.assertEqual(fold.count("ring_indices=ring_indices,"), 2)


if __name__ == "__main__":
    unittest.main()
