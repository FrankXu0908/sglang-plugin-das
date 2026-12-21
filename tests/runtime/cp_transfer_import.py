import ast,pathlib,types,unittest
from sglang.test.test_utils import CustomTestCase
from sglang.srt.disaggregation.base.conn import StateType
from hcu_sglang.disaggregation_glm5 import around_send_extra
from hcu_sglang.mem_cache.hcu_v4_pool import DeepSeekV4TokenToKVPool
from hcu_sglang.mem_cache.cp_cache_layer_split.transfer import match_transfer_entries

ROOT=pathlib.Path(__file__).resolve().parents[2]

class TestCPTransferImport(CustomTestCase):
    def pool(self,kv,states):
        p=object.__new__(DeepSeekV4TokenToKVPool)
        p._unified_kv=False;p.requires_descriptor_matched_transfer=True
        p.request_window = None
        p.get_kv_transfer_layout=lambda:list(kv)
        p.get_state_transfer_layout=lambda:list(states)
        p.get_request_state_transfer_layout=lambda:[]
        return p

    def invoke(self,name,pool,draft,args):
        s=(ROOT/('hcu_sglang/disagg/'+name+'.py')).read_text()
        method=next(x for x in ast.walk(ast.parse(s)) if isinstance(x,ast.FunctionDef) and x.name=='_init_kv_manager')
        branch=next(x for x in method.body if isinstance(x,ast.If) and any(isinstance(y,ast.ImportFrom) and y.module and y.module.endswith('cp_cache_layer_split.transfer') for y in ast.walk(x)))
        module=next(y.module for y in ast.walk(branch) if isinstance(y,ast.ImportFrom))
        self.assertEqual(module,'hcu_sglang.mem_cache.cp_cache_layer_split.transfer')
        ns={'self':types.SimpleNamespace(token_to_kv_pool=pool,draft_token_to_kv_pool=draft),'DeepSeekV4TokenToKVPool':DeepSeekV4TokenToKVPool,'draft_kv_pool':draft,'kv_args':args}
        exec(compile(ast.Module(body=[branch],type_ignores=[]),'<actual_'+name+'_init_kv_manager_CP_branch>','exec'),ns)

    def test_both_public_caller_branches(self):
        for name in ('prefill','decode'):
            for with_draft in (False,True):
                p=self.pool([('c4',3),('c128',9)],[('swa',1)])
                draft=self.pool([('c4',0)],[('swa',0)]) if with_draft else None
                args=types.SimpleNamespace(kv_data_ptrs=[10,20]+([30] if draft else []),kv_item_lens=[64,128]+([64] if draft else []),state_types=[StateType.SWA]+([StateType.SWA] if draft else []),state_data_ptrs=[[40]]+([[50]] if draft else []))
                self.invoke(name,p,draft,args)
                self.assertTrue(args.cp_cache_layer_split)
                self.assertEqual(args.v4_transfer_metadata['kv'],[('c4',3),('c128',9)]+([('draft_c4',0)] if draft else []))
                self.assertEqual(args.v4_transfer_metadata['states'],[[('swa',1)]]+([[('draft_swa',0)]] if draft else []))
                self.assertEqual(match_transfer_entries(args.v4_transfer_metadata['kv'],list(reversed(args.v4_transfer_metadata['kv'])),args.kv_item_lens,list(reversed(args.kv_item_lens))),[(i,len(args.kv_item_lens)-1-i) for i in range(len(args.kv_item_lens))])

    def test_invalid_descriptor_rejected(self):
        for name in ('prefill','decode'):
            p=self.pool([('c4',3)],[('swa',1)])
            args=types.SimpleNamespace(kv_data_ptrs=[10,20],kv_item_lens=[64,128],state_types=[StateType.SWA],state_data_ptrs=[[40]])
            with self.assertRaisesRegex(RuntimeError,'KV transfer descriptors'):self.invoke(name,p,None,args)

    def test_prefill_draft_state_registration_by_rank(self):
        source = ROOT / "hcu_sglang/disagg/prefill.py"
        method = next(
            node for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef) and node.name == "_init_kv_manager"
        )
        variables = {
            "layer_shard_enabled", "layer_shard_rank", "layer_shard_size",
            "cp_cache_layer_split", "needs_dsv41_draft_swa", "transfer_draft_cache",
        }
        statements = [
            stmt for stmt in method.body if isinstance(stmt, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in variables for target in stmt.targets)
        ]
        decision = compile(ast.Module(body=statements, type_ignores=[]), str(source), "exec")
        for model_type, algorithm, cp_rank, pp_rank, expected in (
            ("deepseek_v41", "DSPARK", 0, 1, True),
            ("deepseek_v41", "DSPARK", 7, 1, True),
            ("deepseek_v41", "DSPARK", 0, 0, False),
            ("deepseek_v41", None, 0, 1, False),
            ("glm_moe_dsa", "NEXTN", 0, 1, False),
            ("glm_moe_dsa", "NEXTN", 7, 1, True),
        ):
            with self.subTest(model=model_type, algorithm=algorithm, cp_rank=cp_rank, pp_rank=pp_rank):
                pool = self.pool([], []) if model_type == "deepseek_v41" else types.SimpleNamespace(
                    requires_descriptor_matched_transfer=True
                )
                pool.cp_size, pool.cp_rank = 8, cp_rank
                scheduler = types.SimpleNamespace(
                    server_args=types.SimpleNamespace(speculative_algorithm=algorithm),
                    model_config=types.SimpleNamespace(hf_text_config=types.SimpleNamespace(model_type=model_type)),
                )
                namespace = {
                    "self": types.SimpleNamespace(
                        token_to_kv_pool=pool, pp_size=2, pp_rank=pp_rank, scheduler=scheduler
                    ),
                    "DeepSeekV4TokenToKVPool": DeepSeekV4TokenToKVPool,
                }
                exec(decision, namespace)
                self.assertIs(namespace["transfer_draft_cache"], expected)

    def test_mooncake_extra_hook_forwards_dsa_chunk(self):
        from hcu_sglang.disagg.protocol import StateType as WireStateType

        state_types = [WireStateType.MAMBA, WireStateType.DSA]
        info = types.SimpleNamespace(
            dst_attn_tp_size=1,
            dst_state_types=state_types,
            dst_state_dim_per_tensor=[[8], []],
        )
        chunk = object()

        def send_extra(manager, req, indices, executor, info, *, dsa_chunk=None):
            return indices, dsa_chunk

        for glm_cp, cp_rank, layer_split, indices, expected in (
            (False, 7, False, None, (None, chunk)),
            (True, 0, False, [[1], [2]], ([[1], [2]], chunk)),
            (True, 7, False, [[1], [2]], ([[1], None], None)),
            (True, 7, True, None, (None, chunk)),
        ):
            with self.subTest(glm_cp=glm_cp, cp_rank=cp_rank, layer_split=layer_split):
                manager = types.SimpleNamespace(
                    _hcu_glm_cp_state=glm_cp,
                    _hcu_glm_layer_split=layer_split,
                    attn_cp_rank=cp_rank,
                    kv_args=types.SimpleNamespace(
                        state_types=state_types, state_dim_per_tensor=[[2], []]
                    ),
                )
                self.assertEqual(
                    around_send_extra(
                        send_extra, manager, None, indices, None, info, dsa_chunk=chunk
                    ),
                    expected,
                )


if __name__=='__main__':unittest.main()
