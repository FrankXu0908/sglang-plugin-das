# hcu_sglang 开发迁移记录

> **本文用途**：持续记录本仓 `hcu_sglang` 每次代码迁移或开发完成的步骤、提交范围、实际验证与未完成条件。2026-10-28 起，本仓从仅维护方法推进到同时维护运行时代码；早期方法库限制不再禁止当前包落地。

## 时间索引

开发与验证记录按日期从早到晚排列；同一天沿用原记录顺序，未提供具体时刻的条目不推定先后。跨日执行的历史记录按起始日期归档，保留原文中的实际执行日期与验证边界。
两份早期独立开发记录已全文收录。历史结果不代表当前代码已重新验证。

2026 年 10 月已切分归档至 [hcu-sglang-development-202610.md](hcu-sglang-development-202610.md)：

- [2026-10-26：V3 实施与验证](hcu-sglang-development-202610.md#2026-10-26-v3-2026-10-26-实施与验证记录)
- [2026-10-27：方法库导览与统一入口](hcu-sglang-development-202610.md#2026-10-27-v3-方法库导览与统一任务入口实施记录)
- [2026-10-28：运行时代码迁入](hcu-sglang-development-202610.md#2026-10-28-运行时代码迁入与入口验证)
- [2026-10-29：继续迁移与四卡验证](hcu-sglang-development-202610.md#6-2026-10-29-分阶段继续迁移)
- [2026-10-30：后端与模型路径同步](hcu-sglang-development-202610.md#20-2026-10-30-dsa-indexer-当前-hcu-producerconsumer-同步)

2026 年 11 月（当前卷）：

- [2026-11-01：分支迁移与八卡验证](#35-2026-11-01-rmsnormgemma-hcu-分支继续迁移)
- [2026-11-02：DAS 分支逻辑对齐](#das-分支逻辑对齐2026-11-02)
- [2026-11-12：PD prefill inflight 队列 rank 一致性](#2026-11-12-pd-prefill-inflight-队列-rank-一致性)
- [2026-11-04：Qwen4-Exp W4A8 与 INT8 PLE](#2026-11-04-qwen4-exp-w4a8-与-int8-ple-适配)
- [2026-11-04：HCU MHA KV 单流构造试验](#2026-11-04-hcu-mha-kv-单流构造试验)
- [2026-11-04：GDN 投影单流构造试验](#2026-11-04-gdn-投影单流构造试验)
- [2026-11-04：KV 与 GDN 单流提交验证](#2026-11-04-kv-与-gdn-单流提交验证)
- [2026-11-19：静态 LPLB 产物校验](#2026-11-19-静态-lplb-产物校验)

- [2026-11-12：PD prefill inflight 队列 rank 一致性](#2026-11-12-pd-prefill-inflight-队列-rank-一致性)
- [2026-11-19：Qwen Gemma RMSNorm 与动态 INT8 量化融合](#2026-11-19-qwen-gemma-rmsnorm-与动态-int8-量化融合)
- [2026-11-19：GLM-5.3 Channel FP8 基础运行时](#2026-11-19-glm-53-channel-fp8-基础运行时)
- [2026-11-18：GLM-5.3 FP8 absorb BMM 分发对齐](#2026-11-18-glm-53-fp8-absorb-bmm-分发对齐)
- [2026-11-19：DeepEP 清理接口兼容](#2026-11-19-deepep-清理接口兼容)
- [2026-11-19：GLM-5.3 FP8 稳态 prefill 优化](#2026-11-19-glm-53-fp8-稳态-prefill-优化)
- [2026-11-24：gfx938 Qwen Add、Gemma RMSNorm 与 FP8 量化融合](#2026-11-24-gfx938-qwen-addgemma-rmsnorm-与-fp8-量化融合)
- [2026-11-24：gfx938 Qwen SiLU mul 与 FP8 量化融合](#2026-11-24-gfx938-qwen-silu-mul-与-fp8-量化融合)
- [2026-11-20：gfx938 Qwen attention 门控与 FP8 量化融合](#2026-11-20-gfx938-qwen-attention-门控与-fp8-量化融合)

- [2026-11-20：gfx938 Qwen GDN 门控归一化与 FP8 量化融合](#2026-11-20-gfx938-qwen-gdn-门控归一化与-fp8-量化融合)
- [2026-11-19：DeepSeek-V4 TopK v2 JIT](#2026-11-19-deepseek-v4-topk-v2-jit)
- [2026-12-08：PD aux 单发送者（默认关闭）](#2026-12-08-pd-aux-单发送者默认关闭)
- [2026-11-19：DeepSeek-V4 compression JIT](#2026-11-19-deepseek-v4-compression-jit)
- [2026-11-20：DeepSeek-V4 PD transfer import](#2026-11-20-deepseek-v4-pd-transfer-import)
- [2026-11-20：Qwen-Image 2.1 四卡 Ulysses 直收](#2026-11-20-qwen-image-21-四卡-ulysses-直收)
- [2026-11-23：Qwen-Image 2.1 Ulysses 直收 PR 同步](#2026-11-23-qwen-image-21-ulysses-直收-pr-同步)
- [2026-11-24：Qwen-Image 2.1 Ulysses 直收 release 更新](#2026-11-24-qwen-image-21-ulysses-直收-release-更新)
- [2026-11-24：Diffusion FP8 W8A16 回退](#2026-11-24-diffusion-fp8-w8a16-回退)

- [2026-11-24：MiniMax H3 FA 后端透传](#2026-11-24-minimax-h3-fa-后端透传)
- [2026-11-25：MiniMax H3 DiT 上游 QK Norm + RoPE](#2026-11-25-minimax-h3-dit-上游-qk-norm--rope)
- [2026-11-25：MiniMax H3 DiT 独立 Q/K RMSNorm](#2026-11-25-minimax-h3-dit-独立-qk-rmsnorm)
- [2026-11-25：MiniMax H3 DiT BF16 AdaLN 融合](#2026-11-25-minimax-h3-dit-bf16-adaln-融合)
- [2026-11-25：MiniMax H3 compressed FP32 AdaLN 融合](#2026-11-25-minimax-h3-compressed-fp32-adaln-融合)
- [2026-11-25：MiniMax H3 通用 partial RoPE](#2026-11-25-minimax-h3-通用-partial-rope)
- [2026-11-25：MiniMax H3 上游 Attention 后端选择](#2026-11-25-minimax-h3-上游-attention-后端选择)
- [2026-11-26：MiniMax H3 有序 Lightop INT8 GEMM](#2026-11-26-minimax-h3-有序-lightop-int8-gemm)
- [2026-11-26：MiniMax H3 Lightop 整投影直返](#2026-11-26-minimax-h3-lightop-整投影直返)
- [2026-11-26：MiniMax H3 AdaLN 与 fc1 INT8 行量化](#2026-11-26-minimax-h3-adaln-与-fc1-int8-行量化)
- [2026-11-26：MiniMax H3 AdaLN 与 dense QKV INT8 行量化](#2026-11-26-minimax-h3-adaln-与-dense-qkv-int8-行量化)
- [2026-11-26：MiniMax H3 SwiGLU 与 fc2 INT8 行量化](#2026-11-26-minimax-h3-swiglu-与-fc2-int8-行量化)

2026 年 12 月：

- [2026-12-01：MiniMax H3 HTTP Spectrum 采样参数](#2026-12-01-minimax-h3-http-spectrum-采样参数)
- [2026-12-01：SGLang v0.5.23 的 DSA 缓存导入兼容](#2026-12-01-sglang-v0523-的-dsa-缓存导入兼容)
- [2026-12-03 Qwen GDN LoRA 0.5.22 回移](#2026-12-03-qwen-gdn-lora-0522-回移)
- [2026-12-08 Qwen4-35B BF16 PLE 主机内存分配](#2026-12-08-qwen4-35b-bf16-ple-主机内存分配)
- [2026-12-17 Qwen4 正式 checkpoint 移植到 SGLang 1.0.0 发版线](#2026-12-17-qwen4-正式-checkpoint-移植到-sglang-100-发版线)
- [2026-12-17 Qwen3.8 Flash Next Mixed W4A8 适配 SGLang 1.0.0](#2026-12-17-qwen38-flash-next-mixed-w4a8-适配-sglang-100)
- [2026-12-17 Qwen3.8 W4A8 在 gfx938 上的 QSA 和 PD](#2026-12-17-qwen38-w4a8-在-gfx938-上的-qsa-和-pd)

- [2026-12-17 Qwen3-8B 单卡适配](#2026-12-17-qwen3-8b-单卡适配)
- [2026-12-17 Qwen3 MoE、双卡与图文回归](#2026-12-17-qwen3-moe双卡与图文回归)
- [2026-12-17 DeepSeek-V4.1 Flash 1017 的 IFB 和 PD 分离适配](#2026-12-17-deepseek-v41-flash-1017-的-ifb-和-pd-分离适配)
- [2026-12-18 DeepSeek-V4.1 的 CP8 分层预填充](#2026-12-18-deepseek-v41-的-cp8-分层预填充)
- [2026-12-17 SGLang 1.0.0 的 GLM 分离与 KVStorage](#2026-12-17-sglang-100-的-glm-分离与-kvstorage)
- [2026-12-18 Qwen4-35B BF16 PLE 启动默认值](#2026-12-18-qwen4-35b-bf16-ple-启动默认值)

- [2026-12-18 DSA backend get_schedule 1.0.0 兼容](#2026-12-18-dsa-backend-get_schedule-100-兼容)

- [2026-12-18 DSA backend mixed_chunk_enabled 1.0.0 兼容](#2026-12-18-dsa-backend-mixed_chunk_enabled-100-兼容)

- [2026-12-18 DSA backend Q8KV8 env 1.0.0 兼容](#2026-12-18-dsa-backend-q8kv8-env-100-兼容)

- [2026-12-21 HCU current_dsa Indexer 禁用 CUDA 专属融合路径](#2026-12-21-hcu-current_dsa-indexer-禁用-cuda-专属融合路径)

- [2026-12-22 GLM-5.3-Flash 整数量化的 DeepEP runner](#2026-12-22-glm-53-flash-整数量化的-deepep-runner)

- [2026-12-22 采样惩罚与投机验证](#2026-12-22-采样惩罚与投机验证)

- [2026-12-22 HCU LayerSplit 线性 FP8 Index-K 缓存读写对齐](#2026-12-22-hcu-layersplit-线性-fp8-index-k-缓存读写对齐)

- [2026-12-22 Qwen4 共享专家输入精度](#2026-12-22-qwen4-共享专家输入精度)

- [2026-12-22 SGLang 1.0.0 多 HTTP worker 量化校验](#2026-12-22-sglang-100-多-http-worker-量化校验)

- [2026-12-23 DeepSeek V4 NextN 草稿权重加载](#2026-12-23-deepseek-v4-nextn-草稿权重加载)

- [2026-12-23 GLM-5.2 INT4 AITER DeepEP 捕图修复](#2026-12-23-glm-52-int4-aiter-deepep-捕图修复)

- [2026-12-25 MiniMax-M3 PR 基线核对与复验边界](#2026-12-25-minimax-m3-pr-基线核对与复验边界)

- [2026-12-24 DeepSeek V4 NextN 草稿图捕获](#2026-12-24-deepseek-v4-nextn-草稿图捕获)

- [2026-12-24 DeepSeek V4 MegaMoE 启动预分配](#2026-12-24-deepseek-v4-megamoe-启动预分配)

- [2026-12-24 跨 DP Decode Graph 准入与 DeepEP 状态](#2026-12-24-跨-dp-decode-graph-准入与-deepep-状态)

- [2026-12-28 DeepSeek-V4.1 单机 DP8 与 CP8 的 MegaMoE 视觉输入](#2026-12-28-deepseek-v41-单机-dp8-与-cp8-的-megamoe-视觉输入)

- [附录：布局、操作方式与汇总](#附录布局操作方式与汇总)

两份早期独立开发记录已全文收录（卷内同链）。历史结果不代表当前代码已重新验证。

## 2026-11-26 GLM-5.3 IFB Draft seed 槽位转换

GLM-5.3 Channel FP8 的 IFB 初始 Draft Prefill 开启 seed 复用时，fused RAGGED TopK 记录拼接 KV 中的位置，首轮 fused PAGED Draft Decode 使用本地 KV 槽位。在 NextN 发布并选出每请求的 seed 行后，使用现有 DSA 后端逻辑转换 capture buffer。保留原 Prefill TopK 和正常 Draft Extend 的 PAGED 结果。

200Ki@97% c4 的原配置已定位故障在首轮 Draft Decode 消费 seed 时。槽位转换后的同输入复验中，TP0–7 都执行转换，四条请求各返回 16 token 和 198656 cached tokens，VMFault 计数为 0。双开关配置的完整调用核验和端到端精度待测。

---

## 35. 2026-11-01 RMSNorm/Gemma HCU 分支继续迁移

继续执行 plugin-v3-1028，输入仍为固定 official `baa9befa` 与 DAS `15c7204b`。从当前干净 `b97b4d9` 开始，本轮只做本地提交，不推送。dev34 的八卡 Qwen3-235B 验证与本轮 dev35 代码验收分别记录，不把隔离旧 wheel 的结果归给新代码。

原插件 RMSNorm 在 residual 非空时直接调用 native；当前 DAS 明确进入 LightOp `fused_add_rms_norm_opt`，保留实际 residual 原地更新和 post-residual 的独立张量语义。本轮迁入该完整 HIP 方法，并将当前 Gemma HIP 方法、显式 `forward_with_lightop_fp8_quant` 与其 vLLM ABI 辅助函数放入 owned `norm_current`；只限定官方 provider 全局名、函数命名和惰性 vendor 导入。AITER Gemma 优先级、`1 + weight` 缓冲、batch-invariant、FP8 门控与 `(quantized, residual)` 返回结构沿用来源。非 HCU 保留传入 original，不改官方文件，也不动态导入 DAS。

[源码对照](hcu-sglang-development.md#历史-json-快照)（`hcu-norm-source-alignment.json`） 固定源文件哈希和五个选择定义；去除导入限定并规范化抽取 docstring 缩进后 AST 相同。这只证明选择的方法，不能证明整个 layernorm 文件已迁移。全文件处置保持 in_progress；AR/RMSNorm 的通信组与 per-group quant 融合仍需独立处理。

`tests/runtime/norm_current.py` 在指定容器内通过六项 CPU 回归，真实公共 RMSNorm/Gemma 类、注册与 forward 调用保留，昂贵 LightOp kernel 用可观察数学夹具替代。覆盖非连续输入、融合分支命中、residual/post-residual 存储语义、batch-invariant、Gemma 权重加载/AITER 优先级、FP8 carrier/gate 与非 HCU original 委托；不据此宣称 vendor GPU 数学、Graph 或模型精度通过。当前准备版本 dev35、Hook 合同 386 项，产物和完整运行验证结果待本次执行后补充。原始日志位于本次 ignored `artifacts/plugin-v3-1028-20261101/`。


本阶段实际结果：dev35 wheel SHA256 `4dabfc1963c943b625de840a17c70a83eb2aab29e5ceb840ac11cd043839e35a`；575 个包文件与源码及隔离安装相同。隔离 wheel 严格加载 386/386 项 Hook、3 个具名 seam，软错误和旧包导入为空；72 项仓库 unittest、6 项公共入口 CPU 回归通过。

`tests/runtime/norm_current_gpu.py` 使用真实 gfx938/HCU LightOp 数学，3 项通过：BF16/FP16 RMSNorm 的 plain/residual/post-residual/非连续输入与 FP32 参考，BF16 Gemma plain/fused 与 `1 + weight` 参考，以及 RMSNorm residual 的 Graph 捕获和两次不同输入 replay。未使用 kernel stub、未修改生产容差；这些仅证明该测试的形状和分支，不代表 Gemma FP8 opt-in 分支或整模型已通过。完整 MiniMax 八卡服务已用该隔离 dev35 wheel 启动，结果在后续验证记录补充。

## 36. 2026-11-01 原八卡配方 Qwen3-235B 验收

在八张卡均空闲时，按 cookbook 固定 `e91f05fe` 的 Qwen3-235B-A22B-Instruct-2507 / BW1100 / SGLang0.5.18 单机配方运行固定官方0.5.22 + 隔离 plugin dev34。保留 TP8、fa3、page64、内存比例0.85、默认上下文/KV 和默认 Graph，没有沿用四卡 bounded smoke 的容量限制；只使用本地只读权重、任务 loopback 端口及既有离线 Rust/缓存配置。

运行 `qwen3-235b-instruct-tp8-dev34-20261101-attempt1` 于 00:02:07–00:13:40 完成。六个算术/中文/英文/阅读/代码/重复请求的 HTTP200、模型身份、完整最终答案和正常 stop 均通过；默认 Graph 捕获从 batch512 开始。结束时自有进程为空、端口关闭。对提交 `b97b4d9`、实际 dev34 wheel 与隔离安装的574个包文件重新逐字节核验一致。

[可提交验收摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-qwen3-validation-20261101.json`） 保存 cookbook 来源、版本、wheel与响应哈希、每个实际最终答案和清理结果；原始日志/请求/响应继续留在用户指定 test-model/runs 目录。该结果证明 dev34 的八卡短请求配方，不是数据集精度、吞吐、全 DAS 功能等价，也不归因于本阶段 dev35。

## 37. 2026-11-01 归一化通信组与量化 handoff

dev36 将固定 DAS 的两个 communication_op fused norm 入口和两个 layernorm AR/norm/quant helper 接入本仓，按 `tp` / `attn_tp` / `moe_tp` 选择真实 coordinator，不能把 MoE EP 大小当作 MoE TP 大小，也不能在选定 attention/MoE 组后退回全 TP 组。计算 AITER 开关与 communicator 融合开关分开，融合拒绝时仅在来源规定的组上归约一次；post-residual 只加一次。

量化路径保留 FP8 tensor/scale 和可选 BF16 side output、bpreshuffle 的 transpose/materialize 区别及 `None` 拒绝约定。[四个 helper 对照](hcu-sglang-development.md#历史-json-快照)（`hcu-norm-collectives-source-alignment.json`）还原 provider 限定后 AST 与 DAS 相同；两个真实 GroupCoordinator 方法 AST 在官方与 DAS 中完全相同，直接复用。注册通过官方 Hook 传播机制更新已导入别名，未修改两个输入仓。

| 检查 | 本阶段实际结果 |
|---|---|
| CPU 公共入口 | `tests/runtime/norm_collectives.py` 9 项通过：三种组、默认 TP、拒绝未知组、预导入 alias、独立通信策略、decline fallback、Gemma 权重、FP8/BF16 carrier 和 scale 布局 |
| 真实八进程 HCU | `tests/runtime/norm_collectives_gpu.py` 使用真实 AITER IPC fused kernel，TP8 / attention TP4 / MoE TP2 各 rank 的 BF16 输出及 residual 与 RCCL+FP32 参考通过 |
| gfx938 平台拒绝 | 未把 gfx95-only per-group fused quant 伪装成功，三个组均保留 native guard 的 None 返回 |
| 隔离 wheel | SHA256 `7df1214bbc0f347c8b3cacf83ecaf240de8fbf7d360cc11a6e02b28d1383b6b9`；576 个包文件与源码、隔离安装一致 |
| 完整加载合同 | 390/390 Hook、3 个具名 seam，通过；软错误、未应用与旧包导入为空 |

八进程探针显式创建 Gloo 元数据组、NCCL 参考组和真实 AITER communicator，并将其提供给原生 GroupCoordinator 方法；只注入组 getter，未替换通信或归一化数学。该探针不验收完整 coordinator 构造、CLI 后端选择、Fabric 或 collective Graph replay；细节与原始日志哈希见[可提交摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-norm-collectives-gpu-validation-20261101.json`）。模型验收按各自实际 wheel 版本记录。

执行台账新增两个已实现文件处置，当前为3007 pending、3 implemented；这是逐文件审阅状态，不是全量完成率。parallel_state 的新后端选择/strict-Fabric、CP/PD，以及其他领域仍需分阶段继续，不能由本阶段或八卡代表模型结果关闭这些范围。

## 38. 2026-11-01 MiniMax-M2.5 BF16 八卡验收

隔离 dev35（代码 `fefb5fc`）按同一 cookbook 固定版本的完整 MiniMax BF16 单机八卡配方运行，保留 TP8、fa3、FP8 KV、内存比例0.9、131072上下文、prefill16384、max-running-requests512 和默认 Graph。运行 `minimax-m25-bf16-tp8-dev35-20261101-attempt1` 于00:16:58–00:27:48完成，六请求完整最终答案及 stop 全通过，自有进程为空、端口关闭。

对实际 dev35 wheel、隔离安装与已提交源码的575个包文件再次逐字节核验一致。[验收摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-minimax-validation-20261101.json`）保留来源配方、版本、wheel/响应哈希、实际答案和清理结果。该结果属于dev35；不冒充dev36通信组路径、数据集精度、长上下文压力或性能基准。

## 39. 2026-11-01 原配方后端参数与组构造链路

原GLM八卡配方的 `--custom-all-reduce-backend aiter` 在dev36真实parser上被拒绝（exit2）。本阶段新增完整四选项CLI、worker继承与distributed bootstrap桥接，保留来源的disable优先级和legacy auto提升规则。官方0.5.22原始/comm记录无该字段，采用本仓进程配置，不写入冻结字段；程序化调用方式及单进程边界见[配置说明](configuration.md#当前-custom-all-reduce-参数)。同时迁入来源的两个deprecated NSA别名，保持canonical字段、选择及默认语义。

新增 `distributed_backend` owned实现，提取DAS完整GroupCoordinator构造器、world/model group工厂和backend setter/getter；限定现有官方provider后，[五个选择定义](hcu-sglang-development.md#历史-json-快照)（`hcu-custom-allreduce-source-alignment.json`）规范化AST相同。保留原类身份、原有comm属性和进程组创建路径；只在HCU调用owned实现，其他平台保留传入original。strict-Fabric构造失败保留原异常，disabled明确拒绝，QuickAllReduce沿独立门控及transport排除规则。

`tests/runtime/distributed_backend.py` 在指定容器内13项通过，包含真实CLI/原始record、冷子进程继承、公共bootstrap与GroupCoordinator构造，昂贵进程组/communicator分配使用可观察夹具；不将CPU构造测试记为Fabric硬件通过。首次导入发现官方parallel_state没有re-export来源所用get_bool_env_var，已显式引用真实utils provider，原始失败保留。完整GLM八卡参数解析已通过，未删除 `aiter`、EAGLE或旧NSA选项。

当前dev37 wheel SHA256 `c991a6918ea1fff44bada82348477bab133ef0b0366837043cee2504e7e05498`；577个包文件与源码及隔离安装一致，394/394 Hook与3个具名seam严格加载通过，无软错误、未应用或旧包导入。原八卡GLM INT4/EAGLE/FP8 KV配方正在指定容器复验，结果单独补充；没有运行共享节点的全局NUMA sysctl。parallel_state其余CP/拓扑、新namespace字段等仍按台账保持未完，不由选择定义对照推定完整文件或全量DAS完成。

## 40. 2026-11-01 GLM-5 INT4 原八卡配方通过

代码提交 `89ac151`（dev37）完成后，运行 `glm5-int4-tp8-dev37-20261101-attempt1` 于00:59:54–01:08:40通过六个严格请求：HTTP200、正确模型标识、完整最终答案及stop均通过。TP8/DP1/EP1、旧NSA参数、INT4 quantization、EAGLE、FP8 KV、内存比例0.85和默认Graph保留，无四卡smoke的context/KV-token/graph-size覆盖。只使用本地模型路径、loopback端口及任务Rust/cache；未修改主机NUMA sysctl。

八个rank日志均确认 `custom_all_reduce_backend=aiter requested_transport=ipc selected_transport=ipc disabled=False`；W4A8按原配方`auto`解析为LightOp，未设置TPMOE backend覆盖。权重后处理与target/draft Graph完成，服务结束时自有PID为空、端口关闭。实际wheel/隔离安装与已提交577个包文件逐字节一致，[验收摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-glm5-validation-20261101.json`）保存版本、wheel/响应哈希、实际答案与后端日志计数。该结果不外推Fabric、数据集精度或性能。

## 41. 2026-11-01 已有SiLU迁移实现复核

固定DAS的activation模块只有 `SiluAndMul.forward_cuda` Python定义与官方不同，另在module级 `_use_aiter` 选择上排除HCU。已有 `norm_activation` 的CUDA AROUND与构造AFTER分别覆盖同一LightOp调用和HCU构造选择；确定性/native及其他平台的effective original保留。其他Python定义AST与官方相同。具体审阅及环境边界见[记录](hcu-sglang-development.md#历史-json-快照)（`hcu-activation-source-review-20261101.json`）。

`tests/runtime/activation_hcu.py` 四项通过：HCU/AITER/确定性构造选择，真实公开LightOp BF16/FP16输出在三组形状下与FP32 SiLU×up参考比较，变更gate/up输入的Graph replay，以及非HCUoriginal委托。未改运行时数学或容差；本阶段补充验证与处置，不重建相同版本wheel。

最初强制全局 `SGLANG_USE_AITER=1` 的探针在进入activation之前，因容器缺少 `aiter.gemm_a8w8_blockscale` 从fp8_utils导入失败；固定DAS与官方该开启表达式/导入要求相同。改用原配方默认的global-AITER关闭状态验证HCU LightOp，原失败日志保留；不增加假函数或篡改来源门控，全局AITER部署仍未验收。现有代表模型配方未要求该全局开关。

DeepSeek-V4原八卡配方正在复验，保留TP8/DP8/EP8、DSPARK、DeepEP、context32768/graph32和64线程加载。两个网卡xxx替换为实际ens14f0，显式DeepEP配置文件由已安装vendor对8-rank的推荐dispatch/combine参数导出，并构造真实Config对象验证字段；不是未执行的调优或性能结论。该任务仍有全量文件审阅与其他功能待完成。

## 42. 2026-11-01 DeepSeek-V4 原八卡 DSPARK/DeepEP 验收

隔离dev37（代码 `89ac151`）运行 `deepseekv4-fp8-tp8-dev37-20261101-attempt1`，01:26:47–01:34:20完成六请求，HTTP200、模型身份、完整最终答案及stop全部通过。保留TP8/DP8/EP8、DSPARK、多stream/fast sampling、DeepEP、max-running32、context32768、graph32、内存0.90与64线程加载，无四卡KV/context/graph缩减。八个DP rank日志明确命中owned HCU `DeepseekV4AttnBackend`；结束时自有进程为空、端口关闭。

[验收摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-validation-20261101.json`）保存实际版本、577个包文件的源码/wheel/隔离安装核验、响应哈希、backend路径/ranks与DeepEP配置哈希。网卡/模型/draft/profiler/config占位符按节点实际值填写；EP8推荐配置由实际vendor工厂读取数值、重建真实Config验证，并保留独立来源哈希。首个日志提取器误用了历史文案，修正为实际logger的 `HCU dsv4 backend:` 模式后确认八rank；没有重启或改变通过的模型运行来修补证据。

## 43. 2026-11-01 完整 Python AST 文件复核

新增 `audit_python_equivalence.py`，在固定两输入的Git tree/blob上完整比对，保留docstring/type comments/常量/imports/guards/decorators；权限、对象、shebang、输出重叠、dirty输入和并发决定修改均保护。5项实际Git fixture检查通过，包含布尔/数值差异、docstring、无效语法、入口/权限、人工决定保留与陈旧stat cache下index字节保留。

本次覆盖1534个双边changed Python路径：26个AST一致、1494个实际不同、14个权限/类型漂移。复核26个匹配路径后，只添加尚无人工记录的代码级upstream，未覆盖已有决定；两个来源HEAD/index不变。当前台账为2975 pending、26代码级upstream、5 in_progress、4 implemented。报告保留[逐文件哈希](../plans/sglang-das-python-equivalence.json)，代码复用与行为/依赖验收分层，不据此计算全功能完成率。

## 44. 2026-11-01 线性层预量化消费者与 fused RMS 契约

从干净 `5082647` 继续M1。旧Column包装器没有 `input_quant_args`，公开接口在dev37上实际抛出unexpected keyword；同时它对rms_weight执行单独归一化，没有来源的fused INT8消费契约。本阶段迁入来源的Replicated/Column/Merged forward、Column构造/partition、Merged构造和attn_cp group解析，保留原生类身份和准确super owner。完整helper原已在本仓与来源同字节，本次将其接入实际投影消费者，不另写数学fallback。

显式q/scale不依赖legacy开关，unsupported消费者按来源拒绝；保留epsilon、input/residual更新、Merged fused分支五值返回和普通分支二值返回。Row的来源位置参数及swiglu_limit也接到已有完整forward；普通无扩展调用与旧位置output buffer保持effective original。[对照记录](hcu-sglang-development.md#历史-json-快照)（`hcu-linear-source-alignment.json`）包含全部十个改变/新增Python定义，去除provider限定和显式owner适配后AST相同，helper原始字节相同。

| 验证 | 实际结果与范围 |
|---|---|
| dev37公开反例 | 显式prequantized Column调用因unexpected keyword失败，原始日志保留 |
| CPU公共入口 | 10项通过，含真实SlimQuant消费者与post-load布局、三个投影类、QKV继承、fused输入/residual/epsilon、Merged五值、组选择、unsupported拒绝及Row扩展/旧调用 |
| 真实HCU | dev38隔离wheel的3项通过：BF16/FP16 fused RMS量化/残差；真实INT8 GEMM的显式/融合路径及Graph replay；packed MLA q/kv归一化、q量化与rope保持 |
| dev38产物 | 578包文件源码/wheel/site一致，SHA256 `a8c00a5ff80060ecbafa8484a2f3c27e1b1bb20fd0967a2af0aa71da56ecab5c`；400/400 Hook与3 seam通过 |
| dev39产物 | 只补Row调用路由；578包文件一致，SHA256 `b6c970994bb9b8c490174ea28bf5eae8fbc25520bf80b5860341dca62d2be2f3`；400/400 Hook与3 seam通过；模型结果按实际版本另记 |

GPU首轮的投影夹具错放为连续[K,N]，不符合真实INT8 GEMM post-load[N,K]布局。修正为调用真实process_weights_after_loading后通过；生产GEMM、来源数学和测试容差未改。3项GPU结果只归于dev38；dev39路由由新增CPU公共调用覆盖，不将其冒充新GPU执行。原始证据在ignored `artifacts/plugin-v3-1028-linear-20261101/`。

[原八卡Qwen3-235B的dev38运行摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-qwen3-dev38-validation-20261101.json`）记录六请求通过、进程/端口已清理；该中间artifact来自独立build-dev38源码快照，不伪装为含后续Row修复的dev39提交。后续按最终代码版本记录完整服务。

本阶段77项仓库unittest、L0、执行台账快照、Skill校验及实际宽/窄屏检索/阅读/导航检查通过。GPU证据与源码快照按版本分开，未推送远程。

## 45. 2026-11-01 channel-FP8 fallback 来源路径同步

从本地 `9976f34` 继续M1。旧FP8包装器在HCU上固定调用LightOp channelwise GEMM，未覆盖当前DAS的torch._scaled_mm探测、逐形状BLASLt失败缓存与选择性Triton分支。本阶段迁入完整 `_apply_fallback_scaled_mm`：仅RuntimeError且文本包含blaslt才记录失败形状；其他异常保留原对象抛出。key包含device type/index、M/N/K、输入/输出dtype，成功probe不污染cache。

缩放、bias、padding裁剪、旧tuple输出和dtype转换按来源执行；非HCU保留effective original。[源码证据](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-fallback-source-alignment.json`）去除两个provider限定后AST相同，复用的Triton wrapper、kernel、scale适配与weak-contiguous检查四个定义在固定DAS/官方中AST完全相同。没有用另一个数学实现伪装fallback成功。

`tests/runtime/fp8_fallback.py` 6项CPU公共入口回归通过：成功路径scale/bias一次、BLASLt失败只probe一次、dtype cache隔离、padding/tuple输出、非BLASLt与非Runtime异常原样传播，以及非HCU委托。昂贵backend在CPU夹具中可观察替代，GPU数学/Graph另测。

当前dev40 wheel SHA256 `577e634e1b5bd16dc761e4c3681124bf9e0308615f6c90e797a038e2f7322b6f`；579个包文件源码/wheel/site逐字节一致；400/400 Hook和3个具名seam严格加载，无软错误或未应用。dev39 MiniMax原八卡服务仍在本次运行中，不因等待另启同一模型；dev40的真实fallback GPU验证按实际执行另补。fp8_utils其他block/mxscale/channelwise opt-in差异仍未关闭，全量目标保持进行中。

## 46. 2026-11-01 FP8 多维scale与Triton混合bias控制适配

dev40真实GPU探针暴露两个固定source/native共有的问题：先把[M,N]恢复为多维输出后再乘per-token[M,1] scale，广播失败；原Triton kernel的 `c += bias` 在FP16输出与FP32 bias下导致分支SSA类型不一致、无法编译。dev41保持二维行域完成scale/bias后最终reshape；在同源优化kernel的bias分支显式执行原store本应完成的输出类型转换，保持先转换accumulator再加bias的顺序，不替换成普通矩阵乘法或外部逐元素fallback。

迁入wrapper时provider别名N又被局部输出维度N遮蔽，已改成native_fp8_kernel，并在方法抽取工具加入replacement/owner目标命名与局部绑定的预检及两个实际执行/拒绝回归。原始失败保留。更新后的[对照](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-fallback-source-alignment.json`）明确这两处有意适配，反向归一后恢复source fallback、wrapper、kernel AST，不再声称逐字源相同。

源树真实GPU三项已通过：输出[2,14,128]的per-token scale/bias/padding与BF16参考；M17/K6144/N768数值与变更scale的Graph replay；显式预置已知cache条目的M19真实Triton FP16+FP32 bias。当前设备对M17的真实hipBLASLt调用成功，不能冒充自然触发的失败/cache；选择/异常策略由公共CPU夹具独立验证。没有改变测试容差。

当前dev41 wheel SHA256 `774751e5a3c49382e8b3eadc5cbbf9e8801e18260911ad3fc9b4a97b6c195dd2`，580包文件与源码/site一致。隔离wheel的完整CPU/GPU/Hook与门禁结果按本次实际执行补记；尚不据此关闭fp8_utils其余定义、所有profile或全量DAS目标。

## 47. 2026-11-01 dev39 MiniMax 八卡复验

本地代码 `9976f34` 的隔离dev39按原MiniMax BF16八卡配方，02:52:18–03:02:41完成六个严格请求，正常stop、自有进程为空、端口关闭。TP8、FP8 KV、context131072、max-running512与默认Graph保留；578包文件与该已提交代码/实际wheel/site逐字节相同。[运行摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-minimax-dev39-validation-20261101.json`）保存实际artifact与响应哈希，不归到后续dev41。

隔离dev41实际结果：7项CPU、3项GPU数值/Graph与400/400 Hook、3seam通过；79项仓库unittest、L0、Skill和实际宽/窄屏检索/阅读/导航检查通过。真实M17与M32均未进入失败cache，已知cache夹具用真实同源优化Triton kernel。仅当前选择范围通过，其余fp8_utils定义及完整模型dev41验收不由此关闭。

## 48. 2026-11-01 通用HCU FP8 apply与条件量化生产端

本阶段从本地 `1951b9e` 延续FP8迁移。来源 `apply_fp8_linear` 在HCU上使用真实DeepGEMM接口并支持预量化输入，原插件没有该路径接入。现提取完整来源函数并沿公开Hook更新已导入alias；原生 `Fp8LinearMethod.apply` AST与DAS相同，直接保留其consumer，验证从原生类入口到新apply，而非旁路私有quant_method。

[源码/边界证据](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-linear-source-alignment.json`）明确两处受控buffer适配：直接carrier统一flatten token维及scale、还原输出leading维；output按实际q行数（包括padding）分配，截取真实token行后还原shape。源函数此前用未补齐行数分配GEMM输出，CPU严格backend夹具在q17/out2时失败，未在GPU上冒险执行越界配置。

真实GPU进一步发现Native ROCm scaled_fp8_quant在input8行/scale17行copy失败。DAS对此已有实际条件HCU分支：LightOp dynamic per-token返回未补齐且匹配的q/scale，tensor/static helper只写真实行。已将该分支及三个配套helper原样提取到owned fp8_quant，沿公开函数Hook传播到所有早期alias；保留Source capability/dtype/shape和错误边界，不只修consumer掩盖producer缺口。

12项CPU公共入口/原生consumer回归通过；源树4项真实DeepGEMM GPU检查通过，覆盖BF16/FP16输出、直接多维carrier、dynamic/compressed生产端及变更scale的Graph replay。fixture起初错误要求view后的Tensor对象identity，已改为storage指针与数值/参数检查；并未放宽数学参考或容差。dev42中间artifact保留，其compressed GPU失败指向原生产端；后续隔离dev43结果按实际执行补记。

fp8_utils、quantization/fp8_kernel的其余dispatch、post-load、block/mxscale及其他定义仍分别待审。此处完整选择函数、4个producer定义及未改原生consumer的来源对照不能代表整个文件或全DAS完成。

## 49. 2026-11-01 dev41 DeepSeek-V4 八卡复验

代码 `1951b9e` 的隔离dev41运行 `deepseekv4-fp8-tp8-dev41-20261101-attempt1`，六请求严格通过，自有进程与端口清理。保留原TP8/DP8/EP8、DSPARK/DeepEP、context32768、graph32及64线程加载；580包文件与源码commit/wheel/site逐字节核验。[独立验收摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev41-validation-20261101.json`）保存实际版本、响应/配置哈希和HCU backend日志，不归因于后续dev43。

本阶段隔离dev43实际结果：12项公开CPU producer/consumer、4项真实DeepGEMM GPU数值/Graph、401/401 Hook与3seam通过；582包文件与源码/site一致，wheel SHA256 `d04f014e94f3dbd32784902d9ac53805a0570587baeeea72674185affcd3a2e3`。79项仓库unittest、L0、执行台账、Skill及实际宽/窄屏检索/阅读/导航检查通过。测试只证明选择路径，block/mxscale/post-load及全量目标仍未完。

完整加载复核确认scaled_fp8_quant早已有kernel_compat动态分支hook，因此去重后的总target为401而非推算的402。旧局部wrapper与registration已退役，当前完整Source量化函数统一拥有入口；两层同时注册的中间dev43保留各自artifact，不以重复wrapper作为新能力数。最终dev44重新构建/隔离核验。

最终dev44隔离验证完成：12项CPU、4项真实GPU数值/Graph、401/401 Hook（errors与unapplied均为空）、79项仓库unittest通过；582包文件与源码及实际安装内容一致。wheel SHA256 `d9987b88b04eeb87c2321dc34fcf19414af8cf22fb1cfb5b7a0e633741aea6f7`。完整模型记录仍分别归属于其实际版本，不将dev41的八卡结果归到dev44；其余DAS迁移范围保持未完成。

## 50. 2026-11-01 HCU block-FP8 hipBLASLt 与加载布局

从已提交 `469976c` 继续迁移。DAS在DeepGEMM、FlashInfer、AITER优先项均不命中时，HCU auto选择LightOp hipBLASLt；对应加载方法把checkpoint [N,K]及[N/128,K/128]转成连续[K,N]与[K/128,N/128]。缺任一端都会形成错误consumer契约。

完整提取auto dispatcher、两个量化/GEMM helper和block post-load方法，[来源对照](hcu-sglang-development.md#历史-json-快照)（`hcu-block-fp8-source-alignment.json`）对4个函数归一native命名空间及本仓owner导入后AST相等。post-load Hook仅在实际选择本仓hipBLASLt callable时使用该来源方法；其他backend沿用有效原生方法，不提前替换其权重布局。计算仍使用来源LightOp per-token-group quant与hipblaslt blockwise GEMM，不替换优化backend。

源树7项CPU覆盖优先级、早期alias、原生加载/消费、参数identity、权重与非方形scale转置、backend参数和异常；3项真实GPU覆盖M1/17/32、BF16/FP16与bias、多维token输入，以及改变输入的Graph replay，全部通过。数学参考将真实量化activation与逐128块scale解码，再独立FP32乘积；容差rtol/atol均0.025。保留原来源忽略传入input_scale而重新量化的接口语义；不扩大为tuple carrier支持。

当前源码dev45；完整隔离wheel、全部Hook及仓库门禁验证按本阶段实际执行补记。AITER mxscale生产/消费、其他post-load分支及全量DAS仍未完成，原配方八卡dev44/dev45尚无新模型运行证据。

隔离dev45实际结果：7项CPU、3项真实GPU数值/Graph与403/403 Hook、3seam通过，errors/unapplied为空；583包文件与源码/site逐字节一致，wheel SHA256 `7041059d9e6f164fb6db763c7e91b7a9b93f8feceaa3d8a07c3e5e695b68af8c`。79项仓库unittest、L0、执行台账、Skill元信息及实际宽/窄屏浏览器检索/阅读/导航检查通过。八卡dev45服务另行执行并记录，不用局部测试代替。

## 51. 2026-11-01 dev45 DeepSeek-V4 八卡复验

本地 `0995491` 的隔离dev45从04:02:42至04:08:13完成原TP8/DP8/EP8、DSPARK/DeepEP、Graph32、context32768及64线程加载配方；六项严格请求均以stop结束，自有进程为空、端口关闭。583包文件与提交/wheel/site逐字节相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev45-validation-20261101.json`）保存版本、配置和响应哈希。仅六项确定性生成检查，不是数据集精度或吞吐指标，亦不归到后续dev46。

## 52. 2026-11-01 dense mxscale 准备、生产与消费

从已提交 `0995491` 继续：模型已有dense_mxscale_ready/set_dense_mxscale调用，却缺少公共符号和融合RMSNorm/e8m0来源模块。现迁入8个公共/配套helper、AITER完整consumer及加载后准备方法，绑定原生模块/类的缺失符号并检测冲突；block post-load仅对实际hipBLASLt或AITER consumer采用完整来源方法。保持capability检查、gfx95 bpreshuffle条件、shape白名单和正normal二次幂scale的无损判定；先shuffle权重，再附加e8m0 scale副本，共享生产端要求全部consumer ready。

模型融合生产端改用本仓byte-identical RMSNorm/e8m0 kernel；不假装官方存在缺失模块。[源码对照](hcu-sglang-development.md#历史-json-快照)（`hcu-dense-mxscale-source-alignment.json`）归一native owner后10个函数AST相等，模型helper仅重绑定import，融合kernel整文件逐字节相同。源树11项CPU路由/数据契约、7项block回归、3项真实gfx938融合GPU/Graph通过，覆盖权重/scale准备、早期alias、混合scale保留fp32 backend、缺失scale拒绝、空rank不launch、M1/17/8、K256/384/7168、零输入与改变input/weight的Graph replay。数值参考独立计算RMSNorm及ceil(log2(amax/448))量化，实际scale字节按column-major storage解释。

实际SGLANG_USE_AITER=1导入发现安装的vendor缺少gemm_a8w8_blockscale，来源/原生fp8_utils也无法导入，原始失败保留。CPU测试在实际可导入环境验证数据流并显式模拟gfx95条件，不能证明优化GEMM数学或性能；gfx938上的融合Triton生产端是真实执行，不能替代gfx95 mxscale bpreshuffle GEMM。未升级或替换vendor，未禁用优化分支掩盖失败。

测试夹具早期误把view要求为同一Python对象、缺少条件native import的fixture及解包错误已修正，原始日志保留。运行时guard使用getattr保留AITER关闭时原生模块没有该alias的正常情况；未修改来源数学或放宽容差。当前dev46隔离wheel/全Hook/门禁按实际结果补记；其余DAS与完整dev46模型未完成。

隔离dev46实际结果：11项mxscale CPU、7项block回归、3项真实融合GPU/Graph及404/404 Hook、3seam通过；585包文件与源码/site一致，wheel SHA256 `b2760cbc92f83cc260f6d50d186922303bba616ef9e85890d7b01c36ebf5ecdc`。本地79项仓库unittest、L0、执行台账、Skill元信息和实际宽/窄屏检索/阅读/导航检查通过。此结论不包含gfx95 mxscale GEMM、性能或完整dev46模型；本阶段dev45八卡验证单独归属 `0995491`。

## 53. 2026-11-01 dev46 DeepSeek-V4 八卡复验

提交 `5ba8e96` 的隔离dev46，04:17:30至04:23:01按原TP8/DP8/EP8、DSPARK/DeepEP、Graph32、context32768、64线程加载完成六项严格请求，全部正常stop、自有进程为空、端口关闭。585包文件与提交/wheel/site逐字节相同。[运行摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev46-validation-20261101.json`）保存实际版本、配置与响应哈希，不归到dev47，不代表数据集精度或性能。

## 54. 2026-11-01 compressed FP8 的完整调用与加载契约

从本地 `5ba8e96` 继续。进程启动前显式设置 `SGLANG_USE_LIGHTOP_CHANNEL_FP8=1` 启用该路径，缺省关闭；它只选择compressed CHANNEL路径，不能代替block/tensor配置或全模型兼容验收。LightOp channelwise opt-in要求OCP E4M3权重[N,K]，不能继续使用普通HCU转置/FNUZ布局。完整提取来源helper、scheme capability/post-load/apply与上层CompressedTensorsLinearMethod.apply；复用来源与官方AST相等的6个native构造/建参/入口方法。公开capability限定HCU、非AITER、dynamic channel、非block；channel opt-in保留连续OCP权重，动态调用真实LightOp quantizer或直接复用tuple，并保留来源RuntimeError→KME重试及其他错误传播。

[来源对照](hcu-sglang-development.md#历史-json-快照)（`hcu-compressed-fp8-source-alignment.json`）归一namespace、property绑定和抽取方法名后恢复5个函数AST，并显式列出受控适配。AROUND保留legacy函数反射签名，为owned scheme提供来源参数元信息，其他scheme仍按来源inspect/cache过滤参数；不mock掉上层native wrapper入口。

真实CPU反例发现两个来源逻辑缺口：compressed caller已传pre_quant_output_dtype，但generic HCU tuple分支固定BF16；compressed block后端选择来源hipBLASLt时，加载后权重/scale未做其要求的成对转置。现分别令allocation遵守forwarded dtype（缺省仍BF16），仅对该block consumer转换weight及scale，保留Parameter对象与其他backend布局。[generic对照](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-linear-source-alignment.json`）追加dtype适配，不再把这处修复称作逐字源相同。

源树14项CPU从实际native构造/建参/加载/包装apply到backend验证通过：compat kwargs、其他scheme旧签名、capability矩阵、动态/预量化/FNUZ、opt-out DeepGEMM dtype、KME复用同一operand、错误传播和非方形block布局。初始fixture缺tp_group已补TP1上下文；原始dtype与布局失败保留。GPU初次bias使用FP32违反LightOp的bias.dtype==out_dtype契约，已改为实际模型对应dtype，未改运行时规避检查或放宽容差。真实GPU/Graph、隔离wheel和全Hook按实际结果补记；不据此关闭所有compressed schemes或全部DAS。

源树6项真实GPU测试全部通过：opt-in BF16/FP16预量化+bias、动态多维量化、opt-out tuple输出dtype、KME实际计算、更新activation/weight scale的Graph，以及native compressed block加载到实际hipBLASLt的非方形scale数学对照。自然预量化两种dtype均为primary1/KME0；KME数学由明确的primary miss夹具触发（KME1），不称为自然硬件失败。统一rtol/atol=0.025，未放宽容差；block反例由[256,512]原错误layout转为[512,256]后才通过。

隔离dev47实际结果：14项CPU、6项真实GPU/Graph、407/407 Hook与3seam通过，errors/unapplied为空；586包文件与源码/site一致，wheel SHA256 `3f9ba712b33e60c70e063b6e7b136175eadf56989988f7a60aac7111572331b2`。79项仓库unittest、L0、执行台账、Skill与实际宽/窄屏检索/阅读/导航检查通过，固定official/fork输入工作区复核干净。该artifact的原配方完整八卡模型验证尚待独立运行；dev46六请求证据仍只归属 `5ba8e96`。

## 55. 2026-11-01 dev47 两组原配方八卡复验

提交 `d2dc00d` 的隔离dev47先后完成[DeepSeek-V4](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev47-validation-20261101.json`）与[GLM-5 INT4](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-glm5-dev47-validation-20261101.json`）八卡配方，各六项严格请求均正常stop，已清理自有进程与监听端口。两次586包文件与提交/wheel/site逐字节相同，分别04:41:59–04:47:30、04:48:50–04:57:01，均只归到dev47。

DeepSeek保留TP8/DP8/EP8、DSPARK/DeepEP、Graph32/context32768和64线程加载。GLM保留原TP8、INT4、EAGLE、FP8KV、默认Graph、memory0.85和显式AITER custom-AR；八rank IPC选择记录与multimem all-gather运行时capability降级日志独立计数，没有手动取消优化参数。GLM SlimQuant使用独立LinearMethod，属于组合回归，不能用它替代所有compressed schemes的验证。

## 56. 2026-11-01 FP8 utility 剩余定义与递归盘点

从本地 `d2dc00d` 继续，迁入完整显式backend选择函数与公开torch_fp8_block_gemm参考函数。HCU请求不可用AITER时，错误现在按来源指出HCU设备及SGLANG_USE_AITER=1，其他backend返回有效native/已hooked consumer；非HCU保留有效原分派。公开参考函数按来源使用per-row/per-K-block及per-K/N-block scale，不把参考Torch矩阵乘法接入优化计算fallback。

[定义/global对照](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-utils-source-alignment.json`）覆盖17个变化的顶层定义与62个AST未变的native定义，并核对7个顶层global及conditional import归属。Native CK表保留来源2行并额外保留(4096,2048):2048与(4608,4096):512两条上游ROCm7.0 NaN防护，不能为了消掉旧DAS差异删除这些已存在保护。其gfx95性能/数学依然未经当前gfx938验证。

递归FunctionDef检查发现顶层盘点外的CUDA-only _fp8_blockwise_scaled_mm_abstract，另有CUDA raw FlashInfer BMM从eager变LazyImport的来源差异，均尚未迁入。它们不会在当前HCU条件命中，但仍在本文件处置范围内，因此fp8_utils继续in_progress，不把顶层17定义核对称为整个模块完成。

源树6项CPU通过实际公开/早期alias检查显式backend身份及诊断，并用独立scalar double乘积验证ragged K/N block、三种输出dtype、输入不变和空token。2项真实HCU GPU/Graph将reference函数与CPU double按block求和对照，覆盖K257/N129尾块和更新scale的Graph；它是新公开debug/reference helper的设备验证，不代表优化GEMM新增或性能结论。

另外2项CPU使用真实CompressedTensorsLinearMethod及native W8A8 INT8静态/动态scheme，实际构造、建参、post-load、signature cache/kwargs过滤到apply均验证；仅量化和scaled-MM计算mock，证明旧签名路由不回归，不能声称INT8 HCU kernel验证，也不替代后续INT8 scheme来源迁移。隔离wheel、全部Hook及门禁按实际执行补记。

隔离dev48实际结果：6项utility CPU、2项真实native INT8 scheme旧签名路由CPU、2项reference GPU/Graph及408/408 Hook、3seam通过，errors/unapplied为空；586包文件与源码/site逐字节一致，wheel SHA256 `3269c3b34ed33d5e3358417b9af53f05e454526b22a2b83ce6d17c4675c08be8`。79项仓库unittest、L0、执行台账、Skill与实际宽/窄屏检索/阅读/导航通过。Generic来源反向比较新增精确受控分支AST检查，先验证允许的buffer/dtype适配再恢复Source，避免笼统替换整个分支掩盖额外修改。dev47两次八卡结果不能自动记为dev48；其余CUDA条件分支和DAS范围仍未完成。

## 57. 2026-11-01 dev48 DeepSeek-V4 原配方八卡复验

本地 `b0eafcf` 的隔离dev48从05:13:31至05:19:13按原TP8/DP8/EP8、DSPARK/DeepEP、Graph32/context32768及64线程加载完成六个严格请求，正常stop，自有进程为空、端口关闭。586包文件与提交/wheel/site逐字节相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev48-validation-20261101.json`）保存实际版本、响应与配置哈希，不归到后续dev49，也不是数据集精度或吞吐指标。

## 58. 2026-11-01 FP8 MoE 建参、HCU分派与加载布局

从本地 `b0eafcf` 继续。来源HCU在FP4建参保留int8 packed bytes与FP32 scale，不使用generic ROCm的e8m0 scale初始化；generic runner-core AiterMoeQuantInfo在HCU返回None；standalone/grouped MegaMoE有各自格式边界；HCU AITER/ASM的block-FP8加载消费b8布局，不能套用generic16x16 shuffle或MXFP4路径。上述4个变化方法需配套迁移，不能只改单个dtype。

完整来源方法迁入owned fp8_moe，四个HCU-only AROUND沿原生Fp8MoEMethod绑定；非HCU保留有效original。Native HookRegistry保留static factory的staticmethod descriptor。既有MegaMoE注册先发布HCU runtime/builder，再注册quantization，避免导入未发布helper。ASM使用来源aiter.ops.shuffle.asm_shuffle_weight_b8 provider，在实际分支调用时加载，未伪造vendor接口。初值SGLANG_USE_AITER_FP8_ASM_MOE=False及gfx95 AND NOT HCU的MXFP4 shuffle条件保留来源语义。

[来源对照](hcu-sglang-development.md#历史-json-快照)（`hcu-fp8-moe-source-alignment.json`）覆盖Fp8MoEMethod全部4个变化定义，归一native P后AST相等；16个AST未变方法继续复用native，包括真实constructor、create、apply和FP4转换helper。来源的声明、注释和许可保留，说明放本记录；方法抽取阶段误带第二个future import，已在执行测试前修正header，未改来源计算语义。

10项CPU通过实际Native Fp8Config/Fp8MoEMethod构造、create_weights到static factory，验证FP4在AITer/e8m0 override请求下仍生成FP32 scale；验证HCU quant-info在no_combine assert之前返回、standalone非法格式先拒绝、grouped block转交、ASM顺序1/2且不走generic shuffle、packed FP4 int8保留、dequant早退与non-HCU original。MegaMoE builder及CPU ASM计算采用明确spy/mock，不作数学精度结论。

2项真实GPU均从native完整process_weights_after_loading入口执行：FP8 E2/H256/I256在真实已安装ASM b8 provider后，用独立逆排列逐字节恢复w13/w2，保留Parameter及storage；packed FP4用全nibble值与正二次幂scale模式，经真实native FP4->FP8转换后按128-block scale解码，与独立E2M1解码逐值相等，保留Parameter对象。它们证明布局/转换，不证明完整MoE expert routing、GEMM或性能；未把权重初始化反复Graph replay当作forward Graph验收。

当前容器全局SGLANG_USE_AITER=1的FP8 import仍缺vendor API；方法分支内的实际b8 provider可用，不等于整个AITer FP8配置已可部署。CPU patch分派标志与真实GPU provider证据分开记录。dev49隔离wheel、全Hook及完整模型按实际执行补记；全DAS、其余global/conditional/provider组合仍未完成。

追加非serialized BF16 expert的完整加载检查：从native create到owned HCU quant producer量化w13/w2，得到FP8权重与FP32 per-expert scale，解码后按FP8舍入界限rtol0.075/atol0.005比较原BF16值；不是放宽既有lossless FP4或byte布局断言。初次fixture缺实际FusedMoE的num_local_experts上下文，补齐2个expert后3项GPU通过。最终隔离用例另断言两组权重、2expert共4次调用确实进入owned producer，避免只凭数值推断alias已切换。

进一步补查真实routed FP8 consumer：以完整插件入口注册、真实ServerArgs发布exec上下文，TP1用公开parallel override显式声明无通信group；模型配置只读位置由HCU_TEST_MODEL_PATH提供。E2/H256/I256、M16/topk1实际native create_moe_runner→apply选择Triton，HCU alignment计数1，两次真实GEMM各自记录中间结果供独立Torch检查，未替换任何计算kernel。

最初仅登记FP8相关方法的测试漏掉了生产入口已有的HCU alignment，原生小batch CUDA alignment触发320线程超过256 launch bound并使后续fused kernel VM fault。GPU进程退出后设备内存恢复，未重置设备或修改来源；改用完整register复验不再触发故障。该失败属于不完整测试注册，不能描述成修改kernel后修好了生产故障。

直接BF16 dense参考漏掉两次activation FP8量化、中间BF16舍入，产生31/4096差异；补齐后单点量化阈值仍放大首层rounding差异。现分别核对gate/up GEMM与activation（rtol/atol0.025）、用实际中间值作down阶段输入再独立按128-group量化/分块Torch计算down及route，最终out维持原rtol0.08/atol0.03，不放宽门限。两次GEMM和SiLU均独立检查，实际forward结果未被参考值替换。源码环境单用例通过；最终隔离四用例复验按实际结果补记。

最终隔离dev49四项GPU用例全部通过（完整register、HCU_TEST_MODEL_PATH真实只读配置上下文、Native routed forward）；owned producer4次及HCU alignment1次断言通过。10项CPU、412/412 Hook、3seam和79项仓库unittest通过；587包文件与源码/site一致，wheel SHA256 `ad42689f38b850b6bdc6c53d8860e512ea9a2369c9a486386068bb94b7442f9f`。L0、执行台账、Skill及实际宽/窄屏检索/阅读/导航检查通过。完整dev49八卡服务仍待独立运行，不把dev48结果归到它；其他MoE后端/拓扑、global AITER配置与全DAS仍未关闭。

## 59. 2026-11-01 dev49 DeepSeek-V4 原配方八卡复验

提交 `dc59cd0` 的隔离dev49在06:11:43–06:17:19按原TP8/DP8/EP8、DSPARK/DeepEP、Graph32/context32768及64线程加载完成六项严格请求，均正常stop，自有进程为空、端口关闭。587包文件与提交/wheel/site逐字节相同。[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev49-validation-20261101.json`）保存实际版本、配置及响应哈希；不归到dev50，不代表所有MoE profile或数据集精度/性能。

## 60. 2026-11-01 compressed INT8 strategy 与预量化入口

从本地 `dc59cd0` 继续。来源使用W8A8_SUPPORT_METHODS选择1 Triton、2 cutlass入口（HCU实际委托rocBLAS NN）、3 hipBLASLt、其他值rocBLAS；不同strategy的权重布局必须与其provider一起迁入。默认值1；变量应在进程启动前设置。完整迁入constructor、static scale normalization、post-load与apply，使用既有owned quant_ops/cache_config，来源gfx928 KME predicate逐字保留。普通gfx936/gfx938 strategy3保留连续[N,K]；gfx928按来源[K,N]、stride(1,K)打包，当前设备无该硬件验证。

BF16 checkpoint scale在加载前转FP32；strategy1按已有cache reader读取指定TRITON_JSON_DIR，只有提供的config才预热，LMSLIM_TUNING_JSON显式存在时才导出model.json。未向输入仓库或模型目录写文件。SGLANG_USE_LEGACY_FUSED_RMS_QUANT与SGLANG_USE_FUSED_SILU_MUL_QUANT仍缺省关闭，启用后消费对应input_quant_args/silu_quant_args，RMS优先。Native linear wrapper读取owned scheme参数元信息，避免AROUND旧反射签名吞掉新增参数。

[源码对照](hcu-sglang-development.md#历史-json-快照)（`hcu-compressed-int8-source-alignment.json`）归一native N后4个变化方法及架构predicate AST相等，create_weights/get_min_capability复用AST未变native方法；沿用已存在的owned cache兼容类，不把其实现称为本阶段逐字Source迁入。Non-HCU保留有效original。Legacy旧签名测试只登记wrapper，保留真实未迁入native INT8类作接口兼容单元测试；生产GPU用例登记完整插件，这与forward测试漏登记alignment的错误情形不同。

严格public CPU反例确认共享legacy hipBLASLt helper接收bias却直接返回不含bias的GEMM结果，6/6元素全部丢失。现仅在该返回路径用in-place add加入非None bias并保留输出dtype；精确移除该AST增量后恢复完整来源helper。未替换kernel、未禁用hipBLASLt；gfx928 KME原有bias处理保持其provider接口。

13项CPU覆盖真实native constructor/create/post-load/wrapper apply、BF16 scale、gfx928 stride/AZP元信息、tensor scale、cache预热/m bucket、两种预量化参数优先级、四provider分派及异常、bias反例和non-HCU委托。4项真实GPU覆盖四种strategy实际backend、普通动态INT8量化、RMS pair进入真实hipBLASLt、SiLU pair进入真实Triton、以及更改scale/bias后的Graph重放；数学参考使用实际量化结果及独立FP32矩阵乘法，rtol/atol0.025。Static/asymmetric仅核对来源metadata，不能冒称AZP kernel数值通过；gfx928也仅CPU契约通过。隔离wheel、全Hook与模型结果按实际执行补记。

隔离dev50实际结果：13项INT8 CPU、4项真实GPU/Graph、2项指定wrapper旧签名兼容单元测试、415/415 Hook与3seam通过，errors/unapplied为空；588包文件与源码/site逐字节相同，wheel SHA256 `2d897fad205952c99b6c66058937d2918da0bed1c7222bb55359c6b466b94997`。本地79项仓库unittest、L0、执行台账、Skill及实际宽/窄屏检索/阅读/导航检查通过。新增helper bias按独立AST增量记录；完整dev50模型未由这些局部检查替代，dev49模型结果仍仅归属dc59cd0。

## 61. 2026-11-01 dev50 GLM-5 INT4 原配方八卡复验

提交 `814792e` 的隔离dev50于06:31:46–06:37:17完成原TP8、INT4、EAGLE、FP8 KV、memory0.85、默认Graph和显式AITER custom-AR配方，六项严格请求均正常stop，自有进程为空、端口关闭。588包文件与提交/wheel/site逐字节相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-glm5-dev50-validation-20261101.json`）记录实际响应、配置和backend日志计数。GLM走独立SlimQuant，本次是共享helper/组合回归，不作为新compressed INT8 scheme的全模型证明，也不归到dev51。

## 62. 2026-11-01 small-M ASM 与量化 target 父类匹配

从本地 `814792e` 审查相邻pending文件发现：既有quant_ops虽已迁入大部分helper，却缺来源small-M ASM fast path及其致命binary缺失架构保护；Native matching只看当前类名，不能识别不含Linear命名的自定义子类。现迁入完整来源7个helper和匹配函数，保留默认Triton/显式config/bias/layout/shape gates，以及来源异常后Triton fallback。m/n的slide1/9选择、完整K256 tile要求、gfx928禁用与未知arch probe失败均按来源保留，未为了通过改掉kernel选择。

当前官方utils没有is_hcu导出，owned module将该导入绑定到既有detection.is_hcu；未给官方模块伪造符号。Source quant_ops全部函数与module其余AST均核对，除这处真实provider重绑定及dev50精确bias AST增量外相同。[全文件对照](hcu-sglang-development.md#历史-json-快照)（`hcu-quant-ops-targets-source-alignment.json`）还证明target utility唯一变化函数归一native N后相同，其余完整module AST与native相同，因此这两项代码处置改为implemented；不据此把全部DAS或所有profile改为完成。

Target按exact/regex layer path、Python MRO中的leaf/parent、fused全组件匹配的顺序选择，跳过object，支持空字符串显式匹配。公开Hook传播到早期alias，并保留non-HCU有效original；不因自定义layer名称改变而漏配quantization。

6项CPU验证ASM架构缓存、source slide与provider完整参数、bias/tuned config/partial K/large M回到原Triton、gfx928不调用会exit的provider、exception和non-HCU边界；6项CPU验证target inherited-only、leaf/regex/path/MRO优先级、fused-all/object/空值。3项真实gfx938 GPU验证自然small-M命中ASM1/Triton0、带bias命中ASM0/Triton1及实际ASM Graph读取scale更新，独立FP32数学参考rtol/atol0.025。gfx928只测保护契约，不作硬件执行结论；没有性能A/B结论。隔离artifact、全Hook和消费者回归按实际结果补记。

追加真实native CompressedTensorsConfig.get_scheme_dict消费者检查：自定义HiddenProjection仅通过父类LinearStem命中，返回实际QuantizationArgs payload；用于验证native config模块内的早期import alias也更新。该用例将target CPU检查增至7项，隔离执行结果单独记录。

隔离dev51实际结果：6项分派CPU、7项target CPU（含真实native config消费者）、3项ASM/Triton GPU/Graph和4项实际compressed INT8 backend回归均通过；416/416 Hook、3seam与79项仓库unittest通过。589包文件与源码/site逐字节相同，wheel SHA256 `8d2c37a703cafbcea4f148a34a6a79492c59c2337715ff42273d059020535635`。L0、执行台账、Skill及实际宽/窄屏检索/阅读/导航检查通过。Source helper7函数完整覆盖与config utility单一变化覆盖只支持对应两项implemented处置，未关闭其他文件或全DAS。另有106个pending来源路径与owned文件字节相同，仅作为后续编译/注册/caller审查线索，未凭此更改状态；完整dev51模型尚未运行。

## 63. 2026-11-01 dev51 GLM 原配方八卡复验

本地 `701fce6` 的隔离dev51于06:49:40–06:55:01按原GLM INT4 TP8/EAGLE/FP8 KV/默认Graph/memory0.85和AITER custom-AR配方完成六项严格请求，全部正常stop，已清理自有进程与监听端口。589包文件与提交/wheel/site逐字节相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-glm5-dev51-validation-20261101.json`）保存实际配置、响应与backend日志计数；不归到dev52，不是数据集精度或性能分数。

## 64. 2026-11-01 JIT 资源的可重复编译闭包审查

前阶段106个pending同字节路径只是线索。本阶段新增只读工具[资源审计](../tools/audit_jit_resources.py)，从固定fork Git tree核对plan OID、owned文件mode/bytes及wheel成员，并验证历史sgl_deps.json的deps-key、库文件存在、历史安装与当前owned内容摘要。清单与路径被当作数据，不执行来源代码或载入.so；输出不修改处置状态。工具6项单元测试覆盖来源HEAD/OID漂移、缓存清单篡改、库缺失、历史/当前内容漂移、wheel遗漏、外部安装路径与来源删除，并核对Git index/状态未改变。

本机历史review为14个recorded compiler dependencies、74个仅同字节owner、4个来源已删除；[覆盖摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-jit-resource-coverage.json`）保留代表性manifest及哈希。历史编译记录不是本次执行、更不是所有模板数值通过。这14项先转in_progress审查，74项和删除项不自动完成；输出目录由显式变量指定，未改写源仓库或全局Git配置。

4项native load_jit/BuildSpec检查从早期import alias进入真实loader，在compute_build_key前截获不可变spec，核对owned cuda_files、include首位、外部绝对路径与native未覆盖路径、重复注册和调用方list不变。Header-only的实际include保存在translation_units().source，而非ninja文本的cuda.cu文件名中；原测试断言位置已修正，未更改loader来迎合测试。

冷缓存实际调用owned candidate_blocks.amax8_varlen暴露block_amax.cuh的HIP编译错误：__launch_bounds__中带<typename, typename>的表达式逗号被宏解析，后续报BlockAmaxKernel不存在并不代表Python模板实参顺序错误。现只给两个常量表达式加括号，线程512、occupancy4及算法不变，[精确反向字节对照](hcu-sglang-development.md#历史-json-快照)（`hcu-jit-block-amax-source-alignment.json`）证明除这处适配外保持来源。没有换Torch/Triton fallback或修改输入树。

新任务cache目录强制经历实际JIT编译，2项gfx938 GPU检查覆盖FP32/BF16 input/output四组合、空/partial/skip rows、最新块+inf、未写区域保留，以及改变score/length的实际Graph replay，逐值一致。四个新编译清单也被审计；该header被正确标成owner_differs而非伪称同字节。[Source/覆盖记录](hcu-sglang-development.md#历史-json-快照)（`hcu-jit-resource-coverage.json`）将受控适配、当前实际GPU测试与历史编译分开。对应block-amax实现完成；其余资源的模板、caller与profile仍待审，不能把14份历史记录视为整仓完成。

工具复跑：将FORK、PLUGIN、WHEEL、CACHE、INSTALL_BASE、REPORT分别设为只读fork、插件目录、待核wheel、JIT cache、历史隔离安装父目录和新输出文件，然后执行：

```bash
python3 tools/audit_jit_resources.py --plan "$PLUGIN/plans/sglang-das-execution.json" --fork "$FORK" --plugin-root "$PLUGIN" --wheel "$WHEEL" --cache-root "$CACHE" --install-base "$INSTALL_BASE" --output "$REPORT"
```

运行工具需要Python3.10+和当前用户对上述只读输入的权限；cache可省略，此时不产生编译证据。GPU用例使用显式SGLANG_JIT_CACHE_DIR独立空目录做冷编译；后续隔离wheel/门禁与完整模型按实际执行补记。

隔离dev52实际结果：6项audit工具单元、4项native loader/BuildSpec CPU契约、2项实际GPU/Graph（四dtype编译变体）全部通过；416/416 Hook、3seam与85项仓库unittest通过。589包文件与源码/site一致，wheel SHA256 `4cfeeee574672743e8cb9424207abfb6413cd07504edc3856c7c182c088bf47b`。隔离cache的4份新依赖清单与库文件及当前owner摘要核对，owner_differs状态按语法适配保留。L0、执行台账、Skill和实际宽/窄屏检索/阅读/导航检查通过；当前完整dev52八卡服务仍待执行，不能归用dev51模型结果。14个历史资源保持in_progress，74个只同字节与4个删除项不作执行/完成声明。

## 65. 2026-11-01 dev52 DeepSeek 原配方八卡复验

本地 `b2302c3` 的隔离dev52于07:23:57–07:29:23按原TP8/DP8/EP8、DSPARK/DeepEP、Graph32/context32768及64线程加载完成六项严格请求，均正常stop，自有进程为空、端口关闭。589包文件与提交/wheel/site逐字节相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev52-validation-20261101.json`）记录版本、配置及响应哈希；不归到dev53，不是所有kernel/profile或数据集精度证明。

## 66. 2026-11-01 BF16 short-row radix top-k 的HCU接入

从本地 `b2302c3` 继续选择仅有字节存在证据的topk_bf16_small.cuh，通过既有公开topk_transform_bf16_small冷编译。原Source在gfx938报5类编译错误：CUDA shuffle、signed dot打包与BF16 pair mask intrinsic不可用，原始日志保留。pivot原为固定32lane/每lane8个bins；后续dev54核对确认当前Source使用逻辑warp32，不能把硬件wave64等同于该逻辑宽度。

现使用既有portable shuffle/broadcast；每lane管理256/deviceWarpThreads个bins；当前Source utils.cuh固定逻辑warp32，CUDA与HIP均为8，不能按硬件wave64推断为4，对应vector load、signed-MSB顺序和suffix pivot按实际宽度分配。HIP pair比较直接使用BF16原始位序，显式处理NaN与signed-zero相等；8个半字比较mask用整型shift打包，CUDA保留原intrinsic。线程512、occupancy3、两阶段radix、top-k quota和page-table接口保持，未强制wave32，也未换用torch topk计算返回值。来源已有说明保留，CUDA特定lane注释按原文保留；HIP差异由本记录说明。

[Source对照](hcu-sglang-development.md#历史-json-快照)（`hcu-bf16-topk-source-alignment.json`）列出全部适配；当时保存的差异补丁经临时副本反向 apply 后与固定 Source 逐字节相同，补丁现可从 Git 历史读取。首轮helper类型限定误将全局bf16x2_t写成device成员，已修正后重新冷编译；未伪造vendor API。

5项公开入口真实GPU检查通过：256宽下空/partial行与任意返回顺序下的精确page slot集合；来源最大width16384/k2048与positive/negative BF16 bins；重复值与signed-zero quota128、唯一且有效索引；有限subnormal位序；Graph中同时改变score、length和page table。普通/最大值参考使用独立topk/page公式，subnormal参考使用整型BF16 rank，均为exact比较而非放宽浮点容差。

Subnormal首轮64/64差异不能归因为GPU：默认CPU float top-k给出129开头索引，关闭CPU flush-denormal后与整数位序同为63开头，kernel整数参考结果正确。初次将该失败直接归因HIP浮点比较的判断不充分，原probe/log保留；最终HIP比较按BF16位语义实现并避免任何flush依赖，不把参考环境修正冒称生产GPU bugfix。NaN沿来源接口不支持；CUDA32仅静态保持原intrinsic/8bin specialization，未在NVIDIA实测。

隔离dev53实际结果：独立空JIT cache冷编译并通过5项真实GPU/Graph检查；416/416 Hook、3个resolution seam、0 errors与85项仓库unittest通过。589包文件与源码/site逐字节相同，wheel SHA256 `3de6fde9d43a45cb9a153a742fd1a30b73766577e63c4ea7ead2411f7b559d78`。资源审计记录新cache的4项编译依赖，受控patch仍标记owner_differs，不混同字节一致与执行证据。完整dev53模型服务尚未执行；该单资源实现完成不关闭其余JIT资源和全DAS范围。

## 67. 2026-11-01 dev54 MoE hash routing 与空 pre-dispatch 接入

核对固定DAS的kernels/ops/moe/dsv4.py与官方差异：HCU应选择已有owned hash_topk JIT而非通用HIP Triton；空输入的非标准stride需在mega-MoE pre-dispatch之前恢复标准空布局。本阶段保留两个完整Source函数与既有native JIT factory，新增HCU范围AROUND并保留非HCU有效原调用链。入口、pre-import alias、真实GPU/Graph、数值与隔离产物验证待实际执行，当前不作完成声明。

## 68. 2026-11-01 dev53 DeepSeek 原配方八卡复验

隔离dev53对应提交 `acb7ae6`，按原TP8/DP8/EP8、DSPARK/DeepEP、Graph32/context32768与64线程加载完成六项严格请求，均正常stop，自有进程清空、端口关闭。589包文件与提交/wheel/site逐字节相同；[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev53-validation-20261101.json`）记录时间、版本、配方与响应哈希。该结论属于dev53，不归用到新增MoE ops Hook的dev54，也不是数据集精度或全DAS迁移完成证明。


dev54边界复核：owned utils.cuh的device::kWarpThreads固定32，hash接口保持topk_fused<=32；首轮64路测试超出Source契约，拒绝属于预期边界，不能据此扩大接口。dev53的top-k constexpr仍按实际逻辑32选择8bins，真实5项GPU结果有效，但先前“HIP64为4bins”的解释不实，已更正。未改全局warp常量或强制底层执行模式。


dev54隔离GPU的7项边界检查中6项通过，零token hash触发Source的零grid HIP launch错误。dev55在hash与同header的mask host入口完成参数核验后、发射前对num_tokens==0直接返回；非空数学、warp、PDL、路由与page布局不变。当时保存的差异补丁保留 Source 差异，现可从 Git 历史读取；失败dev54 wheel/cache/log不覆盖。dev55冷编译与隔离重验待实际完成。


隔离dev55结果：7项真实GPU/Graph检查全部通过；4项CPU契约及85项仓库测试已在本阶段执行，当前418/418 Hook、3个resolution seam、0 errors。590包文件与源码/site逐字节相同，wheel SHA256 `8e25ca64434c064581b177ee7282fe7b75c401bc8b23320ff66d93fc10c11fac`。hash/mask两份新JIT清单均引用当前owned header，精确patch反向恢复固定Source；资源审计仍将受控差异标为owner_differs。完整dev55原配方服务待执行，不挪用dev53结果；其余DAS待办保持原范围。

## 69. 2026-11-01 HCU BF16→FP32 GEMM 的Source与执行核验

继续使用已冻结dev55验证既有owned实现，不把证据补齐伪装成新运行时版本。HCU helper全部4个函数AST与Source相同；gemm dispatcher全部17个函数在仅重定位函数内owned helper import后AST相同。平台检测与模块路径由owned命名空间承接。[对照记录](hcu-sglang-development.md#历史-json-快照)（`hcu-bf16-fp32-source-alignment.json`）保留两份来源/owner摘要。7项DAS原始dispatch CPU测试迁入本仓执行环境并通过。

Source自动调优profile限定gfx936，当前机器gfx938应保留原策略，不能为让原始GPU测试中的SGL断言通过而伪造profile；另通过显式sgl选择检查gfx938真实内核。待执行普通及split-K、M16/M8边界、最大M64、输出清零、独立CPU double参考、真实公共Hook和Graph重放；不预先声明GPU或性能结果。


dev55八卡于Graph捕获失败：HashTopK收到BF16 router_logits，Source JIT只收FP32，自有进程和端口已清理。沿producer定位Source MoEGate.forward在HCU DSV4通过linear_bf16_fp32生成FP32，而当前native gate走非CUDA的F.linear产生BF16。dev56迁入完整Source gate构造与forward，保留router配置dtype、输入weight dtype转换、CP边界、tiny/AITER/auto优先级及已有条件；不在hash consumer强制cast。所有Source说明与许可保留，super绑定到原MoEGate的父类，非HCU保留原链。CPU/GPU producer→consumer和原TP8配方复验待执行。


Source工作树执行结果：gate的5项CPU与2项真实producer→hash GPU/Graph通过，GEMM的7项原始CPU方法和6项GPU通过（10个直接kernel shape，含普通/split8/split4、M16和M8边界、M64、重复清零及split-K Graph）。GEMM普通/显式路径用CPU double参考，rtol2e-4/atol2e-5；精确整数fixture为0/0。初次auto参考错误地假设FP32累加输出，Source在HCU明确先BF16输出再.float()，现按相同Source输出契约将CPU double结果round到BF16再FP32，exact通过；未改运行时后端或放宽显式kernel阈值。

[dev55失败摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev55-failure-20261101.json`）单独保留原配方、提交、590包文件一致性、实际dtype错误与清理，不将失败运行计为通过。新gate的[Source对照](hcu-sglang-development.md#历史-json-快照)（`hcu-deepseek-gate-source-alignment.json`）明确仅两方法完成，deepseek_v2.py其余差异仍待审计。dev56隔离wheel/完整原配方验证按实际结果补记。


隔离dev56实际结果：gate 2项GPU/Graph与5项CPU、GEMM 6项GPU与7项原始CPU均通过；420/420 Hook、3个resolution seam、0 errors与85项仓库unittest通过。591包文件与源码/site逐字节相同，wheel SHA256 `ace94cd214bf842056eb11fb102b9b9e0c47f60a3feffccbcf9f396dc84859a5`。新cache依赖清单中的linear header与固定Source/owner/wheel同字节，真实执行由GPU用例独立证明。当前只证明gate两方法和已核对的GEMM实现，完整dev56原配方与其他DAS差异继续待验。

## 70. 2026-11-01 dev56 原配方八卡验证与MoE路由全量接入

隔离dev56/提交34ff4e9于08:33:06–08:38:46按原TP8/DP8/EP8、DSPARK/DeepEP与Graph32/context32768完成六项请求，均正常stop、自有进程清空与端口关闭。591包文件与提交/wheel/site相同，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev56-validation-20261101.json`）固定产物与响应摘要。证明gate producer修复越过dev55原故障，不代表所有DAS功能完成。

继续迁入完整TopK与HashTopK来源模块及合成EP均衡helper；已确认相同AST的9个共享类型复用native身份，方法super显式绑定原类父级，保留来源许可/注释和条件custom-op注册。替换旧单分支softmax注册入口，HCU范围接入全部7个变化helper、TopK的3个变化方法与HashTopK的2个变化方法。模拟EP均衡按Source默认关闭，仅作合成性能基准，不用于精度结论。Source对照、导入/契约/GPU与隔离/原配方验证待实际执行。


首次真实LightOP GPU检查3/5通过；V4.1 int64/padding融合两项在Source遗留函数名_eplb_remap_enabled处NameError，该文件实际定义的是is_expert_remapping_enabled。仅将该调用修正到实际Source谓词，保留所有融合条件和开关，并增加EPLB开启必须拒绝融合的策略回归；不通过关闭融合规避错误。


Source路由的6项CPU契约与EP helper的5项独立Python oracle检查通过，原class与owned factory均能构造，9个共享类型身份一致。隔离dev57的7项GPU/Graph suite与1项额外DeepEP共享槽位检查通过：真实LightOP softmax、sqrtsoftplus、V4.1 int64/padding融合及改变logits/有效行数的Graph；TopK/HashTopK合成模式保留weights/shared列；共享槽位只重映射一次，并在最后屏蔽padded routes。595包文件与源码/site相同，wheel SHA256 `8eddc8e9a4ed2d877fc8765f2a0e6ac4f5060e83b3f9ae18ff20592c60f1edd3`。

[完整Source对照与patch](hcu-sglang-development.md#历史-json-快照)（`hcu-topk-routing-source-alignment.json`）可反向恢复固定Source字节。EPLB负向单元初次未发布server args，按Source契约代表“无实际mapping”；补齐发布状态fixture后，EPLB开启正确拒绝融合，没有修改predicate本体或禁用优化。TopK/HashTopK文件继续in_progress：当前native LPLBSolver.solve只收topk_ids，Source新增load-aware solver接收有效token数，实际solver/collective尚待迁入验证；全局AITER环境仍未完成兼容，不从LightOP结果外推。完整dev57原八卡配方继续待验。


隔离dev57收尾：431/431 Hook、3个resolution seam、0 errors与85项仓库unittest通过；8项实际GPU/Graph和11项CPU证据按上述范围记录。L0/Skill/guide门禁及实际宽窄屏检索、阅读与菜单检查通过。原配方八卡服务仍需以本次产物另跑，不归用dev56模型结果；全部DAS范围保持未完成。

## 71. 2026-11-01 load-aware replica solver 接入

迁入Source Triton count/water-fill/sample、完整solver模块与dispatch函数，复用未改变字段的native dispatch-info类身份；接通初始化工厂、ModelRunner初始化门控和重平衡后的solver重建。CLI只扩展现有action的choices，验证沿原解析链追加Source load-aware的A2A/ROCm/冗余expert约束，不改冻结seed字段或Struct定义。Source工厂错误地将静态LP专用kwargs传给load-aware构造器；现按算法传参，并拒绝以静态LP概率配置load-aware。Source核验、CLI/worker往返、边界、实际GPU与Graph均待验证，不预先声明功能完成。


Source GPU边界6项初测3项失败：drop/shared ID会越过counts切片并修改测试私有前后哨兵；非连续routed列在count与sample中被按dense展平读取。现count对logical ID加0..num_logical范围mask，dispatch对无效ID返回-1并屏蔽table读取，两处公共入口先连续化真实routed布局；保留water-fill算法、采样、有效行数设备指针和无collective设计。原失败日志与哨兵fixture保留，正确性/Graph重验待实际完成。CPU静态LP的原始全宽slice是共享存储view，测试改为核对内部缓存身份及原tensor相同data_ptr，没有改LP运行时。


Producer→dispatch集成检查发现metadata并非仅Literal变化：Source还新增layer_id/source_rank采样种子字段，native dataclass不能接收该kwargs。现用完整Source dataclass继承native，保留isinstance兼容并通过原init_new classmethod产生完整owned实例；legacy手工info缺少种子字段时采用Source默认0。Native类型对象保留，返回类型有意是兼容子类，不再声称两者身份相同；新增factory→solver→TopK/Hash consumer检查待执行。


抽取ModelRunner方法的集成模块补齐继承自Source model_runner.py的原版权/Apache声明；dev58已冻结，不覆盖其wheel，以dev59保存该许可声明并重验当前产物。该项不添加说明性runtime注释或改变函数计算逻辑。


隔离dev58实际结果：8项真实kernel GPU检查（含256x264完整padded replica表）、2项原生factory→metadata→solver→TopK/Hash pipeline GPU、7项CPU与85项仓库测试通过；完整CLI采用原八卡配方加load-aware/冗余expert参数，正常ServerArgs post-init/resolution与pickle往返均保持算法和值，不跳过解析阶段。只表示配置与单设备数学/调用链成立，未启动load-aware模型服务。

Source load-aware本来就不做每层EP collective，不能把它描述成尚待补all-reduce；仍需以实际8卡dispatch/model变体验证组合。原dev57原配方已于09:02:55–09:08:39六项请求全过、自有进程为空、端口关闭，[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-dev57-validation-20261101.json`）固定595包文件与8af8abf/wheel/site同字节。该结果不归用到当前新EPLB产物。


隔离dev59收尾：600包文件与源码/site逐字节一致，wheel SHA256 `7676b5ab0ef16aba4edf831119e7e8298ddfb60644fc944543f401f687ed9a00`。当前artifact的2项public GPU pipeline、7项CPU、437/437 Hook、3个resolution seam、0 errors及85项仓库测试通过；完整CLI/resolution/pickle再次通过。与dev58相比，唯一package差异是integration.py继承许可头，函数AST相同，8项kernel GPU测试对应的全部代码字节相同；保留分产物证据，不把历史运行冒称当前重跑。L0/Skill/guide与实际宽窄屏验收通过。后续以原八卡配方加显式load-aware/冗余8专家参数运行功能变体，原参数保留；尚未声明模型精度、跨rank负载或性能。

## 72. 2026-11-01 完整replica元数据与静态locality-fair策略

原生_compute_logical_to_all_physical_map会对所有A2A算法折叠nearest副本，Source只允许static+nearest折叠；这会使load-aware/LP看不到完整候选。迁入Source全部4个变化/新增helper，复用其余native元数据类与helper；仅在原生尚无ep_static_dispatch_policy字段时通过进程配置读取Source默认nearest与locality_fair，标准CLI参数由插件sidecar管理并在seed解析前传给workers，不写未声明的冻结字段。新增策略仅允许static，保留GPU→node→remote局部性优先与静态source-rank公平，不伪称动态token负载均衡。当前dev59服务保持其冻结产物，新的元数据验证与后续8卡复验待执行。


Source CPU 8项通过：load-aware/LP/dynamic全候选、static nearest与旧函数相同、locality_fair优先GPU/node与静态公平、非法topology、CLI/worker进程环境继承、规则与非HCU回退，以及原生metadata builder→真实solver保留复制专家计数。初次对照把原函数存成模块变量，被正式alias propagation一起替换，修正为容器保存原callable后，旧函数确实只保留1候选，新函数保留2。该fixture修正没有改变生产逻辑。原dev59变体09:43:15–09:53:14六项请求通过并清理，[摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-load-aware-dev59-validation-20261101.json`）明确旧候选折叠限制，不能据此关闭均衡功能验证。


隔离dev60的2项GPU检查通过原生metadata工厂→真实solver→原生公开dispatch，完整候选使num_replicated为4而非退化；GPU static/locality_fair元数据表也保持全部候选及正确device/dtype。8项CPU通过并验证sidecar值在worker子进程中继承；完整正常CLI/ServerArgs post-init/resolution/pickle对static/locality_fair+冗余8参数通过。601包文件与源码/site一致，wheel SHA256 `43e2eb0f125976ee6b29a008bcf068ba08a9be66cb8680d72c19b4ca7d304c99`。模型尚待重跑，单设备rank-metadata fixture不等于实际跨rank负载或性能结论。


隔离dev60收尾：439/439 Hook、3个resolution seam、0 errors及85项仓库unittest通过；L0、Skill元信息、guide快照与实际宽窄屏检索/阅读/菜单检查通过。增加启动日志汇总每层实际复制逻辑专家数，后续完整候选八卡运行需看到非零replica计数，不能仅以六个回答通过判断均衡链已生效。全DAS与实际负载/性能范围继续未完成。

## 73. 2026-11-01 EPLB dispatch统计与固定形状int64归约

dev60实际八卡启动日志已在全部8个rank记录43层load-aware solver、每层复制逻辑专家数[8]，与旧nearest折叠不同；服务仍运行，未提前记录请求通过。继续迁入expert_distribution.py全部变化：capture期间不collect；DeepEP auto从normal/low-latency实际dispatch累加，避免padded top-k id误计expert0；窗口先本地sum成固定形状int64再all_reduce，支持rank步数不同与大计数。复用native recorder/gatherer/accumulator类和其余方法，新增auto类继承native低延迟gatherer；保留Source许可/注释。CPU、真实Gloo归约和GPU检查按实际结果补记。


Source统计器验证：5项CPU与2项真实GPU/Graph通过，DeepEP auto normal+low-latency累加真实buffer，伪top-k padded IDs不增加计数；实际CUDAGraph capture跳过collect/host append。真实2-rank Gloo的窗口分别为1/3步和0/2步，归约shape固定[1,2]、dtype int64，输出[40,48]与[2**32,6]精确。该证据是CPU Gloo，不冒称GPU collective或性能；隔离8-rank NCCL/RCCL正在执行。

[dev60八卡摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-load-aware-dev60-validation-20261101.json`）记录10:02:15–10:07:53六项请求正常stop、全部8rank各43层solver与复制专家[8]、601包文件与13497b5/wheel/site相同以及清理。它验证完整候选功能变体的短生成，不是数据集准确率或实际dispatch负载均衡量化结果；新的统计器后续另验。


隔离dev61：602包文件与源码/site逐字节一致，wheel SHA256 `5267f9717f0e1db1c0827900dca68f95692d234ab5fab28021473f8cba7cc3f0`。5项CPU与2项GPU/Graph重验通过；真实8-rank NCCL/RCCL在各rank本地窗口1..8步时全rank得到[480,216]，七个空窗口与rank7两个大计数窗口全rank得到[2**32,6]，shape[1,2]/int64保持，process group销毁正常。[独立collective摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-expert-recording-collective-validation-20261101.json`）固定各rank结果哈希与范围；这是合成counter correctness，不是模型dispatch负载或通信吞吐。

后续模型验证使用单独的任务controller，在本人loopback服务ready后调用公开start/stop/dump recorder端点并保存响应，原始controller不改；模型参数沿dev60完整候选load-aware变体，仅追加stat recorder与明确dump目录。API/实际dump与模型结果未完成前不声明recording服务集成通过。


隔离dev61最终门禁443/443 Hook、3个resolution seam、0 errors及85项仓库测试通过，L0/Skill/guide与实际宽窄屏交互验收通过。原始Source变更函数/class AST经native globals和staticmethod搬移规范化相同；新服务与EPLB真实模型统计仍保持待验，全DAS范围未关闭。

## 74. 2026-11-01 DeepEP Graph capture/replay layout 所有权

Source runner_utils/deepep_adapter.py完整4方法新增capture_end保存LL layout、replay先恢复layout再设置dispatch mode；Source decode runner.capture_one_shape在backend实际capture完成后调用capture_end。当前owned DeepEPBuffer已有layout API但缺少这对调用链，现迁入完整Source adapter（继承原native class以保留isinstance）及完整Source producer方法，仅将未变native globals显式限定。生产者和消费者同时接通，不只修改replay或假设上一模型布局仍正确。来源注释/版权/docstring保留，不新增说明性runtime注释。CPU顺序/跨模型状态与实际Graph/缓冲区/八卡复验待执行。


实际dev61录制服务六项生成与start/stop成功，8rank均记录after all_reduce；rank0在file dump分支因搬移时遗漏time全局限定而NameError，API连接断开，服务判failed并清理。这是本轮实现缺口，保留原失败证据；修正为native N.time并新增原生_StatAccumulator.dump(file)端到端落盘测试，而不是只测_dump_to_file helper。新Graph producer测试目标类名纠正为当前DecodeCudaGraphRunner；不以Hook注册日志替代实际入口断言。


[dev61真实服务失败摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-recording-dev61-failure-20261101.json`）记录602包文件与184ebf1/wheel/site相同、六项严格生成通过、start/stop200及全部8rank after-all_reduce；rank0最终time NameError导致dump失败/连接断开，进程与端口已清理。此结果保持失败，不因生成或归约成功冒称录制集成通过。修正后的Source完整file branch与free-global检查通过；隔离dev62的5项Graph protocol CPU通过。当前603包文件与源码/site一致，wheel SHA256 `ea5404376812f4e2c93a43222067123ad4ce2075116850f0aa00404774cf86d7`，最后门禁与同profile真实服务重验继续待完成。


隔离dev62最终结果：5项Graph CPU protocol与7项recorder CPU（含public dump(file)、free globals）通过；445/445 Hook、3个resolution seam、0 errors及85项仓库测试通过，603包文件同源码/site。L0/Skill/guide与实际宽窄屏检索/阅读/菜单验收通过。新的layout控制无伪造GPU/RDMA结果，仍须同profile实际八卡Graph与start/stop/dump重跑确认；全DAS、数据集精度、实际dispatch负载/性能范围继续未完成。

## 75. 2026-11-01 dev62 录制服务结果与固定数学子集方法

dev62于10:39:39–10:45:24完成六项严格生成及本人loopback start/stop/dump，三端点均200，自有进程清空、端口关闭。603包文件与56043f0/wheel/site逐字节相同，全部8rank各43层solver计数[8]；[独立摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-load-aware-recording-dev62-validation-20261101.json`）固定版本与dump。rank0文件为int64[43,256]、非负、43层全有计数，总和4548352，SHA256为9aaf3d3b872b1471a2a40ea57dcbf8c6b72a34bcbd12448d037bbd8e35d22cd4。它是dispatch计算工作，可能含expert对齐/padding，不当成唯一语义token或性能改善。旧dev61失败记录保留。

新增一次请求、保存逐题原始数据的runner与离线scorer；模型身份/正常stop在数学提取前检查，错误和截断留在分母。冻结官方GSM8K commit与SHA256，按当前SGLang协议使用前5题prefix及后128题评分且互斥，共享库不复制整份数据。目前仅完成方法/协议测试与数据准备，真实128题和同配置DAS基线待执行，不预先声明精度通过。操作与范围见[验证指南](validation.md#固定-gsm8k-子集与原始响应验收)。

新增工具的6项契约测试与本地/容器完整91项仓库测试通过：分离数学错误与传输无效、拒绝截断/错误模型、prefix隔离与索引检查、缺失样本留在分母，以及真实loopback测试HTTP服务验证逐题原始数据和500错误不重试。L0/Skill/guide与实际宽窄屏验收通过。此次只改方法/工具/证据，hcu_sglang运行时与冻结dev62的603文件不变；数据集采集仍待执行，不将工具测试或旧六题作为128题结果。

## 76. 2026-11-01 固定128题测量与匹配对照结果

冻结dev62的load-aware/redundant8/stat功能变体完成128题：127正确、0无效、准确率0.9921875；独立离线复算一致，128份request/response/transport均齐全。[证据摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-gsm8k128-feature-dev62-validation-20261101.json`）固定603包文件、56043f0/runtime与f773a25/method、数据SHA、ordered raw hashes和清理。唯一oracle不一致sample119原样保留：expected95200、predicted99077，正常stop且有效回答；不重试、改标签或从分母剔除。该子集未建立通用准确率或DAS回归结论。

基础配方匹配对照已完成：DAS 127/128（99.21875%），plugin 126/128（98.4375%），两端均0无效响应；相差1题、0.78125个百分点。126题双方正确，sample12仅DAS正确，sample119双方错误；原始答案、模型回答及一次请求记录保留，不重试或改标签。用户明确“无需完全对齐，128题大致一样即可”，本次结果按此接受，不据此推导未来统一阈值。见[成对证据](hcu-sglang-development.md#历史-json-快照)（`hcu-gsm8k128-paired-controls-20261101.json`）。

二者使用同一基础8卡配方、canonical decode graph flag、优化环境、权重路径、数据、prefix、采样和并发；原始DAS只读且跳过general Hook，两端六项短回答检查通过、128份request/response/transport齐全、进程与端口完成清理。比较范围是声明参数与环境；另存的正常启动配置重建并非服务当时的live server_info，schema差异保留，不宣称全部有效配置相同。功能变体127/128单独报告，不混入基础匹配对照。

新增compare工具独立复算并拒绝配置不匹配，4项比较契约覆盖相同总分但不同错题、功能标志与优化环境差异及允许的输出路径差异。精度子集按用户标准接受；全DAS迁移和性能验证继续按各自范围推进。

## 77. 2026-11-01 dLLM 独立上下文编码的 Graph 批大小限制

固定DAS的base_cuda_graph_runner仅在get_batch_sizes_to_capture新增DllmConfig请求上限；现迁入完整Source函数至graph_batch，沿聚合register注册HCU AROUND，非HCU返回当前有效original。配置由原生DllmConfig.from_server_args解析，只有requires_separate_context_encoding时取pool size与配置max_running_requests的较小值；保留原先ceil alignment、captured_req_width、TBO和compile列表逻辑，不能改成简单截断既有结果。来源许可、函数注释及docstring保留，不新增说明性runtime注释。

新增真实原生配置解析与预导入decode/runner公共别名测试：Gemma4Renoise单独上下文路径、默认1请求、pool上限、alignment/width/TBO、普通decode与非separate dLLM不变、非HCU保留已有wrapper。模型配置读取用fixture隔离权重下载，实际算法和DllmConfig保留；这是CPU控制流验证，不能宣称Gemma模型GPU Graph或生成精度通过。隔离dev63产物与正式Hook/仓库门禁按实际结果补记。

隔离dev63门禁完成：604包文件与源码/site逐字节相同，wheel SHA256 b28a3dd1befcfb80e715defa8bfae0875c0907032164b44c2cb21293e0ba8f4a。6项批大小CPU测试、5项既有DeepEP Graph协议测试、446/446 Hook与3个resolution seam均通过且0 errors；本地与容器95项仓库测试、L0、Skill元信息、guide快照和实际宽窄屏交互通过。当前按原八卡基础配方启动独立服务验证普通模型回归，不重复追求已接受的128题完全对齐；服务结果另记。未验证的实际扩散模型路径保持未验证，全DAS迁移未完成。

[dev63八卡回归摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-graph-batch-dev63-validation-20261101.json`）：11:38:15–11:43:57按原基础配方完成六项严格生成，全部HTTP200、完整最终答案正确、正常stop，自有进程为空且端口关闭；604包文件与84f961e/wheel/site相同。DSPARK/DeepEP/Graph及原优化环境保持。该模型为普通解码，验证新函数在此路径没有阻断实际Graph捕获和服务；不能据此宣称Gemma4Renoise GPU分支、吞吐或全DAS迁移完成。已接受的dev62 GSM8K128对照不归用为dev63重跑结果。

## 78. 2026-11-01 Graph 初始化的 PP 预算、混合层与 H16 缓存释放

迁入固定Source cuda_graph_setup全部6个变化/新增函数：混合attention/MoE局部覆盖检查、保留尾部纯MoE的全局索引、H16捕获后同步释放、PP内存预算、完整capture_cuda_graphs与capture_prefill_graph调用方。复用native记录类型和不变helper；预算initialized状态仍写原生模块，不产生插件副本。现有4个入口为HCU AROUND，非HCU保留当前有效original；新增2个helper由owned调用方使用。Source完整函数AST在native globals限定、模块状态写入及相同HCU检测映射后一致，原注释/docstring保留，不新增说明性runtime注释。

待验：真实调用方/预导入别名、尾部纯MoE、洞/重复层、PP组与native预算状态、capture/finalize/cache释放顺序、非HCU回退。CPU fixture控制流与实际collective/GPU/模型服务分别记录，不把模拟内存查询或runner构造当作模型Graph通过。

Source控制流9项通过，包括完整public prefill/capture入口。真实4-rank Gloo在PP2时rank0/1执行本组sum=3，rank2/3执行末级TP内存MIN并由native setter得到2684354560字节；切换PP1后全rank得到3489660928字节，[证据](hcu-sglang-development.md#历史-json-快照)（`hcu-graph-setup-collective-validation-20261101.json`）固定原始输出哈希。CUDA显存查询是fixture，归约与process group真实，不冒称GPU collective或实际PP模型。隔离dev64的1项真实GPU测试通过：实际CUDAGraph捕获后调用native platform synchronize/empty_cache，两次变输入replay精确；这是allocator/小型Graph安全性，不是H16 kernel或模型验证。

[隔离dev64门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-graph-setup-gates-validation-20261101.json`）完成：605包文件与源码/site相同，wheel SHA256 b3d040c862457b000406b574096bc2cf52ac6980045343f5c0fb7dfc9091cd58；450/450 Hook、3个resolution seam、0 errors，9项新控制流、6项既有批大小与本地/容器95项仓库测试通过。L0、Skill元信息、guide快照及实际宽窄屏检索/阅读/菜单验收通过。实际八卡原配方服务仍按独立run继续，未将其提前标为通过；PP/hybrid/H16模型及全DAS迁移范围保持未完成。

[dev64八卡服务摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-graph-setup-dev64-validation-20261101.json`）：11:52:23–11:58:00按原DSPARK/DeepEP/Graph基础配方完成六项严格生成，全部HTTP200、完整答案正确且正常stop，自有进程为空、端口关闭。605包文件与4873fea/wheel/site逐字节相同；实际预算日志24条，owned HCU backend正常加载。该PP1普通模型证明其预算与捕获流程可完成，不外推PP/hybrid/H16模型；也未重复计为128题或性能测量。全DAS迁移保持进行中。

## 79. 2026-11-01 预填充 runner 与 replay 记录契约

迁入固定Source预填充runner全部12个变化/新增方法，owned类继承native以保留类型关系；完整Source构造器显式从native父类的base初始化，不重复调用旧prefill构造器。runner-owned ContextVar scope完整迁入，capture与replay上下文成对接入；原生LogitsProcessorOutput的dataclass子类追加Source三项draft字段，保留官方已有字段与复制生命周期。ForwardBatch沿已有owned schema使用encoder replay元数据。旧官方AttentionBackend缺少的可选prefill_cuda_graph_default_max_seq_len通过getattr(...,None)读取，对应Source基类声明默认值，不写冻结配置或动态补全seed。

变化包括后端默认max_seq_len与本地/DP共用准入、DSA的BCG前缀例外、预热AITER先于backend构造、capture前model prepare、load_batch保留encoder replay字段、V4.1 replay input IDs、MegaMoE valid-token刷新、trim保留draft top-k，以及Full replay等待KV层加载。保留来源注释/许可/docstring。构造、元数据、公开execute、scope生命周期与实际GPU/模型验证按本次证据补记，不以类替换日志代替行为验证。

配对迁入Source完整调度_local_prefill_cuda_graph_vote，使backend vote与max_seq_len在schedule与forward两端读取一致；MegaMoE仅迁入runtime selector和graph token setter，沿native对称buffer registry更新，未迁入其余standalone backend/kernel。Logits、MegaMoE及DP文件仍标in_progress。13项CPU测试通过，构造夹具首轮漏attn_tp_sequence_sharded修正后完整构造完成；GPU夹具首轮漏prefill_backend_name，补齐后隔离dev65的真实primitive Graph经公开load/execute/body/trim两次变输入通过，encoder metadata、prepared IDs、hidden states与draft top-k均验证。两次夹具失败原始日志保留，不是生产补丁或虚假模型结果。实际八卡显式BCG prefill功能变体继续执行，保留原decode/DSPARK/DeepEP优化，不提前声明服务或模型replay hit通过。

[隔离dev65门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-prefill-runner-gates-validation-20261101.json`）完成：610包文件与源码/site一致，wheel SHA256 469b7a6fee61cada806a89ac9d7167e79be67aab31f91a19c80d6a5b22c33079；453/453 Hook、3个resolution seam、0 errors。隔离13项prefill CPU、9项既有Graph setup、1项真实GPU公开execute与本地/容器95项仓库测试通过，L0/Skill/guide及实际宽窄屏交互通过。原始8卡基础配方仅新增显式breakable prefill、64/128 token buckets、固定context/sequence上限256的功能变体正在执行；它不是“原配方未变”的基线，也不能将六题服务结果推为128题重跑或DP模型Graph hit。

## 80. 2026-11-01 真实 BCG 捕获通过后的 MLP 同步投票缺口

[dev65失败证据](hcu-sglang-development.md#历史-json-快照)（`hcu-prefill-dev65-failure-20261101.json`）固定b017aeb的610包文件与wheel/site一致：八个rank均完成BCG prefill64/128捕获，但scheduler启动时旧prepare_mlp_sync_batch_raw未传Source vote新必填num_tokens，TypeError导致ready前退出，自有进程和端口已清理。这是迁移调用链缺口，旧13项CPU直调vote未覆盖生产入口；不能以捕获完成或primitive GPU测试称服务成功。

修正迁入完整Source MLP producer、同步记录的12列协议/归约、batch metadata更新与elastic拓扑校验；配套完整CPU-only CP token geometry、mixed-replica归一化和encoder replay计数helper。ScheduleBatch追加声明的global_cp_num_tokens以保留dataclass复制；MLPSyncBatchInfo继承native并迁入全部方法。HCU CP-v2环境字段保留Source默认False，不写冻结seed；缺少可选backend folds属性按Source基类默认False读取。真实公共prepare入口新增修复前反例，Source同步组/CP行宽与消费路径按CPU/真实Gloo/模型分别验收。此阶段不宣称剩余CP模型/worker carrier与整个DP文件完成。

Source的8个完整同步函数/方法与7个完整计数/拓扑helper经native globals、owned import及相同默认属性读取规范化AST一致。新增6项CPU通过，保留旧公共producer缺参反例，新公共producer将3+128=131折叠行传给vote与batch metadata；记录12列、ScheduleBatch复制/pickle通过。[真实四进程Gloo](hcu-sglang-development.md#历史-json-快照)（`hcu-prefill-sync-collective-validation-20261101.json`）覆盖CPU gather+broadcast、world all-reduce、DP2/CP2混合布局归一化及子组[1,2,3]的global root1。dev66的612包文件与源码/site相同；同一八卡BCG配置正重跑，失败dev65证据不改写，GPU primitive旧dev65结果保持其artifact归属。

[隔离dev66门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-prefill-sync-gates-validation-20261101.json`）：612包文件与源码/site相同，wheel SHA256 0f720444c16cd2ab081c8eee768c29ba950c99dc5d118893fc3d25cbdbc702e2；458/458 Hook、3个resolution seam、0 errors，6项同步CPU、13项prefill CPU及本地/容器95项仓库测试通过。Source Gloo证据字节与本产物相同，旧dev65 primitive GPU结果没有改记为dev66重跑。L0/Skill/guide与实际宽窄屏检索/阅读/菜单通过；相同BCG feature服务结果仍待完成。

[dev66同配置八卡BCG服务摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-prefill-bcg-dev66-validation-20261101.json`）：12:35:06–12:40:58完整通过，全部8rank完成目标prefill breakable64/128捕获，随后decode/verify捕获与六项严格生成通过，HTTP200、完整最终答案和正常stop均满足；自有进程清空、端口关闭。612包文件与c61fb5c/wheel/site相同。与dev65失败相比仅运行时修正及输出标识/端口变化，配方和BCG feature参数一致；没有关闭prefill、DSPARK、DeepEP或原优化来回避问题。该证据证明实际模型capture初始化与服务回归，不证明请求实际命中BCG replay、DP混合请求、CP/elastic模型、128题重跑或性能。旧dev65失败保留，全DAS迁移未完成。

## 81. 2026-11-01 Encoder SWA replay 完整折叠与 worker 生命周期

迁入Source完整encoder_swa_replay模块（FoldedExtend、批量legacy replay、fold/drop、window reset、Engram history与执行计数），并迁入完整TpModelWorker.forward_batch_generation方法，将新return_hidden_states_before_norm参数、折叠后FB生产、late-tail行号回映射及返回原调度KV plan成对接通。复用native未变GenerationBatchResult与其余worker方法；HCU AROUND，非HCU保留effective original。Engram history_row完整Source方法以显式receiver helper复用，避免给native类注入未声明方法；其余Engram变化仍待迁移。原计数模块导入唯一owned replay_len/folded_replay_rows，避免重复owner。保留来源注释/docstring/版权许可；旧backend缺可选folds属性按Source基类默认False。

本阶段验收从公开worker入口检查折叠行生产、隐藏态/drop消费、return-kv plan身份和legacy先重播再extend顺序。ForwardBatch初始化/模型计算的昂贵fixture与真实张量/GPU/模型分开记录，不把源AST或Hook计数解释为cache-hit模型精度。

8项CPU通过：137行fold回5个scheduled rows、batch未变、2个legacy replay合成1次forward、dense/late-tail行回映射、clamped Engram history、公开worker fold与非fold两种分发，以及原调度plan身份。隔离dev67的真实GPU张量与primitive CUDAGraph在变输入后dense/late-tail映射精确。源码14个encoder符号、完整worker方法与Engram history_row经native globals/owned import/receiver/docstring缩进规范化一致。调度PrefillAdder预算和模型feature validator仍有Source差异，不将本阶段声明为整个encoder feature链已完成。

预检发现旧snapshot_control_resolution脚本只创建seed/读resolved_view，未调用resolve_once；已修正历史GSM8K共享分析范围，保留原始种子差异及分数，不把它解释为effective/live配置。新的显式resolve_once对当前0731 Flash配置拒绝encoder replay：requires DeepSeek-V4.1。model-query另找到匹配model_type=deepseek_v41的V4.1-Flash，配置与容器可见性已读验；完整模型feature仍待其合法参数与预算迁移验证。当前八卡BCG回归使用原0731模型且未启用encoder flag，不冒称encoder cache-hit服务验证。

[dev67分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-encoder-swa-gates-validation-20261101.json`）：614包文件与源码/site一致，wheel SHA256 b741efaa6649b133f4961d6147a47c206735bf8a222da56914044eead37b268e；460/460 Hook、3个resolution seam、0 errors，8项encoder CPU、6项同步CPU、1项真实GPU映射Graph及本地/容器95项仓库测试通过，L0/Skill/guide与实际宽窄屏验收通过。实际resolve_once对V4.1-Flash进一步拒绝当前硬件（CUDA/gfx950限制），与Source保留条件相同；没有绕过硬件/DP约束。当前HCU的完整encoder feature服务仍未验证，普通BCG服务回归另记，不将算法GPU primitive通过外推为该模型能力。

[dev67普通八卡BCG回归](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-prefill-bcg-dev67-validation-20261101.json`）：13:01:45–13:07:31通过，8rank完成prefill捕获、六项严格生成全部HTTP200/正确完整答案/正常stop，自有进程为空、端口关闭。614包文件与cb69307/wheel/site相同。此run明确encoder flag为False，只验证新worker普通生成路径与既有BCG回归，不称encoder cache-hit或兼容硬件模型验证；V4.1预检限制和下一阶段PrefillAdder预算/feature validator差异保留。旧128题分数与其artifact不归用到dev67。

## 82. 2026-11-01 Prefill replay 预算与 feature 校验

迁入Source全部11个变化/新增PrefillAdder方法及冻结admission记录，复用native构造与不变helper；compute预算按page-ceiled或exact原始extend加replay行，KV预算只收page-ceiled extend及headroom。首次命中chunk先扣replay，idle容量失败才defer staged，retraction完成storage admission accounting。配套三个memory budget的完整Source check_prefill接口与Req辅助SWA属性/needs-load-back读出；固定native staged plan仅有SWA，无AUX窗口，明确按0 AUX解释，保留原plan构造ABI，窗口plan生产/传输继续pending。

Source完整features校验和最小128+page预算迁入，保留CUDA/gfx950/HIP/DP等限制及decoder auto声明。源码证明handle_model_capability_adjustments除末尾预算校验外与native AST相同，沿现有具名seam先调用previous再追加Source尾部，并保留INSTANCE早退；不复制旧分支覆盖其他合法适配，不修改冻结seed。实际CPU预算、公开admission与resolve_once配置验证按本轮证据记录，未将gfx938模型encoder feature限制绕过。

隔离dev68的8项预算与5项校验CPU测试通过：旧公开adder将150预算扣成-10、提交25行extend的反例保留；新实现只提交16行extend并收128 replay，chunk余6，KV仅32。143预算不提交，144预算提交首个16-token页并耗尽chunk；exact与DLLM compute分别扣原始/ceiled extend加replay。三种native预算新接口、idle deferral、retraction storage完成及legacy/AUX读出通过。实际具名resolution dispatcher确认previous先执行、重复注册不叠加以及128+page拒绝逻辑；未mock掉预算reader。18个完整Source方法/函数及admission记录AST规范化一致，native capability body除Source尾部外一致。

[dev68分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-prefill-admission-gates-validation-20261101.json`）：619包文件与源码/site一致，wheel SHA256 458c34789eab6969fd1d6b91969dc50dd5218670e6c7d387523438afc548c4c9；466/466 Hook、4个具名resolution seam、0 errors；8项预算、5项校验和本地/容器95项仓库测试通过，L0/Skill/guide与实际宽窄屏通过。实际V4.1 resolve_once在encoder-off下成功，decoder auto=False、per-rank chunk4096、attention DP8/replica DP1；encoder-on仍按Source硬件约束拒绝。另捕获未迁移的V4.1 defaults覆盖显式sparse-prefill问题，不将该预检声称为优化配置交付。普通8GPU BCG回归结果另记；当前改动为CPU调度/接口/配置，未冒称新的GPU kernel数值验收。

[dev68普通八卡BCG回归](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-prefill-bcg-dev68-validation-20261101.json`）：13:46:10–13:52:01通过，全部8rank完成prefill捕获，六项严格生成HTTP200/完整答案正确/正常stop，自有进程为空且端口关闭；619包文件与dd88288/wheel/site相同。encoder flag保持False；该结果验证本次Req/adder/memory-budget接口安装后的普通服务，不证明encoder cache-hit、AUX窗口传输、请求级BCG命中或128题重跑。下一阶段继续迁移V4 defaults/CP和窗口plan生产/传输，全部DAS目标未完成。

## 83. 2026-11-01 V4 attention 默认值与 HCU CP 策略

迁入默认attention后端选择与apply_deepseek_v4_defaults完整Source实现，统一既有Source CP校验所有权；与已有features/budget校验合并覆盖本文件全部变化。显式开启的HCU sparse prefill保留，未显式开启仍按Source HIP默认关闭；auto后端与max-running经声明发布，mega/TRT约束不放宽。CP使用Source HCU规则与统一拓扑声明，保留非HCU/zigzag/TP范围及A2A约束。原有model-specific兼容层保留其余tilelang/FP8开关职责，未以改种子或关闭优化代替迁移。GPU内核未改，Source策略CPU、实际resolve_once环境值与普通八卡回归按本轮证据分开记录。

收敛注册审查：CP校验此前已由current_v4/hcu_backend/arg_groups迁入并注册REPLACE。本轮dev69原型新增AROUND与其同语义叠加，正式报告467个唯一目标揭示合同列表有重复；不将重复计为新能力。最终dev70保留原REPLACE入口，legacy模块只重导出统一v4_defaults函数，去除快照globals副本与新增AROUND，并去重合同。Source策略算法不变，新增别名/单一注册断言；dev69隔离数学run仍使用其冻结原型，结果与最终dev70产物分开记录。

实际解析对照：dev68的0731输入sparse env=1、resolve_once后为False；dev69对0731及V4.1输入/输出均为1。因此旧服务配置中“原优化env保留”只代表声明参数，不能证明此开关有效开启；旧原始分数/日志保持原样。新稀疏路径在原始plain8卡配方上重新固定128题，旧DAS对照与dataset不变且不选择性重试。dev69原型无对应runtime提交，使用不可变build snapshot/wheel/site证据；最终dev70集中CP所有权，实际CLI/门禁/服务分别记录。

[固定128题新稀疏路径测量](hcu-sglang-development.md#历史-json-快照)（`hcu-gsm8k128-sparse-default-dev69-validation-20261101.json`）：冻结dev69原型127/128、0 invalid，384份逐题request/response/transport齐全；独立scorer复算与保存的plain DAS控制组逐题结果相同（127双方正确、1双方错误），没有选择性重试或改标签。比较范围仍为声明参数与env，不声称完整effective配置或权重哈希一致。原型620文件与build snapshot/wheel/site相同，但runtime无对应Git提交，保留其准确归属；最终dev70策略函数AST相同，差异为CP注册收敛，未冒称dev70重跑128题。

[最终dev70门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-v4-defaults-gates-validation-20261101.json`）：620包文件与源码/site相同，wheel SHA256 be336433b63eee297ee126cfcf111d758fbb2076f4301d22bf3ad74b6bc16d33；467/467唯一Hook、4个seam、0 errors。9项默认/CP/alias测试（纠正REPLACE函数由框架包装，不能断言公开wrapper identity）、5项既有feature校验和95项仓库测试通过；0731与V4.1真实resolve_once前/后sparse均1。L0/Skill/guide与实际宽窄屏交互通过。CP/SM100/mega实际模型仍未验证，最终dev70八卡普通回归继续，窗口plan生产/传输等全量DAS范围未关闭。

[最终dev70普通八卡服务](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-sparse-default-dev70-validation-20261101.json`）：14:15:35–14:21:18通过，六项严格生成全部HTTP200/完整答案正确/正常stop，自有进程为空、端口关闭。620包文件与32fb304/wheel/site相同，实际server日志确认保留显式sparse开关；原plain配方的DSPARK/DeepEP/decodeGraph/并行与权重加载保留，未加CP/BCG变体参数。此结果属于最终dev70普通集成，128题127/128仍准确归属于隔离dev69原型；不是CP/SM100/mega模型或吞吐验收。全DAS窗口plan生产/传输及其他pending模块继续未完成。

## 84. 2026-11-01 双窗口计划与树修复后端

作为窗口pipeline迁移前置，迁入完整WindowLoadBackPlan/StagedPrefetchPlan owned记录，暂不替换固定native staged plan的swa_tokens构造ABI；已有Req AUX reader可消费owned windows。迁入Python TreeCore全部3个窗口查询/attach/segment变化方法，按component_type分别识别SWA/AUX tombstone、拆分真实树节点、设置独立数据与LRU/ledger。Rust两项窗口方法按Source仅允许SWA，AUX明确拒绝；沿现有get_tree_core_factory扩展点保留原factory，在实际选择并创建native Rust实例后绑定新方法，不在插件加载时强制编译可选Rust。自定义工厂/子类保留其原行为，非HCU effective original保留。

此阶段不改变pipeline producer与H2D发布，避免新plan先替换旧构造字段而破坏现有caller。测试保留真实TreeCore构造、native组件分片、节点arena与LRU，不mock _split_node或ledger setter；storage/H2D/完整窗口cache模型范围继续pending。

8项CPU通过，保留旧API不接受component_type的反例；使用真实TreeCore构造/native组件split/LRU与账本，验证AUX[2,6)拆成2/4/2三个节点、FULL/SWA字节不变、AUX缺失[0,2)/[6,8)、protected/evictable归属以及pending backup split action。两轮夹具分别补齐只读allocator内部字段与cache session开关，未修改生产算法。隔离dev71的1项真实GPU确认clone设备/存储分离及独立SWA数据；实际native Rust CPU经工厂选中、insert/局部attach/补齐/SWA ledger8通过，AUX明确拒绝。Rust采用原始受锁定Cargo/native来源，输入sglang Git工作树检查仍干净。stage/producer/H2D端尚未迁入，因此owned记录暂未替换native schema，也不声明完整窗口缓存模型通过。

[dev71分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-window-tree-gates-validation-20261101.json`）：623包文件与源码/site一致，wheel SHA256 28b13d4a7d31e45f6b0ac8418cb81fe2f8439e40751ba3f844cc3654e7779344；471/471 Hook、4个seam、0 errors。8项窗口CPU、8项既有预算、本地/容器95项仓库测试通过；1项真实GPU独立数据/clone测试及实际Rust CPU工厂+binding测试通过。5个窗口方法与2个完整Source记录AST规范化一致，Rust加载延迟仅为适配方式变化，不改其SWA算法或AUX guard。L0/Skill/guide与实际宽窄屏检索/阅读/菜单通过。普通八卡回归继续，不将无hicache参数的服务用于证明storage/H2D或窗口cache-hit。

[dev71普通八卡回归](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-sparse-default-dev71-validation-20261101.json`）：14:53:32–14:59:14通过，六项严格生成全部HTTP200/完整答案正确/正常stop，自有进程为空且端口关闭；623包文件与2cb0f1b/wheel/site相同，显式sparse保留。该run未加入hicache/buffer/storage参数，只是新树/factory接口安装后的普通集成，不证明window plan生产、H2D发布或缓存命中；这些下一阶段范围仍pending。原型dev69的128题保持其独立产物归属，不挪作dev71测量；全部DAS目标仍未完成。

## 85. 2026-11-01 多窗口 staged plan 与 H2D 发布

迁入Source BufferModePipeline全部16个变化/新增方法、完整buffer-only双窗口host fence，以及TreeComponent工厂与UnifiedRadixCache.init_hicache生产caller，使用owned windows记录替换该生产/消费闭环中的旧swa_tokens语义。Source未变allocation/queue/ACK核心保留native；缺失区间按组件切host bounce，仅为缺失行排队H2D，resident FULL范围修复树，tail随普通insert发布；完整原始bounce保留到ack。Tail-only backup沿Source False默认，keys和device rows一起裁剪并推进backend prefix context。

固定native SWA组件通过只读view补齐pool_name与完整Source restore mapping helper；已有custom字段/callback原样保留。新Source控制器prefix helper在旧基类缺方法时以显式receiver调用，有现有callback则保留其行为。Root cache retention/readonly-match、其他SWA组件与L3/linker变化仍按独立file scope待迁移，不将generic pipeline迁入解释为所有cache模型完成。测试按真实树修复/接收者与显式传输fixture分层记录。

配套新增PoolName.AUXILIARY_SWA完整Source枚举；捕获的legacy成员保持str/hash键相等，通过copyreg转换后pickle回owned成员，未修改内部Enum表。9项CPU通过：prepare生成SWA[(2,4),(6,8)]、AUX[(4,6),(6,8)]，各仅4行H2D，原三份8行bounce到ACK才释放；分配失败context回滚并保留staging，发布错误保留pending状态并fail-stop，covered窗口移除其派生sidecar。实际TreeCore repair/match保留，cache publication/allocator facade显式作为fixture。public init_hicache与base-component factory、tail keys/rows/prefix、双窗口共享arena fence通过。修正夹具固定prefix长度与原生日志/配置字段后无生产算法改动。隔离dev72 GPU fixture controller经真实pinned host→CUDA stream/event复制，逐池字节oracle及ACK释放顺序通过；不冒称native HiCacheController线程、L3或完整模型cache-hit。

[dev72分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-window-pipeline-gates-validation-20261101.json`）：627包文件与源码/site相同，wheel SHA256 348a661f96d463f063aa3a4eaa41479fbe8da872f487dde9923b24408fcbfe63；476/476 Hook、4个seam、0 errors，9项pipeline CPU、8项树CPU、本地/容器95项仓库测试通过。1项GPU pinned host/stream/event H2D逐池字节与ACK顺序通过，但physical queue/allocator/cache insert facade明确为fixture，不称native controller线程或L3模型。21个完整Source方法/函数及完整PoolName枚举AST规范化一致，legacy字符串键/pickle兼容通过。L0/Skill/guide及实际宽窄屏通过；普通八卡回归继续，其他cache retention/linker/FileIO与全量DAS目标未完成。

[dev72普通八卡集成](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-sparse-default-dev72-validation-20261101.json`）：15:32:59–15:38:41通过，六项严格请求HTTP200/完整答案正确/正常stop，显式sparse保留，自有进程为空、端口关闭；627包文件与8e01b89/wheel/site相同。该run未加hicache/buffer/storage参数，只验证新枚举和pipeline接口安装后的普通集成，不是L3/cache-hit模型验证；GPU H2D使用明确的fixture controller范围，二者不合并成native controller/storage通过。后续retention、readonly匹配、cache/linker/FileIO等Source差异及完整缓存模型继续pending，全量DAS未完成。

## 86. 2026-11-01 FileIO 的 TP 状态与共享 MLA 文件归属

复现旧版两个反例：未限容量时不同 TP rank 的同一 Mamba key 读回首个 rank 的数据；开启容量限制后 MLA 非零 rank 拒绝自己的状态写入。按固定 Source 迁入完整 LRUFileEvictor 类及 HiCacheFile 的 constructor、suffix、metadata warmup 三个完整方法，Mamba 用 TP suffix，MLA KV 继续共享；每个 rank 管自己的 TP 文件，rank 0 额外管理共享文件。公共 lazy factory 解析 owned HiCacheFile 子类，15个未变化 native 方法逐一 AST 比对后继承，读写/临时文件原子替换/commit/abort/batch-v2 保留原生数据路径。

[Source 对齐记录](hcu-sglang-development.md#历史-json-快照)（`hcu-file-backend-source-alignment.json`） 检查完整类和三个方法，不靠局部语句匹配。`tests/runtime/file_backend_cpu.py` 从原生 StorageBackendFactory 构造，真实临时文件和 CPU tensor 读写，覆盖两个反例、其他 rank 文件不被淘汰、metadata 回调/重启扫描、rank 0 双 suffix 启动淘汰、PP/CP、pending 写入保护、失败回滚，以及公共 batch-v2 状态读写与 prefix 命中。batch 的 host pool 为数据夹具，backend 和磁盘 IO 均为真实实现；不将该项解释为控制器线程或完整模型 L3 命中。

精度接受条件按用户补充：128题整体与基线大致一致即可，允许少量差异；无效输出/运行错误仍需修复。原型dev69的127/128和DAS127/128保留原有产物归属，不挪作dev73的测量；本轮 FileIO 不改变模型数学路径，也不重复跑无存储参数的普通服务来证明缓存行为。其余 retention/readonly-match/controller/linker 和全量 DAS 目标继续执行。

[dev73分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-file-backend-gates-validation-20261101.json`）：wheel SHA256 `33dddedb42fb0751d1e66e4c4890ef09b4a61f3a810bebe85ff6d1260ac47970`，629包文件与本轮源码及隔离site逐字节一致。10项FileIO测试、478/478 Hook、4个seam、0 errors，本地/容器95项仓库测试通过；旧实现两个反例均按预期失败，固定来源SHA/clean和文件哈希复核通过。台账将完整FileIO变化按逐文件实现记录，保留未验证的native controller线程、分布式rank进程协调和完整模型L3命中范围；不能从该记录推断全量DAS迁移完成。

## 87. 2026-11-01 Python KV 事件的 LoRA namespace

继续梳理 retention 参数时发现 CacheInitParams 新默认表依赖 KvEventLoraNames，先闭合其 Python 生产/消费。完整迁入 Source events 模块的 LoRANameTable、KvEventLoraNames、KVCacheEventRecorder 三个类；默认事件对已登记的最终 namespace 附加 hash seed，store/remove/parent 链使用同一命名，queue 合并要求 lora_name 相等。保留 publisher 生命周期内的名称，允许 GPU removal 和请求释放后发布 host store；Dynamo 格式仍走原有 adapter ID fallback 与 namespace seed。

[Source 对齐](hcu-sglang-development.md#历史-json-快照)（`hcu-kv-events-source-alignment.json`） 检查完整模块前缀字节、三类及两份完整 scheduler 方法，六个导入 hash helper 与 fixed native AST 相同。原生 public generate/embedding handler 和 elastic namespace 方法保留 original；ContextVar 在外层保存可选 IPC lora_name，namespace seam 在 original 完成后调用完整 Source 登记 helper，finally 恢复上下文。旧 IPC 无名称字段时用 Source 已登记 adapter ID 回退；不改写消息 dataclass。这里仅完成 scheduler 的 KV 名称片段，其余变化继续 in_progress。

测试保留两个 native 反例：默认不同 namespace 的 LoRA ID 冲突、不同名称事件被合并。直接构造和 take 真实 Python recorder，保留普通/Dynamo 兼容，store/remove/parent、请求消失后 host store、disabled 和 context 异常/嵌套。public handler 使用原生 ExitStack 入口与真实注册 namespace seam，昂贵内部 admission 和 elastic namespace 场景显式用数据夹具；不是完整 LoRA 模型部署。原生 UnifiedTreeCore constructor/insert/leaf eviction 的实际事件出口单独验证。修正夹具的 keyword-only 参数、session 配置及 FULL 应走 leaf eviction 的调用后，未改生产算法来迎合断言。Rust tagged binding、发布 socket/router、CacheInitParams/retention 与其余全量 DAS 目标保持待做。

[dev74分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-kv-events-gates-validation-20261101.json`）：12项CPU测试、484/484 Hook、4个seam、0 errors、本地/容器95项仓库测试通过。隔离wheel SHA256 `317d4ba6d6982be22b7b75da952bef5b7ab74c2307e2821585e9a1d4c965de6f`，631包文件与本轮源码及site相同；原生Python树实际insert/leaf eviction产生的store/remove hashes一致。初轮夹具错误日志保留，最终门禁引用修正后的attempt2。后续普通八卡只用于原生scheduler请求路径集成，不替代LoRA事件、Rust或L3模型验证。128题接受“大致一致”的标准保持，本轮不将旧产物分数挪给新wheel。

[dev74普通八卡回归](hcu-sglang-development.md#历史-json-快照)（`hcu-tp8-deepseekv4-sparse-default-dev74-validation-20261101.json`）：16:09:20–16:14:58通过，六项严格请求全部HTTP200/完整答案正确/正常stop，显式sparse保留，自有进程为空、端口关闭；631包文件与14abc7e/wheel/site相同。本轮运行实际经过原生scheduler新增包装后的请求入口，未启用LoRA/KV事件/hicache/storage参数；不将普通生成称为事件路由、Rust binding或完整L3/cache-hit验证。全量DAS、retention及其依赖继续pending，128题历史结果保持各自产物归属。

## 88. 2026-11-01 Owned Rust binding 与宽 token hash

延续 Python KV 事件迁移，完整打包固定 Source 的 Rust crate（22文件，含 Cargo.lock 和测试），按完整 Source converter/recorder 消费新增带 extra_key 的 block_removed tuple。沿原生 public Rust loader 指定 owned workspace 和独立 production/inspection 模块名，保留 mode/features/cache 及显式 custom provider；实际选中原生工厂后校验 binding 身份并接入 Source 事件 recorder，旧 binding 不能与新 ABI 混用。Native capability/custom fallback 保留，只有源码/工具链可用性才允许由插件 workspace 满足；部署不依赖输入 DAS 路径或修改官方树。

Source Rust 同时扩大非负 token 到 int64 域，因此成对迁入完整 Source C++ hash 和 Python 输入转换；普通 u32 页面编码保持原样，宽页面使用0xff tag及little-endian u64，前缀hash与bigram按同一规则连接。C++扩展独立命名，native get_native_hash caller/alias 经正式 Hook 接入。Torch兼容header与rpath使用插件资产，额外编译flags保留，加载可选Rust时才构建；Cargo继续使用--locked。详见 [Source 对齐](hcu-sglang-development.md#历史-json-快照)（`hcu-rust-events-source-alignment.json`）。

dev75为冻结原型：659包文件，真实Rust store/remove与Python recorder及宽hash对照已执行，但未完成owned workspace的backend预检；原型测试还需消费eviction返回的CPU索引。dev76补齐预检后独立冻结，旧原型不挪为最终wheel证明。初轮函数对象identity断言不适用于native REPLACE包装，已改为实际caller alias及数值/事件行为；传输AppleDouble元数据单独清除，未用其解析错误改生产逻辑。CPU夹具会断言并消费返回的FULL索引，原有Python树测试也补齐同一ownership要求。

本轮验证范围是Rust CPU binding、事件/hash与源码/包装契约；没有运行新的八卡模型、Rust GPU/L3/LoRA路由/retention测试，不沿用旧模型分数充当本轮产物测量。用户要求本轮任务收尾后停止目标运行；完成当前验证和本地提交后暂停，完整DAS目标的未完成项保留。

[dev76分范围门禁](hcu-sglang-development.md#历史-json-快照)（`hcu-rust-events-gates-validation-20261101.json`）：659包文件与源码/wheel/site相同，wheel SHA256 `234671c432573204f83d94558dd348f5dd0dc48f51b173fbf1d64a9c6d82cfe7`。487/487 Hook、4个seam、0 errors；10项provider、12项KV事件、本地/容器95项仓库测试通过。真实Rust auto及never缓存复用均通过6组default/Dynamo/namespace事件、12组Rust/C++/hashlib hash、4次负数拒绝及8行SWA恢复；两次binding SHA相同，缺失官方manifest时仍选中owned Rust，返回FULL索引已断言并消费，无ignored destructor错误。完整crate执行`cargo test --locked --release --lib`为930 passed/0 failed/1 ignored；ignored为Source原有不可构造的colliding-page panic用例，未新增skip。固定输入SHA/clean和全部Source资产哈希通过。没有新增八卡服务或数据集测量；本轮收尾后按用户要求暂停目标，剩余DAS工作不标记完成。

提交前的diff检查去除owned events.py末尾多余空行，最终另行冻结dev77：wheel SHA256 `b989298e06102ef3410d1f8836a5ad42cc64bebb4c4239e15ddcba5d0b2aee39`，659文件与源码/site一致。与已测dev76逐文件比较仅该EOF换行不同，其他658包文件完全相同，pyproject仅变版本；dev76门禁保留原归属。dev77另行通过487 Hook及真实never模式全部事件/hash/负数/SWA合同，binding SHA与dev76相同；没有将空行修正描述成算法变更，也没有覆盖原冻结产物。最终本地提交完成后暂停目标。

## 仓库命名与文档清理（2026-11-01）

按 plugin-v3-1101 需求统一需提交文本中的 HCU 命名及大小写，重命名迁移 Skill，移除已由 HCU MLA 模块替代的旧兼容文件。Git 忽略的来源树、环境、构建产物和原始日志不参与替换。

删除 docs 下 95 份不被工具直接消费的 JSON 历史报告和清单，文档索引转到历史快照说明；plans 中的历史证据采用 `git:<提交>:<路径>` 定位。当前工具输入与目标合同继续保存在 plans、templates 与 tests/contracts。重建两份网页；计划签名随纯命名替换刷新，仍保留原采集基线与历史验证语义，本次没有重新采集来源或重做 GPU 验证。

### 历史 JSON 快照

删除的 JSON 可从清理前提交读取，不依赖远端是否已推送。例如在仓库根目录执行：

```bash
git show de390225d615381d3fd02b8d3eed639e5ef529b5:docs/hcu-sglang-targets.json
```

其他历史报告以引用处给出的文件名替换命令中的文件名。清理前工作区备份和本次检查日志位于 ignored `artifacts/plugin-v3-1101-cleanup/`。本次验证结果在提交前记录；历史模型、GPU 和性能结果不视为本次复验。

### 本次检查结果

在指定容器、Python 3.10.12 下执行：L0 通过（474 个 Python、8 个 Skill）；95 项 unittest 通过；229 处 Markdown 锚点核对通过；网页导览、迁移计划快照和执行台账一致性检查通过；需提交文件的旧硬件命名残留为零，docs 下 JSON 为零，Git diff 空白检查通过。

容器默认 site-packages 中的 SGLang 缺少 `ReplicatedParallelGroup`，不满足本仓固定接口；显式使用固定官方 `baa9befa38` 的 python 目录后，10 项 current_linear CPU 回归通过，真实入口加载注册并应用 487/487 个 Hook、4 个具名 resolution seam，加载错误为零。未安装、更新或修改官方源码与容器依赖。

本轮为命名及文档清理，没有执行模型、GPU 数值或性能复验。界面控制权限未开启，网页实际浏览器截图、交互和窄屏视觉验收未执行；生成快照与 Markdown 路径/锚点检查不能替代该视觉验收。

## DAS 分支逻辑对齐（2026-11-02）

需求为 plugin-v3-fix，本节汇总固定来源的模块处置、验证范围与未完成条件；原独立对齐记录已整合到本开发记录。提交按模块组成同一变更系列，存在模块间依赖，使用完整系列进行集成验收。来源只读；仅本地提交。

### 公共运行时与调度

修正 HIP 检测及 FP8/provider 分支，补齐环境变量与 ServerArgs 派生选项；迁入 Req/ScheduleBatch/ForwardBatch 生命周期、CP 和 DSA helper，显式接通冻结配置、元数据和 hidden state 消费者。核心单元 9 项、生命周期 7 项、Forward/CP 13 项及既有 CPU 调度组 64 项通过。未执行完整模型服务；具体 GPU/配置边界见本轮记录与测试。

### 计算与量化

迁入 MegaMoE、DeepEP INT8、Marlin 与 DP 数据流并修正 routed scaling、SlimQuant 返回契约。29 个 runtime 脚本 197 项、13 项针对性单元和 GPU W4A8 3 项通过；deepgemm.mega 完整数值/Graph 未验证。

### Attention 与模型

补齐 MLA/FLA/GDN、Qwen/Bailing/GLM 与多模态调用，保留上游接管及正确 KV/通信归属。CPU 15 项、FLA GPU 4 项通过；完整模型与所有 provider 未验证。

### 缓存与通信拓扑

修复容量、LightOP、SWA/DSV4/MLA、cache builder/retention、DP/CP group 和 prefix 协议；接入完整 LayerSplit page plan producer/consumer。allocator 11、topology 10、prefix 6、LayerSplit CPU 2 项以及真实 Gloo 进程组通过；GPU scatter/gather 在 LayerSplit 测试中用 CPU 数学夹具。

### KDA 配置、池与执行

成对迁入配置生产、原生类型身份、Mamba slot/ring 语义、KDA backend、状态 kernel 与 verify/commit/rollback。配置 7 项、池 CPU 4 项、HIPGraph replay 及 KDA GPU 5 项通过；全模型尚未测试。

### PD 与 DSpark

统一 hidden state 所有权，补齐 prefill/decode/scheduler/ACK/drain/清理、描述符传输与 DSpark worker/model/injector。transport 8、frontend 7、HiCache 5、DSpark 6 项通过，覆盖真实 HTTP/ZMQ 与受控 CPU 字节复制；完整多进程 PD 服务和 TP GPU 传输未验证。

### 聚合、打包与最终门禁

根注册链接通配置、CP/DSA/ForwardBatch、KDA 和 DSpark，package-data 包含 HIP 状态索引源文件；当前 target 合同迁到 tests/contracts，修复安装与 Skill 中失效的旧 JSON 路径。117 项仓库单元全部执行通过；L0 556 Python/8 Skill、226 个锚点及三份生成页面/台账快照检查通过。源码加载 597/597 Hook、4 seam、0 errors；721 个 wheel 包文件与最终源文件相同。具体 SHA 与验证边界见本轮记录。未部署、未推送，完整模型与缺失 vendor provider 的 lane 保持未验证；网页实际视觉检查受界面权限限制未执行。

## 2026-11-02 当前插件内嵌源码生成

按 hcu-plugin-backtrack Skill，将当前插件与固定官方 `baa9befa381511cd4d56f83980951e5a45fffc6d` 组合为 `output-backtrack` 独立 Git 源码树，输出分支为 `embedded-hcu`。原插件存在未提交的文档整理，故在 ignored `artifacts/backtrack-20261102/plugin-input` 保存完整工作区快照；生成输入提交为 `00a9be2c935d0b237fbd7f06ed53f57e40ffa6e0`，运行时文件逐字节等于原插件。没有在原仓库自动提交或清理用户变更，原两输入 HEAD/索引哈希不变。

生成器 v5 补齐 KDA HIP、KV C++、Rust crate 和 AITER 配置的 package-data。输出复制 721 个插件文件，726 项清单 SHA256 核验通过；314 个非 Python 包资源均被打包规则覆盖。上游受跟踪修改只有 bootstrap、插件 loader 与 pyproject，来源/许可另由生成器清单记录。

在仓库外、仅输出 python 的 PYTHONPATH 下屏蔽全部外部 entry point，并清空 SGLANG_PLUGINS，验证 `sglang` 和 `hcu_sglang` 均来自内嵌输出；597/597 Hook 全部应用，4 个具名 seam、0 errors。工具仓库 117 项单元测试通过，其中 13 项需显式开启的层运行时测试未执行。本轮没有构建输出 wheel、启动模型服务或进行数值/性能验收；只验证源码生成、资源规则和隔离加载。原始证据保存在 `artifacts/backtrack-20261102/`。

## 2026-11-19 Qwen Gemma RMSNorm 与动态 INT8 量化融合

起点为插件 `81315b2`、SGLang `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c`，使用运行环境已安装的 LightOP `0.6.0+das.dtk2610`。

在 HCU 设置 `SGLANG_HCU_QWEN_RMS_INT8_FUSION=1` 后，Qwen3.5/3.8 解码层为两个 Gemma RMSNorm 边界绑定压缩张量动态对称 INT8 消费端。输入归一化接 `qkv_proj` 或 GDN 的 `in_proj_qkvz`，注意力后归一化接 dense MLP 的 `gate_up_proj`。LightOP `rms_norm_dynamic_per_token_quant_sglang` 保留归一化 BF16 给 GDN 的 `in_proj_ba`，并交付 INT8 和 FP32 token scale。带 residual 的分支保留原位写回。只有当前解码层中匹配同一张量的目标 GEMM 才跳过独立量化。未匹配、输入不满足 LightOP 契约和显式指定预量化输入的情况仍走已有路径。

本轮使用 Qwen3.8-27B Channel-INT8 checkpoint 的四份 5120 维 Gemma 权重与合成 BF16 激活。对比当前 Triton Gemma RMSNorm 接独立 LightOP INT8 量化，gfx936 上图重放测得 M=1/4/128 分别为 7.38→6.56、7.42→6.54、12.75→11.51 µs，M=2048 为 105.57→105.51 µs，均为四个位置耗时的中位数。残差逐元素一致，量化值最大差 2，去量化激活相对 L2 误差 0.51%–1.06%。通用 LightOP 接口要求权重与激活同 dtype，因此传入 BF16 的 `gemma_weight`，基线在 FP32 计算 `1 + weight`。带 residual 时，基线 Triton 用 FP32 和计算方差，再从 BF16 residual 重读归一化输入。LightOP 保留 FP32 和用于归一化。M=128 对照中将基线权重改为相同 BF16 值后，无 residual 的量化结果一致，有 residual 的去量化相对 L2 差仍为 0.72%–0.74%。使用相同 BF16 权重并统一为 FP32 和后，PyTorch 参考与 LightOP 的去量化相对 L2 差降至 0.004% 以内。开关默认关闭。

后续用全部 64 层 checkpoint 权重和合成 BF16 激活复核，覆盖两个归一化位置和 M=4/128。256/256 组观察到 INT8 差异，最大差 2。去量化相对 L2 误差为 0.53%–1.09%，中位数 0.88%。统一权重舍入与残差累加后，PyTorch 参考与 LightOP 的最大去量化相对 L2 差为 0.020%。

host-e HCU 4/5 在同一容器、同一 DTK 和同一 TP2 配置串行运行基线与融合版，MTP NEXTN 3/1/4，decode Graph BS=1。两个 rank 均确认 QKV、GDN 大投影和 MLP gate/up 使用预量化结果。两个基线实例的五个贪心样本逐字一致。对比融合版，计数和短算术两个样本一致，其余三个样本的文本有变化。短算术正常停止，计数生成 64 token 并执行 16 轮 verify。

单请求合成输入，固定输出 128 token，丢弃首轮后各取七次中位数。输入 128 token 时，TTFT 244.95→226.99 ms，decode 131.20→132.27 tok/s。输入 2048 token 时，TTFT 251.74→242.41 ms，decode 131.01→132.09 tok/s。两组负载的每轮请求均执行 32 轮 verify。这组单卡对串行对照用于烟测，TTFT 观测区间重叠。其他模型、批量和完整精度评测未执行。

L0、三个定向测试、导览生成和 `git diff --check` 通过。完整 unittest 在当前 venv 留有两项启动测试失败，干净 HEAD 复现同样失败。原始算子与服务证据保存在本轮服务器实验目录。

## 2026-11-24 gfx938 Qwen Add、Gemma RMSNorm 与 FP8 量化融合

`SGLANG_HCU_QWEN_RMS_FP8_FUSION=1` 将 Qwen TP1 decoder 的 residual add、
Gemma RMSNorm 和逐 token E4M3FN 量化交给 LightOp
`gemma_rms_norm_per_token_fp8_quant`。插件要求 gfx938、行连续且对齐的
BF16 `[M, 5120]` 输入与 residual，以及配对的动态 activation、
channel weight FP8 投影。开关默认关闭。

融合写回 residual 和 BF16 归一化结果，GDN 的 `in_proj_ba` 继续使用
BF16。插件在同一 decoder 调用内把量化结果传给配对的
`qkv_proj`、`in_proj_qkvz` 或 `gate_up_proj`，跳过对应 GEMM 前的独立量化。
无 residual、合并 in-proj、序列并行、未支持的布局或 LightOp 导出缺失时
保持既有路径。

LightOp 的这一 FP8 内核用 BF16 舍入后的 residual sum 计算 RMS。
分步 Gemma RMSNorm 用 FP32 residual sum 做归一化。残差写回语义一致，
归一化结果、FP8 与 scale 可能有数值差异。定向数据流覆盖见
`tests/runtime/qwen_rms_fp8.py`。

Qwen3.8-27B Channel FP8 的 gfx938 TP1 部署使用当前接入的运行时副本，
在 DTK 26.10、SGLang 0.5.22 和 MTP 3/1/4 下验证真实生成。9 次 BS1 VERIFY
Graph replay 中每次都执行 127 个 Add RMSNorm FP8 kernel。组件对拍覆盖
eager 与换输入 Graph replay，residual 写回逐位一致，反量化输出的最大
相对 L2 差异为 1.83%。部署检查的范围是算子对拍和服务冒烟。

## 2026-11-24 gfx938 Qwen SiLU mul 与 FP8 量化融合

`SGLANG_USE_FUSED_SILU_MUL_FP8_QUANT=1` 使 Qwen MLP 把连续 BF16 GateUp
送入现有 RowParallelLinear 的 LightOp SiLU mul + 逐 token E4M3FN 融合。
动态通道 FP8 的 down_proj 接收量化结果和 FP32 scale，复用既有 GEMM。
没有匹配的硬件、布局或 FP8 消费者时，继续执行原有激活和量化。

LightOp 的通用路径使用最小 scale。Qwen TP1 的 17408 宽用通用内核，
在上述部署的每次 BS1 VERIFY Graph replay 中执行 64 个 SiLU mul FP8
kernel。组件对拍中反量化输出的最大相对 L2 差异为 0.16%。调用和回退
测试见 `tests/runtime/qwen_silu_fp8.py`。

## 2026-11-20 gfx938 Qwen GDN 门控归一化与 FP8 量化融合

`SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION=1` 为 gfx938 的 Qwen3.5/3.6 GDN 开启按 head 的 RMSNorm、SiLU 门控和按 token E4M3FN 量化。默认关闭。准入条件包括 BF16、128 维 value head、本 rank 的行并行输入、可接收预量化输入的动态 channelwise compressed-tensors FP8，以及未启用 sequence parallel。关闭开关或遇到不适用配置时，调用当前生效的原 forward。

融合点位于 GDN recurrence 和 DP-Attention padding 之后。融合 kernel 保留 BF16 舍入，跨本 rank 的全部 head 计算一个 FP32 scale，支持 compact gate 和带 stride 的 prefill gate。`out_proj` 接收 `(FP8 activation, FP32 scale, BF16 dtype)`，现有 compressed-tensors GEMM 和 TP reduction 继续处理输出。SGLang 的 Quark small-M FP8 分支保持原有优先级。

优先使用 [LightOP PR #183](https://github.com/HYGON-AI/lightop/pull/183) 的接口。旧版 wheel 使用 plugin 携带的同一 gfx938 Triton 实现。已发起 kernel 的错误沿原调用链上报。

以 plugin release `c47683ec` 和 SGLang v0.5.22 `baa9befa` 为基线。CPU 合同覆盖开关、设备和量化方案准入、provider 选择、prefill/decode/target verify 的 FP8 数据直通及 TP2 reduction。gfx938 kernel 可离线编译。host-c 满卡，模型规模的 gfx938 数值、Graph 重放和性能待验证。
## 2026-11-19 DeepSeek-V4 TopK v2 JIT

在 SGLang `baa9befa38`、adapter-das `bcec3e0`、plugin `708a332` 的组合中，
全局 `SGLANG_HCU_JIT_OVERLAY` 关闭时，插件的 TopK v2 包装器使用社区头文件。
该头文件未提供包装器导出的 `transform_kpool` 与 `transform_kpool_ragged`，
首次 prefill 在编译 `sgl_kernel_jit_dpsk_v4_topk_v2_false` 时失败。

`hcu_backend/topk.py` 将 TopK v2 的编译调用接到已有 overlay loader，
仅为该模块选用插件自带 `topk_v2.cuh` 和对应 include 路径。全局 overlay 仍为关闭。
保留 adapter 对社区编译输入的处理，以及插件原始导出符号和 TopK 数学实现。

`tests/runtime/dsv4_topk_jit_contract.py` 验证全局 overlay 关闭时实际 BuildSpec
选择的源文件、导出符号和编译头文件顺序。在 DTK 2610 / gfx936 上，
`hipcc` 冷编译成功并加载 `.so`，验证两个 KPool 导出可用且 `plan_topk_v2`
实际在 HCU 上返回 `int32` 元数据。Paged、KPool、ragged KPool 在长度
`[0, 3, 901]`、`k=512` 下的索引集合与 `-1` 填充均通过 PyTorch 参考对照。

原 TP8/DP8/EP8 + DSpark 配置启动后，`/v1/models` 返回 200。
`client_curl.sh` 的首个 prefill 越过 TopK，随后 `compress_plan_out_rocm_v2`
因社区 `c_plan.cuh` 缺少 `plan_compress_prefill_out` 和
`plan_compress_decode_out` 编译失败，因此未完成端到端生成。
本轮第 7 张卡可用显存偏少，KV cache 容量缩小。未验证容量、性能或 Graph 模式。
保存此次服务日志后清理测试进程。

## 2026-11-19 DeepSeek-V4 compression JIT

复跑同一 INT4 + DSpark 配置时，首个 prefill 的 `compress_plan_out_rocm_v2`
使用社区 `c_plan.cuh`，缺少插件包装器的两个 `*_out` 导出。
`FusedNormRopeKernel` 也有类似差异，社区模板缺少插件调用的 `kInt8Store` 参数。
插件 `hcu_backend/compress.py` 的这两个模块分别选用自带编译输入与配套头文件。
全局 overlay 默认关闭，其他压缩 JIT 模块继续使用社区来源。

实际 BuildSpec 回归通过。DTK 2610 / gfx936 冷编译并加载 compression plan，
`CompressorPrefillPlan.generate` 与 `CompressorDecodePlan.generate` 在 HCU 上执行通过。
原配置的 INT8 indexer 使用 `HCU_DSA_PRESHUFFLE=0`，与内核的 unshuffled 布局相符。

此前 8 个 Uvicorn tokenizer worker 启动期间，每约 10 秒出现一次退出重拉。
本次服务对照在启动环境将 `SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT` 设为 120 秒，
保留 8 个 worker 与原模型参数。对照中 8 个 worker 在约 95 秒内全部就绪，
起服阶段无退出重拉。原启动脚本据此增加 120 秒环境设置。

实际请求通过压缩 plan 后暴露 C4 BF16 indexer 的同类问题。插件
`hcu_backend/elementwise.py` 的 BF16 indexer JIT 改用自带 `main_norm_rope.cuh`，
该模板支持 `kQuantize=false`。gfx936 冷编译成功，恒等 RoPE 输入的 BF16
Hadamard 输出和 FP32 权重已在 HCU 上对照参考结果。

后续运行中 MoE padding mask 选中社区 CUDA JIT，拒绝实际为 ROCm 的
`num_token_non_padded`。旧 `sglang-das` 在该边界处使用 HIP 后处理。
`hcu_sglang/layers/moe/topk_source.py` 对 HCU 设备侧计数走已有 Triton 行填充，
保留 CPU 计数的原调用路径。gfx936 上验证设备计数为 0、部分有效及全部有效，
并确认 CPU 计数路径输出正确。

`plugin.compress-20261119-210350.log` 记录原 TP8/DP8/EP8 + DSpark 配置的终验。
8 个 tokenizer worker 就绪，没有重拉。原 `client_curl.sh` 完成 prefill 和 decode，
`POST /v1/chat/completions` 返回 HTTP 200 与有效生成响应。保留验证服务运行。

## 2026-11-20 DeepSeek-V4 PD transfer import

在 SGLang `baa9befa38`、adapter-das `bcec3e0`、plugin `708a332` 的组合中，
0731 INT4 + DSpark 的 P、D scheduler 在初始化 DeepSeek-V4 KV manager 时，
从社区 `sglang.srt.mem_cache.cp_cache_layer_split` 导入插件的传输配置，导致
`ModuleNotFoundError`。失败证据见服务日志 `prefill-20261120-092510.log` 和
`decode-20261120-092510.log`。

`hcu_sglang/disagg/prefill.py` 和 `hcu_sglang/disagg/decode.py` 改为从
`hcu_sglang.mem_cache.cp_cache_layer_split.transfer` 导入 `configure_v4_transfer`。
验证日志 `prefill-20261120-093223.log` 和 `decode-20261120-093223.log` 显示，
P（TP8/CP8）与 D（TP8/DP8/EP8）均完成启动，`GET /v1/models` 返回 HTTP 200。
该轮首个聊天请求在 P 侧遇到 W4A8 MoE runner 参数不兼容，端到端生成与性能
仍待验证。

### CP 全局 token 顺序

服务日志 `prefill-20261120-123013.log` 显示，P（TP8/CP8，interleave）处理请求时，
attention 在 `cp_materialize_global_token_order` 的 HCU 旧版 CP 分支调用了社区
`sglang.srt.layers.utils.cp_utils.cp_all_gather_rerange_output`。该入口无条件抛出
`ValueError: Prefill CP on NPU/MUSA is deprecated; CP support will be refactored soon.`，
使 P 的 CP rank 退出。

`hcu_sglang/cp_runtime.py` 改为调用插件已有的 `hcu_cp_utils.cp_all_gather_rerange_output`。
该实现先在 attention CP 组执行 all-gather，再按 CP 元数据恢复全局 token 顺序。
CP-v2 继续通过策略对象调用 `gather_kv_cache`。修复后的 PD 请求验证仍待完成。

### CP 与 MoE 路由行顺序

服务日志 `prefill-20261120-170345.log` 显示，P（TP8/CP8，interleave）处理请求时，
`hash_topk_source.py` 收到 24 个 `input_ids`，而 `hidden_states` 和 `router_logits`
各只有 3 行。模型主体已按 HCU 旧版 CP 对 hidden states 分片，但 `MoeRowTransport`
用社区策略 CP 判定检查该批次，跳过了 MoE 前的 attention CP all-gather。

`hcu_sglang/models/deepseek/current_v4/execution/moe_transport.py` 改用与模型主体一致的
HCU `dsa_use_prefill_cp` 判定。`moe-a2a-backend=none` 时，attention CP all-gather 按 rank
顺序收齐 hidden rows，与 `cp_round_robin_input_ids` 生成的 token ID 顺序对齐。各 TP rank
计算本地专家权重分片后，reduce-scatter 把合并结果送回各 CP rank。修复后的 PD 端到端请求仍待验证。

### W4A8 Triton SwiGLU 限幅

`client-20261120-172504.json` 所对应的 PD 聊天请求返回 HTTP 200，但模型生成内容异常。
0731 INT4 模型配置包含 `swiglu_limit=10.0`，当时 P 的 LightOp Triton W4A8 路径在
gate/up GEMM 后直接执行 `SiLU(gate) * up`，遗漏了配置中的限幅。

`hcu_sglang/layers/quantization/slimquant_w4a8_marlin.py` 让标准 TP 和 EP 入口将
`MoeRunnerConfig.swiglu_limit` 传给同一个 Triton W4A8 执行函数。它在 SiLU 前限制
gate 的上界，并把 up 限制在正负阈值之间，再按原路径做逐 token INT8 量化和 down GEMM。
合入发布分支时，将该修复与已有的可选激活量化融合合并。当前 INT8 融合接口不支持限幅，
因此只有模型未配置 `swiglu_limit` 时才使用融合分支。配置限幅时先按模型阈值做限幅，
再使用逐 token INT8 量化。

### Torch MLA 掩码与 KV 填充行

n19 Prefill 使用 Torch MLA 路径。2026-11-20 17:27:25 向 P 端直接发送同一
19 token 请求并使用 fake bootstrap，首 token 为 BOS，前五个 logprob 均为
−11.769735，与 129280 词表上的均匀分布一致。该请求执行正常的模型前向和采样，
通过本地 fake sender 跳过 P/D KV 传输。

`hcu_sglang/layers/attention/debug_flash_mla_adapter.py` 在共享 tile 累积函数中将
无效 KV 行的 NoPE 和 RoPE 向量置零。负索引解包时取 slot 0，超过 top-k
长度的行也可能读取已分配但未写入的缓存。只屏蔽注意力权重时，后续加权和仍会计算
`0 * NaN`，使该查询的输出传播 NaN。

在 DTK2610 部署容器内使用 CPU Torch，对照 plugin `708a332` 与本次修改。
两种 FP8 dtype 均覆盖负索引、超过 top-k 长度的正索引、全掩码 tile 与附加 KV
缓存。污染用例原输出 512 个分量均为 NaN，修改后逐值等于有限参考，有限基线一致。
本记录覆盖该算子级反例。

### 1P1D 请求复验范围

2026-11-21，Torch MLA 配置的两条 1P1D 冒烟请求分别生成 `5` 和 `1,2,…,20`，
均正常停止。该配置的 MoE A2A 为 `none`，P 的主 runner 为 AITER，D 的主 runner
为 Triton，两侧 draft runner 均为 Triton。证据为 `client-20261121-101049.json`
和 `client-draft-kv-20261121-101131.json`。

2026-11-22 改用 DeepEP + DeepGEMM 后，Router 请求在 Prefill 退出后返回 HTTP 503。
原生 FlashMLA 在调度元数据 kernel 启动时报 `no kernel image`。切换 Torch MLA 后，
请求进到 W4A8 contiguous HIPC WASP，HIP 启动返回 209。单卡对照中 gfx936 Code
Object V5 可执行，V6 无法解析 kernel 符号。该版本组合的 DeepEP + DeepGEMM
端到端生成仍待验证。

## 附录：布局、操作方式与汇总

以下为布局说明、使用方法、维护规范及跨阶段验证汇总，不作为单独时间事件排序；表内版本和历史结果保留原有含义。

## 1. 当前布局与接口

| 对象 | 当前定义 |
|---|---|
| 代码目录 / Python 包 | `hcu_sglang/` / `hcu_sglang` |
| distribution / 开发版本 | `hcu-sglang-plugin` / `0.3.2.dev62` |
| general plugin entry point | `hcu = hcu_sglang:register` |
| 显式服务入口 | `python3 -m hcu_sglang` 或 `hcu-sglang-serve`，参数传给官方 launcher |
| 来源插件版本 | `afc6205dd1a0f1979cfab9bf1f3272d2db14f46c`，原包 `sglang_dcu_plugin` |
| 官方接口基线 | `baa9befa381511cd4d56f83980951e5a45fffc6d`，SGLang 0.5.22 |
| 来源清单 | [逐文件迁入快照](hcu-sglang-development.md#历史-json-快照)（`hcu-sglang-import-manifest.json`），用于本次迁入审计，不是未来文件完整性锁 |

复制来源仅为输出仓的运行时包。没有复制外部 docs、tools、tests 或其他生成脚本。包内 7 份不参与运行的来源说明 JSON 未放入运行时目录；源路径、哈希与排除理由保存在迁入清单。保留原生资源、继承的注释/docstring、版权与 vendor LICENSE。

原来的 `usercustomize.py` 位于来源包之外，未作为全局 Python 启动文件迁入。新增包内显式 launcher 先安装同一惰性 AITER shim，再转发官方服务；普通 Python 子进程及冷导入不自动加载 Torch/AITER。

## 3. 当前安装与验证方式

先准备匹配的官方 SGLang、Torch/HCU、DTK 和 vendor 依赖；本次 wheel 不代替该环境。按 [配置管理](configuration.md#1-当前工具的路径配置) 提供真实本机路径，安装时使用隔离环境或 task target，避免同名旧入口重复加载：

```bash
# 从本仓根目录执行；仅安装当前插件，不补齐 vendor/HCU 依赖。
python3 -m pip install -e . --no-deps --no-build-isolation
export SGLANG_PLUGINS=hcu
# 追加本次模型、设备、TP、backend、量化与 Graph 等完整配方。
python3 -m hcu_sglang --help
```

严格加载工具默认保留旧 Python API/命令兼容；验证当前包时显式选择命名空间：

```bash
: "${OFFICIAL:?请设置固定官方源码路径}"
: "${ARTIFACTS:?请设置本次证据目录}"
REPO="$(pwd -P)"
python3 tools/validate_plugin_runtime.py \
  --official-python "$OFFICIAL/python" --plugin-root "$REPO" \
  --plugin-package hcu_sglang \
  --expected-targets tests/contracts/hcu_source_alignment_targets.json --output "$ARTIFACTS/hcu-runtime.json"
```

记录实际解释器、entry point、模块文件来源、目标集合与具名 seam、加载软错误，以及是否误导入旧包。当前 entry point 名为 `hcu`，由固定官方 loader 对 `SGLANG_PLUGINS` 中的名称精确匹配；不是 Python 包名后缀自动扫描，也不保留 `hcu` 别名。升级后须重新安装本仓或新 wheel 以刷新 metadata，再设置 `SGLANG_PLUGINS=hcu`。安装其他插件时同样核对实际白名单和模块来源，不能凭入口存在或目标数量认定通过。源码、隔离 wheel 和完整服务分别验收。

## 5. 后续代码开发与记录规范

每次代码改动追加台账，写明完成模块/行为、源码或前置提交、提交 SHA/标题及文件范围、实际执行的验证和原始证据、未验证模式、已知限制与下一步。提交后的代码 SHA 可在后续记录提交中回填，避免用文档自身未产生的 SHA 伪装已提交。

当前方法抽取、差异清单、处置、签名检查和 embedded 生成已支持当前命名空间。方法 profile 与实际类拆分仍单独预检；不因包名支持而自动执行会覆盖既有适配的方法同步。

## 当前八卡验证汇总

本轮四类代表服务已按各自原八卡配方完成六个严格请求；每行属于对应隔离wheel，不能外推到其他版本或全量DAS。汇总哈希与运行ID见[结构化摘要](hcu-sglang-development.md#历史-json-快照)（`hcu-eight-gpu-validation-20261101.json`），原始请求/响应/日志保留在指定test-model目录。

| 服务 | 实际版本 | 并行与关键模式 | 请求/清理 |
|---|---|---|---|
| Qwen3-235B-A22B-Instruct BF16 | dev34 | TP8、fa3、内存0.85、默认Graph | 6/6 stop，自有进程为空、端口关闭 |
| MiniMax-M2.5 BF16 | dev35 | TP8、FP8 KV、context131072、默认Graph | 6/6 stop，自有进程为空、端口关闭 |
| GLM-5 INT4 | dev37 | TP8、EAGLE、FP8 KV、AITER IPC、auto→LightOp | 6/6 stop，自有进程为空、端口关闭 |
| DeepSeek-V4 FP8 | dev37 | TP8/DP8/EP8、DSPARK、DeepEP、context32768、graph32 | 6/6 stop，自有进程为空、端口关闭 |

全量代码/依赖审阅仍在进行，不把四类代表服务或文件标签数记作整个DAS已完成。

## 2026-11-02 PR #4 审核修复与目标分支整合

恢复历史 wheel 的 `sglang_dcu_plugin` 文件名、原入口及版本归属，保留历史 SHA256，不把当前 `hcu` 命名追溯为旧产物重建。修正 `group_concurrent_contiguous` 的返回注解为两组 Python 整数列表，保留 `.tolist()`、空输入与长度校验。失效的独立对齐记录链接改到本记录已有章节。

合入目标 develop 的既有提交，保留其命名调整和 adapter 姊妹仓文档；冲突处采用本 PR 较新的实现，保留已整合或明确删除的旧文档状态，重新生成导览。目标分支运行时改动已核对仅为命名替换；本轮不回退 PR 的新增运行时功能。

已核实的误报不作修改：盘点 JSON 实际受 Git 跟踪；hidden chunk 异常由 decode 队列捕获并标记单请求失败。本轮修改不声称完整模型或 GPU/PD 服务重新通过。验证结果随本次 PR 修复提交记录。

本次复验：L0 的 556 个 Python 文件和 8 个 Skill 通过；117 项仓库测试中 104 项通过、13 项需专用运行环境而跳过；243 个 Markdown 锚点、导览/迁移规划/执行台账快照及 diff 空白检查通过。已检查实际桌面、390px 窄屏渲染和文档跳转。未执行专用层运行时、GPU 或完整 PD/模型服务复验。

## 2026-11-02 fa3 混合线性模型 paged KV 池判定修复

完成模块/行为：`hcu_sglang/layers/attention/flashattention_backend.py` 的 `around_get_paged_mha_kv_cache` 钩子补齐混合线性注意力模型形态。此类模型（qwen3_5 等）的 `backend.token_to_kv_pool` 是上游 `HybridLinearKVPool` 聚合池，HCU page-major 池挂在其 `full_kv_pool` 属性上；原判定只认裸 `HCUMHATokenToKVPool`，混合形态下判定不成立、放行上游 `get_paged_mha_kv_cache`，上游按 HND 校验拒绝 HCU 转置 V 布局，prefill 图捕获首个全注意力层 warmup 即断言退出。改动后直接形态或 `full_kv_pool` 内池形态均可认出；取数仍走聚合池 `get_kv_buffer`，保留其全局层号到全注意力稠密层号的映射，不能用内池直接取数。非 HCU、纯 MHA 模型、`SGLANG_KV_LAYOUT_HCU_FA=false`（内池为上游布局）三种场景判定与放行行为不变。

问题来源：dev34 期即发现（B4 崩于 `paged_kv_view` HND 断言）；当前 develop 复现同签名，属一直未覆盖的混合形态，与仓库内既有 `full_kv_pool` 解包写法（disagg/utils.py、disagg/prefill.py、mem_cache/cache_builder.py 等）对齐。

实际验证（Qwen3.6-27B，TP2 gfx936，fa3，page_size=64，develop + current_dsa 导入修复，本机日志 dev77-fix1/fix2/fix3 对照）：HND 断言由每次启动 3 次降为 0 次；prefill 图捕获 58 个形状全部完成（修复前死于首个形状 warmup 后约 2 秒），decode 图捕获 bs=1/2/4/8/12 全部完成；修复后服务推进至下一独立死点（disagg 初始化调用上游已移除的 `Scheduler._init_waiting_queue_prefetch_runtime`，AttributeError），与本修复无关，待单独处理。

未验证模式：纯 MHA 模型回归（判定为等价改写）、SWAKVPool 聚合形态、PD 分离模式、`SGLANG_KV_LAYOUT_HCU_FA=false` 显式组合、八卡代表服务复验。

已知限制与下一步：disagg/scheduler.py:93 对上游 Scheduler 方法名的假设需加守卫或对齐新名；混合模型状态池并发上限（mamba 槽位）与 KV 配比未调优。

## 2026-11-02 disagg 调度钩子对官方 sglang 缺失方法的 setdefault 兜底

完成模块/行为：`hcu_sglang/disagg/scheduler.py` 的 `register_hooks` 注册期对 `Scheduler` 做方法级 setdefault。b4ae852 引入的 `init_disaggregation` 整体替换钩子在一切 disaggregation_mode 检查之前无条件调用 `self._init_waiting_queue_prefetch_runtime()`；该方法本仓无定义、官方 sglang 无此 API，仅内部 sglang fork 提供。上游 `Scheduler.__init__` 对 NULL 模式也会调用 `init_disaggregation`，REPLACE 钩子又使上游原版不再执行，导致官方 sglang 上任意模型、任意模式启动即在 scheduler 初始化处 AttributeError。

兜底方式与 `layers/quantization/registry.py` 的 `install_quantization_method` 同范式（探针、填坑、宿主优先，极性反转）：`hasattr(Scheduler, ...)` 为真（内部 fork 或未来官方实现）时不做任何修改，为假时安装 no-op 默认实现并记录一条 warning。调用点不改；提供该方法的 sglang 构建上行为逐字节不变。

实际验证（Qwen3.6-27B，TP2 gfx936，官方 sglang v0.5.22 线，NULL 模式，本机日志 dev77-fix3 与 dev77-fix4-disagg-guard 对照）：修复前双 rank 在 `init_disaggregation` 内 AttributeError、服务不可启动；修复后双 rank 各一条 warning、初始化通过，Uvicorn 监听后输出 ready，冒烟请求 health 200、两道确定性问答回答正确（temperature=0）。门禁：L0、仓库测试与导览快照检查通过（见本记录门禁口径）。

未验证模式：PD 模式在官方 sglang 上（decode/prefill 集成可能仍依赖更多内部 fork API，需同范式逐个探测或声明仅支持内部 fork）；内部 fork 环境回归（hasattr 短路，理论零扰动）；纯 MHA 等其他模型逐一回归（本问题与模型无关，崩点在 scheduler 初始化）。

已知限制与下一步：b4ae852 的 PD 集成面向内部 fork API 面，建议对官方 sglang 的兼容矩阵单独盘查；非 PD 服务路径经本修复在官方 v0.5.22 线端到端恢复。


## 2026-11-04 DeepSeek V4 execution 的 HCU 分发与 adapter 组合

固定 official baa9befa、plugin 0aa4114d、adapter 918f850d，在 gfx938 TP8 构造 DeepSeek-V4.1 时，adapter 暴露的 CUDA 语义使 owned execution/core 误选 CUDA residual boundary，导入固定官方版本不存在的 PendingUpdateRead。owned attention 已按真实 HCU 硬件避开这一分支，execution 仍直接沿用官方模块的合成标记；其实际 decoder 类却固定为 NonCudaDecoderMixin，构造与 forward 协议不一致。

修复在 owned execution 模块内按 is_hcu 选择既有 HCU 执行分支，与 owned attention 保持一致。未更改官方判定、torch.version、设备架构或 FP8 常量；未向官方源码增加缺失类。Hook 目标集合不变。

新增真实 HCU 平台构造回归，不再 mock 掉触发问题的 CUDA 标记，保留公共 Hook 后的 model constructor，在昂贵层分配处截断并检查 final_read/stage_facts 为平台路径、5 条 stream 及原生 factory 签名。修复前已复现相同 ImportError；修复后 6 项 runtime 回归通过，L0 通过，仓库 117 项测试中 104 过、13 跳。

第二次原配置 TP8 已完成目标模型加载，在 DSPARK 草稿模型构造触发相同分支错误。草稿方法绑定到官方模块 globals，故在 owned 方法的构造/forward 判据中显式排除 HCU，保留官方模块 _is_cuda 的原值。新增草稿构造与两 stage 状态传递回归，修复前分别复现 PendingUpdateRead ImportError 和缺失 pre 参数（随后 cleanup 又引用不存在的 residual_batch.clear）。修复后草稿 runtime 8 项通过，未通过关闭 DSPARK 绕过。

第三次完成目标及草稿模型加载，在 DsparkVerifyEpilogue 构造处因官方缺少 simulate_fold keyword 失败。新增窄工厂兼容：provider 声明该参数时原样传递，未声明且关闭时按原生签名构造，未声明却请求开启时明确拒绝；后续读取缺失属性按不支持模拟处理，不隐藏 provider 的其他异常。真实官方 CPU epilogue 的构造、begin_static_step 变输入缓冲、拒绝开启和支持该接口的 provider 回归共 3 项通过。完整服务结果待记录；这些夹具不证明模型精度、Graph 或全部分布式模式通过。

第四次已进入 Graph 捕获，但 owned Top-K v2 源码编译时误用了旧版头文件。
adapter-das 的 `jit_sources` 在绑定时复制 DEFAULT_INCLUDE，屏蔽了后续
plugin 注册的头文件优先级。修复归 adapter 的既有编译接缝：调用时读取
同一共享列表，保留原 loader 对象、HIP 输入缓存与 provider 注册表。
plugin 的 JIT 契约测试同时检查有效 baseline 的未覆盖 source，兼容
adapter 内容寻址路径，不把官方源码原路径硬编码为唯一合法来源。
新增真实 Top-K v2 编译、paged/raw 索引数值和变输入 Graph 回归。

本轮组合修复实际验证：BuildSpec 4/4；gfx938 Top-K v2 冷编译与
paged/raw 精确索引及变输入 Graph 2/2；adapter 离线/官方源码两臂
18 passed、16 skipped（额外编译矩阵未启用）。CPU 首轮临时目录位于
/home/.git 内触发缓存隔离拒绝，改用 /tmp 后通过；失败日志保留。
两仓 L0 通过，plugin 仓库 unittest 104 passed、13 skipped。

第五次切换空闲节点，以新建隔离 plugin wheel 保留 TP8/DP1/EP1、
DSPARK 与 decode Graph；目标/草稿权重加载完成，部分 rank 已开始
Graph，TP1 在官方 init_cublas 的矩阵预热中遇到 HIPBLAS_STATUS_ALLOC_FAILED。
同 rank 在内存池初始化后仍报告 21.47 GB 空闲，不能仅凭错误名认定
显存耗尽。期间宿主出现其他 GPU 测试进程，另一节点也已有八卡服务；
按本次用户资源边界暂停新的 GPU 运行，未清理外部进程或重置设备。
本轮服务未 ready，精度未运行；也未声明全量 Hook 合同通过
（14 个 multimodal_gen 目标未应用）。运行中核对官方原仓与验证副本
10,592 个 tracked 文件均无变化。后续先取得可用八卡窗口，再复验
hipBLAS 初始化、完整 Graph 与确定性请求；当前仍是未完成的模型验收。

## 2026-11-03 投机首启崩溃修复（draft_swa_window 垫值）

官方基线投机路径首跑（TP2、NEXTN、fa3、page64、Qwen3.6-27B）在 Scheduler.__init__ → build_kv_cache 的 AROUND 钩子崩溃：cache_retention.py 读取 draft.draft_swa_window，官方 v0.5.22 的 EAGLEWorkerV2 无该属性（官方树全仓 0 命中，系内部 fork 表面属性）。非投机路径 draft 为 None 不触发，故此前的非 spec 服务全绿。

修法沿用 PR #7 的 registry setdefault 范式：register_hooks 注册期对 BaseSpecWorker（EAGLEWorkerV2 / DFlashWorkerV2 公共基类）做属性级 setdefault，官方树缺属性时垫 0（builder 侧断言要求 SWA 模型才有非零语义，Qwen3.6 混合形态恒为 0），fork 或上游自行定义时一个字节不碰，自退役。运行时改动 2 行无注释。

验证：L0 门禁 556 Python 文件 + 8 Skill 零错误；117 项测试 104 过 13 跳（与基线一致）；build_guide 重建与 --check 通过。真机 TP2 NEXTN（日志 dev77-spec-fix1.log）13:55:37 ready，冒烟两题 巴黎/323 全对，accept len 2.48 / accept rate 0.49（Stage C 健康区间 2.4~2.9 / 0.48~0.62）。未验证：DFlash 等非 EAGLE draft worker、SWA 目标模型上的非零窗口语义（官方树无该属性来源，恒为 0）、PD 模式。

## 2026-11-04 Qwen4-Exp W4A8 与 INT8 PLE 适配

固定基线：官方 v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`，plugin `fa592b5`、adapter `8bed438`。增量来源为 DAS [PR #586](https://github.com/HYGON-AI/sglang-das/pull/586) 的 `35719b43ce247a2ddb72297a62f95554d828f56a` 和 `optimized-compact-local-int8-with-mm-fix.patch`（SHA256 `2e97811e2528e1873c077ac963d141284dcdf9fe2d210a7e277e0e40828ccea3`）。逐文件来源清单、构建产物与测量日志留在任务交付目录，运行时不导入 DAS 源码。当前目标合同中的 `source_sha` 保留初始对齐来源的历史语义，新增 Hook 同步到 `tests/contracts/hcu_source_alignment_targets.json`。

完成模块与归属：

- plugin 的 `models/qwen/` 接入 PLE INT8/逐行 scale、compact prefill、局部 BF16 routing、INT8 codes/scales 单次交接、QSA/FLA host 元数据、MTP 量化投影与 grouped norm；`layers/moe/moe_c_native_sort.py` 保留远端/drop routes。新版 StageBoundary 继续拥有 FFN 出口归约和 residual；官方已有的 MM padding、MTP packed mapping 与 draft Graph 框架继续复用。
- QSA 将 HCU FA KV 提取到 BF16 scratch；GDN verify 使用来源 Triton vendor 路径，PLE 的 HIP 预取使用当前流。HC 在模型末级 mix 前与 logits→MTP 交接处分别建立快照，避免缓存别名；可选窄形状 HC mix 与 FP32 状态回写仅改变执行方式，保留状态和索引语义。
- adapter 提供 mapped-host DTK provider、QSA scatter、HIP prep fallback、BoltOPs MQA 和 gfx936 LDS 配置护栏；后端登记、快关及模型记录见 `adapter-das` 仓的 `docs/models.md`、`docs/env-vars.md` 和 catalog。两仓通过 Hook/provider/rebind 组合，回退保留当前有效 `original_fn`。

配置与有效基线见 [配置手册](configuration.md#当前-qwen4-运行时配置)。验收为 gfx936、DTK2610、Python3.12、TP4/attention-DP4/EP4、BF16、E5M2 KV、INT8 pinned PLE、fa3、AITER moe_c/通信、EAGLE 3 steps/4 draft tokens、full decode Graph、disabled prefill Graph，全局 prefill 预算 131072，`GPU_MAX_HW_QUEUES=2`。该驱动变量由启动环境设置，插件不改全局驱动配置；benchmark 客户端隔离 GPU 上下文。

实际验证：公共构造/消费者、数值对拍、变输入 Graph 与有效回退均有对应测试。相关场景位于 `tests/runtime/qwen4_*.py` 和 `tests/runtime/moe_c_native_sort.py`，在匹配官方源码、adapter 和 HCU 依赖的环境中显式执行 `HCU_PLUGIN_RUN_GPU_TESTS=1 python3 -m pytest tests/runtime/qwen4_*.py tests/runtime/moe_c_native_sort.py`；纯 CPU policy 留在 `tests/test_qwen4_prefill_policy.py`。实际加载合同为 **633 registered / 633 applied，errors=[]**；服务 smoke **32/32**（含图像）、扩展请求 **5/5**（含分块 prefill）通过。

同一服务完成 131072 输入/1024 输出、C1、seed42、零缓存的四次预热后三次测量，中位数 **TTFT 17.834771 s / TPOT 11.343052 ms**；历史 DAS 参考为 18.245208 s / 12.170289 ms，来自另一节点/镜像，非本次同步 A/B。GSM8K 全量 **1287/1319=97.5739%**，请求错误 0、length 截断 2；与历史总分相同，逐题 prompt/target 相同，7 题改善、7 题退步，18 题抽取答案变化。

验证边界：queue1 候选在全量第 456 题后出现 HIP/HSA 挂起，最终 queue2 配方完整执行约 23 分钟且未复现，根因尚未完全确定。其他 TP/DP/EP 规模、CP、TBO、A2A、file offload、非 unit-scale FP8 prefix、其他架构和 vLLM 未验收；局部数学或 Graph 通过不外推到这些组合。

规范复核：任务专页与重复来源清单移出公共 docs，配置归入既有配置手册，运行时测试按既有目录归位；删除未使用的 `prefill_option` 与导入，实际配置继续统一走 typed Envs，保留来源已有注释。复核后的默认离线 unittest 119 项（13 skip）、公共入口 CPU 用例 20 passed/3 GPU skip、运行时显式收集 101 项、两仓 L0 与导览快照通过。adapter 运行时逐字节未变；plugin 除上述未使用代码与说明文字外，与原验收快照 AST 相同。本次未重跑全量精度或性能，上述模型指标属于整理前的固定验收快照。

## 2026-11-05 V4 平台类与方法同步（模型侧）

本轮仅修改模型侧及对应同步工具、测试和台账。Attention、量化、缓存、通信、disagg 由另一开发者并行负责，模型内部 `current_v4` 仍属于模型侧。来源固定为 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，官方 `baa9befa381511cd4d56f83980951e5a45fffc6d`，插件起始 HEAD `1eb4abaa3a3ad5bb7bbc9a8b758488639f4db1c7`；来源只读，未 commit、push、修改环境配置或运行 GPU 用例。

### 来源、实现与支持边界

下表来源路径均相对于 DAS `python/sglang/srt/models/`；静态发现不等于完整实现或运行验证。

| 来源模块 | plugin 模块/接线 | 支持或回退条件 | 本轮验证与剩余边界 |
|---|---|---|---|
| `deepseek_v4.py` Base/CUDA/Platform decoder | [core.py](../hcu_sglang/models/deepseek/current_v4/execution/core.py)、[platform_stage.py](../hcu_sglang/models/deepseek/current_v4/execution/platform_stage.py)、[decoder Hook](../hcu_sglang/models/deepseek/deepseek_v4/hooks/decoder.py) | HCU 将公开 decoder 别名替换为 Platform 类，Mixin 先于 Base；非 HCU 不注册该替换 | CPU 验证 MRO 初始化、NextN 别名、PP group 和 5 个 stream 构造；CP/TP、GPU kernel 和完整 decoder 数值未验证 |
| `deepseek_v4.py` Model/CausalLM | [model Hook](../hcu_sglang/models/deepseek/deepseek_v4/hooks/model.py)、[model facade](../hcu_sglang/models/deepseek/deepseek_v4/methods/model.py)、[core.py](../hcu_sglang/models/deepseek/current_v4/execution/core.py) | HCU 安装缺失的 `_forward_impl` 并注册正式 REPLACE Hook；非 HCU 早退 | 官方公开 forward 已实际执行 owned PP body，验证展平后数值和存储地址；无层 PP 夹具不验证 Attention/MoE、首尾 rank 或 TP 通信 |
| `deepseek_v4.py` MQA 与 DSpark subclass | [attention.py](../hcu_sglang/models/deepseek/current_v4/attention.py)、[MQA Hook](../hcu_sglang/models/deepseek/deepseek_v4/hooks/mqa.py) | HCU 注册完整 MqaAttentionBase/MQALayer 和 DSparkAttention；其他平台保留既有方法 Hook 路径 | 本轮只核对注册及 mHC 类型身份；完整 MQA、DSpark、Graph 计算未验证 |
| `glm5_next.py`、`hcu/glm5_next.py`、`glm5_next_vision.py` | [owned HCU 模型](../hcu_sglang/models/glm5_next/model.py)、[vision](../hcu_sglang/models/glm5_next/vision.py)、[正式注册](../hcu_sglang/models/registry.py) | HCU 按架构严格注册；其他平台沿用原 registry；缺依赖直接报错 | 已迁入完整计算 body，保持 in_progress；专用 CP/MHC communicator、GLM CP 和 legacy layer boundary 未齐，完整导入与模型执行未通过 |
| `glm5_next_nextn.py` | [owned NextN](../hcu_sglang/models/glm5_next/nextn.py)、[draft entries](../hcu_sglang/models/glm5_next/entries/nextn.py) | 保留来源两个 NextN 架构、draft mapper 和 HCU CausalLM loader | 隔离 CPU 检查映射、权重过滤、量化选择和输入顺序；完整导入、真实 loader 与 draft 执行未验证，保持 in_progress |
| `muse_spark.py`、`muse_spark_omni.py` | [owned text](../hcu_sglang/models/muse_spark/model.py)、[omni](../hcu_sglang/models/muse_spark/omni.py)、[omni entry](../hcu_sglang/models/muse_spark/entries/omni.py) | HCU 按需严格注册 MuseSparkForConditionalGeneration；来源 text 无独立 EntryClass，不额外扩展公共架构 | 已迁入完整 body，CPU 检查归一化与模拟 gather 排序；专用 layers/config/processor/kernel 未齐，保持 in_progress |

执行台账共有 122 个 `python/sglang/srt/models/` 非 same 文件，本轮只审上述明确入口和 V4 接线；其余模型、V4 helper 的全部行为仍需逐项核对，不按该表宣称模型领域完成。人工处置将 V4、GLM/Muse 及共享 visual 的已审模型入口记为 in_progress，并分别保留依赖与验证边界；未将源码迁入提升为 implemented 或 validated。

### 修复与方法同步

owned `DeepseekV4Model.forward` 调用 `self._forward_impl`，固定官方类无该属性，旧 Hook 也未安装。以原 HEAD Hook 重放公开 forward，确实得到 `AttributeError: 'DeepseekV4Model' object has no attribute '_forward_impl'`；原失败日志保存在 `artifacts/migration-20261105/v4-before.log`。修复先为缺失属性安装 owned helper，再注册它的正式 Hook，并更新 [target 合同](../tests/contracts/hcu_source_alignment_targets.json)。原生已有属性时不先覆盖其定义，实际 HCU 行为仍由 HookRegistry 接管。

[同步工具](../tools/sync_deepseek_methods.py) 增加显式 `--profile current_v4`：对来源与 owned 平台继承顺序和 Model/CausalLM 全部导出方法预检，只生成两份 `C.Class.method` facade，保留方法的类上下文与 `super()`。默认 legacy 不变；所有预检完成后才写输出。该检查不比较方法体，不同步完整计算实现，完整文件仍为 in_progress。调用与退出码见 [迁移指南](migration.md#4-方法抽取与升级验证)。

[工具回归](../tests/test_method_sync_preflight.py) 新增来源 MRO 漂移、owned helper 缺失时零输出、仅生成 facade 三项；[V4 CPU 回归](../tests/runtime/v4_execution_current.py) 新增公开入口 helper 调用及真实 PP body 测试。首次测试夹具 patch owned 方法会受 lazy resolver 缓存顺序影响，已改 patch 公开类属性；业务修复没有为 mock 改动。

### 本轮验证与证据

验证使用既有容器 `<plugin-container>`，Python 3.10.12，源码模式，设置 `PYTHONPATH="$OFFICIAL/python:$PLUGIN"`、`SGLANG_PLUGINS=hcu`，entry point `hcu_sglang:register`。这里明确使用固定官方树，防止 fork 本身补齐缺失 API 掩盖 plugin 缺口；第二阶段 DAS A/B 另按各自 recipe 记录实际源码。宿主工具可用 `/opt/saltstack/salt/bin/python3.10`（3.10.19），默认 3.6.8 未用于验证。

已执行：

- `python3 tools/sync_deepseek_methods.py --fork-python "$FORK/python" --plugin-root "$PLUGIN" --profile current_v4 --check`：两份 facade 均 unchanged，退出 0。
- `python3 -m unittest tests.test_method_sync_preflight -v`：15 项通过。
- `python3 -m unittest tests.runtime.v4_execution_current tests.runtime.v4_logits_current -v`：9 项通过；日志 `artifacts/migration-20261105/v4-after-fixed.log`。
- `python3 tools/validate_plugin_runtime.py --official-python "$OFFICIAL/python" --plugin-root "$PLUGIN" --plugin-package hcu_sglang --expected-targets tests/contracts/hcu_source_alignment_targets.json --output artifacts/migration-20261105/runtime.json`：598 registered / 598 applied、4 个具名 resolution seam、0 errors；保留加载 warning，不称所有 vendor API 已通过。
- `python3 -m unittest discover -s tests -v`：120 项，107 通过、13 skipped；日志 `artifacts/migration-20261105/unittest.log`。

L0、台账与导览快照检查在完成本节后另行记录。未执行 GPU、模型服务、精度/吞吐/显存 A/B、CP/TP/Graph、GLM/Muse 实跑、wheel 冻结、网页截图/交互/窄屏视觉验收；阶段一的模型逐方法迁移与全领域收口尚未完成。ignored 原始日志不进入 Git，长期统一测试台账由测试校对家维护，不将历史模型分数挪为本轮证据。


#### 模型侧补充检查

V4 的四份 helper 已逐函数对照固定来源，原始报告为 `artifacts/migration-20261105/v4-helper-audit.json`，记录来源/owned SHA256、完整方法名和差异。`platform_stage.py` 为 24/24 个方法、23 个方法 AST 相同；`boundary.py` 为 29/29、28 个相同；`replay_tail.py` 为 10/10、9 个相同；`mhc.py` 为 20/20、20 个相同。三个方法差异分别是转向 owned mHC、转向 owned fused_mhc 和延迟导入 RowBucketGraphRunner；已逐项核对。此统计保留 decorator/docstring，仅忽略位置，不检查模块 imports/globals、类基与消费者等价，也不代替 GPU/Graph 验证。

本轮门禁实际执行 `/opt/saltstack/salt/bin/python3.10 tools/build_migration_execution.py` 及 `--check`、`tools/build_guide.py` 及 `--check`、`ci/l0_gate.py`、`git diff --check` 均退出 0。L0：557 Python / 8 Skill / 0 errors；执行台账为 pending 2887、implemented 44、in_progress 53、upstream 26。对应原始日志为 `artifacts/migration-20261105/gates.log`。该计数是当次工作树快照，不能解释为模型等价完成率。仓库单测的 13 项 skipped 均由 `HCU_PLUGIN_RUN_LAYER_FIX_TESTS` 未启用导致，未将它们记为通过；运行时领域由独立开发者负责。


补充执行 `python3 tools/validate_hook_signatures.py --official-python "$OFFICIAL/python" --plugin-root "$PLUGIN" --output artifacts/migration-20261105/hook-signatures.json`，退出 1：130 match / 28 mismatch / 14 missing。14 个 missing 涉及该静态工具不跟随的 facade 重导出，以及官方源码没有但注册期安装的 `_forward_impl`，不能当作真实加载缺失；严格加载与公开 forward 测试另有证据。28 个 mismatch 未整体豁免：静态调用形状样例发现 7 个 helper 存在旧调用缺必选参数或 width_align 不被接受的风险，另有 DeepseekV2MLP.forward 的第 5 个位置参数由 gateup_pre_quant 变为 input_quant_args；具体条目保存在 `artifacts/migration-20261105/signature-triage.json`。这些属于待核对的消费者/分支兼容范围，尚未据此判定全部为运行故障或无害。当前 V4 profile 的 14 个来源/owned 方法签名结构已逐项比较一致，签名一致不证明方法体等价。该诊断工具失败与 L0、仓库单测通过分开记录。


## 2026-11-05 GLM5-next 与 Muse Spark owned 模型迁入

按群内确认的方案 A，模型侧先迁入完整 owned 计算实现，再通过官方公开 `ModelRegistry.register(package, overwrite=True, strict=True)` 接入架构。新增 [模型 resolver Hook](../hcu_sglang/models/registry.py)，由已有 [models.utils](../hcu_sglang/models/utils.py) 注册链安装。仅 HCU 且请求目标架构时导入对应族；检查解析结果必须来自 owned module 前缀，依赖缺失透传异常，禁止静默使用官方 GLM。无关模型不加载这两族；非 HCU 保留原 resolver。这里的支持条件由隔离注册合约验证，尚无完整模型加载通过证据。

### 来源保留与依赖对应

[来源合同](../tests/contracts/owned_model_sources.json) 固定 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`、官方 `baa9befa381511cd4d56f83980951e5a45fffc6d` 和六份来源 SHA256。测试将 owned 中显式列出的 import 替换逆转后，逐字节校验 SHA256；计算 body、源码注释和许可原样保留，不加来源标记或说明性注释。

| DAS 来源（相对 models） | owned 模块 | 正式入口 / 条件 | 当前边界 |
|---|---|---|---|
| `hcu/glm5_next.py`，1918 行 | [model.py](../hcu_sglang/models/glm5_next/model.py) | [text entry](../hcu_sglang/models/glm5_next/entries/text.py)：Glm5NextForCausalLM / Glm5NextForConditionalGeneration；取代 HCU 别名 | 五个专用依赖模块未齐；in_progress |
| `glm5_next_vision.py`，409 行 | [vision.py](../hcu_sglang/models/glm5_next/vision.py) | HCU GLM 内部视觉模型 | 源码保留检查通过；Attention/MLP、完整视觉模型未执行 |
| `glm5_next_nextn.py`，91 行 | [nextn.py](../hcu_sglang/models/glm5_next/nextn.py) | [NextN entry](../hcu_sglang/models/glm5_next/entries/nextn.py)：两个 NextN 架构 | 隔离父类与 loader 后验证实际 owned 方法；完整链仍阻塞 |
| `glm_visual.py`，95 行 | [visual.py](../hcu_sglang/models/glm5_next/visual.py) | GLM 共享图像/视频入口 | 仅隔离 CPU helper；未执行 ViT 或真实 DP 通信 |
| `muse_spark.py`，1600 行 | [model.py](../hcu_sglang/models/muse_spark/model.py) | omni 内部 text 组件；来源未声明独立 text EntryClass | 专用 kernels/layers/config 未齐；in_progress |
| `muse_spark_omni.py`，476 行 | [omni.py](../hcu_sglang/models/muse_spark/omni.py) | [omni entry](../hcu_sglang/models/muse_spark/entries/omni.py)：MuseSparkForConditionalGeneration | audio/NaViT/config/processor 等依赖未齐；in_progress |

GLM 复用已有 owned fused_rms_quant、GLM runtime accessor、DSA CP predicate 与 V4 HCU CP helper。HCU gated norm 指向已有 [fused_norm_gate.py](../hcu_sglang/layers/attention/linear/kda_kernels/fused_norm_gate.py)，整个 481 行文件与 DAS HCU 来源逐字节相同，双方 SHA256 均为 `ac347fd56dc1165a710552c852d2d3445ca6c8ebf7622d151ebf68906218c16d`；[policy](../hcu_sglang/glm5_next_policy.py) 中 `get_glm5_next_runtime_args` 的 AST 与来源 accessor 一致。这些是来源复核，不等于已执行相应 kernel 或 CP 通信。

仍保留来源 import 的五个 GLM 专用缺口为 `communicator_glm5_next_cp`、`communicator_glm5_next_mhc`、`communicator_glm5_next_mhc_cp`、`layers.utils.glm5_next_cp` 和 `layer_boundary.hcu_legacy`。运行时负责人尚未给出已迁入的 owned 路径，模型侧没有改成不存在的路径。Muse 还需要八个 kernel Python 包、七个专用 layer 模块，以及 `configs.muse_spark`、`multimodal.processors.muse_spark_omni`；已有 JIT 头资产不能替代这些 Python 实现。逐 import 的路径存在性与复用 SHA/AST 证据保存在 `artifacts/migration-20261105/owned-model-dependencies.json`；该报告不校验导入符号、动态 seam 或运行行为，不能只凭路径缺失判断所有 import 均失败。

### 本轮 CPU 验证及失败记录

- `/opt/saltstack/salt/bin/python3.10 -m unittest discover -s tests -v`：133 项，120 通过、13 skipped，退出 0；日志 `artifacts/migration-20261105/unittest-owned-models-final.log`。新增 [模型合约测试](../tests/test_owned_model_registry.py) 共 13 项，覆盖六份来源保留、entry 架构集合、严格按族注册、幂等、缺依赖重试、禁止官方回退、非 HCU 早退，以及真实 NextN 文件在隔离依赖下的 mapper/loader/量化/CP 输入顺序。13 项 skip 仍是未启用 `HCU_PLUGIN_RUN_LAYER_FIX_TESTS`，不记为通过。
- 容器 Python 3.10.12、源码模式 `PYTHONPATH="$OFFICIAL/python:$PLUGIN"`、`SGLANG_PLUGINS=hcu`，同时设置 `HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1`。`python3 -m unittest tests.runtime.owned_models_cpu -v` 等效入口运行 [隔离 CPU 测试](../tests/runtime/owned_models_cpu.py)：11 项通过，`CUDA_INITIALIZED False`；日志 `artifacts/migration-20261105/owned-models-cpu.log`。从实际 owned 文件 AST 选择原样定义并隔离依赖，验证视觉分块顺序/限额/超大单图、dtype、视频帧 grid、缺视觉编码器报错、DP 调用边界，以及 Muse RMS 数值、embedding 权重复用、单 rank 编码、模拟 gather 还原顺序；不冒充整模块导入、ViT、真实 collective 或 GPU 计算。
- `python3 tools/sync_deepseek_methods.py --fork-python "$FORK/python" --plugin-root "$PLUGIN" --profile current_v4 --check`：两份 facade unchanged，退出 0；日志 `artifacts/migration-20261105/current-v4-final.log`。

完整模型导入探针没有通过。禁 GPU 的首轮在官方依赖链 `fp8_kernel` → `is_gfx1250_supported()` → `torch.cuda.get_device_properties(0)` 触发 `No CUDA GPUs are available`；Muse text 首先报缺少 `sglang.kernels.ops.muse_spark`。第二轮仅 mock 设备属性/capability 查询、不 mock 分配或 kernel，官方 `fp8_utils.use_rowwise_torch_scaled_mm()` 仍因无 GPU 返回的 `(None, None)` 与 `(9, 4)` 比较而失败。两轮 JSON 分别为 `artifacts/migration-20261105/owned-model-imports.json`、`owned-model-cpu-imports.json`；报告器退出 0 仅说明保存证据成功，各模型状态均为 blocked，不记导入通过。

注册目标合同已由 598 增为 599（新增模型 resolver）。禁 GPU 后重跑完整严格 loader，实际退出 1、0 registered / 0 applied：插件初始化失败并出现 HCU detection `No CUDA GPUs are available`，完整 599 项合同未通过。禁 GPU 重跑既有 `tests.runtime.dsv4_registry_current` 也在官方导入期设备查询失败，退出 1，没有执行那五项测试。证据为 `artifacts/migration-20261105/runtime-no-gpu.json`、`runtime-no-gpu.log`、`dsv4-registry-no-gpu.log` 和 `no-gpu-checks.json`。此前 598/598 仅是旧工作树快照，不能沿用为本轮通过结论；不扩大 mock 伪造严格加载成功。

### V4 签名消费者复核

保留原签名诊断的退出 1，不整体豁免 28 个 mismatch。消费者与分支证据追加在 `artifacts/migration-20261105/signature-consumers.json`：candidate block amax 的 wrapper/JIT 成对替换并传 dtype，FP4 split 的 wrapper/JIT 成对替换并传 page8，owned scoring 调 owned flat logits 时不传 width_align，owned backend 调 source projection 时传 run_compressor/captured_index。这些只证明已审消费者的调用形状，未验证 kernel、Graph 或外部调用。

官方 `DeepseekV4HipRadixBackend` 不继承被替换的 owned backend 类，两个旧 workspace 调用仍缺新必选参数。现有 HCU [dsv4 registry](../hcu_sglang/layers/attention/dsv4_registry.py) 将常规及 draft 路由转到官方 trtllm factory，其默认分支构造已替换 base backend；直接/备用 HipRadix 路径仍有兼容风险，未声明支持。官方 DenseBlocks 的两个调用仍传 width_align；DeepGEMM prefill 分支受 `is_cuda()`、SM100+ 与可用 FP4 indexer gate 约束，官方 `is_cuda()` 要求 `torch.version.cuda` 非空，未经改写的 ROCm 构建选择 torch 分支。owned backend 仍构造该 DenseBlocks 与独立 HCU candidate indexer，不能把全部 DenseBlocks 消费者视为已经替换；手动/其他平台开启该分支仍有风险。上述真实路由测试在本轮无 GPU 环境被导入阻塞，静态条件不升级为运行证明。

V2 MLP 保留 fork 的 `input_quant_args` / `gateup_pre_quant` 位置顺序；已审 shared_experts 消费者使用 gateup_pre_quant 关键字，GLM 等 input_quant_args 调用使用关键字。旧外部位置调用兼容性仍未证明，没有为了签名工具结果重排参数破坏来源语义。

本轮台账新增/更新七个已审 GLM/Muse/shared visual 模型键为 in_progress；V4 与模型领域其余条目不因此完成。未运行 GPU 用例、完整 GLM/Muse 模型、模型精度/性能 A/B、真实 CP/TP/Graph、wheel、网页视觉验收；不 commit、不 push、不终止他人进程。


### 模型侧收尾门禁

完成上述代码、处置与交接文档后执行台账重建及 `--check`、导览重建及 `--check`、`ci/l0_gate.py`、`git diff --check`，均退出 0。L0 为 574 Python / 8 Skill / 0 errors；非 ignored Markdown 的本地标题锚点静态检查为 249 项、0 错误。执行台账当前 pending 2880、implemented 44、in_progress 60、upstream 26；这是全仓快照，不是模型完成比例。原始命令和输出保存在 `artifacts/migration-20261105/model-final-gates.log` / `model-final-gates.json`，锚点检查为 `model-markdown-anchors.json`；不是浏览器渲染或视觉验收。来源身份复核见 `model-input-identities.json`：两份来源 SHA 未变且工作树干净，插件 main 工作树包含本轮与并行运行时修改、尚未提交。


## 2026-11-05 GLM 专用运行时 owned 接线补齐

运行时负责人完成五个专用模块迁入后，模型侧只改 [GLM 模型](../hcu_sglang/models/glm5_next/model.py) 的五个 import，并同步 [来源合同](../tests/contracts/owned_model_sources.json) 的可逆替换；计算 body、注册条件与回退规则保持原样。上一节“五个专用依赖未齐”是迁入前的历史状态，本节更新接线状态，不据此宣称完整模型可运行。

| DAS 模块（相对 sglang.srt.layers） | owned 依赖 | 支持条件与验证边界 |
|---|---|---|
| `layer_boundary.hcu_legacy` | [glm5_next_layer_boundary.py](../hcu_sglang/layers/glm5_next_layer_boundary.py) | HCU GLM 的 LayerCommunicator/模式/上下文接口；未执行完整 decoder |
| `utils.glm5_next_cp` | [glm5_next_cp_utils.py](../hcu_sglang/layers/glm5_next_cp_utils.py) | GLM CP metadata、split/gather/scatter；未执行真实 collective |
| `communicator_glm5_next_cp` | [communicator_glm5_next_cp.py](../hcu_sglang/layers/communicator_glm5_next_cp.py) | CP communicator 与 KV prefetch；未执行 CP 通信 |
| `communicator_glm5_next_mhc` | [communicator_glm5_next_mhc.py](../hcu_sglang/layers/communicator_glm5_next_mhc.py) | MHC communicator；未执行 mHC kernel |
| `communicator_glm5_next_mhc_cp` | [communicator_glm5_next_mhc_cp.py](../hcu_sglang/layers/communicator_glm5_next_mhc_cp.py) | MHC+CP communicator；未执行组合路径 |

五个目标共 14 个导入符号均在 owned 源码顶层定义或导入；来源合同逆转全部替换后，与固定 DAS 来源文件逐字节相同。依赖内部接线和计算实现归运行时负责人维护，模型侧未改其文件。映射、模型与五份依赖 SHA256 记录在 `artifacts/migration-20261105/glm-owned-wiring.json`。来源与官方 SHA 沿用上一节；这是共享脏工作树上的增量验证，不复用旧 598/598 加载结果。

本轮仅运行禁 GPU 的检查，不运行 GPU kernel、真实通信、完整模型或精度性能 A/B。Muse 专用依赖仍待运行时负责人交接。具体门禁和导入结果见本节后续记录。

实际执行 `/opt/saltstack/salt/bin/python3.10 -m unittest discover -s tests -v`：133 项、120 通过、13 skipped，8.886 秒，退出 0；包括六份来源 SHA256/替换合同与 owned 注册/NextN 合约。13 项 skipped 仍因未启用 `HCU_PLUGIN_RUN_LAYER_FIX_TESTS`。原始日志为 `artifacts/migration-20261105/unittest-glm-owned-wiring.log`。

容器 Python 3.10.12，官方源码模式 `PYTHONPATH="$OFFICIAL/python:$PLUGIN"`、`SGLANG_PLUGINS=hcu`，禁用 HIP/ROCR/CUDA 可见设备且无 mock，分别执行真实 `hcu_sglang.register()` 与 `importlib.import_module("hcu_sglang.models.glm5_next.model")`：两项均 blocked，报 `RuntimeError: No CUDA GPUs are available`，子进程退出 1，`cuda_initialized_after=false`。完整调用与 traceback 保存在 `artifacts/migration-20261105/glm-owned-wiring-import.json` / `.log`；外层报告器退出 0 只代表证据已保存。五个 owned 依赖模块可用不等于完整模型导入通过。本轮不重跑严格 599 项加载，旧成功结果仍不可沿用。

本轮结构门禁使用 Python 3.10 执行 `tools/build_migration_execution.py` 及 `--check`、`tools/build_guide.py` 及 `--check`、`ci/l0_gate.py`、`git diff --check`，并检查本节新增相对链接与台账引用锚点。逐条命令、退出码和输出保留在 `artifacts/migration-20261105/glm-owned-wiring-gates.json` / `.log`。导览仅做构建与快照检查，浏览器渲染、交互和窄屏视觉未验证。


## 2026-11-05 Muse Spark owned 依赖接线补齐

运行时负责人交付 Muse 依赖后，模型侧只改 [text 模型](../hcu_sglang/models/muse_spark/model.py) 14 处和 [omni 模型](../hcu_sglang/models/muse_spark/omni.py) 4 处 import，并同步 [来源合同](../tests/contracts/owned_model_sources.json)。覆盖顶层以及 int4、megamoe、FinalizePushWorkspace、processor 等延迟导入；两个计算 body、继承关系、原注释和 docstring 不变。上一节的 Muse 依赖未交接描述属于早期快照，当前映射如下；路径存在和静态符号可用不等于完整运行验证。

| DAS 来源依赖 | owned 依赖 | 支持与验证边界 |
|---|---|---|
| `sglang.kernels.ops.muse_spark.*` | `hcu_sglang.kernels.ops.muse_spark.*` | 接通八个直接引用的 kernel Python 模块；未执行 kernel |
| `sglang.srt.layers.muse_spark.*` | `hcu_sglang.layers.muse_spark.*` | 接通七个专用 layer 模块；BF16/FP4/int4/megamoe、audio/NaViT 完整计算未验证 |
| `sglang.srt.configs.muse_spark` | [configs_muse_spark.py](../hcu_sglang/configs_muse_spark.py) | 使用同一 owned config 定义；自动配置发现与 checkpoint 加载未验证 |
| `sglang.srt.multimodal.processors.muse_spark_omni` | [processor](../hcu_sglang/multimodal/processors/muse_spark_omni.py) | 在原方法内部延迟导入，processor 反向引用 owned omni；预处理完整执行未验证 |

来源仍固定为 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e` 和官方 `baa9befa381511cd4d56f83980951e5a45fffc6d`。18 个 import 位置及依赖 SHA256 保存在 `artifacts/migration-20261105/muse-owned-wiring.json`，两份模型逆转已声明替换后与固定来源逐字节相同。未修改运行时负责人所属文件；已通知其在本轮接线后复验 processor。运行时负责人的 Helion 缺包/门控证据单独保留，模型侧不将其转述为本轮 kernel 验证。HCU 仍按架构严格注册，缺依赖透传，不以官方回退掩盖异常；两个模型条目保持 in_progress。

实际执行宿主 Python 3.10.19 的 `-m unittest discover -s tests -v`：135 项、13 skipped，因新增运行时来源合同的 32 个 subTest failure 而退出 1。失败位于 `test_runtime_owned_sources.RuntimeOwnedSourceTests.test_only_declared_deltas_change_fixed_source_bytes`：合同列了文件中未出现的反向替换，严格 `assertIn` 报错；已通知该合同负责人修复，不放宽断言或改来源注释来迎合合同。原日志 `artifacts/migration-20261105/unittest-muse-owned-wiring.log` 保留；这不是 32 个独立测试方法，也不记全量通过。

容器禁 GPU 运行 `tests.runtime.owned_models_cpu`：11 项通过，0.048 秒、退出 0，CUDA 未初始化；原日志 `artifacts/migration-20261105/muse-owned-wiring-cpu.log`。这是原样 AST 定义的隔离 CPU 行为检查，不是完整模型。容器使用官方源码模式，HIP/ROCR/CUDA 可见设备均设 -1、无 mock；真实 `hcu_sglang.register()`、text 和 omni 整模块导入均被官方 `fp8_kernel -> is_gfx1250_supported -> torch.cuda.get_device_properties(0)` 阻塞，子进程退出 1、CUDA 未初始化。完整命令与 traceback 在 `artifacts/migration-20261105/muse-owned-wiring-import.json` / `.log`，外层报告器退出 0 只表示证据保存成功。

本轮门禁使用 `tools/build_migration_execution.py` 及 `--check`、`tools/build_guide.py` 及 `--check`、`ci/l0_gate.py`、`git diff --check`，另单独运行模型来源/注册合约并检查本节链接。逐项结果记录到 `artifacts/migration-20261105/muse-owned-wiring-gates.json` / `.log`。这是含并行修改的脏工作树，不复用旧加载结论；未重跑 599 项严格加载，未执行 GPU、真实通信、完整模型、精度性能 A/B、wheel 或浏览器视觉验收，未 commit/push。


### Muse 来源合同修正后全量复验

运行时负责人修正冗余反向替换并收紧 import 检查后，模型侧经 SSH 使用宿主 Python 3.10.19 再执行 `-m unittest discover -s tests -v`：136 项、123 通过、13 skipped，9.360 秒、退出 0。来源合同及对应测试文件在本轮运行前后 SHA256 一致；校验三份文件为 runtime source 合同、其结构测试和 model source 合同。原 135 项/32 个 subTest 失败日志保留，不覆盖历史失败记录。新日志 `artifacts/migration-20261105/unittest-muse-owned-wiring-recheck.log`，命令/返回码/前后哈希在 `artifacts/migration-20261105/muse-owned-wiring-recheck.json`。

这次只复验仓库单测，未重跑完整模型导入、GPU 或 processor，不改变此前导入 blocked 的边界。追加记录后重建执行台账和导览并检查快照，运行 L0 与 `git diff --check`；逐条结果在 `artifacts/migration-20261105/muse-owned-wiring-recheck-gates.json` / `.log`。统一 CSV 追加新结果，保留原 fail 行。


## 2026-11-05 运行时目标映射、批量 FA 与 GLM/Muse 依赖收口

### 固定来源、对应表与剩余工作

本节覆盖运行时负责人分配的 Attention、量化、mem_cache、distributed/disagg，以及本轮优先接入的 GLM/Muse 依赖。来源固定为 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e` 与官方 `baa9befa381511cd4d56f83980951e5a45fffc6d`；插件从 `1eb4abaa3a3ad5bb7bbc9a8b758488639f4db1c7` 的共享脏工作树继续，保留其他负责人的未提交修改。

逐目标结果写入 [307 行历史对应表](../plans/hcu-runtime-target-review-20261105.csv)，非平凡适配写入 [20 行差异清单](../plans/hcu-runtime-differences-20261105.csv)。每条含注册目标、DAS 路径/符号、执行台账状态、Python 等价快照、Hook 类型、owned 定义、审查结论和已有测试索引。映射只证明静态对应与注册链，不等于整文件或模型等价。

| 审查分类 | 目标数 | 含义与边界 |
|---|---:|---|
| Source/声明归一后 AST 一致 | 163 | REPLACE 定义在函数名、native 名称空间、super、文档缩进的显式规则下一致 |
| 已记录的控制差异 | 20 | 逐项列出描述符、继承、V4/GDN/缓存适配理由；其中模型侧项继续由模型负责人审调用方 |
| AROUND/AFTER 适配 | 120 | 保留当前有效 original，不把包装器文本与 Source 执行体混作 AST 相等 |
| 原生复用/装饰器后的 owned 方法 | 2 | `get_kv_class` 方法体两侧一致；Mooncake send 可定位到 owned 实现 |
| 官方独有、DAS 不适用 | 2 | `compress_hip` 的两个官方兼容目标在 DAS 无来源文件 |

本轮更新 43 个运行时 decisions 键并重建执行台账。扩展后的本领域 307 条文件级记录为 `implemented=47`、`in_progress=19`、`pending=238`、`upstream=3`；因此仍有 257 条 pending/in_progress，不能宣称全量迁移或阶段一已完成。`sglang-das-python-equivalence.json` 仍只表示固定 official/fork 的整文件 AST 关系，没有用来覆盖人工审查或生成运行结论。

### 批量 paged-varlen 的实际修复

[flashattention_interface.py](../hcu_sglang/layers/attention/flashattention_interface.py) 原先在进入 paged varlen 分支前执行 `q.view(-1, max_seqlen_q, ...)`。`max_seqlen_q` 是批内最大长度，不是拉平 Q 的固定切分长度；c4 实例总 token=1138、max=1083，必然不能整除。DAS 对应接口明确要求这种形态直接使用 `cu_seqlens_q` 和 page table。修复仅把既有 `q_4d` 构造移到 varlen 返回之后，provider 参数和 decode 的单 token reshape 不变。

新增 [flashattention_interface_cpu.py](../tests/runtime/flashattention_interface_cpu.py)，使用真实 CPU tensor 和 mock provider 保留公开入口/输出边界。修复前 c4/c8 分别报 `invalid for input of size 3495936/3686400`，c1 通过；修复后 c1/c4/c8 及 decode 共两个测试方法通过。真实 GPU/模型复跑留给后续验证，本阶段未执行。

### GLM/Muse owned 依赖

| 范围 | 本轮实现 | 验证边界 |
|---|---|---|
| GLM legacy/CP/communicator | 新增 `glm5_next_layer_boundary.py`、`glm5_next_cp_utils.py` 和三个 `communicator_glm5_next_*` 模块；复用已有 DSA、V4 CP、Mamba page-plan 与 fused-RMS owned helper | GLM text/vision/NextN 实际导入通过；未运行 decoder、CP/TP collective 或 kernel |
| Muse layers/kernels/config/processor | 迁入 9 份 layer、23 份 kernel Python、1 份 config 和 1 份 processor；统一 owned import 前缀 | text/omni/processor 实际导入通过；未执行完整模型或媒体预处理 |
| Muse Helion 兼容 | [muse_spark_spec.py](../hcu_sglang/kernels/muse_spark_spec.py) 固定 DAS backend 描述，并只补 `forward_helion` 映射/优先级 | 常规依赖导入及 CPU 能力拒绝通过；容器缺 `helion` 包，四个可选实现仍明确报错 |
| Muse 媒体配置 | [encoder_preprocessing.py](../hcu_sglang/multimodal/encoder_preprocessing.py) 以冻结 dataclass 子类增加 `preprocess_off_event_loop`、`audio_sample_rate`，经正式类 REPLACE Hook 接入 | 新旧字段、默认值和公开应用通过；未验证 encoder DP 或实际媒体执行 |

[运行时来源合同](../tests/contracts/runtime_owned_sources.json) 固定 40 份 GLM/Muse/spec 来源 SHA256、目标哈希及仅允许的可逆差异；[结构测试](../tests/test_runtime_owned_sources.py) 同时检查来源恢复、语法和家族 import 漂移。Muse 使用的 8 份 JIT `.cuh` 经 `tools/audit_jit_resources.py` 逐字节和模式核对，全部为 `identical_owner_only`，没有新增编译或数值证据。

### 本轮实际验证

所有命令均经 SSH 在 host-c 执行；容器为 `<plugin-container>`，容器 Python 3.10.12，官方源码模式使用 `PYTHONPATH="$OFFICIAL/python:$PLUGIN"` 和 `SGLANG_PLUGINS=hcu`。宿主解释器为 `/opt/saltstack/salt/bin/python3.10`（3.10.19）。日志保存在 `artifacts/kimi-runtime-closure-host-20261105/`；该目录不是 Git 跟踪证据，长期交接需保留对应路径。

| 命令/检查 | 实际结果 |
|---|---|
| 宿主 `python3.10 -m unittest discover -s tests -v` | 136 项、123 通过、13 skipped，9.285 秒，退出 0；日志 `unittest-final.log` |
| 容器 `python3 tests/runtime/flashattention_interface_cpu.py` | 2 项通过，12.679 秒；`flashattention.log` |
| 容器 `python3 tests/runtime/glm_muse_dependencies_cpu.py` | 5 项通过，24.727 秒；`glm-muse-cpu.log` |
| 容器 `python3 tests/runtime/muse_media_config_cpu.py` | 1 项通过，41.727 秒；`muse-media-config.log` |
| 容器设 `SGLANG_USE_LIGHTOP_CHANNEL_FP8=1` 后运行 `tests/runtime/compressed_fp8.py` | 14 项通过，1.216 秒；`compressed-fp8.log`；缺省 opt-in 条件下的失败不记为代码回归 |
| 真实 register/apply 后导入 GLM text/vision/NextN、Muse text/omni/processor | 6/6 `IMPORT_OK`；`owned-model-imports.log`。导入期 CUDA 已初始化，但没有运行 GPU kernel |
| `tools/validate_plugin_runtime.py` 使用最新目标合同 | **600 registered / 600 applied / 0 unapplied / 0 errors**，4 个具名 seam；`strict-loader.json` |
| `tools/audit_jit_resources.py` | Muse 8/8 资源来源字节和模式一致；`jit-resources.json` |
| `tools/build_migration_execution.py` 及 `--check` | 重建与快照一致，退出 0 |

未验证：全部 GPU kernel/Graph、完整模型服务、真实 CP/TP/PD collective、GLM/Muse 数值与性能、可选 Helion 执行、媒体数据执行、wheel 安装、浏览器视觉验收。其他 pending/in_progress 条目保持原状态；未 commit、未 push，未修改 DAS 或官方来源树。

结构收尾时执行 `tools/build_guide.py` 及 `--check`、执行台账 `--check`、`ci/l0_gate.py` 和 `git diff --check`，均退出 0；L0 为 620 个 Python 文件、8 个 Skill、0 errors。导览已重建并通过快照检查；该结果不是浏览器截图或交互验收。原始输出见 `artifacts/kimi-runtime-closure-host-20261105/structure-final.log`。


## 2026-11-05 KV CPU 缺口补齐（进行中）

本轮接手 KV/PD/distributed/native 共 104 条；其中本范围 CPU-first 为 19 条。新增 [CPU 方法实现](../hcu_sglang/mem_cache/cpu_cache_methods.py) 与 [窄 Hook](../hcu_sglang/mem_cache/cpu_cache.py)，由 allocation 注册入口接入。当前抽取 token-major Mamba 共享 entry 偏移、超大多模态条目拒绝、HF3FS/SeaweedFS Mamba TP 键、TensorCast packed 检查、StorageAttachment 双窗口阈值/清理及 Mamba external-linker 生命周期，保留官方类身份和非 HCU original 回退。来源定义与文件 SHA 见 [独立合同](../tests/contracts/cpu_cache_sources.json)。此处为进行中记录，尚未完成本轮验证；不记 verified，也不据此关闭其余条目。


## 2026-11-05 CPU 缓存许可、来源登记与文件头门禁

按本轮合规审查，给 [CPU 方法副本](../hcu_sglang/mem_cache/cpu_cache_methods.py) 原样恢复 Tensorcast 的 SPDX 与 SGLang 版权两行，并补入 [第三方清单](../THIRD_PARTY_NOTICES.md)。方法正文未改动；[逐定义合同](../tests/contracts/cpu_cache_sources.json) 继续固定 20 个来源定义，不把局部抽取描述为整文件等价。

[运行时来源合同](../tests/contracts/runtime_owned_sources.json) 新增 extracted_files 与 adapter_files：前者固定 CPU 方法目标 SHA、七个来源文件 SHA 并引用逐定义合同；后者登记 CPU Hook、模型 registry 和五个 entries 文件的目标 SHA、所接来源 SHA，明确为本仓原创接线，不伪装成来源整文件副本。原 files 的可逆差异语义保留。两份来源合同同时保存来源原始头部行供离线检查。

[L0](../ci/l0_gate.py) 按来源注册表检查：来源路径、SHA256、原始头部与 source_declaration 必须齐全；有声明时逐字保留，只有一种声明时保留该声明；无声明时明确登记“来源无声明”，不补造归属。抽取副本逐来源登记，原创接线仅核验来源记录，不强制复制来源头。新增 [门禁回归](../tests/test_l0_migration_headers.py) 覆盖无声明、部分声明、元数据缺失、正文伪造头部、替换原版权、空文件绕过和原创适配边界；扩展 [来源测试](../tests/test_runtime_owned_sources.py) 核验新登记与去重。

本轮验证结果随后追加。当前仍未完成 StorageAttachment 初始化、Mamba 正式 linker 接线和其余 104 条审查；本节许可修复不改变运行时完成状态。未执行 GPU、完整模型、性能、wheel 或浏览器视觉验收；不删除快照，不 commit/push。


许可门禁首轮实际执行（宿主 `/opt/saltstack/salt/bin/python3.10`，Python 3.10.19）：`ci/l0_gate.py` 返回 1，649 个 Python、8 个 Skill，新增严格规则报告 60 个文件的 116 条 SPDX/版权缺项。逐文件回读固定 DAS 来源并核对 SHA，60/60 匹配；56 份来源本身两项皆无，4 份只有一种声明。这些不是本轮新增认定的“丢失来源声明”。未为通过门禁而改造这些来源副本；需要区分“完整保留原有声明”和“来源本身补齐声明”的合规处理。

首轮全仓单测 150 项，失败 2、错误 2、跳过 13，10.351 秒，退出 1。三处整文件来源合同问题已交回对应负责人；本轮新增测试对量化逐定义合同的格式兼容随后修正，原始失败日志保留。聚焦门禁回归 9/9、CPU 来源合同 3/3 通过；不以此代替全仓通过。原始命令、返回码、日志与来源头核对分别保存在 `artifacts/license-gate-20261105/results.json`、`focused-results.json`、`source-header-audit.json` 及同目录日志。


来源规则最终收敛为 Chief 确认的“有声明逐字保留、无声明登记但不补造”。回读两份合同全部来源并核对固定 SHA 后，在每条 source/source_sha256 旁增加 source_header_lines 与 source_declaration（“来源无声明”或“保留来源声明”）；extracted_files 按每个来源分别登记，adapter_files 只做溯源，不声称源头部应复制到原创文件。

按最终规则首次复验：`/opt/saltstack/salt/bin/python3.10 ci/l0_gate.py` 返回 0，652 个 Python、8 个 Skill、0 errors；`/opt/saltstack/salt/bin/python3.10 -m unittest discover -s tests -v` 执行 157 项、142 通过、2 失败、13 skipped，10.123 秒，返回 1。两项失败均为 GLM kpool/planner 目标 SHA 与合同不同，已交原负责人核对；文件头规则 14 项全部通过。最终规则日志及命令返回码见 `artifacts/license-gate-20261105/source-aware-results.json`、`l0-source-aware.log`、`unittest-source-aware.log`；首轮严格规则失败保留为历史证据，不覆盖。


## 2026-11-05 KV 等待状态与 Mamba linker 构造入口（进行中）

在既有 [CPU Hook](../hcu_sglang/mem_cache/cpu_cache.py) 中增加 StorageAttachment.__init__ 的 AROUND 适配：先调用官方 original，再仅在 HCU 且 cache 缺字段时创建 _storage_prefetch_wait；已有等待状态不覆盖，非 HCU 不新增字段。另将 DAS UnifiedCacheLinkerWrapper.__init__ 原文抽入 [方法副本](../hcu_sglang/mem_cache/cpu_cache_methods.py)，通过正式 AROUND target 接入；只在私有 globals 字典中将 supported components 增加 MAMBA，避免污染 native 全局支持集合与非 HCU original 回退。目标列表和 [逐定义合同](../tests/contracts/cpu_cache_sources.json) 同步扩展为 21 个原文定义、9 个组，来源注册表追加 linker 来源与最新目标 SHA。

[CPU 行为测试](../tests/runtime/cpu_cache_cpu.py) 增加等待状态初始化/保留、Mamba 构造接纳、其他组件拒绝及 HCU 调用后非 HCU 仍拒绝 Mamba。新增构造测试使用显式 namespace/cache fixture，并非完整 linker 模块导入；原来的两个 leaf 模块仍经真实 HookRegistry 应用。完整 storage/Mamba 的禁 GPU 导入仍有既知依赖阻塞，未扩大 mock 绕过。完整 linker 的 match/load_back、host-prefetch 与错误协商方法尚未迁入，不能据本节将该来源整文件标记 implemented/verified，也不能关闭全部 104 条。

本节代码的实际复验结果随后追加；未运行 GPU、模型服务或性能测试，未 commit/push。


断网前构造入口版本的实际结果已落盘：容器禁 GPU 执行 `python3 tests/runtime/cpu_cache_cpu.py`，11 项、0.036 秒、全部通过，退出 0；包括 GPU 未初始化断言。宿主执行 `python3.10 -m unittest discover -s tests -v`，157 项、143 通过、1 失败、13 skipped，10.080 秒，退出 1；剩余失败为 GLM kpool/planner 反向恢复来源 SHA，交原负责人修正。完整命令与返回码见 `artifacts/kv-cpu-20261105/constructor-results.json`，对应 `constructor-runtime.log` 与 `constructor-unittest.log`。随后的 SSH 超时退出 255，未执行远端读写；节点恢复后继续复验，不用断网前失败日志覆盖后续结果。


节点恢复后复验构造入口版本：宿主 `/opt/saltstack/salt/bin/python3.10 ci/l0_gate.py` 返回 0，652 个 Python、8 个 Skill、0 errors，72.999 秒；同解释器执行 `-m unittest discover -s tests -v`，157 项、144 通过、13 skipped，13.654 秒，返回 0。GLM planner 的旧来源合同失败已由原负责人修复；日志和精确命令见 `artifacts/kv-cpu-20261105/resume-gate-results.json`、`resume-l0.log`、`resume-unittest.log`。这是新增 CP 登记前的结果，后续改动另行复验。

## 2026-11-05 CP LayerSplit 四份完整文件审查

回读固定 DAS HEAD，核对 CP LayerSplit 包入口、deepseek_v4_layout、pool_base、transfer 四份现有 owned 文件。逐字节反转声明的 import 差异后均恢复来源 SHA，计算正文没有其他变化；来源没有声明时仅登记“来源无声明”。完整映射和静态调用方见 [本批审查](../plans/hcu-kv-cpu-review-20261105.json) 与 [来源合同](../tests/contracts/runtime_owned_sources.json)。V4 sizing 和 CP pool 调用 layout、CP pool 继承 base；公开 setup-state 适配及 owned protocol/Mooncake 使用 transfer。

本批只将上述四个文件处置为 implemented，不标记 validated/verified。prefill/decode 仍有两处 Source transfer import，保留为独立 PD 接线缺口；CPU 数值、真实 CP/PD、多进程、GPU、模型和性能未验证。104 条任务仍在进行，未 commit/push。


CPU-first 逐文件复核新增六条 implemented：token_major、multimodal_cache、HF3FS、SeaweedFS、TensorCast、StorageAttachment。逐项比较固定官方与 DAS 的全部叶子定义，实际变更定义集合与 CPU 抽取合同逐项相等；同时人工审查完整文本 diff，记录额外类型导入和构造状态。六条使用 allocation → cpu_cache → 公开方法 Hook，保持 native 类身份。StorageAttachment 连接现有 window_cache_init/window_pipeline 的双窗口入口；完整 linker 仍是单独缺口。对应来源/官方 SHA、变更定义和适用验证边界追加到 [本批审查](../plans/hcu-kv-cpu-review-20261105.json)。此批已登记十条文件实现（四个完整副本、六个完整差异审查），均未标记运行时等价；104 条中其余 94 条仍未因本批审查而关闭。


### 2026-11-05 KV 预算公式核对与 CPU adapter H1

本批在新增 10 条 implemented 登记后补跑检查；这些登记不代表 validated 或 verified，其余 94 条仍在迁入审查。`hcu_sglang/mem_cache/cpu_cache.py` 为本轮原创接线，按 H1 补 HYGON Copyright 与 Apache-2.0 SPDX，并更新来源合同 adapter SHA；抽取方法的来源声明与来源 SHA 不变。

固定官方 `baa9befa381511cd4d56f83980951e5a45fffc6d` 与 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e` 核对：`KVCacheConfigurator._profile_available_bytes`、`_resolve_memory_pool_config`、`compute_post_capture_kv_resize` 三个函数逐字相同。普通非 GLM/非 MLA 的 MHA cell-size 在 4 组合成 CPU 输入下相同；无 spec、无 replay、无 fused draft 的 Mamba 预算在 54 组合成输入中 51 组相同。另 3 组为关闭 radix cache 且 max_running_requests=1、attn_dp_size=2：官方得 0 槽后 RuntimeError，DAS 以 max(1, ...) 得 1 槽。该边界差异不是本轮 A/B 已命中的证据。探针首次缺 get_memory 夹具，第二次触发该真实边界异常，最终探针记录两侧返回或异常并断言差异仅发生于此边界。

证据：`artifacts/kv-cpu-20261105/budget-formula-review.json`。本次是从固定源码抽取函数并注入显式 namespace 的 CPU 公式探针，不是完整模块导入、真实 Hook、实际显存采样或模型验证。实际 A/B 日志及输入预算仍待核对，max_total_num_tokens 差 0.24% 的原因未确定；不据文件级函数计数推定漏迁。不运行 GPU，不 commit/push。


### 2026-11-05 TreeComponent 完整差异审查

`unified_cache/components/base.py` 全部差异已审查：`refresh_lru` 的 match 改 if/elif 在 WALKDOWN 空/非空、MATCH_END 空/非空、INSERT_END、非法 phase 六组显式 CPU namespace 夹具下返回/调用/异常相同。`create_buffer_pipeline` 反转 owned pipeline import 后 AST 相同，已有正式 AROUND 与 `init_hicache` 主/辅助 SWA consumer 接通；新增 SWAComponent 仅 TYPE_CHECKING。本条从 in_progress 改 implemented，累计本批 11 条、余 93 条仍未闭合，不晋升 validated/verified。证据存 `plans/hcu-kv-cpu-review-20261105.json`。未运行完整 controller/storage、PD/GPU、模型或性能验证。

前一检查批：execution build/check、guide build/check、git diff --check 与 L0 退出 0；157 项全仓单测失败（13 skip，3 个失败断言，涉及 GLM dsa_backend.py/kpool/indexer.py 目标 SHA 漂移），已交对应负责人核对，不能记全仓通过。日志：`artifacts/kv-cpu-20261105/review-gate-results.json` 与 `review-unittest.log`。


### 2026-11-05 A/B 容量差的实际预算证据

只读核对仓外 `test-results/runs/dump-20261105` 的 A/B server 日志与 server_info。TP0 加载前可用显存 A=135.50 GB、B=135.64 GB；加载后 A=120.42 GB、B=120.71 GB；日志权重占用 A=15.08 GB、B=14.93 GB。mem_fraction_static 同为 0.842461484375，按已确认相同的预算采样公式，日志四舍五入数推算预算增量约 0.268 GB。Mamba 槽 A=652、B=654，SSM 日志 45.91→46.05 GB；KV token 3418432→3426496，内存 telemetry 52.162→52.285 GB。依据后者估算每 token 16384 bytes 时，8064 token 对应 0.123046875 GiB，和 Mamba 增量合起来与预算增量相容。该 16384 值由四舍五入 telemetry 推算，尚非实际运行时 cell_size 采样。

本配方 radix 启用、attn_dp_size=1、spec/replay 关闭，因此 CPU 公式探针发现的小请求边界不适用。现有证据支持先核预算输入/驻留显存，不能仅凭 0.236% 容量差定性每 token 布局或构造漏迁。未采集实际未舍入 free memory/预算/每槽字节，未验证该差异与 logprob 偏差的因果关系。完整字段、SHA 和原日志行号：`artifacts/kv-cpu-20261105/ab-memory-budget-evidence.json`。

### 2026-11-05 LRU 夹具证据更正

复查发现前批 refresh_lru namespace 夹具误把 phase 与 node 的位置传反，六组旧输出全部落入非法 phase，不能支持正常分支验证；撤回该批六组行为通过结论。已保留 superseded_lru_fixture_outputs 并按真实签名 (self, phase, node, root_node) 重跑：WALKDOWN 空值无调用、非空仅 reset_node_mru；MATCH_END 空/非空均 reset_node_and_parents_mru，断言 node/root/predicate 身份；INSERT_END 无调用；非法 phase 仅 ValueError。六组官方与 DAS 结果一致且符合独立预期。证据：artifacts/kv-cpu-20261105/lru-corrected-fixture-results.json 与 plans/hcu-kv-cpu-review-20261105.json。范围仍限固定源码方法与显式 namespace，真实 Hook/完整模块/GPU/模型未验证；implemented 状态不变。


### 2026-11-05 page-plan 原文恢复与 CPU 证据边界

固定 DAS HEAD 的 layer_split.py 仅含 MainKVPagePlan、_build_unique_physical_pages、build_main_kv_page_plan 三个定义。本轮在 [既有 owned 模块](../hcu_sglang/mem_cache/dsa_cache_layer_split.py) 恢复来源 docstring 与完整声明，三个定义含 decorator 逐字相同；未修改 page-plan 算法。来源 SHA256 为 1c253a2104e15179f8585d35c17f70c3bcc41cabaf1dad041d9aa61ea23efa30。在 [定义合同](../tests/contracts/runtime_reviewed_definitions.json) 增加第九组，并在 [来源合同](../tests/contracts/runtime_owned_sources.json) 明确仅覆盖这三个定义；其余 LayerSplit pool 不据此关闭。正式 dsa 注册、DSA utils 与 GLM CP 调用链已静态审查。[本批审查](../plans/hcu-kv-cpu-review-20261105.json) 和 [迁移处置](../plans/sglang-das-decisions.json) 登记本条 implemented，累计 12 条，104 条中其余 92 条未因本批工作闭合，不晋升 validated/verified。

容器 Python 3.10.12、Torch 2.11.0，HIP/ROCR/CUDA_VISIBLE_DEVICES 均为 -1。完整模块测试 dsa_plan_fix 尚未加载：首次导入触发 GPU 属性探测，加入显式硬件夹具后仍在 fp8_utils 的 capability 比较报 TypeError；两次均退出 1，不能计通过。改用固定源码显式 namespace，来源与 owned 各 7 例：空批、history/current 去重与 dummy 过滤、重复 request、非法 page、负 length、请求行不足、表容量越界；包含 dataclass 对象身份断言。合计 14 例通过，进程退出 0、4.217 秒，CUDA 未初始化。日志及脚本为 artifacts/kv-cpu-20261105/page-plan-mha-cpu-diagnostic*；完整导入失败日志 page-plan-runtime* 保留。此结果不代表真实模块/Hook/CP consumer 执行。

同一 namespace 探针核对 MHA.set_kv_buffer：DAS 有 FP8 clamp，插件继承官方方法而在 _store_kv_layer 实现 HCU page 布局。首次探针预期官方将越界值写成 NaN，但该断言失败（退出 1、4.855 秒）；复核实测 Torch 2.11.0 CPU 的直接 cast 已将 +/-1000 饱和为 +/-448，两侧写入字节均为 [126,254]、NaN 数为 0。因此未复现 CPU 数值差异；仅登记静态 clamp 差异和 HCU/真实模型范围未验证，不记实证缺陷，不作为 r04 归因。失败日志 page-plan-mha-cpu-probe* 与新诊断产物分别保留，诊断中的 runner import 与官方 storage callback 均为显式夹具。

未验证：完整模块/正式 Hook 的 page-plan CPU 用例、真实 CP/PD、多进程、GPU、模型数值与性能、wheel、导览浏览器渲染/交互/窄屏。未改 MHA 算法，未启动服务，未 commit/push。容量差按已确认口径归档：A 权重驻留后可用显存少 0.29 GB，KV 少 8064 token，Mamba 槽 652 对 654，原因未定位，不视为已对齐。本轮门禁结果随后追加。


page-plan 批实际门禁（宿主 Python 3.10.19）：execution build/check、guide build/check、git diff --check 全部退出 0；L0 653 个 Python、8 个 Skill、0 errors，23.294 秒；全仓 unittest 157 项、144 通过、13 skipped，测试 10.134 秒、进程 10.293 秒，退出 0。此前 GLM 合同三处失败本轮未再出现，不覆盖旧失败记录。命令、返回码和合同前后 SHA 见 artifacts/kv-cpu-20261105/page-plan-gate-results.json；此结果是下面两份来源合同登记前的快照。

### 2026-11-05 cleanup 与 CP utils 完整副本审查

[cleanup](../hcu_sglang/mem_cache/cleanup.py) 与 [CP utils](../hcu_sglang/mem_cache/cp_cache_layer_split/utils.py) 均与固定 DAS 来源逐字节相同，无反向替换；SHA256 分别为 a3a347d73b6cdf1e48f4ef446d6b7ec51f14f17afac969d4abdf42731c3c0b3c、ebc80c484f4abbb729a3c32853e14c63b38e1b0c14689a72f28ac8a1679ecec8。两来源无声明，只在 [来源合同](../tests/contracts/runtime_owned_sources.json) 登记“来源无声明”，不补造归属。现有 common/PD prefill 与 CP pool_base/layout 调用方已审查；PD 正式注册路径为顶层 disaggregation → disagg.integration → prefill.register_hooks。回读共享处置表发现这两条原已 implemented，因此本轮仅增强审查/来源合同和 CPU 证据，不重复算状态晋升。本批审查共覆盖 14 条 implemented，104 条中另 90 条未因本批审查闭合；均不晋升 validated/verified。

新增原创 [CPU 回归](../tests/runtime/cleanup_cp_utils_cpu.py)，按 H1 添加版权与 SPDX。容器源码模式、SGLANG_PLUGINS 为空、三组 GPU 可见开关均 -1，真实导入 owned cleanup、CP utils 与 pool_base；9 项测试通过，测试 0.055 秒、进程 9.397 秒，退出 0，CUDA 未初始化。覆盖完成结果对象身份及只释放一次、未知副作用隔离、显式无副作用失败重试、非 abort 回退、重入释放隔离、独立子步骤，以及 0..20 层/1..8 分片的连续不重叠覆盖、宽度均衡、owner 映射、真实 pool_base 全局偏移与非法输入；配置开关测试明确使用 parallel-state fixture。完整命令与日志：artifacts/kv-cpu-20261105/cleanup-cp-utils-runtime-results.json、cleanup-cp-utils-runtime.log。

生产运行时代码本节未改；仅增加来源审查/合同与测试。真实 request allocator、副作用失败恢复、完整插件注册、scheduler/PD 通信、CP 多进程、GPU、模型数值与性能仍未验证。新增登记后的最终门禁另行追加；未 commit/push。


### 2026-11-05 cleanup/CP 合同门禁与断联后文档收尾

cleanup/CP 来源合同登记后的断网前门禁已核对原始 JSON 与日志：宿主 `/opt/saltstack/salt/bin/python3.10` 执行 execution build/check、guide build/check、`git diff --check` 均退出 0；L0 为 654 个 Python、8 个 Skill、0 errors，进程 19.669 秒；全仓 unittest 157 项、144 通过、13 skipped，测试 10.021 秒、进程 10.178 秒，退出 0。四份跟踪输入（runtime_owned_sources、runtime_reviewed_definitions、cleanup_cp_utils_cpu、dsa_cache_layer_split）的门禁前后 SHA 完全一致。完整命令、返回码、输入 SHA 与日志索引见 `artifacts/kv-cpu-20261105/helpers-gate-results.json`，原始输出为同目录 `helpers-l0.log`、`helpers-unittest.log`。上述结果产生于断网前，不代表恢复后新代码已通过；旧失败与探针预期错误的日志保留，不覆盖。

原定最后一段开发记录追加在 SSH 连接阶段超时，退出 255，远端脚本未执行，追加后的检查当时未运行。2026-11-05 16:02 +08:00 恢复后重新读取本记录并独立执行 `ls -l`、`sha256sum`，五份已报告证据均存在，大小、SHA、修改时间与命令原始输出写入 `artifacts/kv-cpu-20261105/evidence-path-verification-20261105T1602.json`。此前群报告的远端相对路径被 Markdown 按本机工作目录解析，所给本机链接无效；后续群报告统一用代码块提供已核验的远端绝对路径。

本次只追加开发记录并重建导览；追加后的 guide build/check、execution check、diff check 与 L0 按实际返回码独立保存至 `artifacts/kv-cpu-20261105/closing-doc-gate-results.json` 和同目录 `closing-*.log`，不复用断网前通过结果。恢复后全仓单测由并行负责人另行复验，本次文档收尾不声称其通过。未验证浏览器渲染、交互和窄屏布局；运行时/GPU/模型验证边界维持前文，未 commit/push。


### 2026-11-05 阶段一 closure 生成与防漂移门禁

新增 tools/build_runtime_closure.py，将 triage 的 257 个文件与当前 decisions 合并为每文件一行的 closure；未登记默认 pending，分类旧状态单列保留。输出保存完整 decision、实现/测试/证据字段及规范化输入摘要。ci/l0_gate.py 使用当前解释器调用 --check；decisions 变化而未重建时退出非零，包括范围外 decision 内容变化。--check 不写文件，禁止输出覆盖输入。新工具与 tests/test_runtime_closure.py 按 H1 添加原创版权和 SPDX。

原 closure 为 307 符号行、72 来源文件，已逐字节保留到 plans/hcu-runtime-target-review-20261105.csv，不将符号数混算为 257 文件进度；历史刷新记录保留原 target_table 并增加保留后路径。旧 decision 的符号证据引用按 docs/migration.md 的说明读取历史表。本轮不改共享 decisions 的状态或来源证据，不据生成快照宣称新的运行时实现或数值等价。

宿主 Python 3.10.19 首轮 build/check 退出 0；257 文件当前为 implemented 58、in_progress 12、pending 172、upstream 4、separate_component 11。聚焦 unittest 8 项通过，测试 0.323 秒；包含临时目录中修改 decision 后 --check/L0 检查失败、重建后恢复、检查不写产物及输入保护。日志为 artifacts/runtime-closure-20261105/focused-results.json 和 focused.log。文档与最终全仓门禁另存本目录 final-gate-results.json；完成后的实际汇总追加于后。

工具不导入运行时，不跑 GPU；完整 attention/KV、模型精度/性能、wheel、网页浏览器渲染和交互均未因本工具验证。不 commit/push。


closure 最终全仓门禁实绩（2026-11-05 16:16 +08:00，宿主 Python 3.10.19）：execution build/check、closure build/check、guide build/check、git diff --check 全部退出 0；L0 656 个 Python、8 个 Skill、0 errors，43.806 秒；全仓 unittest 165 项，152 通过、13 skipped，测试 10.471 秒、进程 10.631 秒，退出 0。七份关键输入（decisions、triage、生成器、回归、L0、两份来源/定义合同）前后 SHA 一致。历史符号表 SHA256 402683cd6128d9b9ca245fe7bd3da109f300b90e18b5b032830f8ac9ff065be2，与保留前原表一致。逐命令记录 final-gate-results.json、final-l0.log、final-unittest.log 位于 artifacts/runtime-closure-20261105/。本段追加后重新 build/check 导览、closure/execution check、diff check 和 L0，独立留存于 doc-close-results.json；不以此前结果代替追加后的检查。


### 2026-11-05 memory_pool 81 项定义与注册链审查

固定官方/DAS memory_pool.py 对比，函数叶子定义为 33 changed + 48 added = 81，不将包含方法的 class 节点重复计入。逐项来源行号/AST摘要、owned候选、目标位置与已审查注册链写入 artifacts/memory-pool-review-20261105/definition-review.json 及 .csv。38 项找到对应 owned 目标及静态接线（Mamba/MLA/DSA 33、MHA builder 替换子类 5），其余 43 项保留继承差异、API缺项或接线待核；10 项完整 AST 匹配。该映射仅审查，不代表执行通过，不改 decisions，也不关闭 memory_pool 整文件。

Mamba constructor、_should_fuse_slot_ops、conv_window_dedup_enabled 三定义与来源完整AST相同；allocation → mamba_pool.register_hooks → HookRegistry AROUND 链已审查，HCU门控下用 FunctionType 重绑 native globals。MHA 仍继承官方 constructor/set_kv_buffer，并由子类 _store_kv_layer 负责 HCU page 布局；DAS显式 FP8 clamp、capture/alt_stream调度、prefix-valid默认分支及metadata API差异保留。extra buffer stride 的来源 stride(0) 与 owned shape乘积差异尚未行为验证。Hybrid root 的23个差异定义未在已审查链确认相应constructor/代理安装；子pool同名方法不能当root接线。DSA _should_allocate_index_layer 来源增加@property但仍要求参数，作为静态签名差异保留，未擅自复制或修复。GLM/DSA、MiniMax和当前Qwen3.5普通MHA的可达性分别保留，不混作容量归因。

2026-11-05 16:29 +08:00 容器源码模式，SGLANG_PLUGINS为空、HIP/ROCR/CUDA_VISIBLE_DEVICES均为-1；只尝试导入真实memory_pool、owned Mamba/MHA。进程8.935秒、退出1：官方fp8_kernel导入时 is_gfx1250_supported 调用 torch.cuda.get_device_properties，报 No CUDA GPUs are available，尚未执行到池构造或Hook。未通过逐层mock将失败改称通过。命令与完整错误为 import-probe-results.json、import-probe.log，脚本 import_probe.py 均位于上述证据目录。

容量差仍为原因未定位：A/B token 3418432/3426496、Mamba槽652/654；缺少未舍入预算、每槽字节和真实运行时构造采样，不视为已对齐，不据AST相同排除构造问题，也不据API缺项解释数值差。未修改生产运行时代码、未跑GPU、未启动服务、未commit/push；本轮文档追加后的guide build/check、closure/execution check、diff check、L0实绩独立保存到同目录 review-doc-gate-results.json，不复用前批结果。


### 2026-11-05 memory_pool 剩余43项静态接线复核

在第一轮81项叶子定义中精确筛选43项，独立保存 artifacts/memory-pool-review-20261105/wiring-review.json 与 wiring-review.csv，不覆盖第一轮证据。逐项记录DAS源码及decorator、官方定义/基类、owned同名候选、调用上下文、guard和触发配置。扫描489个owned Python文件、673个动态写入候选，输入逐文件留SHA；写入前重新核对。首次生成因并发修改flashattention_interface.py被摘要检查拦截，退出1且未写产物；重新采样后全部输入稳定，生成退出0。43项来源AST摘要均与第一轮一致，CSV/JSON定义集合一致。

官方模块中32项缺对应定义，11项保留官方实现差异；已审查入口、Mamba/MLA/DSA注册与MHA builder未见这43项对应覆盖。此为静态覆盖清单，不能计为43个实证缺陷。23项属于Hybrid root：builder只替换full-attention child，child的LayerSplit方法不自动变成root代理。prefill与dsa_utils部分调用用getattr默认值回退，可能跳过分片/compact；GLM backend的PAGED位置转换、HCU/KPool写入与tail调用则有直接API调用，需该backend与实际Hybrid root组合才触发，尚未执行验证。普通非GLM get_kv_layer_ids分支仍与DAS相同。

MHA继承官方setter而覆盖_store_kv_layer，已有HCU页布局接线；DAS clamp、非HCU-FA的NHD scaled-FP8 writer和prefix-valid默认分支分别保留差异，不混作当前配方归因。owned prepare_hicache_staging虽直接读取get_device_pool_infos，但全插件仅找到定义；cache_retention只接build_kv_cache，官方prepare入口继续使用旧pool协议，因此尚不能据缺provider判定当前启动必失败。MXFP8、MLA、MiniMax与当前普通MHA配置分别登记。DSA来源@property仍带local_layer_idx参数，官方保持可调用method、owned donor仍传参；只记录来源签名差异，不盲复制。

未改生产运行时代码、decisions或已有证据，不晋升validated/verified，不关闭memory_pool整文件或104条范围。禁GPU导入阻塞沿用前批失败记录，本轮不重试；实际Hook、CPU构造、GPU/模型数值与性能、CP/PD多进程均未验证。652/654槽和8064token差仍原因未定位，等待运行时dump。文档门禁按实际命令及返回码独立留存同目录 wiring-doc-gate-results.json 与 wiring-*.log；本轮只新增证据和文档，不重跑全仓单测，不以16:16的165项/13skip代替本批验证。

## 2026-11-05 A 侧 FA wrapper 对齐与单卡冒烟

按“以 DAS 为基准”的口径对齐插件 `flashattention_interface`：decode 分支改为与 fork `L2577` 相同的 vendor `vllm_flash_attn_with_kvcache`（11 个参数：q/k_cache/v_cache/block_table/cache_seqlens/softmax_scale/causal/window_size/softcap/return_softmax_lse/num_splits，不传 layout/descale/kv_cache_dtype）；extend 分支保留 `vllm_flash_attn_varlen_func`，`fa_version=2`（与 fork 硬编码一致），并透传 `q_descale/k_descale/v_descale/softcap/s_aux/seqused_k/block_table`。`layout` 与 descale 在 fork wrapper 中只在 triton 分支转发，非 triton 的 vendor 调用不含它们，因此 A 不传与 B 一致。

单卡冒烟（卡 1，`Qwen3-0.6B`，`--tp-size 1 --page-size 64 --mem-fraction-static 0.08 --attention-backend fa3 --disable-cuda-graph`，rust-1.92 env 且 `PATH` 追加 `/opt/dtk/bin`）：17:25:02 `The server is fired up and ready to roll!`，`POST /generate` 返回 200；随后停止，端口 30091 释放。extend（vllm varlen）与 decode（vllm with_kvcache）都在真实请求中执行，无 TypeError。对照：默认 page size 会以 `RuntimeError: Paged KV cache block size must be divisible by 64 at gfx936 platform` 退出，该约束已写入 [安装文档](installation.md#41-gfx936-上的-page-size-约束)。

冒烟日志中的 `Failed to apply hooks to sglang.srt.mem_cache.storage.tensorcast_store.tensorcast_store._validate_storage_config` 已定位为容器缺可选依赖 `tensorcast`（`import tensorcast` → `ModuleNotFoundError`），HookRegistry 将导入失败表现为父包缺属性；官方 0.5.22 存在该 package，目标串本身正确，由 gpt61 按“缺依赖跳过可选 Hook”处理。

未验证：27B 模型下 r01/r04 的重跑与 dump 对拍（卡 0 仍被他方冻结任务占用）；`_trim_padded_q_for_batch_api`/`_restore_padded_q_rows`（SP padding 裁剪，本配方 no-op）未迁入；量化 static/TENSOR 与 `w8a8_strategy` 2/3/4 路径未验证。未 commit/push。

### 2026-11-05 SWA 默认属性、PD 接线与 Tensorcast 可选依赖

本批修复三处接线，并完成两个 CPU-first 文件的处置登记。所有改动只影响 HCU 门控路径或缺失可选依赖时的注册行为。

`hcu_sglang/mem_cache/swa.py` 在 HCU 门控内为 `BaseSWAKVPool` 设置 `request_window = None` 类属性默认值，不替换类对象、方法或抽象方法集合，已有值不覆盖。该默认值对应 DAS 相对固定官方文件唯一的差异：DAS 只增加这个可选类属性，没有可调用定义变化。五个容器内 CPU 用例覆盖既有实例获得属性、类与方法身份不变、非 HCU 基线不变、已有适配值不被覆盖、子类与实例同名属性保持私有、CUDA 未初始化。

`hcu_sglang/disagg/prefill.py` 与 `decode.py` 的 `configure_v4_transfer` 改从 owned `hcu_sglang.mem_cache.cp_cache_layer_split.transfer` 导入，和同段 `DeepSeekV4TokenToKVPool` 的 owned 导入一致。此前两处仍指向 Source 命名空间，属于插件内消费者未用 owned 实现的真实接线缺陷；两文件各自的 33/27 个未覆盖定义仍未完成，处置保持 pending。

`hcu_sglang/mem_cache/cpu_cache.py` 的 Tensorcast 可选钩子在 `find_spec("tensorcast")` 为 `None` 时跳过注册，目标串保持 `sglang.srt.mem_cache.storage.tensorcast_store.tensorcast_store._validate_storage_config` 不变。原因已在容器内实测：官方树有该模块，`import` 报 `ModuleNotFoundError: No module named 'tensorcast'`，HookRegistry 随后把它表现为父包缺少属性。只跳过缺依赖，不吞其它探测异常；三项 CPU 回归覆盖缺依赖不注册、依赖可用时仍注册同一公开目标、安装损坏时抛错。

`unified_cache/components/mamba.py` 完成整文件差异审查并登记 implemented：5 个 changed + 2 个 added 叶子定义，六个 DAS 定义逐字抽取并经公开 AROUND 目标接线，`refresh_lru` 的 match 到 if/elif 改写经七组官方/DAS 显式 namespace 夹具逐项相同。triage 记 9 个 uncovered 是含模块级语句的计数，顶层函数与类方法审计为 7，未按 9 凑数。`cpu_cache_cpu.py` 另补两项包装回归：非 HCU 回退保留当前有效原函数、辅助方法在原构造器前安装且重复注册不改变身份。

同一轮静态审查登记五项待迁入缺口：`hicache_key_scheme.py`（fork-only 8 个新增定义，无 owned 副本）、`linker_fault_injection.py`（fork-only 4 个定义，测试用途）、`hybrid_cache/linker_pool_assembler.py`（2 changed + 4 added，V4.1 与 Mamba/SWA direct-linker 组构造缺失）、`storage/mooncake_store/mooncake_store.py`（6 changed + 2 added，含 `layout_hcu` 页断言）、`unified_cache/unified_tree_core_interface.py`（两个抽象方法增加可选 `component_type` 参数，owned window 实现已带同名默认值，未复制 ABC 声明）。七项完整差异与逐符号证据在 `artifacts/kv-cpu-20261105/cpu-followup-review.json`。

验证边界：`tests/runtime/swa_defaults_cpu.py` 5 项、`tests/runtime/cpu_cache_cpu.py` 16 项在容器源码模式下通过，GPU 可见开关均为 -1；`tests/test_pd_transfer_namespace.py` 1 项提供静态导入合同。没有执行真实 Hook apply（Tensorcast 依赖未安装）、V4.1 RequestWindow 构造与 encoder replay、unified_cache 控制器、storage 后端、PD 多进程、GPU、模型数值与性能；完整 `components.base` 导入仍被 fp8_kernel 的设备探测阻塞。本批不 commit、不 push。

### 2026-11-05 mooncake_store 迁入与容量差归档

`storage/mooncake_store/mooncake_store.py` 的 8 个变更/新增叶子中，7 个已逐字抽取到 [cpu_cache_methods](../hcu_sglang/mem_cache/cpu_cache_methods.py) 并经 [cpu_cache](../hcu_sglang/mem_cache/cpu_cache.py) 的公开 AROUND 目标接线：两个 client-HTTP 辅助（按物理调度进程 rank 取端口、叠加 dp 偏移）、`MooncakeStoreConfig.from_file` 与 `load_from_extra_config`（缺省 `protocol` 回退 `MOONCAKE_PROTOCOL.get()` 而非其 default）、`MooncakeBaseStore.register_buffer`（tuple/list 逐项注册）、`MooncakeStore.__init__`、`_get_hybrid_page_component_keys`（`DevicePoolEntry` 一页一对象分支）。

`MooncakeStore.register_mem_pool_host` 未迁入：DAS 相对官方只多一条接受 `layout_hcu` 的 assert，但该方法体有两处 `super()`，当前 FunctionType 抽取无法重绑。`layout_hcu` 经 `hcu_host_pool.py` 可达，因此这是真缺口，只是当前配方不启用存储后端、短期不命中。该缺口按具名叶子记录，不按文件整体记完成。

`mem_cache/hicache_key_scheme.py` 处置为 excluded，依据是上游自身没有启用：DAS 全树对该模块 import 数为 0（仅模块自身命中）、DAS `server_args` 未声明 `--hicache-storage-key-scheme`、模块外没有任何消费路径。保留原行不删；reason 写明「DAS 侧无消费者，插件侧不迁；若上游后续接线需重新评估」。

同批核对 A/B 容量差的归账：dump 轮 token 差 8064 × 16383.6 B/token = 0.123 GiB，Mamba 差 2 槽 = 0.140 GiB，合计 0.263 GiB；输入端差 0.29 GiB（加载前 0.14 + 权重多占 0.15），token 比例 0.2353% 与加载后可用显存比例 0.2402% 一致。同一轮 TP1 上 A/B 四个数完全相同（135.93 / 120.85 / 15.08），A 两个 rank 自洽；TP0 相对自身 TP1 的间隙在四轮里从 −0.14 变到 −1.98 GiB。静态扫描插件 500+ 文件、13 处 rank 门控 GPU 分配，加载路径上无按 rank0 分配的代码。因此该容量差按“环境噪声、未定位”归档，不作为尾延迟归因，证据在 `artifacts/kv-cpu-20261105/ab-capacity-accounting.json`。

验证边界：抽取契约 3 项、容器 CPU 缓存回归 20 项通过（含新增 4 项 mooncake 行为用例），GPU 可见开关均为 -1。未验证：真实 mooncake wheel 与 store、HiCache 存储流量、`layout_hcu` 注册、GPU/模型数值与性能；容量差与尾延迟的因果关系未验证。本批未 commit、未 push。

### 2026-11-05 models 纳入清单与 Qwen3.5 空钩子清除

此前阶段一清单只覆盖 layers、mem_cache、disaggregation、distributed、kernels 五类共 257 个文件，`srt/models` 一行没有；而 DAS 的 `srt/models` 相对固定官方有 113 个文件存在定义级差异。把 models 排除在等价声明之外等于宣告断言不完整，因此本批按当前目标配置（Qwen3.5 / TP2 / PP1 / attn_dp_size=1）的运行时可达性纳入全部 113 个文件。

可达性判定用运行时路径而不是静态 import 闭包：加载的模型类只有 `Qwen3_5ForConditionalGeneration`，因此运行路径上仅 `qwen3_5.py` 一个文件；其余 112 个文件属于其它模型，在当前目标配置下不执行。两者都按 `not_applicable` 记入 triage 并附具体理由，而不是逐个声称已迁移。

`qwen3_5.py` 的三处差异在本配置下判定为 no-op：`Qwen3_5GatedDeltaNet.forward` 的 `forward_mode`→`logical_forward_mode` 只在 DP relabel 时不同（`attn_dp_size=1` 两值相同）；`refreshes_rope_cos_sin` 在 DAS 全树没有读取方，仅 `qwen3_5.py` 与 `interns2_mobius.py` 两处赋值；`_refreshes_rope_cos_sin` 只被那处赋值调用。未验证 DP relabel 与 PP>1 的 stage 行为。

同时清除插件侧的空钩子：`hcu_sglang/models/qwen/qwen3_5.py` 的 AROUND 直接 `return original(...)`，四个 import 均未使用，DAS 的 qwen3_5 也没有接 fused RMSNorm+RoPE。已从 [插件入口](../hcu_sglang/__init__.py) 移除该模块的导入与 `register()`，并从目标合同删除该字符串，新增 [回归](../tests/test_qwen3_5_hook_removed.py) 断言入口不再引用该模块、全插件没有模块注册该目标、合同不再声明它。源文件本体尚未删除，等用户确认后再删，避免违反“删文件先问用户”。

清单分母变化：triage 257 → 370，closure 同步为 370，当前分布 implemented 73 / in_progress 23 / pending 155 / separate_component 114 / upstream 5。其中 in_progress 从 14 增至 23、upstream 从 4 增至 5，是因为 10 个 models 文件原本已有 decision 但未被旧清单计数，不是本批新增实现。

验证边界：本批只做静态差异、可达性判定与注册清理；没有运行 Qwen3.5 逐层 dump、DP relabel、PP>1、GPU、模型数值或性能验证。113 个文件的 not_applicable 是配置范围判定，不是等价性证明。未 commit、未 push。

### 2026-11-05 配置范围外行的措辞约束

112 个 models 文件按配置范围判为不可达，全部以 `not_applicable` 记入清单，但这类行最容易在后续阅读中被误当成“已处置完成”。为此对这 112 条统一写入 `review_reason: 配置范围外，非等价证明`，并把同一措辞放在 `rationale` 开头；`qwen3_5.py` 作为配置内可达文件使用单独措辞，不带这句，避免被统计进来。

closure 的 `rationale` 与 `decision_json` 两列都携带该字段，因此可以按措辞精确统计。新增回归断言 decisions 中恰好 112 条 review_reason 等于该措辞、路径都在 `srt/models/` 下且排除 `qwen3_5.py`，并断言 closure 的 rationale 列同样数出 112 条且 group 全为 models。这条约束写入测试后，任何人把配置外行改成“已完成”或改动措辞都会使单测失败。

验证边界：措辞与统计是台账约束，不构成任何等价性证明；这 112 个文件的实际行为仍按其所属模型进入目标配置时重新评估。未 commit、未 push。

### 2026-11-05 判据B：噪声基线容差等价

layer 0 在 gfx936/BF16 KV 环境下首层最大绝对差 1.562e-2，至 layer 63 相对差 88.7%。**该 1.562e-2 未做 ulp 归一化**：在 |x|≈1 处约合 4 ulp；"端点比值约 16%/层"是由 layer 0 与 layer 63 反推的比值（1.562e-2×1.16^63≈181），**没有中间层实测斜率，不能当作观测结论**。跨 kernel 构建的栈上把“逐位相同”作为验收条件不可维护，但也不能凭主观阈值判“这只是舍入”。本批把验收口径改为**用同侧重跑噪声做基线**：

1. B 侧（原生 DAS）在同环境、同 prompt 集、同 greedy 参数下独立启动两次，得到 B1/B2，逐条比较 input logprobs 的 max|Δ|、p99|Δ|、p50|Δ|、超差位置数与最差位置，并记录文本是否逐字符一致；
2. 用同一组指标比较 A-vs-B；
3. A-vs-B 的 max|Δ| 与 p99|Δ| 均不超过 B-vs-B 对应值 → 判数值等价，位置级超差记“数值放大”；任一指标显著大于 B-vs-B → 仍有真问题。

“显著”的操作化倍数暂定 2 倍，需 Chief 批准后才写进结论；未批准前只报原始指标。**若 B-vs-B 基线为零（逐位相同），则 A-vs-B 的任何差异都不能归因于噪声，判据B不成立**，必须回到算子定位（GEMM 后端、`layer_boundary` 融合）。文本级分叉（r02/r08）不因此自动豁免，需给出分歧 token 处 top1/top2 logit 间距，证明扰动足以翻转近 tie。

配套实验（host-c 上做，一轮只改一个变量，命中条件只有 `max_abs == 0`）：① 把 `bf16_gemm_backend`/`fp8_gemm_runner_backend` 固定为与 B 相同实现；② 若①不为 0，只停 `layer_boundary` 钩子、其它全留。gfx936/host-d 的观测不得外推到 host-c。

**后续实测（2026-11-06）：判据B 已作废。** B-vs-B 两轮（host-d、同 prompt、同 greedy、各重启一次）逐位相同——27/27 张量键一致、五层 max_abs 全 0.000e+00、64 层哈希全等、embed 相同。同侧噪声基线为零，故 A-vs-B 的差异不能归因噪声；数值结论只剩两种：找到算子并对齐，或如实记为“数值不等价、源头未定位”。判据定义、作废依据与未验证项见 `artifacts/kv-cpu-20261105/criterion-b-noise-baseline.json`。未 commit、未 push。

### 2026-11-05 closure 分母并集与缺记录门禁

代码审核家用交集/差集量出台账口径问题：closure 的 370 行里，149 行在 decisions 中没有处置记录却被默认记成 pending（占四成）；另有 144 个 decision 键不在分母内。因此“370 个文件全部有处置状态”此前无法验证。

本批按 Chief 的批准改了 [closure 生成器](../tools/build_runtime_closure.py)：分母改为 `triage ∪ decisions`（787 条补入后自动并入同一并集），仅存在于 decision 的路径以 `decisions_only` 分组进入；triage 有行但无 decision 时 execution_status 记 `missing_decision`，**构建与 `--check` 均以非零退出**，不再默认填 pending。[L0](../ci/l0_gate.py) 除 closure 检查外，另起一项直接统计 `missing_decision` 条数并作为门禁失败项。

整改前基线（本次实测）：分母 514 条 = triage 370 ∪ decisions 365（交集 221）；`missing_decision` **149** 条；分布 implemented 154 / in_progress 61 / pending 6 / separate_component 114 / upstream 30。注意其中的 implemented 154 与旧口径 closure 的 74 是不同分母，不可互相印证。

因此 L0 当前按设计**为失败状态**，失败项为「149 条缺处置记录」。这不是回归，而是把此前被默认值掩盖的缺口暴露出来：阶段一在补齐这 149 条处置之前不应判完成。回归同步更新：新增并集分母、`missing_decision` 不再默认 pending、L0 计数的断言。

未验证：149 条处置本身尚未补写；787 条扩围未并入；并集分母下各分组的完成度未重算。未 commit、未 push。

### 2026-11-06 hybrid_pool_assembler 13 定义迁入

`hybrid_cache/hybrid_pool_assembler.py`（2753 行）是当前唯一被判定“启动路径可达且无覆盖”的大件：目标模型为混合 GDN/FA，启动日志 `UnifiedRadixCache hybrid_ssm=True`，该构造路径调用 `attach_hybrid_pool_to_unified_cache`。DAS 相对官方有 9 个 changed + 4 个 added 定义。

本批按“只抽 13 个定义、其余 helper 走官方”的方案迁入 [cpu_cache_methods](../hcu_sglang/mem_cache/cpu_cache_methods.py)：`_MambaStrategy.build`、`_MambaSwaStrategy.build`、`_MambaSwaStrategy.build_direct_linker_pool_group`、`_build_mha_mla_host_pool`、`build_full_draft_pools`、`build_hybrid_mamba_stack`、`build_hybrid_mamba_swa_stack`、`build_hybrid_swa_group`、`build_kv_host_pool`、`build_mamba_host_pool`、`_mha_host_inputs`、`attach_hybrid_dsa_pool_to_hiradix_cache`、`attach_hybrid_minimax_sparse_pool_to_hiradix_cache`。9 个 changed 走公开 AROUND 目标，4 个 added 作为 helper 安装。

**闭包断言由脚本证明**（[checker](../tools/check_hybrid_pool_closure.py)）：13 个定义共引用 16 个模块级 helper/类（`build_pool_entry`、`_split_hicache_size`、`_get_allocator_type`、`_build_pool_entries`、`_swa_allocation_callbacks`、`_uses_unified_page_envelope_host`、`_swa_layer_mappings`、`_mtp_swa_device_pools`、`_mtp_swa_sidecar_specs`、`_stage_local_layer_mapping`、`_evict_mamba_for_device_alloc`、`_evict_swa_for_device_alloc`、`build_kv_only_stack`、`build_host_pool_group`、`build_minimax_sparse_hicache_stack`、`StackBuildResult`），逐个断言官方与 DAS **AST 相同**（all_equal=true），证据 `artifacts/kv-cpu-20261105/hybrid-pool-closure.json`。因此残留调用走官方实现行为等价，不会出现“DAS 函数体 + 官方 helper”的混搭。

**负例测试**证明该断言能拦住混搭：篡改官方 `_get_allocator_type` 后 checker 报 `all_equal=false` 并指出该 helper；删除官方 `build_pool_entry` 后同样报错。抽取契约同时按 SHA 逐定义校验，可逆变换回源字节。

合规：`hybrid_pool_assembler.py` 在 DAS 与官方都无许可证头，因此 donor 与 glue 不补造 upstream 头、不加来源/迁移注释；来源与定义映射只写在 `cpu_cache_sources.json`。`cpu_cache_methods.py` 已在 `runtime_owned_sources.json` 的 `extracted_files` 中登记（10 个来源，含本文件，target SHA 固定）。

边界：本批只做静态与 CPU/契约验证。真实混合池装配、`attach_hybrid_pool_to_unified_cache` 的实际调用、GPU 与模型数值均未验证，因此记 `implemented`，**不记 verified**。未 commit、未 push。

### 2026-11-06 hybrid_pool_assembler 迁移尝试与回滚

按“只抽 13 个定义、其余 helper 走官方”的方案完成抽取后，接线前做依赖核查时发现一个会直接导致 A 启动崩溃的依赖：抽取的函数 `build_mamba_host_pool`、`build_hybrid_mamba_stack`、`build_hybrid_mamba_swa_stack` 都调用 `buffer_info.validate(...)`，而官方 `DevicePoolInfo.buffer_info` 的类型是 `MambaStateBufferInfo`，**没有** `validate` 方法；`MHABufferInfo`/`MLABufferInfo` 这两个类本身是 DAS 新增，官方模块里根本不存在。

可达链是实打实的：`attach_hybrid_pool_to_unified_cache` → `_select_strategy(...).build` → `_MambaStrategy.build` → `build_hybrid_mamba_stack` → `build_mamba_host_pool` → `buffer_info.validate()`。也就是说，哪怕 helper 闭包全部 AST 相同，**类型层面的 API 差异仍会炸**。

处理：把 `hybrid_pool_assembler.py` 的 13 个定义抽取与 9 个 AROUND 接线、以及 `device_pool_info.py` 的 2 个 validate 一并回滚，仓库回到无接线状态；`tools/check_hybrid_pool_closure.py` 与 `tests/test_hybrid_pool_closure.py`（16/16 helper AST 相等 + 两条负例）保留，作为后续迁移的有效证据。两文件状态回到 pending，并写明前置条件：先迁 `MHABufferInfo`/`MLABufferInfo` 类、加宽 `DevicePoolInfo`，再配套 `memory_pool.get_device_pool_infos`，然后才允许重做装配器接线。

教训（写给后来者）：**闭包断言只覆盖“函数级”等价，覆盖不了“被调用类型上的方法是否存在”**。以后做抽取式迁移，除 helper 闭包外还要断言“被调用对象的方法在官方类型上存在”，否则代码在静态层面全绿、运行时才炸。

未验证：回滚后本轮未启动服务；真实混合池装配路径仍未在 GPU 上验证。未 commit、未 push。
### 2026-11-06 注册目标可解析性检查、mooncake 注入式接线与运行时集合重判缺口

运行时对账把「静态扫描已足够」推翻（静态 421 / 运行时 632 / static_only 74 / runtime_only 285），本轮按 R10 补齐三件事。

**一、扫描器的未判定桶从计数变成可追溯**

`tools/scan_hook_targets.py` 原来只输出 `unresolved: 45`，没有明细，无法复查。现在每条未判定记录 `{file, line, expr}`，45 条全部落盘，分布最多的是 `models/deepseek/hook_utils.py`(8) 与 `disagg/transport_mooncake.py`(4)。同时新增 `--check-resolvable`：按固定官方树（`../input-code/sglang/python`）静态解析每个注册目标能否在目标模块上 resolve，`unresolvable` 非空即非零退出。解析覆盖模块级绑定、类体成员、以及跨模块导入的基类（`from X import Y` 递归）；解析不到的基类进独立桶 `missing_but_opaque_base`，不并入任何既有分类。

先在 `tests/test_hook_target_resolvability.py` 立两道自测关卡再出数：合成树上「已知存在必须解析到」（含 `if` 块内函数、跨模块继承方法）、「已知不存在必须报缺失」，外加对真实官方树回归两条（`fp8_kernel.scaled_fp8_quant` 必须解析到、`cp.utils.enable_cp_v2` 必须报缺失），5 项通过后才允许跑全量。

三桶结果（421 个目标，实跑退出码 1）：

```text
resolvable 360 / unresolvable 21 / undetermined 45（targets 426 / unresolved 37；其中 9 条非 Hook 的 .register 已单列，5 个 l2norm 目标已并入，1 条 write_mtp_seed 属「插件先安装再注册」）
unresolvable: missing_module_attribute 21 + missing_class_attribute 1
```

22 条不可解析按 owner 分布：`dsa_utils.py` 11、`cp_runtime.py` 9、`index_topk_share.py` 1（`write_mtp_seed`）、`distributed_backend.py` 1（`GroupCoordinator._init_attn_cp_overlap_group`）。

**返工记录（写给自己和后来者）**：这份数字出过两次错。第一次把 `scaled_fp8_quant` 判成缺失——解析器只扫模块顶层语句，漏掉 `if` 块里的模块级定义，属于假阳性；第二次把 190 条因基类在别的模块而落进未判定桶，是收得太窄。两次都是「工具给自己一个看起来正常的结论」，所以现在改成先跑自测关卡再出数。这些是 DAS 独有的模块级或类成员名字，却按 AROUND 目标注册到官方模块上，与 mooncake 那次同类。**这不是已观测到的 apply 失败**：运行时对账只报了 2 条 mooncake 的 AttributeError，因为这 23 条所在模块在 dump 时未被导入；按「注册目标必须能在目标模块 resolve」的判据，它们属于潜在静默不生效，构建期就该拦住。

**二、mooncake 两处从 AROUND 改为注入式接线**

`_get_mooncake_client_http_port` / `_get_mooncake_client_http_setup_kwargs` 是 DAS 在官方 0.5.22 之外新增的**模块级**函数，官方模块没有这两个属性；原接线把它们当 AROUND 目标注册，注册成功、apply 时 `AttributeError`。现改为 `_MODULE_HELPERS` 注入：命中该模块的钩子在构造绑定命名空间时用 `setdefault` 注入这两个函数（已存在则不覆盖），owned `MooncakeStore.__init__` 通过同一命名空间解析到它们；同时禁止 `class_name` 为空的组注册 `parent.__init__`。

回归：`tests/runtime/cpu_cache_cpu.py` 新增 2 项——注入后两个名字可用且嵌套调用可解析，以及注册表里不再出现这两个模块级目标、但仍有 `MooncakeStore.__init__`。全套 22 项通过。

**三、用运行时集合重判剩余缺口（定义级）**

新增 `tools/audit_gap_reachability.py`：对每个缺口文件用官方树与 DAS 树做定义级 AST 比较得到变更定义清单，再逐个与运行时注册目标集合精确匹配（`module.Name` 或 `module.Class.method`，含子属性前缀）；同时对 DAS 树做导入普查（解析失败、DAS 树不足 1000 文件均直接报错，不静默当空）。

对 23 个仍在 pending/in_progress 的缺口文件（旧 36 条减去 13 条已归档）：

```text
23 个文件 / 92 个变更定义 / 87 个定义在运行时集合中没有对应注册目标
5 个定义已被运行时覆盖：PagedTokenToKVPoolAllocator.__init__/alloc_extend/alloc_decode/free
                       + kv_cache_builder.build_kv_cache
2 个文件在 DAS 树内无静态导入方：custom_all_reduce_v2、triton_symm_mem_ag
  （记为「无静态导入方」，不等于死代码——动态导入未排除）
21 个文件存在「有导入方但定义未覆盖」
同名定义出现在其它模块的情况：0 条（排除「换个模块注册也算覆盖」）
```

另有 `tools/build_runtime_gaps.py`：按 owned 全量/抽取来源、公开 Hook 目标两路覆盖来源给 `changed`/`fork_only` 文件分桶，无法判定时单列并非零退出。全仓口径实跑为 covered_owned 84 / covered_hook 148 / 无覆盖 1193 / 未判定 37，与本批 23 条是两个分母，不可混用。

**验证边界**：本轮工具与接线只做静态与容器内 CPU 验证（GPU 可见开关均为 -1）；真实 Hook apply 只来自 kimi 在 GPU 上的那次 dump（648 注册 / 630 applied），本轮未重跑；23 条潜在不可解析目标未做运行时确认；`static_only 74` 的逐条理由尚未写。未 commit、未 push。
### 2026-11-06 fla l2norm 整文件迁入、两机可用性实测与扫描器伪命中清理

**一、`sglang/kernels/ops/attention/fla/l2norm.py` 整文件迁入**

DAS 在该文件里给 `l2norm_fwd` 加了 vendor 快车道：`from sgl_kernel import l2norm` 成功，或 `torch.ops.sgl_kernel.l2norm` 存在，且输入是 CUDA fp16/bf16/fp32 时，改用该算子，否则回落到原有的两个 Triton kernel。固定官方 0.5.22 只有 Triton 实现，插件此前没有这个文件，因此 A 一直走 Triton、B 走 vendor 算子，而两侧调用点相同（`gdn_backend` 三处 `use_qk_l2norm_in_kernel=True` → `chunk.py`/`kda.py` 调用 `l2norm_fwd`）。

迁移方式是逐字节复制到 [l2norm_source](../hcu_sglang/layers/attention/fla/l2norm_source.py)（`sha256 c8142677d81757f23de083f6952a3d81d7f1bba159f2440f3b0645655059f1d1`，与源文件相同），导入语句无需改写，`try/except` 回落逻辑原样保留。[l2norm](../hcu_sglang/layers/attention/fla/l2norm.py) 注册五个 REPLACE 目标：`l2norm.l2norm_fwd`、`l2norm.l2norm`、`l2norm.l2_norm`、`chunk.l2norm_fwd`、`kda.l2norm_fwd`。后两个是调用方模块里的已绑定名字——`chunk.py` 在模块导入时 `from ...l2norm import l2norm_fwd`，只替换定义模块的属性不会改变它的本地引用，因此必须同时替换调用方属性；钩子 apply 时 `pkgutil.resolve_name` 会先导入 `chunk`，`chunk.l2norm_fwd` 按目标名排序先于定义模块，替换结果对后续调用生效。

注册写成五条字面量调用而不是遍历 `_HOOKS`：循环里的目标对静态扫描器是不可求值表达式，会被记进未判定桶——那正是本轮在治的盲区。

五个目标先用 `scan_hook_targets.py --check-resolvable` 对固定官方树逐个验证可解析（5/5 resolvable），再登记 `runtime_owned_sources.json`（`reverse_replacements` 为空，反向重建等于源字节）与 `hcu_source_alignment_targets.json`。`plans/sglang-das-decisions.json` 该文件由 pending 改 in_progress，closure 重建后 in_progress 66→67、pending 646→645、missing_decision 0、`--check` rc 0。

**二、host-c 与 host-d 两台机器的 `sgl_kernel.l2norm` 可用性（实测，互相矛盾的说法已裁定）**

```text
host-c（容器 <plugin-container>，镜像 562c59c8…，torch 2.11.0，sgl_kernel 0.4.6.post1）
  直接 hasattr(torch.ops.sgl_kernel, "l2norm")          → False（新进程、未导入 sgl_kernel 时）
  from sgl_kernel import l2norm                          → ImportError: cannot import name 'l2norm'
  执行 DAS 原始 try/except 之后                          → _has_l2norm_cuda = True，算子 sgl_kernel.l2norm
host-d（容器 sglang-agent，同版本 sgl_kernel）
  同样路径                                                → _has_l2norm_cuda = True，算子 sgl_kernel.l2norm
```

结论：**两台机器上 vendor 快车道都可用**。host-c 上出现「不可用」的读法来自检查顺序——`from sgl_kernel import l2norm` 虽然抛 ImportError，但这次失败导入已经把 sgl_kernel 的算子库加载进来并注册了 `torch.ops.sgl_kernel.l2norm`，所以 DAS 的 `except` 分支随后 `hasattr` 得到 True。新进程里先直接 `hasattr`、或先查 `torch.ops.sgl_kernel`，才会得到 False/ModuleNotFoundError。因此「这条 1 ulp 分歧是 host-d 特有、host-c 上两侧都回落 Triton」不能用该现象支撑，仍须在 host-c 上跑 A/B 的 layer 0 对比。

**三、扫描器伪命中按接收者剔除**

`sglang` 树里任何对象的 `.register(...)` 原来都被当成 HookRegistry 注册。现按接收者判定：只接受 `HookRegistry`、`*.HookRegistry`、以及从 `*hook_registry` 导入的别名；其余单列 `non_hook_register` 桶（不并入目标、不并入未判定）。实测 9 条：`poller.register`（disagg/transport_mooncake.py 两行各两次）、`atexit.register`（cpu_cache_methods.py、window_cache_init.py）、`self.kv_event_lora_names.register`、`AttentionBackendRegistry.register`、`registry.register`。未判定桶因此从 45 降到 37，目标 421→426（含新增的 5 个 l2norm 目标），`resolvable 360 / unresolvable 22 / undetermined 44`。

**四、运行时 dump 增加 owner 与 apply 失败明细**

`tools/dump_runtime_hook_targets.py` 现在记录每个目标的 `{module, name, file}`（取自钩子对象的 `__module__`），并在 `--apply` 时逐个目标捕获 `_apply_target` 的异常到 `apply_failures`，不再只依赖日志里的 `Failed to apply hooks`。这两项正是把 37 条未判定与 285 条 `runtime_only` join 起来、以及判断 mooncake 是否闭合所缺的字段。**该工具需要在真实 GPU 进程里跑，本轮未执行**。

验证边界：本批完成静态、CPU 行为与合同验证（`tests/test_l2norm_migration.py` 5 项、`tests/test_hook_target_owner.py` 2 项；全仓 186 项通过 / 13 skip；L0 passed，671 Python / 8 Skill / 0 errors）。**未验证**：真实 vendor 算子执行、Hook apply 后 A 侧 op 集合是否出现 `sgl_kernel.l2norm`、layer 0 及后续层 `max_abs` 是否归零、性能影响、`chunk.py` 已绑定引用的实际替换效果。A 侧基线指纹 `7919f29e` 在迁移生效后必然失效，需按新代码重取两次自洽基线。未 commit、未 push。

**五、`static_only 74` 逐条归因到具体门控**

新增 `tools/explain_static_only.py`：对每条只出现于静态扫描的目标，定位它在插件里的注册语句（AST，含 for 循环字面量展开、f-string 与常量拼接求值），再向上收集外层条件链（`if` 条件、循环迭代式、所在函数），输出 `{target, line, guards}`。74 条全部定位到注册点，退出码 0（无“无注册点”“owner 未知”）。证据 `artifacts/kv-cpu-20261105/static-only-guards-20261106.json`。

按机制归类（合计 74）：

```text
56  能力门控：官方没有该 DAS-only 符号 → 注册被跳过，改为 setattr 直接安装实现
      dsa_utils.py 11        if hasattr(U, name)              U = sglang.srt.layers.attention.dsa.utils
      cp_runtime.py 9        if hasattr(C, name)              C = sglang.srt.layers.cp.utils
      transport_common.py 7  if hasattr(N.CommonKVManager, '<name>')
      transport_mooncake.py 29  if hasattr(N.MooncakeKVManager, '<name>')
    与 `--check-resolvable` 的 22 条不可解析同源：官方树没有这些属性，hasattr 为假，所以既不注册也不报错。
 1  显式按名字排除：distributed_backend.py 的循环里 `name != '_init_attn_cp_overlap_group'`
16  注册函数没有调用点
      layers/dp_attention.py 10   ← 聚合函数 `hcu_sglang.layers.register_hooks()` 无任何调用者
      current_v4/backend.py 5、current_v4/compressor.py 1
                                  ← 二者的 `register_hooks` 也无调用点；同包的
                                    `hcu_backend/integration.py` 用 `_FORMAL` 表对
                                    `DeepseekV4AttnBackend` 等做 class REPLACE，功能上可能已取代，
                                    但“已取代”需要 DeepSeek V4 负责人确认，本轮不据此下结论
 1  空钩子已移除：models/qwen/qwen3_5.py 的 `register` 已从插件入口删除（文件本体待删）
```

两条需要决策的发现（本轮只报告，未改行为）：

1. `hcu_sglang/layers/__init__.py::register_hooks()` 没有任何调用者，入口是逐个 import 子模块再调用各自 `register`。后果是 `dp_attention` 的 10 个 hook 在任何配置下都不会生效——运行时集合里 `dp_attention` 目标数为 0，与此一致。当前目标配置 `attn_dp_size=1` 不依赖它，所以不影响现有结论；但 DP attention 一旦启用，这批 hook 是静默不生效。
2. `current_v4/backend.py` 与 `current_v4/compressor.py` 的 `register_hooks` 同样没有调用点。它们注册的是 `DeepseekV4AttnBackend.__init__/_forward_attention/_forward_prefill_sparse/enter_late_layer_tail/init_forward_metadata` 与 `_low_ratio_compress_fused`，而同包 `hcu_backend/integration.py` 已用 class REPLACE 接管该类。两种解释（旧路径被取代 / V4 缺 6 个 hook）在静态层面无法区分，需要模型负责人按 V4 用例确认。

**验证边界**：归因是静态与集合差集推出来的，`dp_attention` 与 `current_v4` 两组“无调用点”在运行时集合中确为 0（`runtime_targets.json` 查询），但没有跑 DP attention 或 DeepSeek V4 用例来验证功能影响；`hasattr` 型 56 条的“官方无该符号”与本轮 `--check-resolvable` 的 22 条不可解析互相独立地指向同一批名字。未 commit、未 push。

**六、V4 六个 hook 的取代判定与 DP attention 缺陷登记**

按「静态能判的不留给人拍脑袋」，逐个核对 `current_v4/backend.py`(5) 与 `current_v4/compressor.py`(1) 的 `register_hooks` 所注册的目标是否已落在 `hcu_backend/integration.py` 的 class REPLACE 方法面里。

结论：**6/6 全部 superseded**，证据 `artifacts/kv-cpu-20261105/v4-hook-supersession-20261106.json`。

```text
class REPLACE 条目      integration.py:32-34  DeepseekV4AttnBackend -> hcu_backend.backend.DeepseekV4AttnBackend
注册动作                integration.py:603    HookRegistry.register(target, getattr(owned[module], name), HookType.REPLACE)
替换类定义              hcu_backend/backend.py:765，共 107 个方法，基类 AttentionBackend/C4IndexerBackendMixin/CompressorBackendMixin
六个方法在替换类中的位置
  __init__                784-886     （17 个语句）
  enter_late_layer_tail   1165-1203
  init_forward_metadata   1442-1454
  _low_ratio_compress_fused 1857-1887
  _forward_attention      2642-2739
  _forward_prefill_sparse 2741-2796
```

注意判定边界：这是**方法面覆盖**，即替换类自身定义了同名方法；方法体是否与旧 hook 行为等价，静态判定不了，需要 DeepSeek V4 用例验证，本轮未验证。旧 `register_hooks` 及其 `around_backend_init`/`around_init_forward_metadata`/`around_enter_late_layer_tail`/`_forward_attention`/`_forward_prefill_sparse` 因此成为无调用点的死代码；**删除需用户批准**，本轮不删。

DP attention 缺陷按裁定只登记不改动，台账措辞：``启用 DP attention（`attn_dp_size>1`）时，`hcu_sglang/layers/dp_attention.py` 的 10 个 hook 静默不生效：`hcu_sglang.layers.register_hooks()` 无调用者；当前配置 `attn_dp_size=1` 不可达，运行时集合中 dp_attention 目标数为 0。不删除该函数（删除等于放弃 DAS 已有能力），待支持 DP attention 时接线并补 DP 配置验证。``

未验证：DP attention 配置下的注册与行为、DeepSeek V4 用例下 6 个方法的功能等价。未 commit、未 push。

**七、l2norm 闭环：host-d 上从 layer 0 到 layer 63 逐层零差**

kimi 在 host-d（gfx936、BF16 KV）上完成验证：迁移落地后 A 侧两次独立启动（`/flush_cache` 后）自证 `A_m1 = A_m2 = 4f33666a`，`max_abs 0.0`；新 A 与 `B_ref` 在 `|1081` 键上逐层比较，layer 0/1/4/8/16/32/48/63 全部 `max_abs = 0.000e+00`，两侧哈希同值（`4f33666a / 544deb94 / 40b91b8e / e49ccccd / 2bdb650c / 4a5dbfe6 / c7d8f2d4 / 85a35a27`）。迁移前的旧 A 基线 `7919f29e` 作废。

因此本条的定性是：**这是「少迁一个文件」导致的系统性差异，不是 kernel 不兼容**。DAS 给 `fla/l2norm.py` 增加了 vendor 快车道，插件没有迁这个文件，A 就一直走官方 Triton，B 走 vendor 算子；两侧调用点相同、权重逐字节相同，差异只来自同一个调用点落到不同实现。迁入后级联放大消失，原先按端点反推的「约 16%/层」放大率不再成立。**不需要在「逐位一致」和「融合性能」之间取舍**：vendor 算子本来就比 Triton 快。

**方法沉淀（可提前发现同类问题）**：这类缺口可以用「运行时 op 集合 A-vs-B 对账」提前暴露——**B 有而 A 没有的算子即嫌疑**。本轮的 `sgl_kernel.l2norm.default` 就是先从那轮 ops 差集里看到的（当时因 R8 未通过只作旁证），再由三树静态比对定位到具体文件。以后每次 A/B 轮次都应顺带落一份 op 集合差集，作为「少迁实现」类缺口的早期信号；注意该差集本身不能作为数值结论，只能作为线索，数值结论仍须双侧 R8 通过后按 ulp 归一化给出。

**边界（如实框住）**：结论只在 host-d 上成立；host-c（gfx938、fp8 KV）才是目标环境，未复核；性能影响未测；`r02`/`r08` 两条文本分叉在新代码下未重跑；旧 A 代码下产出的一切数值结论（BF16 `r04` 18.64 nats、各轮 layer 0 `1.562e-2`、`r02`/`r08` fail、`f1dc72a1` 相关轮次）随根因修复全部失效，须用新代码重跑后才可再次引用。未 commit、未 push。

**八、开源合规补登：FLA MIT 全文、四个原创文件许可证头与来源合同重钉**

代码审核家预审报的 A1 是阻塞项：FLA（flash-linear-attention）来源未登记、MIT 全文缺失。本轮补齐：

```text
licenses/{fla,deepep,flashmla,fast-hadamard-transform}.LICENSE
                                        四份第三方许可证全文 + fast-hadamard 的 AUTHORS，逐字未改；分别取自固定 commit
                                        fla 9e82a80f(2026-11-04)、deepep f6aa38fe(2026-10-21)、
                                        flashmla 395cb3af(2026-10-27；代码来源为 fork 分支 endurehero:will_fp8_mr @7fafcd21，PR #54 未合并)、fast-hadamard sgl-project fork 7fd811c2(2025-10-06；与 Dao-AILab e7706faf 正文逐字节相同)，
                                        取全文日期 2026-11-06；落盘后用 curl+sha256 与上游原文逐个比对，四份全部一致
THIRD_PARTY_NOTICES.md §1               新增「flash-linear-attention（MIT）」条目：仓库 URL、许可证副本链接、
                                        11 个本地文件路径、HYGON 修改说明
```

本地文件按实际 grep 结果登记 **11 个**，不是预审里列的 8 个：`layers/attention/fla/` 下 `chunk_delta_h_source.py`、`chunk_o_source.py`、`fused_recurrent_source.py`、`layernorm_gated_source.py`、`l2norm_source.py`，`layers/attention/linear/kda_kernels/` 下 `chunk_delta_h.py`、`chunk_intra.py`、`chunk_intra_token_parallel.py`、`fused_norm_gate.py`、`kda.py`、`l2norm.py`——预审漏了 `layernorm_gated_source.py`、`chunk_intra.py`、`chunk_intra_token_parallel.py`、`fused_norm_gate.py` 四个。登记按实际文件走，不照抄清单。

B1：四个原创文件补 H1 头（`Copyright (c) 2026 Hygon…` + `SPDX-License-Identifier: Apache-2.0`）：`models/registry.py`、`models/glm5_next/entries/text.py`、`models/glm5_next/entries/nextn.py`、`models/muse_spark/entries/omni.py`。这四个都在 `runtime_owned_sources.json` 的 `adapter_files` 段，加头后 SHA 变化，已同步重钉（`d1695321→b392227d`、`32a791bd→c0763865`、`356277f6→02eb3318`、`71fba808→da67fd38`）。`adapter_files` 不参与「源文件头必须保留」的检查，因此加自家头与源声明义务不冲突。

B2 经核实**不成立**，不改文件：预审称这四个文件「未进来源合同」，实际都在合同里且 SHA 已钉——

```text
hcu_sglang/layers/quantization/kv_cache.py      adapter? 否，extracted_files，1 个来源，target_sha256 已钉
hcu_sglang/layers/quantization/moe_wna16.py     extracted_files，1 个来源，已钉
hcu_sglang/layers/quantization/auto_round.py    extracted_files，1 个来源，已钉
hcu_sglang/mem_cache/cpu_cache_methods.py       extracted_files，9 个来源，已钉
合同总行数 79 = files 64 + extracted_files 6 + adapter_files 9；migration_header_errors 实跑 0 条。
```
差异来源应是预审只数了 `files` 段（64 行），把 `extracted_files`/`adapter_files` 段漏在外面。


**R13 纠正记录**：最初为对齐本地文件头的 2023-2025，曾把 FLA 许可证正文的版权行改成 2023-2025，这违反“第三方许可证正文严禁修改”。已撤回：`licenses/fla.LICENSE` 恢复上游逐字原文（2023-2026），本地文件头与许可证年份的差异如实写进 `THIRD_PARTY_NOTICES.md` 的「版本口径」，不写进许可证文件。另补 DeepEP、FlashMLA 两份 MIT 全文与 fast-hadamard-transform 的 BSD-3 全文（此前已登记但缺全文）。

验证：`migration_header_errors` 实跑 0 条；全仓单测 `Ran 187 tests, OK (skipped=13)`；`L0 passed`（672 Python / 8 Skill / 0 errors）。未验证：TensorRT-LLM、FasterTransformer、marlin、FastVideo 四家存在 main/PR/无版本引用，按「逐文件实际来源链」结论暂不取全文，标来源链未确认；pytorch 3 处与 flashinfer 的 topk_v2.cuh 判为注释级/信用引用，需在登记表写明排除理由。未 commit、未 push。

**九、阶段一判据整改：措辞补齐、缺口表分栏、分母 593 与 qwen3_5 的口径纠正**

测试校对家独立核对阶段一判据时发现两处状态冲突与本 bot 的三处数字问题，本批按裁定整改。

**一、`separate_component` 措辞补齐（11 条）与 qwen3_5 的口径纠正（1 条）**

`review_reason` 未写「配置范围外，非等价证明」原文的 12 条里，11 条按原文改写：`muse_spark/{helion_norm_fp4_quant,helion_norm_gate,helion_post_expert,helion_qk_norm}.py`（HELION 仅 `CapabilityRequirement.CUDA`，HCU 不命中）、`dsv4/compress_hip.py`（固定 DAS 无此文件）、`intel_amx_backend.py`/`xpu_backend.py`（registry 仅 intel_amx/XPU 条目导入）、3 个来源测试文件（`test_flash_with_topk_idx.py`、`test_fp8_attn_gemm.py`、`aibrix_kvcache/unit_test.py`、`tensorcast_store/test_tensorcast_store.py`）。

第 12 条 `models/qwen3_5.py` **不能写那句**：它是目标配置**可达**的文件，差异只是 no-op（`attn_dp_size=1`/`pp_size=1` 下 `forward_mode` 重标两值相同、`refreshes_rope_cos_sin` 无读取方），写「配置范围外」是不实陈述。改为 `pending` 并带明确 todo：在 `attn_dp_size>1`、`pp_size>1` 下验证三处差异是否仍为 no-op，可达则迁移对应定义。因此 `separate_component` 由 593 变 **592**，repo 内对该措辞的机械校验计数由 591 更新为 **602**（`tests/test_runtime_triage.py` 两处断言同步）。

**二、真缺口表与 `separate_component` 不再双记**

原 `mem-cache-no-coverage-20261106.json` 的 36 条与 decisions 状态冲突：13 条同时被记为缺口又被关闭为配置范围外，且**所有条目都没有待办字段**。新增 gap-ledger v2（本地历史产物 `artifacts/kv-cpu-20261105/gap-ledger-20261106-v2.json`，未随仓库提交）（schema 2）分两栏，36 = **open 23 + closed 13**：

```text
open_gaps 23  = 22 pending + 1 in_progress；每条带 todo，且 open/closed 交集为 0
closed   13   = 配置范围外已关闭；每条保留 reason + evidence
evidence 字段 = test-results/ab/dump47/A.log:29（A 侧实际生效 server_args 全量 dump）
```

13 条的可达性用**实际生效参数**逐条证明（不是推断）：
```text
disaggregation_mode='null'                    → decode_kvcache_offload_manager、decode_schedule_batch_mixin、fake/conn、mori/conn
hicache_storage_backend=None                  → aibrix_kvcache_storage
enable_unified_cache_external_linker=False    → unified_cache_linker、mooncake_direct_linker
enable_unified_memory=False                   → unified_memory_pool
speculative_algorithm=None                    → unified_draft_pool
kv_cache_dtype='bf16'                         → pool_host/mha_mxfp8
模型 layer_types 无滑窗层（uses_mamba_radix_cache=True、disable_hybrid_swa_memory=False）
                                              → pure_swa_radix_cache、swa_memory_pool
allocator/base.py：唯一差异方法 get_extend_allocation_demand 的唯一调用点在 A 侧无 Hook 且调用数为 0
```

**三、环境口径**：闭环与门禁脚本需 Python 3.10（`from __future__ import annotations`），宿主机默认 `python3` 是 3.6，直接跑会 SyntaxError 并被误判为回归；容器 `<plugin-container>` 内 `python3` 为 3.10.12，本轮全部门禁均在容器内执行。

验证：closure 重建 `files 1464 / implemented 130 / in_progress 66 / pending 646 / separate_component 592 / upstream 30 / missing_decision 0`，`--check` rc 0；全仓 `Ran 187 tests, OK (skipped=13)`；`L0 passed`（672 Python / 8 Skill / 0 errors）。未 commit、未 push。

**十、阶段二支撑：0.6B 逐层 dump 驱动参数化与 pending 待办补齐**

**一、`ab.sh` 新增 `layerdump` 子命令（0.6B / 27B 同一脚本，参数全走环境变量）**

```text
AB_MODEL                模型路径（容器内路径）
AB_TP                   TP 大小（config.env 由写死 TP=2 改为 ${AB_TP:-2}）
CARDS                   卡号（沿用原有变量）
AB_MEM_FRAC             显存比例（沿用；host-c 上 0.6B 建议 0.12–0.15）
AB_KV_DTYPE             KV 类型（沿用；host-c 目标 fp8_e4m3）
AB_CONTAINER            容器名（config.env 新增 ${AB_CONTAINER:-plugin-container}，host-d 上为 sglang-agent）
ATTN_DUMP_TOKENS        dump 命中 token（默认 1078；0.6B 短请求需显式传小值）
ATTN_DUMP_MODEL_MODULES 需要打层钩的模型模块（默认 sglang.srt.models.qwen3_5,sglang.srt.models.qwen3）
PORT_A / PORT_B / RUN_ID / OUT 沿用
```

`layerdump` 的流程：清掉容器内旧 dump → 起 A → 等就绪 → 发 `requests.jsonl` 首条请求 → `docker cp` 取回 `layer-dump / layer0-ops / layer0-weights / layer0-taps / tensors.pt` → 停 A → 对 B 重复 → 容器内跑 `compare_dumps.py` 比对。两侧 PYTHONPATH 前置 `dump_shim` 并注入 `ATTN_DUMP_SIDE/TOKENS/MODEL_MODULES`，仍只 kill 自己 pidfile 里的进程。

host-c 上 0.6B 的调用示例（`/mnt/qwen3/Qwen3-0.6B` 为容器内实际路径）：
```bash
AB_MODEL=/mnt/qwen3/Qwen3-0.6B AB_TP=1 CARDS=3 AB_MEM_FRAC=0.14 AB_KV_DTYPE=fp8_e4m3 \
ATTN_DUMP_TOKENS=32 PORT_A=30091 PORT_B=30092 RUN_ID=host-c-0p6b-dump \
./ab.sh layerdump
```

**二、dump shim 支持非 Qwen3.5 模型**

原 shim 只 patch `sglang.srt.models.qwen3_5` 里的 `Qwen3_5LinearDecoderLayer/Qwen3_5AttentionDecoderLayer`，0.6B（`sglang.srt.models.qwen3`）不会挂任何层钩，dump 会是空的。现新增 `patch_generic_model`：按 `*DecoderLayer` 命名约定包装模块内所有 Decoder 层，Qwen3.5 专有 taps 仍由 `getattr(..., None)` 保护、缺失即跳过；模型模块列表由 `ATTN_DUMP_MODEL_MODULES` 控制。Gated DeltaNet 的 `_forward_input_proj` tap 仍是 Qwen3.5 专属，0.6B 不会走。

**三、pending 待办补齐**

按要求先补 `srt/configs/qwen3_5.py`，随即审计发现**646 条 pending 中 644 条都没有 todo**（不止这一条）。按统一模板补齐，模板含该文件的 group / relation / 未覆盖定义数：

```text
核对 N 个未覆盖定义（group=…, relation=…）在声明配置下的实际调用可达性：
可达则迁移到 owned 实现并补回归与登记，不可达则按配置范围外归档并写明理由；核对前保持 pending
```

补齐后 `pending=646 / 缺 todo=0`，closure 一致（`--check` rc 0）。

验证边界：`layerdump` 与 shim 改动**只做了语法与静态检查**（`bash -n ab.sh`、`ast.parse` shim），没有 GPU 窗口的实际执行；0.6B 在 host-c 上能否正常出 dump、`ATTN_DUMP_MODEL_MODULES` 是否覆盖其层类，待 kimi 实跑确认。未 commit、未 push。

**十一、B 侧 0.6B 类型错误定性（只定性，未改 fork 源码）**

现象（kimi 实测，host-c 上 0.6B）：B（原生 sglang-das）启动后请求即崩 `RuntimeError: expected scalar type BFloat16 but found Float`，**fp8_e4m3 与 bf16 两种 KV 都一样**。

静态排查结论与已排除项：

```text
排除 1  KV dtype 参数——两种 KV 类型报同一个错，且报的是 BFloat16/float 而不是 Float8
排除 2  fork 的融合 qk-norm-RoPE 路径——models/qwen3.py:70 _use_fused_qwen_bailing_rotary
        取 SGLANG_USE_FUSED_RMS_ROTARY（默认 false），ab.sh 未设置；:299 分支不进入
排除 3  enable_fused_set_kv_buffer 差异——DAS models/utils.py 在 _is_hcu 下返回 cuda_enabled（要求 _is_cuda，
        在 HCU 恒 False），而插件 hcu_sglang/models/model_utils/methods/utils.py 的同名实现是同一逻辑，
        A/B 两侧一致，不构成差异源
排除 4  确定性/RL 的 fp32 norm 分支——models/qwen3.py:216-222、:486-495 都由
        get_exec().deterministic.rl_on_policy_target is not None 门控，本配方未开启
```

**已由 kimi 在 host-d 上取到的 traceback 校正（该假设作废，lightop RMSNorm 无关）**：

```text
RuntimeError: expected scalar type BFloat16 but found Float
  qwen3.py:417 forward → qwen3.py:341 forward_prepare_native → kernels/fused_op.py:653 forward
  → rotary_embedding/base.py:593 forward_cuda → base.py:158 _launch_rotary_embedding → :136 _launch
  → sgl_kernel/elementwise.py:433 rotary_embedding
```

静态对照后机制明确：`rotary_embedding/base.py` 的 fallback 分支里，`_is_hip` 为真时
`self.cos_sin_cache = self.cos_sin_cache.to(query.device)` **只搬设备、不转 dtype**（缓存保持 fp32），
随后 `_launch_rotary_embedding(self.fallback_rotary_embedding, …, self.cos_sin_cache, …)` 把它交给
`sgl_kernel.rotary_embedding`，而该算子要求与 bf16 的 query 一致 → 报此错。

一处必须写准的边界：**这段 fallback 代码在固定官方 0.5.22 与 DAS 中逐字相同**（官方 base.py:159-171、DAS base.py:281-293 与 444-452/582-590 两处分支一致），因此它**不是 DAS 私有缺陷**。

**A 与 B 的分支关系（已用代码与单测坐实，不再是推理）**：A 也走 fallback 分支，差别在被调用的 fallback kernel 不同。插件 `hcu_sglang/layers/rotary.py:100-107` 在 `RotaryEmbedding.__init__` 之后（HcuRotaryFallback，AFTER 钩子）把 `layer.fallback_rotary_embedding` 换成 `HcuRotaryFallback`；该包装器 `:90-98` 在调用原 kernel 前把 `cos_sin_cache` 转成 `query.dtype`（带 memo，缓存对象本身不改）。B 没有这层包装，fp32 cache 直接进入 `sgl_kernel.rotary_embedding`，与 bf16 query 冲突 → 报错。

这条已固化为 CPU 回归 `tests/test_rotary_fallback_dtype.py`（3 项）：fp32 cache 被转成 query dtype、dtype 一致时原样透传、转换结果按缓存对象 memo 复用；同时断言传入的 cache 张量本身未被改写。即在无 GPU 的环境下也能复现并证明“A 有转换、B 没有”。

风险边界：触发条件是「该模型的 rotary 在 HCU 上落到 fallback 分支」。**不排除其它小模型/小配置同样触发**；
遇到同一条错误可直接复用上面这串调用栈判断，不必重新排查。

验证边界：以上为静态排除，未实际运行；`0.6B 在 host-d 上 B 是否同样失败`是区分「模型相关」与「机器相关」的关键实验，由 kimi 的 host-d 对照顺带给出。未 commit、未 push。

**十二、阶段二验收记录（host-d：精度与性能；host-c：精度已验证、性能未验证）**

本节的数字全部来自 host-d（gfx936、BF16 KV、Qwen3.6-27B-INT8-w8a8、TP2）与 host-d 上的 0.6B 缺陷复现。**host-c 的精度结论见本节下文（A1=A2 与 A=B 文本均 8/8 逐字一致、逐层 dump 45 键张量全等）；host-c 的性能未验证（用户要求停止，只有一轮标定，不作结论）。**

**一、精度（host-d）**

```text
l2norm 迁入后 A/B 逐层 dump：layer 0/1/4/8/16/32/48/63 全部 max_abs = 0.000e+00（|1081 键）
A 侧两次独立启动逐位相同（A_m1 = A_m2 = 4f33666a）；旧基线 7919f29e 作废
确定性文本：r02、r08 在新代码下 A/B 逐字一致（8/8 请求；独立复算 id/text/usage 哈希
  r02 两侧 d3582051242f、r08 两侧 d372fb258587）
```

**二、性能（host-d，同配方）**

每侧 3 次独立启动（新进程，每次 5 轮），轮内算分位数后取轮次中位数，再对 3 次启动取中位数；
R19 门禁剔除 r02 单独入批等无效轮后，源为 `artifacts/kv-cpu-20261105/perf-quantitative-v3.json`。
下表由本 bot 直接读该文件的 A/B 三次启动数组重算（非引用他人汇总）：

```text
output tok/s  -0.926%   B 优      req/s      -0.926%   B 优
TTFT p50      +0.381%   B 优      TTFT p99   +1.117%   B 优
TPOT p50      +1.440%   B 优      TPOT p99   -0.421%   A 优
E2E  p50      +0.119%   B 优      E2E  p99   +0.949%   B 优

中位数差范围      -0.926% ~ +1.440%
方向               B 在 7 项上数值略优；A 仅 TPOT p99 一项略优（不得写“A 略优”）
同侧极差最大      A 0.52–2.70 pp / B 2.97–5.30 pp
结论              未观测到可分辨差异；不给差异上界；不得写成“性能等价”
```

口径变更（必须与旧表述区分）：

```text
旧判据 ≤3% pass / 3–10% warn / >10% fail  → 失效（噪声地板已大于 3%）
旧“噪声地板 2.3–6.8pp”                    → 作废（由两个不同窗口的两轮对比得出，含跨窗口环境差异）
现行判据                                 → 以同侧多次独立启动的极差为尺度；中位数差不得表述为“差异上界”
```

**三、host-c（目标环境）——精度已验证、性能未验证**

host-c 上已取得（本轮之前的窗口，本 bot 本轮独立复算）：

```text
文本   A1/A2/B1 三次运行的 8 条请求：A1==A2 8/8、A==B 8/8（按 text + prompt_tokens + completion_tokens 哈希；
       r02 99 字符/54 token，r08 430 字符/225 token）
张量   test-results/ab/dump26/{A,B}/tensors.pt：45 个键两侧全存在、形状一致、torch.equal 全等（mismatched 0）
       注意 layer.json 只含 layer_0_in / layer_63 两个哈希键且两侧相同，kimi 报的“8 层×3 行”来自 tensors.pt
性能   仅一轮标定（test-results/runs/verify26-cal-A）：该轮 8 并发 token 集 {r01 4, r02 42, r03 18, r04 6,
       r05 4, r06 32, r07 51, r08 208}，与 host-d 不同 → host-c 性能「未验证（用户要求停止）」，不进性能结论表
遗留    layer.json 的 sha 与 fa.json 在 host-c 上存在首调用捕获缺陷（A 的 json sha 与自身张量重算不符；
       FA 页 1/2 不同但 layer_4 逐位相同），这两份快照不能用于 A/B 比对，已记工具 todo
```

27B TP2 仍起不来：`yuanyuan` 的 `rye_sglang_dpsk-v41` 占 119.5–120.8 GB/卡（Total 147.44 GB，余 26.6–28.3 GB），
`rest_memory` 为负 → 容量不足，非参数问题。0.6B 替代路径不可用：B 侧 fused rotary dtype 缺陷（见第十一节）。

**R18 口径（批组成）**：host-c 上同一请求串行 54 token、并发 42 token；host-d 是 33/54。这是批形状影响输出的又一次体现，
两侧行为一致、各机自身稳定，**不写成跨机差异证据**。


**推送前基线**：`HEAD = 6005118`（164 文件，+64136/−1628，分支 main，ahead 1 / behind 0，未 fetch）。
本节与交付记录的文档同步（SHA、性能 R19 口径、host-c 结论、R18 表述）作为其后的一次补丁提交；
push 到 origin 仍未执行，等用户明确确认。

**四、已知不透明点：插件不是透明替换**

两侧在 HCU 上都走 `rotary_embedding/base.py` 的 fallback 分支，差别在被调 kernel：A 由插件的
`HcuRotaryFallback`（`hcu_sglang/layers/rotary.py:85-107`）在调用前把 fp32 `cos_sin_cache` 转成 `query.dtype`
（带 memo、不改原张量），B 无此包装，fp32 cache 直接进入 `sgl_kernel.rotary_embedding`。
证据为插件代码 + `tests/test_rotary_fallback_dtype.py`（3 项 CPU 通过），**不是运行期取证**（两侧分支命中日志未打印）。
含义：27B 上逐位一致只说明该模型上这层转换无副作用，**不等于插件对所有模型都是 no-op**。

未 commit、未 push。

## 2026-11-06 Kimi K3.1 SituGLU W4A8 Triton MoE 支持补登（11-05 实测）

完成模块/行为：kimi-k3.1 channel-wise W4A8（`SlimQuantW4A8Int8TritonMoEMethod`）支持 SituGLU 激活。`fused_experts_impl_w4a8_triton` 新增 `activation="situ"` 分支，数学对齐上游 `SituAndMul.forward_native`（`gate = beta*tanh(gate/beta)*sigmoid(gate)`，`up` 在 linear_beta 置位时软限幅为 `linear_beta*tanh(up/linear_beta)`，fp32 计算后回投原 dtype）；`_apply_triton`/`apply_ep` 从 `moe_runner_config.gemm1_alpha`/`gemm1_clamp_limit`（上游 `kimi_k3.py` 以 `activation_situ_beta`/`activation_situ_linear_beta` 填入）管线化双 betas，缺省 beta=1.0、linear_beta=None。新参数 keyword-only 带默认值，silu/gelu 分支与既有调用点不变；非 situ 模型即使配置了 gemm1_* 也不受影响（betas 仅在 situ 分支消费）。

新增 `tests/runtime/w4a8_triton_current.py::W4A8KimiSituTests` 两项：CPU 契约测（`_apply_triton` 将 situ+双 betas 原样转交 impl；无 `gemm1_*` 的 silu 形 config 走缺省不崩）与 GPU 数值测（kimi-k31 形状 latent MoE，EXPERTS=8/LATENT=64/moe_intermediate=128，beta=1.25/linear_beta=8.0，对拍 fp32 参考实现，rtol/atol=0.03，无 CUDA 自动 skip）。

实际验证（2026-11-05，host-c `<k31-container>` 容器，gfx936 单卡）：`tests/runtime/w4a8_triton_current.py` 5 项（既有 3 + 新增 2）全部通过（12.91s）。

未验证项：`apply_ep` 的 betas 管线无独立单测（与 `_apply_triton` 对称实现，靠代码路径保障）；kimi-k3.1 端到端服务、TP>1/EP 并行、其他激活/量化模型回归（仅既有 3 测）与性能均未验证。


## 2026-11-04 保留 HCU 底座已声明的 ServerArgs 字段

完成模块/行为：`hcu_sglang/server_args.py` 在安装兼容属性前，通过底座的 `field_names` 查询真实声明字段。已声明的 `minimax_opt`、`hy3_sp` 保留底座实现；仅未声明字段沿用现有兼容处理。HYGON-AI/sglang-das 的 `v0.5.22.plugin`（`15c7204b7a3b`）已声明这两个可写构造字段，原先用只读 property 覆盖后，`ServerArgs` 初始化报 `AttributeError: property ... has no setter`，GLM-5.3 CT W4A8 服务无法继续启动。

实际验证：在 DTK26.10 配套镜像中导入指定底座的真实 `ServerArgs`，执行 `ensure_choices` 后，以 `minimax_opt=True`、`hy3_sp=True` 构造成功且值保留。组合服务已越过此错误，随后因缺少 Python `soundfile` 依赖退出；构造检查日志为任务产物中的 `server-args-constructor-check.log`，服务对照日志为 `server-combined-v2.log`、`server-combined-v3.log`。底座跟踪源码未修改，未新增单测。

提交前检查使用本仓 L0、迁移规划及导览快照检查、修改文件 Python AST 与 `git diff --check`。本修复尚不代表完整模型、GPU kernel、Graph 或 P/D 服务通过；这些仍需组合环境实际验收。

## 2026-11-04 复用原生 attention 通信组

完成模块/行为：`distributed_backend.around_initialize_model_parallel` 调用底座初始化后，仅补建缺失的 `_ATTN_DP_TP` 和按需 CP overlap 组。指定 HCU 底座已建立 DP-TP 组，原来的二次初始化断言使八个 rank 全部退出；现保留该组，不改写其 rank 布局或通信器。未提供该组的底座沿用原有补建逻辑。

实际验证：DTK26.10 八卡组合服务 `server-combined-v4.log` 在该断言退出；加入守卫后，`server-combined-v5.log` 已越过并行初始化，开始加载真实 GLM-5.3 CT checkpoint。此时尚未完成权重加载、请求和 kernel 验收；CP/DP 多节点组合与 overlap 模式继续随目标 P/D 配方验证。提交范围为通信初始化守卫、本记录及导览快照，未新增单测。

## 2026-11-04 原生量化能力与 index-K 模式复用

指定 HCU 底座已提供 FP8 block reference、LightOp channel-wise helper、compressed FP8 输入能力和 INT8 scale 归一化。旧注册流程遇到这些符号就抛错，导致后续 KV pool、模型及 MTP 钩子没有执行。现保留已有能力，仅在缺失时安装；完整原生 dense-mxscale 能力存在时，整组保留其配置状态与 GEMM 消费者。两份 FP8 helper 的函数 AST 相同；INT8 归一化仅有模块限定名和 staticmethod 装饰差异。本轮仅调整注册所有权，未修改算子数学。

同时优先复用底座的 `IndexKCacheMode`，避免原生 KV pool 与 plugin indexer 对同名枚举做 `is` 比较却不相等，选错 BF16/INT8/FP8 缓存分支。底座不提供该模块时继续使用插件定义；模块内部缺依赖照常报错。

实际验证：`plugin-bootstrap-v3.log` 注册完整结束、退出 0；原生量化 helper 对象未被替换，后续 DSA pool 和模型钩子已登记，枚举三个模式与原生具有同一对象身份。该检查不加载权重，不代表模型生成通过。此前 v5 八卡 CT 权重已加载完成，warmup 失败的缓存接线问题需在完整注册后重新验证。未新增单测，完整 GPU/Graph/P/D 与其他模型精度仍待验收。

## 2026-11-04 RoPE JIT 的 HIP 向量访问

DTK26.10 的 `float2` 含匿名 union，RoPE overlay 在 GPT-J 和 NeoX 分支对它做结构化解包，hipcc 拒绝编译。改用同一向量的显式 `x/y` 字段，保留计算表达式、数据类型及布局；没有改动底座源码或量化过程。

在验证节点 A 直接执行实际 JIT API，对 BF16/FP16、GPT-J/NeoX、连续/带 stride 视图的 8 种组合做 FP32 参考计算并按输出类型舍入；全部通过，Q/K 最大绝对误差均为 0。证据为任务产物 `rope-jit-check-v3.log`、`rope-jit-check.json`。组合 v7 已越过 RoPE，随后停在独立的 MLA concat CUDA 头文件缺失问题。本次仅提交 RoPE 兼容修复和记录，未新增单测；完整模型及 P/D 验收继续进行。

## 2026-11-04 MLA concat JIT 的 HIP 拷贝与空批次

MLA concat overlay 的 CUDA 专用头文件和 PTX 访存阻止组合 v7 warmup。沿用 adapter 既有可移植处理：HIP 使用现有公共头、逻辑 32-lane ID 与相同类型的直接加载/存储；保留 CUDA 路径及原版权来源说明。TensorMatcher 在 HIP 校验 ROCm 设备，launch 使用 256 threads，并对零元素输入直接返回，避免零 grid 导致 invalid configuration。拼接始终只拷贝原始 BF16 位模式，没有反量化或修改激活量化。

验证节点 A 的实际 JIT API 检查完成 11 个输入组合：Q 的 8/64 heads、连续/带 stride、空/非空，以及 K 的广播拷贝和空输入；全部与 Torch 拼接精确一致。8 个非空组合另在 graph 捕获后改写输入、清空输出，再 replay，结果仍精确一致。证据为 `concat-mla-check-v4.log`、`concat-mla-check.json`。检查只注册所需 JIT overlay、使用实际编译核；全模型验证继续进行，未新增单测。

## 2026-11-04 CT W4A8 的 DeepEP 低延迟 INT8 分发

四节点 v3 的 prefill PP2/CP8 已就绪，decode TP16/DP16/EP16 在目标 graph 捕获时由原生 W4A8 消费者拒绝激活类型。指定底座在 `CompressedTensorsConfig.get_quant_method` 中为合格的 CT channel W4A8 + DeepEP + DeepGEMM 选择 `HCUW4A8Int8DeepEPMoEMethod`，保留 CT checkpoint 配置与加载格式，复用其 W4A8 专家实现；该方法已声明 normal/low-latency INT8 和 producer event。独立 CT scheme 的 BF16 normal 配置不是此次 DeepEP 实际入口。

首次修复 b6d8448 给低延迟 setter 补写配置并放开 DeepGEMM 下的 W4A8 vendor 分支，v4 仍由同一消费者校验拒绝。随后 bootstrap 检查确认 native/TBO 均实际引用 plugin dispatcher，但 adapter 的旧 `HCU_DEEPEP_BRIDGE` 已把 vendor `quant_type` API 包成 `use_fp8`，使 plugin 的 ABI 检测为 false。原始失败和 CPU 检查保留于 `candidate-pd/server-v4-<node>.log`、`candidate-pd/dispatcher-bootstrap-v1.json`；setter AST 检查仅证明配置赋值，不证明实际路径生效。

现撤去多余的 setter 补写，保留唯一必要的 plugin 行为：已有 `hcu_w4a8_int8_dispatch` 契约可进入 vendor INT8 分支，即使 runner 为 DeepGEMM。关联 adapter 配方设置已有 `HCU_DEEPEP_BRIDGE=0`，保留原生 vendor API，让底座/plugin 处理两种 API。没有修改 checkpoint、重打 SlimQuant 标签、删除 INT8/FP32-scale 校验或关闭目标 graph；实际 P/D 复验继续进行。未新增单测。

## 2026-11-04 MTP 融合 EH norm 的 HIP launch bound

decode v5 已越过原 INT8 错误，但 MTP graph 的实际日志提示 hidden6144 的 EH norm 按 768 threads 启动，而设备代码缺省 launch bound 为 256；不能将后续 graph 捕获完成视为该算子数值有效。overlay 在 HIP 下以现有 `host::norm::get_cta_threads` 声明准确 launch bound，保留线程数、归约、权重乘法与输出拼接；CUDA 路径保留原声明。TensorMatcher 在 HIP 使用真实 ROCm 设备类型。

验证节点 B 通过实际 JIT API 完成 20 个组合：BF16/FP16、hidden6144 的 0/1/6/128 tokens、连续/行 stride，以及 hidden7168/8192。按底座既有 FP32 参考和 `rtol=atol=1e-2` 检查全部通过，16 个非空组合各做两次变输入/权重且清空输出后的 graph replay，共 32 次；未改变误差门限。原始 launch-bound 日志、编译日志和结果保留在任务产物 `candidate-pd/server-v5-<node>.log`、`candidate-pd/fused-eh-norm-check-v1.log`、`candidate-pd/fused-eh-norm-check-v1.json`。此组件检查不代表完整 MTP、生成或 P/D 通过，未新增单测。

## 2026-11-05 MTP 校验结果的 attention DP 同步范围

组合 decode v7 完成 EAGLE 5/1/6、target verify/draft decode/draft extend graph 捕获和 16 个 DP warmup。首条固定 33-token 随机采样请求中 prefill 已返回，decode 的 16 个 scheduler 停在结果事件同步；已保留各 rank 的 py-spy 栈、原始请求与日志。底座 `eagle_sample` 对 idle batch 在同步之前返回，而 `_sync_eagle_verify_outputs` 按 `parallel.dp_size == 1` 选择整个 TP 组。当前底座将 replica DP 与 attention DP 分开，实际配置是 replica DP1、attention DP16；只有接收该请求的 attention DP rank 进入校验广播，其余 rank 不参加该 collective。

在现有 distributed backend 通过正式 AROUND Hook 为 HCU attention DP>1 选择底座已有的 attention TP/CP 组及同样的广播顺序、src0。独立 attention DP 的请求不共享校验状态；TP/CP 组内仍同步完整 packed verifier state。非 HCU、未启用 DP attention、attention DP1 保留当前有效原实现。没有改变采样、接受判定、随机数、量化或组的构造；SGLang 跟踪源码未改。新增 Hook 同步到当前目标合同；上游按 attention DP 正确区分同步范围后可删除本补丁。

实际底座 helper 经插件发现和 HookRegistry 应用完成 6 个 CPU 组选择检查：覆盖当前 replica DP1/attention DP16、TP4/CP2、replica DP2、attention DP1、关闭 DP attention 和非 HCU。当前配置的原 helper 选择 full-TP 广播，修复后不跨独立请求广播；TP/CP>1 保留同一 packed state、src0 和顺序。已缓存别名随 Hook 更新，公开 `eagle_sample` 对象未变。该检查只用 CPU recorder 替换 group handle，不能证明 GPU collective 或模型精度；结果为 `candidate-pd/eagle-sync-check-v2.json`。首版探针未调用插件发现，其断言失败已保留，未作为运行时反例。项目 L0、导览/迁移快照、Python 语法和 diff 检查通过；完整 GPU 请求和候选 32-rank profile 尚待复验。本次未新增单测，也未执行完整本地测试套件。原始 v7 阻塞证据位于任务产物 `candidate-pd/hang-v7/`。

## 2026-11-05 GLM CT W4A8 的 BF16 RoPE 选择

当前固定 HYGON v0.5.22.plugin 底座在 adapter 的 CUDA 兼容语义下构造 `use_fallback_kernel=False` 的 `RotaryEmbedding`，原有仅包装 fallback 的 Hook 没有覆盖此分支。真实首层 Q/K/位置输入相同，但原生与候选 RoPE 输出不同；两组八 rank 的原生输出可由 BF16 cache 与 BF16 逐步舍入精确重建。

新增默认关闭的 `SGLANG_HCU_USE_LIGHTOP_ROPE`，在 HCU BF16 构造后准备已安装 LightOp 公共接口，复用 typed cache memo，并通过正式 `forward_cuda` AROUND Hook 消费；原始 FP32 cache 保留给框架和 indexer。由 GLM CT W4A8 配方显式启用，不改变其他配方默认值。融合 KV-store 调用保留当前有效原实现。源码不写回框架或 vendor 包，不新增算子实现，不修改量化方案。

第一版复用旧 head 分块的插件探针失败，未进入模型服务。进一步同输入对照确认：两组八 rank 的公共 LightOp 完整 64-head 调用均精确匹配原生，拆成 8-head 调用则有 23861 个输出元素不同。因此正式路径保留 LightOp 自有分发，不沿用为旧 sgl_kernel host 编译边界设置的 head 分块；记录为 `rope-lightop-component-v2.json`。

DTK26.10/Python3.12 镜像中的真实插件发现、构造和 AROUND 分发已通过：两组八 rank 的 Q/K 共 32 项逐元素匹配原生；同一 Graph 更换输入后重放两组 Q/K，也均逐元素匹配。FP32 canonical cache 对象未变，typed memo 为 BF16，关闭开关后的构造保持原分支。记录为任务产物 `rope-runtime-v4.json`；固定参考和捕获哈希见 adapter-das `docs/glm5.3-w4a8-attention-alignment.json`。offsets 与融合 KV-store 保留原语义，但本轮组件不声称覆盖这些调用。移除观测后的 P18/D10 六组模型请求完成，但全部六组 P 与六组 D 数值仍失败；组件通过不等于模型精度通过。

## 2026-11-05 GLM CT W4A8 的 W8A8 GEMM 分发

继续以首层 Q-b 实际相同的 BF16 输入、INT8 权重和 FP32 scale，在两套镜像重放 M8/N16384/K2048 的两组八 rank。公共 LightOp 输出均逐元素匹配原生捕获值；当前插件自行选择的 smooth ASM 路径则逐元素匹配候选捕获值，并有四个元素与原生不同，最大 rank NRMSE 约 8.2e-6。此前 dense MLP 的对照通过不能外推到此形状。记录为任务产物 `attention-probe-v1/qb-w8a8-v1/`。

新增默认关闭的 `SGLANG_HCU_W8A8_USE_LIGHTOP`，由 GLM 配方显式启用，仅跳过既有接口中的 ASM 快路径，复用公共 LightOp 实现。没有改变量化整数、scale、权重布局、输出 dtype 或其他配方默认值。两镜像共 48 份共同量化整数、token scale 和公共 GEMM 输出逐元素一致；真实插件分发的 16 组输出及两次更换输入的 Graph 也逐元素匹配原生，关闭开关后 16 组输出均保持原候选路径。记录为 `qb-w8a8-v1/cross-image.json` 与 `candidate-runtime-v2.json`；后续六组模型数值仍待复测。

## 2026-11-05 GLM CT 的 BF16 gate 与 LightOp 专家路由

P23 两组短前缀各自八 CP rank 的 248 项早期 norm 张量对照均逐元素匹配原生，首个差异出现在第 3 层 MoE 输出；该层输入及下一层的 residual 一致。实际 gate 权重与输入为 BF16，当前 tiny GEMM 返回 FP32；固定原生 HIP CP 分支使用 BF16 `F.linear`。用同一输入和 checkpoint 参数在两镜像重放投影及公共 LightOp 路由，80 份输出张量逐元素一致；BF16 投影等于当前 FP32 logits 的 BF16 舍入，但会改变 65 个有效 token 中 25 个的专家集合。此处是来源分支的受控重放，未单独捕获原生 gate 中间值，不能据此声称 MoE 或全模型精度通过。

新增 `SGLANG_HCU_GLM_CT_BF16_ROUTER`（布尔，默认关闭），在 HCU GLM DSA compressed-tensors gate 构造时生效，为 BF16 权重选择公共 BF16 `F.linear`。FP32 权重沿原有优先分支；无量化、其他模型、Hash-MoE 与 DSV4 不启用该策略。开关关闭后保留当前 gate 实现。已有 `SGLANG_LIGHTOP_TOPK`（默认关闭）接入已有静态 bias、归一化分组路由的公共 LightOp 入口，保留其原有分派优先级；helper 懒加载依赖，动态 bias 或不归一化的调用保留已有路径。GLM 配方显式开启两项；没有修改 checkpoint 标签、专家 W4 与动态 INT8 激活的量化语义。

先前只更换 BF16 gate 的正式探针保留失败结果：专家 ID 相同，但首组 Triton 路由权重有 15 个元素不同，最大绝对差约 6e-8。因此继续复用公共 LightOp 路由，正式分发与 Graph 的结果见下，六组模型验收仍待复测。类型注解改为已导入模块的限定名称，消除原文件两个 F821；未删除动态引用或新增单测。

正式入口复验还发现底座已注册同名 custom op，重复注册会被跳过并落回未导入 LightOp 的底座 helper。插件桥接改用独立的 `sglang::hcu_moe_fused_gate` 名称及既有 fake shape 契约，公共 LightOp 计算与参数保持不变。两个开关在启动脚本中设置，Graph 保留捕获时的 provider，不提供运行中的热切换。

三个固定开关的独立进程完成对照：旧版关闭与新版关闭的 48 份真实输入输出逐元素一致；独立上下文与先前服务捕获之间的少量 FP32 权重 ULP 差异同时存在于旧版，不能归为新回归。最终启用探针 v7 的 16 组 logits、路由权重和专家 ID 共 48 份输出逐元素匹配来源分支及公共 LightOp 参考，两次更改真实输入与有效 token 数的 Graph 重放也精确匹配。无量化、Hash-MoE、DSV4、其他 architecture 的四项构造门控及 FP32 权重优先分支通过；范围检查曾错误保留 GLM architecture 的夹具和先前失败均留档。722 份运行时资产在执行后再次校验一致。组件记录为任务产物 `moe-gate-v1/qualification-v7.json`、`routing-v6-cross-baseline.json` 与 `routing-v7-new-on.json`；全模型精度、有限验证矩阵和最终 profile 仍未验收。

## 2026-11-05 VP 与 LayerSplit 功能归属复核

社区基线为 `baa9befa381511cd4d56f83980951e5a45fffc6d`，DAS 来源为 `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，plugin 整理起点为 `9faa706d8b8c1ebcec680395634fe21ed2fd0f15`。新增机制归 plugin，社区已有行为的 HCU 兼容归 adapter；社区源码保持原样。

VP 主体和 EAGLE 初始化、消费仍在 fork，plugin 输出字段不构成完整迁移。固定 Git 对象核对确认：社区基线已包含基础 DSA LayerSplit 池及 CP helper，不能把整个模块视为 fork 专有。只审查 DAS 新增的 MainKVPagePlan、紧凑布局、scratch 和传输差异；工厂、模型消费者及生命周期仍须逐项核对。对应路径在 plans/sglang-das-decisions.json 标为 in_progress，运行对齐为未验证。

本轮独立工作区仅整理归属台账，未修改运行时代码或部署。先补齐实际调用、数学语义和 graph 变输入重放证据，再做最小迁移；既有局部检查不能关闭完整功能链缺口。

### 全量盘点工具与范围修正

整理范围覆盖两仓全部代码及固定 fork 与社区的完整差异，VP/LayerSplit 仅为首批审阅条目。build_migration_plan 原来只扫描旧包名 sglang_hcu_plugin 和已移除的 targets_v0_5_22.json，现兼容当前 hcu_sglang 与 expected_hook_targets 合同，并保留历史包名和列表格式。这是盘点工具修复，未改变推理行为。

重新采集得到 2028 个修改路径、903 个 fork 独有路径、79 个社区独有路径；运行时待审阅路径 1614 个，合同目标 599 个，源码映射线索 473 个。目标匹配到来源文件不等于 Hook 已应用或功能验收，均不可据此计算迁移完成率。完整 Python AST 对照覆盖记录中有 1494 项差异、26 项等价和 14 项文件模式或种类差异。

固定 Git 树对照已完成；本地浅历史无法提供 merge-base，历史归因清单仍不完整，不伪造共同祖先。四仓审计、当前树差异和新版全量盘点为独立产物。运行时改动须先满足实际调用与数学语义对齐要求。全量整理完成后，将通用流程写入适用 AGENTS.md，固定提交交主对话验证，通过后再提 PR。现有两个草稿 PR 保留待逐项处置。

本次实际检查：全量盘点 CLI 成功；固定 Ruff 0.12.1 的 CI 策略检查、Python AST 语法检查、迁移执行台账快照、离线导览快照、L0 和 git diff --check。未新增单测；没有用工具检查结果替代运行验证。

## 2026-11-05 VP 原生来源固定

按用户指定，VP 迁移以原生镜像实际实现为准，源码参照为 [maxiaobetter/sglang-das 的 glm5.3-w4a8 分支](https://github.com/maxiaobetter/sglang-das/tree/ac17298aeae1b149a17c4ce964619c782832d6a4)。固定提交与逐文件 SHA256 保存在 [VP 来源记录](../plans/glm53-vp-source.json)。从验证节点 B 原生容器只读提取的 VP 核心、EAGLE worker、logits processor、speculative 参数校验四个文件均与该提交逐字节一致。

镜像的 worker 显式传入 TP / 节点数作为 local_world_size，并持有 draft_lm_head_vp 状态；不能用之前 HYGON 盘点基线的另一份实现替换。全量 HYGON / 社区差异清单保留其原始基线，VP 的实际迁移来源单独固定，不能将两个来源混作同一版本。

此次完成来源核验，未修改推理代码，未验证迁移后的分发、数值或 graph。后续须以这份镜像实现核对参数入口、状态、collective、logits 消费及 graph 重放，再形成 plugin 运行时提交。

## 2026-11-05 VP 插件迁移候选

新增 `hcu_sglang/speculative_vp/`，归属 plugin，未改社区 SGLang 或 adapter 运行时。核心 `core.py` 与上述镜像文件逐字节相同，保留节点内分组、权重分片连续转置、固定 gather 缓冲区、RCCL 捕获前预热、scale/softcap 顺序与确定性 top-1 合并。

接入链为 CLI → plugin 进程配置 → 配置解析后约束检查 → EagleDraftWorker.init_lm_head → plugin 核心 → LogitsProcessor.forward → EagleDraftWorker.draft_forward。命令行沿用 `--speculative-draft-lm-head-vp-size`，由 `HCU_PLUGIN_DRAFT_LM_HEAD_VP_SIZE` 传给子进程，默认 1；没有修改社区冻结配置字段。社区 attention DP 字段为 attn_dp_size，因此将镜像的旧 dp_size/enable_dp_attention 检查映射到该字段，未放宽 TP=attention DP、CP1、PP1、节点内整组等约束。

初始化在当前有效 init_lm_head 完成共享后读取 draft 模型的 lm_head.weight，worker 与 logits processor 持有同一 VP 实例。LogitsMetadata 的 AFTER 钩子携带原生 spec_input_type 门控；只有 EAGLE_DRAFT 的 decode/idle 使用 VP，prefill、draft extend、普通 LM-head 与关闭状态回到当前有效 original。保留社区 LayerNorm SP 的 gather。输出复用既有 plugin LogitsProcessorOutput，top-1 的紧凑分数不作为完整词表概率使用。

消费者基于固定社区 draft_forward 保留当前接口，只补入镜像的 VP 三处行为：关闭 CUDA topk1 链直接写入、消费 VP token/probability 并递增位置、按真实词表大小检查 token 范围。拒绝采样、动态步数、多层 EAGLE、LoRA、FP32 LM-head、token map 等不支持组合仍拒绝。Graph 继续经 worker 的 draft_forward 调用；未添加另一份 graph runner。

验证状态：源码一致性及静态接口核对已执行；本地 CI 等价 lint、语法与结构门禁记录见本次提交。真实 collective、所有参与 rank 的 idle/non-idle、同输入输出对拍、更换输入 graph replay、初始化共享权重的实际身份及元数据旧引用仍未验证。此候选不得直接替换正在进行精度排查的主对话环境；先补齐上述组件证据，再做整模型验证。全量归属整理仍在进行，VP 候选不代表 LayerSplit 或其他功能已经完成。

## 2026-11-05 LayerSplit 接线与镜像增量候选

核对验证节点 A 原生容器的 DSA LayerSplit 池、KVCacheConfigurator、ModelRunner 和 CP helper，四个文件与用户指定 ac17298 分支逐字节一致，见 [LayerSplit 来源](../plans/glm53-layersplit-source.json)。既有 plugin 池方法与镜像逐项 AST 对照，除两项环境变量能力缺失及三项社区接口兼容外，方法 AST 相同；该检查不是执行验证。

新增 `mem_cache/dsa_layer_split_integration.py`，把 EAGLE alloc_memory_pool 前的 scratch-source 生产落到 plugin，保留镜像的 prefill、PP1、单层 EAGLE/NextN、非 EAGLE3、目标池类型限制。ModelRunner.init_kv_cache_configurator 通过作用域 ContextVar 将源池传给 plugin 的 configurator 子类，构造结束无论成功失败都 reset；子类用独立字段持续持有源池，不在 slotted 社区实例上动态添字段。替换 configurator 定义和 ModelRunner 已导入别名，避免调用者仍实例化旧类。

共享源存在时，draft 工厂沿当前社区参数接口构造 plugin LayerSplit 池，传入源池与 CP size - 1 的 owner offset；这与镜像的最后一个 CP rank 持有单层 draft 一致。无共享源时调用当前有效父类工厂。已有 CP 预算 helper、scratch geometry 校验、stream 等待、前一使用者缓存失效和独立 Index-K 缓冲区继续复用。没有移动社区基础 LayerSplit，也没有改动社区源码。

池中另补齐镜像原方法的两个缺失分支：`SGLANG_HCU_COMPACT_INDEX_BROADCAST=1` 的历史 Index-K page gather/broadcast/scatter（含 payload record_stream），以及 `SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH=1` 的当前流预取。初次迁入时两个变量沿用镜像默认 0；随后按用户要求调整，当前默认见下一节。set_mla_kv_buffer 的 WriteLoc 解包、CPU copy 的 req_pool_index 参数保留社区兼容。

本轮只执行本地 CI 等价 lint、语法、快照和结构检查，不创建单测、不启动服务。真实类绑定、所有 CP rank 的 collective、共享 data_ptr、流切换失效、P/D 层映射及适用 graph 尚未验证，必须先完成组件对齐再交接整模型复测。VP 和 LayerSplit 均是候选；全量归属整理与最终 AGENTS.md 规则落盘仍未完成。

## 2026-11-05 LayerSplit 开关默认开启

按用户要求，plugin 中 `SGLANG_HCU_COMPACT_INDEX_BROADCAST` 与 `SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH` 在未设置时均按 1 处理；显式设置为 0 仍可关闭各自分支。不修改运行中节点的环境。紧凑广播仍要求 Index-K remote buffer 和有效 page plan；共享 scratch 的 draft 沿用原有当前流约束，即使同步预取变量为 0 也不取消该约束。

这是相对镜像默认值的明确差异；原生源码 SHA 记录保留，不再宣称这两个方法与镜像 AST 完全相同。本次执行 CI 等价 lint、Python 语法、结构和快照检查、git diff --check；未运行 GPU/graph 或整模型测试。

## 2026-11-05 CT W4A8 分发与计算归属候选

全量导入检查发现，已有 plugin 的 CT 权重方法仍由 fork 的 CompressedTensorsConfig 选择，DeepEP 计算也留在 fork。仅有权重类不能证明社区 SGLang 的路径完整。本次在隔离工作区将该方法移动到 `layers/quantization/compressed_w4a8.py`，旧 SlimQuant 模块只保留导入别名；新入口只匹配 HCU、DeepEP、DeepGEMM、pack-quantized、对称 channel INT4 权重和动态 token INT8 激活。其他配置、无法匹配的投影名称回到当前有效 original，不借用 DSV4 的 checkpoint 别名推断 GLM 语义。

`layers/moe/ct_w4a8.py` 承载 reference normal HIPC、normal Marlin 和 masked 计算，DeepEP core Hook 按权重方法标记接入。保留 CT nibble 顺序转换、offset-8、scale/16、INT8 dispatcher 输出及 FP32 token scale、256 expert alignment、两次 GEMM、激活量化位置、masked producer event；不引入 W4A16 回退。Masked custom op 使用 plugin 专有名称，避免覆盖框架同名注册；vendor API、参数和 fake 输出语义保持来源实现。

代码来源固定为 HYGON `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，与 VP/LayerSplit 的镜像来源分开记录，见 [CT 来源记录](https://github.com/maxiaobetter/sglang-plugin-das-fork/blob/feat/glm53-ct-w4a8-moe-20261107/plans/glm53-ct-w4a8-source.json)。normal HIPC 与 masked reference 分支在排除导入路径和 custom-op 重命名后 AST 相同；权重类除导入位置、注册入口外计算未变。该结论不表示容器安装库相同或数值已对齐。对生产者量化中间量、两个 GEMM、combine、空 token、多 rank、MTP、graph 变输入重放仍标记未验证。

同时将 P/D transfer 的两处导入指向已有 plugin 模块，Bailing 的 parallel-state 导入改为社区现有位置；DeepEP FP8 模块去掉整体复制 fork globals，改用明确依赖。没有改动社区源码、主工作树或节点环境，没有通知主对话切换代码，没有提交 PR。

全量整理尚未完成：静态检查还发现 V4 row transport、row-bucket graph、V4 Mega backend 和 GLM5-next 的 fork-only 依赖。不能将它们改个导入名称就记作迁移完成，也不能把这些其他模型路径误记为当前 GLM5.3 的实际算子。继续按来源、消费者与功能门控逐项核查。

本次实际本地检查：Ruff 0.12.1 CI 规则 E9/F63/F7/F82 对本轮累计 20 个 Python 文件通过，AST 语法通过，L0（565 个 Python 文件）通过，migration plan/execution 快照与导览检查通过，git diff --check 通过；未新增单测、未运行 GPU。全量导入复查剩余 10 处 fork-only 模块引用，其中包含有保护的历史兼容分支；该扫描只验证模块存在性，不验证属性或实际执行链。

通用整理和交接约束已先写入两仓隔离工作区的 AGENTS.md，防止后续整理继续扩大职责混杂。规则落盘不代表全量工作完成。当前仍不满足交接主对话切换和整模型测试的条件。

## 2026-11-05 GLM5.3 范围收敛与依赖整理

用户明确“不管其他模型”。本次收尾覆盖非 Flash GLM5.3 CT W4A8 的全部适配链路；其他模型的 fork-only 依赖不再作为本任务阻塞，撤回本轮 Bailing 导入调整，保留其原始基线。完整归属和验证顺序见 [GLM5.3 整理交接](glm53-w4a8-ownership.md)。历史全仓盘点及其 pending 状态不改写。

P/D transport_common、transport_mooncake 和 DP attention 去掉整模块 globals 注入，明确声明所用依赖；保留 plugin 自有协议类及传输 helper 优先级。P/D worker 显式导入自身依赖，直接注册原函数；scheduler 经当前有效 native 命名空间访问其宿主依赖，直接调用 plugin 元数据解析，不再给宿主注入解析函数或重建 FunctionType。两者经命名空间规范化后函数 AST 与本轮起点一致，传输等待、完成通知、异常处理与调度顺序未改。

DSA 条件算子使用宿主模块的明确限定引用，保留原有平台门控；CP、forward batch、VP 邻接 graph 和 DeepEP 模块补齐类型依赖，类型导入置于 TYPE_CHECKING，不增加模型导入环。没有更换量化、内核或数学策略。

本次最终本地检查：累计 39 个改动 Python 文件通过 Ruff 0.12.1 的 E9/F63/F7/F82（ignore-noqa）与 AST 语法检查；plugin L0（565 个 Python 文件）、migration plan/execution 快照、导览快照和 git diff --check 通过。adapter 本轮仅新增 AGENTS.md，L0 通过并保留 31 条原有 soft warning。未新增单测、未运行 GPU/模型测试，未推送或创建 PR。GLM 范围的代码整理交付与实际组件对齐分开验收；下一步交固定提交给主对话按交接清单测试。

## 2026-11-05 GLM DSA Indexer head-gate 同输入分歧

固定 adapter `7ad53f65`、plugin `7972101a`、HYGON SGLang `15c7204b` 的独立 wheel，使用两个归档请求、8 个 CP rank 的真实 layer-0 Indexer 输入和原 checkpoint 参数，对拍原生镜像。16 组有效输入的 2080 个 head-gate 值均有差异：原生投影及编译后的缩放结果为 BF16，候选由于 adapter 的 CUDA facade 进入 FP32 投影分支。两镜像中同一个 BF16 ReplicatedLinear 投影完全一致，分歧定位在 Indexer 的平台分发与舍入位置。详见[组件证据](glm53-indexer-head-gate-alignment.json)。

本次最小修正限定 HCU 的 GLM DSA main/NextN 架构，先调用原有 BF16 weights_proj，再执行原有缩放；保留显式 GLM-next FP32 分支及其他架构路径。没有改公共平台判断、量化方案或 vendor wheel。相同 16 组 fused LayerNorm/RoPE 输入在两镜像与各自实测 cache 下完全一致，未据 cache dtype 差异改动该算子。

修正前两镜像各完成 6 次变输入 graph replay，与各自 eager 一致；这不能证明跨镜像数学对齐。修正 wheel 的同输入及 graph 复验待执行，构造接线、完整 Indexer 和 decode attention graph 仍未关闭；不宣称整模型精度问题已解决。新分支 `fix/glm53-indexer-head-gates` 从固定 plugin 提交隔离建立，原交接分支与两份已安装 wheel 均保留。未新增单测，整模型复测仍等待算子清单关闭。

修正后组件复验：runtime 提交 `a587338d` 的独立 plugin wheel（SHA256 `17060beb…ee827c3`）在相同 16 组真实输入上，投影原始值及编译后的缩放值均与原生逐值一致；6 次变输入 graph replay 与对应 eager 一致。实际构造器字段接线和服务消费者仍未验证，不能外推为完整 Indexer 或整模型验收。33 个原始输入、输出、源码与报告文件已归档并在本地逐份核对哈希，归档标识见组件证据 JSON。修正代码通过 Python 3.12 的项目 L0、migration/guide 快照、Ruff 0.12.1 CI 选项、AST 与 diff 检查；没有运行新增单测或完整本地测试套件。

## 2026-11-06 GLM NextN EH 原生 HCU 分发修正

同一份服务实际输入表明，NextN 的 6 行 draft-extend EH 输入在原生 HCU 的两次 LightOp RMSNorm 加拼接，与 CUDA facade 下融合 EH 分支之间有 2 个 BF16 输出值不同，最大差值为 0.000244140625。此前单行样本通过不能覆盖这条路径。原始输入、失败对拍和已安装文件哈希均保留，见 [EH 分发证据](glm53-mtp-eh-route-alignment.json)。

本次仅在 plugin 自有 NextN 构造器记录物理 HCU、GLM MoE DSA 架构和 compressed_tensors 配置判定，forward 据此恢复原生 enorm、hnorm 和拼接路径。其他配置沿原有分发；不更改公共平台标记、量化方案、RMSNorm 实现或权重。

直接执行自有 forward 到实际 EH projection 边界，使用原服务采集的输入、权重和布局：16 个 rank 共 320 例、160 次实际更新输入 graph 重放，EH 输出及 BF16 projection 均与原生 LightOp 路径逐值一致。最终构造门控版本另通过两个实际活跃 rank 的 20 组输入和 10 次更新输入 graph；GLM 配置命中、非 GLM 与无量化配置不命中。Ruff 0.12.1 CI 选项、Python AST、项目 L0、migration/guide 快照及 diff 检查通过。固定运行时提交 `ae3160f` 的 wheel（SHA256 `bba95325…a74b736`）安装后，经公开构造器与公开 forward 再验 20 组实际输入、10 次更新输入 graph，通过；729 个插件运行时文件中仅本次模型方法文件不同。四节点按原 P(PP2/CP8) → D(TP16/DP16/EP16/VP8，EAGLE5/1/6) 重启，每节点启动前核对 6887 个运行时文件，仅启用 hcu。最终以 curl 直接向 decode 发出冷请求（DP0，4095 输入/64 输出）和热请求（DP8，4096 输入/64 输出，P 命中 4032 token 缓存），两次执行真实 MTP；16 份 prefill 和 16 份 decode 原始 trace 均通过 gzip、JSON、rank 覆盖和本地哈希校验，诊断 hook 事件为 0。原始 ROCTracer duplicate-flow 警告保留，不据此判定 FlashMLA 事件缺失原因；第 2 项按用户分工交由用户查看 trace。未创建单测，未开展整模型精度复测。


## 2026-11-06 GLM5.3 原生 profile 调用接入

对照实际安装的原生 `e37bbf` SGLang 及 16-rank decode profile，修正 CT W4A8 DeepEP recv-hook 模式、masked SiLU 量化 expect_m 参数；将 GLM 主注意力/Indexer 的 RoPE 与缓存 dtype、DSA MLA 拼接接至镜像既有算子。来源、调用链、形状限制、加载归属与逐项状态见 [原生算子分发接入](glm53-native-operator-dispatch.md)。保留 W4A8 权重和 INT8/FP32 scale 契约及 producer-event 依赖，不改环境变量或在线服务。

按用户本轮明确要求跳过同输入对拍、GPU/graph、整模型和性能复验；本轮只做项目 lint、语法和 diff 检查。代码接入与运行对齐分别记录，不宣称 kernel fault 或异常耗时已经修复。


## 2026-11-06 GLM profile 异常耗时与多流门控

对全部 32 份 trace 按 graph 和 stream 分析，adapter 多组相邻算子的长短耗时呈稳定错位，不能据原始名称断言 RMSNorm/SiLU 本体退化。真实额外延迟主要落在 MoE dispatch 到 combine 区间；并观察到一个 rank 约 35ms 停顿与其余 15 rank 的 dispatch 长等待对应。负载分别是 33 与 1 个逻辑请求，保留负载差异和计时关联的解释边界。

实际源码确认 CUDA 兼容标记使 GLM 在 ROCm 多流开关为 0 时仍继承备用流。主 attention/Indexer、MoE、NextN 构造器现在按物理 HCU 与 GLM 架构恢复原生流使用门控，保留主 attention prefill CP 和显式多流分支。分析方法、数据与限制见 [kernel 耗时追查](glm53-kernel-timing-investigation.md)。本次遵循用户要求，不做 GPU/graph/整模型测试，不改环境、不切换服务，仅执行 CI lint、语法与 diff 检查。


## 2026-11-07 GLM INT8 index-K 容量计费

DTK 26.10 的 GLM-5.3 W4A8、TP16/DP16/EP16、EAGLE 5/1/6 服务在全部 Decode rank 实际分配 `int8_scaled` index-K：每层每 token 持久化 132 字节，每个池另有一份 BF16 解量化工作区和 page-claim 数组。旧 `around_compute_dsa_indexer_cell_size` 仅根据 gfx936 缺少原生 FP8 能力，错误进入 BF16 计费分支。主模型 21 个完整 indexer 层按 5376 字节计费，原生为 3029；MTP 按 256 字节计费，原生含工作区为 389。主模型与 MTP 总预算从每 token 55242 字节被放大至 57456 字节。

修正先按池分配使用的 index-K mode resolver 确认模式；INT8 模式委托当前有效框架计费函数，保留工作区、page claim、层共享和 MTP 处理。既有 BF16 兼容分支保留，不修改存储格式、量化计算或服务环境变量。

固定实际安装源码及模型配置的主机侧方法重放复现旧差异；修正后 INT8 主模型/MTP 计费与原生一致，BF16、FP8 和非 HCU 分支结果保持不变，诊断进程没有初始化 GPU。该证据使用显式运行上下文替身，不代替公开 Hook 接线和服务重启验证。在当前 98560 token 容量对应的相同预算区间内，修正后的预计容量为 102464–102528 tokens/rank；实际值待重启测量。在线 GPQA 评测保持原部署，本修正尚未部署，整模型精度与性能不能归为本修正验证。额外 scale 存储和其余显存差异另行追踪。


## 2026-11-07 GLM main 整合的运行态差异复核

在独立 main 整合工作区保留上游新增能力，并核对在线 DTK 26.10 site 的实际源码。CT W4A8 SiLU 量化显式保留在线已验证的 `expect_m=-1`；两次 GEMM 的 expected_m 不变。KV 计费修复已通过源码方法重放与项目 lint，但尚未部署。RoPE BF16 canonical cache 和原生 kernel 分发虽已在候选代码中，当前在线 site 尚不包含；在线精度/性能结果不能直接作为最终 main 组合的验证。

在线 16 rank 的 MEM-only allocator 快照均存在各 76 个 2.25/2.375 MiB scale 分配，与 304 MiB 尾部保护一致；也存在各一个与 FP32/BF16 RoPE cache 大小吻合的分配。分配尺寸吻合尚不能代替张量地址绑定，启动阶段原生/候选对照仍待完成。MEM-only 导出造成约 36–40 秒请求处理停顿，该区间不能用于性能验收。


## GLM W4A8 KV 存储修复（2026-11-07）

本次使用 hcu-plugin-dev 流程，在已部署的 0.5.22.plugin 组合上处理三项明确差异。
INT8 index-K 预算与实际缓存模式使用同一个 resolver，保留 BF16 回退与 INT8 workspace 预算。
GLM 主注意力和 indexer 共享 BF16 canonical RoPE cache，保留已部署的 RoPE 算子分发，避免长期保留 FP32 cache 和 BF16 副本。
CT MoE 的紧凑 scale 仅限 GLM DSA、16 个本地 expert、4096/6144 输出通道及 HIPC/Marlin masked 布局；保留 scale/16、FP32 scale 和 W4A8 权重布局，其他组合继续保留尾部空间。

本次用户明确要求跳过组件对拍，直接进行整模型精度评测。因此，新增 scale 存储和 RoPE 组合的同输入数值、变输入 Graph 对拍标记为未执行，不能引用旧环境的组件结果作为本次通过依据。隔离部署保留原运行版本用于回退；启动、KV 容量及 GPQA 结果待实测记录。

启动检查发现旧候选直接引用的 torch.ops RoPE 符号未在 DTK26.10 组合中注册；本次存储修复因此不引入该分发修改，只统一 canonical cache dtype。


DTK26.10 隔离服务启动记录：D 端 16 rank 的实际预算 cell_size 为 55242 bytes/token，分配容量为 109440 tokens/rank（旧部署 98560，历史 DTK26.041 原生 113792）。模型对象清单确认主模型 150 个 MoE scale 的 storage bytes 等于 logical bytes，RoPE canonical cache 为 BF16、1048960×64，未保留 FP32 canonical cache。P 端实际服务容量为 4184256 tokens。紧凑 scale 的 16-expert 门控只覆盖本轮 D 布局；P 端 32-expert 布局仍保留原保护空间。

旧部署评测在切换时保留 192 个完整评分记录：177 正确、15 错误，准确率 92.1875%；剩余题目中止，不能作为完整 198 题成绩。修复版使用相同 198 题、temperature=1、top_p=0.95、seed=42、max_tokens=65536、并发32，完整精度仍待新结果。


### 后续基准与 main 整理

当前完整 GPQA 正在运行；固定版本的 GSM8K（1319 题、4-shot）、HumanEval（164 题、0-shot、pass@1）和 HMMT Nov 2025（30 题、0-shot）已准备，等待 GPQA 完整结束后依次执行。沿用 thinking、T=1、top_p=0.95、seed=42、65536 输出上限、并发32，每题一次生成。HumanEval 保持 EvalScope 的代码拼接、抽取和官方测试，执行端改为无网络、无宿主挂载、无 GPU 的独立 CPU 容器。数据来源与版本、运行状态保存在本次验收产物；不能将排队状态写成精度通过。

main 整理已同步正在评测的三个 KV 修复，并移除未部署的 raw torch.ops RoPE/MLA 拼接替换；已上线 JIT 拼接与 LightOp RoPE 保持原路径。main 现有其他变化仍须与固定 0.5.22.plugin 部署区分，当前整模型结果不自动代表 main 组合已验收。
## 2026-11-07 Phase 1 去重：fla×2 hook 退役 + W8A8 create_moe_runner 双注册收敛

**fla/GDN hook 退役（A1/A2）**：`hcu_sglang/__init__.py` 不再 import/注册
`layers/attention/fla/linear_attention.py` 与 `layernorm_gated.py`（合计 5 个
REPLACE 目标：chunk_delta_h.chunk_gated_delta_rule_fwd_h、chunk_o.chunk_fwd_o、
fused_recurrent...packed_decode、layernorm_gated._layer_norm_fwd、
gdn_triton.TritonGDNKernel.target_verify）。依据：adapter gdn_aiter 生产级路由已
承接 fwd_h/packed decode（官方 inplace_update 签名兼容），chunk_o/layernorm 上游
triton 即正确路径，target_verify 与前四项同族且已在组合栈验证窗口随整模块禁用
通过（247 tok/s / GSM8K 96%）。`*_source.py` 保留（tests/runtime/
fix_attention_models_gpu.py 直接对拍引用）；l2norm hook 属 #20 新迁移（vendor fast
path），不在本次退役范围。契约 `hcu_source_alignment_targets.json` 同步摘除 5
目标（636→631），新增 `tests/test_fla_gdn_hooks_removed.py` 钉死（入口不引用、
契约不列出、l2norm 保留三项断言）。

**W8A8 create_moe_runner 双注册修复**：w8a8_aiter 与 w8a8_lightop 原本对
W8A8Int8/W8A8FP8 两目标各自注册 AROUND（"Multiple AROUND hooks" 告警、隐式链序
依赖）。新增 `layers/quantization/w8a8_runner_dispatch.py` 单点注册：lightop 请求
时走 lightop 臂，否则 aiter 臂（两臂原有 guard 不变，均含 original 回退）；
两个臂模块移除 w8a8 目标的 create_moe_runner 注册，compressed 目标（原本就单
注册）留在 lightop。新增 `tests/test_w8a8_runner_dispatch.py` 5 项：AST 结构
（臂模块零注册、dispatcher 恰一次、compressed 留守）+ 行为（lightop 优先 /
aiter 回退，mock 臂隔离）。

**本地验证**：`python -m unittest tests.test_fla_gdn_hooks_removed
tests.test_w8a8_runner_dispatch -v` 8/8 通过；全量 L0 + unittest discover 见
提交记录。容器/GPU 组合 e2e 已跑（2026-11-07，host-c <debug-container>，GPU0,1 tp2，
官方 v0.5.22 baa9bef + adapter-das feat/l15 8692273 + 本分支 afef8ad 隔离 wheel）：
服务起服（prefill/decode/verify 图全捕获），create_moe_runner 双注册告警归零，
fla 族 plugin REPLACE 零注册、adapter gdn_aiter 接管日志确认；17×23=391、五言诗正确；
GSM8K 5-shot 200 题 96.5%（组合基线 96.0%）；8 并发×256tok 吞吐 324.6 tok/s
（2026-10-30 组合基线 247.2，不同 GPU 对/日期，方向性 +31%）；单流混合均值
20.3 tok/s、长输出 29.1（基线口径敏感，无回归信号）。

**附带修复（afef8ad）**：组合起服首跑在 prefill graph capture（num_tokens=2048）
崩溃，定位为 a4213fe 四崩修复#1（cu_seqlens_q 无条件走 varlen 入口）在 #20 重写
时被改为 layout 门控、#15 默认翻转后官方布局掉回 paged 入口丟 cu_seqlens_q 的
回归。已恢复无条件 varlen 路由（双布局 page_size 自适应）并补 layout-off 回归
测试（容器 3/3）。其余三项四崩修复核查：#2 已演进为 lightop 直连、#3 仍在、
#4 钩子已整体移除。

遗留（Phase 3 B5 域）：w8a8 apply 族 / compressed apply_weights、process_weights、
eplb、unquantized forward_cuda 仍各有 2 个 AROUND 同目标双挂（24 行告警），按
量化域裁决时同 create_moe_runner 模式收敛。

## 2026-11-07（二）遗留双注册收敛：6 组 AROUND 同目标双挂归一

Phase 1 遗留的组合栈 "Multiple AROUND hooks" 告警（6 目标 ×4 进程 = 24 行）全部收敛，模式与 create_moe_runner 相同（互斥臂→单点分发；非互斥臂→显式链式组合保持原栈序）：

- **w8a8 apply 族**（W8A8Int8/W8A8FP8MoEMethod.apply）：`w8a8_runner_dispatch` 增 apply 分发（`_uses_lightop_runner` 判 lightop 臂，否则 aiter 臂）；两臂模块去注册。
- **compressed apply_weights**（CompressedTensorsW8A8Fp8MoE.apply_weights）：同上分发（lightop `around_compressed_apply` vs aiter `around_apply_compressed_fp8`）。
- **compressed process_weights_after_loading**：非互斥——deepep 臂（legacy channel-fp8 deepgemm 权重准备）+ lightop 臂（channelwise lightop 重打包）都可能在 original 后生效；dispatcher 显式链 `lightop(deepep(original))` 保持原注册序（lightop 后注册=外层）。注册从 `w8a8_lightop` 与 `layers/moe/deepep_fp8` 移除。
- **UnquantizedFusedMoEMethod.forward_cuda**：新 `unquantized_moe_dispatch`（marlin `_enabled()` 优先，否则 aiter 臂）；`unquantized_aiter`/`unquantized_marlin` 去 forward_cuda 注册（后者保留 process_weights 单注册）。
- **handle_eplb_and_dispatch**：新 `eplb/hook_dispatch` 显式链 `placement(integration(original))` 保持原栈序（两臂是不同的独立校验：load_aware 前置条件 + locality_fair 静态派发约束）；integration/placement 去 target 注册，插件入口接线。

**已知未动（PD 配置才激活，本锚点不可验证，盲改违组合验证纪律）**：disagg 族 3 目标静态双注册（`CommonKVManager.get_mha_kv_ptrs_with_pp`、`PrefillBootstrapQueue.__init__`、`setup_state_kv_args`）与 `ServerArgs.add_cli_args` 双 AFTER——待 PD/EPLB 组合窗口按同模式收敛。`add_cli_args` 为 AFTER×2（注册表不告警），语义为两段 CLI 参数追加，合并前需验证 argparse 去重行为。

测试：`test_w8a8_runner_dispatch` 扩至 9 项（apply 分发、compressed apply 分发、compressed process 链序 lightop→deepep→original、臂零共享注册）；新增 `test_unquantized_moe_dispatch` 3 项、`test_eplb_hook_dispatch` 2 项（链序 placement→integration→original + 单注册钉死）。容器 e2e 验证见后补记录。

## 2026-11-07（三）双注册收敛 e2e 验收 + 134 tok/s 异常排查定案

**告警归零**：6d38aae 起服（GPU0,1 tp2，同 v5 MTP 配方）"Multiple AROUND hooks" **0 行**（原 24 行）；17×23=391、五言诗正确；GSM8K 5-shot 200 题 **96.5%**（与 afef8ad 一致）。

**134 tok/s 异常排查（已定案为服务器进程态，非代码非硬件）**：双注册收敛 build 首轮 8 并发仅 134.7/134.2 tok/s（上午 afef8ad 同配置 324.6）。三方同时段对照：A=6d38aae@GPU0,1（重启后）**516.8**、B=afef8ad@GPU2,3 **510.6**、C=6d38aae@GPU4,5 **509.2**——同代码跨卡对、同卡对前后代码全部 ±1.5% 内一致。结论：134 是当日多基准并发混跑后留下的进程态劣化（重启即愈），**代码无回归**；上午 324.6 亦偏低（JIT 缓存冷的首个 boot），第二轮 warm cache 后全栈 ~510-517。教训入库：**同服务器跨窗口 perf 数字不可直比，A/B 必须同窗口双服并跑**（本轮 B/C 对照法）。

**验收汇总（6d38aae）**：起服全图捕获 ✓；AROUND 双挂告警 24→0 ✓；正确性冒烟 ✓；GSM8K 96.5% ✓；8 并发×256tok 516.8 tok/s（同窗口 afef8ad 基线 510.6，+1.2% 噪声内）✓。

## 2026-11-05 DeepSeek MoE 捕获期双流在 HCU 上关闭

完成模块/行为：`hcu_sglang/models/deepseek/deepseek_v2/methods/moe.py` 的 `forward` 在进入 `forward_normal_dual_stream` 的条件中增加 `not C._is_hcu`。HCU 上 CUDA Graph 捕获期不再把 shared experts 放到 `alt_stream`，改走单流 `forward_normal`；非 HCU 平台、eager 模式、`alt_stream is None` 以及已有的 breakable graph 分支行为不变。attention 与 indexer 的 `alt_stream` 不变。

问题来源：官方 sglang 上 adapter 的 `moe_dualstream_gate` 只作用于上游 `DeepseekV2MoE.forward` 这个函数对象（早期为文本补丁，现为运行时换绑，判据 `torch.version.hip`）。plugin 的 REPLACE 钩子替换了整个 `forward`，adapter 的门就不生效了。DTK 上捕获的跨流 MoE 在 replay 时结果错误：eager 正确，decode graph 首 token 正确，之后全是乱码。本修复让 plugin 自带同一个平台门，不再依赖 adapter 对上游函数的适配。

实际验证（HY4 W4A8，单机 TP8，官方 sglang v0.5.22 baa9bef + adapter-das 1a5ff5c + 本仓 2edc8bc，`--disable-prefill-cuda-graph`）：
- 修复前 decode graph 下 chat 探针输出乱码。
- 修复后 chat 探针 3/3 命中，gsm8k 前 10 题 10/10。
- 对照实验：只关 MoE `alt_stream`、保留 attention/indexer 的 `alt_stream`，结果同样正确，说明问题只在 MoE 跨流。

未验证模式：
- prefill graph：开启后输出仍然错误，plugin 关闭时也错，与本修复无关，单独追查。
- PD、DP attention、DeepEP、其他 DeepSeek 系模型、多机。
- 修复前后的 decode 性能 A/B。

已知限制与下一步：
- 本门在 HCU 上放弃了捕获期 shared experts 与 routed experts 的流间重叠。DTK 修复跨流 graph replay 后可以去掉。
- 本次组合验证还依赖：
  - adapter-das 同批 PR（platform_seam、sparse FlashMLA 分块、paged MQA 调度表用 lightop 规划器、HYV4 CT scale 命名、weak_ref torch 路由）；
  - 尚未入库的 `jit_overlay` 问题：与官方一致的影子文件会遮蔽 adapter 的 JIT 补丁，单独处理。

## 2026-11-10 官方 SGLang 0.5.22 上的 GLM-5.3 W4A8 PP + LayerSplit

官方 `release/v0.5.22` 的 DSA 参数检查会拒绝 PP>1 与 LayerSplit 的组合。
plugin 在官方 `handle_model_specific_adjustments` Hook 上仅替换 HCU 的
这一处分支，继续检查 DSA prefill、CP、Mooncake 和 HiCache L3 的约束。
此路径依赖 adapter 的 `rewrite_resolution_function` 来保留已生效的
元数据适配。

P/D 接线补齐 prefill 的跨 PP stage 请求准入和传输完成状态同步、外部 KV
状态初始化，以及 Fake KV warmup 的可选参数兼容。首层 KV 预取按当前 PP
stage 与 forward batch 初始化。INT8 index-K 只为活动索引层分配持久缓存，
并将反量化 workspace 和页 claim 计入容量。历史 KV 读取、CT 权重布局、
DeepEP 事件所属 dispatcher 和 GLM CT EAGLE 采样沿用已核对的 HCU 路径。

节点组合使用官方 `baa9befa`，P=PP2/TP8/CP8/EP8，D=TP16/DP16/EP16，
保留 W4A8、FP8 KV 与 EAGLE。GPQA Diamond 为 181/198，HMMT Nov25 为
25/30，HumanEval pass@1 为 162/164。分数对应合并功能修复及整理变更的
节点快照。当前 PR 在最新主线上的验证范围是本地检查与接口对照，未在新
主线组合重跑 GPU 全量 profile 或精度评测。


## 2026-11-08 P/D 状态协议 helper 单源整理

用途与范围：以 plugin `82b8609bff361a70a215e1a1b6a6e7db46644139` 为基线，
在 `refactor/pd-state-layout` 分支整理两个无设备算子依赖的 Python 协议函数。

- 新增 `hcu_sglang/disagg/state_layout.py`，统一 `pack_state_types` 与
  `resolve_state_component_dst_index`；`protocol.py` 和 `utils.py` 保留原公开导入入口。
- 函数体及 future annotations 保持原样；类型按出现顺序匹配、空目标类型回退、异常内容均保留。
  两处 `unpack_state_types` 的枚举来源不同，继续分别维护。
- 框架 `_NATIVE` 绑定、worker 的 globals、Mooncake 注册和设备调用不在本次提交范围。
  不引入新测试。此变更影响共用 P/D 协议入口，不将其限定为 GLM5.3 私有代码。
- 修改前对照部署目录中的 protocol/utils 源文件，两者与基线逐字节一致；
  这只证明磁盘源文件对应关系，不代表在线进程已加载该版本。
- 本地静态核对：抽取的函数 AST 与两处原定义一致；除删除定义及新增导入外，
  原模块 AST 不变；三个 Python 文件语法检查通过。按质量门禁固定的 Ruff 0.12.1
  执行 `ruff check --isolated --ignore-noqa --select E9,F63,F7,F82`，零诊断。
- 尚未部署、运行设备/Graph 或执行整模型验证；本记录不构成 GLM5.3 W4A8 完整调用链对齐结论。

本轮排除已有 PR 覆盖的工作：plugin [#25](https://github.com/HYGON-AI/sglang-plugin-das/pull/25)
承接 FLA/GDN hook 退役及 W8A8、unquantized、EPLB 分发收敛；adapter
[#61](https://github.com/HYGON-AI/adapter-das/pull/61) 承接 fused-add RMSNorm storage 语义修复。
截至本次核对两项均为 OPEN；后续基于实际合并结果处理剩余差异，不重复实现，也不将未合并代码记入 main。

补充检查：Python 3.12 下 L0 通过（676 个 Python 文件、8 个 Skill、零错误）；
导览重建与快照检查、`git diff --check` 通过。导览首页可打开，后续浏览器交互连续超时，
本轮文档阅读交互与窄屏截图未验收。未提交、未推送。


## 2026-11-08 P/D utils 中已被框架绑定覆盖的定义清理

用途：消除同一文件中“先定义一套实现，末尾又换成框架实现”造成的职责歧义。
承接前一项 `refactor/pd-state-layout`，基线仍为 plugin `82b8609bff361a70a215e1a1b6a6e7db46644139`。

本次删除 `hcu_sglang/disagg/utils.py` 中 30 个被末尾 `_NATIVE` 同名赋值覆盖的旧函数体，
合计 781 行定义内容。末尾公开别名、导入位置、Hook 注册、`_SOURCE_SETUP_STATE_KV_ARGS`
捕获与 wrapper 保持原样；调用者继续使用既有框架绑定。

删除的定义按职责分组：

| 职责 | 已被覆盖的旧定义 |
|---|---|
| 轮询与同步 | `pp_sync_polls`、`poll_and_all_reduce_pp`、`poll_and_all_reduce_prefill_pp`、`_poll_with_failure_injection`、`_poll_with_failure_injection_pp`、`_is_fake_transfer`、`_apply_metadata_gate`、`_all_reduce_polls`、`poll_and_all_reduce`、`poll_and_all_reduce_attn_cp_tp_group`、`poll_and_all_reduce_with_staging` |
| 调度与元数据 | `get_dsa_seed_metadata_dim`、`get_qsa_pending_state_indices`、`unified_memory_disagg_move_gate` |
| CP 与 Mamba 元信息 | `_get_cp_rank_page_bounds`、`filter_kv_indices_for_cp_rank`、`is_mla_backend`、`should_send_replicated_state`、`compute_mamba_state_slice_blocks`、`compute_mamba_state_slice_byte_blocks` |
| 传输条目与状态布局 | `is_elided_entry`、`build_transfer_entry_pairs`、`resolve_dcp_dst_entry_indices`、`build_staging_slot_metadata`、`slice_dsa_tail_dst_ptrs_for_pp`、`build_dsa_tail_transfer_blocks`、`get_kv_transfer_buf_infos` |
| 请求终止判定 | `prepare_abort`、`is_unadmitted_reject`、`is_aborted` |

删除前逐项确认：无装饰器，默认值仅为常量，使用 future annotations；
从旧定义到末尾覆盖赋值之间，没有读取该旧函数的模块执行表达式或类体初始化表达式。
删除后 AST 对照确认，除此之外模块保持不变；所有保留定义（含同名 overload 与两个
`setup_state_kv_args`）按定义顺序完整比对通过。

类定义、`get_kv_class` 的 overload 家族、插件自有 hidden/state/metadata 实现继续保留。
源文件中出现设备操作不代表这些旧函数体是当前执行路径；本次只移除被覆盖的文本，
没有替换任何现有设备算子、参数布局或通信实现。涉及循环导入、动态反射和实际服务的
行为未在设备环境复验，静态一致性不作为完整调用链对齐或整模型精度验收。

此项覆盖所有使用该 P/D 入口的模型；没有改其他模型的算法或量化方案。
#25/#61 覆盖项继续排除；#24 的 P/D serving 文件也未修改。
本次不新增单测、不运行整模型评测、不变更在线容器；验证按本项目 CI 的 lint 配置执行。

本批实际检查：Ruff 0.12.1（CI 的 E9/F63/F7/F82 规则）零诊断；修改 Python 文件语法、
L0（676 个 Python 文件、8 个 Skill、零错误）、导览快照和 `git diff --check` 通过。
浏览器重新建立导览页仍超时，阅读交互与窄屏截图继续标为未验证。未提交、未推送、未部署。


## 2026-11-08 P/D 与缓存工具的框架重复副本清理

用途与范围：继续 `refactor/pd-state-layout` 的纯源码冗余清理，保留框架现有绑定与插件注册；
不改变量化、设备调用、KV 算法或通信顺序。此前删除的 30 个函数之外，本批再删除 22 个
被末尾 `_NATIVE` 同名赋值覆盖的定义，合计 270 行定义内容；另清理 `get_kv_class` 的
旧实现与五项 overload 声明，97 行定义内容加 5 行装饰器。

| 文件 | 本批删除 | 继续保留的职责 |
|---|---|---|
| `hcu_sglang/disagg/utils.py` | `DisaggregationMode`、`ReqToMetadataIdxAllocator`、`TransferBackend`、`KVClassType` 四个旧类，共 45 行 | 公开框架别名；插件 hidden pool、metadata、状态布局、源码捕获与注册 |
| `hcu_sglang/disagg/decode.py` | `_bootstrap_addr`、`_bind_root_prefix`、`_generate_fake_prefill_handoff_output_id` 三个旧函数，共 28 行 | DecodeRequest 替换；原类方法捕获；decode 队列和 scheduler 的插件 Hook |
| `hcu_sglang/mem_cache/common.py` | `RetractionBackup` 旧类和 14 个旧函数，共 197 行 | 框架公共别名；插件 suffix、SWA、prefix match、checkpoint、release 与清理接入 |

缓存文件删除的旧函数为 `kv_to_page_indices`、`kv_to_page_num`、`page_align_floor`、
`coalesce_ranges`、`free_kv_row_segments`、`touch_waiting_prefix`、`evict_from_tree_cache`、
`_evict_until_allocatable`、`dsv4_needs_rebootstrap`、`backup_kv_cache`、`restore_kv_cache`、
`discard_kv_cache_backup`、`_release_overallocated_kv_indices`、`available_and_evictable_str`。
它们的公开名称和末尾框架别名仍存在；删除的是前面的副本定义。

逐项检查旧定义到覆盖赋值之间的模块与类体执行表达式，没有提前读取；除单独核对的 overload 家族外，函数没有装饰器或
非字面量默认值，三个模块均使用 future annotations。删除的类仅使用普通类、标准 Enum
或 NamedTuple 结构，无自定义 metaclass 或注册装饰器。导入、顶层赋值、原别名顺序及
`register_hooks` 的 AST 均保持一致；其余代码 AST 与本批修改前一致。

全仓扫描还区分了以下必须保留的情况：

- `decode.py` 的五个类在重绑定前将方法存入 `_METHODS`；这些载体类继续保留，不能整类删除。
- `get_kv_class` 的类型边界已另行核对并清理：公开绑定仍为 `_NATIVE.get_kv_class`；
  Python 3.12 标准库 `typing.get_overloads` 按传入函数的 `__module__` 和 `__qualname__`
  查询，不使用被覆盖的插件函数记录。仓内无旧私有重载表消费者；有意停止创建插件
  旧函数的私有 typing 注册项，框架公开函数与其重载查询保持原绑定。
- DeepEP 的数据载体、配置与枚举，以及 V4 MHC 的类型组合继续保留；仅有末尾同名绑定不足以证明可删除。
- adapter 仓库本次扫描没有找到“顶层同名定义随后被外部模块同名属性直接覆盖”的候选；这不是全仓无重复的结论。

本批检查限于静态绑定、语法和项目 lint；没有加载或替换在线模块，也没有把它记为算子
调用链、循环导入/反射行为或整模型验证通过。#25/#61 覆盖项保持排除；没有新增测试。

本批交付检查：修改的 Python 文件语法、剩余模块 AST 对照、Ruff 0.12.1（CI 规则）和
L0（676 个 Python 文件、8 个 Skill、零错误）通过；导览已重建并检查快照，
`git diff --check` 通过。浏览器此前超时的问题尚未恢复，导览交互及窄屏验收仍未完成。
改动仍在本地隔离分支，未提交、未推送、未部署。


## 2026-11-08 P/D MHA 全局层元数据单源

用途：将 `disaggregation.py` 与 `disagg/transport_common.py` 中重复的层类型筛选、
全局 full-attention 层 ID 推导收敛到 `disagg/state_layout.py`。
公共函数接收原 manager 与 start_layer；原两个嵌套函数的函数体保持不变，
仅将闭包 self 显式传入并改名为 manager。两处调用者各自的 PP/MTP 指针选择分支保留。

修改前两份 helper AST 相同；与指定四节点环境中验证节点 B 的文档部署目录对应 helper
也一致（两端使用 Python 3.12 解析，避免跨 Python AST 字段差异）。这只是磁盘来源绑定，
不证明在线进程的实际导入，也不外推完整 P/D 运行验证。

`transport_common.py` 在现有 `globals().update` 之后绑定公共模块，避免该新别名被框架
符号覆盖；没有改其现有动态导入。plugin #24 对该文件的显式导入改动保持由原 PR 承接。
公共模块仅依赖 builtins 与 future annotations，不引入设备库、缓存或新的 Hook。

静态检查确认：除移除嵌套 helper、增加公共模块导入和显式传入原两个闭包值外，
调用者 AST 不变；公共函数体与原 helper 的 AST 在参数重命名后相同。
CI 等价 Ruff 0.12.1 使用 `E9,F63,F7,F82` 与实际 changed-line 过滤，本次变更行零诊断；
整个 transport 文件仍有 51 项原有动态导入符号诊断，均不在变更行，未新增 noqa 或顺带改写。
语法检查通过；未新增或运行单测，未部署或进行算子/整模型验收。

本轮导览验收补齐：重置浏览器会话后，实际检查搜索结果、文档阅读、最新章节跳转、
桌面截图及 390px 窄屏截图；窄屏正文正常换行且无页面横向溢出，临时视口已恢复。
此前各节的浏览器超时记录保留为当时状态，此项现在已完成。源码清理已提交为
`c87abfb` 并推送至 fork 的 `refactor/pd-state-layout`；尚未部署，GitHub CI 另行跟进。


## 2026-11-10 Plugin #27 变基与 P/D 元数据复核

以已合入 #38 的 plugin `main`（`301e714f`）为基线。变基时合并开发记录并重建导览，
`transport_common.py` 沿用主线的显式导入。#38 涉及的 19 个运行时文件中，18 个
逐字节相同，唯一交集中的 Fake KV warmup 和 Hook 注册通过 AST 对照。

在原测试容器的隔离 CPU 进程中，使用官方 SGLang 0.5.22（`baa9befa`）、
adapter `2536f546` 和原 GLM-5.3 W4A8 配方，对照主线和去重后的运行时代码。
用归档的 `history4096` 请求和 D 端 rank 8 的实际 KV 位置回放。传输地址使用相同的
固定占位值，两版实际 Mooncake Hook 向两个 PP stage 产生的注册帧（各 23 帧）和
请求帧（各 11 帧）逐字节相同，覆盖 64 个 KV 页、78 个主模型层和 21 个 DSA 索引层。

两版解析出的 P/D 参数和 13 项相关 Hook 绑定一致。P 为 PP2/TP8/CP8/EP8，两段层范围
为 `[0, 39)` 和 `[39, 78)`，16 个 rank 的 LayerSplit 归属及两段 DSA 索引层切片一致。
PP 请求准入、传输完成与失败的状态同步，以及 Fake KV warmup 均通过回放。
D 为 TP16/DP16/EP16，保持 EAGLE 与 FP8 KV。

历史 GPU 抓取另行复核，两次运行中 P 端各 16 个 rank 抓取的选定层 KV 字节分别与
各自 D 端收到的字节相符。本轮验证覆盖参数、Hook 和元数据，GPU forward、Graph
重放及整模型精度未在变基后的提交上重新执行。
## 2026-11-10 HY4 compressed-tensors W4A8 接入 slimquant_w4a8_marlin

HY4 preview 的 compressed-tensors checkpoint 是混合格式：routed experts 为
pack-quantized INT4 channel 权重，indexer `wk`/`wq_b`、MLA、shared experts 与
首层 dense MLP 为 int-quantized INT8 channel 权重，激活均为 INT8 per-token
dynamic。原 `slimquant_w4a8_marlin` 的 CT 分支要求所有 group 都是 INT4，
遇到 INT8 group 返回 None，官方 `_verify_quantization` 报 quantization
method 不匹配；`slimquant_marlin` 只认顶层 `int-quantized`，对该 checkpoint
静默退回 compressed-tensors，MoE 仍走 W4A16 Triton。

改动：
- `SlimQuantW4A8Int8MarlinConfig._supports_compressed_config`：每个 group 为
  4/8 bit channel 对称静态权重 + INT8 per-token dynamic 激活，4 bit 为
  pack-quantized、8 bit 为 int-quantized（group 级 `format` 优先于顶层），
  至少一个 INT4 group。全 INT4 checkpoint 仍满足，行为不变。
- `from_config`：HYV4 架构的 CT checkpoint，或任意含 INT8 group 的 CT
  checkpoint，设 `checkpoint_format=hy4_compressed_tensors_w4a8`，
  `linear_targets` 取所有 INT8 group 的 targets；含 INT8 group 但非 HYV4 时
  明确报错。
- `get_quant_method`：`linear_targets` 非空时，命中的 Linear 走 W8A8 int8，
  其余走 BF16，不再把 INT4 以外的 Linear 一律当 W8A8。
- `normalize_checkpoint_weights`：CT 以 `q + 8` 存储且偶数 K 在低 nibble、
  scale 为真实 per-channel scale；lightop/legacy W4A8 约定为有符号补码、
  偶数 K 在高 nibble、scale/16。转换在 TP/EP 切分之后执行，每个 rank 只转
  自己的分片。Marlin、Triton、Aiter 三个 MoE 方法的
  `process_weights_after_loading` 开头调用。
- registry 的 Lazy 包装：官方 `QUANTIZATION_METHODS` 登记的是
  `LazySlimQuantW4A8Int8MarlinConfig`，CT 且用户显式选
  `slimquant_w4a8_marlin` 时转调真实 Config 的 override，否则上面的校验不会
  被调用。
- `hcu_sglang/models/hunyuan_v4.py`：`HYV4ForCausalLM.__init__` 的 AROUND
  在 `slimquant_w4a8_marlin` 但 checkpoint_format 不符时报错；`load_weights`
  的 AROUND 丢弃 `*.weight_shape`，`*.weight_packed` 去掉 `_packed` 后缀并按
  INT8 view，非 `.mlp.experts.` 的 INT32 2D 张量报错。

验证（S1，gfx938，官方 `baa9befa` + adapter + 本分支，HY4 preview
`Hy4-preview-Channel-INT4-w4a8`，TP8，decode graph 开、prefill graph 关）：
- 8 个 rank 均 `selected_moe_method=SlimQuantW4A8Int8MarlinMoEMethod
  resolved_backend=lightop`，加载 51.46 GB/卡。
- chat 3/3；gsm8k 0-shot 200 题 193/200（W4A16 Triton 同配置 194/200），
  用时 598s（W4A16 为 3364s）。
- prefill profile（8k chunk）MoE GEMM 由约 12.3s/步降到约 0.47s/步
  （同时合入 adapter meta_size 修复后的数字）。

已知限制：
- HY4 config 的 `swiglu_limit=10.0` 在 lightop
  `fused_experts_impl_w4a8_marlin` 中没有对应参数，marlin 路径不做 clamp；
  gsm8k 未见掉点，长输出与其他评测未验。
- 未覆盖 MTP（`hunyuan_v4_nextn`）、DeepEP/EP、prefill graph、PD。

## 2026-11-11 DeepEP clean_buffer 显式传递 top-k

本次基线为 `9543829be6177e4261a2a3902fb6762e5602b881`，起始工作区干净。
`hcu_sglang/layers/moe/deepep_current.py` 的 `DeepEPBuffer.clean_buffer`
向 `clean_low_latency_buffer` 增加 `num_topk=state.num_topk`。
按仓库约定补充本记录并重建离线导览。

在用户指定的 `<plugin-container>` 容器（Python 3.10.12，已安装
SGLang `0.5.18+dtk2604.torch2110.2610211227.g414c32`）运行：

- `python3 ci/l0_gate.py`：通过，检查 697 个 Python 文件、8 个 Skill。
- `python3 -m unittest discover -s tests -v`：运行 218 项，报告 11 处失败、
  13 项跳过。失败包括 CLI 的 `field_names` 导入、quant_ops 来源哈希、
  DSA Indexer AST 哈希及 slimquant_w4a8_marlin AST 哈希不一致；本次未修改这些模块或合同。
- `PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 tests/runtime/deepep_current.py -v`：4/4 通过。
- 同样设置 PYTHONPATH 运行 `tests/runtime/deepep_graph_cpu.py -v`：
  `setUpClass` 因已安装 SGLang 缺少 `arg_utils.is_record` 报 ImportError，0 项执行。
- 提取本次实际 `clean_buffer` 方法进行调用检查：低延迟分支准确传递
  `(128, 7168, 256, num_topk=8)`，非低延迟分支不调用清理方法，通过。

日志位于 ignored 目录 `artifacts/clean-buffer-num-topk-20261111/`。
以上是 CPU/接口检查，未验证 GPU 通信内核、真实模型生成或多卡 Graph。
远端托管 Quality Gate 未触发，本次执行本地 CI 配方。
## HY3 Channel FP8 与 NEXTN 适配（SGLang 0.5.22）

### 改动范围

- HY3 主模型和 NEXTN 使用方法 Hook，内部组件仍实例化官方类；调整 FFN 通信边界，并为 NEXTN 使用独立的 `layer_stack`。模型 Hook 目标仅包含 HY3 两个类，保留 HY4 等其他模型的注册条目。
- Channel FP8 的旧版 grouped GEMM 路径显式向 adapter 请求 `quant_group_size=0`；两处 masked DeepGEMM 调用前将 scale 转为连续布局。公共 FP8 路径不限定模型名称，不能据 HY3 通过推断其他模型通过。
- 融合 RMSNorm/RoPE 后恢复 Q 的二维形状，补齐两处 JIT 宏兼容；保留 main 已有的 HIP RoPE 实现。
- EXTEND 输出按本轮实际输入长度 `_original_num_tokens` 裁剪，避免把已缓存前缀计入输出，修复缓存命中后的 NEXTN 负尺寸问题。

### 验证结果

- 2026-11-11 组合验证：官方 SGLang `baa9befa`、plugin `3eb48a8`、adapter `9e616cc`；DTK 26.10、Python 3.12、Torch 2.11。HY3 Channel FP8 在 TP8 / attention DP8、DeepEP、FA3、E4M3 KV、NEXTN 2/1/3 下完成启动，基础问答 4/4 正确且正常结束。静态显存比例为 0.70，prefill Graph 档位为 64/128/256/512/1024，decode 最大 batch 为 16。
- 固定 GSM8K 5-shot 200 题：数值答案正确 197/200，正确且正常结束 196/200，1 题达到 2048-token 上限，0 请求错误。与旧 plugin 分支 `e05a1cd` 的相同样本相比，200/200 完整文本、数值答案和结束原因一致；对照对象不是 sglang-das 0.5.18。
- NEXTN 缓存回归共 128 次请求完整返回，未复现负尺寸 `-64` 或服务退出。合成 token 输入的冷、热缓存完整输出仍有差异，原因未定位；这不等于模型准确率下降，也不能记作数值一致性通过。
- HY3 方法 Hook 7 项、实际模块缓存裁剪 3 项、DeepEP 分发 5 项通过。DeepEP FP8 6/7 通过，其中 GPU scatter/gather 最大绝对误差为 0；剩余为 main 已存在的 `_fp8_max` 全局符号检查失败。
- CPU 全量 unittest：候选分支 217 项、原 main `9543829` 210 项；同条件均为 82 failures、7 errors、17 skipped，失败和错误节点集合无新增。已有失败涉及历史来源快照、缺少外部输入与运行时导入；全量测试未通过。L0、导览快照和 `git diff --check` 通过。

### 依赖与限制

Channel FP8 依赖配套 adapter 的 DeepEP 量化粒度透传。上述环境还使用部署目录中的 DeepGEMM v4 兼容扩展，该扩展不在两仓提交内；AITER custom all-reduce 初始化存在回退警告，通信后端未验收。公共 ForwardBatch、FP8 路径改动尚无 HY4 回归证据。

早期 0.9 显存配方曾 OOM，8 并发曾出现 NEXTN padding 失败，未按这两个原始配方复验。环境变量治理、与 sglang-das 0.5.18 的同条件性能和精度对照仍未完成。上述模型结果不能代替这些验收项。
## 2026-11-12 PR #41 的评审修复与变基后验收边界

本轮将 PR 变基到 plugin main `b7d4356`，保留该基线的 DeepEP clean-buffer top-k 与 nightly wheel 变更。`architecture.html` 的冲突通过 `tools/build_guide.py` 从合并后的源文档重新生成。四个 MQA 运行时修改文件与旧 PR head `d557ddd` 逐字节一致；本轮没有改变 LightOp API、分组门控、默认配置、索引顺序或量化语义。

按 reviewer 点名的范围增加 `tests/test_mqa_request_split.py`，直接加载零依赖规划器，不导入框架或设备库。九项 CPU 测试通过，覆盖空输入和全零 Q、单请求、部分分组优于两种极端划分、阈值相等时保留更多分组、完整切片回退、零 Q 请求跨 K 边界与两端裁剪、一字节预算的逐行分块、零预算和非法长度/阈值。它们验证规划与坐标，不代表 native kernel、Graph 或整模型通过。

提交前按 CI 的 Ruff 0.12.1 E9/F63/F7/F82（ignore-noqa）规则检查全部 PR Python 文件，并执行语法、L0、导览重建与 `--check`、`git diff --check`。GitHub CI 独立记录结果；没有在本机运行完整测试套件。

变基后完整组合的真机重验明确为 **pending**，由 [#47](https://github.com/HYGON-AI/sglang-plugin-das/issues/47) 记录两 PR 的提交、实际安装库与输入绑定，以及全部实际工作 rank 的调用链、小样本 logits/消费者对照和 P0/P1 延迟接受条件。历史 `glm5.3-mqa-validation-20261111.json` 保留原有来源和 frozen #27/#62 组合边界，未改为当前 head 已通过；历史 HMMT/HumanEval 差异仍未归因。

本轮浏览器截图、交互与窄屏复核未执行：浏览器工具的 URL 安全策略拒绝 `file://` 协议。已执行导览重建与快照检查，未将结构检查记作截图验收。
## 2026-11-12 PD prefill inflight 队列 rank 一致性

**问题来源**：输入为 `prefill-consensus-fix.patch`（来源目录 `zhongxing/zombie-process`），对方基线为 `sglang/srt/disaggregation/prefill.py`。该路径的上下文只存在于本仓扩展后的 `hcu_sglang/disagg/prefill.py`（`external_kv_cleanup_done`、`_all_reduce_polls`、`FAKE_BOOTSTRAP_HOST` 均为本仓自有符号），因此按路径映射落到本仓，不进入 sglang-das 的 `disaggregation/prefill.py`。

**改动范围**：仅 `hcu_sglang/disagg/prefill.py`，共 5 处。

- `process_batch_result_disagg_prefill` 的 external KV 清理分支：队列入队不再依赖 rank 本地的 `cleanup_done`，改为一律入队。
- `process_batch_result_disagg_prefill` 的 abort 分支：`bootstrap_host == FAKE_BOOTSTRAP_HOST` 时先调用 `req.disagg_kv_sender.abort()`，让假 sender 从 `WaitingForInput` 进入 Failed，避免 abort 落在 forward 期间时永久滞留。
- `process_disagg_prefill_inflight_queue` 的 poll 循环：`external_kv_cleanup_done and external_kv_response_sent` 的请求直接判 done，不再走 sender poll。
- `process_disagg_prefill_inflight_queue` 的循环之后：done/undone 划分改为 TP、CP 两组各一次 `_all_reduce_polls` MIN 汇总；按 RID 累计超过 60 秒未清理的请求每分钟告警一次；`rank_consensus_checker.assert_same` 记录 done/kept 数量。
- `handle_bootstrap_failure`：入队同样不再依赖 `cleanup_done`，去掉已被消费的返回值。

同时把 `handle_bootstrap_failure` 中不再使用的 `cleanup_done` 局部变量删除，避免未使用变量告警。

**实际验证（本机，Windows / Python 3.14，无 torch、无 sglang、无 HCU）**：

- `python -m py_compile hcu_sglang/disagg/prefill.py` 通过。
- 新增 `tests/test_pd_prefill_inflight_consensus.py`，9 项 AST 结构契约全部通过：导入来源、TP/CP 两次汇总、汇总位置在 poll 循环之后、done 集合由汇总结果重建、已回包请求提前出队、两处入队不依赖 `cleanup_done`、假 sender abort 在入队之前、告警限频。
- 全量 `python -m unittest discover -s tests`：本次改动前后同为 80 failures / 31 errors / 16 skipped（改动前 202 项，改动后 211 项）。属既存失败，与本次改动无关，未逐项归因。
- `python ci/l0_gate.py` 失败于 `plans/hcu-runtime-target-closure-20261105.csv` 快照过期；stash 本次改动后复现相同结果，确认为既存问题，未重建快照。

**未验证项**：

- 未在真实 PD 分离拓扑上运行。多 rank 下队列长度是否已先一致（all_reduce 要求各 rank 长度相同，否则会 hang 或报错而非修复）未经运行时确认。
- 未复现原始症状（`POST /flush_cache` 返回 400、`#inflight-req` 只增不减）。
- 未跑 `test_zombie_inflight.py` 压测流程。
- 未验证 `rank_consensus_checker` 在未开启 `SGLANG_ENABLE_RANK_CONSENSUS_CHECKER` 时的行为（按实现为 no-op）。
- `_inflight_held_since` 采用首次访问惰性初始化，未在 `init_disaggregation` 中预置；与 `no-getattr-defensive` 风格建议不一致，保留原 patch 写法。

**与健康探针改动的关系**：同目录 `修改方案.md` 的改动 A/B/C 处理 `health_generate` 超时不下发 abort、以及 scheduler 忙时丢弃探针 abort 的问题，本次 patch 不包含；本次只处理 inflight 队列的 rank 一致性与假 sender 回收。两者互补，不能互相替代。

## 2026-11-04 HCU MHA KV 单流构造试验

**用途与范围**：在 gfx936、Qwen3.8-27B BF16、TP2、decode full CUDA Graph、batch=1 的既有组合上，试验让 HCU MHA pool 的 K/V 写入共用当前计算流。保留 adapter 的 CUDA 平台语义、GDN 辅助投影流及 HCU K/V 页布局，不改官方 SGLang 源码。

### 实现与回退

- `HCUMHATokenToKVPool.__init__` 在调用有效父类构造前将 `enable_alt_stream` 设为 `False`，让 `alt_stream=None`，复用现有 `_store_kv_layer` 的顺序 K/V 写入分支。沿已有 pool-class AROUND 注册入口接入，没有新增 Hook target。
- 当前为该 HCU pool 类的构造策略，不是已发布的独立 CLI/环境开关；K/V 仍为两次写入，不是融合成单 kernel。
- 回退为撤销此次构造覆盖并重启服务、重新 capture Graph；不改全局 `is_cuda/is_hip`，也不切换 HCU KV 布局。
- 基线：official `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `c43693f3621c98a14c6ad65601400bc3b2b7d1f1`、plugin `0aa4114d9f7a170b658e87310190a2f824c8b6e8` 加本次未提交变更。

### 实际验证

- [GPU 回归脚本](../tests/runtime/hcu_mha_single_stream_gpu.py)：原实现的显式 `enable_alt_stream=True` 反例失败；修改后两个测试通过。使用真实构造器和公共 `set_kv_buffer`，覆盖不同 K/V head_dim、空输入、页边界及 padding slot、未写层不变，以及改变 slot/K/V 内容后的两次 Graph replay；K/V 对独立物理布局参考逐元素一致。
- TP2 完整服务：三道文本问答的答案、模型身份和正常结束均通过；两 rank 各记录 31 次 Graph launch。
- 相同 1024 输入 / 32 输出、单并发请求，先预热两次，再无 profiler 测五次；两组生成文本一致。中位延迟 1.356742 秒到 1.334809 秒，降低 1.62%。仅小样本顺序试验，不作为统计显著或吞吐提升结论。
- 辅助流可见 kernel 每步从 112 降为 96，只剩 48 组 BA 投影 GEMM/PostGSU。新进程主流编号为 73；stream 编号不能跨进程固定比较。
- Graph trace 的 decode K/V index-write kernel 均未显示，原检查脚本因此失败；保留失败日志并将此项明确记录为可观测性限制。未将“辅助流无 KV kernel”表述成“trace 已直接看到 K/V 在主流”。构造和实际写入正确性由上面的真实 GPU/Graph 测试验证。
- 仓库离线 unittest：117 项，13 项条件跳过，其余通过。部署解释器下先出现两项轻量导入失败；无第三方包/启动注入的隔离 CPU venv 重跑通过。
- 产物位于本次运行目录 `${RUN_DIR}`：`source.patch`、`baseline-test.log`、`kv-pool-test.log`、`validation.json`、`trace_manifest.json`、`comparison.json` 及两 rank trace。结构和生成导览检查见本次日志。

未验证其他模型、量化 KV、PD、长上下文、多并发及其他 GPU 架构；既有 ROCTracer duplicate-flow 警告仍保留。


## 2026-11-04 GDN 投影单流构造试验

在此前 HCU MHA KV pool 已禁用辅助流的基础上，用户要求继续禁用 GDN 辅助流并重新抓取 TP2 CUDA Graph trace。实验使用指定 HCU 节点与容器中的两张设备；其他设备的既有进程保留。官方 SGLang 与 adapter 源码不改。

实现位于 `hcu_sglang/models/qwen/qwen3_5.py`，沿现有 Qwen register 聚合链新增 `Qwen3_5GatedDeltaNet.__init__` AROUND Hook。先调用当前有效 original 构造，再仅在插件真实 `is_hcu()` 判定成功时设置实例 `alt_stream=None`，保持位置参数、关键字参数及异常传播。非 HCU 保留 original 状态；不改变 adapter 的合成 CUDA 平台语义。目标合同同步 `tests/contracts/hcu_source_alignment_targets.json`。

官方 `_forward_input_proj` 与 fused-quant AMD 分支均以实例 `alt_stream is not None` 为辅助流入口。此变更使用其现有顺序投影分支，不替换 GEMM、不新增 store KV 实现。模型仍可能创建共享 alt stream 对象；本方案禁用 GDN 使用它，不声称消除所有 stream 对象。当前为固定关闭策略的未提交实验；撤销本轮构造 Hook 并重启、重新 capture Graph 可恢复 GDN 原分流，先前 KV pool 改动独立保留。

`tests/runtime/hcu_gdn_single_stream_gpu.py` 通过真实 HookRegistry 注册/应用到官方类，替身仅覆盖昂贵权重构造，保留真实 `_forward_input_proj` 与 GPU GEMM。修改前两项因 alt_stream 非空失败；修改后三项通过：HCU 禁用、非 HCU 保留、0/1/8/1024 token 数值对拍，以及真实 CUDA Graph capture 中两投影位于同一流、修改输入后的两次 replay 与实时参考逐元素一致。完整真实模型构造由下述服务验证补充；该微测不等于完整权重构造或量化路径覆盖。

服务参数维持 Qwen3.8-27B BF16、TP2、fa3、linear-attn triton、page64、context8192、max-running8、decode full Graph bs1、prefill Graph disabled。请求维持 batch1、1024 input/32 output，预热两次并清空前缀缓存。证据目录 `${RUN_DIR}`（批次名 `qwen38-tp2-cudagraph-kv-gdn-single-20261104`）；下载目录 `${WORKSPACE}/traces/qwen38-tp2-cudagraph-kv-gdn-single-20261104`。API、trace 和门禁结果由同目录原始日志记录。

ROCtracer 在该 DTK 的 Graph replay 中缺失部分 kernel，不能从可见空白或缺失的 KV 写入 kernel 推断真实 GPU 空闲。仅将相关到 hipGraphLaunch 的可见 kernel 按 stream 对比；不把 profiler 开销计入性能结论。其他模型、量化、PD、长上下文和多并发尚未验证。

本轮最终验收：模型身份、health 200 与三道完整文本回答通过；两个 TP rank 各有 31 次 hipGraphLaunch，相关可见 kernel 的辅助流事件均为 0。此前 KV 单流/GDN 双流配置每次 replay 的辅助流仍有 96 个 BA GEMM/PostGSU kernel，本轮可见 GDN 辅助流计算已消失。该结论限于可见事件和本次模型配置，不证明 Graph kernel 全覆盖或所有空泡消除。

GPU 三项回归通过；CPU 离线 117 项测试通过（13 skip）；导览生成、快照校验和 l0 门禁通过。服务保持运行，未提交代码。无 profiler 五次小样本记录在 benchmark-after.json，仅供同请求参考，不据此给出统计显著性能结论。


## 2026-11-04 KV 与 GDN 单流提交验证

本节将上述构造试验整理为插件改动，历史“未提交”和 trace 漏抓结论按试验阶段理解。官方与 adapter 不变；性能试验基线为 plugin `0aa4114d9f7a170b658e87310190a2f824c8b6e8`。提交分支 `fix/hcu-single-stream-kv-gdn` 对齐最新 `sglang_v0.5.22` 基线 `9755678f7287aef24dad7eab4584f6bf8e25d26d`；两基线树仅相差 squash-only 协作规范，运行时代码与目标合同一致。

### 目标与组合边界

| 层次 | 提交行为与所有权 |
|---|---|
| HCU MHA pool | 在有效父类构造前用其真实签名绑定参数，再覆盖 `enable_alt_stream=False`；支持位置和关键字调用，重复传参仍报错。沿已有 pool-class 注入链进入，仅影响已经选择 HCU page layout 的 pool，继续使用原有顺序 K/V 写入与页布局。 |
| Qwen3.5 GDN | 经唯一 Qwen register 聚合链为 `Qwen3_5GatedDeltaNet.__init__` 增加 AROUND；调用有效 original 后，仅真实 `is_hcu()` 时清空实例 `alt_stream`。非 HCU 原状态、参数及构造异常均保留。 |
| adapter | 保持当前有效平台语义及算子适配；不修改合成 `is_cuda()`，不绕过前序包装，不替换 store KV 或 GEMM 实现。 |
| 合同与停用 | 同步 expected Hook target。固定构造策略，无新增 CLI 或实验环境变量；恢复旧策略需撤销相应构造改动并重启、重新 capture Graph。关闭 HCU KV layout 只恢复 pool 的有效原路径，不关闭 GDN 策略。 |

固定组合：official `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `c43693f3621c98a14c6ad65601400bc3b2b7d1f1`、上述 plugin 基线加本提交；gfx936、Python 3.10、PyTorch `2.11.0+dtk2610.2611031312.g529def`、HIP `7.2.26365`。完整服务使用 BF16 Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`）。本次不是 wheel、embedded 或全模型发布验收。

### MTP 受控验证与结果

单流→双流→双流→单流共四次独立启动，KV 始终单流，仅 GDN 构造结果改变。每轮四种 workload 各测 20 次；测量前预热六轮四种 workload，每次请求前 flush cache、固定随机顺序，全部 cached_tokens=0；总计 320 次无 profiler 测量。每种模式每 workload 为 40 个请求、两个独立启动。构造日志记录每轮 96 个真实 GDN 实例，单/双流分支均实际命中。A/B 控制用的独立源码副本与审计开关不进入产品实现。

配置为 TP2、NEXTN（同 checkpoint MTP）、steps3/topk1/draft_tokens4、FA3、linear-attn triton、page64、context8192、max-running8、mem_fraction0.85、mamba extra_buffer、decode full Graph bs1、prefill Graph disabled、custom-all-reduce disabled。Graph 完整采集变量在所有启动中保持相同：

```bash
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export ACCUMULATE_DISPATCH_PROFILE_LEVEL=FULL_PROFILE
```

变量必须在进程初始化与 Graph capture 前设置；各轮无 profiler 测量结束后才单独抓 trace。不要把 profiler 的 GPU 区间当作无 profiler 请求时间。

| 指标（中位数，ms） | GDN 双流 | GDN 单流 | 单流变化 |
|---|---:|---:|---:|
| 1024→32：client E2E | 668.75 | 661.68 | -1.06% |
| 1024→32：server decode-after-first | 456.10 | 449.69 | -1.41% |
| 1024→32：server prefill-stage | 210.64 | 207.69 | -1.40% |
| 1024→1：server prefill-stage | 193.92 | 194.46 | +0.28% |
| 4096→1：server prefill-stage | 514.15 | 515.66 | +0.29% |

prefill-stage 是 `prefill_finished_time - forward_entry_time`；decode-after-first 是 `e2e_latency - first_token_latency`，包含后续服务工作。各中位数不能相加形成精确分解。SSE 独立 workload 的 E2E 为 669.90→662.49ms，方向一致。所有组输出文本相同，32-token 请求接受长度均 2.6667、verify 次数均 12，排除接受率变化。

本配置改善主要位于 decode；不能声称 prefill 严格零影响或所有模型必然加速。4096→1 的 +1.50ms 请求级 bootstrap 95% 区间为 [+0.66,+2.50]ms，不能抹去，但每种模式只有两次启动，该区间不代表按启动聚类后的因果结论。原百毫秒级 prefill 回退没有复现；旧 trace 的主要差异位于主机发射间隙和 TP collective 到达等待，未证明具体 OS/profiler 根因。

四轮、两 rank 共八份完整 trace 中：target-verify Graph 每次 999 个 kernel、12 次 replay，draft Graph 每次 65 个、12 次 replay；双流每次 target-verify 有 48 个 GDN BA kernel 位于辅助流，单流为 0。每份 trace 的目标 prefill 均为相同名称及计数的 1354 个 kernel，全部在主流。当前 prefill 未开启 Graph，且 1024/4096 token 本就不满足官方辅助流条件，因而此处没有两路投影由并行改串行的路径变化。

原始日志与可复算统计保存在独立产物批次 `qwen38-tp2-mtp-gdn-ab-20261104`（不纳入 Git）：`analysis.json`、`stage-statistics.csv`、`artifacts/01-single` 至 `artifacts/04-single` 中的 `start.sh`、构造审计、80 个原始测量/轮和两 rank trace。下载包共 1504 个普通文件内容及八份 trace 的 SHA256 已核对；取回本地后记录于 `${WORKSPACE}/traces/qwen38-tp2-mtp-gdn-ab-20261104`。独立实验副本保持最后一轮服务运行，提交仓库的整理不会改动该服务。

### 本提交的回归与复现命令

在仓库根目录使用固定组合的运行时解释器执行；`${ADAPTER_ROOT}`、`${SGLANG_ROOT}`、`${PLUGIN_ROOT}` 和 `${RUNTIME_PYTHON}` 由执行环境提供，设备仅选择本任务已获准使用的两张卡。

```bash
export HCU_ADAPTER_HOST=none
export PYTHONPATH="${ADAPTER_ROOT}:${SGLANG_ROOT}/python:${PLUGIN_ROOT}"
"${RUNTIME_PYTHON}" -u tests/runtime/hcu_mha_single_stream_gpu.py
"${RUNTIME_PYTHON}" -u tests/runtime/hcu_gdn_single_stream_gpu.py
```

KV 三项测试验证真实构造/公共写入、位置与关键字参数及重复参数错误、空输入、不同 K/V 维度、页边界、padding slot、未写层、变 slot/数据后的两次 Graph replay。GDN 四项测试验证真实 HookRegistry 应用、非 HCU 保留有效 original、构造异常身份与状态、0/1/8/1024 token 投影数值、capture 同流及变输入 replay。昂贵权重构造在微测中替身化，完整构造由上述真实 TP2 服务补充。

本提交复验结果在 [交付记录](delivery-validation.md#2026-11-04-hcu-kv-与-gdn-单流策略) 汇总。其他模型、量化、短 prefill Graph、PD、并发、其他硬件与 MTP 参数仍未验证；不从本次小幅收益外推吞吐或全场景性能。

## 2026-11-05 官方 sglang PD 模式适配与 SLA 验收

完成模块/行为：PD（prefill/decode 分离）在官方 sglang v0.5.22（`baa9befa`）上首次端到端跑通，修掉三处仅内部 fork 才成立的依赖。`disagg/prefill.py` 的 `get_next_disagg_prefill_batch_to_run` 在任何模式判断之前调用 `self._begin_scheduler_iteration()`，该方法只存在于内部 fork，用于排空后台 cache-prefetch 回执并推进 prefetch epoch；本仓与官方都没有 external cache linker prefetch 通路，故在官方线上每次 PD prefill 首个调度轮即 AttributeError。同函数链路上的 `_external_kv_abort_rids` / `_external_kv_cleanup_rids` 两个集合由内部 fork 的 `Scheduler.__init__` 建立，本仓 prefill 钩子无条件读写它们。

修复方式沿用 §2026-11-02 的 setdefault 范式：`register_hooks` 期对 `_begin_scheduler_iteration` 做探针填坑（宿主提供则不覆盖，缺失则装 no-op），`init_disaggregation` 期以 `hasattr` 建立两个空集合。第三处是 `DecodePreallocQueue._send_kv_metadata`：它把所有 metadata kwargs 原样转发给 `kv_receiver.send_metadata`，HCU Mooncake receiver 声明了 `spec_metadata`/`device_kv_indices`，但服务预热请求走的上游 `FakeKVReceiver` 两者都不接受（且其 payload 本就无用），首个 decode 迭代即 TypeError 并杀死调度器；改为按接收方签名过滤未知 kwarg（带 `**kwargs` 的接收方不过滤）。该覆盖此前从未注册为 hook，实际生效的一直是上游版本，本次一并注册。

实际验证（host-d / `<qwen-container-b>` / DTK2610 / 物理卡 4,5,6,7 / 2026-11-05）：PD 拓扑为 P `TP2+EP2`（卡 4,5）、D `TP2+EP2 + attention-DP2`（卡 6,7）、mooncake over TCP；`17*23` 端到端返回 391 且 `finish_reason=stop`。SLA（1024 输出、radix cache 开启、实测缓存命中 85%）三档 TTFT/TPOT P90 为 64K 1.62s/15.39ms、128K 3.15s/18.88ms、256K 9.96s/15.53ms，均满足 10s/15s/15s 与 30/40/50ms 门限；同机 IFB 单实例（TP4+attention-DP4+EP4）为 1.59s/15.96ms、3.63s/14.23ms、12.48s/17.51ms。回归：新增 `tests/runtime/fix_pd_official_host.py` 8 项；既有 PD runtime 测试 `fix_pd_transport`(8)、`fix_pd_decode_hicache`(5)、`fix_pd_dspark_worker`(6)、`replay_validation_cpu`(5) 全通过；L0 门禁通过（583 Python / 8 skills）。

未验证模式：本次 PD 因节点资源受限只跑通 TP2，未测 TP4+TP4 同口径；decode 侧 radix cache、PD 下的 HiCache/HiSparse、DeepEP、PD 角色切换、多节点与 RDMA（本机无 IB，mooncake 走 TCP）、其他模型/量化均未验证。`_send_kv_metadata` 的 hook 注册使本仓实现在官方线上首次真正生效；与官方 v0.5.22 逐行比对，本函数除按接收方签名过滤未知 kwarg 外与官方完全一致（官方本就含同一 time_stats 记录），注册 hook 的净行为变化即 kwargs 过滤本身。完整 unittest 套件在本容器内 20 分钟未跑完，中途仅 `test_tool_contracts.test_verifier_cli_failure_is_nonzero` 报 ERROR，已在未改动的干净工作树上复现同错，与本提交无关。

本提交的干净分支 `feat/qwen38-pd-disagg-clean` 于 2026-11-06 基于 upstream 最新 `release/sglang_v0.5.22@c6b0998` 直接 cherry-pick 实测提交 `a1a57ef` 生成，无冲突；三处缺陷在最新上游仍全部存在（`prefill.py:1459` / `prefill.py:1998,2072,2428,2642` / `decode.py:2386`）。改动文件与 `a1a57ef` 逐字节相同，L0（584 Python / 8 skills）与 `fix_pd_official_host.py` 8/8 在该分支复跑通过，服务与 SLA 结论沿用同日 host-d 实测。配套 adapter 无需改动：upstream `release/sglang_v0.5.22@0d5d73b` 与实测用 `2d43c67` 整树哈希同为 `f7c1dc4`。
未 commit、未 push。


## 2026-11-04 保留 HCU 底座已声明的 ServerArgs 字段

完成模块/行为：`hcu_sglang/server_args.py` 在安装兼容属性前，通过底座的 `field_names` 查询真实声明字段。已声明的 `minimax_opt`、`hy3_sp` 保留底座实现；仅未声明字段沿用现有兼容处理。HYGON-AI/sglang-das 的 `v0.5.22.plugin`（`15c7204b7a3b`）已声明这两个可写构造字段，原先用只读 property 覆盖后，`ServerArgs` 初始化报 `AttributeError: property ... has no setter`，GLM-5.3 CT W4A8 服务无法继续启动。

实际验证：在 DTK26.10 配套镜像中导入指定底座的真实 `ServerArgs`，执行 `ensure_choices` 后，以 `minimax_opt=True`、`hy3_sp=True` 构造成功且值保留。组合服务已越过此错误，随后因缺少 Python `soundfile` 依赖退出；构造检查日志为任务产物中的 `server-args-constructor-check.log`，服务对照日志为 `server-combined-v2.log`、`server-combined-v3.log`。底座跟踪源码未修改，未新增单测。

提交前检查使用本仓 L0、迁移规划及导览快照检查、修改文件 Python AST 与 `git diff --check`。本修复尚不代表完整模型、GPU kernel、Graph 或 P/D 服务通过；这些仍需组合环境实际验收。

## 2026-11-04 复用原生 attention 通信组

完成模块/行为：`distributed_backend.around_initialize_model_parallel` 调用底座初始化后，仅补建缺失的 `_ATTN_DP_TP` 和按需 CP overlap 组。指定 HCU 底座已建立 DP-TP 组，原来的二次初始化断言使八个 rank 全部退出；现保留该组，不改写其 rank 布局或通信器。未提供该组的底座沿用原有补建逻辑。

实际验证：DTK26.10 八卡组合服务 `server-combined-v4.log` 在该断言退出；加入守卫后，`server-combined-v5.log` 已越过并行初始化，开始加载真实 GLM-5.3 CT checkpoint。此时尚未完成权重加载、请求和 kernel 验收；CP/DP 多节点组合与 overlap 模式继续随目标 P/D 配方验证。提交范围为通信初始化守卫、本记录及导览快照，未新增单测。

## 2026-11-04 原生量化能力与 index-K 模式复用

指定 HCU 底座已提供 FP8 block reference、LightOp channel-wise helper、compressed FP8 输入能力和 INT8 scale 归一化。旧注册流程遇到这些符号就抛错，导致后续 KV pool、模型及 MTP 钩子没有执行。现保留已有能力，仅在缺失时安装；完整原生 dense-mxscale 能力存在时，整组保留其配置状态与 GEMM 消费者。两份 FP8 helper 的函数 AST 相同；INT8 归一化仅有模块限定名和 staticmethod 装饰差异。本轮仅调整注册所有权，未修改算子数学。

同时优先复用底座的 `IndexKCacheMode`，避免原生 KV pool 与 plugin indexer 对同名枚举做 `is` 比较却不相等，选错 BF16/INT8/FP8 缓存分支。底座不提供该模块时继续使用插件定义；模块内部缺依赖照常报错。

实际验证：`plugin-bootstrap-v3.log` 注册完整结束、退出 0；原生量化 helper 对象未被替换，后续 DSA pool 和模型钩子已登记，枚举三个模式与原生具有同一对象身份。该检查不加载权重，不代表模型生成通过。此前 v5 八卡 CT 权重已加载完成，warmup 失败的缓存接线问题需在完整注册后重新验证。未新增单测，完整 GPU/Graph/P/D 与其他模型精度仍待验收。

## 2026-11-04 RoPE JIT 的 HIP 向量访问

DTK26.10 的 `float2` 含匿名 union，RoPE overlay 在 GPT-J 和 NeoX 分支对它做结构化解包，hipcc 拒绝编译。改用同一向量的显式 `x/y` 字段，保留计算表达式、数据类型及布局；没有改动底座源码或量化过程。

在验证节点 A 直接执行实际 JIT API，对 BF16/FP16、GPT-J/NeoX、连续/带 stride 视图的 8 种组合做 FP32 参考计算并按输出类型舍入；全部通过，Q/K 最大绝对误差均为 0。证据为任务产物 `rope-jit-check-v3.log`、`rope-jit-check.json`。组合 v7 已越过 RoPE，随后停在独立的 MLA concat CUDA 头文件缺失问题。本次仅提交 RoPE 兼容修复和记录，未新增单测；完整模型及 P/D 验收继续进行。

## 2026-11-04 MLA concat JIT 的 HIP 拷贝与空批次

MLA concat overlay 的 CUDA 专用头文件和 PTX 访存阻止组合 v7 warmup。沿用 adapter 既有可移植处理：HIP 使用现有公共头、逻辑 32-lane ID 与相同类型的直接加载/存储；保留 CUDA 路径及原版权来源说明。TensorMatcher 在 HIP 校验 ROCm 设备，launch 使用 256 threads，并对零元素输入直接返回，避免零 grid 导致 invalid configuration。拼接始终只拷贝原始 BF16 位模式，没有反量化或修改激活量化。

验证节点 A 的实际 JIT API 检查完成 11 个输入组合：Q 的 8/64 heads、连续/带 stride、空/非空，以及 K 的广播拷贝和空输入；全部与 Torch 拼接精确一致。8 个非空组合另在 graph 捕获后改写输入、清空输出，再 replay，结果仍精确一致。证据为 `concat-mla-check-v4.log`、`concat-mla-check.json`。检查只注册所需 JIT overlay、使用实际编译核；全模型验证继续进行，未新增单测。

## 2026-11-04 CT W4A8 的 DeepEP 低延迟 INT8 分发

四节点 v3 的 prefill PP2/CP8 已就绪，decode TP16/DP16/EP16 在目标 graph 捕获时由原生 W4A8 消费者拒绝激活类型。指定底座在 `CompressedTensorsConfig.get_quant_method` 中为合格的 CT channel W4A8 + DeepEP + DeepGEMM 选择 `HCUW4A8Int8DeepEPMoEMethod`，保留 CT checkpoint 配置与加载格式，复用其 W4A8 专家实现；该方法已声明 normal/low-latency INT8 和 producer event。独立 CT scheme 的 BF16 normal 配置不是此次 DeepEP 实际入口。

首次修复 b6d8448 给低延迟 setter 补写配置并放开 DeepGEMM 下的 W4A8 vendor 分支，v4 仍由同一消费者校验拒绝。随后 bootstrap 检查确认 native/TBO 均实际引用 plugin dispatcher，但 adapter 的旧 `HCU_DEEPEP_BRIDGE` 已把 vendor `quant_type` API 包成 `use_fp8`，使 plugin 的 ABI 检测为 false。原始失败和 CPU 检查保留于 `candidate-pd/server-v4-<node>.log`、`candidate-pd/dispatcher-bootstrap-v1.json`；setter AST 检查仅证明配置赋值，不证明实际路径生效。

现撤去多余的 setter 补写，保留唯一必要的 plugin 行为：已有 `hcu_w4a8_int8_dispatch` 契约可进入 vendor INT8 分支，即使 runner 为 DeepGEMM。关联 adapter 配方设置已有 `HCU_DEEPEP_BRIDGE=0`，保留原生 vendor API，让底座/plugin 处理两种 API。没有修改 checkpoint、重打 SlimQuant 标签、删除 INT8/FP32-scale 校验或关闭目标 graph；实际 P/D 复验继续进行。未新增单测。

## 2026-11-04 MTP 融合 EH norm 的 HIP launch bound

decode v5 已越过原 INT8 错误，但 MTP graph 的实际日志提示 hidden6144 的 EH norm 按 768 threads 启动，而设备代码缺省 launch bound 为 256；不能将后续 graph 捕获完成视为该算子数值有效。overlay 在 HIP 下以现有 `host::norm::get_cta_threads` 声明准确 launch bound，保留线程数、归约、权重乘法与输出拼接；CUDA 路径保留原声明。TensorMatcher 在 HIP 使用真实 ROCm 设备类型。

验证节点 B 通过实际 JIT API 完成 20 个组合：BF16/FP16、hidden6144 的 0/1/6/128 tokens、连续/行 stride，以及 hidden7168/8192。按底座既有 FP32 参考和 `rtol=atol=1e-2` 检查全部通过，16 个非空组合各做两次变输入/权重且清空输出后的 graph replay，共 32 次；未改变误差门限。原始 launch-bound 日志、编译日志和结果保留在任务产物 `candidate-pd/server-v5-<node>.log`、`candidate-pd/fused-eh-norm-check-v1.log`、`candidate-pd/fused-eh-norm-check-v1.json`。此组件检查不代表完整 MTP、生成或 P/D 通过，未新增单测。

## 2026-11-05 MTP 校验结果的 attention DP 同步范围

组合 decode v7 完成 EAGLE 5/1/6、target verify/draft decode/draft extend graph 捕获和 16 个 DP warmup。首条固定 33-token 随机采样请求中 prefill 已返回，decode 的 16 个 scheduler 停在结果事件同步；已保留各 rank 的 py-spy 栈、原始请求与日志。底座 `eagle_sample` 对 idle batch 在同步之前返回，而 `_sync_eagle_verify_outputs` 按 `parallel.dp_size == 1` 选择整个 TP 组。当前底座将 replica DP 与 attention DP 分开，实际配置是 replica DP1、attention DP16；只有接收该请求的 attention DP rank 进入校验广播，其余 rank 不参加该 collective。

在现有 distributed backend 通过正式 AROUND Hook 为 HCU attention DP>1 选择底座已有的 attention TP/CP 组及同样的广播顺序、src0。独立 attention DP 的请求不共享校验状态；TP/CP 组内仍同步完整 packed verifier state。非 HCU、未启用 DP attention、attention DP1 保留当前有效原实现。没有改变采样、接受判定、随机数、量化或组的构造；SGLang 跟踪源码未改。新增 Hook 同步到当前目标合同；上游按 attention DP 正确区分同步范围后可删除本补丁。

实际底座 helper 经插件发现和 HookRegistry 应用完成 6 个 CPU 组选择检查：覆盖当前 replica DP1/attention DP16、TP4/CP2、replica DP2、attention DP1、关闭 DP attention 和非 HCU。当前配置的原 helper 选择 full-TP 广播，修复后不跨独立请求广播；TP/CP>1 保留同一 packed state、src0 和顺序。已缓存别名随 Hook 更新，公开 `eagle_sample` 对象未变。该检查只用 CPU recorder 替换 group handle，不能证明 GPU collective 或模型精度；结果为 `candidate-pd/eagle-sync-check-v2.json`。首版探针未调用插件发现，其断言失败已保留，未作为运行时反例。项目 L0、导览/迁移快照、Python 语法和 diff 检查通过；完整 GPU 请求和候选 32-rank profile 尚待复验。本次未新增单测，也未执行完整本地测试套件。原始 v7 阻塞证据位于任务产物 `candidate-pd/hang-v7/`。

## 2026-11-05 GLM CT W4A8 的 BF16 RoPE 选择

当前固定 HYGON v0.5.22.plugin 底座在 adapter 的 CUDA 兼容语义下构造 `use_fallback_kernel=False` 的 `RotaryEmbedding`，原有仅包装 fallback 的 Hook 没有覆盖此分支。真实首层 Q/K/位置输入相同，但原生与候选 RoPE 输出不同；两组八 rank 的原生输出可由 BF16 cache 与 BF16 逐步舍入精确重建。

新增默认关闭的 `SGLANG_HCU_USE_LIGHTOP_ROPE`，在 HCU BF16 构造后准备已安装 LightOp 公共接口，复用 typed cache memo，并通过正式 `forward_cuda` AROUND Hook 消费；原始 FP32 cache 保留给框架和 indexer。由 GLM CT W4A8 配方显式启用，不改变其他配方默认值。融合 KV-store 调用保留当前有效原实现。源码不写回框架或 vendor 包，不新增算子实现，不修改量化方案。

第一版复用旧 head 分块的插件探针失败，未进入模型服务。进一步同输入对照确认：两组八 rank 的公共 LightOp 完整 64-head 调用均精确匹配原生，拆成 8-head 调用则有 23861 个输出元素不同。因此正式路径保留 LightOp 自有分发，不沿用为旧 sgl_kernel host 编译边界设置的 head 分块；记录为 `rope-lightop-component-v2.json`。

DTK26.10/Python3.12 镜像中的真实插件发现、构造和 AROUND 分发已通过：两组八 rank 的 Q/K 共 32 项逐元素匹配原生；同一 Graph 更换输入后重放两组 Q/K，也均逐元素匹配。FP32 canonical cache 对象未变，typed memo 为 BF16，关闭开关后的构造保持原分支。记录为任务产物 `rope-runtime-v4.json`；固定参考和捕获哈希见 adapter-das `docs/glm5.3-w4a8-attention-alignment.json`。offsets 与融合 KV-store 保留原语义，但本轮组件不声称覆盖这些调用。移除观测后的 P18/D10 六组模型请求完成，但全部六组 P 与六组 D 数值仍失败；组件通过不等于模型精度通过。

## 2026-11-05 GLM CT W4A8 的 W8A8 GEMM 分发

继续以首层 Q-b 实际相同的 BF16 输入、INT8 权重和 FP32 scale，在两套镜像重放 M8/N16384/K2048 的两组八 rank。公共 LightOp 输出均逐元素匹配原生捕获值；当前插件自行选择的 smooth ASM 路径则逐元素匹配候选捕获值，并有四个元素与原生不同，最大 rank NRMSE 约 8.2e-6。此前 dense MLP 的对照通过不能外推到此形状。记录为任务产物 `attention-probe-v1/qb-w8a8-v1/`。

新增默认关闭的 `SGLANG_HCU_W8A8_USE_LIGHTOP`，由 GLM 配方显式启用，仅跳过既有接口中的 ASM 快路径，复用公共 LightOp 实现。没有改变量化整数、scale、权重布局、输出 dtype 或其他配方默认值。两镜像共 48 份共同量化整数、token scale 和公共 GEMM 输出逐元素一致；真实插件分发的 16 组输出及两次更换输入的 Graph 也逐元素匹配原生，关闭开关后 16 组输出均保持原候选路径。记录为 `qb-w8a8-v1/cross-image.json` 与 `candidate-runtime-v2.json`；后续六组模型数值仍待复测。

## 2026-11-05 GLM CT 的 BF16 gate 与 LightOp 专家路由

P23 两组短前缀各自八 CP rank 的 248 项早期 norm 张量对照均逐元素匹配原生，首个差异出现在第 3 层 MoE 输出；该层输入及下一层的 residual 一致。实际 gate 权重与输入为 BF16，当前 tiny GEMM 返回 FP32；固定原生 HIP CP 分支使用 BF16 `F.linear`。用同一输入和 checkpoint 参数在两镜像重放投影及公共 LightOp 路由，80 份输出张量逐元素一致；BF16 投影等于当前 FP32 logits 的 BF16 舍入，但会改变 65 个有效 token 中 25 个的专家集合。此处是来源分支的受控重放，未单独捕获原生 gate 中间值，不能据此声称 MoE 或全模型精度通过。

新增 `SGLANG_HCU_GLM_CT_BF16_ROUTER`（布尔，默认关闭），在 HCU GLM DSA compressed-tensors gate 构造时生效，为 BF16 权重选择公共 BF16 `F.linear`。FP32 权重沿原有优先分支；无量化、其他模型、Hash-MoE 与 DSV4 不启用该策略。开关关闭后保留当前 gate 实现。已有 `SGLANG_LIGHTOP_TOPK`（默认关闭）接入已有静态 bias、归一化分组路由的公共 LightOp 入口，保留其原有分派优先级；helper 懒加载依赖，动态 bias 或不归一化的调用保留已有路径。GLM 配方显式开启两项；没有修改 checkpoint 标签、专家 W4 与动态 INT8 激活的量化语义。

先前只更换 BF16 gate 的正式探针保留失败结果：专家 ID 相同，但首组 Triton 路由权重有 15 个元素不同，最大绝对差约 6e-8。因此继续复用公共 LightOp 路由，正式分发与 Graph 的结果见下，六组模型验收仍待复测。类型注解改为已导入模块的限定名称，消除原文件两个 F821；未删除动态引用或新增单测。

正式入口复验还发现底座已注册同名 custom op，重复注册会被跳过并落回未导入 LightOp 的底座 helper。插件桥接改用独立的 `sglang::hcu_moe_fused_gate` 名称及既有 fake shape 契约，公共 LightOp 计算与参数保持不变。两个开关在启动脚本中设置，Graph 保留捕获时的 provider，不提供运行中的热切换。

三个固定开关的独立进程完成对照：旧版关闭与新版关闭的 48 份真实输入输出逐元素一致；独立上下文与先前服务捕获之间的少量 FP32 权重 ULP 差异同时存在于旧版，不能归为新回归。最终启用探针 v7 的 16 组 logits、路由权重和专家 ID 共 48 份输出逐元素匹配来源分支及公共 LightOp 参考，两次更改真实输入与有效 token 数的 Graph 重放也精确匹配。无量化、Hash-MoE、DSV4、其他 architecture 的四项构造门控及 FP32 权重优先分支通过；范围检查曾错误保留 GLM architecture 的夹具和先前失败均留档。722 份运行时资产在执行后再次校验一致。组件记录为任务产物 `moe-gate-v1/qualification-v7.json`、`routing-v6-cross-baseline.json` 与 `routing-v7-new-on.json`；全模型精度、有限验证矩阵和最终 profile 仍未验收。

## 2026-11-05 VP 与 LayerSplit 功能归属复核

社区基线为 `baa9befa381511cd4d56f83980951e5a45fffc6d`，DAS 来源为 `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，plugin 整理起点为 `9faa706d8b8c1ebcec680395634fe21ed2fd0f15`。新增机制归 plugin，社区已有行为的 HCU 兼容归 adapter；社区源码保持原样。

VP 主体和 EAGLE 初始化、消费仍在 fork，plugin 输出字段不构成完整迁移。固定 Git 对象核对确认：社区基线已包含基础 DSA LayerSplit 池及 CP helper，不能把整个模块视为 fork 专有。只审查 DAS 新增的 MainKVPagePlan、紧凑布局、scratch 和传输差异；工厂、模型消费者及生命周期仍须逐项核对。对应路径在 plans/sglang-das-decisions.json 标为 in_progress，运行对齐为未验证。

本轮独立工作区仅整理归属台账，未修改运行时代码或部署。先补齐实际调用、数学语义和 graph 变输入重放证据，再做最小迁移；既有局部检查不能关闭完整功能链缺口。

### 全量盘点工具与范围修正

整理范围覆盖两仓全部代码及固定 fork 与社区的完整差异，VP/LayerSplit 仅为首批审阅条目。build_migration_plan 原来只扫描旧包名 sglang_hcu_plugin 和已移除的 targets_v0_5_22.json，现兼容当前 hcu_sglang 与 expected_hook_targets 合同，并保留历史包名和列表格式。这是盘点工具修复，未改变推理行为。

重新采集得到 2028 个修改路径、903 个 fork 独有路径、79 个社区独有路径；运行时待审阅路径 1614 个，合同目标 599 个，源码映射线索 473 个。目标匹配到来源文件不等于 Hook 已应用或功能验收，均不可据此计算迁移完成率。完整 Python AST 对照覆盖记录中有 1494 项差异、26 项等价和 14 项文件模式或种类差异。

固定 Git 树对照已完成；本地浅历史无法提供 merge-base，历史归因清单仍不完整，不伪造共同祖先。四仓审计、当前树差异和新版全量盘点为独立产物。运行时改动须先满足实际调用与数学语义对齐要求。全量整理完成后，将通用流程写入适用 AGENTS.md，固定提交交主对话验证，通过后再提 PR。现有两个草稿 PR 保留待逐项处置。

本次实际检查：全量盘点 CLI 成功；固定 Ruff 0.12.1 的 CI 策略检查、Python AST 语法检查、迁移执行台账快照、离线导览快照、L0 和 git diff --check。未新增单测；没有用工具检查结果替代运行验证。

## 2026-11-05 VP 原生来源固定

按用户指定，VP 迁移以原生镜像实际实现为准，源码参照为 [maxiaobetter/sglang-das 的 glm5.3-w4a8 分支](https://github.com/maxiaobetter/sglang-das/tree/ac17298aeae1b149a17c4ce964619c782832d6a4)。固定提交与逐文件 SHA256 保存在 [VP 来源记录](../plans/glm53-vp-source.json)。从验证节点 B 原生容器只读提取的 VP 核心、EAGLE worker、logits processor、speculative 参数校验四个文件均与该提交逐字节一致。

镜像的 worker 显式传入 TP / 节点数作为 local_world_size，并持有 draft_lm_head_vp 状态；不能用之前 HYGON 盘点基线的另一份实现替换。全量 HYGON / 社区差异清单保留其原始基线，VP 的实际迁移来源单独固定，不能将两个来源混作同一版本。

此次完成来源核验，未修改推理代码，未验证迁移后的分发、数值或 graph。后续须以这份镜像实现核对参数入口、状态、collective、logits 消费及 graph 重放，再形成 plugin 运行时提交。

## 2026-11-05 VP 插件迁移候选

新增 `hcu_sglang/speculative_vp/`，归属 plugin，未改社区 SGLang 或 adapter 运行时。核心 `core.py` 与上述镜像文件逐字节相同，保留节点内分组、权重分片连续转置、固定 gather 缓冲区、RCCL 捕获前预热、scale/softcap 顺序与确定性 top-1 合并。

接入链为 CLI → plugin 进程配置 → 配置解析后约束检查 → EagleDraftWorker.init_lm_head → plugin 核心 → LogitsProcessor.forward → EagleDraftWorker.draft_forward。命令行沿用 `--speculative-draft-lm-head-vp-size`，由 `HCU_PLUGIN_DRAFT_LM_HEAD_VP_SIZE` 传给子进程，默认 1；没有修改社区冻结配置字段。社区 attention DP 字段为 attn_dp_size，因此将镜像的旧 dp_size/enable_dp_attention 检查映射到该字段，未放宽 TP=attention DP、CP1、PP1、节点内整组等约束。

初始化在当前有效 init_lm_head 完成共享后读取 draft 模型的 lm_head.weight，worker 与 logits processor 持有同一 VP 实例。LogitsMetadata 的 AFTER 钩子携带原生 spec_input_type 门控；只有 EAGLE_DRAFT 的 decode/idle 使用 VP，prefill、draft extend、普通 LM-head 与关闭状态回到当前有效 original。保留社区 LayerNorm SP 的 gather。输出复用既有 plugin LogitsProcessorOutput，top-1 的紧凑分数不作为完整词表概率使用。

消费者基于固定社区 draft_forward 保留当前接口，只补入镜像的 VP 三处行为：关闭 CUDA topk1 链直接写入、消费 VP token/probability 并递增位置、按真实词表大小检查 token 范围。拒绝采样、动态步数、多层 EAGLE、LoRA、FP32 LM-head、token map 等不支持组合仍拒绝。Graph 继续经 worker 的 draft_forward 调用；未添加另一份 graph runner。

验证状态：源码一致性及静态接口核对已执行；本地 CI 等价 lint、语法与结构门禁记录见本次提交。真实 collective、所有参与 rank 的 idle/non-idle、同输入输出对拍、更换输入 graph replay、初始化共享权重的实际身份及元数据旧引用仍未验证。此候选不得直接替换正在进行精度排查的主对话环境；先补齐上述组件证据，再做整模型验证。全量归属整理仍在进行，VP 候选不代表 LayerSplit 或其他功能已经完成。

## 2026-11-05 LayerSplit 接线与镜像增量候选

核对验证节点 A 原生容器的 DSA LayerSplit 池、KVCacheConfigurator、ModelRunner 和 CP helper，四个文件与用户指定 ac17298 分支逐字节一致，见 [LayerSplit 来源](../plans/glm53-layersplit-source.json)。既有 plugin 池方法与镜像逐项 AST 对照，除两项环境变量能力缺失及三项社区接口兼容外，方法 AST 相同；该检查不是执行验证。

新增 `mem_cache/dsa_layer_split_integration.py`，把 EAGLE alloc_memory_pool 前的 scratch-source 生产落到 plugin，保留镜像的 prefill、PP1、单层 EAGLE/NextN、非 EAGLE3、目标池类型限制。ModelRunner.init_kv_cache_configurator 通过作用域 ContextVar 将源池传给 plugin 的 configurator 子类，构造结束无论成功失败都 reset；子类用独立字段持续持有源池，不在 slotted 社区实例上动态添字段。替换 configurator 定义和 ModelRunner 已导入别名，避免调用者仍实例化旧类。

共享源存在时，draft 工厂沿当前社区参数接口构造 plugin LayerSplit 池，传入源池与 CP size - 1 的 owner offset；这与镜像的最后一个 CP rank 持有单层 draft 一致。无共享源时调用当前有效父类工厂。已有 CP 预算 helper、scratch geometry 校验、stream 等待、前一使用者缓存失效和独立 Index-K 缓冲区继续复用。没有移动社区基础 LayerSplit，也没有改动社区源码。

池中另补齐镜像原方法的两个缺失分支：`SGLANG_HCU_COMPACT_INDEX_BROADCAST=1` 的历史 Index-K page gather/broadcast/scatter（含 payload record_stream），以及 `SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH=1` 的当前流预取。初次迁入时两个变量沿用镜像默认 0；随后按用户要求调整，当前默认见下一节。set_mla_kv_buffer 的 WriteLoc 解包、CPU copy 的 req_pool_index 参数保留社区兼容。

本轮只执行本地 CI 等价 lint、语法、快照和结构检查，不创建单测、不启动服务。真实类绑定、所有 CP rank 的 collective、共享 data_ptr、流切换失效、P/D 层映射及适用 graph 尚未验证，必须先完成组件对齐再交接整模型复测。VP 和 LayerSplit 均是候选；全量归属整理与最终 AGENTS.md 规则落盘仍未完成。

## 2026-11-05 LayerSplit 开关默认开启

按用户要求，plugin 中 `SGLANG_HCU_COMPACT_INDEX_BROADCAST` 与 `SGLANG_HCU_LAYER_SPLIT_SYNC_PREFETCH` 在未设置时均按 1 处理；显式设置为 0 仍可关闭各自分支。不修改运行中节点的环境。紧凑广播仍要求 Index-K remote buffer 和有效 page plan；共享 scratch 的 draft 沿用原有当前流约束，即使同步预取变量为 0 也不取消该约束。

这是相对镜像默认值的明确差异；原生源码 SHA 记录保留，不再宣称这两个方法与镜像 AST 完全相同。本次执行 CI 等价 lint、Python 语法、结构和快照检查、git diff --check；未运行 GPU/graph 或整模型测试。

## 2026-11-05 CT W4A8 分发与计算归属候选

全量导入检查发现，已有 plugin 的 CT 权重方法仍由 fork 的 CompressedTensorsConfig 选择，DeepEP 计算也留在 fork。仅有权重类不能证明社区 SGLang 的路径完整。本次在隔离工作区将该方法移动到 `layers/quantization/compressed_w4a8.py`，旧 SlimQuant 模块只保留导入别名；新入口只匹配 HCU、DeepEP、DeepGEMM、pack-quantized、对称 channel INT4 权重和动态 token INT8 激活。其他配置、无法匹配的投影名称回到当前有效 original，不借用 DSV4 的 checkpoint 别名推断 GLM 语义。

`layers/moe/ct_w4a8.py` 承载 reference normal HIPC、normal Marlin 和 masked 计算，DeepEP core Hook 按权重方法标记接入。保留 CT nibble 顺序转换、offset-8、scale/16、INT8 dispatcher 输出及 FP32 token scale、256 expert alignment、两次 GEMM、激活量化位置、masked producer event；不引入 W4A16 回退。Masked custom op 使用 plugin 专有名称，避免覆盖框架同名注册；vendor API、参数和 fake 输出语义保持来源实现。

代码来源固定为 HYGON `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，与 VP/LayerSplit 的镜像来源分开记录，见 [CT 来源记录](https://github.com/maxiaobetter/sglang-plugin-das-fork/blob/feat/glm53-ct-w4a8-moe-20261107/plans/glm53-ct-w4a8-source.json)。normal HIPC 与 masked reference 分支在排除导入路径和 custom-op 重命名后 AST 相同；权重类除导入位置、注册入口外计算未变。该结论不表示容器安装库相同或数值已对齐。对生产者量化中间量、两个 GEMM、combine、空 token、多 rank、MTP、graph 变输入重放仍标记未验证。

同时将 P/D transfer 的两处导入指向已有 plugin 模块，Bailing 的 parallel-state 导入改为社区现有位置；DeepEP FP8 模块去掉整体复制 fork globals，改用明确依赖。没有改动社区源码、主工作树或节点环境，没有通知主对话切换代码，没有提交 PR。

全量整理尚未完成：静态检查还发现 V4 row transport、row-bucket graph、V4 Mega backend 和 GLM5-next 的 fork-only 依赖。不能将它们改个导入名称就记作迁移完成，也不能把这些其他模型路径误记为当前 GLM5.3 的实际算子。继续按来源、消费者与功能门控逐项核查。

本次实际本地检查：Ruff 0.12.1 CI 规则 E9/F63/F7/F82 对本轮累计 20 个 Python 文件通过，AST 语法通过，L0（565 个 Python 文件）通过，migration plan/execution 快照与导览检查通过，git diff --check 通过；未新增单测、未运行 GPU。全量导入复查剩余 10 处 fork-only 模块引用，其中包含有保护的历史兼容分支；该扫描只验证模块存在性，不验证属性或实际执行链。

通用整理和交接约束已先写入两仓隔离工作区的 AGENTS.md，防止后续整理继续扩大职责混杂。规则落盘不代表全量工作完成。当前仍不满足交接主对话切换和整模型测试的条件。

## 2026-11-05 GLM5.3 范围收敛与依赖整理

用户明确“不管其他模型”。本次收尾覆盖非 Flash GLM5.3 CT W4A8 的全部适配链路；其他模型的 fork-only 依赖不再作为本任务阻塞，撤回本轮 Bailing 导入调整，保留其原始基线。完整归属和验证顺序见 [GLM5.3 整理交接](glm53-w4a8-ownership.md)。历史全仓盘点及其 pending 状态不改写。

P/D transport_common、transport_mooncake 和 DP attention 去掉整模块 globals 注入，明确声明所用依赖；保留 plugin 自有协议类及传输 helper 优先级。P/D worker 显式导入自身依赖，直接注册原函数；scheduler 经当前有效 native 命名空间访问其宿主依赖，直接调用 plugin 元数据解析，不再给宿主注入解析函数或重建 FunctionType。两者经命名空间规范化后函数 AST 与本轮起点一致，传输等待、完成通知、异常处理与调度顺序未改。

DSA 条件算子使用宿主模块的明确限定引用，保留原有平台门控；CP、forward batch、VP 邻接 graph 和 DeepEP 模块补齐类型依赖，类型导入置于 TYPE_CHECKING，不增加模型导入环。没有更换量化、内核或数学策略。

本次最终本地检查：累计 39 个改动 Python 文件通过 Ruff 0.12.1 的 E9/F63/F7/F82（ignore-noqa）与 AST 语法检查；plugin L0（565 个 Python 文件）、migration plan/execution 快照、导览快照和 git diff --check 通过。adapter 本轮仅新增 AGENTS.md，L0 通过并保留 31 条原有 soft warning。未新增单测、未运行 GPU/模型测试，未推送或创建 PR。GLM 范围的代码整理交付与实际组件对齐分开验收；下一步交固定提交给主对话按交接清单测试。

## 2026-11-05 GLM DSA Indexer head-gate 同输入分歧

固定 adapter `7ad53f65`、plugin `7972101a`、HYGON SGLang `15c7204b` 的独立 wheel，使用两个归档请求、8 个 CP rank 的真实 layer-0 Indexer 输入和原 checkpoint 参数，对拍原生镜像。16 组有效输入的 2080 个 head-gate 值均有差异：原生投影及编译后的缩放结果为 BF16，候选由于 adapter 的 CUDA facade 进入 FP32 投影分支。两镜像中同一个 BF16 ReplicatedLinear 投影完全一致，分歧定位在 Indexer 的平台分发与舍入位置。详见[组件证据](glm53-indexer-head-gate-alignment.json)。

本次最小修正限定 HCU 的 GLM DSA main/NextN 架构，先调用原有 BF16 weights_proj，再执行原有缩放；保留显式 GLM-next FP32 分支及其他架构路径。没有改公共平台判断、量化方案或 vendor wheel。相同 16 组 fused LayerNorm/RoPE 输入在两镜像与各自实测 cache 下完全一致，未据 cache dtype 差异改动该算子。

修正前两镜像各完成 6 次变输入 graph replay，与各自 eager 一致；这不能证明跨镜像数学对齐。修正 wheel 的同输入及 graph 复验待执行，构造接线、完整 Indexer 和 decode attention graph 仍未关闭；不宣称整模型精度问题已解决。新分支 `fix/glm53-indexer-head-gates` 从固定 plugin 提交隔离建立，原交接分支与两份已安装 wheel 均保留。未新增单测，整模型复测仍等待算子清单关闭。

修正后组件复验：runtime 提交 `a587338d` 的独立 plugin wheel（SHA256 `17060beb…ee827c3`）在相同 16 组真实输入上，投影原始值及编译后的缩放值均与原生逐值一致；6 次变输入 graph replay 与对应 eager 一致。实际构造器字段接线和服务消费者仍未验证，不能外推为完整 Indexer 或整模型验收。33 个原始输入、输出、源码与报告文件已归档并在本地逐份核对哈希，归档标识见组件证据 JSON。修正代码通过 Python 3.12 的项目 L0、migration/guide 快照、Ruff 0.12.1 CI 选项、AST 与 diff 检查；没有运行新增单测或完整本地测试套件。

## 2026-11-06 GLM NextN EH 原生 HCU 分发修正

同一份服务实际输入表明，NextN 的 6 行 draft-extend EH 输入在原生 HCU 的两次 LightOp RMSNorm 加拼接，与 CUDA facade 下融合 EH 分支之间有 2 个 BF16 输出值不同，最大差值为 0.000244140625。此前单行样本通过不能覆盖这条路径。原始输入、失败对拍和已安装文件哈希均保留，见 [EH 分发证据](glm53-mtp-eh-route-alignment.json)。

本次仅在 plugin 自有 NextN 构造器记录物理 HCU、GLM MoE DSA 架构和 compressed_tensors 配置判定，forward 据此恢复原生 enorm、hnorm 和拼接路径。其他配置沿原有分发；不更改公共平台标记、量化方案、RMSNorm 实现或权重。

直接执行自有 forward 到实际 EH projection 边界，使用原服务采集的输入、权重和布局：16 个 rank 共 320 例、160 次实际更新输入 graph 重放，EH 输出及 BF16 projection 均与原生 LightOp 路径逐值一致。最终构造门控版本另通过两个实际活跃 rank 的 20 组输入和 10 次更新输入 graph；GLM 配置命中、非 GLM 与无量化配置不命中。Ruff 0.12.1 CI 选项、Python AST、项目 L0、migration/guide 快照及 diff 检查通过。固定运行时提交 `ae3160f` 的 wheel（SHA256 `bba95325…a74b736`）安装后，经公开构造器与公开 forward 再验 20 组实际输入、10 次更新输入 graph，通过；729 个插件运行时文件中仅本次模型方法文件不同。四节点按原 P(PP2/CP8) → D(TP16/DP16/EP16/VP8，EAGLE5/1/6) 重启，每节点启动前核对 6887 个运行时文件，仅启用 hcu。最终以 curl 直接向 decode 发出冷请求（DP0，4095 输入/64 输出）和热请求（DP8，4096 输入/64 输出，P 命中 4032 token 缓存），两次执行真实 MTP；16 份 prefill 和 16 份 decode 原始 trace 均通过 gzip、JSON、rank 覆盖和本地哈希校验，诊断 hook 事件为 0。原始 ROCTracer duplicate-flow 警告保留，不据此判定 FlashMLA 事件缺失原因；第 2 项按用户分工交由用户查看 trace。未创建单测，未开展整模型精度复测。


## 2026-11-06 GLM5.3 原生 profile 调用接入

对照实际安装的原生 `e37bbf` SGLang 及 16-rank decode profile，修正 CT W4A8 DeepEP recv-hook 模式、masked SiLU 量化 expect_m 参数；将 GLM 主注意力/Indexer 的 RoPE 与缓存 dtype、DSA MLA 拼接接至镜像既有算子。来源、调用链、形状限制、加载归属与逐项状态见 [原生算子分发接入](glm53-native-operator-dispatch.md)。保留 W4A8 权重和 INT8/FP32 scale 契约及 producer-event 依赖，不改环境变量或在线服务。

按用户本轮明确要求跳过同输入对拍、GPU/graph、整模型和性能复验；本轮只做项目 lint、语法和 diff 检查。代码接入与运行对齐分别记录，不宣称 kernel fault 或异常耗时已经修复。


## 2026-11-06 GLM profile 异常耗时与多流门控

对全部 32 份 trace 按 graph 和 stream 分析，adapter 多组相邻算子的长短耗时呈稳定错位，不能据原始名称断言 RMSNorm/SiLU 本体退化。真实额外延迟主要落在 MoE dispatch 到 combine 区间；并观察到一个 rank 约 35ms 停顿与其余 15 rank 的 dispatch 长等待对应。负载分别是 33 与 1 个逻辑请求，保留负载差异和计时关联的解释边界。

实际源码确认 CUDA 兼容标记使 GLM 在 ROCm 多流开关为 0 时仍继承备用流。主 attention/Indexer、MoE、NextN 构造器现在按物理 HCU 与 GLM 架构恢复原生流使用门控，保留主 attention prefill CP 和显式多流分支。分析方法、数据与限制见 [kernel 耗时追查](glm53-kernel-timing-investigation.md)。本次遵循用户要求，不做 GPU/graph/整模型测试，不改环境、不切换服务，仅执行 CI lint、语法与 diff 检查。


## 2026-11-07 GLM INT8 index-K 容量计费

DTK 26.10 的 GLM-5.3 W4A8、TP16/DP16/EP16、EAGLE 5/1/6 服务在全部 Decode rank 实际分配 `int8_scaled` index-K：每层每 token 持久化 132 字节，每个池另有一份 BF16 解量化工作区和 page-claim 数组。旧 `around_compute_dsa_indexer_cell_size` 仅根据 gfx936 缺少原生 FP8 能力，错误进入 BF16 计费分支。主模型 21 个完整 indexer 层按 5376 字节计费，原生为 3029；MTP 按 256 字节计费，原生含工作区为 389。主模型与 MTP 总预算从每 token 55242 字节被放大至 57456 字节。

修正先按池分配使用的 index-K mode resolver 确认模式；INT8 模式委托当前有效框架计费函数，保留工作区、page claim、层共享和 MTP 处理。既有 BF16 兼容分支保留，不修改存储格式、量化计算或服务环境变量。

固定实际安装源码及模型配置的主机侧方法重放复现旧差异；修正后 INT8 主模型/MTP 计费与原生一致，BF16、FP8 和非 HCU 分支结果保持不变，诊断进程没有初始化 GPU。该证据使用显式运行上下文替身，不代替公开 Hook 接线和服务重启验证。在当前 98560 token 容量对应的相同预算区间内，修正后的预计容量为 102464–102528 tokens/rank；实际值待重启测量。在线 GPQA 评测保持原部署，本修正尚未部署，整模型精度与性能不能归为本修正验证。额外 scale 存储和其余显存差异另行追踪。


## 2026-11-07 GLM main 整合的运行态差异复核

在独立 main 整合工作区保留上游新增能力，并核对在线 DTK 26.10 site 的实际源码。CT W4A8 SiLU 量化显式保留在线已验证的 `expect_m=-1`；两次 GEMM 的 expected_m 不变。KV 计费修复已通过源码方法重放与项目 lint，但尚未部署。RoPE BF16 canonical cache 和原生 kernel 分发虽已在候选代码中，当前在线 site 尚不包含；在线精度/性能结果不能直接作为最终 main 组合的验证。

在线 16 rank 的 MEM-only allocator 快照均存在各 76 个 2.25/2.375 MiB scale 分配，与 304 MiB 尾部保护一致；也存在各一个与 FP32/BF16 RoPE cache 大小吻合的分配。分配尺寸吻合尚不能代替张量地址绑定，启动阶段原生/候选对照仍待完成。MEM-only 导出造成约 36–40 秒请求处理停顿，该区间不能用于性能验收。


## GLM W4A8 KV 存储修复（2026-11-07）

本次使用 hcu-plugin-dev 流程，在已部署的 0.5.22.plugin 组合上处理三项明确差异。
INT8 index-K 预算与实际缓存模式使用同一个 resolver，保留 BF16 回退与 INT8 workspace 预算。
GLM 主注意力和 indexer 共享 BF16 canonical RoPE cache，保留已部署的 RoPE 算子分发，避免长期保留 FP32 cache 和 BF16 副本。
CT MoE 的紧凑 scale 仅限 GLM DSA、16 个本地 expert、4096/6144 输出通道及 HIPC/Marlin masked 布局；保留 scale/16、FP32 scale 和 W4A8 权重布局，其他组合继续保留尾部空间。

本次用户明确要求跳过组件对拍，直接进行整模型精度评测。因此，新增 scale 存储和 RoPE 组合的同输入数值、变输入 Graph 对拍标记为未执行，不能引用旧环境的组件结果作为本次通过依据。隔离部署保留原运行版本用于回退；启动、KV 容量及 GPQA 结果待实测记录。

启动检查发现旧候选直接引用的 torch.ops RoPE 符号未在 DTK26.10 组合中注册；本次存储修复因此不引入该分发修改，只统一 canonical cache dtype。


DTK26.10 隔离服务启动记录：D 端 16 rank 的实际预算 cell_size 为 55242 bytes/token，分配容量为 109440 tokens/rank（旧部署 98560，历史 DTK26.041 原生 113792）。模型对象清单确认主模型 150 个 MoE scale 的 storage bytes 等于 logical bytes，RoPE canonical cache 为 BF16、1048960×64，未保留 FP32 canonical cache。P 端实际服务容量为 4184256 tokens。紧凑 scale 的 16-expert 门控只覆盖本轮 D 布局；P 端 32-expert 布局仍保留原保护空间。

旧部署评测在切换时保留 192 个完整评分记录：177 正确、15 错误，准确率 92.1875%；剩余题目中止，不能作为完整 198 题成绩。修复版使用相同 198 题、temperature=1、top_p=0.95、seed=42、max_tokens=65536、并发32，完整精度仍待新结果。


### 后续基准与 main 整理

当前完整 GPQA 正在运行；固定版本的 GSM8K（1319 题、4-shot）、HumanEval（164 题、0-shot、pass@1）和 HMMT Nov 2025（30 题、0-shot）已准备，等待 GPQA 完整结束后依次执行。沿用 thinking、T=1、top_p=0.95、seed=42、65536 输出上限、并发32，每题一次生成。HumanEval 保持 EvalScope 的代码拼接、抽取和官方测试，执行端改为无网络、无宿主挂载、无 GPU 的独立 CPU 容器。数据来源与版本、运行状态保存在本次验收产物；不能将排队状态写成精度通过。

main 整理已同步正在评测的三个 KV 修复，并移除未部署的 raw torch.ops RoPE/MLA 拼接替换；已上线 JIT 拼接与 LightOp RoPE 保持原路径。main 现有其他变化仍须与固定 0.5.22.plugin 部署区分，当前整模型结果不自动代表 main 组合已验收。


## 2026-11-09 NEXTN 随机采样 HCU 适配

固定硬件验证组合：official `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `3ad198a3eefcf858ffa425ed1ff5f03543ab4391`、plugin `40dee477cc3e63e038f420e2365916a4921624a1` 加本次变更。PR 以 `release/sglang_v0.5.22` 的 `1b7609ec8cdd958d74664b4425bd413209db4fcf` 为基线，该基线与上述硬件验证版本分叉；移植后该新组合的 HCU 服务与 Graph 尚未重新验证。

在已启用插件的物理 HCU 上，仅对运行时解析后的 EAGLE/NEXTN、draft tree topk=1、非 rejection、无 seed、无 min-p、且不是原 UNO 调用的条件，通过 HookRegistry 复用官方 sparse target-sampling 分支：对每个 verify 位置调用 LightOp joint top-k/top-p 采样，并保留上游 tree verifier、TP 广播及后处理。其他条件回退到传入的有效 original。seed、min-p、rejection 和更宽 draft tree 不在本次支持验证范围；没有修改 official 或 adapter，不新增运行时开关。

旧基线上，原始图片请求使用 temperature=1、top_k=20、top_p=0.95、无 seed，5568 prompt tokens 中包含 1476 image tokens。TP4 eager 和 TP2 decode Graph（prefill Graph 关闭、默认 BF16 KV）均完成真实生成；TP2 首图 trace 的每个 rank 包含多模态 embedding、prefill 及 20 个 DRAFT/VERIFY 步，decode Graph kernel 可见，但未逐层证明完整覆盖。重复请求 `cached_tokens=0`，未验证前缀缓存命中。Trace 到达目标步数后自动结束，再次调用 stop 返回 500。TP2 配置的 prefill Graph 在 8192 token 捕获时显存不足；开启 prefill Graph、完整模型精度、其他硬件和其他 MTP 参数未验证。

参考环境为 host-e `<reference-container>` SGLang 0.5.18，TP4 NEXTN 3/1/4 eager；对 LightOp 做了 top-k/top-p 频数测试。0522 使用 `--kv-cache-dtype fp8_e5m2` 时，在随机采样前的 full-attention KV stride 解析处出现 `ValueError: unexpected KV buffer ndim=4`，故服务验证使用默认 KV dtype，不能与参考配置作严格性能 A/B。测试日志和 trace 位于 host-e 的 `/sgl/deploy-host-e-qwen38-20261109/mtp-random-adapt-20261109/` 及 `/sgl/deploy-host-e-qwen38-20261109/decodegraph-vision-20261109-01/`。


## 2026-11-20 Attention 输出的 sigmoid mul 和 INT8 量化

新增独立 Triton 接口 `sigmoid_mul_per_token_int8_quant(attn_output, gate)`。
输入为连续的 BF16 attention 输出和同设备的 BF16 gate。gate 支持最后一维步长为 1
的二维张量及三维分头视图。以 [SGLang FP8 分支](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/kernels/ops/elementwise/elementwise.py#L419)
为参考，按 token 计算 sigmoid × attention output，先舍入到 BF16，再用整行 FP32
absmax、1e-10 下限和 nearbyint 生成 INT8 激活与每 token 一个 FP32 scale。
算子保持输入只读。

host-e HCU 上，TP2 的 3,072 宽分片和 1、4、16、128、512、2,048 token 的带 stride
gate 对拍通过，INT8 激活和 scale 同现有 SGLang sigmoid × mul 加 LightOp
per-token INT8 逐元素一致。二维带 stride gate、全零行、空输入、无效 shape
和改变输入的 Graph replay 用例通过。

3072 宽三维 strided gate 的 Graph replay 微测以 SGLang 原地 sigmoid × mul 加
LightOp 分段 INT8 kernel 为基线。1/4/16/128/512/2,048 token 的基线与融合耗时比
依次为 1.06/1.07/1.10/1.15/0.96/1.20。测试用 gate 为 16，使 BF16 activation
在基线的重复原地 replay 过程中保持恒定。计时范围为两步算子和融合算子。

按 3072 宽专门增加四 wave 的三段归约。每个 program 读三段 1024 元素，
先逐元素合并绝对值再做整行归约；其他宽度沿用通用路径。gfx936 代码对象
中，旧版和新版的 `next_free_vgpr` 分别为 57、40，静态 `v_exp_f32`
指令分别为 16、12，barrier 数均为 2，均未使用 scratch。六种 3072 宽
token 数继续与两步基线逐元素匹配，Graph 更新输入及二维 gate 也已复验。

| Token 数 | 两步基线（µs） | 原融合（µs） | 3072 分段融合（µs） |
| ---: | ---: | ---: | ---: |
| 4 | 4.411 | 4.076 | 3.460 |
| 512 | 15.177 | 15.690 | 12.265 |
| 2,048 | 61.557 | 51.112 | 40.148 |

同卡随机穿插三种已预热 Graph 的测量顺序，记录 11 轮的中位数。

### Qwen full attention 接入

`SGLANG_HCU_QWEN_ATTN_SIGMOID_INT8_FUSION=1` 将融合接到 sigmoid gate 与
`self_attn.o_proj` 之间。开关默认关闭，和 GDN、SiLU 的融合开关独立。
仅对 HCU 上已有 gate、使用动态对称 compressed-tensors W8A8、输入已分片的
`o_proj` 生效。BF16 attention 输出满足布局条件时，投影直接消费 INT8 激活
和 FP32 scale。SP、编译及不支持的配置使用原有路径。


host-e 使用同一 plugin 工作树、相同 Qwen3.8-27B Channel INT8、TP2、MTP NEXTN 3/1/4
和完整 target-verify Graph BS1。EvalScope 1.15.0，greedy，seed 42，关闭 thinking，
并发 8，最大输出 4096 token。GDN + SiLU 对照组在 4/5 卡，三融合组在 6/7 卡。

| HumanEval pass@1 | 通过数 |
| --- | ---: |
| GDN + SiLU（同轮） | 159/164 |
| GDN + SiLU + attention sigmoid | 163/164 |
| GDN + SiLU（上一轮） | 160/164 |

三组均无输出截断。两个对照中通过的题在三融合组均通过。此数据为单次模型运行的
得分对照。服务日志确认两 rank 在 target verify、decode 和 prefill 均命中融合。
门控、投影直通及 attention 调用次数的三项接入测试通过。

## 2026-11-09 Qwen3.8 FP8 E5M2 KV 的 HCU FA 路径

用户的 Qwen3.8-27B（`Qwen3_5ForConditionalGeneration`）使用 `fa3`、page 64 和 `fp8_e5m2` 时，官方配置 pass 原先将 backend 改为 Triton，而 PR #22 引入的 HCU pool 仍存储四维 BHSD；真实图片请求因此在 Triton 的三维 KV stride 解析处失败。本次在 plugin 的既有配置 Hook 中补充 Qwen3.5 主模型架构，并在 `dtype=auto` 时读取解析后的模型 dtype。保留物理 HCU、gfx936、BF16、page 64、HCU FA layout、fa3 与 E5M2 的组合限制，其他配置继续调用当前有效 original。

HCU 原生 FA 对该组合使用 BF16 query 与 FP8 KV。新增 `prepare_paged_mha_query` AROUND Hook，避免官方 FA3 分支将 query 额外量化为 FP8；不改 pool 存储、官方源码或 adapter。DTK 26.10 原生 paged attention 的 GPU 对拍证明，decode 与 verify 都忽略传入的非单位 K/V descale。因此本次只支持没有显式 K/V scale 的 KV 路径；发现 scale 时明确报错，不静默丢弃标定值。带标定 scale 的模型不在本次支持范围内。

固定官方 `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `0d5d73bfdaafb20d84235a4096d4b64b73bb1238`，plugin 以 release 的 `23ed5ce0047b281ff0659ca26a30a28c658964df` 为基线。公开配置 pass 的修复前反例为 3 个失败、2 个负例通过；修正后的配置与公开 query Hook 回归共 26 项通过，覆盖有效 original 回退与显式 scale 拒绝。真实 HCU pool 的 BF16 query、FP8 KV、GQA=6、head_dim=256、page=64，query 长度 1/4 的无 scale eager 与每组 3 次更新输入 Graph 重放均通过 FP32 参考对拍，最大绝对误差 0.00390625。非单位 scale 的失败样本保留为 vendor 支持边界证据，不能记为通过。

Qwen3.8-27B TP4 NEXTN 3/1/4 使用 FP8 KV 完成真实图片请求：输入 5568 token（含 1476 image token）、输出 128 token，冷请求实际执行 ViT；重复请求复用 image embedding，但 KV cached_tokens 仍为 0。捕获图片/prefill 与 20 个 decode 轮次的逐 rank trace，测试服务随后关闭。完整模型精度、非 gfx936、其他 page/head 组合与显式 KV scale 未验收。性能比较必须统一 TP、输入、缓存、MTP 接受长度及 profiler 状态；本次功能 PR 不声明 TPOT 因果或跨版本精度等价。前述 mRoPE 缓存修复保留在独立 PR #36，本 PR 不包含它。

本次项目 L0（593 个 Python 文件）、导览重建及快照检查、git diff --check 均通过。服务器没有可用浏览器，导览页面的实际渲染和窄屏截图未验收；未以静态检查代替该项。


## 2026-11-09 FP8 KV 并发变长 prefill 修正

PR #37 的 HumanEval/MATH500 TP2、并发 8 预检触发实际服务退出：BHSD varlen 路径之前先将扁平 query 按 max_seqlen_q reshape 为四维，混合长度批次的 total_q 并非 batch_size × max_seqlen_q，因此 shape 无效。原始失败源码、完整服务日志与请求现场单独保留，该轮不计入模型精度成绩。

本次仅将矩形 query 视图的构造移到 BHSD varlen 分支返回之后；varlen 原生接口继续直接接收扁平 query 和 cu_seqlens_q。单步 decode、固定长度 verify 及关闭 HCU layout 后的既有调用契约保持原路径，不改 adapter/官方源码。

公共接口的 BF16/FP8 变长 prefill 用例在修复前均失败；修复后配置、query 与接口回归共 30 项通过。query_lengths=[3,7]、KV lengths=[67,75]、GQA=6、D=256、page=64 的 BF16/FP8 原生 GPU 输出均匹配 FP32 参考，最大绝对误差 0.00390625。L0、Ruff CI 规则、guide snapshot 与 diff 检查见本次验证记录。当前 prefill Graph 关闭，变长 prefill Graph 未验证；后续 TP2 并发全量精度使用固定新快照重新运行，原先失败尝试不与新结果混用。
## 2026-11-09 mRoPE delta 设备缓存迁入插件

固定组合：official `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `3ad198a3eefcf858ffa425ed1ff5f03543ab4391`、plugin `40dee477cc3e63e038f420e2365916a4921624a1` 加工作区修改。开始前已有随机采样相关的未提交修改，本次保留；不将这些内容计为本次实现。

来源是用户提供的 DAS `schedule_batch.py` 与 `forward_batch_info.py` 差异：为每请求的 mRoPE delta 缓存设备副本，并在 speculative/普通 decode 中直接构造设备端 delta，避免每轮 CPU stack/upload 和 CPU scalar 重建。固定官方版本在 CUDA/ROCm 上同样没有这一请求级缓存机制，因此按职责治理归入 plugin；adapter 和 official 源码保持原样。

实现位于 [mrope_delta.py](../hcu_sglang/mrope_delta.py)，由 plugin 唯一聚合入口注册两个 AROUND 目标：`ForwardBatch.compute_spec_mrope_positions` 与 `ForwardBatch._compute_mrope_positions_decode`。官方 HookRegistry 先应用类 REPLACE，再将方法 Hook 绑定到最终 HCU ForwardBatch；目标合同同步增加这两项。非 HCU 不注册；文本、RL on-policy 和普通 decode 的预计算空间位置继续调用当前有效 original。speculative 调用保留显式 seq_positions 的 draft-extend 路径。

缓存是按输入对象身份索引、由 weakref 回收的进程内 sidecar，不添加或替换 MultimodalInputs 字段，不进入该对象的 pickle/dataclass 序列化。缓存保留 pinned 源及设备副本，按设备隔离；源对象更换或可读取的 tensor version 改变时失效。inference tensor 无 version，沿用请求元数据创建后不再原地改写的约定。首次复制记录 ready event，新的消费 stream 先等待，设备副本通过 record_stream 保持生命周期。请求回收后清理 sidecar。

实际验证：

- `python -m unittest discover -s tests -p test_mrope_delta.py -v`：10 项通过，使用真实 MultimodalInputs、ForwardBatch 构造与官方 HookRegistry，覆盖混合批次、1/3/4 speculative 宽度、显式位置、decode 参考结果、请求复用、源替换/修改、回收、pickle、inference tensor 和有效 original 回退。
- 0、1 号 HCU 分别经完整 plugin 注册及最终 ForwardBatch 分发验证；这是两张卡各自的设备级测试，不是 collective 测试。每卡旧 spec 路径五次调用观测到 5 次 pageable 阻塞 CPU→GPU `aten::_to_copy`；新路径首次 1 次 pinned non_blocking 上传，后续 5 次 spec 加 5 次普通 decode 的 `_to_copy` H2D 为 0。该计数不覆盖旧 `torch.tensor(device=...)` 内部直接上传，不能将其写为全部 H2D 数量。跨 stream 消费、改变位置输入后两次真实 CUDAGraph replay 均通过。
- TP2 Qwen3.8-27B、MTP NEXTN 3/1/4（服务归一化为 EAGLE）、decode Graph 开启，真实服务验收通过。`17×19` 回答 `323` 且正常 stop；图片请求记录 1476 image tokens、21 completion tokens 且正常 stop。另一个固定 32-token 的原生生成请求记录 8 次 verify、24 个 proposed/correct drafts，用于确认实际 MTP 执行，不作为精度或吞吐结论。完整请求响应与有效配置见证据目录；服务保留在容器 localhost:30523。

证据目录 `${EVIDENCE_ROOT}` 为本次容器的 `/sgl/mtp-mrope-plugin-20261109-01`，包含原始基线状态、已有 dirty 的备份、CPU/GPU 日志、可重放 GPU probe 与 `gpu-results.json`。GPU probe 首次计数断言误将 direct tensor 构造计为 `_to_copy`，保留 `gpu-probe-attempt1.log`；修正检测口径后重跑通过，未因此修改实现或放宽数值断言。

已存在的可选 diffusion Hook 解析失败与 adapter CuTeDSL 缺 CUDA binding 软错误保留在日志，不属于本次修复和验证范围。尚未进行端到端性能 A/B、全模型精度、并发压力及其他模型/硬件验收；单个元数据上传消除不等于所有 MTP 空泡均已消除。网页导览重建后做结构/快照检查；当前服务器没有浏览器可执行文件，实际浏览器截图、交互和窄屏检查未执行。

### 2026-11-09 同步 sample 合入后的 release 基线

重新获取 `release/sglang_v0.5.22` 后，plugin 基线为 `23ed5ce`（NEXTN 随机采样修复 #35 已合入），adapter 基线为 `0d5d73b`，official 仍固定为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。远端 release 历史已改写：同步前保留两仓旧 HEAD 的本地 backup 分支与插件完整 stash，并保存所有未提交文件。adapter 新旧 tree 完全一致，仅 commit 身份变化。旧工作区的 sampling 实现与上游仅差一个文件末尾空行，兼容 Hook 和 sampling 测试逐字一致，故保留最新已合入版本。

本次只恢复请求级 mRoPE 设备缓存、聚合入口、两个目标合同和针对性测试；沿用上游其他新增内容，重新生成导览。原始迁入和 GPU/服务/性能结果仍归属于上节记录的旧组合，不冒充更新后的重跑结果。同步前后的证据位于 `${REAPPLY_EVIDENCE_ROOT}`（本次为 `/sgl/mrope-reapply-latest-20261109-01`）。此前用户要求的 指定节点图片测试和 trace 已完成并关闭服务。本次同步后 14 项针对性回归通过（mRoPE 10 项、已合入 sampling 4 项），L0、导览生成/快照检查和 git diff --check 通过；未重启模型，未在新组合重测 GPU/模型服务与性能。当前服务器无浏览器可执行文件，导览实际浏览器渲染、交互及窄屏检查仍未执行。

### PR #36 序列化测试安全扫描修正

原测试对当场生成的 pickle payload 做 round-trip，触发 HYGON pickle 反序列化扫描告警。当前使用受约束的 Pickler 写入真实 MultimodalInputs，再通过 pickletools 静态检查字段；reducer_override 拒绝缓存 tensor 进入序列化，并直接序列化该 tensor 验证拒绝分支确实生效。覆盖默认和最高协议，保留缓存隔离断言，消除反序列化调用。

同时按现有仓库模板为本次两个新增 Python 文件补齐 HYGON/Apache-2.0 文件头，对应新增源码归属复核告警。运行时逻辑保持原样；14 项针对性回归通过，文件头补齐前后可执行 AST 一致；L0、导览生成/快照检查及 diff 检查通过。

## 2026-11-09 EAGLE verify-sync 钩子退役回补 v0.5.22

退役基线：`_sync_eagle_verify_outputs` 为 sglang-das fork 树独有符号（0.5.22 基线 15c7204，eagle_utils.py:96，整 TP 组广播，b60d3a2 由 AROUND 收敛到 attn TP/CP 组）；official v0.5.22@baa9befa381511cd4d56f83980951e5a45fffc6d（即 v0.5.22 tag）及上游 main 全史无此符号（`git log -S` 全 refs 零命中），verify 同步内联于 `eagle_sample`（:893/:929/:1058），dp-attention 时上游自愈选 `attn_tp_group`。plugin 与 adapter 不需支持 sglang-das fork 树，钩子在全部受支持宿主上无消费者；无条件注册仅在官方树上产生每进程一条 `Failed to apply hooks`（2026-11-09 S1 gfx938 启动 10 次，main 基线即有，早于 #30）。

回补范围：与 main #33 同形。`hcu_sglang/distributed_backend.py` 删除 `around_sync_eagle_verify_outputs` 与注册项（-15 行，六个 parallel-state 常驻钩子不动）；`tests/contracts/hcu_source_alignment_targets.json` 删除该条目；新增 `tests/test_eagle_sync_hook_removed.py` 钉死源树零提及、契约零条目、常驻钩子在册。回补判据为治理 §6 ②类（锚点在本 release 树存在）。先后 rebase：到 23ed5ce（#35 NEXTN 随机采样）契约 JSON 冲突，解为保留 #35 新增 `_can_use_sparse_uno_tree_target_sampling` 与 `sample_uno_tree_target_tokens` 两条并维持本条删除；到 7983c61（#36 mRoPE delta 设备缓存）devlog 尾部双追加冲突，解为 #36 条目在前、本条在后两存。

实际验证：离线 pytest 钉死测 3 passed（pristine 1b7609e 基线上源提及与契约条目两断言红）；`python -I -m py_compile` 通过；`python -I ci/l0_gate.py` passed 0 errors；提交 blob 无 CR。未验证项：未在 HCU 上重跑 MTP+attn-DP 组合（退役不改变官方树运行时行为，钩子本就未挂上）；S1 启动 10 次报错消失未实测复现；GPU/整模型精度不在本次范围。main 线同形 #33 与本 PR 树间独立，任一先合不影响另一。


## 2026-11-10 PR #37 query 运行时门控收窄

基线为 PR 分支 `b79fceedd6dd4a1039b1a1b6db25ba9b0276c23f`、official v0.5.22
`baa9befa381511cd4d56f83980951e5a45fffc6d` 与 adapter
`0d5d73bfdaafb20d84235a4096d4b64b73bb1238`。在独立 checkout 修复，未修改已安装的
plugin、adapter、official 源码，也未启动或停止模型服务。

`FlashAttentionBackend.__init__` 的 `_hcu_bf16_fp8_kv_query` 新增两项必要条件：后端实际
`page_size == 64`，且模型只有一个明确的 Qwen3.5 dense 架构名。白名单是
`Qwen3_5ForConditionalGeneration`、`Qwen3_5ForCausalLM` 与
`Qwen3_5ForCausalLMMTP`；后者保留 NEXTN draft runner。继续保留 gfx936、HCU layout、
FA3、E5M2 KV、非 MLA 的原门控，以及调用时 BF16 query、head dim 和 RoPE 的限制。
未知架构、Qwen4、Qwen3.5 MoE 和非 64 page 均回到传入的有效 `original_fn`。

新增回归通过官方真实构造函数及 HookRegistry 同时应用 init/query hook，覆盖 model_runner
的位置与关键字传参。Qwen4 主模型与 MTP、非 64 page、未知/缺失架构的 prefill/decode
均与上述固定 official 的真实 `prepare_paged_mha_query` 方法对照，检查 E5M2 query、
展开后的 K/V descale 数值、形状、storage，以及有效包装链被调用。scale 覆盖缺省、显式
单位 scale 和非单位 scale。Qwen3.5 page 64 保留 BF16，无 scale 时不调用 fallback；
有 scale 时保留原来的明确拒绝，未声称 DTK kernel 支持 descale。

实际验证：修复前同一批回归为 48 failed、32 passed，失败全部来自范围外 query 分发；
修复后 query 与配置分发回归共 96 passed。使用真实 CPU torch tensor 和固定官方方法，
GPU 对测试进程不可见；仅将导入所需的硬件探测及构造所需的分布式/runtime context 替为
测试配置，没有替换 query 分发方法。结果属于 Python 分发回归，不是 GPU 数值或性能验证。

证据保存于 `${EVIDENCE_ROOT}`（本次目录名 `pr37-query-gate-20261110-01`），包括
`baseline.json`、CPU 测试入口及 red/green 日志。GPU、Graph、模型精度与端到端性能未重跑；
当前节点没有空闲卡。导览仅同步代码和开发记录，未修改页面布局；实际浏览器渲染、交互与
窄屏截图未重新验收。


补充检查：L0（598 个 Python 文件）、导览重建/快照、migration plan 快照和
`git diff --check` 均通过；mRoPE、生成源码约束、导览与 EAGLE hook 退役检查合计
21 passed（另有 11 个 subtests passed）。全量 unittest 在此隔离执行方式下为
127 tests、2 failures、1 import error、13 skipped，没有记为全量通过。两个失败分别是
既有 CLI 假模块缺少 `field_names`，以及子进程自动执行 adapter bootstrap 后已导入 torch；
将本次运行时改动暂时还原到基线重跑 `test_hcu_runtime.py`，同样为 6 tests、2 failures，
随后完整恢复修复。mRoPE 的 import error 来自禁用 GPU 后官方模块导入期硬件探测；
使用上述 CPU 探测夹具后其 10 项测试均通过。未修改这些无关实现与测试来消除告警。

## 2026-11-10 修复 plugin 与 adapter 组合的 JIT 头文件顺序

- 基线：SGLang `baa9befa38`（v0.5.22）、adapter-das `0d5d73b`、sglang-plugin-das `c6ec4f5`。
- DeepSeek V4 的 JIT 源码由 plugin 覆盖后，adapter 缓存的默认头文件路径仍可能优先命中旧版 `sgl_kernel/utils.cuh`。这会导致 SwiGLU 量化内核缺少 `SGL_GRID_CONSTANT`，也会导致 TopK V2 缺少 `coarse_bin_bounds` 等定义。
- [JIT overlay loader](../hcu_sglang/jit_overlay_loader.py) 只对使用 overlay 源码的编译，把 plugin 头文件目录放在主机及 GPU 编译器参数的开头。[回归测试](../tests/runtime/jit_overlay_contract.py) 覆盖 adapter 持有独立默认路径列表时的 Ninja 参数顺序，并验证调用方编译参数仍然传递。
- 实测：JIT overlay 合同测试 5 项通过。在启用 adapter 的 `gfx936` 容器内，用独立 JIT 缓存成功编译并加载 `silu_and_mul_clamp` 和 `topk_v2`，两份 Ninja 文件均将 plugin 头文件路径排在 adapter 缓存路径之前。探针日志为 `hcu-jit-overlay-fixed.Serpwy/probe.log`。
- 验证范围：本次覆盖 JIT 编译、加载和头文件顺序。DP8/EP8 服务启动、DSpark 图捕获和内核数值结果未验证。

## 2026-11-10 接入 SlimQuant W4A8 DeepEP masked HIPC

- 基线：SGLang `baa9befa38`（v0.5.22）、adapter-das `0d5d73b`、sglang-plugin-das `c6ec4f5` 加工作区 JIT 头文件修复。对照 DAS `2c841655fe` 的 `forward_groupgemm_w4a8_marlin_masked`。
- 范围：启用 `SGLANG_USE_W4A8_MASKED_HIPC` 且权重走 SlimQuant Marlin 的 DeepEP HIPC 打包时，仅配置 low-latency 为 INT8 dispatch。复用现有 `DeepEPMoE.run_moe_core` Hook；[masked 计算](../hcu_sglang/layers/moe/deepep_w4a8.py) 执行 gate/up GEMM、SiLU/带 clamp 的 INT8 量化及 down GEMM。保持 checkpoint scale 和 combine 的原始 TopK 元数据。
- [回归](../tests/runtime/deepep_w4a8.py)：修改前复现 `forward_deepgemm_masked is deprecated`；修改后 adapter 组合测试 3 项通过，覆盖两段 GEMM、LL 配置与原调用委托。
- 单卡：在 `gfx936` 上用模型 MoE 维度和 EP8 的每卡 32 专家构造合成输入，adapter 组合走到当前容器 `deepgemm` 的 masked HIPC 内核，首个 GEMM 选中 mode 1322 后返回 `no kernel image is available for execution on the device`。数值对拍和 Graph replay 未完成。
- 本次在 masked 阶段停下供审阅。normal contiguous HIPC、DP8/EP8 + DSpark 服务启动与生成待后续验证。

## 2026-11-10 接入 SlimQuant W4A8 DeepEP normal contiguous HIPC

- 基线：SGLang `baa9befa38`（v0.5.22）、adapter-das `0d5d73b`、sglang-plugin-das `c6ec4f5` 加 JIT 和 masked 工作区改动。对照 DAS `2c841655fe` 的 `forward_deepgemm_w4a8_marlin_contiguous`。
- 在已有 SlimQuant HIPC 打包分支中处理 `SGLANG_USE_W4A8_CONTIGUOUS_HIPC`。normal 模式只配置该路径的 INT8 dispatch 和 256 行专家对齐。[contiguous 计算](../hcu_sglang/layers/moe/deepep_w4a8.py) 复用 scatter/gather、SwiGLU clamp 量化和已打包的 HIPC 权重，gather 应用一次 TopK 权重后交给 normal combine。
- [回归](../tests/runtime/deepep_w4a8.py)：修改前复现 `forward_deepgemm_contiguous is deprecated`；adapter 组合 6 项通过，覆盖 normal dispatch 的 INT8/对齐、空包和错位计数、加权 gather、masked 和已有分支委托。
- 单卡：`gfx936`、32 专家、hidden 4096、intermediate 2048 的合成输入通过 scatter，首个 GEMM 报 `W4A8 WASP kernel launch failed`。另用手工构造的对齐 `m_indices` 直调 `deepgemm`（`2.1.0+das.dtk2610.b061ec7`），默认 mode 1006 复现同一报错，mode 1002 报 `no kernel image is available for execution on the device`。真实 GEMM 数值对拍、Graph 和 DP8/EP8 + DSpark 服务待验证。

## 2026-11-11 修复 Uvicorn 多 tokenizer worker 的 SlimQuant 校验

- SGLang v0.5.22 的 Uvicorn 子进程从 ASGI 导入字符串启动。子进程构建 ModelConfig 时需要先注册 plugin 的 SlimQuant 量化别名。
- [HTTP worker 入口](../hcu_sglang/http_worker.py) 通过现有 Hook 注册链替换 SGLang 的多 worker ASGI 导入目标。子进程调用官方 load_plugins，再取得原 ASGI 应用。
- 在 40539 的 HCU adapter 组合容器中，以两个独立进程执行真实 Uvicorn Config.load 和同一 checkpoint 的 ModelConfig 构造。旧入口复现 slimquant_w4a8 与 slimquant_marlin 不匹配，新入口解析为 slimquant_w4a8_marlin。L0 通过。完整八卡 HTTP 服务及 Granian 路径未验证。

## 2026-11-11 对齐 DSpark verify 返回值

- SGLang v0.5.22 的 TargetVerifyResult 只提供 logits_output 和 can_run_cuda_graph，idle verify 只参与集合通信。插件的两处指标读取导致正常和空闲 DP rank 都在 decode 阶段报 AttributeError。
- [DSpark worker](../hcu_sglang/speculative_dspark_worker.py) 按上游返回值完成 decode，沿用 GenerationBatchResult 的可选指标默认值。prefill 仍从提供该字段的模型输出传递指标。
- 本次覆盖源码与本地回归检查。真实请求和此前 GPU VMFault 待服务复测。

## 2026-11-11 诊断 Torch FlashMLA KV 索引

- 40539 的 HSA 队列异常和 Python 栈指向 DSpark eager verify 期间的索引操作。用 `SGLANG_DEBUG_FLASHMLA_KV_INDICES=1` 在 Torch FlashMLA gather 前核对 cache 容量。日志采样越界位置、页号和 topk_length。
- 有效槽越界在 gather 前报错。被 topk_length 屏蔽的越界槽改为安全索引，并继续应用原有 logits mask。诊断只在 eager 路径同步检查。
- 验证范围为 CPU 合成索引、启动脚本语法及 L0。实际请求与 VMFault 复测待运行。

## 2026-11-11 定位 DSpark eager VMFault 的 GPU 提交范围

- 17:43 的 VMFault 在 Torch FlashMLA 索引检查的同步点浮现。用 `SGLANG_DEBUG_DSPARK_VMFAULT_SYNC=1` 标记 non-compact target verify、target embedding 与 Torch FlashMLA 入口的当前流同步边界。
- 每条日志包含 rank、阶段、设备和张量形状。同步前后分别打印 begin 和 done。检查仅在 eager 中运行，服务由用户复测。

## 2026-11-11 定位 target verify 的 SWA 映射读取

- 18:35 的 VMFault 出现在 target verify 开始同步成功后、词嵌入调用前。AQL 中的 6 个元素和 492545 的索引维度与 full-to-SWA 映射吻合。
- 沿用 `SGLANG_DEBUG_DSPARK_VMFAULT_SYNC=1`，在目标模型的 SWA 映射前记录索引和表的设备指针、长度及最多 16 个输入位置。当前流同步分别覆盖读取输入位置之前和映射查询之后。日志区分 PyTorch 索引越界、-1 哨兵和其他负索引。
- 现有映射行为保留。诊断只在 eager 的 target verify 模式执行，真实请求复测由用户启动。

## 2026-11-11 修复 HCU speculative KV 槽位读取

- 40539 未注册 vendor hcu_assign_extend_cache_locs 时，adapter 原 fallback 将未初始化的输出反向写入 req_to_token。DSpark 的第六个槽位越界使 SWA 索引 VMFault。切回官方实现后，99 次 target verify 完成并返回 HTTP 200。
- 修复位于 adapter-das 的 hcu_adapter/kvcacheio_allocator.py。HCU 张量复用上游 Triton gather，CPU 兼容路径读取表并写满输出。回归覆盖 int32 表转 int64 输出、跨请求偏移和输入表保持原值。
- 移除本轮添加的 SWA、DSpark 和 FlashMLA 临时日志及脚本开关。服务级复验仍需使用修复后的 HCU 入口。
## 2026-11-10 hook 目标守卫：启动 traceback 归零

问题来源：2026-11-09 Qwen3.8-Flash-Next W4A8 PD 压测的 `psg.out` / `dsg.out` 各含 226 条 traceback，其中 210 条是 `Failed to apply hooks to <target>`，覆盖 15 个目标 × 7 进程 × 2 次启动；另有 16 条 adapter 侧 `No module named 'cuda'`。服务运行期零 traceback，压测 1269 条请求全 200。分析见 `811/sglang-pd-log-analysis-20261110/`。

基线：plugin `c6ec4f5`、adapter `0d5d73b`（`release/sglang_v0.5.22` 最新），official v0.5.22 仍为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。

15 个失败目标里 14 个是 multimodal/video-generation 面（Wan2.2 / LTX2 / MiniMax-H3 的 config 与 runtime），文本模型永不加载；核对官方树后确认这些符号**存在**，日志里的 `AttributeError: module 'sglang.multimodal_gen.configs' has no attribute 'pipeline_configs'` 源于子包懒加载链在 `diffusers` 处中断（官方 `pyproject.toml` 把它放在 `[project.optional-dependencies].diffusion` 可选组）。第 15 个 `_sync_eagle_verify_outputs` 已由 74f7f33 退役。

plugin 侧改动：新增 `hcu_sglang/hook_guard.py`，在 `register()` 最前面调用 `install()`，包装 `HookRegistry._apply_target` 与 `apply_hooks`。选中 `_apply_target` 而非 `register`，因为"先解析再过滤"会误判——部分目标模块要等所有插件注册完才可导入；现方案先走原路径、只接管**失败**的那次，能解析的目标行为逐字不变，且 `HookRegistry._hooks` 保持插件声明原样，目标合同工具不受影响。失败目标按异常类型分组，在 `apply_hooks` 结束后打一条 INFO 汇总。`HCU_HOOK_GUARD=0` 退回原行为。

`Multiple AROUND hooks`（112 条）**不处理**：`w8a8_lightop` 与 `w8a8_aiter` 两个 AROUND wrapper 在调用期按 runner backend 互斥自门控，注册期删任一个会永久关闭对应量化路径，而不是跳过判断。要消除该提示须把每对合并为单个分发 wrapper，属量化语义改动，需设备验证，另立任务。

adapter 侧改动：`gdn_cutedsl_fallback.install()` 增加 `_cutedsl_unavailable()` 预探针，`ImportError` 且 `exc.name` 为 `cuda`/`cuda.*` 时记 INFO 并返回，不再让 `bridges/sglang.py` 的 `except` 打整栈。其它 ImportError 仍向上抛，真故障依旧可见。

实际验证（本机 Python 3.10，无 torch、无 HCU）：

- `tests/test_hook_guard.py` 6 项通过（假 registry）：缺目标跳过并汇总、多个缺目标共一行、幂等、`HCU_HOOK_GUARD=0` 生效、重复 AROUND 完整保留、`apply_hooks` 体内真异常不被吞。
- `tests/runtime/hook_guard_real_registry.py`：加载官方 `hook_registry.py` 原件，0 条 ERROR、1 条汇总、对照目标仍 patched、两个 AROUND wrapper 均执行。
- `tests/runtime/hook_guard_replay.py`：回放日志中全部 15 个真实失败目标，未加固 15 条 ERROR + 15 条 `Failed to apply hooks`，加固后 0 + 0，1 条 INFO 汇总列出全部目标，对照目标仍 patched。
- adapter 探针用 stub torch 验证：`cuda` 缺失 → INFO 并返回 None；`onnxruntime` 缺失 → 照常抛出。
- 既有 `tests/test_eagle_sync_hook_removed.py` 3 项仍通过；`py_compile` 通过。

未验证项：未在 HCU 上重启 P/D 做端到端复验（缺少 `/home/Qwen3.8-Flash-Next` 环境与设备）；226 → 12 的实际条数变化来自静态回放，不是真机日志；`Multiple AROUND hooks` 仍存在；multimodal 根因（可选依赖缺失）未改变，只是不再刷屏。

## 2026-11-10 真机验证：hook 守卫与已知重复对静音

验证环境：节点 host-e，容器 `<qwen-container-a>`，8×BW1000 64GB，镜像 DTK 26.10。单实例 TP4/DP4/EP4、EAGLE 3/1/4，4 卡，端口 8291。脚本 `811/verify16/run_hook_check.sh`（新增，直接 exec + `python3 -u`，日志由外层重定向）。基线 `0f329e9`，改动 `2c52c9e`。

启动期实测（同一份参数、同一批卡）：

| 指标 | 基线 `0f329e9` | 改动 `2c52c9e` |
|---|---|---|
| `Traceback (most recent call last)` | 105 | **1**（外部占卡导致的 OOM，非 hook） |
| `Failed to apply hooks to` | 105 | **0** |
| `Multiple AROUND hooks` | 56 | **0** |
| `hcu hook guard: skipped` | — | 7（7 个进程各一条，各列出同一组 14 个目标） |
| `CuTeDSL fallback skipped` | — | 8 |

基线在 2262 行、`Application startup complete` 出现后取的数；改动版在 625 行、因外部占卡 OOM 退出前取的数，两者进程数一致（7），可比。基线的 105 = 15 目标 × 7 进程，改动的 0 与之对应。

真机验证纠正了两处只有实跑才会暴露的问题：

1. **汇总日志在 INFO 级别会丢**。第一版用 `logger.info`，实测 `Failed to apply hooks` 已归零但汇总行完全不可见；插件自身的 `optimization hooks registered` 同样缺失，而 SGLang 自己的 WARNING 可见。原因是 `register()` 跑在 SGLang 配置 logging 之前，root logger 的 last-resort handler 丢弃 INFO。汇总改用 WARNING 后稳定可见（提交 882e09a）。adapter 的 CuTeDSL 跳过提示同理改为 WARNING（adapter 提交 a39bdf6）。
2. **`Multiple AROUND hooks` 不能靠合并或删注册消除**。审计 8 个目标后确认：`w8a8_lightop` 与 `w8a8_aiter` 的两个 wrapper 都按各自 runner backend 门控，`unquant` 的 marlin 侧额外要求 `layer._marlin_w16a16_moe_packed`，`eplb` 的 placement 与 integration 各自先调 `original(server_args)` 再校验 —— **所有 wrapper 在门控未命中时都 `return original(...)` 透传**，链式调用不会丢失。因此重复注册本身安全，但注册期无法择一：`get_moe_runner_backend()` 在注册时仍是 AUTO，要等 `ServerArgs` 解析后才确定。

   处理方式取中间路线：不合并语义、不删注册，只在 logger 上过滤该目标的这条提示，白名单 `SAFE_AROUND_PAIRS` 显式列出 8 个目标及各自的安全理由；不在名单内的新重复仍会告警。`HCU_HOOK_KNOWN_PAIRS=0` 恢复提示（提交 2c52c9e）。

离线与真实 registry 验证：`tests/test_hook_guard.py` 8 项通过；`tests/runtime/hook_guard_known_pairs.py`（新增）用官方 `hook_registry.py` 验证已知对被静音、未知目标仍告警、同 logger 其他警告不受影响；`tests/runtime/hook_guard_replay.py` 回放 15 个真实失败目标，加固前 15 条 ERROR、加固后 0 条 + 1 条汇总。

未完成项：因其他任务在验证中途占满 8 张卡（各约 59GB，本容器不持有 kfd），改动版未跑到 `Application startup complete`，**未做推理请求验证**。基线那次是完整到 ready 并用 `1+1=` 得到 `3` 的。改动只影响插件注册期的日志分流，不参与前向计算，但仍应在空闲卡上补一次到 ready 的冒烟。

环境侧教训（记录以免重复踩坑）：`verify16/env.sh` 无条件重设 `PYTHONPATH`，在 source 之后覆盖才有效，否则测的仍是软链接指向的旧工作树；`docker exec -d` + `nohup` + `exec` + `tee` 组合下日志会落到外层驱动文件，改用直接 `exec` 并由外层 `>` 重定向、`python3 -u` 无缓冲后可稳定落盘。

## 2026-11-10 host-d 单实例 DP2/EP2 验证：与 PD 分离无关

问题：2026-11-09 那批 hook 噪音是否只在 PD 分离下出现。结论：**与部署形态无关**。`load_plugins()` 在每个进程启动时都调用一次 `apply_hooks()` 并遍历全部注册目标，PD 分离只是把进程数翻倍，所以条数看起来更多；单实例同样会全量触发。CuTeDSL 提示同理，属 adapter bootstrap 的依赖探测。

验证环境：节点 host-d，容器 `<qwen-container-b>`，单实例 TP2/DP2/EP2（原计划 TP4，因卡 0/3/4/5/6 被其他租户占用，改用空闲的卡 1、2），端口 8291，脚本 `811/verify16/run_host-d_ifb.sh`（新增）。改动 `2c52c9e` + adapter `a39bdf6`。

结果（664 行，`Application startup complete` 出现，`/health` 200，`1+1=` 返回正确算术序列）：

| 指标 | 值 |
|---|---|
| `Traceback (most recent call last)` | **0** |
| `Failed to apply hooks to` | **0** |
| `Multiple AROUND hooks` | **0** |
| `hcu hook guard: skipped` | 5（各进程各一条，各列同一组 14 个目标） |
| `CuTeDSL fallback skipped` | 6（一条 WARNING，非堆栈） |
| `Application startup complete` | 1 |

这条链路同时补上了 host-e 那次缺的「到 ready + 推理」验证。

host-d 环境本身跑不动这套组合，需要先补五项前置条件（均为容器差异，与代码无关）：

1. `pip install ipython`：`sglang/utils.py` 顶层 `from IPython.display import`，缺失会让 adapter 的 `platform_seam`、`dist_bc` 等 seam 连锁失败。
2. `pip install gguf`：缺失时 adapter 的 slimquant 桥接装不上。
3. `pip install scipy`：`hcu_sglang.layers.attention.current_dsa.rotation` 顶层 `from scipy.linalg import hadamard`，缺失会让插件 `register()` 在 `current_dsa` 处中断，**后续所有注册（含 `slimquant_w4a8_marlin` 量化方法）全部丢失**，表现为 `--quantization slimquant_w4a8_marlin` 报 invalid choice —— 这个症状极具误导性，容易被当成 ABI 问题。
4. `pip install soundfile`：`sglang.srt.entrypoints.openai.audio_chunking` 顶层导入。
5. `pip install -e . --no-deps --no-build-isolation`：host-d 没有 editable 安装，`sglang.srt.plugins` entry_point 为空（`[]`），插件完全不会被加载。安装前需 `git config --global --add safe.directory` 两仓路径，否则 setuptools 读版本号时因 dubious ownership 失败。

`hook_guard` 在 host-d 上还额外验证了一个设计点：`apply_hooks` 用 `try/finally` 发汇总，即使 `register()` 中途抛异常（如上述缺 scipy），汇总仍会照常打印——日志里能看到汇总行出现在 `register()` 失败之后。
## 2026-11-20 Qwen MLP 的 SiLU + mul + INT8 量化

`SGLANG_HCU_QWEN_SILU_INT8_FUSION=1` 启用 HCU 上 Qwen3.5/3.8 所用
`Qwen2MoeMLP.forward` 的 `gate_up_proj → SiLU + mul + 逐 token INT8 量化 → down_proj`。
开关默认关闭，与输入归一化和 GDN 输出融合独立。通过
`lightop.activation.fuse_silu_mul_quant` 将 INT8 激活和 FP32 scale 直接交给
动态对称 compressed-tensors W8A8 的 rank-local `down_proj`。GEMM 输出 dtype
和 TP reduction 沿用现有路径。FP4、sequence parallel、编译、RL 确定性模式、
不兼容输入和缺少 LightOp 入口均继续走原有路径。

在 host-e 上按 Qwen3.8-27B INT8 TP2 的 rank-local 8,704 维 MLP 宽度做算子对拍。
随机 BF16 输入的 1、4、32、128、512、2,048 token 的 INT8 激活与 FP32 scale
均匹配现有两算子路径。全零行的融合与基线 scale 分别为 0 和约 7.87e-13，
反量化结果均为 0。新增门控和投影用例及既有 GDN 用例共 5 项通过。

同卡 Graph replay 微测按每次 activation + quant 的耗时统计。分片宽度 8,704，
1 token 为 8.54 → 6.83 微秒，4 token 为 8.67 → 6.87 微秒，
512 token 为 45.24 → 30.32 微秒。六个点耗时比为 1.25–1.49×。

host-e 以 TP2、MTP NEXTN 3/1/4、完整 verify Graph BS1 同时打开 GDN 和 MLP 融合。
两 rank 在 target-verify Graph 捕获时均命中 MLP 融合。真实 chat 请求均以 stop
结束，数学和地理短答与当前基线相同。64-token 原生生成文本相同，两组均执行
16 轮 MTP verify。


以同一 plugin 工作树在同一对 HCU（6/7）按顺序运行两组 EvalScope 1.15.0 HumanEval，
两组都开 GDN，仅切换 SiLU。两组使用 TP2、MTP NEXTN 3/1/4、完整 verify Graph
BS1、greedy、seed 42、关闭 thinking、4096 输出 token 上限和请求并发 8。
逐题输入和标准答案一致，两个服务的有效运行配置一致。

| HumanEval pass@1 | 通过数 | 得分 |
| --- | ---: | ---: |
| 只开 GDN | 159/164 | 96.95% |
| GDN 和 SiLU 同开 | 160/164 | 97.56% |

两组均完成全部 164 题且无截断。有 2 题仅只开 GDN 组通过、3 题仅双融合组通过。
前一版本的只开 GDN 历史成绩为 161/164。当前对照覆盖单轮模型精度。

## 2026-11-05 DeepSeek V4.1 TP8 首次生成的 KV 索引与 DSPARK 结果

固定 official baa9befa、plugin 0aa4114d、adapter 918f850d。原配方在 gfx938
捕获 20 个 target verify 图后出现 VMFault。驱动队列记录了 5 个 8 字节索引元素。
在真实 loader 的 cache-locs Hook 上复现：读取两行各 6 个槽位导致请求表
12/32 个元素变化。当前 adapter 的无 vendor 算子回退把未初始化的输出反写入表。
plugin 保留 OOT provider 优先级，只在注册了对应 vendor 算子时调用它，
否则委托 AROUND 的有效 original。原 target 集合及 env 契约不变。
GPU 回归验证输出、表只读和改变行/偏移的 Graph 重放；固定官方 OOT
dispatch nodeid 通过。仅此 Hook 的调用路径纳入本轮范围。

独立诊断轮中 live/static 草稿槽位相同，执行越过 target verify 后遇到第二个错误：
固定官方 TargetVerifyResult 无 expert_distribution_metrics，接收方
GenerationBatchResult 有此可选字段。插件在读取时处理缺省，保留支持该
字段的 provider 值。诊断代码只用于取证，交付 wheel 移除。
最终 wheel SHA256 为 9604f68990a3b68c907163c9261cc4f83e656ac02f4e95ed9dc565e8083af526；
721 个包文件与安装目录、plugin 源码一致。host-i 在 2026-11-05 第八轮使用
原始 TP8/DP1/EP1、DSPARK、完整 decode Graph 配方启动，五题得到 323、
Berlin、Tokyo、LANTERN-8306、12，均为 stop。请求后健康检查 HTTP 200。
官方仓库与验证副本的 10,592 个 tracked 文件哈希一致。此结果覆盖本次短问答；
原始 JSON 和服务日志在验证目录 logs/host-i/attempt-8。两项修复均位于 plugin。
DTK26.10/Python3.12 镜像中的真实插件发现、构造和 AROUND 分发已通过：两组八 rank 的 Q/K 共 32 项逐元素匹配原生；同一 Graph 更换输入后重放两组 Q/K，也均逐元素匹配。FP32 canonical cache 对象未变，typed memo 为 BF16，关闭开关后的构造保持原分支。记录为任务产物 `rope-runtime-v4.json`；固定参考和捕获哈希见 adapter-das `docs/glm5.3-w4a8-attention-alignment.json`。offsets 与融合 KV-store 保留原语义，但本轮组件不声称覆盖这些调用。移除观测后的六组模型数值合同仍待复测；组件通过不等于模型精度通过。
## 2026-11-10 KDA 前缀缓存 track mask 在无 dispatcher 时解引用崩溃

完成模块/行为：`hcu_sglang/layers/attention/linear/kda_backend.py` 的 `_KdaMethods.init_forward_metadata` 在构建 mamba track mask 分支时无条件读 `self.kernel_dispatcher.extend_kernel.uses_state_checkpoints`。HCU 构造函数把 `kernel_dispatcher` 置为 `None`（三条 KDA backend 全部强制 Triton，并改用 `HcuKDAKernel`），该分支一旦进入即 `AttributeError: 'NoneType' object has no attribute 'extend_kernel'`。改动为守卫条件增加 `self.kernel_dispatcher is not None and`，一行、无注释。

该分支只负责构建 FlashInfer KDA prefill checkpoint plan。`FlashInferKDAPrefillKernel.__init__` 在非 SM100/SM103 设备上主动拒绝，因此任何 HCU 配置都无法走到它；HCU 侧 track mask 由 `return_intermediate_state=forward_metadata.has_mamba_track_mask` 加 `_track_mamba_state_extend` 承担，跳过该分支不丢失行为。上游 sglang 同名代码有同样的裸解引用，但上游从不清空 dispatcher，缺陷仅由 HCU 覆写引入。

问题来源：Kimi-K3.1 W4A8 服务（gfx938）在图捕获阶段崩溃，调用链 `eager_runner._execute_extend` → `hybrid_linear_attn_backend.init_forward_metadata` → 上述行；先排除的 OOM、JIT 与 route_radix 均非原因。

实际验证：先在 `tests/runtime/fix_kda_backend.py` 加两条用例——真实 `ForwardBatch`、真实 `HybridReqToTokenPool`/`KimiLinearCacheParams`/`KDAAttnBackend` 构造下，HCU 形态（`kernel_dispatcher=None`）执行 tracked prefill 得到 `has_mamba_track_mask=True`、`conv_states_mask_indices=[1]`、`track_ssm_final_src` 等于 `mamba_cache_indices`、`num_state_checkpoints=0`；对照用例把 dispatcher 换回 `uses_state_checkpoints=True` 并断言 FlashInfer plan 仍被调用一次。修复前 1 error 落在 `kda_backend.py:390`，修复后 KDA 用例 7 项全过（`Ran 7 tests in 76.327s`）。真机：`The server is fired up and ready to roll!`，prefill 与 decode 图捕获均完成；全量 93 层随后在双机 TP16 上加载完成（单卡权重 101 GB）、服务就绪、chat completions 返回 200。门禁：L0 557 Python 文件 + 8 Skill 零错误；`validate_plugin_runtime.py` 598 注册 / 584 应用，14 项未应用仍为既有 `sglang.multimodal_gen.*`（缺 `torchaudio`/`quack`），本轮未新增 hook。

未验证模式：DFLASH 投机路径、prefix caching 命中下的 track mask 复算、非 HCU 设备回归（本次改动在 `is not None` 为真时逐字节等价）；全量服务的输出数值正确性未在此路线上确认。

## 2026-11-10 MoE route radix 在 HCU 上放行 Triton 路由

完成模块/行为：`hcu_sglang/kernel_compat.py` 新增 `around_moe_route_radix_covered`，在 HCU 上直接返回 `False`，其余平台转发原实现。注册到 `sglang.kernels.ops.moe.moe_route_radix.covered`，`moe_fused_gate` 与 `moe_route_quant_fused` 两个消费者读同一模块对象，一次注册同时覆盖。

覆盖谓词在 CUDA 上判定该形状可由融合 kernel 承接；HCU 没有对应实现，返回真会把 K3 的 896 选 16 路由从不存在的融合路径上执行。返回假让上游保留 Triton 路由分派。

实际验证：`tests/runtime/moe_route_radix_covered.py` 4 项通过——真实注册后断言 `_patched` 含该 target 且两个消费者的模块引用同一对象；非 HCU 下 K3 decode 形状（4×896，topk=16）判真、topk=8 判假；HCU 下两条消费者入口均判假且输入张量未被改写；非 HCU 的 AROUND 把参数原样转给生效的上一层 wrapper。目标合同增加 1 项至 598。

未验证模式：真实 K3 MoE 层的数值路径对照（本轮服务日志未观察到该 bypass 的正向命中记录）、除 `moe_fused_gate`/`moe_route_quant_fused` 之外的潜在消费者。

## 2026-11-13 Kimi K3.1 Day-0 two-node validation

Ran full TP16 on host-g and host-h with upstream SGLang bbcdb38c71. The opt-in HCU_KIMI31_DAY0 entry uses HCU FlashMLA, SlimQuant, and the existing Triton MoE router. Logits gathering uses NCCL. The original checkpoint retains DSA and FP8 KV. The run used eager execution and Torch top-k.

Attempt 14 loaded all 96 shards and passed four deterministic text chat checks: arithmetic, JSON, multi-turn recall, and ordering. Launch script: logs/launch-day0-1113.sh. Raw responses: logs/day0-dialogue-a14.jsonl. This run did not cover image inputs, long contexts, CUDA graph, speculative decoding, or benchmark-level accuracy.

## HY3 Channel FP8 与 NEXTN 适配（SGLang 0.5.22）

### 改动范围

- HY3 主模型和 NEXTN 使用方法 Hook，内部组件仍实例化官方类；调整 FFN 通信边界，并为 NEXTN 使用独立的 `layer_stack`。模型 Hook 目标仅包含 HY3 两个类，保留 HY4 等其他模型的注册条目。
- Channel FP8 的旧版 grouped GEMM 路径显式向 adapter 请求 `quant_group_size=0`；两处 masked DeepGEMM 调用前将 scale 转为连续布局。公共 FP8 路径不限定模型名称，不能据 HY3 通过推断其他模型通过。
- 融合 RMSNorm/RoPE 后恢复 Q 的二维形状，补齐两处 JIT 宏兼容；保留 main 已有的 HIP RoPE 实现。
- EXTEND 输出按本轮实际输入长度 `_original_num_tokens` 裁剪，避免把已缓存前缀计入输出，修复缓存命中后的 NEXTN 负尺寸问题。

### 验证结果

- 2026-11-11 组合验证：官方 SGLang `baa9befa`、plugin `3eb48a8`、adapter `9e616cc`；DTK 26.10、Python 3.12、Torch 2.11。HY3 Channel FP8 在 TP8 / attention DP8、DeepEP、FA3、E4M3 KV、NEXTN 2/1/3 下完成启动，基础问答 4/4 正确且正常结束。静态显存比例为 0.70，prefill Graph 档位为 64/128/256/512/1024，decode 最大 batch 为 16。
- 固定 GSM8K 5-shot 200 题：数值答案正确 197/200，正确且正常结束 196/200，1 题达到 2048-token 上限，0 请求错误。与旧 plugin 分支 `e05a1cd` 的相同样本相比，200/200 完整文本、数值答案和结束原因一致；对照对象不是 sglang-das 0.5.18。
- NEXTN 缓存回归共 128 次请求完整返回，未复现负尺寸 `-64` 或服务退出。合成 token 输入的冷、热缓存完整输出仍有差异，原因未定位；这不等于模型准确率下降，也不能记作数值一致性通过。
- HY3 方法 Hook 7 项、实际模块缓存裁剪 3 项、DeepEP 分发 5 项通过。DeepEP FP8 6/7 通过，其中 GPU scatter/gather 最大绝对误差为 0；剩余为 main 已存在的 `_fp8_max` 全局符号检查失败。
- CPU 全量 unittest：候选分支 217 项、原 main `9543829` 210 项；同条件均为 82 failures、7 errors、17 skipped，失败和错误节点集合无新增。已有失败涉及历史来源快照、缺少外部输入与运行时导入；全量测试未通过。L0、导览快照和 `git diff --check` 通过。

### 依赖与限制

Channel FP8 依赖配套 adapter 的 DeepEP 量化粒度透传。上述环境还使用部署目录中的 DeepGEMM v4 兼容扩展，该扩展不在两仓提交内；AITER custom all-reduce 初始化存在回退警告，通信后端未验收。公共 ForwardBatch、FP8 路径改动尚无 HY4 回归证据。

早期 0.9 显存配方曾 OOM，8 并发曾出现 NEXTN padding 失败，未按这两个原始配方复验。环境变量治理、与 sglang-das 0.5.18 的同条件性能和精度对照仍未完成。上述模型结果不能代替这些验收项。
## 2026-11-13 MiniMax-H3 INT8：SGLang 0.5.22 适配与验证

用途：接入 MiniMax-H3 的 Channel INT8 完整/压缩 AdaLN 配方，保留官方模型与
请求流程，通过 Diffusion entry point 注册 HCU 扩展。对应 adapter 提供专用
partial RoPE，plugin 提供 FA2 packed-varlen、量化加载和 AdaLN 消费者 Hook。

### 代码与组合边界

- 官方 SGLang 固定为 v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`。
- 设备实测候选基于 adapter release `87f91522113f35e0f361747c644b29389e3d0d75`
  与 plugin release `b45972b1e10c85a92de09a6f6e5d277161cd041e`。
- 本次提交已迁到官方 main 分支；H3 运行时文件与设备实测候选保持相同，
  上游并入部分另作 CPU/结构回归，不把历史设备结果冒充合并后完整镜像重测。
- 量化 inspector 与 load-plan 都接入真实消费者，沿当前 original 保留非 HCU、
  非 H3、其他格式的有效基线；非法本格式、FSDP 与 AdaLN cache 冲突保持拒绝。
- 完整/压缩 AdaLN 保留旧配方的独立 RMSNorm 舍入顺序。ContextVar 隔离量化上下文，
  包括嵌套和异常恢复；不覆盖整个 DiT 类。
- FA2 子类继承官方 dense 实现并补齐真实 packed-varlen；H3 的 fa 别名在官方
  保存组件快照前规范为 fa2，保留框架匹配校验。
- DiT/VAE RoPE 优先旧 native 符号，缺失时使用 adapter 公共接口；仅覆盖
  head128/rotary96、head64/rotary48，其他几何保留当前 original。
- Diffusion 使用自己的 HookRegistry，SRT 入口保留原调用约定。设备实测候选的
  18 个 Diffusion Hook 真实 import/apply 通过，不仅是注册表存在。

### 已有设备与模型证据（2026-11-09 至 2026-11-13）

实测为单卡 gfx938，用户型号口径 BW1100，工具标识 BW1102。官方模型源码未改。
所有生成设置 `FLASH_ATTENTION_FAST_SOFTMAX=1`，默认 LT 路径；Text Encoder
layerwise-offload、VAE offload，DiT offload 关闭。新旧编码统一 medium。

- T2VA、FL2VA 仅首帧/仅尾帧/首尾帧，以及 Ref2VA 图片搭配 32k 音频、视频、
  video_audio、混合关键帧、48k 音频重采样，覆盖新旧代码及完整/压缩 AdaLN，
  共 36 条短程请求 completed 并通过完整音视频解码。短测不替代条件遵循验收。
- T2VA 三种环境、两种 AdaLN，每组一次完整预热和三次正式采样，合计 18 次
  正式请求、6 次预热；相同物理卡、prompt、seed1101，1344x768、24fps、124 帧。
  旧 API50、新 API49，实际均为 49 次去噪。

| AdaLN | 旧代码+旧 DTK | 新代码+旧 DTK | 新代码+新 DTK |
|---|---:|---:|---:|
| 压缩 | 791.856 s | 778.919 s | 779.885 s |
| 完整 | 762.342 s | 749.331 s | 750.874 s |

表为 Server Total 中位数。旧 DTK 环境换新代码分别缩短 1.63%/1.71%；不同时间窗
各三次采样，不作统计显著性断言。旧环境为 DTK26.04/Python3.10，新增环境为
DTK26.10/Python3.12，环境比较也包含配套 Torch/依赖变化。

两种 AdaLN 的新代码+旧 DTK 各三次正式 MP4 与对应旧代码样本 SHA256 完全一致，
仅覆盖该固定 T2VA 样本。新 DTK 输出仍存在数值差异；单样本 VBench 已作六维对照，
不能据此声明所有任务、音画同步与质量容差均验收通过。用户已确认可进入 PR 评审。
全局关闭 LT 未恢复旧输出，本提交不修改 LT 调优表或强制特定 GEMM 算法。

### 依赖、回退及证据

已测 vendor Torch2.11/Triton3.6，按 `--no-deps` 隔离构建；adapter release 的
Torch2.13/Triton3.7 元数据不是本次已验证矩阵，不修改全局依赖来掩盖差异。
DTK26.10 的参考音频路径另补隔离 torchaudio2.11 CPU 包，48k->32k 实际请求通过；
未混拷旧 DTK 二进制。使用时保留与所选 Torch 匹配的 torchaudio 依赖。

非 HCU 回退原函数；H3 专用 RoPE 的 adapter kill switch 回到 Torch 诊断路径。
该诊断慢路径不计为性能优化。FA2 的其他模型影响面以单独回归和适用上游能力为限。
完整生成、GPU/Graph 与历史冷导入的不同 lane 分开记录；组合 adapter 自动启动会
提前导入 Torch，已有两项 plugin 独立冷导入断言与该组合不兼容，不删断言凑通过。

原始设备证据由任务独立归档保存，不把模型、MP4 和 trace 放入源码仓库。归档：

- 功能短测：`function-alignment-20261112`、`function-alignment-20261112-r3`、
  `function-alignment-20261112-r4-tail-only`，含实际请求、任务状态和解码记录。
- 三环境性能：`performance-t2va-20261113-review.tar.gz`，SHA256
  `9177f9372a94801c07fc13c9e3c46b6e1561c9cc7dfc78f19e85711af04ac869`；
  `performance-t2va-old-dtk-20261113-review.tar.gz`，SHA256
  `ae773c6d183a461b7f8dc91e9bf36be6d22274dbebdfc5d189eb4bc2258cefa2`。
- 当前 PR 的 CPU、打包、结构和文档验证结果随评审说明提供；尚未重跑的组合不标通过。


release 候选提交检查（2026-11-13，迁 main 前）：两仓 L0、diff 检查、tier/导览快照通过；adapter
CPU pytest 为45项通过，plugin H3 为42项通过。测试路径统一读取 OFFICIAL 环境变量，
避免真实消费者合同因源码不在仓库姊妹目录而被跳过；当前目标合同同步18个 Diffusion
目标中的11个新增项。未改变模型运行时代码。

完全隐藏 GPU 的原始 plugin 全仓 CPU 命令仍因官方模块导入期查询硬件而受阻，
干净上游基线也存在该环境限制。单独 CPU import-probe lane 显式提供已知 gfx938
架构字符串与(9,3)能力值、保持可见GPU数为0，186项为173通过、13跳过、无失败。
该 lane 只证明 CPU 契约，不是设备数值或完整镜像重测，原始失败日志保留。

### 官方 main 评审候选复核

本次仅迁入 H3 改动，adapter main 基线 `1bd61073e0265ff04fa01f063f5f995f67e0b5ee`，
plugin main 基线 `534f9bea10c34e04e9fcc4a1d27e4601d71cfce5`。未合入 release 的其他分叉提交。

迁移后两仓 L0、diff 检查、无依赖 wheel 构建及 tier/导览快照通过；adapter CPU 45 项、
plugin H3 CPU 42 项通过。相同 CPU import-probe 条件下，干净 main 全仓 237 项，
81 failures、6 errors、17 skipped；H3 候选全仓 279 项，80 failures、6 errors、17 skipped。
逐条比对失败标识无新增项；CLI 假模块补齐 field_names 后减少一项既有失败。
其余为既有源码/AST 哈希合同、缺少来源目录和隐藏 GPU 的导入限制等，未修改无关实现凑绿。
全仓不记为通过；日志及失败标识对照另行归档。

迁 main 后未重跑完整镜像 GPU/Graph/生成性能；上面的设备结果属于 release 来源候选。
本次导览重建及快照已检查，浏览器工具受阻，实际渲染、交互及窄屏截图未复验。

### 2026-11-15 PR 测试范围精简

按评审范围移除与 H3 无关的 CLI 假模块 field_names 修改，保留 H3 专项测试、
调制来源记录和 Hook 目标合同。此前 CLI 少一项失败的统计仅属于当时提交，
不作为当前全仓通过结论。adapter 的大体积 native JSON 改由独立证据归档保存。
两仓运行时 Python 源码与已实测候选逐文件哈希一致；未修改 H3 适配实现。
main 来源候选已在单卡 gfx938 完成压缩/完整 AdaLN 的 T2VA 两步生成，
两条任务 completed、音视频完整解码通过。未重跑完整步数与 FL2VA/Ref2VA。

精简后：两仓 L0、diff 和导览快照通过；adapter CPU 42 项、plugin H3 42 项通过。
全仓 CPU import-probe 为279项、81 failures、6 errors、17 skipped，与干净 main 的失败标识一致，无新增项。

### 2026-11-15 plugin 运行时评审范围

为精简评审，将新增的七个 H3 测试脚本、旧 AdaLN 参考文件和来源记录移出源码 PR，
共1163行；独立归档保留原文件和哈希。tests 仅保留新增 Hook 所需的11行目标合同登记。
这些材料不参与模型推理；hcu_sglang 的515个 Python 文件和打包配置与T2VA实测版本一致。
此前42项H3测试是独立验证结果，不能解释为当前PR仍携带测试脚本。

本次复核：L0、diff、导览快照通过；独立保留的42项H3测试使用精简后运行时通过。
当前仓内全仓CPU import-probe为237项、81 failures、6 errors、17 skipped，
失败标识与干净main一致；不将移出测试导致的用例数减少解释为修复或全仓通过。

## 2026-11-14 MiniMax-H3-Image 原生 HCU 验收

基线为社区 `5792cf6e5e11`、plugin 起点 `534f9bea10c3`、adapter 起点
`a17152d268d4`。本仓转发原生 keyword-only `rotary_emb`，区分未传与显式
None，保留旧调用；新增 `hcu_diffusion` 入口向实际 worker 的独立 registry
注册原有五个 targets，SRT 入口不变。adapter 负责平台与公共算子接口。

新增注册/RoPE 七项回归通过；gfx936 两卡 native TP2/BF16、2048×2048、
六步文生图及参考图编辑通过，已查看红壶改蓝壶的实际图片。社区源码未改动。
全量 CPU 对照当前244项、起点237项，均为82 failures/6 errors/17 skipped，
失败标识相同；L0 与导览 freshness 通过，不宣称全仓或全部模型全绿。
整模型 Graph、其他架构与多参考图未验证；原验收的导览视觉 QA 未完成。
模型配方、性能与支持范围以 adapter-das 的 `docs/image-dtk2610.md` §8 为准；
详细步骤、原图哈希、逐轮日志留在部署目录的 `artifacts/minimax-h3-image-20261114`。

## 2026-11-16 H3 主分支同步与入口兼容

同步主仓 H3 INT8/完整与压缩 AdaLN 支持，保留原生图片的 keyword-only
rotary 状态与独立 QK-Norm/RoPE 目标。Diffusion 同时保留 `hcu` 和
`hcu_diffusion` 入口；两个名称同时加载时按 target/type/callable 去重，
不清除其他 Hook，registry reset 后允许重新注册，注册错误仍向上传播。
ROCm/AITER 后端选择 Hook 仅向实际 ROCm 平台注册，HCU OOT 不加载这两个
无关目标，保持当前 vendor 缺失能力的真实状态，不修改 SRT 注册路径。
新增双入口与其他 Hook 共存的旧实现失败反例，注册与 rotary 专项、
结构/导览及当前组合模型的实际结果随本 PR 验证说明提供；历史 INT8
设备结果仍只属于其原版本，不将同步主分支视为重新验收所有配方。

## 2026-11-12 扩散加载 utils 接口分阶段迁移

本轮按用户要求从 `utils.py` 开始逐接口迁移，不改动其他加载策略。
来源为 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`；本地官方
基线为 v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`。另核对
官方最新稳定版 v0.5.23 `297e54fd105e974cdf401e5b4d20253a22c16f90` 与
main `c7f3e2bdfd348d396f17f776f067f5765fa2bc52`，均无 DAS 的
`iter_hf_to_custom_state_dict` 和流式 state-dict 分支。

实现位于 `hcu_sglang/multimodal_gen/loader/utils.py`：

- `iter_hf_to_custom_state_dict` 按来源函数完整 AST 原样迁入，保留来源许可、
  注释与 docstring，不在本次改变映射、合并、重复键或不完整分片语义。
- 其他接口按名称转交已安装的 SGLang `runtime.loader.utils`，返回原函数对象，
  包括私有辅助接口；不复制一份官方实现，不改写官方模块。
- 官方不存在的属性继续报 `AttributeError`。`_resolve_missing_param_init`
  属于后续 `fsdp_load.py` 接口范围，本轮不新增或伪造。
- `load_safetensors_state_dict` 在本地官方 v0.5.22 存在，但最新 v0.5.23
  和 main 均已没有该接口。插件按已安装版本暴露存在的接口；部署版本缺少
  它时继续报属性缺失，不从其他仓库加载或补造旧实现。

来源和 AST 哈希见 `plans/streaming-loader-utils-source.json`。功能回归位于
`tests/runtime/multimodal_loader_utils.py`，覆盖真实 CPU 张量、惰性消费、乱序
Q/K/V 合并、合法目标键回退、重复精度项透传，以及与官方全量转换的对照。

本阶段为插件自有辅助接口就绪，未注册加载器 Hook，未切换现有 DAS
`fsdp_load.py` 消费者。因此 DAS 旧 helper 暂保留，待消费者迁移后在同一步
删除旧定义；此时删除会直接破坏现有 `from ...utils import ...`。不把本阶段
记作整个流式功能已生效或 Wan2.2 启动已通过。

验证：在现有容器的 Python 3.10 / PyTorch 2.11.0 环境，以
`HCU_ADAPTER_HOST=none` 关闭设备桥初始化，并在 Python 启动后显式将官方
`sglang/python` 放到搜索路径首位。实际 `utils.__file__` 确认为官方仓路径，
运行 `tests/runtime/multimodal_loader_utils.py -v`：10/10 通过。
这是 CPU/接口验证；没有启动模型、启用完整流式加载或执行 GPU 推理。
另外将已固定提交的 v0.5.23 和 main 的 `utils.py` 源文件分别装入同一
CPU 依赖环境，按其真实属性存在性重复同一组测试，各 10/10 通过，共 30 项。
这不等于安装并验证了两个完整新版 SGLang 环境。跨版本检查中首先发现测试
错误地要求每个版本都提供旧 checkpoint 接口，已改为同时验证“存在则同对象、
不存在则属性缺失”，未给实现增加伪造接口或兼容副本。

`ci/l0_gate.py` 通过；迁移执行台账、运行时 closure 与离线导览均已重建并
通过 freshness 检查，`git diff --check` 通过。手工决策只变更 utils 一项；
生成执行台账还刷新了仓库中此前已变更但未同步至生成快照的其他决策，
不代表本次新增了其他模块的迁移或验证。


## 2026-11-12 流式 state-dict 装载函数迁移

接续 utils 接口阶段，在同一聚焦分支迁移 DAS
`runtime/loader/fsdp_load.py:load_model_from_streaming_state_dict` 至
`hcu_sglang/multimodal_gen/loader/fsdp_load.py`。来源仍固定为
`15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，来源函数及缺失参数 resolver
的完整 AST 保持一致；来源许可、注释、docstring 保留。证据与有意依赖替换见
`plans/streaming-state-dict-source.json`。

接口与依赖：

- 新装载函数直接使用已迁入插件的 `iter_hf_to_custom_state_dict`，不从 DAS
  源目录动态加载任何实现，不复制官方完整 fsdp 模块。
- 官方 `_make_param_like`、`_maybe_dequantize_fp8`、dtype 日志格式化，以及
  `rank_local_checkpoint.QUANTIZED_DTYPES` 直接复用。
- 旧 DAS `_get_param_for_weight_loading` 以官方公开
  `rank_local_checkpoint.get_param_for_weight_loading` 替代。官方 helper
  读取真实 Module/Parameter 的字典；历史 DAS helper 使用 getattr。本轮覆盖
  实际参数对象与 FSDP 包装前的 weight_loader 元数据，不为仅依赖动态属性的
  人工对象声称兼容。
- `_resolve_missing_param_init` 在安装版本提供同名接口时使用原对象；否则
  使用原样迁入的 DAS helper，保留 `local_attn.proj_l.` 零初始化策略。该规则
  不写回官方普通加载路径；后续普通路径的迁移单独处理。
- 其他原生 fsdp 接口按名称暴露原对象，不修改其签名。

CPU 回归 `tests/runtime/streaming_state_dict.py` 已执行 15/15 通过，覆盖
真实 meta Linear 参数物化、插件 iterator 实际消费、官方全量加载结果对照、
合并顺序、目标 dtype、参数专属 loader、FSDP 前元数据、缺失/多余键、量化
重复项及 FP8 反量化。实际官方来源为本地 v0.5.22，Python 3.10、Torch 2.11.0，
`HCU_ADAPTER_HOST=none`；未 mock 被验证的加载与参数装载边界。

另以 `tests/runtime/streaming_state_dict_distributed_cpu.py` 验证两 rank
Gloo/DTensor 的真实 Shard(0) 分片、CPU 放置和异常拒绝，1/1 通过。
该 lane 不是 HCU FSDP/TP 或 GPU offload 性能验收。
另在当前已安装 DAS 树运行同一 15 项 CPU 测试，15/15 通过，并断言插件
resolver 与安装树已有 resolver 是同一对象。因此本轮同时覆盖官方基线的
自有 resolver 分支和当前安装树的原接口复用分支。

L0 通过（703 个 Python 文件）；执行台账、closure、导览重建及 freshness
检查通过，`git diff --check` 通过。原官方仓和 DAS 仓均未修改。

父 `maybe_load_fsdp_model` 的选择/接线还未迁移，因而本阶段不注册生产 Hook，
不删除仍被旧父 loader 调用的 DAS 定义；后续切换父链路时一起删除旧生产者
和旧 iterator。本阶段不修复原启动报错、不启动 Wan2.2 服务。


## 2026-11-12 流式加载选择策略与生产接线迁移

接续前两步，将 TP/SP 条件与加载选择迁入
`hcu_sglang/multimodal_gen/loader/integration.py`，来源仍为 DAS
`15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`。接线与边界见
`plans/streaming-loader-integration.json`。

生产入口仍为既有 `hcu` entry point，不新增环境键、官方配置字段或函数参数。
`TransformerLoader.load_state_dict_model` 的 AROUND Hook 从原有 server_args
读取 TP/SP 条件，在单次加载作用域记录目标模型类；`full-state` 装载函数的
AROUND Hook 仅对匹配类选择插件流式实现。状态使用 ContextVar，并以 finally
恢复，避免跨模型、嵌套加载和异常后的状态泄漏。官方中间类及其方法签名不变。

原生 rank-local 切片已经成功时继续使用原路径；checkpoint mapping、direct
GPU weight loading、host spill 与 bitsandbytes 特殊处理也交回有效原函数，
不丢弃其专属参数。选择插件流式时仍保留原函数外层的模型构造、FSDP 处理、
post_load_weights、冻结和卸载生命周期，不复制 maybe_load_fsdp_model 整段。

DAS 的清理范围只包含三处旧扩展：caller 的 selector/传参、底层参数/流式分支
及旧装载函数、utils 的旧 iterator；流式专用私有参数解析副本和量化常量一并
清理。其余普通加载与其他模型差异未动。对固定来源进行 AST 变换核验，三个
文件均只包含计划中的移除，普通分支的初始化与后处理保持不变。

新 Hook 在顶层 register 的早期登记，并纳入当前目标合同。当前安装树仍有
既有的 SRT current_dsa 注册异常；本轮不吞掉这些错误，也不将局部 Hook 成功
描述为全量插件合同通过。服务日志已确认 parent/worker 中两项新 Hook 实际
apply，Wan attention_type=sla 与 sla_topk=0.25 已被识别。

验证：`tests/runtime/streaming_loader_integration.py` 在当前 DAS 树 11/11
通过。官方 v0.5.22 基线下，utils、装载函数、接线与两 rank CPU DTensor 的
组合回归共 37/37 通过。覆盖插件启停、单卡原路径、TP/SP 选择、原生优化优先、
缓存导入别名刷新、实际元权重物化及失败后恢复。TP/SP 条件单测不等于真实
HCU 多卡验收；本轮未重新运行 HCU 多卡流式加载或性能测试。

按用户配置进行真实 Wan2.2 单卡复测：DiT 常驻、text encoder/VAE CPU offload、
SLA 0.25、720p 一步服务预热。原 unexpected keyword argument 已不再出现，
六个组件全部加载完成，其中两组 DiT 各报告 26.62 GB，SLA 参数已识别。
预热在 text_encoding 的组件上卡阶段 OOM：text encoder 的整组件 CPU offload
在使用时仍会执行 module.to(device)，当时两个 DiT 常驻后可用显存只有
7.25 GB，后续申请 192 MiB 失败；PyTorch allocated 60.90 GiB、reserved but
unallocated 2.81 GiB。框架自动缩短帧数重试后仍失败，服务已自行退出。
未发送额外生成请求，没有报告服务 ready 或生成通过。

完整日志已归档于本次模型适配实验目录的 wan22-migrated 运行记录。
新加载 Hook 在真实 parent/worker 中均已 apply，原 TypeError 与回退段错误
没有重现。仍有此前的 SRT 适配警告，本轮未处理；不把单卡原路径验证外推成
真实 HCU 多卡流式路径已验收。

L0、导览与迁移台账 freshness、git diff --check 均通过。用户随后要求提供
DiT 也 offload 的启动命令，该配置尚未执行，不能沿用本轮结果宣称已通过。


### 2026-11-13：按 0.5.22 release 基线整理

本次插件改动基于 `release/sglang_v0.5.22`（`9258cef`），只迁移流式加载
实现、注册、四项测试模块及三项 loader 台账。保留 release 原有功能，
不引入 main 的其他功能或全仓 runtime closure 工具与测试。配套 SGLang
基于 `v0.5.22.plugin`（`15c7204b7a`），adapter 基于其
`release/sglang_v0.5.22`（`766879b`）。此前 main 基线结果仅为历史证据，
不外推为本次 release 的 GPU、模型、性能或全量门禁通过。

本次 release 基线实际验证：四个 loader 模块共 37 项通过，覆盖
CPU 张量与两 rank Gloo；上游导入探测需要设备可见，不是隐藏 GPU
验证。L0、执行台账与导览快照检查通过。全量 unittest 候选与干净
release 基线均为 132 项，1 failure、2 errors、13 skipped，失败/错误
用例集合相同；两项错误为主机缺少 torch，一项为既有模拟 arg_utils
缺少 field_names。未重跑真实模型、GPU Graph、多卡和性能验收；
导览未执行浏览器渲染、交互及窄屏截图检查。


### 2026-11-13：社区 diffusion 入口与 Wan SLA 跳过

本轮目标改为社区 SGLang v0.5.22（`baa9befa381511cd4d56f83980951e5a45fffc6d`），
配套插件以 `768b2e6`、adapter 以 `3fbbc89` 加本轮工作区改动运行；官方源码保持干净。
用户明确批准将 RoPE 原地计算放入 adapter 的 sgl_kernel，以及由 plugin 实现
Wan SLA 跳过线性分支。本条记录不沿用此前 DAS 框架的生成成功结果。

- 新增 `sglang.multimodal_gen.plugins` 正式入口。八个 multimodal 注册模块接收
  可选 registry，由 diffusion worker 在平台初始化后注册和 apply；SRT 入口仅在
  旧框架没有该独立机制时沿原路径注册，避免同一目标在两份 registry 中重复包装。
- Wan 构造期间沿用已有 `sla_topk`、`sla_skip_linear` 解析，限定普通
  `SparseLinearAttentionImpl`；默认跳过时不创建 `proj_l` 和特征映射，不执行
  线性 attention。forward 复用社区 get_block_map 与 _attention，不修改稀疏算法。
- 显式关闭跳过时保留社区线性分支，并将新增投影参数声明为零初始化；非 Wan、
  非 HCU 和 SageSLA 不进入这项新跳过逻辑。更新目标合同、安装说明和回归。

实际验证：24 个 diffusion Hook 目标全部 apply。正式回归 7/7 通过（六项 CPU
契约、一项 head size 64 的真实 GPU/Graph 对拍），覆盖真实
  entry-point 加载、registry 所有权、meta 构造无参数、跳过计算、关闭后计算、
  非目标模型/平台及构造失败后的上下文恢复。独立 GPU 探针在 BF16、40 heads、
  head size 64、513 tokens 下 eager 及三轮变输入 Graph 与社区零投影完整 SLA
  输出逐元素一致。该结果不外推至 Wan 的 head size 128。

独立探针另记录两项社区稀疏 kernel 限制：129 tokens、topk=0.25 时，
  `int(ceil(129/64)*0.25)` 为零；head size 128 默认 kernel 需要 81920 bytes
  shared memory，超过本机 65536 bytes。保留失败日志，本轮未修改这些算法或
  launch 配置，不能声称普通 CUDA SLA 在本机 Wan 形状下已通过 GPU 验收。

真实单卡、DiT/text encoder/VAE CPU offload、720p、17 帧、一步请求已执行。
两个 WanTransformer3DModel、UMT5EncoderModel 和 VAE 均按 sgl-diffusion 实现
加载，无 native fallback；原 proj_l 缺失初始化报错消失。文本编码完成后，
去噪在社区 `scale_residual_norm_cutedsl.fused_norm_scale_shift` 失败：
TVM FFI 要求 CUDA Tensor，收到 HIP Tensor。请求失败、无视频输出，服务已停止。
这项 CuTeDSL 兼容问题与稀疏 kernel shared-memory 限制均留待后续处理。

adapter RoPE 的 25 项 GPU/接口回归通过，另有 CPU 41 passed、22 GPU skipped；
kernel 在阻断 SGLang/vLLM 导入后仍可独立执行。原地 RoPE 保留 restore-safe
  autotune，稳态不分配临时 GPU 张量；BF16/40 heads/head size 128 的四种 token
  规模中，相对先前社区 out-of-place kernel 加写回的 ABI 版本约快 1.58–1.69 倍。
性能为独立算子结果，不能描述为模型加速。

两仓 L0 通过。插件全量主机 unittest 为 132 项，1 failure、2 errors、13 skipped，
与前一 release 基线记录相同（缺 torch 和 field_names 测试替身缺项）。容器全量
  unittest 为 135 项，2 failures、2 errors、13 skipped，另涉及隐藏 GPU 的 SRT
导入、启动时已加载 torch 与 embedded 来源隔离；本轮不修改这些无关用例。
目标测试通过不等于全量门禁通过，暂未提交或 push 本轮改动。证据按
`inplace-rope-sla` 实验目录归档，包含源码摘要、patch、原始失败与成功日志。
导览重建与 freshness 单独检查；未执行浏览器渲染、交互或窄屏截图验收。

## CUDA 语义下的厂商 SLA 接入（2026-11-14）

本轮按用户确认，将 HCU 的 CUDA `SLA_ATTN` 选择接到已有
`RocmSparseLinearAttentionBackend`。Hook 位于实际定义 classmethod 的
`CudaPlatformBase.get_attn_backend_cls_str`，保留类和实例调用的绑定语义。
全局仍为 CUDA 平台，其他后端与非 HCU 请求交给传入的 original。
支持 head size 64/128、FP16/BF16；依赖厂商 FlashAttention 的
`sparse_attn_with_sla`，底层为 HIP `fwd_sparse`，不是 NVIDIA CUDA 二进制。

Wan 构造上下文将既有 `sla_local_blocks` 和 `sla_skip_linear` 配置传到厂商
实现。跳过线性分支时不创建 `proj_l`；关闭跳过时保留零初始化和缺失参数
初始化标记。无需修改社区源码、模型接口或全局平台身份。

新增 `tests/runtime/vendor_sla_cuda.py` 覆盖真实选择器/构造链、其他 CUDA
后端、无投影分支、D128 独立 FP64 稠密参考和输入不变性、变更输入的 Graph
重放。稠密参考仅对应 topk=1；topk=0.25 检查有限值和形状，不代表稀疏
掩码语义或生成质量验收。实际执行结果及单步模型状态保存在本轮项目记录。

本轮两个 runtime 文件各 7 项测试通过（含 GPU/Graph）；L0 通过、导览 freshness
通过。真实单卡一步越过首个 SLA，原 shared-memory 报错消失；请求在后续
`self_attn_residual_norm.forward_cuda` 调用另一个 CuTeDSL 算子
`fused_scale_residual_norm_scale_shift` 时设备类型错误，最终 failed，无视频。
服务已停止；本轮未修改 residual 算子，未 commit/push。浏览器渲染未验证。


## 2026-11-15：社区 Wan2.2 组合端到端验证

保持社区 SGLang v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`
源码不变；plugin 基于 release/sglang_v0.5.22 的 `9258cef`，adapter 基于
同名 release 分支的 `766879b`，沿用各自功能分支及本轮改动组合部署。
本轮仅整理验证记录后推送用户 fork，不更新未验证的上游运行时代码。

已验证正式 diffusion 入口、CUDA SLA 选择、无 proj_l 的 Wan 构造、
adapter 原地 RoPE、norm/residual norm CUDA dispatch。BW1000/gfx936
四卡 FSDP+Ulysses4、DiT常驻、text encoder/VAE offload、vendor SLA
0.25、720p/81帧/16fps/40步、CFG4/6：此前10条与官方提示词队列前37条
均完成去噪、VAE解码及MP4保存，无 native loader fallback。
37条视频全部解码验证为81帧，七项 VBench custom_input 评分各37条。
用户人工查看视频认为语义基本正确；部分首帧彩噪/块状伪影仍存在，
不宣称与参照平台逐位一致、全模型画质通过或官方完整VBench成绩。

torch.compile 独立测试完成2步、4步冷预热与40步请求，实际DiT模式为default。
40步API推理927.98秒，eager同prompt/seed为943.72秒；卡组不同且n=1，
仅记录执行结果，不确定编译的性能收益。测试输出未混入37条评分样本。
模型日志、源文件快照及评分明细保存在本机项目记录，不将视频或测试日志纳入Git。
历史条目中“未提交”和失败状态保留为对应阶段记录，不覆盖本轮端到端结果。


本次推送前复验：两个 SLA runtime 文件开启 `HCU_PLUGIN_RUN_GPU_TESTS=1`
后各7项通过（共14项，无skip，包含GPU与变输入Graph）；adapter对应算子与
custom-op定向130项通过，CPU契约38项通过。两仓L0及导览freshness通过。
主机全量unittest当前分支和干净`768b2e6`归档各132项，均为1 failure、
2 errors、13 skipped，失败/错误用例集合一致：主机缺torch，以及现有
arg_utils测试替身缺field_names。保留全量非GREEN结论，不以定向或模型通过
替代未通过的全量项目。导览未新增浏览器渲染/交互截图证据。




## 2026-11-12 扩散加载 utils 接口分阶段迁移

本轮按用户要求从 `utils.py` 开始逐接口迁移，不改动其他加载策略。
来源为 DAS `15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`；本地官方
基线为 v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`。另核对
官方最新稳定版 v0.5.23 `297e54fd105e974cdf401e5b4d20253a22c16f90` 与
main `c7f3e2bdfd348d396f17f776f067f5765fa2bc52`，均无 DAS 的
`iter_hf_to_custom_state_dict` 和流式 state-dict 分支。

实现位于 `hcu_sglang/multimodal_gen/loader/utils.py`：

- `iter_hf_to_custom_state_dict` 按来源函数完整 AST 原样迁入，保留来源许可、
  注释与 docstring，不在本次改变映射、合并、重复键或不完整分片语义。
- 其他接口按名称转交已安装的 SGLang `runtime.loader.utils`，返回原函数对象，
  包括私有辅助接口；不复制一份官方实现，不改写官方模块。
- 官方不存在的属性继续报 `AttributeError`。`_resolve_missing_param_init`
  属于后续 `fsdp_load.py` 接口范围，本轮不新增或伪造。
- `load_safetensors_state_dict` 在本地官方 v0.5.22 存在，但最新 v0.5.23
  和 main 均已没有该接口。插件按已安装版本暴露存在的接口；部署版本缺少
  它时继续报属性缺失，不从其他仓库加载或补造旧实现。

来源和 AST 哈希见 `plans/streaming-loader-utils-source.json`。功能回归位于
`tests/runtime/multimodal_loader_utils.py`，覆盖真实 CPU 张量、惰性消费、乱序
Q/K/V 合并、合法目标键回退、重复精度项透传，以及与官方全量转换的对照。

本阶段为插件自有辅助接口就绪，未注册加载器 Hook，未切换现有 DAS
`fsdp_load.py` 消费者。因此 DAS 旧 helper 暂保留，待消费者迁移后在同一步
删除旧定义；此时删除会直接破坏现有 `from ...utils import ...`。不把本阶段
记作整个流式功能已生效或 Wan2.2 启动已通过。

验证：在现有容器的 Python 3.10 / PyTorch 2.11.0 环境，以
`HCU_ADAPTER_HOST=none` 关闭设备桥初始化，并在 Python 启动后显式将官方
`sglang/python` 放到搜索路径首位。实际 `utils.__file__` 确认为官方仓路径，
运行 `tests/runtime/multimodal_loader_utils.py -v`：10/10 通过。
这是 CPU/接口验证；没有启动模型、启用完整流式加载或执行 GPU 推理。
另外将已固定提交的 v0.5.23 和 main 的 `utils.py` 源文件分别装入同一
CPU 依赖环境，按其真实属性存在性重复同一组测试，各 10/10 通过，共 30 项。
这不等于安装并验证了两个完整新版 SGLang 环境。跨版本检查中首先发现测试
错误地要求每个版本都提供旧 checkpoint 接口，已改为同时验证“存在则同对象、
不存在则属性缺失”，未给实现增加伪造接口或兼容副本。

`ci/l0_gate.py` 通过；迁移执行台账、运行时 closure 与离线导览均已重建并
通过 freshness 检查，`git diff --check` 通过。手工决策只变更 utils 一项；
生成执行台账还刷新了仓库中此前已变更但未同步至生成快照的其他决策，
不代表本次新增了其他模块的迁移或验证。


## 2026-11-12 流式 state-dict 装载函数迁移

接续 utils 接口阶段，在同一聚焦分支迁移 DAS
`runtime/loader/fsdp_load.py:load_model_from_streaming_state_dict` 至
`hcu_sglang/multimodal_gen/loader/fsdp_load.py`。来源仍固定为
`15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`，来源函数及缺失参数 resolver
的完整 AST 保持一致；来源许可、注释、docstring 保留。证据与有意依赖替换见
`plans/streaming-state-dict-source.json`。

接口与依赖：

- 新装载函数直接使用已迁入插件的 `iter_hf_to_custom_state_dict`，不从 DAS
  源目录动态加载任何实现，不复制官方完整 fsdp 模块。
- 官方 `_make_param_like`、`_maybe_dequantize_fp8`、dtype 日志格式化，以及
  `rank_local_checkpoint.QUANTIZED_DTYPES` 直接复用。
- 旧 DAS `_get_param_for_weight_loading` 以官方公开
  `rank_local_checkpoint.get_param_for_weight_loading` 替代。官方 helper
  读取真实 Module/Parameter 的字典；历史 DAS helper 使用 getattr。本轮覆盖
  实际参数对象与 FSDP 包装前的 weight_loader 元数据，不为仅依赖动态属性的
  人工对象声称兼容。
- `_resolve_missing_param_init` 在安装版本提供同名接口时使用原对象；否则
  使用原样迁入的 DAS helper，保留 `local_attn.proj_l.` 零初始化策略。该规则
  不写回官方普通加载路径；后续普通路径的迁移单独处理。
- 其他原生 fsdp 接口按名称暴露原对象，不修改其签名。

CPU 回归 `tests/runtime/streaming_state_dict.py` 已执行 15/15 通过，覆盖
真实 meta Linear 参数物化、插件 iterator 实际消费、官方全量加载结果对照、
合并顺序、目标 dtype、参数专属 loader、FSDP 前元数据、缺失/多余键、量化
重复项及 FP8 反量化。实际官方来源为本地 v0.5.22，Python 3.10、Torch 2.11.0，
`HCU_ADAPTER_HOST=none`；未 mock 被验证的加载与参数装载边界。

另以 `tests/runtime/streaming_state_dict_distributed_cpu.py` 验证两 rank
Gloo/DTensor 的真实 Shard(0) 分片、CPU 放置和异常拒绝，1/1 通过。
该 lane 不是 HCU FSDP/TP 或 GPU offload 性能验收。
另在当前已安装 DAS 树运行同一 15 项 CPU 测试，15/15 通过，并断言插件
resolver 与安装树已有 resolver 是同一对象。因此本轮同时覆盖官方基线的
自有 resolver 分支和当前安装树的原接口复用分支。

L0 通过（703 个 Python 文件）；执行台账、closure、导览重建及 freshness
检查通过，`git diff --check` 通过。原官方仓和 DAS 仓均未修改。

父 `maybe_load_fsdp_model` 的选择/接线还未迁移，因而本阶段不注册生产 Hook，
不删除仍被旧父 loader 调用的 DAS 定义；后续切换父链路时一起删除旧生产者
和旧 iterator。本阶段不修复原启动报错、不启动 Wan2.2 服务。


## 2026-11-12 流式加载选择策略与生产接线迁移

接续前两步，将 TP/SP 条件与加载选择迁入
`hcu_sglang/multimodal_gen/loader/integration.py`，来源仍为 DAS
`15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e`。接线与边界见
`plans/streaming-loader-integration.json`。

生产入口仍为既有 `hcu` entry point，不新增环境键、官方配置字段或函数参数。
`TransformerLoader.load_state_dict_model` 的 AROUND Hook 从原有 server_args
读取 TP/SP 条件，在单次加载作用域记录目标模型类；`full-state` 装载函数的
AROUND Hook 仅对匹配类选择插件流式实现。状态使用 ContextVar，并以 finally
恢复，避免跨模型、嵌套加载和异常后的状态泄漏。官方中间类及其方法签名不变。

原生 rank-local 切片已经成功时继续使用原路径；checkpoint mapping、direct
GPU weight loading、host spill 与 bitsandbytes 特殊处理也交回有效原函数，
不丢弃其专属参数。选择插件流式时仍保留原函数外层的模型构造、FSDP 处理、
post_load_weights、冻结和卸载生命周期，不复制 maybe_load_fsdp_model 整段。

DAS 的清理范围只包含三处旧扩展：caller 的 selector/传参、底层参数/流式分支
及旧装载函数、utils 的旧 iterator；流式专用私有参数解析副本和量化常量一并
清理。其余普通加载与其他模型差异未动。对固定来源进行 AST 变换核验，三个
文件均只包含计划中的移除，普通分支的初始化与后处理保持不变。

新 Hook 在顶层 register 的早期登记，并纳入当前目标合同。当前安装树仍有
既有的 SRT current_dsa 注册异常；本轮不吞掉这些错误，也不将局部 Hook 成功
描述为全量插件合同通过。服务日志已确认 parent/worker 中两项新 Hook 实际
apply，Wan attention_type=sla 与 sla_topk=0.25 已被识别。

验证：`tests/runtime/streaming_loader_integration.py` 在当前 DAS 树 11/11
通过。官方 v0.5.22 基线下，utils、装载函数、接线与两 rank CPU DTensor 的
组合回归共 37/37 通过。覆盖插件启停、单卡原路径、TP/SP 选择、原生优化优先、
缓存导入别名刷新、实际元权重物化及失败后恢复。TP/SP 条件单测不等于真实
HCU 多卡验收；本轮未重新运行 HCU 多卡流式加载或性能测试。

按用户配置进行真实 Wan2.2 单卡复测：DiT 常驻、text encoder/VAE CPU offload、
SLA 0.25、720p 一步服务预热。原 unexpected keyword argument 已不再出现，
六个组件全部加载完成，其中两组 DiT 各报告 26.62 GB，SLA 参数已识别。
预热在 text_encoding 的组件上卡阶段 OOM：text encoder 的整组件 CPU offload
在使用时仍会执行 module.to(device)，当时两个 DiT 常驻后可用显存只有
7.25 GB，后续申请 192 MiB 失败；PyTorch allocated 60.90 GiB、reserved but
unallocated 2.81 GiB。框架自动缩短帧数重试后仍失败，服务已自行退出。
未发送额外生成请求，没有报告服务 ready 或生成通过。

完整日志已归档于本次模型适配实验目录的 wan22-migrated 运行记录。
新加载 Hook 在真实 parent/worker 中均已 apply，原 TypeError 与回退段错误
没有重现。仍有此前的 SRT 适配警告，本轮未处理；不把单卡原路径验证外推成
真实 HCU 多卡流式路径已验收。

L0、导览与迁移台账 freshness、git diff --check 均通过。用户随后要求提供
DiT 也 offload 的启动命令，该配置尚未执行，不能沿用本轮结果宣称已通过。


### 2026-11-13：按 0.5.22 release 基线整理

本次插件改动基于 `release/sglang_v0.5.22`（`9258cef`），只迁移流式加载
实现、注册、四项测试模块及三项 loader 台账。保留 release 原有功能，
不引入 main 的其他功能或全仓 runtime closure 工具与测试。配套 SGLang
基于 `v0.5.22.plugin`（`15c7204b7a`），adapter 基于其
`release/sglang_v0.5.22`（`766879b`）。此前 main 基线结果仅为历史证据，
不外推为本次 release 的 GPU、模型、性能或全量门禁通过。

本次 release 基线实际验证：四个 loader 模块共 37 项通过，覆盖
CPU 张量与两 rank Gloo；上游导入探测需要设备可见，不是隐藏 GPU
验证。L0、执行台账与导览快照检查通过。全量 unittest 候选与干净
release 基线均为 132 项，1 failure、2 errors、13 skipped，失败/错误
用例集合相同；两项错误为主机缺少 torch，一项为既有模拟 arg_utils
缺少 field_names。未重跑真实模型、GPU Graph、多卡和性能验收；
导览未执行浏览器渲染、交互及窄屏截图检查。


### 2026-11-13：社区 diffusion 入口与 Wan SLA 跳过

本轮目标改为社区 SGLang v0.5.22（`baa9befa381511cd4d56f83980951e5a45fffc6d`），
配套插件以 `768b2e6`、adapter 以 `3fbbc89` 加本轮工作区改动运行；官方源码保持干净。
用户明确批准将 RoPE 原地计算放入 adapter 的 sgl_kernel，以及由 plugin 实现
Wan SLA 跳过线性分支。本条记录不沿用此前 DAS 框架的生成成功结果。

- 新增 `sglang.multimodal_gen.plugins` 正式入口。八个 multimodal 注册模块接收
  可选 registry，由 diffusion worker 在平台初始化后注册和 apply；SRT 入口仅在
  旧框架没有该独立机制时沿原路径注册，避免同一目标在两份 registry 中重复包装。
- Wan 构造期间沿用已有 `sla_topk`、`sla_skip_linear` 解析，限定普通
  `SparseLinearAttentionImpl`；默认跳过时不创建 `proj_l` 和特征映射，不执行
  线性 attention。forward 复用社区 get_block_map 与 _attention，不修改稀疏算法。
- 显式关闭跳过时保留社区线性分支，并将新增投影参数声明为零初始化；非 Wan、
  非 HCU 和 SageSLA 不进入这项新跳过逻辑。更新目标合同、安装说明和回归。

实际验证：24 个 diffusion Hook 目标全部 apply。正式回归 7/7 通过（六项 CPU
契约、一项 head size 64 的真实 GPU/Graph 对拍），覆盖真实
  entry-point 加载、registry 所有权、meta 构造无参数、跳过计算、关闭后计算、
  非目标模型/平台及构造失败后的上下文恢复。独立 GPU 探针在 BF16、40 heads、
  head size 64、513 tokens 下 eager 及三轮变输入 Graph 与社区零投影完整 SLA
  输出逐元素一致。该结果不外推至 Wan 的 head size 128。

独立探针另记录两项社区稀疏 kernel 限制：129 tokens、topk=0.25 时，
  `int(ceil(129/64)*0.25)` 为零；head size 128 默认 kernel 需要 81920 bytes
  shared memory，超过本机 65536 bytes。保留失败日志，本轮未修改这些算法或
  launch 配置，不能声称普通 CUDA SLA 在本机 Wan 形状下已通过 GPU 验收。

真实单卡、DiT/text encoder/VAE CPU offload、720p、17 帧、一步请求已执行。
两个 WanTransformer3DModel、UMT5EncoderModel 和 VAE 均按 sgl-diffusion 实现
加载，无 native fallback；原 proj_l 缺失初始化报错消失。文本编码完成后，
去噪在社区 `scale_residual_norm_cutedsl.fused_norm_scale_shift` 失败：
TVM FFI 要求 CUDA Tensor，收到 HIP Tensor。请求失败、无视频输出，服务已停止。
这项 CuTeDSL 兼容问题与稀疏 kernel shared-memory 限制均留待后续处理。

adapter RoPE 的 25 项 GPU/接口回归通过，另有 CPU 41 passed、22 GPU skipped；
kernel 在阻断 SGLang/vLLM 导入后仍可独立执行。原地 RoPE 保留 restore-safe
  autotune，稳态不分配临时 GPU 张量；BF16/40 heads/head size 128 的四种 token
  规模中，相对先前社区 out-of-place kernel 加写回的 ABI 版本约快 1.58–1.69 倍。
性能为独立算子结果，不能描述为模型加速。

两仓 L0 通过。插件全量主机 unittest 为 132 项，1 failure、2 errors、13 skipped，
与前一 release 基线记录相同（缺 torch 和 field_names 测试替身缺项）。容器全量
  unittest 为 135 项，2 failures、2 errors、13 skipped，另涉及隐藏 GPU 的 SRT
导入、启动时已加载 torch 与 embedded 来源隔离；本轮不修改这些无关用例。
目标测试通过不等于全量门禁通过，暂未提交或 push 本轮改动。证据按
`inplace-rope-sla` 实验目录归档，包含源码摘要、patch、原始失败与成功日志。
导览重建与 freshness 单独检查；未执行浏览器渲染、交互或窄屏截图验收。

## CUDA 语义下的厂商 SLA 接入（2026-11-14）

本轮按用户确认，将 HCU 的 CUDA `SLA_ATTN` 选择接到已有
`RocmSparseLinearAttentionBackend`。Hook 位于实际定义 classmethod 的
`CudaPlatformBase.get_attn_backend_cls_str`，保留类和实例调用的绑定语义。
全局仍为 CUDA 平台，其他后端与非 HCU 请求交给传入的 original。
支持 head size 64/128、FP16/BF16；依赖厂商 FlashAttention 的
`sparse_attn_with_sla`，底层为 HIP `fwd_sparse`，不是 NVIDIA CUDA 二进制。

Wan 构造上下文将既有 `sla_local_blocks` 和 `sla_skip_linear` 配置传到厂商
实现。跳过线性分支时不创建 `proj_l`；关闭跳过时保留零初始化和缺失参数
初始化标记。无需修改社区源码、模型接口或全局平台身份。

新增 `tests/runtime/vendor_sla_cuda.py` 覆盖真实选择器/构造链、其他 CUDA
后端、无投影分支、D128 独立 FP64 稠密参考和输入不变性、变更输入的 Graph
重放。稠密参考仅对应 topk=1；topk=0.25 检查有限值和形状，不代表稀疏
掩码语义或生成质量验收。实际执行结果及单步模型状态保存在本轮项目记录。

本轮两个 runtime 文件各 7 项测试通过（含 GPU/Graph）；L0 通过、导览 freshness
通过。真实单卡一步越过首个 SLA，原 shared-memory 报错消失；请求在后续
`self_attn_residual_norm.forward_cuda` 调用另一个 CuTeDSL 算子
`fused_scale_residual_norm_scale_shift` 时设备类型错误，最终 failed，无视频。
服务已停止；本轮未修改 residual 算子，未 commit/push。浏览器渲染未验证。


## 2026-11-15：社区 Wan2.2 组合端到端验证

保持社区 SGLang v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`
源码不变；plugin 基于 release/sglang_v0.5.22 的 `9258cef`，adapter 基于
同名 release 分支的 `766879b`，沿用各自功能分支及本轮改动组合部署。
本轮仅整理验证记录后推送用户 fork，不更新未验证的上游运行时代码。

已验证正式 diffusion 入口、CUDA SLA 选择、无 proj_l 的 Wan 构造、
adapter 原地 RoPE、norm/residual norm CUDA dispatch。BW1000/gfx936
四卡 FSDP+Ulysses4、DiT常驻、text encoder/VAE offload、vendor SLA
0.25、720p/81帧/16fps/40步、CFG4/6：此前10条与官方提示词队列前37条
均完成去噪、VAE解码及MP4保存，无 native loader fallback。
37条视频全部解码验证为81帧，七项 VBench custom_input 评分各37条。
用户人工查看视频认为语义基本正确；部分首帧彩噪/块状伪影仍存在，
不宣称与参照平台逐位一致、全模型画质通过或官方完整VBench成绩。

torch.compile 独立测试完成2步、4步冷预热与40步请求，实际DiT模式为default。
40步API推理927.98秒，eager同prompt/seed为943.72秒；卡组不同且n=1，
仅记录执行结果，不确定编译的性能收益。测试输出未混入37条评分样本。
模型日志、源文件快照及评分明细保存在本机项目记录，不将视频或测试日志纳入Git。
历史条目中“未提交”和失败状态保留为对应阶段记录，不覆盖本轮端到端结果。


本次推送前复验：两个 SLA runtime 文件开启 `HCU_PLUGIN_RUN_GPU_TESTS=1`
后各7项通过（共14项，无skip，包含GPU与变输入Graph）；adapter对应算子与
custom-op定向130项通过，CPU契约38项通过。两仓L0及导览freshness通过。
主机全量unittest当前分支和干净`768b2e6`归档各132项，均为1 failure、
2 errors、13 skipped，失败/错误用例集合一致：主机缺torch，以及现有
arg_utils测试替身缺field_names。保留全量非GREEN结论，不以定向或模型通过
替代未通过的全量项目。导览未新增浏览器渲染/交互截图证据。
## Qwen3.6-35B-A3B on the 0.5.22 plugin and adapter branches (2026-11-16)

The Qwen4 PLE module imported the optional mapped-host adapter provider while
registering global hooks. On adapter revision 2701b07 the provider is absent, so
global registration stopped before completing even for Qwen3.6. Load the
provider at the PLE operations that use it, with no fallback for a missing
provider when those operations are requested. The target contract also records
the already registered DecodePreallocQueue._send_kv_metadata hook, independently
verified in the current disaggregation implementation.

On host-e, with official revision baa9bef and the adapter revision above, the
pre-change loader applied 615 hooks then logged a missing-provider error.
After the change the real loader registered and applied 650 hooks and exposed
all required resolution seams. The PLE execution path itself was not exercised.

### Preserve the adapter's Breakable Prefill driver gate

On Qwen3.6-35B-A3B TP2 the community configuration resolved Prefill to
Breakable, while the image baseline used eager Prefill. The plugin graph
lifecycle called its own private prefill implementation and bypassed the
adapter's driver gate, causing HCU workers to fail inside the NVIDIA
`cuda-python` stream capture probe. Call the public capture seam and honor an
active adapter gate on the effective original. There is no change to Full
Decode/Verify Graph capture or to plugin prefill implementations for other
backends. Deploy with the adapter revision that advertises the callable gate.

### Honor Qwen shared-expert ownership in the AITER W16A16 route

The Qwen MoE constructs its runner with `inplace=False` when the shared expert
reads the router input after the routed experts. The W16A16 AITER hook used
`inplace=True` unconditionally. The vendor ASM route writes the combined routed
output to that input; the Qwen shared gate then reads overwritten activations.
Forward the runner contract instead. This retains the in-place route for callers
that allow it, along with the AITER kernel and all original startup flags.

host-e isolation: disabling five optimization flags restored deterministic output;
restoring W16A16 and fused TopK reproduced the failure; disabling only fused
TopK did not recover. The new input-ownership test fails on the original
forward and passes after the fix. See the original-script integration and
1024/200 performance results in the run's validation artifacts.


## 2026-11-16 Qwen3.6-35B-A3B-W8A8 的 E5M2 KV

Qwen3.6-35B-A3B-W8A8 的目标模型以 `Qwen3_5MoeForConditionalGeneration`
加载，EAGLE draft 以 `Qwen3_5ForCausalLMMTP` 加载。在 gfx936、BF16 query、
page 64、FA3 和 HCU KV layout 的既有组合内，将目标模型加入 E5M2 配置例外
及 paged MHA query 门控，复用插件的 BF16 query 与 E5M2 KV 的 HCU 路径。
现有显式 K/V scale 检查继续生效。

原始 E4M3 脚本在 DAS 基线的变长 Prefill 与 target verify Graph capture
分别碰到 FA 和 paged attention 的限制。本次服务验证按用户指定设置 E5M2。
基于 plugin `fcbbc81`、adapter `d4f8afe` 与社区源码 `baa9bef`。
配置解析和真实 Hook 分发检查覆盖 MoE page 64、关闭 HCU KV layout、
page 16、Prefill/Decode query 及显式 scale。

Python 和 HCU 验证共 107 项通过，其中 3 项对拍 page 64、head dim 256 的 E5M2 KV，覆盖 query 长度 1、4、12 的 Graph 重放及变化的输入。

## 2026-11-14：DeepEP W4A8 contiguous 非 512 对齐宽度

用途：为 `release/sglang_v0.5.22` 当前 HCU DeepEP HIPC provider 补齐 W4A8 WASP mode 1006 的 N 对齐合同。改动保存在 `codex/pd-parallel-0.5.22-20261114`，未修改官方 sglang。

Qwen4Exp 的 gate/up 投影宽度为 1280；当前厂商 mode 1006 要求 N 能被 512 整除，真实服务在首次前向失败。先保留真实量化方法的 process_weights_after_loading → pack 消费者反例；mode 1002 在同一实际维度的独立数值检查未通过，不能直接切换作为回退。

仅 HCU、DeepEP、非 LightOP Marlin 且显式启用 SGLANG_USE_W4A8_CONTIGUOUS_HIPC 的权重加载路径将投影输出维补零到 512 的倍数，权重与通道 scale 均补零，保存原始输出宽度。contiguous 前向在 SwiGLU 前裁剪 gate/up，在加权 gather 前裁剪 down。AUTO 同时使用 masked 路径时也恢复原宽度。保留 INT8 激活、INT4 权重及 checkpoint scale/16；已有 aligned 与未启用路径不改变数值合同。没有新增 Hook 或环境变量。

本轮证据保存在工作区 `pd-disag/codex-work/parallel-search-20261113`，包括修复前反例、运行时回归、厂商独立数值测试和逐服务配置快照。实际验证：修复前 2 项反例复现 N%512 错误；修复后 15 项相关回归通过，包含加权消费者、空输入、正常/补零/共享 masked 布局。N1536/K2560/E128 的真实 GPU INT8×INT4 GEMM 与 FP32 参考通过（rtol .02、atol .01，BF16 输出），服务通过 8 项文本/视觉 smoke 与短算术。首个冷 256K 请求停滞，gdb 位于 deep_ep::Buffer::intranode_dispatch；尚无合格长上下文、MTP 或 SLA 性能结论。L0 与生成导览一致性检查通过；完整 CPU 单测 144 项、2 项失败、13 项跳过，两项失败在原 HEAD worktree 同容器复现（CLI 测试 stub 缺 field_names；镜像自动 bootstrap 提前载入 Torch）。导览浏览器渲染未验，宿主和容器无浏览器/Playwright。P 端 graph 关闭，D 端沿用 AITER，未宣称 padded DeepEP graph 支持或 CUDA 平台验证。

## 2026-11-14：实验性 Qwen4 prefill 原生 QSA reader

用途：在相同 sparse indexer、权重、FP8 cache writer 和 MTP 下，对照 P 端 reader 内核及全缓存打包成本。保持上述开发分支，不改 official 或 adapter。沿既有 metadata/forward_extend Hook 所有权新增实现选择，没有新增 Hook target。

`SGLANG_QWEN4_PREFILL_QSA_IMPL` 为 typed EnvStr，默认 `triton` 保留有效基线；`native-packed` 懒加载当前 HCU FlashAttention 的 packed BF16 API；`native-paged` 对 GQA group12、完整 top-k 槽窗口的已缓存请求直接读取 NHD FP8 页，其余受支持情况使用 packed API。只接入 BF16 Q、D256、GQA group 1–16、CP1 的普通 EXTEND；冷输入保留当前 BF16 K/V，D 与 speculative paged 分支不改变。QSA writer 调用 set_kv_buffer 时未传 scale，使用同一缓存单位 scale，带独立量化方法或 HND 池不进入分页路径。按现有 metadata 的页首 slot 生成页表，不复制 KV，FP8 buffer 使用保留 stride 的 view。每个 forward 的页表和设备 scale 随不可变 plan 持有，不在层间重新读取 GPU scalar。实际命中输出 provider/shape 日志。

独立真实 GPU 反例发现：原生 paged API 的空行返回零，空首块后有有效值时继续计算，而当前 Triton 的这些行返回 NaN。因此 wrapper 按当前 Triton block config 保留空首块 NaN；DP 多余行仍由既有 pad 出口清零。有效行、E5M2/native 与 uint8 carrier、非连续 interleaved KV、随机页表、重复索引、width67/2051、动态 FP32 scale 的首次数值测试误差不超过约 .002，但未经空行归一化时整体等价检查真实失败。该反例保存原始日志，不能以只检查有限值子集代替边界语义。

当前两项 CPU 回退/非目标 MRoPE 检查与 L0 通过。真实 provider 对 group6 的 paged 调用明确拒绝（requires group=12）；已在分派前保留该合同，TP4 对应 group6 使用其支持的 packed API，未改 vendor guard。新增显式 GPU lane 测试通过真实 MHA cache 构造及 set_kv_buffer → 公共 forward_extend → native consumer → DP pad，覆盖 Q24/KV2 与 Q6/KV1、冷/缓存、多请求和空行；该文件全部13项真实GPU/CPU检查通过（显式 HCU_PLUGIN_RUN_GPU_TESTS=1、adapter组合，8项新增reader组合全部命中并与现有Triton对拍；含公共缓存写读与DP padding，无逐层GPU item）。长模型 smoke、MTP、固定 cache SLA A/B 待执行；未宣称新接口已提高服务性能。P prefill Graph 关闭，Graph/其他平台与缺失这些专项 API 的普通 FlashAttention wheel 未验。浏览器渲染工具当前不可用，不以导览快照检查代替浏览器验收。

首轮模型 A/B 核验发现当前实际池为 HCUMHA BHSD，首版只接 NHD，配置 native-paged 实际回退到 packed；8项文本视觉与20项短/256K质量通过，但不作分页 reader 性能证据。新增真实 HCUMHATokenToKVPool 构造→写缓存→QSA pack Hook→公开 forward_extend 的 counterexample，修复前数值仍正确但实际 native-paged 命中断言失败。补齐只对该真实池类型的 BHSD→BSHD permute 视图，零 KV 复制；原生接口继续消费实际 strides。增加 NHD/BHSD 双布局，group6 仍保留 packed 回退。当前新服务 probe 在正式性能前要求所有 P rank 日志命中 native paged。补齐后的21项专项 GPU/CPU 测试全部通过（16项原生 reader 双布局组合）；新服务复验待执行，旧 case 保留 route-miss 标记，不重命名旧证据。


## 2026-11-14：实验性 PLE prefill 激活临时复用

用途：降低长 prefill 的显存峰值。PD 共卡实测在社区 PLE `_short_conv` 返回 SiLU 处额外申请 1.25GiB OOM。该分支的 advanced indexing 已生成独占连续临时张量，SiLU 输出没有其他所有者；原生 inplace SiLU 可复用它。decode fast path、target verify、CP、autograd 以及 CPU 保留有效原方法。新能力在 plugin，resource-tracker 兼容修复仍归 adapter。

以普通 AROUND Hook 接入 `_short_conv`，默认关闭。开启后复制函数全局字典，仅将这一个函数的 F 绑定为私有 facade；社区卷积、状态追踪和返回顺序不变，不改全局 Torch、函数对象或磁盘来源。首次执行核对已审查社区方法的完整 AST 指纹，未知上游/已有包装直接拒绝；不能把临时复用扩展到存在外部别名的输入。对默认关闭、非目标模式保留传入的 original，包括合法前序包装。

CPU 隐藏 GPU lane 从当前已安装社区文件 AST 加载完整原方法体，避免其模块导入时的硬件探测；以独立 FP32 逐 tap 深度卷积与 SiLU 参考核对数值、ragged/零长度行、状态和输入别名。该 lane 不证明完整模块注册。真实 GPU lane 另经正式 HookRegistry 注册/应用、社区方法与真实 Torch conv1d，核对 FP32/BF16、峰值显存和变输入/变初态 Graph replay；结果与模型服务验证另行登记，未执行的 lane 不标通过。


本次验证：隐藏 GPU 的完整社区方法 CPU 对照 4 passed/2 GPU skipped；随后停止已拥有模型服务，在 gfx936 的独立进程通过 6/6 检查。实际宽度 10240、1536 token 时，FP32 峰值 378470912→315556352 bytes，BF16 189235712→157778432 bytes，分别节省完整一个输出的 60/30MiB；首次 eager、正式 Hook、状态和变输入/变初态 Graph 均与当前社区方法逐元素一致。不能从这项局部峰值结果推导模型已不 OOM 或 SLA 已提高。服务候选及长输入 smoke/性能仍待执行。

L0 通过；完整 CPU unittest 在容器隐藏 GPU 环境为135项、2项既存失败和1项导入错误、13项skip：两项原有 CLI/cold-import 失败有此前基线记录；额外 mrope 导入在社区硬件探测处因无可见 GPU 失败，也在原始60e37隔离 worktree同环境复现。宿主缺 Torch 的运行另外保留错误日志，不称全套通过。导览构建/快照检查执行，当前无浏览器工具，未验浏览器渲染。证据在本次外部实验工作目录 logs/ple-* 与 snapshots/ple-gpu-preflight-status.json。


## 2026-11-15 PD trace 优化实验

用途：在0.5.22基线上验证QSA indexer并行度和prefill结果回收时序，全部开关默认关闭。

新增`SGLANG_HCU_QSA_PREFILL_LOGITS_MIB`（0=有效原函数，1..2048=显式FP32 logits预算MiB），通过`_qsa_prefill_row_chunk_size` AROUND接入，保留adapter提供的MQA/fast-topk实际provider。新增`SGLANG_HCU_PD_PREFILL_DRAIN_MODE=off|ready|wait`，在现有plugin overlap loop中提前回收上一批结果；ready复用scheduler原生全TP ready协商，wait复用原生阻塞结果处理，不更改collective组或KV生命周期。旧结果提前处理后本轮不重复pop，后续inflight与采样流程保留。

CPU验证：四项专用回归通过，覆盖预算回退/对齐/空输入和真实loop方法的队列结果所有权及顺序。三长度×三预算的完整QSA consumer索引检查已执行；fast_topk原生允许无序输出，极少数集合差异在baseline自重复也存在，所有变更行的FP32分数差最大1.12e-8。全零同分项集合可变化；因果与近期token检查通过，不能据此宣称全模型精度。L0和guide --check通过；完整unittest宿主缺torch，容器剩余mrope导入与CLI arg_utils mock失败，涉及文件本轮未修改，日志独立保留，未标全绿。三长度模型质量、MTP和SLA扩样待执行，当前尚未宣称服务性能收益。

部署组合为官方SGLang+adapter+plugin；官方工作树原有用户改动保留，本次不修改官方源码。plugin-only和非HCU设备不是本次验收组合。实验脚本/日志/结果保存在指定的`codex-work/trace-opt-20261115`私有目录；每次P/D重启使用Docker restart。最终执行范围与有效配置以本轮独立报告为准。

补充实现：`SGLANG_HCU_QSA_PREFILL_KEY_SPAN=0|1024|2048|4096|8192` 默认0保留有效原provider；显式启用时，只接管HCU Qwen4实际BF16 Q[*,4,128]、K[*,1,128]且压缩key数≥8192的prefill logits，通过consumer缓存的`qsa_indexer.qsa_mqa_prefill` AROUND接入。TileLang网格增加key分段维，保持FP32分数、逐head ReLU求和、scale和原BoltOPs因果mask；其它形状/dtype/短key路径回到原函数。独立16组对拍逐元素一致，512×65536从3.60ms到0.87ms，尚不能推导服务SLA。真实consumer与模型质量验证另行记录。

结果回收开关保留`get_next_disagg_prefill_batch_to_run`和ngram准备的原有顺序；仅在下一批forward启动前处理旧结果，避免越过chunk状态更新。真实loop回归同时检查plan→旧result→新run顺序。所有开关独立，内核不隐式扩预算、不接管decode。

DP配对实验：新增typed `SGLANG_HCU_PREFILL_MIXED_TIMEOUT=False`，通过`PrefillDelayer._negotiate_should_allow_prefill_pure` AROUND，在原协商返回后只处理仍被延迟的mixed分支。要求显式配置`--prefill-delayer-queue-min-ratio 0`以使用原6字段gather中的全局timeout标志、`--prefill-delayer-max-delay-ms`设上限、较大passes设兜底。放行只看已gather的全局第5列，不使用rank本地时钟决定collective序列、不增加通信；本地时钟只记wait指标。开关关闭、all/none、token watermark和原count超时均返回原结果。真实native pure方法AST的8种CPU合同通过，仍需多rank长输入服务验收。

key-parallel wrapper的start/end统一转为连续int32并供logits和原mask共用；首次实际命中按进程记录路由，供多P实例逐rank审计。P保持eager、D沿用原graph与原MQA provider，未声明新prefill内核的Graph/CP/FP8 scoring支持。CPU专用回归新增全局deadline与fallback检查，验证开关关闭不读取buffer、每次仅调用一次有效原协商函数。

组合模型验证补充：两组P TP2/DP2/EP2配D TP4/DP4/EP4，使用logits512MiB、key4096、wait drain、native-paged和mixed100ms。40个四长度确定性质量请求以及所选并发下116个算术/完整序列请求全部正确且正常结束。首轮N≥64的通过点为64K C27/N81（TPOT29.954ms，余量极小）、128K C22/N66（TTFT14.896s）和256K C9/N72（13.850s/21.318ms）；256K C10/N70和C12/N72失败点保留。P/D逐请求缓存最大最小均为页对齐后的85%目标。进一步C12/N132为14.022s/23.094ms、MTP74.05%，前72个prompt多重集与N72相同；首次突发全部计入P90，N132通过不覆盖N72失败，尚须最终新容器、三长度N≥128和所选并发精度复验。

匹配原trace的C5/N10已重新采集四P rank完整trace并读取校验：活跃forward平均8.801→5.618s，MQA3.375→0.753s、sparse attention1.177→0.717s；GPU完成到P结果发布最大6700→15.9ms。非profiling C5输入多重集与原轮相同，P90 TTFT18.878→11.652s。profiling数据与正式SLA点分开留档，不将N10推作稳定性结论。

新增局部行分工实验：`SGLANG_HCU_QSA_PREFILL_TP_ROWS=0`默认关闭，正数表示触发行数阈值，实验为4096。仅在CUDA、CP1、attention TP>1且足够长时，包装实际`QSAIndexer.select_prefill_tokens`，按attention TP rank切query及逐行metadata，保留完整压缩key，调用有效原方法；末rank补行后复用现有attention TP group的all_gather，裁回完整行数。没有修改全模型SP/CP、PLE或GDN状态语义。短行、CPU、CP>1、attention TP1及关闭均回原函数，不增加collective。

2/4张实际GPU上的完整consumer与真实NCCL索引all-gather已验证三长度、33行非整除及1行空local rank；所有输出检查原因果/近期token合同，top-k集合差异按独立FP32分数检查。256K形状TP4为99.73→28.16ms（含gather约2.23ms），TP2为99.70→52.69ms（含gather约1.72ms）；短行反而变慢，故保留阈值。测试使用真实GroupCoordinator.all_gather方法与注入的并行句柄/NCCL transport；生产HCU组provider、完整模型质量和服务收益仍pending。首次驻留P/D模型时的OOM及独立BF16 broadcast失败日志保留，后续通过在Docker重启后、Gloo控制同步和int32数据all-gather条件下取得，不隐去失败尝试。

TP行分工门禁：7项专用回归通过，L0检查614个文件通过，导览重建和`--check`通过。可见GPU的完整unittest执行151项、13项skip，剩余2项既存失败：CLI stub缺少field_names，以及镜像自动bootstrap导致cold-import提前加载Torch；两项均有上述基线复现记录，本轮未修改其实现或测试。日志为外部工作目录`logs/tp-rows-full-unit-gpu-visible.log`，不将全套标绿。浏览器渲染仍未验。

完整模型与高负载补验：实际TP4/DP2/EP4和TP4/DP1/EP4均在所有4个rank命中QSA TP行分工及原生reader，40个四长度确定性质量、8个文本视觉smoke通过，生产HCU attention TP group的索引all_gather实际执行。256K C8/N64分别为11.436s/20.004ms和11.859s/19.799ms；DP1的group6使用支持的native-packed，DP2用native-paged。TP4/DP4/EP4不启行分工时C8为16.482s/20.129ms，TTFT不达标。TP4/DP2行分工扩到C12/N132为14.402s/21.966ms、380.13 output token/s，P99/max30.813/35.554s；未胜过两组P2的14.022s/23.094ms、381.02 token/s，不因独立算子加速而认定服务容量已提高。上述局部行分工不是全模型SP/CP适配。

匹配C12/N132的关闭优化对照为28.753s/23.021ms、293.11 token/s，prompt多重集和四个harness哈希均一致；优化100ms组合的单次TTFT减少51.23%、吞吐增加29.99%。首次突发全部纳入P90，基线113个TTFT超15秒、优化10个且全为首次突发；不同N的旧失败保留，不以扩样掩盖突发尾延迟。PLE inplace完整模型质量与所有rank路由通过，但C12/N132为14.356s/23.120ms、380.38 token/s，未见服务收益，最终候选关闭。配对1000ms在C8/C12初筛改善突发最大值且吞吐略降，单凭初筛未证明提高容量；较高并发筛选另见外部验收记录。关闭mixed-timeout并恢复原生delay30的C12/N132为13.808s/23.366ms、377.73 token/s，单次约1.5%差异不称统计显著。最终配对取值由统一N≥128的容量复核和Docker新启动复验决定。

边界搜索首个新容器在第二组P的disaggregation warmup发生VMFault/worker -11，尚未进入正式测量；原件独立保留，不纳入性能点或仅凭等待栈归因。每次服务重启均经过Docker restart。最终三长度边界、所选并发精度、新容器重复、原生P/D缓存、MTP及8191入口恢复以外部实验验收记录为准。未执行长时间混合负载或浏览器渲染，不将本次局部primitive/模型smoke扩展为全模型精度或其它平台验收。

统一N≥128的边界搜索已执行：64K C26/N130：TTFT P90 7.076s、TPOT 29.706ms、MTP 74.72%/3.240；128K C30/N150：TTFT P90 14.455s、TPOT 32.615ms、MTP 69.25%/3.076；256K C14/N140：TTFT P90 13.986s、TPOT 23.992ms、MTP 71.99%/3.158。每个选定并发另执行算术/完整序列质量并正常结束。首次突发全部计入P90，失败邻点和P99/max另列，不能当作逐请求时限。该轮组合adapter新增真实HIP multimem探测回退门，未修改社区或vendor源码；最终提交后的Docker新启动复验和8191恢复尚待执行，以独立acceptance.json为准。

## 2026-11-16：空 DP rank 防护迁出 SGLang（静态核验）

用途：按用户要求检查并清理 SGLang 未提交改动，将当前 PD 配置需要的防护集中到 plugin。工作分支 `codex/pd-empty-rank-0.5.22-20261116` 继承 plugin `f0756cb1e9a1b23ef354ab39cbf8bb3ca9b60f1d`；SGLang 基线 `baa9befa381511cd4d56f83980951e5a45fffc6d`，adapter 保持 `db858b34fbdf15ba676f86909eff31fab239d5ed`。清理前五文件补丁 SHA256 为 `08a0dda4498132c4465e04909b200de024f0b42aa83247da476c26c8cc98ef8b`，完整补丁和逐文件 clean/dirty 快照保存在外部实验目录 `pd-disag/codex-work/sglang-dirty-cleanup-20261116`。本次归属遵从用户明确的“需要的改动放到 plugin”要求，未改 adapter 的平台语义 seam。

静态调用链表明，这批改动是空 token/rank 正确性防护，不能当成独立的非空算子提速。保留四处：沿既有 GDN extend REPLACE 入口增加 HCU 空输入返回；为 Qwen3.5 fused QKV prepare、QSA pending slots 和 Sampler.forward 添加三个窄 AROUND Hook，并同步目标合同。非空或非 HCU 路径调用当前有效原方法。QKV 空路径保留投影、split 和当前原生 fused norm/RoPE 调用，随后按 q_size/kv_size 明确返回空二维张量；不提前跳过可能具有通信职责的投影。Sampler 空路径保留原有 NaN 检测和入口 trace。QSA 缺请求映射时只允许零 logical tokens，非空保持显式异常，且先执行原 rows 转换。

删除两处冗余修改：上游 GDN decode 已被 plugin 自有实现替换，修改上游方法体不改变当前 HCU decode；split helper 的两个仓内生产调用分别来自已保护的 extend 和 MIS 分段，而冻结三进程配置均为 enable_mis=false，故当前配方不再需要额外 split 空输入补丁。该判断限定于当前调用链及配置，不推断启用 MIS、外部直接调用或 plugin 自有 decode 的全部空输入边界已通过测试。QSA 函数存在 from-import 消费者；当前固定 SGLang HookRegistry 在 setattr 后以对象身份遍历模块传播绑定，覆盖 qsa_indexer 和 plugin 缓存别名。此处只核对源代码机制，未运行 Hook apply。

本次验证范围仅为 stdlib AST/源码比较、注册入口与目标合同、补丁备份、git diff 检查、离线 L0 和导览生成一致性。不导入运行时，不执行 CPU 张量/单测、GPU、Graph、服务重启、请求、精度、MTP 或性能测试；浏览器渲染未验。原有 SLA/acceptance 继续对应旧 plugin 加 SGLang dirty 的历史组合，本次 clean SGLang 加新 plugin 组合运行验收 pending，不能复用历史通过状态。


## 2026-11-16：PD 优化基于最新 0.5.22 上游准备评审

用途：将当前 PD 优化分支的维护面整理为一个本地评审提交，基于 upstream release/sglang_v0.5.22 的 81315b299ff4620205372e1b9997b226e3fb650b。来源优化提交为 28861d1af101120dec24d07a5b5a7a49440f0892；配套 adapter 评审分支 fix/pd-hip-bootstrap-multimem-v0522 基于 0318ca3129fd1cc4642db52bd3e6faa308ce4ece，官方 SGLang 仍为 release/v0.5.22 的 baa9befa381511cd4d56f83980951e5a45fffc6d。

实际三方应用仅冲突 docs/hcu-sglang-development.md 和生成的 architecture.html；保留上游 DeepSeek V4.1/CI/DSV4 decode-radix 防护及全部原开发记录，再拼接本地优化记录并重建导览。所有本地优化运行时文件继续与来源分支逐字节一致，所有仅上游修改的文件继续与最新上游逐字节一致。保留 opt-in QSA workspace/key split/TP rows、native reader、PLE activation、PD drain/pairing、DeepEP 补齐及空 rank 防护，不把未选用的实验路径记作最终性能收益。

本次是分支整合与离线检查；独立 worktree 不替换当前运行服务的源码根目录，未重启服务或在新组合上生成模型请求。此前 clean SGLang + plugin 28861d1 + adapter 2e723cc 的 2026-11-16 短测为旧证据，不外推到同步后的新提交：8项文本视觉 smoke 和16项短/长 QA 正常，MTP 71.93%–73.64%；64K C26/N52 的 TPOT 30.274ms、128K C30/N60 的 TTFT 21.910s、256K C14/N28 的 TTFT 22.188s 未达对应 SLA。更早大样本通过记录使用旧版本及不同预热，不能改写为本次同步后通过。新组合的 Graph、生成、精度、MTP、长稳及性能仍 pending；离线检查结果见本节后续验证记录。

本次实际验证：L0（618个Python文件、8个skill）和导览重建/一致性通过；7项PD trace tuning定向CPU测试通过。固定官方SGLang源码、HCU_ADAPTER_HOST=none且隐藏GPU的全套unittest执行142项，126通过、13跳过、2项断言失败、1项导入错误。两项失败（CLI stub缺field_names，冷导入被镜像bootstrap提前载入Torch）在最新upstream 81315b2的独立worktree中各自复现；MRoPE导入触发官方SGLang GPU架构探测，在隐藏GPU时No CUDA GPUs are available，上游相同导入也复现。没有修改这些既存测试/加载行为，未将全套记为通过。配套adapter定向CPU测试79通过、16跳过，L0通过但有31项提示。GPU/native/Graph及同步后模型验收未执行，导览浏览器渲染未验。完整日志在外部实验目录pd-disag/codex-work/upstream-pr-20261116/logs。


## 2026-11-16：PR #68 同步已合入的 Qwen3.6 与扩散加载改动

用途：解决 PD prefill 优化 PR #68（来源 `3109080`）与目标分支
`release/sglang_v0.5.22@8b730e0` 的合入冲突，保留两个已合入 PR：
Qwen3.6 / graph / PLE 懒加载修复（#69，`74f8232`）和扩散流式加载与
Wan2.2 SLA（#65，`8b730e0`）。独立评审分支为
`fix/pr68-upstream-conflicts-v0522`，不替换现有服务的源码 worktree。

实际文本冲突只有本开发记录与生成页 `architecture.html`。保留上游完整
开发记录，再保留 PR #68 的全部新增记录；导览由构建工具重新生成。
`hcu_sglang/__init__.py` 与当前目标合同自动合并后另行核对：保留上游
`register_legacy()` 聚合与流式加载入口，同时保留本 PR 的 sampling 注册
及全部 QSA / PD / 空 rank 合同。其他运行时文件无手工冲突修补；上游专属
改动与原优化专属改动按文件核对，不删减双方功能。

本轮实际验证：L0 629个Python文件、8个skills通过；导览重建与快照检查通过；
7项PD trace tuning CPU定向测试通过。全量CPU unittest执行142项：126通过、
13跳过、2失败、1导入错误。CLI stub缺field_names、镜像冷导入预加载Torch
两项失败，以及隐藏GPU时MRoPE导入触发官方GPU属性查询的错误，均在最新上游
8b730e0的独立worktree、相同环境下复现，未将全量测试记为通过。58个双方各自
修改的文件逐字节保留；公共注册入口按AST核对为上游入口加原PR的sampling
两节点，目标合同为双方集合的精确并集。运行中的三个源码根目录及此前评审
worktree均未改动，容器未重启。当前环境无浏览器/Playwright，生成页未做实际
浏览器渲染复验；构建快照和已有导览契约测试不等同于视觉验收。

此前 `3109080` / adapter `5be2e09` / 官方SGLang `baa9bef` 的256K/C5 trace
与smoke是合入前的历史证据，不能外推为本次同步后组合的GPU / Graph / 模型
精度或SLA已验证。本轮不重启Docker、不启动模型、不发送推理请求；仅完成
本地解决、离线验证与评审交接，尚未push。


## 2026-11-16：PR #68 QSA 空 rank 守卫冗余计算清理

用途：处理 review r4583365330，删除 `around_pending_ring_slots` 中结果未使用的
`token_to_batch_idx.long()` 转换与切片表达式。该表达式是迁移空 rank 防护时
保留的多余计算；此前静态迁移记录所述“先执行原 rows 转换”不再保留。
HCU 缺请求映射时，零 logical tokens 直接返回同设备的 long 空张量，非空输入
继续显式报错；其它情况原样委托 original，由原函数完成索引转换和截断。
没有补入截断赋值，也未改动官方 SGLang、adapter 或其它优化路径。

本轮通过5项针对性 CPU 张量检查：空输入不求值 token_to_batch_idx、非空缺
映射报错、非 HCU 原样回退、正常 extend 与 decode 委托原函数完成转换和截断；
同时复现删除前多余求值。检查从实际源码抽取函数，未实际加载 Hook 或运行GPU。
7项既有PD trace tuning CPU测试通过，并执行L0和导览重建/快照检查。
本次仅一行运行时代码清理，未重跑全量CPU discovery、GPU、Graph、模型精度、
smoke或SLA；未重启容器或改变在用服务源码，生成页未做浏览器渲染复验。


## 2026-11-17：PR #68 QSA key分段尾块行界收敛

用途：处理 review r4585717820。该 review 判定
`hcu_sglang/models/qwen/qsa_mqa_split_key.py` 的尾块越界读 `Starts`/`Ends`
会污染 `start_min`/`end_max` 并导致输出错误，属 P2。核实后**结论不成立，
但空转是真实的性能项**，据此只做行号收敛。

核实过程：该 kernel 的 `pass_configs` 未设置 `TL_DISABLE_SAFE_MEMORY_ACCESS`，
TileLang `LegalizeSafeMemoryAccess` 会为 global buffer 下标插入显式谓词。容器
`<pd-container>`（tilelang 0.1.15+dtk2604、HIP 后端）编译后生成的设备码为
`if (((blockIdx.x*32) + (threadIdx.x & 31)) < rows) condval = Starts[...];
else condval = 0;`，`Ends` 与写入侧 `Logits` 同理。显式设置
`TL_DISABLE_SAFE_MEMORY_ACCESS=True` 重新编译后该谓词消失，反证守护归属该
pass。同栈 BoltOPs `tilelang_qsa_mqa_prefill` 的注释亦说明 generic kernel
保留 safe-memory pass 使尾块在设备码中谓词化，故刻意不做行 padding。

真实影响：无效 lane 读 0 使 `starts_f` 的 0 拉低 `start_min`，尾块从 key 轴
起点起扫。该污染只会扩大覆盖范围（`min` 变小、`max` 变大），不漏写有效区间，
随后 `_tilelang_qsa_mqa_mask_kernel` 将 `[0,start)` 与 `[end,keys)` 置 `-inf`。
探针实测 rows=1/17/20/31/32/33/40/64/65/512/513/1024/1025/2048/2049、
key_span=1024/2048/4096/8192、keys=65536/131072 组合，区间内与 torch 参考
最大误差 9.5e-07~2.9e-06，无 NaN，输出不受影响。

修改：`for qi in T.Parallel(block_q)` 内改为 `row=T.min(row_base+qi,rows-1)`
后读 `Starts[row]`/`Ends[row]`。clamp 后仍取块内有效行，归约结果精确，且不引入
`if_then_else`；未采用 review 建议的“无效行 starts 取大整型、ends 取 0”。
同组输入下三种实现逐元素一致，clamp 优于 sentinel：rows=40/span=1024 现状
0.143ms、sentinel 0.091ms、clamp 0.082ms；rows=20/keys=131072/span=8192 为
0.508/0.361/0.318ms；rows=512/keys=65536/span=4096 为 0.993/1.134/1.002ms
（sentinel 在该档反而慢于现状）。真实规模 rows=1025/span=1024 由 0.298ms
降到 0.218ms，rows=2049/span=4096 由 0.549ms 降到 0.414ms；rows 为 block_q
整数倍时三档无差异。

新增 `tests/runtime/qwen4_qsa_split_key.py`：4 项真实设备对拍（rows=17/33/65/64，
覆盖不足一块、刚过一块、非对齐且跨 key 分段、对齐）校验区间内数值与
“有限值个数等于 in-range 个数”；1 项生成源码断言校验 `Starts`/`Ends` 加载
带 `min(..., rows-1)`。红绿已复现：移除 clamp 后只剩源码断言失败，4 项数值
用例仍通过——这正说明越界读不影响数值，只有空转差异。

验证边界：5 项新GPU用例通过；L0 通过（630 python files）；导览重建与
`--check` 通过。全量 `python3 -m unittest discover -s tests` 为
139 tests / 1 failure / 2 errors / 13 skipped，与本改动无关（`sglang` 未在
宿主安装导致 `server_args` 导入失败），stash 后基线一致。未重跑服务 smoke、
SLA、整模型精度，未重启容器、未启动模型；改动前已在容器内用探针脚本
复现全部数字。


## 2026-11-17：PR #68 QSA key 分段内核尾块行界收紧

用途：处理 review r4585717820 对 `hcu_sglang/models/qwen/qsa_mqa_split_key.py`
尾块读取 `Starts`/`Ends` 的 P2 结论。该结论所述“越界设备内存读取返回垃圾值”
不成立：该内核 `pass_configs` 未设置 `TL_DISABLE_SAFE_MEMORY_ACCESS`，
TileLang `LegalizeSafeMemoryAccess` 已为 global buffer 下标插入谓词，实际生成的
HIP 设备码为 `if (blockIdx.x*32 + (threadIdx.x & 31) < rows) condval = Starts[...]
else condval = 0;`，`Ends` 与写入侧 `Logits` 同构；显式关闭该 pass 重新编译后
谓词消失，可确认守护来源。BoltOPs 同栈 `tilelang_qsa_mqa_prefill` 的注释亦说明
generic kernel 依赖该 pass 谓词化尾块，因此刻意不做行 padding。

但尾块空转真实存在：越界 lane 读 0 会把 `start_min` 拉到 0，使尾块从 key 轴起点
开始扫描。该污染只扩大覆盖区间（`min` 只会更小、`max` 只会更大），不漏写有效
区间，且随后 BoltOPs mask kernel 把 `[0,start) ∪ [end,keys)` 置 `-inf`，故不影响
正确性。本轮改为行号钳制 `Starts[T.min(row_base+qi, rows-1)]`，对块内有效行做
精确归约，避免空转；未采用 review 建议的“越界行 starts 取大整型、ends 取 0”，
因实测钳制方案逐元素一致且更快（sentinel 在 rows=512 时反而慢于修改前）。

验证：新增 `tests/runtime/qwen4_qsa_split_key.py`。数值侧覆盖 rows=17/33/65/64、
key_span=1024/2048/4096，与 torch 参考逐元素对比（atol/rtol 1e-4）并校验
finite 单元数等于 `[start,end)` 单元数；源码侧断言生成的 `Starts`/`Ends` 载入
带行钳制。红绿已复现：钳制回退后源码断言失败，恢复后5项通过。
容器 `<pd-container>`、tilelang 0.1.15+dtk2604、单卡 HCU4 显式
`HCU_PLUGIN_RUN_GPU_TESTS=1` 执行。性能侧独立探针（非仓库测试）测得
rows=513/span=1024 由0.208ms降至0.149ms、rows=1025/span=1024 由0.298ms降至
0.218ms、rows=2049/span=4096 由0.549ms降至0.414ms，rows为32倍数时无差异；
该组数据来自探针而非服务，不能外推为端到端收益。

未验证：未重跑全量GPU/Graph、模型精度、smoke或SLA；未重启容器、未改动在用
服务源码。CPU discovery 结果与改动前一致（139 tests，1 failure + 2 errors
来自 `sglang.srt.arg_groups.arg_utils` 缺 `field_names`，属既有环境缺失）；
L0 通过，导览已重建并通过快照检查，生成页未做浏览器渲染复验。尚未push。





## GDN B+ commit 链与 lightop.gdn 适配

### 做了什么

- B+ commit handoff：verify 只写全接受快照行，commit 用指针交接、只重放被截断的行，跳过 6 GiB 整状态 scatter。
- radix extra_buffer：按 interval 跨界步补写 track 行，跳过环形快照列与截断重放列；过期 stash 条目丢弃不再提交。
- verify conv：HIP twin 拒绝 intermediate-window 参数时回退 Triton；`SGLANG_GDN_HIP` 单开关，旧分项变量告警忽略。
- target verify overlay + HCU causal_conv1d；prefill/decode 保持 upstream。

### 最终性能对比

| 场景 | 基线 | 本 PR | 变化 |
|---|---:|---:|---:|
| handoff 全栈 vs plain 集成（radix ON，40/40 单波） | 1234.96 tok/s / 24.99 ms | 1314.08 tok/s / 22.92 ms | +6.4% / −2.07 ms |
| GDN 开 vs 全关（radix ON，同配置） | 1052.37 tok/s / 28.29 ms | 1231.48 tok/s / 25.05 ms | +17.0% / −3.24 ms |
| aicc vs hipcc 构建（交付口径，radix OFF） | 1201.88 tok/s（accept 0.890） | 1300.61 tok/s（accept 0.946） | +8.2% |

### 正确性证据

- GDN 单测全过（test_gdn*.py：commit/handoff step/radix track/stash/conv/overlay/fork/resync）。
- 集成副本 l0 gate passed；handoff vs plain 固定 8 prompt、greedy c=1 逐字节 8/8 一致。
- HumanEval（164 题，T=0.2/top_p=0.95/rep=1.1/thinking/batch 64，无 seed，max_tokens 100900）：handoff 修正版（radix ON，40 请求/0.87）161/164、159/164、162/164（98.8%，失败仅 #145 题面测试缺陷与 #147 抽取为空）、原子化降级与环形列 track 暂存修复后 163/164（99.4%，唯一失败 #145）；plain 同配置 160/164，另 0.89/48 配置 162/164；历史 163/164 基线（radix OFF）唯一失败 #145。其余轮次失败为长思考空输出（#99/#108/#146 撞 max_tokens）、代码逻辑（#47/#93/#116/#148）、缺 join/括号（#86/#38）与 #145 题面陷阱；同配置 handoff 与 plain 均值相当，未见 handoff 相关数值回退。
- 注：HumanEval 单轮 T=0.2 采样噪声 σ≈2.2 题；历史 99.4% 基线为 163/164（radix OFF，唯一失败 #145），复测见 PR 讨论。
- 200k 全量复跑（handoff，streaming，max_tokens 200000、context 262144、timeout 3600s、并发 64）：160/164；失败 #99（finish_reason=length，生成 119743 tokens，受 KV 池 120064 上限限制而非 max_tokens）、#47/#158（finish_reason=stop；同 9 题三臂中多数 2/2，非稳定失败）、#145（题面）。无超时与输出解析失败；相对 100k 轮的 161，#116 FAIL→PASS，#47/#158 PASS→FAIL。同 9 题三臂各 2 次（handoff/plain/GDN-off）为 14/16、14/16、11/16（均不计 #145）：GDN 全关未修复 #47/#158（两题在三臂中多数 2/2），且因 #99/#116/#146 失败降至 11/16。

- replay 路径的 layer cache 解析抽成 `_layer_replay_src`，行为不变；GDN 单测与 l0 gate 通过。

### 回退与边界

- `SGLANG_GDN_HIP=0` 回到上游 Triton；lightop 缺失时同一开关不生效；旧分项变量告警忽略。
- radix ON 时启动需 `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`，mamba 160 + mem 0.89 下 c40（160//4）。
- 未验证：PP/多卡、mamba dtype 变体；干净上游对照还需关 `SGLANG_USE_CAUSAL_CONV1D`、`SGLANG_HCU_FUSE_QKVZBA_VERIFY`、`SGLANG_GDN_ZBA_STRIDED`。

### 依赖

- lightop 侧 GDN 预编译库：HYGON-AI/lightop#171。
- FA 的 varlen layout：HYGON-AI/flash-attention-das#2。
## 2026-11-17 GEMM 后端可插拔与量化头通用接缝：SGLang 0.5.22 适配

用途：把 bf16 linear、未量化 lm_head，以及量化 lm_head 的 provider 接缝收进一个可选择的接缝，
让 hbird 只是其中一种实现，换后端不改模型代码。归属判据：新增 provider 与框架适配
属于 plugin；本 PR 不修改上游。

### 代码与组合边界

- 官方 SGLang 固定为 v0.5.22；plugin 基线 `main` @ `289b7fbc56377c4e8bb44b48dfc54f93c70cb5fb`。
- 本 PR 自交付分支 `qwen3.8-27b-perf` @ `e7a0da6` 拆出；设备证据同该交付候选。
- `layers/gemm/backend.py` 是唯一接缝：`GemmProvider` 协议、后端选择、`convert_model`、
  `lm_head_linear`、`prepare_quant_head`、`install_shim`，日志统一 `[gemm]`。
- 选择按能力拆分：`SGLANG_GEMM_BACKEND` 管 bf16 linear 与未量化 lm_head
  （legacy `HBIRD_GEMM_SGLANG=1` 等价 hbird）；`SGLANG_QUANT_HEAD_BACKEND` 只选量化
  lm_head 的 provider，缺省 `auto` 跟随 `SGLANG_GEMM_BACKEND`。`quant_lm_head.py` 是
  转发薄壳；具体模型的 FP8 草稿头量化不在本 PR，属于后续 MTP 量化分支。

### 已有设备与模型证据（2026-11-17）

单卡 gfx938，模型 `/data/Qwen3.8-27B`，TP1/PP1，`fa3`、page 64、fp8 e4m3 KV、
NEXTN steps=4 adaptive、decode graph 批次 1..40、`--disable-radix-cache`。

- 40/40（c40/2k2k，`TEMP=0`）：**1300.07 tok/s / Mean TPOT 23.34 ms**
  （`logs/bench_final_e7a0da6.log`）。
- HumanEval 完整 164 题：**163/164**（基线 161–163）；已知错题 9×4 复跑 29/36
  （上一臂 30/36），差异在长思考噪声内。
- L0 passed。

- HumanEval 精度报告（evalscope，2026-11-16 15:44:08）：

  | Model | Dataset | Metric | Subset | Num | Score |
  |---|---|---|---|---:|---:|
  | Qwen3.8-27B | HumanEval | Accuracy ↑ | openai_humaneval | 163 | 99.4% |
  | Qwen3.8-27B | HumanEval | Pass@k ↑ · k 1 | openai_humaneval | 163 | 99.4% |

  运行记录：`Evaluating[humaneval] 100%| 164/164 [1:00:39]`，
  `predictions complete, aggregating scores...`，Accuracy 163/164 = 99.4%。

### 测试方法与本 PR 的贡献

- 40/40 复现命令：`PORT=9160 TAG=<tag> bash /workspace/clean-stack/bench_verified.sh`
  （内部调用 `vllm_bench_driver.py --backend openai --base-url http://localhost:9160
  --endpoint /v1/completions --model /data/Qwen3.8-27B --dataset-name random
  --random-input-len 2048 --random-output-len 2048 --num-prompts 40
  --max-concurrency 40 --ignore-eos --seed 42 --temperature 0`；
  脚本在 40/40 全部成功前拒绝出数）。
- 早期同卡 c40/2k2k A/B（`PERF_RECORD.md`、`perf/c40_step*.txt`）：hbird lm_head 快路径
  **+5.0%**（677.90→711.80 tok/s），线性层打包 **+16.4%**（相对 step2，累计 **+24.6%**）；
  交付整栈对产线 0.5.18 为 **+5.1%**（1300.07 vs 1236.93 tok/s，TPOT −0.86 ms）。

### 依赖、回退及证据

- lightop/torch 选择器已接受但暂无实现：告警并保持上游 GEMM；量化头依赖 provider
  提供 packed-tile 能力，本 PR 只交付接缝与薄壳，不包含模型侧 FP8 草稿头。
- 回退：`SGLANG_GEMM_BACKEND=none`（或 `HBIRD_GEMM_SGLANG=0`）全部回上游 GEMM，
  草稿头保持 bf16。
- 设备证据来自交付分支 `qwen3.8-27b-perf` @ `e7a0da6`。
## 2026-11-17 FA 查询准备钩子与 silu 回退

**问题来源**：从交付分支 `qwen3.8-27b-perf` 拆出独立的平台适配改动，形成独立 PR（分支 `qwen3.8-27b-perf-misc`，基线 `main` `289b7fb`）。

**改动范围**：

- `hcu_sglang/layers/attention/flashattention_backend.py`：新增 `prepare_paged_mha_query` AROUND 钩子，0.5.22 下补 fp8 KV 的 k/v descale tile；`around_init` 同步改写模块级 `flash_attn_varlen_func`/`flash_attn_with_kvcache`，否则 forward 仍调用上游模块全局、插件路由不生效。
- `hcu_sglang/layers/attention/flashattention_interface.py`：fp8 查询缺省 descale 补 1.0（与 backend 的 k/v descale tile 配套；三者缺一 wheel 会拒绝 varlen）。
- `hcu_sglang/layers/norm_activation.py`：`lightop` 不可导入时回退官方 `SiluAndMul` 实现。

**未纳入**：HND page-major 池识别（本栈未启用 `SGLANG_USE_HND_KVCACHE`，`SGLANG_HCU_FA_PAGED_BSHD` 无消费方，已移除）；`server_args_hooks.py` 的 `hasattr` 清理；`speculative_compat.py` 的 EAGLE rejection-sampling 默认（本栈走 NEXTN，且上游已有 HIP 策略）。交付分支 `pyproject.toml` 的 package-data 差异和线性注意力相关环境变量属于另一个 PR，本 PR 不包含。

**集成栈验证（2026-11-17）**：

- 40 请求 × 2k/2k、TEMP=0、radix cache 开启、mamba 160、mem 0.89、
  `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`，全部加速项开启：40/40，
  **1231.48 tok/s / Mean TPOT 25.05 ms / Mean TTFT 12.40 s**，
  `#running-req: 40 / #queue-req: 0`。
- 同配置基线树：40/40，1195.23 tok/s / Mean TPOT 25.92 ms。
- HumanEval：163/164 = 99.4%（evalscope，2026-11-16，Qwen3.8-27B）。
- 错题 9×4 复跑（radix 修复树）：28/36 通过（77.8%），与无 radix 基线 29/36 同档。
- `python3 -m py_compile` 通过；`python3 ci/l0_gate.py` passed（755 个 Python 文件，8 个 skill）。

**未验证项**：

- 未在真实 HCU 设备上运行模型；fp8 descale tile 与 lightop 回退缺少实机/整模型验证。
- 未运行 GitHub CI。

## 2026-11-17 HYV4 interleave prefill CP8

目标为官方 `baa9bef` + adapter `253989d` + plugin `3fab2fd`，沿用
`launch_hy4_sqw4.sh` 的 TP8/CP8/EP8、dense TP1、DeepEP、slimquant W4A8。
行为参考 `JaneEyreliu/sglang-das:feat/hy4_dcp_adapt` 的 `49a3350`；
目标框架由 eager runner 负责 CP metadata、输入分片和 logits 前聚合。

- HYV4 hook 为 runner 提供完整 embedding 与 positions；iHC 留在 rank 本地的
  forward body，dense FFN 使用完整权重，避免对不同 token 的 TP 部分和做归约。
- HCU 且精确匹配目标拓扑时，以进程内的私有函数绑定接入官方 model resolution；
  保留其他 provider、非 CP HYV4 及上游 DCP 检查。decode 复用现有
  `current_dsa` 的 native FlashMLA sink 路径；该组合中 auto KV 解析为 FP8 E4M3。
  不修改 adapter 或官方源码，不从 DAS fork 动态加载实现。
- 在目标容器复现旧版 model resolution 拒绝；改后原脚本 argv 通过完整 resolution，
  并确认当前 DSA backend 的 provider 来自 plugin。会话期间全部 8 张 HCU 显存均
  高占用，整机 load、decode graph、prefill 和生成验证待空卡执行。

S3 空卡重试时，native Ninja 在 5 秒内完成 fused RoPE 编译。Decode graph
随后暴露 HYV4 CT SlimQuant 专家误走官方 DeepEP 已退役接口的问题。
HYV4 CT packed 专家在 HCU DeepEP 下复用 `HCUW4A8Int8DeepEPMoEMethod`，
由该方法直接处理原始 checkpoint packing，普通 TP 路径保留既有 Marlin 加载。
S3 验证进程显式开启 contiguous/masked HIPC，沿用原脚本的 CP8/EP8 拓扑。

组合环境需在验证进程设置 `HCU_DEEPEP_BRIDGE=0`。plugin 的 dispatcher 直接
使用 vendor DeepEP 的 `quant_type` ABI。adapter 的 v0.5.21 兼容 wrapper
会隐藏该参数，使 low-latency 分支无法选择 INT8。

S3 的 DTK DeepEP wheel 清理 low-latency buffer 时不接受 `num_topk`。
`DeepEPBuffer.clean_buffer()` 按实际签名传参，保留 normal→low-latency 的清理。
2026-11-17 的 `S3-eval-20261117-171635` 验证中，八卡 decode graph
capture 和在线 replay 通过，对话 3/3。GSM8K 前 200 题、并发 16、0-shot
no_think 为 167/200（83.5%），耗时 1858 秒。13 题达到 4096 token
上限，均判错。该轮配置未启用 plugin 的策略化 CP。整批 prefill token
数可以被 CP8 整除时，旧 HCU 路径分片了 DSA 元数据，HYV4 model body
仍收到全量输入，多个不同 prompt 会产生相同的错误首 token。
通过校验的 HYV4 prefill CP 配置在 plugin 里开启策略化 CP，统一由 runner
分片模型输入、执行 DSA 并在 logits 前聚合。原启动参数足以选择这条路径。

S3 的 `S3-cpv2-20261117-180519` 对照进程只开启策略化 CP。19 组首
token 探针恢复正常，对话 3/3。同一前 200 题、并发 16、0-shot no_think、
4096 token 上限得到 195/200（97.5%），与历史 TP8 的总正确数相同。
两轮 CP8 的异常首 token 数为 28→0，达到 token 上限的题数为 13→0。
清空外部 CP 环境变量后，新代码通过原启动参数的解析验证。

## 2026-11-18 HYV4 CP8 新镜像接口复查

S3 新容器的 DTK 26.10 DeepGEMM masked HIPC 写入输出张量后返回
(block_m, n_tiles) 元信息。plugin 的 Tensor custom op 需要返回输出
张量 d，因此包装层显式返回 d，兼容旧镜像返回 Tensor 和新镜像返回
tuple 的两种 vendor ABI。20261117-201742 启动日志在 decode graph
capture 中出现 Unable to cast (64, 64) to Tensor，来自这一返回值差异。

plugin 289b7fb 的 Qwen 注册入口调用 qwen3_5.register()，同时缺少
qwen3_5 导入，本轮补齐已有模块导入，使注册能走到末尾。

本轮专项回归 12/12 通过。原 launch_hy4_sqw4.sh 于 2026-11-18
09:13:47 启动，decode graph capture 9.99 秒，09:17:49 服务 ready。
短对话三题分别完整输出 柏林、43、Jupiter，finish_reason 均为 stop。
日志位于 py_scr/logs/hy4_sqw4-20261118-091347.log 和同前缀
-chat.log。新容器本轮尚未重新跑 GSM8K。

2026-11-18 accuracy-20261118-093216 完整复测完成。复用历史
chat_probe.py 和 gsm8k_eval.py，对话 3/3，三题均正常 stop。
GSM8K 同题前 200、并发 16、0-shot no_think、temperature 0、
4096 token 上限，结果 194/200（97.0%），543 秒，退出码 0。
异常首 token、达到上限及无法提取预测均为 0。旧容器 CP8 195/200，
本轮第 101 题从正确变为错误，其余判定相同。历史 TP8 为 195/200。
原始日志和逐题 JSONL 位于 py_scr/logs/accuracy-20261118-093216-*。

## 2026-11-18 HYV4 配方环境变量行为补齐

参考 JaneEyreliu/sglang-das 的 feat/hy4_dcp_adapt，来源 49a3350。
目标为 official baa9bef、adapter 72484f4 和 plugin feat/hy4-cpep。
新增行为在 plugin，adapter 处理启动期旧 topk 名称与模型默认值的优先级。

- SGLANG_OPT_HY4_IHC_TILELANG 接到 boltops.ihc pre/post/head。
  外层模型 Hook 保持 RMSNorm 调用和 residual 返回协议，post_pre 组合
  经 post 与下一层 pre，关闭时继续调用当前有效 original。
- SGLANG_HY4_LINEAR_GATE_CP_SHARD 接到参考分支的 CP gate 分片与
  双 buffer 权重预取。只接受 prefill CP、attention TP1、DCP1 和
  unquantized gate；模型入口/出口负责 chain begin/end。
- SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q 控制 current_dsa 的
  concat，显式 1 调 HCU 算子，显式 0 使用 torch.cat，未设置保留基线。
- SGLANG_DSA_LIGHTOP_PREFILL_DEQUANT_KV 接到 LightOp 的 packed
  656-byte KV 解量化。也接受显式 SGLANG_USE_LIGHTOP_PREFILL_DEQUANT，
  专用变量优先；未设置保留原 dequant 路径。
- SGLANG_NSA_FUSE_TOPK、SGLANG_DSA_MQA_LOGITS_MEMORY_BUDGET_GB、
  SGL_CHUNKED_PREFIX_CACHE_THRESHOLD 分别兼容当前 canonical 名称，
  显式 canonical 值优先。adapter 在模型默认值应用前尊重旧 topk 名。

参考分支已删除 SGLANG_ENABLE_SPEC_V2。SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO、
SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES 等名字仅存在测试配方。
LIGHTOP_MQA_LOGITS_BETA_FP8 与 SGLANG_NSA_KPOOL_LIGHTOP_TOPK 在该来源
未发现实现，不能仅增加环境字段便声称旧行为已经迁入。
NIC、HIP、RCCL、ROCSHMEM 和 Triton 变量由各依赖解析；DeepEP 的单机 IPC
分支不支持 layered low-latency，且会重写 heap/context 参数。

数值回归覆盖 iHC 空/1/17/128 行、独立 RMSNorm、post/head、concat 与
packed-KV LightOp dequant。adapter model-env/bootstrap/spawn 回归 84 项通过。
整机验证使用原脚本，显式开启 iHC、concat、dequant、旧预算、旧 topk 和
gate CP 分片，实际日志与后续验收结果在本节继续记录。

2026-11-18 hyv4-env-20261118-112635 整机启用验证通过：
八卡 gate 分片 (2048,6144)，decode graph capture 10.55s；
真实 boltops.ihc pre/post/head 调用已返回。对话 3/3，32K 输入生成成功。
GSM8K 同题前 200、并发 16、no_think、4096 token 上限为 194/200
（97.0%），379 秒，退出码 0。开启前同容器为 194/200、543 秒，
第 101 题恢复正确，第 147 题变错。无截断/异常首 token/缺失预测。
多个开关同时开启，耗时变化尚未做单因素归因。日志均在 py_scr/logs，
前缀 hyv4-env-20261118-112635。完整迁移说明为 py_scr/HYV4_ENV_PORTING_1118.md。


## 2026-11-18 HYV4 原脚本 NEXTN/CP8 缺口迁移

来源固定 JaneEyreliu/sglang-das feat/hy4_dcp_adapt，SHA 49a3350084af4cfd6f3bc8f6c9c48513e6ea8add。本轮为 plugin 新能力接线；保留官方运行时文件和既有 adapter 平台桥。

新增 models/hyv4_nextn.py、models/hyv4_mtp_metadata.py，经 hunyuan_v4.register_hooks 注册五个 draft Hook。覆盖量化配置深拷贝/前缀与 gate 名映射、packed CT 权重转换和 scale 名、MTP 完整性检查、draft CP 输入入口、gate chain 和备用 stream 同步。hyv4_prefill_cp 的准入仅增加 NEXTN/EAGLE topk1 且 draft_tokens=steps+1 的正数链，其他限制保留。environ 将脚本的 SGLANG_USE_FUSED_RMS_QUANT 接到现有 SGLANG_USE_LEGACY_FUSED_RMS_QUANT consumer；consumer 显式值优先，保留 epsilon/量化能力校验。

真实 checkpoint 的 10 个 shard、1571 项归一化 MTP metadata 通过参考契约。专项/别名/linear 组合回归 28/28，包含真实 Hook 注册及公共消费者，L0 通过。全仓 discover 274 项中 86 failures、9 errors、27 skipped，涉及已有目标合同、来源夹具和 AST 快照；未以本轮专项通过替代全仓通过。

参考也无消费者的旧环境变量记录为 excluded/未确认，不补造开关；SGLANG_ENABLE_SPEC_V2 在来源已移除。原脚本的 Shell/相对路径/参数转发问题未混入运行时代码迁移。

原脚本的 NEXTN 整机服务验收正在执行，graph、实际生成和 GSM8K 暂为 pending。此前无 NEXTN 的结果不可外推。配置、脚本与本次日志统一保存在任务 py_scr 目录；完整执行记录为 HYV4_GAP_PORTING_1118.md。


## 2026-11-19 HYV4 NEXTN 输入缓冲区首次分叉

参考当前官方 DeepSeek NextN 与 `GlmMoeDsaForCausalLMNextN`（GLM-5.2），
二者共用 EAGLE worker/target verify，GLM-5.2 继承 DeepSeek NextN。
`glm5_next` 是另一条模型实现，不应误称为 GLM-5.2。
HYV4 当前同样经过通用 verify，不引入模型专属 acceptance/sampling。

在真实双请求中，padding 后 `seq_lens=[104,104]`，eager runner
registry grouped copy 后为 `[104,0]`，请求索引和其他输入尾部也被清零；
逐字段 copy 前后证据把首次错误收敛到上游 small_copy 的 HCU FastJIT
缓存/tuple launch，而不是 draft 权重或 FlashMLA。无模型的变 batch
最小例也复现，使用标准 Triton JIT 后逐元素一致。

修复归属 adapter：`hcu_adapter/small_copy_jit.py` 保留上游原内核与
已有别名，仅替换该对象的 run 为标准 JIT。plugin 本次没有新增算法修复，
临时 `HCU_VERIFY_DIAG_DIR` 注入已逐字节恢复到诊断前。
CPU 绑定 2 项与真实 HCU 变 batch/非连续/整数转换/变输入 graph 2 项通过；
原始脚本的 graph 生成与整模型精度另行记录，尚不能用组件结果宣布通过。
原始未提交改动均保留；未修改 official 源码与原始 launch 脚本。


### 2026-11-19 原配置整机复验结果

修复后原TP8/EP8/CP8、NEXTN steps3/topk1/draft4、graph开启：
单/双请求各两轮、n=2与六条不同内容并发均正常。
GSM8K前200、并发16、temperature0、no_think、max_tokens4096：
195/200（97.5%），219.75秒；200/200 stop与boxed，0截断/缺失预测。
5道错题完整输出已人工检查，为连贯解题/题意解释错误；本轮未再观察到原乱码。
原始响应、finish reason和运行日志保留在部署任务的
nextn-small-copy-fixed-graph-20261119-105758证据目录。
首次启动HIPBLAS分配失败不算通过，以上结果来自成功重试；
修复后未单独重启全模型eager配方，组件覆盖eager与变输入graph。
不是同工作区无NEXTN单变量A/B，不能据此证明全部模型数值等价。
图文导览此次未做浏览器视觉复验。代码保持未提交，原始脚本与official不改。

## HY3 INT8：专家分发类型

普通分发按 token 准备 INT8 与缩放值，低延迟分发显式选择 INT8，并通过 Adapter 保存的原生入口传递类型。BF16/FP8 的既有路径保留。修改位于 `deepep_current.py` 和公共 `deepep_fp8.py`，复用 `tests/runtime/deepep_current.py`；依赖配套 Adapter INT8 引用修复。这里不修改通信内核，主仓同步后的完整组合验证另记。

## HY3 INT8：完整 DeepGEMM 包接口配套

gfx936、DeepEP auto、ASM=0 使用包内公开 pair32 权重排列与 INT8 矩阵乘法接口，普通/低延迟路径共用权重存储；前后两次计算配套调整。框架修改为 `deepep_int8.py` 与 `hcu_deepgemm_w8a8_utils.py`，回归复用 `compressed_int8.py`。完整 DeepGEMM wheel 是外部依赖，不提交算子源码、编译包或补充扩展，不带 ASM=1 或激活诊断实验。其他架构与未选中路径保留既有行为。

主仓已包含 HY3 早期 FP8 与 NEXTN 缓存修复，不重复提交。仅合并重复 KV 布局判断的旧提交本次排除；HCU 布局仍默认关闭，当前 FA 路径在外层显式设 `HCU_FA_IMPL=vendor`、`SGLANG_KV_LAYOUT_HCU_FA=1`。原用户启动脚本不修改。


### 2026-11-17：同步主仓后的组合复测

固定公司 main：Adapter `253989dd224eec574c449b3516b2ace0d45ffe0d`，Plugin `3fab2fd6c723c0c8b17b44a565fc33d259464916`；官方 SGLang 0.5.22。仅保留两仓额外适配，不重复计入主仓已有 FP8/NEXTN 修复；没有新增仓库文件，纯重复布局整理提交排除。

本轮 Adapter 针对性回归 54 项、Plugin 23 项通过；两仓 L0、档位清单与导览快照检查通过。Adapter L0 有 32 项警告。Plugin 一项已有 CPU 用例会调用 GPU 专用量化接口，本轮排除，不宣称全量测试通过；UI/导览浏览器视觉验收未执行。

原用户启动脚本 SHA256 `9b39038c102e5d1df9e3ad98b29d5ac35cbbdefdda8a149c4654a7abe7bab7cc` 前后不变。HY3 INT8 W8A8、TP8/attention DP8、DeepEP auto、ASM=0、NEXTN 2/1/3、FA3、E5M2、page64、显存比例0.85、decode Graph BS16。外层显式选择 vendor FA、HCU KV 布局、本次源码与完整 DeepGEMM wheel；这不等于没有额外部署配置。官方会把 NEXTN 名称规范化为 EAGLE，并保留同一条 NEXTN/MTP 路径。

完整服务启动，8 个并发基础问答均为完整正确答案且正常停止；实际后端仍为 FA3，decode Graph=full、prefill Graph=breakable，日志有 Graph 执行。完成后仅停止本任务进程，端口关闭且显存释放。本轮未重跑 GSM8K、稳态性能、其他模型或其他架构，基础问答不替代精度/性能验收。

使用完整 DeepGEMM `2.1.0.post1+das.dtk2610.unknown` wheel，SHA256 `8b622a05075a705bf28d0d7bfe08a0d3402503bea0706d2bb72a84a8d461e59f`。没有新增内核实现、构建工具或补充扩展。原始日志、启动与清理记录、测试时 SHA 和最终 SHA 保存于仓库外 `hy3/pr_sync_20261117/`；提交内仅更新此说明。


## 2026-11-17：HCU FA KV 布局恢复默认开启

此处记录历史改动；2026-11-19 已恢复公司主线默认 false，当前行为以文末恢复记录为准。

用户要求保持 DAS 0.5.18 的布局默认行为。此前本分支需要外层设置 `SGLANG_KV_LAYOUT_HCU_FA=1`；现在在环境字段登记、KV 池、FA 读回和 Mooncake 传输四处同步改为默认 true，显式 0/false 仍关闭，不修改 FA 后端选择或推理参数。删除了与新默认值矛盾的原说明注释，没有新增源码或测试文件。

回归复用 `tests/runtime/flashattention_interface_cpu.py`，核对未设置、显式 0、显式 1 时 FA 与 KV 池判断一致，并实际经过 KV 池选择入口。历史布局关闭时的通用叠加结果不外推到新默认值；需要官方布局的 Triton 配方显式关闭。本轮在未设置该变量的独立进程运行针对性回归，24 项通过（另排除一项已有 GPU 专用 CPU 用例），覆盖默认开启、显式 0/1 以及 KV 池选择。L0 与导览生成/快照检查通过；浏览器视觉复核未执行。没有重新启动完整模型或 PD 服务，完整模型结果仍对应此前显式 1 的组合。

## 2026-11-19：gfx938 INT8 DeepGEMM 接口配套

HY3 INT8、DeepEP auto、ASM=0 在 gfx938 上原先会调用新包已移除的低延迟权重打包入口，启动失败。将已有 gfx936 pair32 权重准备及两次 grouped GEMM 选择扩展到 gfx938；normal 与 low-latency 共用打包后的权重，显式 ASM 与其他架构保持原选择。没有修改 DeepGEMM 包、量化方式或启动参数。

复用 `tests/runtime/compressed_int8.py`，本轮 16 项通过，覆盖两种架构、权重排列数值、存储共享、ASM 选择和两次 masked GEMM 接线。历史完整组合使用 gfx938/COV5 DeepGEMM core `2.1.0.post2+das.dtk2610.unknown`，原生库 SHA256 为 `82d924adb2d42e94b8a5f94d23f0365cc0251d8b38456e41532ee943b7f5c6b7`；wheel 是外部部署依赖，不纳入源码提交。本轮没有重新加载完整模型。

## 2026-11-19：INT8 空 token 输入不启动矩阵内核

DP Attention 中空闲 rank 仍可能进入线性层。此前 LightOp 在 M=0 时原生层报 `HIP invalid argument` 并直接退出，Python 无法捕获。`quant_ops.triton_scaled_mm` 现在只对维度匹配的二维空输入返回同设备、目标 dtype 的 `(0,N)` 空结果；非空计算、scale、bias 和后端配置不变。

复用 `tests/runtime/quant_ops_dispatch.py`，本轮 7 项通过，包含空输入不调用 ASM/Triton、输出契约及原分发回归。历史证据包含空输入 GPU/Graph 检查和完整问答，见上一轮任务记录；本轮仅运行相关 CPU 回归，没有把历史模型成绩计为本提交的新验收。

## 2026-11-19：HY3 INT8 RoPE 精度兼容与共享缓存隔离

固定输入逐层比较中，旧 DAS 与 Plugin 的主模型第 0 层在 RoPE 前一致；旧版使用激活 dtype 的三角函数表，官方 HIP 路径保留 FP32。仅在 HCU、QKV 权重为 INT8、非融合 RoPE 的 HY3 路径采用旧版数值。SP、融合路径、其他权重类型与其他平台不改。

此前未提交补丁直接修改共享的 `cos_sin_cache`，存在影响其他使用者的风险。本次保留该原缓存，单独保存 HY3 INT8 使用的转换结果；同一源缓存、设备和 dtype 复用结果，源对象替换或目标设备/dtype 改变时重新转换。复用 `tests/runtime/fix_attention_models.py`，覆盖共享对象下交替执行 INT8、BF16、FP8、非 HCU 输入，以及缓存复用、源替换和 Q/K 数值。共享缓存反例在隔离前失败，隔离后该文件 17 项通过；本轮三个相关文件共 40 项通过。

## 2026-11-20：PR81 P/D 启动期 HIP mask JIT 适配

PR81 review 修复在三节点 P/D 启动联调中继续验证。发现官方 DeepSeek-V4 `MaskKernel::run` 把 `num_token_non_padded` 的设备类型限定为 CPU/CUDA，HIP 标量会触发 TVM FFI `InternalError`。plugin 为该单个 JIT factory 指向已有 HIP-aware `hash_topk.cuh`，保持官方 `mask_topk_ids` 调用及 JIT overlay 默认关闭，不全局改写其他 JIT 编译。

本地 `py_compile` 与 `git diff --check` 通过。三节点首轮服务尚未健康：P/D 在触发该 HIP 错误后退出；定点修复已加入 plugin，需重启后继续验证 P/D `/ready` 与生成请求。未做数据集精度或性能验收。

历史的直接改缓存版本曾完成 GPQA no_think 150/198，旧版同条件重测为 147/198；这是历史组合证据，不算本次缓存隔离版本的全量精度验收。本次未重跑完整模型、GPU Graph、GPQA、GSM8K、性能或其他模型服务。

两仓 L0 通过（Adapter 保留 32 项原有警告）；Plugin 全量 CPU 检查与修改前干净 HEAD 对照均为 248 项、82 failures、6 errors、17 skips，失败及错误用例相同。既有来源快照与导入测试未全绿，不重写历史来源清单迎合测试。开发记录及导览随提交更新，导览生成和快照检查通过，浏览器视觉验收未执行。详细日志、备份与对照保存在仓库外的任务归档中。

## 2026-11-19：保持公司主线 KV 布局默认值

此前为了对齐 HY3 配方，将公共 `SGLANG_KV_LAYOUT_HCU_FA` 默认值改为 true；该默认值没有 HY3 模型门控，会改变其他模型未显式配置时的 KV 池和 Attention/传输选择。按本次要求，环境登记、KV 池、FA 读取和 Mooncake 四处恢复主线默认 false，并恢复原有默认关闭的源码说明。显式 0/false 与 1/true 保留原有覆盖行为，不新增模型自动开启逻辑，也不修改启动脚本、Attention 后端或其他 INT8 适配。

复用现有 `tests/runtime/flashattention_interface_cpu.py`，将未设置的预期改为关闭并覆盖字符串 true/false。本机源码隔离检查通过：执行现有池选择回归的未设置、0、false、1、true 五种情况，核对环境登记和 Mooncake 在 HCU/非 HCU 下的判断，并逐字节确认四处运行时文件等同于默认值修改前。L0（796 个 Python 文件、8 个 Skill）、导览生成/快照及差异空白检查通过。L0 首次受 Windows CSV 换行影响，按原工具重新生成相同内容后通过，没有修改处置记录。完整 runtime 测试因本机缺少 Torch/SGLang 未运行，服务器测试与模型/PD 验证按用户要求暂停；本轮未做导览浏览器视觉复核。实际检查结果保存在仓库外的 `kv_layout_restore_20261119/`。


## GLM5.2 SlimQuant native numerical policies (2026-11-19)

Purpose and scope: extend the existing GLM HCU numerical policies to SlimQuant W4A8. The router remains opt-in through `SGLANG_HCU_GLM_CT_BF16_ROUTER=1`; its non-hash and non-DeepSeek-V4 guards remain intact. NextN selects separate EH normalization for the same two SlimQuant names. FP32 router weights and other quantization families retain their existing paths.

The first comparable draft decode in the saved native0518/current captures has matching normalization and attention tensors but BF16 versus FP32 gate outputs. BF16-rounding the current gate reproduces native gate values on all eight ranks. The old eager snapshot also has masked expert IDs, so precision alone is not asserted to explain every eager difference.

CPU validation invokes the actual constructor, forward and EH predicate with real CPU tensors; expensive framework dependencies are isolated. Run `python3 tests/runtime/glm52_slimquant_cpu.py -v`. The before-fix snapshot fails the SlimQuant counterexamples; the patched snapshot passes scope, disabled-switch, dtype/value and effective-original fallback tests. The pinned PR combination has now passed single-request Graph model validation; see the combined result below.

Historical combined-stack evidence: TP8/EP8/CP8 INT4 EAGLE 3/1/4, 96 GiB gfx938 devices, Torch 2.13/Triton 3.7. Three simple dialogue texts match native0518; the fixed 19-token request has 104 output tokens, 44 verify rounds, 61 correct draft tokens and acceptance length 2.363636 in both deployments. Profiler-free decode median is 39.0293 versus 38.5198 token/s. These numbers include other optimizations and a separate IndexShare candidate; they are not standalone PR speedups. The pinned PR combination was revalidated below. Dataset evaluation is outside this PR scope.


## Fused local expert mapping (2026-11-19)

Purpose and scope: fuse global-to-local expert lookup and invalid-ID masking into one Triton launch for eligible contiguous GPU inputs. Preserve negative/out-of-range IDs as the -1 drop sentinel, remote drops, shared-expert mapping, output dtype and source tensors. CPU and unsupported layouts retain the existing Torch path; empty inputs avoid a zero-grid launch.

Run `python3 tests/runtime/expert_map_cpu.py -v` for CPU fallback and no-CUDA-context checks. Request the GPU lane explicitly with `HCU_PLUGIN_RUN_EXPERT_MAP_GPU=1 python3 tests/runtime/expert_map_gpu.py -v`; it checks int32/int64 combinations, strided fallback, empty inputs, and changed-input/mapping Graph replay. GPU absence in a requested lane is a failure, not a passing skip.

Historical evidence for the same mapping kernel: 25 numerical/layout/sentinel/Graph checks and four dispatcher tests passed. Graph microbenchmark improved from 21.77 to 2.27 microseconds, and the controlled diagnostic model configuration improved from 29.6209 to 30.7601 token/s (3.85%) with identical dialogue texts. This is a stage-specific result, not a promised gain for every model or a sum with other stages. The two packaged GPU test methods passed on the available gfx938 devices, and the pinned combined model passed the single-request validation below. Large traces and native libraries are external evidence, not repository contents.


## GLM first-draft IndexShare candidate (2026-11-19)

Purpose: reproduce the native0518 HCU GLM first-draft policy while preserving the core initializer's sharing and width fields. The hook recomputes the first draft TopK instead of seeding from draft extend. It applies to HCU glm_moe_dsa; non-HCU and other model families retain the effective baseline.

`SGLANG_SOURCE_ROOT=<pinned-python-tree> python3 tests/runtime/index_share_scope_cpu.py -v` executes the actual core initializer and width helpers, then checks 96 state combinations and unchanged return/width/sharing fields. This CPU contract is not model accuracy or a performance result.

The candidate previously passed simple dialogues as part of the combined deployment, but its independent performance benefit is unproven. Its quantization scope is broader than the validated INT4 model. It is included in the pinned TP8 combined validation below at the user-requested whole-combination scope; no independent model A/B or standalone speedup is claimed. Other quantization coverage remains unverified.

## GLM5.2 INT4 组合验证与提交范围

本分支合并 SlimQuant router/EH norm、专家 ID 映射融合、首次 draft TopK 策略和单实例配方。按使用者要求验证整套组合，不做各项模型 A/B；性能结论归属于整套组合，不把历史阶段收益相加。固定 adapter fd1b7f5、plugin b8ea993；本轮 GPU 组合验证已完成，结果见下。

提交验收范围由使用者确认为单请求对齐。单请求 decode 39.0214 对 0518 的 38.5064 token/s，三项对话和固定输入接受统计一致。性能结论仅限本轮单请求配置。

## 2026-11-19 静态 LPLB 产物校验

离线工具从专家负载记录生成静态布局，也可复用已有布局。权重同时写入
EP 规模，插件将其和实际专家并行规模核对。旧权重缺少该字段时沿用原
加载方式。生成的布局只接受 `.pt` 路径，以便 SGLang 正确识别格式。

离线发布先暂存布局、权重与摘要，按输出目录加锁同步发布。
替换中途报错时恢复已替换的旧文件，并清除已发布的新文件。
来源与许可见[来源记录](extraction-map.md#来源与许可声明)。

CPU 回归覆盖布局生成与复用、EP 规模相同与不匹配、旧权重兼容、
布局后缀检查、写入失败后的恢复及并发发布。运行时校验在 CPU
模拟 HIP 上下文中执行，当前未做设备推理或吞吐复测。

目标为 release/sglang_v0.5.22，基点 708a332b0b14372badaebdb79e53c3a061571421，仅移植已合入 main 的 #87（59b217a）。保留发布分支现有记录，重新生成导览。本次验收范围仍为单请求；既有 GPU 与性能证据来自原固定组合，不记为发布分支的新 GPU 复验。发布分支验收：15 项定向 CPU 测试通过；导览生成与一致性检查通过；L0 检查通过（665 个 Python 文件、8 项技能）。全量测试：回移分支 184 项，干净基线 180 项，两者均为 3 errors、13 skipped；逐项对照错误集合完全一致，无新增失败。三个共有错误涉及 HY4 compressed config/checkpoint 与 mrope_delta，未计为本次通过。未运行新的 GPU 服务或数据集评测，既有单请求性能及对话证据沿用 #87 的固定组合。

## 2026-11-19 host-f Qwen3.6-35B E4M3 KV Prefill

使用 DTK 26.10 插件镜像、SGLang v0.5.22、adapter release `bcec3e0`、TP4。Graph On / Off 均在第一次真实 Prefill 进入 FA3 的 varlen 分支时触发 `NameError: _current_max_seq_len_k`。release backport `708a332` 留下了一个没有生产者的变量引用。调用方省略 `max_seqlen_k` 时，继续沿用页表列数乘页尺寸的上界。显式长度照常透传，保留 BSHD / BHSD 和原有 vendor 分发。

真实 wrapper 的 CPU 探针替换 vendor 算子，覆盖 E4M3 KV 两种布局、显式和省略的最大长度。修复前复现相同 NameError，修复后检查传入 wheel 的参数。整模、性能和精度仍待 GPU 复验。


## 2026-11-19 Qwen3.6 Channel FP8 checkpoint 精度

在 host-f 用相同 Channel FP8 checkpoint、TP4、E4M3 KV、FA3、EAGLE 和 0.84 静态显存比例对照。DAS 参考全量 HumanEval 96.34%、GSM8K 96.66%。社区和插件组合的原配置为 71.34% 和 79.38%。

对同一批输入逐层采样。第 0 层输入一致，QKV/Z 投影误差较小，B/A 投影先出现异常。checkpoint 中 `in_proj_b.weight` 和 `in_proj_a.weight` 均为 BF16 且不带 FP8 scale。CLI 显式选 `w8a8_fp8` 后，社区 `W8A8Fp8Config.from_config` 丢失 compressed-tensors 的 `ignore`，以 `W8A8Fp8LinearMethod` 创建 B/A 权重并读取不存在的 scale。

插件在已有量化注册链保留 checkpoint 的 ignore 和 packed mapping，在真实 HCU 的 LinearBase 量化选择中复用社区匹配函数。Qwen 的 merged B/A 对应两个原始投影名，两者都被忽略时才落到 BF16。普通 FP8 线性、MoE、其他 checkpoint 和非 HCU 路径维持上游分发。新增 CPU 回归覆盖忽略项、保留 FP8、混合 shard 拒绝和非 HCU 回退。

固定五个 HumanEval prompt，四 rank 的 20 份 B/A 权重逐元素匹配 checkpoint，实际使用 BF16，FP32 参考输出的最大 NRMSE 低于 0.2%。真实服务修复前后及数据集报告见任务目录。社区 SGLang 与 adapter 无源码改动。


## 2026-11-19 Qwen3.6-35B-A3B 启动默认值

HCU 插件在 CLI 进程注册时为 `Qwen3.6-35B-A3B` 和 `Qwen3.6-35B-A3B-Channel-fp8` 补齐启动配方的环境变量。应用入口为 `hcu_sglang.register`，在导入读取开关的 Hook 模块前完成，各 spawn worker 继承父进程的环境。按 CLI 模型路径末级名称匹配，支持 `sglang serve` 和 `python -m sglang.launch_server`。程序化调用、其他模型和非 HCU 保持现有配置。

两种模型默认启用 `SGLANG_ENABLE_SPEC_V2`、`SGLANG_USE_FUSED_TOPK_SOFTMAX`、`SGLANG_USE_LIGHTOP`、`SGLANG_USE_CAUSAL_CONV1D`、`SGLANG_USE_AITER_LINEAR_ATTN` 和 `SGLANG_ROCM_USE_AITER_MOE`。Channel FP8 额外默认启用 `SGLANG_USE_MODELSCOPE`，使用该值时镜像需安装 ModelScope。每个变量可独立显式覆盖，包含设为 `0`。模型量化、KV 数据类型、Graph 和并行参数仍由启动命令指定。

回归测试覆盖标准 CLI、位置参数、兼容启动入口、显式禁用、其他模型与非 HCU。与 W8A8 FP8 checkpoint 排除项测试合计 11 项通过。完整 EvalScope 在本次默认值变更前运行，当前实机复核关注零 `export` 启动与子进程继承。
host-f gfx938 两组 TP4 在移除配方环境变量后，均完成 eager Prefill / Full Decode 启动和确定性短答，结束原因为 `stop`。两组的六个进程均继承各自配方，只有 Channel FP8 注入 ModelScope 默认值。
## 2026-11-19 GLM-5.3 Channel FP8 基础运行时
以官方 SGLang v0.5.22 为宿主。移入 fork 的 Channel FP8 量化、MoE、MLA、
KV/index cache 和模型 Hook，并加入显式的 prefill、decode 候选开关。部署所需
算子入口、模型条件和供应商扩展来源见[配置管理](configuration.md)。
上游的模型注册及 P/D 调度入口保留，沿用 Scheduler 注册时安装的兼容方法。
## 2026-11-20 gfx938 Qwen attention 门控与 FP8 量化融合

设置 `SGLANG_HCU_QWEN_ATTN_SIGMOID_FP8_FUSION=1` 后，Qwen3.5/3.6 在 gfx938 上可把 attention 输出的 sigmoid 门控和逐 token E4M3FN 量化合成一次 launch。默认关闭。融合仅用于非空 BF16 输入、匹配的 attention/gate 布局和 rank 本地输入的 compressed-tensors 动态 token / 通道权重 FP8 `o_proj`。复用原有 FP8 GEMM 和 TP 归约。序列并行、torch.compile、原生 FP8 tuple 分发及其他不满足条件的路径沿用已有实现。

优先使用 LightOP 的 `fuse_sigmoid_mul_fp8_quant` 导出。旧版 LightOP 未提供该导出时使用插件内同一 Triton 实现，算子来源见 [LightOP PR #185](https://github.com/HYGON-AI/lightop/pull/185)。融合保留门控相乘后的 BF16 舍入，再计算 FP32 scale 及 E4M3FN 输出。

`python3 tests/runtime/qwen_attention_fp8.py -v` 的六项接入单测通过，覆盖开关注册、硬件/量化准入、算子选择、回退及真实 RowParallelLinear 对 FP8 输入和 TP2 归约的调用契约。单测使用 CPU 和模拟的 GPU 分发。

在 gfx938 上复用 Qwen3.6-27B Channel FP8 服务的实际量化和 GEMM 入口，用 3072 列 BF16 attention 输出和分头步长的 gate 测试 11 种 token 数。eager 和 Graph replay 各比较 5,621,760 个 E4M3FN 编码、1,830 个 FP32 scale 和 9,369,600 个 GEMM BF16 输出，均逐位一致。服务使用插件内置 Triton 算子，两个 TP rank 在 EXTEND、DECODE、TARGET_VERIFY 和 DRAFT_EXTEND_V2 都记录到命中。

HumanEval 使用 SGLang 0.5.22、DTK 26.10、TP2/PP1、FA3、EAGLE 3/1/4、FP8 E4M3 KV、Graph 和 EvalScope 1.15.0，关闭 thinking，temperature 0，seed 42，最多 4,096 个生成 token。基线插件为 `c47683ec37984d382b960aa900bdedbf9cbfe059`。并发 8 时，关闭融合的两轮完整 Pass@1 分别为 120/164 和 118/164，94/164 道题的生成文本相同。开启融合为 118/164，与两轮基线分别有 97/164 道题的生成文本相同。

并发 1 时，两组都先清空 radix cache，使用同一对 gfx938 设备。两组 Pass@1 均为 114/164（69.51%），164 道题的生成文本和通过判定全部一致，评测无执行错误。清理本次启动的服务后确认两张卡已释放。

`SGLANG_USE_LIGHTOP_CHANNEL_FP8=1 python3 tests/runtime/compressed_fp8.py -v` 的 14 项现有量化回归通过。导览已重新生成，并在桌面和窄屏浏览器中检查新增目录锚点和导航。

## 2026-11-19 Qwen GDN 输出投影的动态 INT8 融合

`SGLANG_HCU_QWEN_GDN_RMS_INT8_FUSION=1` 启用 Qwen GDN recurrence 后、`out_proj`
前的 gated RMSNorm 和逐 token 对称 INT8 量化。开关默认关闭，仅在 HCU 注册。
适用输入为 BF16、128 维 value head，输出投影采用 compressed-tensors 动态对称
W8A8 且输入已按 TP 切分。投影直接消费 INT8 激活与 FP32 scale，沿用现有 GEMM
与 TP reduction。Sequence parallel、编译及其他不满足融合条件的路径使用原有实现。

优先使用 LightOp 的 `gated_rms_norm_per_token_int8_quant`。当前依赖版本缺少该 API
时，通过 plugin 内对应的 Triton kernel 兼容。此项和输入层的
`SGLANG_HCU_QWEN_RMS_INT8_FUSION` 独立。

host-e 使用 Qwen3.8-27B Channel INT8、TP2、MTP NEXTN 3/1/4 和完整 decode Graph
（BS1）。两组使用 EvalScope 1.15.0、greedy、seed 42、关闭 thinking，单题上限
4096 个输出 token。基线在 HCU 0/1，融合组在 HCU 6/7，均沿用现有 LightOp wheel。
两 rank 在 prefill 和 target-verify Graph 捕获期均记录到融合分发。

| 数据集 | 关闭融合 | 开启融合 |
| --- | ---: | ---: |
| HumanEval pass@1 | 160/164（97.56%） | 161/164（98.17%） |
| MATH-500 accuracy | 470/500（94.00%） | 470/500（94.00%） |

HumanEval 有 1 题仅基线通过、2 题仅融合通过。MATH-500 两组各有 10 题仅本组正确，
分别有 30 题和 26 题达到输出 token 上限。精度结果覆盖本轮配置和评分口径。

将此变更同步到 0.5.22 发布分支后，以同一 SGLang 版本和模型参数启动融合副本。
健康检查、真实接口生成和两 rank 的融合分发通过。64 token 请求执行 16 轮 MTP
verify。新版 GDN 三项单测、原有 RMSNorm INT8 三项单测和 L0 检查通过。



## 2026-11-17：W4A8 MoE 激活与 INT8 量化融合（默认关闭）

用途：吸收 vLLM `act_and_mul_quant_kernel_opt1_new` 在 SGLang 侧对应的融合。
现有 `fused_experts_impl_w4a8_triton` 把 SiLU(gate)*up 与
`per_token_quant_int8` 分成两步，中间写出并读回一份 BF16 激活张量；lightop 的
`fuse_silu_mul_per_token_quant` 在同一次遍历内完成，省掉该次往返。

接入方式：`SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT=1` 时走融合，默认 0 保持原两步。
融合分支只覆盖 `activation == "silu"`；gelu 与 lightop 缺少该算子时都回到原路径，
不改变任何权重布局、路由或 GEMM 调用。

验证（容器 `<pd-container>`、DTK2604、单卡 HCU4）：
- 逐位等价：tokens 128/1024/4096/16384 × topk 1/10，量化输出 `q` 与 `scale`
  全部 `torch.equal` 相同；再以输入乘 1e-3/1.0/300 做极值压力，仍逐位相同。
  MoE 下游第二 GEMM 消费的就是这两个张量，因此该融合不改变模型数值。
- 组件耗时（token_count=4096、topk=10、n1=2560）：两步 0.908ms，融合 0.430ms，
  2.11×；token_count=256 时 0.143→0.038ms（3.78×）。
- 5 项 CPU 开关测试通过；L0 与导览快照通过。

未验证：未做完整模型精度评测，也未在 TP>1 服务下测 SLA，故默认关闭。
端到端 token 对比未能作为证据：4 卡 DP 服务在 temperature 0 下同一版本连续两次
输出即不同（见本轮 `results/output-*.json`），该环境不可贪心复现，token 哈希
不能用于接受或拒绝内核替换；本轮以算子级逐位等价代替。

## 2026-11-18：把可选激活量化融合接入 AITER W4A8 prefill

用途：实际 PD 配置使用 `SGLANG_W4A8_TPMOE_BACKEND=aiter`，前一条记录的
融合只接在 Triton 分支，单独打开开关不会加速该配置。直接复用 LightOP 融合
在本次宽度 640 的大矩阵上反而慢约 4%，因此新增对应形状的 Triton 融合。

接入方式：沿用 `SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT=1`，默认仍为 0。
私有 AITER 调用链保留权重布局、排序、专家映射、第一 GEMM 和第二 GEMM，
只替换激活生产者及第二 GEMM 的 INT8 codes/scale 输入。限定 BF16 SiLU、
中间宽度 640、W4A8、无 block quant、无外部第二激活 scale，并且原量化会
选择 Triton 的 chunk。HIP 量化的小矩阵保留原路径，其 scale 算法不同。
小 batch 和编译路径使用原始入口。关闭开关完整回到原路径，源码不兼容时报错。

新 kernel 按每 CTA 8 行、4 warp 分组，融合 SiLU、up 乘法、absmax、量化。
使用与 vendor 相同的 exp2/rcp 指令和两处 BF16 舍入，再执行原 Triton 量化
公式。减少 BF16 中间激活写回和重读。运行时 M 参数避免逐 batch 长度重新 JIT。

私有入口绕过 AITER 已注册原始 orchestration 的 torch op，不修改 vendor
模块、torch op 注册或安装文件。现有 MoE apply 的 Dynamo 禁用边界保持有效。
入口在第一次非小 batch 调用时构建，确保捕获已初始化的专家排序和配置修补；
随后缓存。vendor torch_guard 包装层沿单一闭包链定位，叶函数和四个调用函数
校验 AST SHA256。本次仅核对 gfx936；其它硬件和 vendor 升级需要重新验证。

验证：6 项 CPU 执行测试覆盖生产者/第二 GEMM 消费者、短尾不复用旧 codes、
其它激活和量化回退、HIP/Triton 分界、延迟初始化、原入口不被修改。单卡完整
W4A8 MoE 对比包含 M=4/128/1024/4096/16384 及浮点、显式 INT8 两种输入，
10 组输出逐位一致，4096/16384 确认命中融合并把 codes/scale 送入第二 GEMM。
40960/40963/327680 行的零值及幅值 1e-3/1/8/300 共 15 组压力比较中，
codes/scale 全部逐位一致。宽度 640、356000 行组件耗时 2.273→1.466ms，
约 1.55×；40960 行 0.281→0.176ms，约 1.60×。

设备性能证据来自两节点 BW1300、TP8/CP8/EP8、并发 8 的隔离试验。
匹配输入和缓存后，8 rank 的稳态 1/5/2 对齐，等待量化完成使 bs=5
routed FP8 从 380.0 降到 76.6 微秒，数据 dispatch 与共享 GEMM 的
重叠从 2.7 增到 66.5 毫秒。关闭 profiler 的 ABBA 中，稳态整波中位数
从 4.643 降到 4.605 秒。此前的同输入原生对照为 4.306 秒，整体仍
慢约 7.0%。证据见隔离试验 `quant-event-ab-20261119-1643/RUN.md`。
本次正式实现的检查范围为 CI lint、源码语法与文档导览。设备结果属于
隔离试验，正式提交的 GPU 复采、真实请求端到端精度和 graph replay
仍待验证。

## GLM-5.3 FP8 DCP Graph KV 占位写入

HCU DSA FP8 KV 池把 Graph 的占位槽放在最后一个可分配页之后。
普通 decode 每请求预留一行，EAGLE 根据 draft 分支数和 verify/extend
所需的最大 draft token 数确定行数。启用 prefill Graph 时同时考虑其
最大 token bucket。取各阶段最大值并向上按页对齐。DCP=1、仅 eager
和已转换为本地槽号的池沿用原分配路径。

在个人 fork 的 `6d8ad63` 基线上，本地复现了小 batch 写到最后一个
可分配页以及普通 decode batch 128 触发容量断言。修复后用 CPU 桩
执行池分配和槽号转换，覆盖普通 decode、EAGLE、prefill bucket、
eager 和 DCP=1。HCU 上的服务、换输入 Graph replay、调用对齐、
性能和端到端精度待验证。

DCP4 验收配方使用 FP8 KV、64 token 页、`ag_rs` 和双阶段 `flashmla_kv`。
EAGLE 需要 PP1、attnCP1、DP attention，attention TP 与 DCP 均为 4
且组内 rank 一致。DCP 运行时关闭 prefill CP、fused DSA top-k、
HiSparse、HiCache 和 symmetric memory。首次实机复验应核对同步上游后
首次 draft 的 TopK 接线，再对照原生采集调用和换输入 Graph replay。

DCP4 的 EAGLE 启动校验读取实际生效的 DP attention 状态。用
`--attn-dp-size 2` 启动时，旧的 `enable_dp_attention` 参数仍可能为
False，导致已启用 DP attention 的配方被拒绝。在 `85c1b05` 基线上
应用此补丁后，两节点 DCP4 服务完成 target verify、draft decode 和
draft extend 的 full Graph 捕获，三条真实对话均返回预期答案。
该结果覆盖启动和小样本对话。

## GLM-5.3 Channel FP8 HiSparse IFB

GLM-5.3 Channel FP8 在 PP1、DCP1 的单服务模式下复用 prefill staging。
Prefill 写入 packed FP8 KV，host pool 备份完成后进入 HiSparse decode。
Prefill 和 decode 均使用 FlashMLA KV。Mooncake 或 fake 的传输校验在
PD decode 路径生效。非融合 DSA TopK 沿用 HCU 原生 TopK 的索引顺序。

实机冒烟使用个人 fork `85c1b05` 上的补丁 `11f11e1`。两节点共八张
gfx938，attention DP8 / EP8，EAGLE 5/1/6，full decode Graph。
三条真实对话均返回预期答案。本次上游移植执行 lint 和结构检查。

## 2026-11-20 GLM-5.3 LayerSplit 的 Index-K 容量预算

从 [sglang-das #67](https://github.com/maxiaobetter/sglang-das/pull/67) 迁入
`PP1`、`DCP1`、Prefill CP LayerSplit 与单层 EAGLE 的预算修正。插件在
宿主完成池配置器初始化后，按每个 CP rank 的实际 target/draft 层和
Index-K 层计费，再取最大值。Main-KV scratch 共用一份，两个 Index-K
scratch 以及各自的 INT8 workspace 按分配情况计入预算。

官方 v0.5.22 的 LayerSplit 查询仅用于 target。使用共享池的 GLM-5.3 draft
沿用 target 池的 CP rank 和规模，将单层 draft 的 owner 移到最后一个 CP rank。
本轮验证范围为本地 lint、语法及结构检查。节点上的实际容量与显存占用待验证。

## 2026-11-20 GLM-5.3 HiCache L2 的 Index-K 层号映射

参考 [sglang-das #34](https://github.com/maxiaobetter/sglang-das/pull/34)，
GLM-5.3 的 L2 Index-K host pool 沿用官方 v0.5.22 的调度和搬运。声明按
PP stage 内的模型层号筛选传输层，读写时将层号映射到实际的紧凑设备
buffer。host 仍只保存本 CP rank 持有的活动层，packed draft 使用宿主
分配的尾部位置。没有 Index-K 的 shard 跳过内存注册和搬运。FP8/INT8
沿用现有 packed 字节，BF16 使用同一存储的字节视图。

PD Decode 已有普通 Radix 前缀匹配、加锁、页对齐和后缀传输。结合 HiCache
命中时，命中部分的 Index-K 由缓存保留或从 host 恢复。
本轮只执行本地 lint、语法和结构检查，L2 搬运与 Decode 命中待实机核对。

## 2026-11-20 GLM-5.3 PD Decode Radix 与 MTP

参考 [框架 #39](https://github.com/maxiaobetter/sglang-das/pull/39)，GLM-5.3
在 `DCP1`、EAGLE/NextN `topk=1`、真实 PD 传输及关闭 HiSparse 时允许
Decode Radix。启动时只替换 v0.5.22 的对应 speculative guard，其他校验由
宿主管理。已命中的 Main KV 和 Index-K 继续按现有的前缀保留和后缀传输逻辑处理。

预分配记录已提交的 prompt 长度。首个 Decode 结果同步后，由宿主按对齐的
prompt key 入树，同时迁移前缀锁并回收重复页。请求结束仅释放自己仍持有的页。
同前缀并发请求沿用在飞 prompt 的等待判定。设备调用对齐、Graph 换输入重放和
端到端精度待验证。

GLM-5.3 的 PD Decode 在 overlap 模式下可能先提交下一轮 forward，再处理上一轮结果。
仅当待处理批次有待入树的 prompt 且下一轮已经提交时，等待 forward stream 完成，
再迁移前缀锁、重绑页表和释放重复页。这样 Mooncake 可接收后续请求的 KV，
且它获得的页不会再被前一轮 forward 读取。

GLM-5.3 的 PP1 Prefill CP LayerSplit 单层 MTP 配方中，draft Main-KV 的 L2 备份和
回载只在该层 owner 上执行。设备索引仍是 target 模型层数之后的 packed draft 索引，
host 索引使用本 rank 的 target host 层数之后的槽位。Index-K 沿用已有的 owner 过滤。
本轮只做本地 lint、语法和结构检查，HCU 上的搬运、重叠调度及端到端精度待验证。

发布分支冒烟发现 v0.5.22 同时传入 AFTER hook 的位置返回值和宿主 `result=` 参数。
Decode hook 将处理后的输出作为仅限位置参数接收，避免与宿主关键字冲突。

本次发布镜像的 DeepGEMM pair32 要求 masked FP8 GEMM 的 A scale 连续，且每 token 一个 scale。
回移主线 #46 的 DeepEP legacy FP8 low-latency per-token 参数和 gate/up、down 两处连续化。
## 2026-11-20 gfx938 Qwen attention 门控与 FP8 量化融合

已有隔离环境记录覆盖 CP8 的 12K/MTP 调用对照和普通 eager decode。
本分支只做本地结构与 lint 检查。DCP4、HiSparse 和完整 Graph 组合需要按
实际部署配方另行复验；历史候选结果按原环境记录。

## 2026-11-18 GLM-5.3 FP8 absorb BMM 分发对齐

复用原生镜像 `sglang 0.5.18+glm.cc4dceb` 中的 `glm_absorb_bmm.py`，
源码 SHA-256 为 `c51c3854924bc5502c1ec33159a1ae6f2cac8c85e1189db0dcc81af3d53b17e0`。
GLM-5.3 MLA 的 prepare 和 core 将当前批次传给 Q/V BMM 分发。
分发用 `effective_forward_mode` 识别 MLP-sync 前的阶段，在原生阶段和
布局条件满足时优先尝试 Triton，再使用既有的 skinny 和 `torch.bmm` 回退。
确定性推理、batch-invariant 和编译门控沿用原生条件。

在两节点 EP8 上用 Handoff R 的 A/B 张量对拍。Draft extend 和 target verify
的 Q/V 各 16 份与原生 Triton 输出逐位一致。普通 decode 的 32 份 Q/V
保留 skinny 路径并逐位一致。8 个 rank 的算子级 HIP Graph 同址换入另一组
输入后，64 份 draft extend 和 target verify 的 Q/V 输出也与原生参考逐位一致。
证据见 Handoff R 的 `device-replay/absorb-bmm-q-replay/bmm-summary.json`。

## 2026-11-19 DeepEP 清理接口兼容

插件在加载时检查安装包的清理函数签名。镜像 DeepEP `g4afb59` 的清理
实现内部使用 K=8，插件沿用原生 SGLang 的三参调用。接受 `num_topk`
关键字的接口接收实际 `state.num_topk`。Normal → low-latency 在清理
成功后切换分发模式。

两节点使用真实 GLM-5.3 Channel FP8 请求的实参完成 EP8 同输入复验。
八 rank 的 384 条 low-latency 路由、FP8 payload、FP32 scale 和 BF16
combine 输出逐位一致，前后通信和清理 kernel 的符号、次数与首发尺寸
一致。真实 eager IFB 两侧均为 8/8，完整输出 token、结束原因和 MTP
接受统计逐请求相同，两侧八个 rank 都命中 low-latency decode。
证据见 `device-replay/short-ab-20261119/RUN.md`。

归档的 fake 性能使用固定 low-latency 和 full Graph。启用 DeepEP auto 时，
Graph replay 恢复捕获的分发模式，若此前是 normal，会先清理 buffer。
该切换场景的同址换输入回放尚未验证。

## 2026-11-19 GLM-5.3 FP8 稳态 prefill 优化

`SGLANG_GLM_OPT_PREFILL=1` 在既有模型和输入门控下启用 GLM-5.3 Channel
FP8 的 packed KV、physical KV compact、Add RMS align16、K1 indirect
和 EP K8 gather。两项 prefill 开关默认关闭。packed KV 的 CP all-gather 使用每行 656 字节的
uint8 布局，逻辑长度等于物理长度时直接使用有效行。K8 和 Add RMS
优先使用已有的显式扩展路径，随后尝试镜像中带对应参数的 LightOp 接口。
K1 从 plugin 自带的 WASP 头文件和绑定编译。设置
`SGLANG_HCU_GLM53_FP8_K1_AUTO_BUILD=1` 后，符合条件的 GLM-5.3
Channel FP8 prefill worker 在启动时编译或加载节点缓存。各 rank
通过文件锁和原子发布共享产物。K1 仍按模型结构、量化方式和张量布局选择，
加载扩展时检查 ABI 和导出入口。配置见 [K1 indirect-A](configuration.md#8-glm-53-fp8-prefill-的-k1-indirect-a-候选)。
本地用替代编译进程核对八进程并发只生成一份产物、热启动复用、
Python 或 DTK 变化后重新构建，以及编译失败后可重试。HCU 上的实际
编译、服务启动和 K1 命中待验证。
HCU dcp=1 在 FlashMLA KV 分发前使用匹配 page table 的有效 top-k 行，
保留隔离试验带入的 padding 行裁剪逻辑。

`SGLANG_GLM_PREFILL_SHARED_OVERLAP=1` 单独启用受支持的 eager、normal
DeepEP 路径。共享专家旁流在 `dispatch_a` 提交 routed FP8 量化后记录
并等待事件，与 `dispatch_b` 中的通信并行。routed 结果与共享结果相加前
等待共享旁流完成。每次 forward 退出时清理 dispatcher hook。

设备性能证据来自两节点 BW1300、TP8/CP8/EP8、并发 8 的隔离试验。
匹配输入和缓存后，8 rank 的稳态 1/5/2 对齐，等待量化完成使 bs=5
routed FP8 从 380.0 降到 76.6 微秒，数据 dispatch 与共享 GEMM 的
重叠从 2.7 增到 66.5 毫秒。关闭 profiler 的 ABBA 中，稳态整波中位数
从 4.643 降到 4.605 秒。此前的同输入原生对照为 4.306 秒，整体仍
慢约 7.0%。证据见隔离试验 `quant-event-ab-20261119-1643/RUN.md`。
本次正式实现的检查范围为 CI lint、源码语法与文档导览。设备结果属于
隔离试验，正式提交的 GPU 复采、真实请求端到端精度和 graph replay
仍待验证。

## 2026-11-20 minimax-M3.1（m31）整线过闸进 main

分叉背景：m31 底座文件 main 从未有过，release/proj→main 增量挑选组
（#60/#70/#71/#82/#83/#84/#85）整线落不位；owner 拍板过闸——一次性把
m31 整线（底座+增量最终态）搬入 main，之后日常增量恢复。

提交范围（chore/gate-minimax-m31，段间可独立 revert）：
①底座：proj/minimax-m3.1 的 m31 族新文件整线落位（首版 39 文件
+8866 行；models/attention/moe/kernels/jit csrc/quantization/tests）；
不携带 proj 线漂移（h3 multimodal 删改、__init__/environ/server_args
旧快照、0.5.23 bump、CI 删除）。
②接线：pyproject 独立 entry point `hcu_minimax_m31`；
deepep_fp8.around_ep_init 与 slimquant 权重后处理各加
HCU_PLUGIN_MINIMAX_M31_DEEPEP opt-in gate（union 只加不改）。
③契约：expected_hook_targets 并入 m31 条目（去重回排）。
④快照刷新（review 拍板「以 proj tip 为准」）：proj 线推进 6 笔
（#99 合并 + EPLB live 权重/per-step 记录 + shared-expert overlap
prefill/decode + HiSparse PD decode 对齐 + SwiGLU/INT8 CP-prefill
融合）后整族重对齐 ba402d9——14 改 + 5 新（eplb/minimax_m31、
moe/minimax_m31_prefill_overlap、models/_minimax_rocm_pinned_kv、
tests eplb/hisparse_mapping）；共享接线 deepep_current 增
register_deepep_normal_combine_hook（EPLB 用，proj hunk 原样）。
⑤bot review P3：swiglu_m31_int8 的 lightop 探测改降级不抛
（find_spec 对 dotted name 会 import 父包；env 关短路语义不变）。
契约并入 proj tip 新增 7 条 m31 族 target（m3_vl 随多模态范围排除）。

kernel 半边说明：#85 的 pack_unit_scale_fp8_kv 实体已在 adapter-das
#146（adapter main），plugin 侧只带调用接线，无重复实体。
adapter 依赖核对：仅该符号（adapter main 已有）；sgl_kernel 头文件来自
上游 sglang jit include，与既有 overlay 同惯例。

## 2026-11-20 PR81 review runtime follow-up

八卡 2P1D 模型 smoke 已通过 8 项 math/vision/sequence 与 4 项约 9k token
新前缀检查。P 为 TP2/attention-DP2/EP2，D 为 TP4/attention-DP4/EP4，
MTP 正常。250k/1250、实测缓存 85.76%、C5/N20 的一轮未开启 profiler 测试，
配合提前转发 D 首字的实验 router，TTFT P90=9.588s、TPOT P90=19.342ms；
C6/C8 未通过 10s TTFT。该结果不单独归因于融合，也不代表容量已稳定。
服务 trace 的实际 kernel 命中和最终扩样待验证。默认关闭。

## 2026-11-18：DP2 prefill 的 native MoE 排序

启用 `SGLANG_MOE_C_NATIVE_SORT=1` 时，把已有 129 专家（本地128加 drop
sentinel）特化扩展到 257 专家（本地256加 drop sentinel），用于 W4A8 P 端
DP2/EP2。沿用 topk10、INT32 contiguous、块16/32/64/128 等限制；其它形状
继续走原逻辑。没有修改 native ABI、expert map、排序转换或 GEMM。

gfx936 独立 GPU 验证覆盖 M=1/4/17/129/1025/35600 和四种块大小，共24组；
检查每条本地和重复远端路由完整保留、专家映射正确、整个尾部为 padding。
M=4/129/1025/4096/16384 的真实 AITER W4A8 MoE 下游输出逐位一致。
global_num_experts 显式设为257，与服务一致；省略这个参数的早期脚本结果
不作为正确性证据。35600 token 的四阶段 Triton 排序约1.46–2.12ms，
native 路径约0.28ms。此处是排序组件收益，模型合批精度和最终 SLA 仍待验证。

## 2026-11-18：长 K 的 QSA MQA query tile

可选 key-parallel QSA MQA 路径仍使用 TileLang。K长度至少32768、当前 query
块至少128行时，query tile 从32调整为16，key tile 仍64；其它形状仍32。
workspace、key span、mask、原始 logits 和 top-k 消费者保持相同，未改变
压缩比、top-k预算或 sparse attention 的 FP8 reader。

gfx936 对2144×62500的六种 tile 比较，logits全部逐位一致。32×64原配置
的 MQA+mask+top-k 约5.049ms，16×64约4.297ms。完整35600×62500的分块
调用链含选中分数收集，从89.222ms降到76.216ms，约14.6%。127/128/129行
及变动row start、2144/2147尾块、完整35600行的6组选择分数多重集逐位一致。
相等分数的合法 top-k tie 次序不要求固定。模型 smoke、服务 trace 和 SLA
仍需在该提交上复测，组件收益不直接等同于端到端收益。
真实 `prefill` 入口的7项GPU测试通过，包括长K的145行尾块、127行回退、
不同row start/end的有限区间和FP32数学参考对比；CPU tuning测试7项通过。

## 2026-11-18：新 SLA 的模型与 trace 验证

本条补充上述融合、E257排序和BQ16的实际服务证据。运行时代码为`c1d6477`，
基于plugin upstream `release/sglang_v0.5.22@6dd3943`；官方SGLang为
`release/v0.5.22@baa9befa381511cd4d56f83980951e5a45fffc6d`，adapter为
`bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c`。后续文档提交不改变已测kernel。
环境为gfx936、DTK2604、Torch2.11.0，八卡2P1D：每P为TP2/attention-DP2/EP2，
D为TP4/attention-DP4/EP4，保留EAGLE3/MTP、BF16计算和FP8 E5M2 KV。

实际融合路径是AITER/moe_c，而不是只打开旧Triton分支开关。最新四rank P trace
实际出现1152次`silu_mul_int8`，同时确认BQ16 grid和E257 native排序。
同一组10条250000/1250请求、cache214400，prompt SHA256多重集相同。
有新query的10次forward平均GPU span从5456.10降到4944.89ms，约减少9.37%。
MQA为622.84→468.62ms；activation加quant/conversion为339.76→233.18ms；
routing/combine为474.72→311.27ms。top-k与paged FP8 reader基本不变。
这是多项优化及参数组合的对照；组件归因仍以独立逐位检查和microbenchmark为准。

有效forward内所有stream同时空闲占0.66%，没有发现足以解释数秒差距的计算空泡。
中间17.75秒空档没有P请求待处理，是闭环客户端等待D输出。EP-only轮次通信驻留
包含等对端计算的时间，不能按整张trace的通信比例判断链路带宽已饱和。
最新trace尚未包含后续实验router的SSE终止防护和endpoint-age策略；GPU代码相同。

最终无profiler、无特殊header的验收配合实验router early转发、成功终止事件防护
与endpoint-age派发；P实际chunk49152、max-prefill-requests=1、pairing500ms、
mem-fraction=.70、PLE inplace和allocator max_split_size_mb:256：

| 输入/输出 | cache | 并发/正式N | TTFT P90 | TPOT P90 / max |
|---|---:|---:|---:|---:|
| 250000/1250 | 85.76% | 5/20 | 9.457s | 20.263 / 22.307ms |
| 250000/1250 | 85.1968% | 5/20 | 7.302s | 20.401 / 28.247ms |
| 60000/6000 | 85.3333% | 28/28 | 9.045s | 25.594 / 26.584ms |

这些点满足TTFT P90<10s及每条平均TPOT<40ms；250k C6/N12为10.977s，未通过。
60k C30的TTFT P90=9.781s、TPOT P90=26.788ms，按benchmark P90口径通过，
但一条MTP接受率11.27%的请求TPOT=52.425ms，故严格逐条口径失败。
250k两轮N20的MTP平均接受长度分别3.243/3.165、接受率74.76%/72.17%；
60k C28为3.552/85.08%。正式请求精确输入输出、全部成功、retractions=0。
cache按实际native meta核对，不声称恰好85.00%。60k无case warmup，250k一轮。

标准8项math/vision/sequence、8条约9k并发新前缀、4条约135k冷输入检查通过。
额外约250k重复背景冷输入首次随机Case为3/4，一条算术题重复输出“蓝色”。
随后固定8个payload，在优化版与最新upstream各8/8通过，SHA、长度一致且0缓存。
首次随机payload未保存，固定任务并非精确复现，未宣称该异常已解决；上述smoke
与算子逐位一致不替代完整长上下文数据集精度验收。

附加配置：BQ8或CTA128线程的logits虽逐位一致，但均更慢，未采纳。
缩小P池到300032 KV token、Mamba CLI24（每rank12槽），空闲显存增加约2.64GB，
使73728 chunk通过冷预热和20项smoke。C6出现一次两请求71200新token合批，
对应native span约10.71s（包含潜在GPU排队）；C6/N12 TTFT P90=11.935s，
仍未通过，故恢复49152配置。未用降低SSM精度、减少top-k预算或关闭MTP提速。

定向GPU检查通过；宿主完整CPU suite为160项、1 failure/2 errors/13 skipped，
upstream独立对照149项存在相同问题：无Torch的两个导入错误、CLI stub缺少
`field_names`。全量suite未标为通过。L0及导览生成/快照检查通过；无浏览器
渲染环境，未验证导览交互/窄屏。没有硬件计数器，不报告峰值带宽/算力利用率。
这些运行时改动仅暂存本地分支，未push；官方SGLang与adapter没有新增代码改动。

## 2026-11-20：W4A8 prefill 优化同步最新 0.5.22

用途：将已测的融合、DP2 排序与 QSA query tile 优化整理为基于最新 upstream
`release/sglang_v0.5.22@c47683ec37984d382b960aa900bdedbf9cbfe059` 的本地评审分支
`feat/qwen38-prefill-opt-v0522-sync-20261120`，尚未 push。
来源为 `499dfe7bb0dfb2a8aac1eff7a0b8b0d8b0b4a613` 的六条本地提交；采用 squash
整理为一个 Conventional Commit，不修改原分支或运行服务使用的工作区。

实际冲突仅为本文末尾的追加记录和生成页 `architecture.html`。保留上游文档全部
记录，再追加原优化记录，并用 `tools/build_guide.py` 重建生成页。
运行时代码无文本冲突。`slimquant_w4a8_marlin.py` 同时包含上游 HY4 CT 权重处理
及类拆分修复与本地优化；本地补丁的 stable patch-id 与来源一致。按 AST 复核，
AITER 类的上游 `process_weights_after_loading` 与本地 `apply` 分别完整保留。
其余三个运行时模块与来源逐字节相同，没有退回上游已有修复。

开关与原适用范围不变：`SGLANG_W4A8_TPMOE_FUSED_ACT_QUANT=1` 显式启用融合，
默认仍为 0；AITER 支持 BF16、宽度 640 的既定 Triton 量化条件，小 batch、
编译模式及其它激活/scale 契约保留原入口。native route sort 沿用既有开关，
扩展至 E257；key-split QSA 仅在长 K/足够 query 行数下选 BQ16。

本次验证：L0（673 Python、8 Skill）、生成页快照检查通过；6 项 AITER
生产者/消费者回退测试与 5 项融合开关/接线测试全部通过。
在容器 Python 3.10、官方 SGLang `baa9befa381511cd4d56f83980951e5a45fffc6d`
源码及隐藏 GPU 的同一环境执行全量 CPU discovery：候选 195 项、upstream 对照
184 项，均为 3 errors / 13 skipped，三个错误测试与终端原因完全一致：HY4
配置 setUpClass、HY4 权重转换和 mrope 导入访问 GPU 属性，报
`No CUDA GPUs are available`。不将这些环境受限项或跳过项记为通过。
命令为仓库根目录的 `python3 -m unittest discover -s tests -v`，设置
`HCU_ADAPTER_HOST=none`、`PYTHONPATH=$OFFICIAL/python` 及空的 HIP/CUDA 可见设备。
没有为消除错误改变测试、放宽断言或改用在用 GPU。

adapter 当前分支与最新 upstream `release/sglang_v0.5.22` 均为
`bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c`，无本地差异，无配套 adapter PR。
本文前面的 GPU/Graph/模型/性能数字均为旧证据，不外推至本次新 upstream 组合；
本次没有重启服务、重跑 GPU kernel、完整模型、SLA 或浏览器渲染。导览模板与交互
未修改，仅重建文档快照，快照检查不代替视觉验收。

## 2026-11-21 MiniMax W4A8 两节点 CP8EP8 Prefill 试验

支持 gfx938、zigzag、FlashMLA native sparse prefill 和 normal DeepEP 的 W4A8 HIPC 组合。原实验提交为 `be3d099c` 和 `bfabf2b`，本次从上游 `ba402d9` 整理为一个可评审提交。

- `SGLANG_MINIMAX_CP_PACK_PREFILL_SEGMENTS=1` 把左右两段作为同一次 FlashMLA 的独立虚拟序列。复用 zigzag combined 元数据并按段保留因果范围。仅在已有 native CP KV 路径可用、形状为 64 个 Q head 和 4 个 Index head、head dim 128、Top16 且捕获关闭时考虑合批。空分段或估算 score scratch 超过 256 MiB 时沿用原两段。默认关闭。
- `SGLANG_MINIMAX_PREFILL_SHARED_OVERLAP_METHOD=early` 把共享专家 Down 移到已有的 gate/up 侧流窗口。只在异步 normal DeepEP、W4A8 HIPC、本地复制 INT8 路径和非对称分配下选择 early，否则使用有效的 split 或原调用。原有 `off` 默认不变。两项开关在 Hook 安装时读取。
- 双节点原实验中，两段合批在 TP0 和 TP4 各将索引、Top16、expand 和主 attention 的调用从 480 减至 240。两个真实 HCU 单 rank 形状的 Top16 和 BF16 输出逐位相同。合批的端到端收益未稳定复现，early 收益随 BS 变化。
- 本次整理对 Hook 入参、combined 元数据、空段、score 空间上限、side-stream 顺序及 symmetric-memory 回退做 CPU 契约检查。评审补测通过真实 Python 分发入口覆盖合批 segment 2、slot 复制及缓存复用、门控和分段回退。真实 HCU 数值与 RSC 的数据来自原实验版本。整理后的提交尚未复跑完整 HCU 服务。

最终性能配方选固定 EPLB、split、packed FP8 CP KV 和 adapter 的请求广播压缩。两项插件试验都由独立开关控制。Adapter 压缩作用在 CPU 广播的私有载荷层。

## MiniMax HiSparse 11-26 DP16EP16 对照基线

本轮从 MiniMax 上游 6a6f333 开始，沿用 b67773a 中三项已归档的 DP16 兼容修复。注册 DeepEP 的 EP 分布记录函数，使 EPLB 路径可用。HIP 的 HiSparse 规划使用原生 wave shuffle。FlashMLA FP8 Verify 固定 split 显式构造 CPU int32 参数，保留自动 split 配置和非 CPU 默认设备回归用例。

对照配置为 4×4 gfx938、EPLB、FP8 KV 和索引、DSpark static、Verify fixed8 和模拟接受长度 3.6。两组共用此提交与同一套 SGLang、adapter 和 vendor 包。主机检查覆盖补丁和构建。运行时 Hook、HCU JIT、Graph、服务和性能须由目标容器中本轮的启动与 benchmark 证据验收。

### 11-26 Verify 写回元数据

BS128 的开启组每步在 Verify 之后写回接受 token，CPU/GPU trace 中有重复构造的偏移及 batch 计数。Coordinator 初始化时分配一次不可变的位置偏移和 int32 batch 计数。每步仍用本轮 prefix 与 accepted 和 scratch slots，逐层写回入口收到同值、同 dtype 的 batch 计数视图。按 head 换页另由实验启动参数控制，两项机制分别记录。结构与语法检查在登录节点运行，HCU 写回、Graph 和端到端实测在四节点环境留证。

## 2026-11-21 GLM5.2 FP8 最新 22 分支组合验证

以 1d51ae5 为固定 plugin 基点，保留用户 3872dc0/#89 的既有 RoPE 方案，启动配方补齐 LightOP RoPE 开关；不新增 RoPE 实现。仅新增 current_dsa 的 LightOP planner resolver，backend/indexer 共用，非 HCU 委托原 resolver。adapter 同卡数外来 PCI guard 修复单独归仓。修复前反例、旧基点组件通过及最新组合未验收项分别记录，见 [FP8 适配记录](glm52-fp8-adaptation.md)。

本轮固定组合已完成 Graph 服务、两轮各81请求文本/EAGLE统计一致、三项正常stop检查、32份逐rank trace及稳定吞吐对照。具体短输入TTFT退化、0518 profiler后会话异常和未完成数据集精度范围见 FP8 适配记录；未声明全仓合同或CPU全套通过。

## 2026-11-23 PR 拆分检查

LightOP MQA planner 修复独立分支重新通过4项接线测试（CPU张量、设备可见）和3项gfx938 GPU/变输入Graph回归。隐藏设备时接线测试收集遇到上游 cutlass_fp8_supported 的 NoneType 比较错误，原失败保留，不记作通过。完整CPU unittest复测195项，仍为3项导入错误、13项跳过。L0与导览快照检查通过；未执行浏览器视觉验收。adapter节点门禁与triage失败另列于两仓PR说明，未以模型精度结果覆盖这些失败。仅准备Draft评审，未重复提交已有RoPE/TopK实现。

## 2026-11-25 HY3 FP8 融合 KV 写入与 Graph 显存复用

HY3 FP8 TP8、融合 RoPE 和 HCU FA cache layout 组合在预填充抓图时触发
`v must have the same head_size as query and key`。检查 LightOp 源码发现，断言读取的是
V cache 的倒数第二维：旧接口要求 `[block, head, dim, page]`，当前 cache pool 存储为
`[block, head, page, dim]`。当前每个 token 的 Q/K/V 宽度分别为 `1024/128/128`；此前
仅凭报错将其归因于 QKV 非连续视图的判断不成立。

运行时改用 LightOp 的 `split_qkv_rms_rotary_embedding_fuse_with_kv_store_quant`，传入
完整 QKV、q_size、kv_size 和 cache 地址。该接口支持 V cache 的 stride；HCU FA layout
开启时，给 V cache 传末两维转置的 view，与原存储共享地址，按 stride 写回，无整份 cache
复制。Q/K/V 输出保持 BF16，cache 保持 E4M3，融合后不重复写入。旧版 LightOp 没有该
接口时保留原路径；旧包回退未在本轮复测。

Adapter 同时补回 main 已有的 Torch 非拥有存储构造路径。release 原有 vendor 路径不变；
vendor 不可用时，原 `view_as` 回退会继续持有各抓图桶的显存，阻止共享图池复用，导致逐桶
累积。两个 Torch 构造入口存在时改用非拥有别名，入口检查不初始化设备；入口缺失才保留
view 回退。两项修改均在本地 release 分支工作区，未提交或推送。

S7 `lzj_1103`，official `baa9bef`、Plugin `1095795` 和 Adapter `42dbfd4` 加上述补丁，
使用 FP8 TP8、FA3、E4M3、NEXTN 2/1/3、radix cache disabled、显存比例 `0.9`。
全部 58 档 prefill Graph 捕获成功，额外显存约 2.12 GiB，捕获后可用约 10.88 GiB；
此前仅修 layout 的同配置在前几档后 OOM。服务请求正常返回 `42` 和 `巴黎`，两次均为
`finish_reason=stop`。框架会把启动参数 NEXTN 规范化为内部 EAGLE，实际步数仍为 2/1/3。

真实 LightOp 探针覆盖 BF16/E4M3 和两种 V view，共 4 组：Q 与独立 RMSNorm/RoPE
参考对拍，整份 K/V cache 逐值检查，更换位置后 Graph replay 通过。Plugin 3 项 HY3
RoPE 回归、Adapter 3 项 weak-ref GPU 回归通过，无跳过。两仓 L0、导览快照和空白检查
通过；未重做导览浏览器视觉验收。验证后本任务服务已停止。完整数据集精度与性能对齐未
在本轮验收范围内。

2026-11-26 继续用同一代码组合验证包内 YAML：INT8 TP8 E4M3 原显存比例 0.8，
FP8 TP8/DP8 E4M3 与 INT8 TP8/DP8 E4M3 原比例 0.9，均完成抓图并正常输出
`42` 和 `巴黎`（INT8 带句号）。两组 DP8 保留 DeepEP auto、融合 RoPE、NEXTN
2/1/3，另通过两条并发重复请求，均 `finish_reason=stop`。Adapter 配方分别补齐
FP8 DP8 的 vendor FA 和 INT8 DP8 的 HCU KV layout=1；UI 与配置测试同步。
官方将旧 DP attention 参数规范化为 attn_dp_size=8、dp_size=1，实际八路调度已核对。
全部任务服务已停止，未做数据集精度或性能验收。末次清理脚本在子进程退出前检查
产生断言，后续独立检查确认无残留任务进程、每卡显存约 2MB。

2026-11-26 补充提交检查：S7 gfx938 与 10.8 gfx936 分别运行 Linux 全量工具测试，
开启 layer 与 GPU 测试开关后均执行 219 项，无跳过，暴露两项设备探测替身缺少
`is_available()` 和一项 MoriDAS 导入前未注册环境项的错误。补齐既有测试初始化，
并增加显卡可见但架构查询失败时必须报错的断言；没有修改设备探测或 MoriDAS 运行代码。
两节点的 GPU 显存别名/抓图池复用 3 项、HY3 RoPE 接线 3 项、Adapter 配置与 FA
选择 53 项、Plugin HY3 相关 66 项均通过；S7 另完成 BF16/E4M3 与两种 V cache
视图的 4 组真实 LightOp 数值和变位置 Graph 重放。10.8 本轮没有重启完整 E5M2
模型服务，短输出证据来自当天此前单独的 E5M2 模型实验。补齐初始化后，两节点分别
重新执行全量测试，均为 234 项通过、无跳过；包含真实 GPU 上的 INT8 custom-op
数值比较和变输入 Graph 重放。两节点源码按文件哈希核对，检查期间未修改模型参数。

## 2026-11-23 DeepSeek V4 0731 HCU MegaMoE Prefill

在 SGLang 0.5.22 的 CUDA 平台语义下，Plugin 用参数校验 Hook 接入真实 HCU 的 `slimquant_marlin` MegaMoE Prefill 路径。Hook 根据 HCU、MoE 后端、MegaMoE runtime 和 overlap 配置选择兼容分支。量化格式由后续的权重准备和执行路径处理。其他配置交回原校验函数。

测试部署使用 CP8/EP8、每 rank 4096 token cap，从 0.5.18 的 `91cdff` 包提取的源码重编译 `megamoe` Python 3.12 扩展。目标为 DTK 26.10、`gfx936` 和 code object v5。DSPARK draft 与 Decode 继续使用 DeepEP 和 DeepGEMM。

完整参数解析、W4A8 GPU 原语和 1P1D 冒烟通过。请求日志记录 `runtime=megamoe quant=w4a8 cap=4096 factory=megamoe`，Prefill worker 加载了新扩展。相同输入 ID 的单请求 4K/128K 场景各生成 1024 token，缓存命中为 0，端到端分别耗时 6.99 秒和 11.12 秒。当前验证覆盖 CP8/EP8 的 W4A8 Prefill。

移除部署角色和量化判断后，复验了 Hook 的放行与回退分支。上述 GPU 和性能结果来自此前的 W4A8 Prefill 部署。

## MiniMax-H3 参考视频预处理

将 DAS 提交 `62713c5` 的输入处理移至 diffusion 插件。HCU 先传输 uint8 帧，
直接生成连续的 FP32 视频。VAE 仅对运行时持有的输入复用默认归一化的存储，
重新配置自定义 transform 后回到调用方提供的实现。

初次移植在 1507 镜像原插件基线、gfx938 上验证。124×768×1344 RGB 帧
经过真实 processor 的峰值分配从 4394.25 降至 1830.94 MiB。两组各运行
五次，归一化输出及真实 Ref2VA 权重对 17 帧小片段编码所得 FP16 latent
均逐字节相同。该数据覆盖参考输入和编码阶段。

## MiniMax-H3 去噪结束时释放 USP 显存

0.5.22 已按角色、dtype 和设备复用 Ulysses all-to-all 的容量。DAS 提交
`62713c5` 还在去噪退出时交还当前设备的缓存。插件将这一部分接到 H3
完整去噪循环的退出路径，使后续 VAE 和请求可用这部分内存。
在 gfx938 注入请求异常后，原始异常和已返回视图均保留。一个 256 MiB
的实际 staging 分配在原镜像继续驻留，插件在最后一个视图释放时回收全部
256 MiB。该检查覆盖缓存生命周期，未复现旧版 50 请求压力场景。

## MiniMax-H3 HCU SubBlock 稀疏注意力

从 DAS 的 `52f1e99` 迁移到 diffusion 插件。使用 `SGLANG_PLUGINS=hcu` 入口，
设置 `--attention-backend subblock_sparse_attn` 和
`--component-attention-backends text_encoder=torch_sdpa,transformer=subblock_sparse_attn`。
需安装与目标 Torch、DTK 和 Python 匹配的 `dcu_bsa` wheel。本轮构建使用
DTK 26.10、Torch 2.13、Python 3.12，并包含 gfx936 和 gfx938。
稀疏内核使用 BF16、head_dim 128，前 10 步按原生 schedule 执行稠密注意力。

插件在 HCU 上连接原生 SubBlock router 与 DCU 内核。逐行有效块数与局部尾块
传给内核，仅排序有效前缀。内部稠密实现单独记录后端选择，外层 transformer
仍校验显式配置是否生效。在 release 使用的 FA2 只继承基础 packed-varlen 方法时，
HCU 通过原有 flash-attn 的变长入口执行 sBSA 的内部稠密回退。

1507 镜像的初次移植在两个架构各通过 26 项原生数值测试，均通过 SGLang 后端解析和第 9/10 步
派发检查。gfx938 的 37,736 token、14 heads 测试中，FA2 中位耗时
45.43 ms，sBSA 含路由、排序和执行为 22.48 ms。固定稀疏计划的四个边界
Q 行通过 FP32 参考比对。

## 2026-11-20 Qwen-Image 2.1 四卡 Ulysses 直收

在 `release/sglang_v0.5.22`（基线 `8b730e0`）将实验插件的 Ulysses 直收迁入
`hcu` 的 diffusion 注册入口。标记限定在 Qwen-Image 2.1 的目标 attention。
单样本、Ring 1、Ulysses 多卡、HIP eager 和 Torch SDPA 满足输入条件时，
all-to-all 将 K/V 直接写入包含 prefix 的最终缓冲区，省去接收后的拼接。
新形状由所有 rank 共同完成逐位校验。准入失败时所有 rank 回到当前有效的框架路径。
实现、接线和注册目标分别位于
[直收实现](../hcu_sglang/multimodal_gen/qwen_image21_direct_recv.py)、
[attention 注册](../hcu_sglang/multimodal_gen/attention.py)和
[目标合同](../tests/contracts/hcu_source_alignment_targets.json)。

在社区源码 `baa9befa38`、`sglang0522` 容器和四张 BW1000 上，以正式 `hcu`
入口验证 SP4、Ulysses 4、Ring 1、TP1。BF16、1024×1024、40 步、CFG 1、
每请求 1 张，预热后串行测量 10 条 HTTP 请求。正式插件平均 5.015 秒，
同卡原路径平均 5.316 秒，延迟降低 5.65%。四种 prefix 长度均通过所有 rank
校验，10 张 PNG 的 SHA256 与原路径及独立实验插件一致。其它并行配置及
Graph 和 compile 下的端到端行为未单独测量。

离线结构检查通过。全量 unittest 的 1 项失败和 2 项错误在未修改的
`8b730e0` 基线上同样复现。

## 2026-11-23：Qwen-Image 2.1 Ulysses 直收 PR 同步

用途：将 PR #115 的 `e4c6e52` 与发布分支
`release/sglang_v0.5.22@adcd2a5` 合并，保留目标分支的新功能及修复。
冲突仅涉及本文的时间索引、追加记录和生成页 `architecture.html`；
保留两边的记录，并通过 `tools/build_guide.py` 重新生成导览。
直收实现、attention Hook 和两个注册目标相对 PR 原提交保持不变。

本次在宿主 Python 3.12.6 执行 `ci/l0_gate.py`（716 Python、8 Skill）和
导览生成/快照检查，均通过。`python3.12 -m unittest discover -s tests -v`
对候选与未修改的 `adcd2a5` 各运行 200 项，均为 12 errors、21 skipped；
错误测试和终端异常逐项相同，其中 10 项缺少 Torch，另 2 项为既有硬件检测
测试替身缺少 `is_available`。全量测试未标记为通过；未新增测试错误。
相对目标分支的 `git diff --check` 通过。

本次只执行离线结构与 CPU 检查，不重新声明历史 GPU、图片精度或性能结果。
导览模板及交互未修改，生成快照检查不代替浏览器渲染、交互和窄屏验收。

## 2026-11-24：Qwen-Image 2.1 Ulysses 直收 release 更新

将 PR #115 的 `c6cf298` 同步到 release 基线 `18c716b`（先合并 `ba442a0`），
包含 `c73e515` 的 LightOP MQA planner / GLM5.2 FP8 文档与示例，以及后续
HY3、单测和 MiniMax-H3 更新。冲突位于开发记录、生成导览和注册目标合同；
保留双方记录与目标，并重新生成导览。未删除 release 中的文档、示例或运行时脚本。

相对新基线，运行时代码仍只有 `attention.py` 和
`qwen_image21_direct_recv.py`。直收模块字节与 PR 原 head 相同，两个 Qwen
包装函数的 AST 保持不变；新基线的 attention Hook 全部保留，仅增加原有
Qwen 目标标记和 replicated-KV-prefix 两个 Hook。文档、生成页及这两个 Hook
的目标合同作为配套变更保留。

宿主 Python 3.12 的 L0（731 Python、8 Skill）与导览快照检查通过。
候选和未修改的 `ba442a0` 各执行 212 项 unittest，均为 13 errors、21 skipped；
13 项错误的测试名与终端异常逐项一致，全部是宿主缺少 Torch。未将全量单测
记为通过。新基线相对差异的空白检查通过，没有新增删除项。

本次为分支同步，未重跑四卡模型、PNG 逐位或延迟测试；此前 5.65% 和 PNG
SHA-256 结果保持历史证据口径。未修改导览模板或交互，未执行浏览器视觉验收。

推送前 release 又合入 `18c716b`（#124，GLM-5.3 Channel FP8 HiSparse 池容量修复），
已完整保留该提交的运行时代码和记录，并重新生成导览。上述全量单测对照以
`ba442a0` 为准；最终同步另执行 L0、导览检查及导览单测。

## 2026-11-24 MiniMax H3 FA 后端透传

基线为 plugin main `1ab503b`、adapter main `8e6aea3` 和镜像内的
官方 SGLang `0.5.22`。`ServerArgs._adjust_attention_backend` 使用 AFTER
Hook，仅补齐未指定的组件默认值。H3 的 Transformer 默认继承全局
`fa` 或 `fa2`，文本编码器默认使用 `torch_sdpa`。显式全局、组件和
组件角色配置由 SGLang 处理。gfx936 上的后端类由 adapter 的
`HcuDiffusionPlatform` 解析。

回归测试覆盖 Hook 注册、默认值、显式配置与组件角色透传，在修改前
发现旧 AROUND 注册，修改后通过。在容器用两仓源码、真实
diffusion Hook 和官方 `ServerArgs.from_cli_args` 校验单卡 MiniMax H3 INT8
mini T2VA。原始显式组件参数和省略组件参数均得到
`attention_backend=fa`、`transformer=fa` 和 `text_encoder=torch_sdpa`，
实际选中 adapter 的 `HcuFlashAttention2Backend`。12 项定向单测和 L0 检查通过。

本轮组合验证覆盖启动参数校验和后端选路。权重加载、完整服务、请求生成
和 Graph 仍待验证。

## 2026-11-25 MiniMax H3 DiT 上游 QK Norm + RoPE

以官方 SGLang v0.5.22 `baa9befa`、plugin `a3cd9fa` 和 adapter
`866ff64` 为基线。此前 diffusion 能力检查在 HCU 上返回 false，
而 H3 Attention 构造后的 Hook 也关闭融合。绕过 Hook 的探针复现了 DTK
hipcc 的 `float2` 解构和 shuffle 掩码编译错误。Adapter 在生成的
JIT 输入中用 `.x/.y` 读向量、使用宽度为 32 的 HIP shuffle，
并用 `kDLGPU` 匹配 DLPack 设备类型。官方源码继续由固定版本提供。

Plugin 在当前设备为 gfx936 的 H3 Attention 构造期间调用上游能力检查，
由其 JIT 探测结果决定是否启用。其他 HCU 构造和同一公共探针的其他
调用方走原有保护，构造退出时恢复探针作用域。对比参考使用当前
plugin 的 RMSNorm 与 adapter 的 H3 partial RoPE。

DTK 26.10、Torch 2.13.0、GPU 7 上，BF16 head128/rotary96 的原位及
out-of-place JIT 均编译通过。四组 packed QKV 覆盖 17、1017、4096、
38848 tokens、7/14/56 heads、int32/int64 positions。Q/K 与分离参考
逐位一致，两种融合输出逐位一致，V 逐位保持，两次变输入和位置的
Graph replay 与 eager 一致。原始脚本及日志位于本轮独立的
`dit_qknorm_restore_20261125.*` 目录。

真实 Diffusion Hook、单卡 TP=1 及 FA 组合通过 H3 Attention 前向回归。
该用例实际命中上游融合一次，固定输入的输出与分离路径逐位一致。
Plugin 注册测试预加载 LTX 配置后通过 9 项，L0 和离线导览快照检查通过。
Adapter JIT 输入测试通过 34 项，16 项远端专用用例按环境跳过。Adapter
L0 在干净 `866ff64` 和本次改动上报告相同的 `vllm_hisparse` 算子登记
和 tier matrix 快照两项失败。

复现时在 DTK 26.10 容器中通过 `PYTHONPATH` 加载
`/workspace/sglang/python:/workspace/sglang-plugin-das:/workspace/adapter-das`。
用 `HIP_VISIBLE_DEVICES=7 CUDA_VISIBLE_DEVICES=7 GPU_ARCHS=gfx936`
依次运行证据目录的 `probe.py`、`check.py` 和 `integration.py`。

GPU 7 用交替的 GPU event 计时对比现有分离路径，17 轮去掉前 4 轮，
取中位数。1017 tokens / 14 heads 为 0.357 → 0.116 ms，
4096 / 56 为 2.209 → 0.845 ms，38848 / 56 为 20.696 → 7.941 ms。
这些数字仅计 RMSNorm 和 RoPE 算子段。

GPU 6 使用相同源码组合、单卡 FA 和 normal INT8 权重通过 T2VA 5 步
生成。服务健康，5 步去噪完成，1344×768 H.264 和 AAC 音视频通过 FFmpeg
完整解码。证据目录的 `smoke.sh` 记录启动参数和客户端调用。50 步及
Ulysses 多卡整模型回归待验证。

## 2026-11-25 MiniMax H3 DiT 独立 Q/K RMSNorm

官方 v0.5.22 `baa9befa`、plugin `95f7b9d`、adapter `c9a69da` 的组合
在 DTK 26.10、Torch 2.13.0 上，`elementwise/qknorm.cuh` 的 BF16
head128 原位内核可直接编译运行。H3 的 `_apply_qk_norm` Hook 在 gfx936
的 BF16 eager 路径检查上游 JIT 能力，支持时委托上游判断张量条件并运行
`fused_inplace_qknorm`。能力检查失败，以及其他 HCU 设备、编译路径和
不符合此设备适配条件的输入，使用分开的 Q/K RMSNorm。

GPU 7 的 17/1017/4096/38848 tokens、7/14/56 heads packed QKV
算子用例中，Q/K 与分离参考逐位一致，V 未改变。真实 H3 Attention
前向在无 RoPE 和拆分 RoPE 两条路径都命中上游融合，与强制 JIT
能力检查失败时的 FA 输出逐位一致。复现用证据目录
`dit_h3_upstream_norm_20261125.*` 的 `probe.py` 和 `integration.py`，
配合 `GPU_ARCHS=gfx936`、`HIP_VISIBLE_DEVICES=7`、
`CUDA_VISIBLE_DEVICES=7` 并通过 `PYTHONPATH` 加载三仓源码。

## 2026-11-25 MiniMax H3 DiT BF16 AdaLN 融合

沿用官方 v0.5.22 `baa9befa` 和 adapter `c9a69da`。Plugin 原本对
channel INT8/FP8 的 AdaLN 绕过上游 RMSNorm + indexed scale/shift
融合。该提交在 scale、shift 和目标 dtype 一致且请求启用融合时，
将控制权交给上游 `_modulate_rmsnorm_scale_shift`。上游在
`lossless/high` 模式按张量条件分发。`exact` 继续分步舍入，自定义
compressed checkpoint 的 FP32 AdaLN 保留原有分离路径及 FP32
affine/gate 分发。

DTK 26.10、Torch 2.13.0、gfx936 GPU 7 上，四组宽度 5376 的
BF16 indexed AdaLN 对拍覆盖 17/1017/4096/37760 tokens。
与 FP32 一次舍入参考最大差值为 0.015625，与原分离 BF16 路径最大
差值为 0.0625，属于两条路径舍入次序的差异。真实 H3 DiT Block、
FA 和 channel INT8 前向的质量状态切换 `exact → lossless → exact`
通过。Normal 在 lossless 的 norm1/norm2 各命中一次上游融合，
两次 exact 输出逐位一致。Compressed 三次都调用 FP32 affine/gate，
三次输出逐位一致。复现见 `dit_h3_upstream_norm_20261125.*` 的
`probe.py` 和 `integration.py`。注册与分发定向单测共 15 项通过。

GPU 7 的 `graph.py` 分别对独立 Q/K RMSNorm 与 indexed BF16 AdaLN
捕获 Graph。各两次改输入重放与 eager 逐位一致，AdaLN 同时改动索引。

真实权重的单卡 FA T2VA 用 `quality=lossless` 完成两步请求。
GPU 6 使用 normal INT8，GPU 5 使用 compressed INT8，两组均得到
1344×768 H.264 和 AAC，且通过 FFmpeg 完整解码。Normal 客户端已
成功下载后因临时脚本缺少同目录的报告解析器而退出，补上解析器并
对已保存的 perf JSON 和视频补验通过。复现见证据目录的 `smoke.sh`
和 `test_lossless.sh`。50 步及多卡整模型回归待验证。

## 2026-11-25 MiniMax H3 compressed FP32 AdaLN 融合

基线为官方 v0.5.22 `baa9befa`、adapter `c9a69da`、plugin `d117bc2`。
移除 plugin 对 `_modulate_rmsnorm_scale_shift` 的拦截，H3 自定义
channel INT8/FP8 的 BF16 与 FP32 调制表都由上游质量开关和张量条件
决定是否融合。`lossless/high` 满足上游条件时执行
`rmsnorm_indexed_scale_shift`，RMSNorm 与 affine 在 FP32 中完成后
一次转回 BF16。分离路径在两者之间先将 RMSNorm 输出转回 BF16，
因此融合会改变舍入结果。

`exact` 或上游拒绝的输入继续走独立 RMSNorm、FP32 affine。
Compressed 的 FP32 gate 仍由原有 Hook 分发。复现使用 DTK 26.10、
Torch 2.13.0、gfx936 和三仓源码的 `PYTHONPATH`，脚本与日志见证据
目录 `dit_h3_fp32_adaln_20261125.*`。

GPU 6 的真实 H3 DiT Block 与 FA、channel INT8 的分发回归中，
compressed 的 `exact → lossless → exact` 分别记录到 0/2/0 次上游
RMSNorm + AdaLN 融合，FP32 gate 三次均调用两次。两次 exact 输出
逐位一致。故意令一对 FP32 scale/shift 的行步长不同后，仅该对回退到
FP32 affine，另一对保持融合。Normal BF16 的质量开关回归继续通过。

GPU 7 使用实际 H3 宽度 5376、BF16 激活、FP32 调制表和交替 GPU event
计时，对比 `RMSNorm + plugin FP32 affine` 与上游融合。24 轮去掉
前 5 轮取中位数，时间单位为毫秒。

| Tokens | 分离 | 融合 |
| ---: | ---: | ---: |
| 17 | 0.185 | 0.176 |
| 1017 | 0.187 | 0.176 |
| 4096 | 0.281 | 0.244 |
| 37760 | 2.081 | 1.083 |

四组融合输出通过 FP32 一次舍入参考的容差检查，最大绝对差值
0.03125。相比分离路径，最大绝对差值 0.0625。改变输入、调制表和
索引的两次 Graph replay 与融合 eager 路径逐位一致。

GPU 5 使用真实 compressed INT8 权重，单卡 FA 的 `lossless`
T2VA 请求完成 2 步去噪。1344×768 H.264 和 AAC 输出通过 FFmpeg
完整解码。14 项定向单测、L0 及导览快照检查通过。算子微基准
计时与生成的短测分别留证。50 步生成质量对比和多卡整模型回归待验证。

## 2026-11-25 MiniMax H3 通用 partial RoPE

基线为官方 v0.5.22 `baa9befa`、adapter `c9a69da`、plugin `5d28a47`。
移除 plugin 对 DiT `_apply_rope_qk` 和 VAE `apply_rotary_pos_emb_qk` 的
专用分发。独立 RoPE 由上游调用 `sgl_kernel.rotary_embedding`，VAE
仍按上游条件选择融合或独立路径。DiT 在 gfx936 满足条件时继续用
QK Norm + RoPE 融合。

DTK 26.10、Torch 2.13.0、gfx936 GPU 7 的六组算子对拍中，通用实现
通过 FP32 参考容差检查，未旋转的通道和 V 保持逐位一致。相对旧专用
实现，BF16/FP16 最大绝对差分别为 0.03125/0.00390625。Packed QKV
和 int32 位置索引的两次 Graph 重放更换输入和位置后，均与通用实现
的 eager 结果逐位一致。

GPU event 交替计时，18 轮去掉前 5 轮取中位数。以下时间以毫秒计。

| 布局 | Tokens / Heads | 专用 | 通用 |
| --- | ---: | ---: | ---: |
| DiT BF16 packed | 4096 / 56 | 0.392 | 0.639 |
| DiT BF16 packed | 38848 / 56 | 3.646 | 5.931 |
| DiT BF16 contiguous | 4096 / 56 | 0.392 | 0.242 |
| VAE FP16 contiguous | 8197 / 32 | 0.472 | 0.230 |

DiT 分离路径的 packed QKV 需要通用包装层连续化 Q/K 并将结果写回，
计时包含连续化和写回的开销。复现见节点证据目录
`dit_h3_generic_rope_20261125.yrMXU6` 的 `bench.py`、`integration.py`
和 `smoke.sh`。测试通过 `PYTHONPATH` 加载三仓源码。

GPU 6 的实际 Attention 前向确认 DiT 融合路径调用一次 JIT 融合，
DiT 分离路径和 VAE 分离路径各调用一次通用 RoPE。DiT 使用 BF16、
FA、17 tokens、2 heads、head128，VAE 使用 FP16、Torch SDPA、
2 个 tile、每个 17 tokens、32 heads、head64。相对专用实现，注意力
输出的最大绝对差分别为 0.001953125 和 0.00048828125。

GPU 5 使用真实 compressed INT8 权重及单卡 FA 完成 `lossless`
T2VA 两步去噪。1344×768 H.264 和 AAC 通过 FFmpeg 完整解码。
10 项定向单测、L0、导览快照与桌面及窄屏导航检查通过。
50 步生成质量和多卡整模型性能待验证。

## 2026-11-25 MiniMax H3 上游 Attention 后端选择

基线为官方 v0.5.22 `baa9befa`、plugin `1865ed4` 和 adapter
`977c0d0`。删除 H3 的 `ServerArgs._adjust_attention_backend` Hook。
上游负责解释全局、组件及角色的后端配置。只传 `--attention-backend fa`
或 `fa2` 时，组件由上游选择后端，plugin 无需补写
`text_encoder=torch_sdpa` 和 `transformer=<全局后端>`。

HCU 上 adapter 的 `HcuDiffusionPlatform` 负责解析全局或组件请求。
`fa` 和 `fa2` 各自保留请求的后端标识，满足条件的 DiT packed-varlen
调用由两种 adapter 后端分别接入 DTK FA2
`flash_attn_varlen_func`。现有 INT8 性能脚本显式配置
`text_encoder=torch_sdpa,transformer=fa`，继续按该配置选路。

此前临时停用 Hook 的 BF16 文本 Attention 对照使用 gfx936、64 个 Q
heads、8 个 KV heads、head128 和 1024 tokens。`torch_sdpa`、
全局 `fa`、全局 `fa2` 的单层耗时分别约为 0.24–0.25、1.33、0.27 ms，
结果见 `h3_text_attn_policy_20261125.7Qki7u/compare.log`。

本次在 gfx936 GPU 6 使用实际 diffusion Hook 注册器和上游选择器。
全局 `fa`、`fa2` 都保持空的组件默认映射，分别选中
`HcuFlashAttentionBackend` 和 `HcuFlashAttention2Backend`。29 tokens、
4 heads、head128 的 BF16 packed 用例均命中一次 DTK FA2，输出逐位
一致。显式组件参数和 `transformer.self` 的解析结果与请求一致。
复现见节点证据目录 `h3_plugin_upstream_attn_20261125.VsCB8l` 的
`route_probe.py` 和 `smoke.sh`。

GPU 5 使用真实 compressed INT8 权重，只传全局 `fa` 完成单卡
`lossless` T2VA 两步生成。文本编码器加载日志列出 `fa` 和
`torch_sdpa`，DiT 列出 `fa`。1344×768 H.264 和 AAC 通过 FFmpeg
完整解码。9 项定向单测、L0、导览快照和桌面及窄屏导航检查通过。
全局 `fa2` 整模型、多卡以及长步数质量验证待覆盖。


## 2026-11-25 Qwen4 BF16 W4A8 启动默认值

基于 release/sglang_v0.5.22@27ddb30，保留本地 QSA HIP guard；adapter
使用原已验证 4c59b0e，不改其实现。新增 `serve_defaults.py`，在 HCU launcher
与 plugin 注册入口的 vendor/model imports 前按本地 checkpoint 类型、BF16
及 SlimQuant W4A8 选择默认配方。23 个模型配置默认值 + 2 个有条件的 P 角色
配置使用 setdefault；另 4 个配置直接沿用上游默认。SiLU INT8 改用 typed env。
配置、覆盖与不适用入口见 [配置管理](configuration.md#qwen4-w4a8-启动默认值)。

2026-11-25 在 6 节点 DTK2610 / Python3.12 guide 容器、物理 GPU0–7 实测
2P1D。完整环境变量与精简组均 HumanEval 8/8、基础视觉算术 4/4、MathVision
3/4（id=4 原失败保留）。250k/1250、C4、85.0176% 实测前缀命中，p90 TTFT
6.3401→6.3585s，p90 TPOT 12.1875→11.7593ms。短枚举 MTP 探针 8×1024
输出，接受率 69.84%→75.77%，平均接受长度 3.0952→3.2732；小样本波动
不能解释为默认化提升 MTP。decode graph、NUMA bind、原并行与模型参数保留。

当前修改验证：7 项默认值隔离回归、10 项 QSA guard、L0 与导览快照检查；
容器全量 unittest 219 项，4 个无 GPU 导入错误、16 skipped，4 个错误在
untouched upstream 相同测试复现。本地缺 torch/numpy 的错误另存，未算通过。
未执行浏览器渲染、两节点、其它模型 GPU 启动、全量精度、程序化无 argv
Engine 或长测。SGLang 为镜像自带 0.5.22 wheel，未携带可核验 core Git SHA；
服务证据绑定其完整文件摘要，不用 Router commit 冒充 Python core 版本。


## 2026-11-25 QSA native paged decode

按 `hcu-plugin-dev` 检查真实 QSA backend 和 HCUMHA pool 的读写合同，基于
release/sglang_v0.5.22@a8310c3，在原 `_forward_paged_attention` Hook 内增加
可关闭的 native paged reader。adapter 不修改；其平台/JIT 底座继续组合运行。
仅 Qwen4 BF16 SlimQuant W4A8 launcher 配方默认选择新路径，显式环境值优先。
运行时限 gfx936 / page64 / CP1；其他架构、页大小和 CP 保留有效基线。
类型、形状、CP 和布局门控、依赖与有效回退见
[配置管理](configuration.md#当前-qwen4-运行时配置)。

Graph metadata 的 token-slot table 是一列占位，native reader 改从当前
row_req_pool_indices 和 req_to_token 的 page 间隔列生成页表；相关 GPU 运算
进入 Graph，replay 时不会冻结捕获期的请求或物理页。保留 sequence length
裁剪、重复索引、MTP 行映射、空选择 NaN 与旧 host scalar scale 合同。
官方 3D NHD 通过 view、HCUMHA 4D BHSD 通过 permute 传给相同 paged reader。
KV writer 和既有池布局、PD 传输不变。FP8 不经过 BF16 临时张量；BF16 KV
也可直接读取。新路径遇到缺包、ABI 或 kernel 错误直接报错。

依赖核验：用户提供的 FA `2.8.4+dtk2610.torch2110.2611241746.gebe506`
在 Torch 2.13 容器导入失败，缺失 c10 materialize_cow_storage 符号。
本次算子和服务证据使用镜像自带的同提交标签兼容构建
`2.8.4+dtk2610.torch2130.2611241749.gebe506`；两构建的 Python interface
SHA256 同为 `3b53d80321536a41209b0f3dcbfe1057531379ef6e2867429c28dc2f89c17c81`。
未将兼容构建测试冒充为 torch2110 wheel 实测，也未更换全局 Torch 或绕过 ABI。

单卡独占 Graph 微基准，BHSD KV、Q24/KV2/D256、page64、top-k2048：60k 上下文、32
verify query，compact+Triton 947.2us、packed FP8 含 gather 507.1us、paged
FP8 112.4us；250k、24 query 为 670.3/355.7/112.8us。非分页纯 attention
不能省去服务端分页池的 gather，最终选择 paged；微基准页表预先准备，不能
当作完整服务 Hook 或端到端加速。FP32 对拍误差约 0.2%，覆盖 BF16、E5M2、
E4M3FN、非单位 scale、padding 和 top-k2052。P 端原有 cold BF16 packed / warm
FP8 paged 策略保留；37,456 query 的 E5M2 packed/paged 为 76.3/75.0ms。

新增显式 GPU lane `tests/runtime/qwen4_qsa_native_decode.py`，使用真实
QSATokenToKVPool / 官方 MHA / HCUMHA 构造器、backend 公共 metadata 初始化和 Graph
capture/replay 入口；覆盖普通 decode、MTP verify、变 query/索引/请求/物理页、
非单位 scale、空 batch/空选择、CPU original、显式关闭、CP/形状回退和 provider
错误传播。GPU lane 之外不默认运行设备测试。

本次 6 节点、DTK2610 2203 镜像、GPU0–7 单节点 2P1D 实测，adapter
固定 4c59b0e、plugin 基线 a8310c3。四个 D rank 日志确认 NHD E5M2 native
reader 与 decode/MTP Graph 命中。两组均 HumanEval8/8、基础视觉4/4、
MathVision3/4（原 id4 失败保留）。短输入 C32、64×2048 输出，总吞吐
1283.28→1551.84 token/s（+20.93%）；加权 draft 接受率72.39%→73.51%。
C4、8×1024 短探针接受率70.09%→72.47%，不把小样本波动宣称为接受率提升。

长输入每项8个请求、C4、全部4P rank验证85%前缀命中。60k/6k输出吞吐
336.90→379.11 token/s（+12.53%），p90 TTFT1.7013→1.6998s、TPOT
11.5683→10.4568ms。250k/1250为220.84→242.58 token/s（+9.84%），
p90 TTFT8.0656→6.1192s、TPOT12.9259→11.7564ms；全部请求成功。
TTFT包含P、队列与预热影响，不将单轮TTFT差值独立归因于decode kernel。
NHD独立算子M32/60k为compact+Triton934.7us、packed FP8含gather503.7us、
paged112.4us；M24/250k为665.2/349.7/112.4us。候选测试前后8个scheduler
PID不变，4P/4D与NUMA、并行、模型参数保持原配置。

最终5项GPU测试（包含两布局、三dtype与MTP等子用例）与8项默认值CPU测试
通过；L0与导览快照通过。容器全量unittest候选220项、upstream219项，均为
相同4个无GPU导入错误、16 skipped，未称全绿；本机缺Torch的13个错误另存。
运行时plugin824文件匹配候选源码；adapter230、SGLang5283文件与保留基线
逐字节相同。未做实际浏览器渲染（无可用浏览器）。

未测全量精度、两节点、其他模型GPU启动、CP>1或其他HCU架构性能；
P Graph仍disabled。SGLang为镜像自带0.5.22 wheel，无可核验core Git SHA，
服务文件清单另存，不能以Router SHA替代。

## 2026-11-26 MiniMax H3 有序 Lightop INT8 GEMM

在官方 v0.5.22 `baa9befa` 与 plugin `488e3bc` 基线上迁移 DAS
`487bb529e4`。H3 INT8 Linear 保留逐行量化、padding 和分块调度。
设置 `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM=1` 后，
适用分块直接调用 Lightop 的 `gemm_w8a8_smooth(input_scale_first=True)`。
该模式按 `(acc * input_scale) * weight_scale` 计算，再转换到 BF16。
开关默认关闭，在启动 worker 前设置。需要包含 Lightop #167 及对应代码对象的 wheel。

此路径只用于 `mode="both"` 中带有逐行 FP32 scale 的设备量化结果。
Lightop 自行判断 gfx936、尺寸与布局是否受支持。旧版 ABI、带 bias、
编译路径、训练以及 provider 拒绝的输入沿用原 `_int_mm` 和 epilogue。
原生执行异常保留。没有修改通用 SGLang scaled-MM 入口。

在 `lyl_sglang_0522` 容器的物理 GPU 7 上使用 DTK 26.10、
PyTorch 2.13.0 和 Lightop `0.6.0+dtk2610.torch2130.2611201654.ge44844`
运行 `HCU_PLUGIN_RUN_GPU_TESTS=1 python3 -m pytest -q tests/test_minimax_h3_lightop_gemm.py`，
10 项通过。覆盖真实有序内核、跨块和末尾 padding、BF16 舍入边界、
旧版 ABI、provider 拒绝与执行错误传播。结果见
`artifacts/minimax-h3-lightop.Nw3uQV/chunked-pytest.log`。

## 2026-11-26 MiniMax H3 Lightop 整投影直返

迁移 DAS `e515d2c312`。在有序 Lightop 开关的基础上，
`SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM_WHOLE=1` 可让符合条件的
投影一次量化全部输入行、调用一次 Lightop，并返回实际行数对应的连续视图。
该视图与 Lightop 输出共享存储，省掉预先分配的目的张量和分块写回。
开关默认关闭。在分配整投影的量化缓冲前检查 gfx936、权重对齐和 ordered API。
Lightop 拒绝时先释放临时引用，由原有分块路径继续处理。

在 `lyl_sglang_0522` 容器的物理 GPU 7 上，17 项针对性测试通过。
实际 H3 INT8 Linear 对 1 行和 65 行的输入各命中一次 Lightop，
去掉 padding 后与原路径逐位一致，并与 Lightop 返回值共享存储。
整投影拒绝时验证分块行数为 32、32、1。预热后的 Graph 首次重放以及
改变输入和行量化 scale 后的重放均与原路径逐位一致。复现命令和日志见
`artifacts/minimax-h3-lightop.Nw3uQV/reproduce.sh` 与
`artifacts/minimax-h3-lightop.Nw3uQV/final-pytest.log`。
本次验证覆盖 Linear 路径、原生分发及 Graph，整模型生成和端到端收益待测。

## 2026-11-26 MiniMax H3 AdaLN 与 fc1 INT8 行量化

迁移 DAS `f3c40c6e19` 的 `norm2 → indexed FP32 affine → INT8 fc1`
路径。设置 `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_AFFINE_QUANT_FUSION=1`
后，gfx936 上符合条件的 compressed AdaLN 在一个 Triton kernel 内完成 FP32
affine、BF16 舍入及逐行 INT8 量化。只在上游选择独立 affine 时接入。上游
RMSNorm + AdaLN 已启用且满足输入条件时仍用上游实现。

在一个 DiT block forward 内按同一输入张量及对应投影配对，将调制参数交给
已有 INT8 Linear。首版覆盖 TP=1、无 bias、无需 gather 的 H3 fc1。
带额外投影 Hook、激活或调制布局不匹配、编译和训练路径使用当前实现。
该开关默认关闭，可独立于 Lightop 使用。

使用 `lyl_sglang_0522`、物理 GPU 7、官方 v0.5.22 `baa9befa` 和
adapter `9eb2586` 完成 12 项针对性测试和 2 个子测试。对比 fused 与已有
`affine → quant_rows`，INT8 值和 scale 逐位一致。真实 DiT block 只命中
fc1，最终输出逐位一致。开了上游融合或额外投影 Hook 时继续走既有路径。
组合运行日志见 `artifacts/minimax-h3-affine-swiglu.ScAuG9/fc1-combo.log`。

## 2026-11-26 MiniMax H3 AdaLN 与 dense QKV INT8 行量化

将 DAS `f3c40c6e19` 的 Attention 路径接入同一个 affine 量化开关。
`norm1` 的独立 FP32 affine 只在真实 H3 dense FA/FA2 的本地 INT8 QKV
投影处合并。该选择要求 TP=1、无附加投影 Hook 和无 hybrid 分支。
VDN、其他后端、Ulysses 和 Ring 保留原 BF16 激活，供各自的 Attention
消费者使用。沿用 upstream 的 `forward` 和 INT8 Linear，不增加新的注册目标。

`lyl_sglang_0522` 的 gfx936 GPU 7 上通过 6 项 affine 用例。真实 DTK FA2
DiT block 在 dense 路径上先后命中 QKV 和 fc1，输出与关闭开关的参考逐位
一致。带 hybrid 模块的对照仍只命中 fc1。结果见
`artifacts/minimax-h3-affine-swiglu.ScAuG9/qkv-combo.log`。

## 2026-11-26 MiniMax H3 SwiGLU 与 fc2 INT8 行量化

迁移 DAS `4d54971360`，沿用 `3394c9844d` 的按设备缓存和跨 stream 就绪事件。
gfx936 上的本地 H3 INT8 MLP 将 SwiGLU 和 fc2 输入逐行量化合并到一个
Triton kernel，再调用有序 Lightop 整投影。SiLU 表用当前 H3 的 BF16
激活实现生成，量化前保留 SiLU 与乘法各自的 BF16 舍入。

设置 `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_SWIGLU_QUANT_FUSION=1`，同时开启
`SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM` 和
`SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM_WHOLE`。新开关默认关闭。
当前覆盖 `mode="both"`、TP=1、无 bias 且由 Lightop 支持的本地 fc2。
冷启动 Graph capture、无法量化的输入或 Lightop 拒绝时，复用已算出的 fc1
输出执行原 SwiGLU 和 fc2。

在 `lyl_sglang_0522` 的 gfx936 GPU 7 上，量化、Lightop 和注册组合通过
35 项测试和 2 个子测试。SwiGLU 后的 INT8 值和 scale 与现有路径逐位一致。
真实 DiT block 同时启用 affine 量化和 SwiGLU，命中原生有序 Lightop，
输出与分别执行 activation 和量化时逐位一致。验证了冷 cache 的 capture
保护、provider 拒绝回退和既有 Lightop 整投影 Graph 重放。整模型生成、
端到端延迟和融合后的完整 DiT Graph 重放待测。复现命令和日志见
`artifacts/minimax-h3-affine-swiglu.ScAuG9/reproduce.sh` 与
`artifacts/minimax-h3-affine-swiglu.ScAuG9/final-combo.log`。

## 2026-11-27 MiniMax H3 DiT 四头 Q/K RMSNorm 与 RoPE

从 DAS `52843d658fab3475280a33ce0b8f93789509456c` 迁入四头 Triton
kernel。基线为 SGLang v0.5.22 `baa9befa`、adapter `9eb2586` 和
plugin `6874118`。四头 kernel 及归一化 helper 与来源的 Python AST 一致。
每个 Triton program 用同一份位置缓存处理四个 head，原地写回 Q/K，
接受 packed QKV 的真实 row/head stride。对 BF16 head128、partial NeoX
RoPE 96 维保留 norm 后的 BF16 舍入。

`SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_DIT_QKNORM_ROPE_4HEADS` 默认关闭，
节点的 `int8.1127.0522.opt` profile 显式开启。Plugin 在
`MiniMaxH3Attention._attend` 内限定替换范围，只在既有原地融合分支的
gfx936 BF16 推理调用上尝试四头 kernel。开关关闭或输入合同不匹配时，
现有的 AROUND Hook 继续调用由 SGLang 与 adapter 提供的有效实现。
Ulysses 流水使用的 out-of-place 融合仍由上游分发。

在 `sglang0522_1126` 镜像中挂载当前插件源码并隐藏 GPU 后，运行
`python3 -m pytest -p no:cacheprovider -q tests/test_minimax_h3_qknorm_dispatch.py tests/test_diffusion_plugin_registration.py`。
11 项测试与 2 个子测试通过，覆盖注册、开关、回退和 packed 视图的
launch 参数。使用真实 diffusion registry 执行从 v0.5.22 提取的
`_attend` 方法体，模拟 kernel launch 后验证了导入别名同步、启停及
不匹配回退。L0、导览快照与临时 wheel 包含性检查通过。GPU 实际命中、
数值对拍、Graph 重放及性能待验证。
## 2026-11-24：Diffusion FP8 W8A16 回退

用途：将 LTX-2.5 Distilled 试验环境的外部 W8A16 替换收进正式 diffusion
插件入口。仅新增 `Fp8LinearMethod.apply` 的 AROUND Hook，不修改 SGLang
源码、量化配置、构造函数、`process_weights_after_loading` 或 Marlin 准备和执行。

当前实现位于 `hcu_sglang/multimodal_gen/runtime/layers/quantization/fp8.py`，经 multimodal 聚合入口注册，
同步 Hook 目标合同。支持 HIP gfx936、非 block、普通 E4M3FN 权重、单个 FP32
scale 及 BF16 激活；按输入张量所在设备探测真实架构，不在 apply 中调用
`is_hcu()`，不使用框架合成的 CUDA 语义判断硬件。Marlin、block FP8、gfx938
等原生 FP8 设备、非 HIP、非 BF16 激活及未支持的权重布局均调用传入的
有效原函数。未知设备保持上游行为，不吞执行错误、不承诺自动恢复原生报错。

权重加载仍沿用上游在线 per-tensor 量化及转置，前向临时执行
`(weight.float() * weight_scale).to(bfloat16)` 后调用 `F.linear`。
不缓存整层或完整 DiT 的 BF16 权重，不宣称原生 FP8 GEMM 加速。
本功能是 `hcu` diffusion 插件新增行为；adapter 的正常 bootstrap 仍保留，
停用旧实验目录的 PYTHONPATH 和 LTX25_FP8_WEIGHT_ONLY，避免两次替换同一目标。

初步验证：容器内 10 项 CPU 分发/数值测试通过，包括非 1 scale、非连续批量
输入、空批次、不变的 FP8 参数、逐输入设备探测和原分支错误传播。
L0 通过（623 Python、8 Skill）。真实 gfx936 上经正式 HookRegistry 注册后调用
上游构造、加载后处理及公开 apply；单 scale 为 0.0027901786，含 bias 和非连续
批量输入的结果与 BF16 反量化参考逐位一致，权重参数保持 FP8，无 BF16 持久副本。
构造和加载后处理函数对象保持不变。

容器 <video-container> / GPU2 / 30052 已去掉旧外部 hook 目录和环境开关，
由正常 adapter bootstrap 与 hcu diffusion 插件组合启动，仅 FP8 DiT 常驻。
960×544、121 帧、24 FPS、8 步、CFG1、seed42 的冷启动请求完成，服务生成
耗时 44.77594 秒、API peak reserved 47296 MiB（46.1875 GiB）。日志确认
W8A16 插件分发，MP4 含 48kHz stereo AAC 非静音音轨（mean_volume -11.9dB），
容器内使用 imageio_ffmpeg 自带二进制完成视频和音频全长解码。解码数据的
SHA256 与旧外部 hook 的冷/热输出均不同，未声明端到端逐位或质量等价。

宿主全量 unittest 共 142 项：1 failure、2 errors、23 skipped；3 个失败项
在干净 8b730e0 基线的定向重放中具有相同终端异常（field_names 测试替身缺项、
另 2 项缺少 Torch）。这不是全量通过，容器内上述 10 项专项测试全部通过。
Graph、compile、多卡及其他架构尚未验证。既有 5/10/20 秒与高分辨率容量数字
仍属于原外部 hook 试验，不能作为本次插件服务复测结果。

## 2026-11-25 LocalAttention mask 分发与目录对齐

通过 `hcu` diffusion 插件的 AROUND Hook 接管
`LocalAttention.forward`，实现放在
[`runtime/layers/attention/local_attention.py`](../hcu_sglang/multimodal_gen/runtime/layers/attention/local_attention.py)。
该模块仅包含 LocalAttention 分发及其 LTX 文本 mask 预处理配套 Hook；
不修改 USPAttention 或其他 attention 类。
整数/布尔全 1 和浮点加性全 0 的 mask 在语义允许时转成 `None`，
继续使用当前有效的无 mask 后端；真实二值 mask 在 HIP HCU、inference、
FP16/BF16、head dim 128、合法 BTHD/GQA 输入下调用已安装的
`flash_attn_with_mask_func(bhsd=False)`。Q 对齐到 128、K/V 对齐到 64，
先在紧凑 mask 上补齐再广播，输出裁回原 Q 长度并保证连续。
不吞 kernel 错误。可选 API 缺失、不支持的 dtype/head dim、浮点 bias、
非二值整数和全屏蔽行保留传入原函数；非 HCU/CPU 不改变返回布局。
当前未接真实浮点硬 mask 的 FA 路线，避免将有限加性 bias 错当屏蔽位。

`LTX2TextConnectorStage.forward` 的 AFTER Hook 在 connector 完成后，对正负
文本 mask 各检查一次，将完全放行的 mask 设为 `None`，避免在 DiT 每层
同步读取 GPU 标量。此检查发生在 DiT compile/Graph 之外。其他模型直接向
LocalAttention 传入 mask 时，分类 helper 会引入 compile graph break；
原始非空 mask 在 Graph capture 时保留 SDPA 回退，不宣称 masked FA
已接入 Graph。无 mask 路径不做标量分类。

使用 `torch.library.custom_op` 包装 masked FA，并提供 fake 输出，避免
Dynamo 直接展开第三方 autograd/pybind 实现。原有 LTX 连续输出兼容 Hook
保留，本次未修改社区源码或 adapter。当前无 mask 后端仍是 `torch_sdpa`。

按框架结构同步将 FP8 W8A16 实现移至
[`runtime/layers/quantization/fp8.py`](../hcu_sglang/multimodal_gen/runtime/layers/quantization/fp8.py)，
只调整模块位置、聚合注册和测试引用，不改变权重加载、Marlin 或计算语义。
两个新 Hook 同步目标合同，已有未提交改动保留。

初步验证：容器中 15 项 LocalAttention/FP8 专项单测通过。GPU3/4 的真实
LocalAttention 探针验证全有效 mask 命中 Flash SDPA，二值 mask 命中自定义
FA op；覆盖 FP16/BF16、batch 2、GQA、逐 query mask、Q/K 非对齐、非连续 Q、
causal 配置下带 mask 的原语义及回退。CFG 正负分支仅在两份 mask 都
完全放行时同时移除，避免拼接时丢失另一分支的真实 mask。
BF16 对拍固定 rtol=0.02、atol=0.00390625，最大绝对误差 0.0078125；
160704 个 Q token 的长序列抽样最大绝对误差 0.0009765625，新增峰值
2.4727 GiB。无 mask fullgraph Inductor default、带 mask 默认 compile
（允许 graph break）以及无 mask 变输入 CUDA Graph replay 通过。
整模型 eager 服务在独立 GPU3/30054 完成两条 960×544、121 帧、24 FPS、
8 步、CFG1、seed42 请求。冷/热生成耗时 45.7177/20.0954 秒，DiT
14.5572/14.1160 秒；API peak reserved 分别 45.1914/61.1660 GiB，
后者不能解读为实际 allocated 峰值。两条 MP4 的视频/48kHz stereo 音频
全长解码通过，mean_volume 为 -11.8/-11.6 dB。日志确认 connector mask
在 DiT 前变成 None，FP8 W8A16 从移动后的模块执行。未做感知质量等价验收。
整模型 FP8 default compile / CG 关闭的冷、热两条请求不再触发旧的
attention view 异常，但输出均为 6416 字节、无音轨 MP4，2 秒位置 RGB
抽帧所有像素为零。服务虽返回 completed，媒体验收失败，不计有效加速。
冷/热 API 耗时 347.0529/15.6786 秒，DiT 308.9820/10.1641 秒，
这些数字仅为失败现场记录。尚未定位编译后数值异常的具体算子，不能
归因为 masked FA：本轮 LTX 实际已移除全有效 mask。未测整模型 CG、
多卡及本轮高分辨率容量。独立测试服务结束后清理，原 GPU2 服务保留。

最终 L0 通过（629 Python、8 Skill），导览构建及快照检查通过；
未做浏览器渲染验收。宿主全量 unittest 共 147 项，1 failure、2 errors、
28 skipped；失败仍为缺少 Torch 的两个导入错误及 CLI 测试替身缺
field_names，不能记为全量通过。容器内 15 项专项测试全部通过。

## 2026-11-25 gfx936 FP8 W8A16 Triton 反量化

在现有 [Fp8LinearMethod.apply Hook](../hcu_sglang/multimodal_gen/runtime/layers/quantization/fp8.py)
内使用 [Triton 反量化](../hcu_sglang/kernels/ops/quantization/fp8_dequant_triton.py)。
适用范围为 gfx936、BF16 输入、非 Marlin 和非 block quant、E4M3FN 权重、
一个 FP32 scale，以及转置后的连续 `[N,K]` 权重。保持原 `F.linear` 接口，
在 GPU 上用一个 kernel 完成反量化。进 GEMM 前的 FP32 乘 scale 和最终 BF16
舍入位置沿用旧路径。其他权重布局、需要对权重或 scale 求梯度的调用，
以及原有框架分支继续使用各自有效路径。未修改权重加载、插件注册合同或 adapter。

在 `<video-container>` / BW1000 / DTK 26.10 的组合环境，11 项 FP8 专项
unittest 通过。以 LTX-2.5 第一层的真实 Q、MLP up 和 MLP down 权重，
用 1024、8160、63240 tokens 三维 BF16 合成激活进行九组全量对拍，输出逐位一致。
反量化另检查 256 个 E4M3FN 编码及 13 个 FP32 scale，非 NaN 结果逐位一致，
NaN 输出位置一致。GPU event 基准中，8160 tokens 的三个 Linear 分别降耗时
19.2%、26.4%、21.1%。XSystem 记录同一个 rocBLAS GEMM kernel，反量化从
三个 GPU kernel 降至一个。单卡 960×544／121 帧、8 步 eager A/B，每组排除一次预热，正式测四次。
API 生成均值 19.669 → 16.803 秒，DiT 阶段 14.096 → 11.094 秒。
全部样本通过音视频解码。compile、CG 和多卡本轮未测。完整数据见
`perf_opt_docs` 仓内 `ltx_2_5_bw1000_sglang0522.md`。


## 2026-11-25 forward 调用链移除日志

按要求删除本轮多模态 runtime 中 forward / apply 调用链的日志：FP8 BF16 回退与 Triton 反量化分支，以及 LTX text connector mask 规范化。对应 logger、logging import 和一次性日志 helper 一并删除，不用编译条件包裹日志。设备判定的缓存保留，计算和分发逻辑未调整。

本轮对修改前后 AST 做去日志归一化比较，三个文件的计算结构一致。此前容器最小 fullgraph 用例在冷/暖日志缓存两种情况下都因 logger.info 失败；日志被缓存不能代替编译兼容。编译回归只覆盖该最小用例，不作为完整模型 compile 或 GPU Graph 已通过的证据。已有服务不重启；后台视频的源码快照保留测试启动时的身份。


## 2026-11-25 撤回 LTX MLP 容量优化

按用户要求删除 LTX2FeedForward 分块和原地 GELU 的运行时实现、聚合注册、Hook 合同项与专项测试，MLP 恢复当前有效的社区路径。相关空包文件一并移除，优化实现和试验日志仅保留在私有任务归档中。保留此前 attention 和 FP8 W8A16 / Triton 反量化实现及无 forward 日志的约定。

停止本轮 3K20 / 4K20 容量测试的自有 controller、服务及自动写文档 watcher，不继续为这两档做容量适配。既有 GPU2 / 30052 服务不重启。当前单卡部署结果中的 3072×1728 / 20 秒与 3840×2176 / 20 秒保留 OOM；其他已完成结果保留。Distilled 请求即使指定 1 步，也会被固定 sigma schedule 强制为 8 步，不能按请求值推断实际步数。

## 2026-11-25 FP8 反量化算子目录对齐

按 SGLang `kernels/README.md` 的计算职责分类，将 Triton FP8 反量化移至
[`hcu_sglang/kernels/ops/quantization/fp8_dequant_triton.py`](../hcu_sglang/kernels/ops/quantization/fp8_dequant_triton.py)。
[`Fp8LinearMethod.apply` Hook](../hcu_sglang/multimodal_gen/runtime/layers/quantization/fp8.py)
继续负责设备与输入检查、回退及 `F.linear`，在符合条件时延迟导入算子。
算子文件在迁移前后逐字节一致，调用方测试与性能记录已更新引用。

在 BW1000 / gfx936 容器中，11 项 FP8 单测通过。直接调用 Hook 验证
连续权重命中新路径，一处 stride=2 的非连续权重使用原回退，两路输出均与
PyTorch 反量化参考逐位一致。包发现包含新目录。此次验证覆盖目录迁移后的导入、
分派和数值，性能数据沿用此前 A/B。


## 2026-11-25 LTX 插件提交前复核

本次本地提交以插件 `8b730e0`、社区 SGLang `baa9befa38` 为基线，范围为
FP8 W8A16、Triton 反量化、LocalAttention 与 LTX connector mask Hook，
以及注册合同、专项测试和本文记录。不包含已有的 Qwen Ulysses 直收改动，
不包含已撤回的 MLP 分块和原地 GELU。adapter 没有新增本轮提交；其工作区
已有的 RoPE 修改在 11 月 23 日快照中已经存在，保持原未提交状态。

使用仅包含本次候选文件的独立源码副本，在 `<video-container>` / GPU5 /
gfx936 上经正常 adapter bootstrap 和正式插件入口完成 16 项 FP8 / attention
专项测试，全部通过。注册断言确认 FP8 与 LocalAttention Hook 生效、MLP
Hook 缺席。另有 6 项 adapter RoPE GPU 回归通过，仅说明历史改动的定向测试
结果，不把该改动归入本次插件提交。未重启原 GPU2 服务。

候选源码 L0 通过（631 Python、8 Skill），导览构建和快照检查通过。
宿主全量 unittest 共 148 项，1 failure、2 errors、29 skipped：CLI 测试
替身缺少 `field_names`，两个导入测试缺少 Torch，与此前基线复现的失败一致。
全量测试没有全部通过。浏览器渲染未验收，本轮未新增模型生成、compile 或
Graph 性能验收；此前各项结果仍按各自记录的范围解释。


## 2026-11-25 同步最新 release 与 Draft PR 验证

将 LTX 提交移到插件 release `792f7d4`，adapter release 同步至 `692a210`。
开发记录和 Hook 合同保留最新上游条目后补入本轮内容，导览重新生成；
Qwen Ulysses 直收已由上游 #115 合入，不重复携带。adapter RoPE 与测试已在
11 月 23 日的 #165（`6981a1e`）合入，本轮没有 adapter 新功能提交。
adapter 原有的 FA varlen LSE 布局改动及测试单独保留为未提交工作。

在现有 `<video-container>` / GPU5 / gfx936 组合环境中，16 项专项测试通过，
并断言 FP8、LocalAttention、connector 三个正式 Hook 已应用，MLP Hook 缺席。
另从已注册入口执行 GPU 探针：FP8 apply 与旧反量化加 BF16 Linear 参考逐位
一致；真实部分屏蔽、Q/K 均未对齐的 masked FA 与 Math SDPA 对拍通过
rtol=0.02、atol=0.00390625，最大绝对误差 0.00390625，不声明 attention 逐位一致。

启动测试时发现原 AITER 缓存中构建锁导致等待；本次命令单独将 AITER_JIT_DIR
指向镜像自带已编译模块，未清理共享锁。补装测试 Python 环境缺失的 wcwidth
0.9.5 后完成复测，未修改服务启动配置。原 GPU2 / 30052 健康检查为 200。
社区源码 HEAD 为 `baa9befa38`，环境中已有其他未提交文件；本轮没有修改它们，
组合测试不等同于干净社区工作树或全新镜像验收。

L0 通过（750 Python、8 Skill）。宿主候选全量 236 项、13 errors、37 skipped；
干净远端基线 220 项、13 errors、21 skipped。错误测试集合和缺 Torch 的终端
异常逐项相同，没有新增工具测试错误，但两套全量测试均未全部通过。
导览构建、快照检查及提交 diff 检查通过；未进行浏览器渲染验收，也未在
同步后的版本新增整模型生成、compile/CG 或性能测量。


## 2026-11-25 FP8 DiT default compile 复测

在插件 `e0b82d6`、adapter `692a210` 的现有组合环境，重新运行 LTX-2.5
Distilled：960×544、121 帧、24 FPS、8 步、Exact、CFG1、seed42，仅 FP8 DiT
常驻。使用新的编译缓存、`SGLANG_TORCH_COMPILE_MODE=default` 和
`--enable-torch-compile true`；有效参数中 `enable_breakable_cuda_graph=false`。
另以相同配置关闭 compile 做 eager 对照。两组各执行一次冷请求和一次热请求。

| 模式 | BW1000 GPU | 冷请求总耗时（秒） | 热请求总耗时（秒） | 热请求 DiT（秒） |
|---|---|---:|---:|---:|
| eager | 4 | 46.2349 | 16.8009 | 11.0906 |
| compile default，CG 关闭 | 5 | 245.5404 | 15.2469 | 9.8286 |

总耗时取 API 的 inference_time_s，冷请求包含首次编译。四个 MP4 全长解码通过，
均有 48kHz stereo 非静音音轨；0.2、2.0、4.0 秒抽帧非黑，热请求 2 秒图片
经过目视检查。compile 冷/热音量均值为 -12.1/-11.7 dB。此前的全黑画面和
缺音轨没有在当前版本复现；尚未通过单变量实验确认旧失败的根因。

本次单样本观察到热请求总耗时减少 9.25%、DiT 减少 11.38%。两组使用不同
BW1000，不能作为严格同卡或多次统计的加速保证；完整生成结果不逐位一致，
没有进行感知质量等价验收。本轮没有测试 CG、其他尺寸或时长，没有修改运行时
源码。原社区和 adapter 的既存 dirty 范围仍按前节记录解释。

自有测试服务结束后清理，原服务 health 保持 200。原始请求、性能数据、视频、
帧检查、启动日志和源码哈希保留在私有测试归档。本节只更新验证事实，Cookbook
容量表和 Exact 部署基线未变更。文档修改后重新执行 L0、导览构建和快照检查；
未新增浏览器渲染验收。


## 2026-11-26 FP8 反量化复用 Triton 编译产物

在插件 `dfc872d` 基线上，将[反量化内核](../hcu_sglang/kernels/ops/quantization/fp8_dequant_triton.py)
的 `SIZE` 改为运行时标量。`BLOCK` 保持编译期常量，`offsets < SIZE` 继续保护尾块。
Triton 默认按参数对齐等属性特化。BW1000 上关闭 `SIZE` 对齐特化的对照版本
将向量化读写降为逐元素指令，因此保留默认特化。

在 `<video-container>` / gfx936 / Triton 3.6.0 上，用 LTX-2.5 的
audio Q、video Q、video MLP up 三种权重形状和合成 FP8 数据从空缓存验证，
编译产物由 3 份降至 1 份。每种形状预热后交错测量 31 次，GPU event
中位数分别从 0.0854、0.1024、0.2174 ms 变为 0.0858、0.1016、0.2173 ms。
追加尾块用例覆盖 259 和 2049 元素等长度，非 NaN 结果与 PyTorch 参考逐位
一致，NaN 位置一致。`2**31` 元素的最后一块也通过同一参考检查。
独立反量化调用的 `torch.compile(fullgraph=True)` 三组尺寸对拍通过。
本轮验证覆盖算子数值、JIT 复用和编译冒烟，整模型冷启动与端到端性能沿用此前各自的测量记录。

## 2026-11-19: Qwen GQA/GDN Direct L3 Linker

Baseline: official `baa9befa381511cd4d56f83980951e5a45fffc6d`, adapter
`79ba0bd`, plugin `e472e89`. Only the plugin is changed. Official SGLang,
adapter, model weights and the user's launch script are not edited.

Five narrow AROUND hooks register automatically on HCU through the existing
plugin entry point and are included in the default registration contract.
`SGLANG_HCU_QWEN_L3_DIRECT` is no longer read; neither `1` nor `0` changes
registration. Non-HCU registration is a no-op. Enable the official
`--enable-unified-cache-external-linker` with backend `mooncake`, not HiCache L2
or `--hicache-storage-backend`. Supply the existing Mooncake connection settings.

Scope: HCU BHSD page-major GQA plus physical, unquantized GDN state slots,
TP sharding, and packed MTP K/V pools (including the Qwen HybridLinearKVPool
wrapper sharing the target's GDN state). PP/CP/DCP, unified
memory, separately allocated draft GDN, scaled KV side buffers, quantized state
checkpoints and auxiliary short-conv/ngram state fail closed. Quantized model
weights are independent of these KV/state storage restrictions. The GDN's own
convolution state is included with its temporal state.

Implementation: page-addressed K/V entries include target and draft buffers;
draft buffers are transferred at the final target layer and their reader waits
for that layer. GDN entries use state-slot addressing and trailing-page hit
semantics. Loaded request-private GDN state replaces deferred clear/CoW and
resets the replay cursor; refused loads return their allocated slot. A packed
Mamba object uses one storage key. HCU layout, logical dtype, geometry, layer
mapping, draft presence and TP size form a separate storage namespace. Capacity
changes do not change the namespace. The existing plugin Rust tree provider
already contains the Mamba external-linker offload producer.

References: official SGLang PR #41343 supplies the Mamba transfer lifecycle and
packed object semantics; PRs #46422 and #47293 inform the GQA/MTP pool assembly.
The HCU page addressing, hooks, namespace and tests are local adaptations,
not a claim that those PRs were cherry-picked or that all their model modes work.

Validation on f14r2n02, container
`sglang_shangxl_dpsk_v4.1_20261105-2314`: twelve focused unit tests passed, including
byte-for-byte CPU buffer round trips through real DevicePoolEntry address/range
metadata, invalid layouts, checkpoint allocation/cancellation, key naming and
draft readiness, shared-state MTP wrappers, sparse GDN checkpoint boundaries and
the original opt-in registration contract. All five hooks were resolved and applied
against the installed official modules. Syntax checks passed.

Real-model TP2/EAGLE validation used page size 64, FP8 E5M2 KV, BF16 GDN state,
16K context/capacity, four running-request slots, chunk size 4096 and disabled
graphs. Both ranks loaded 64 layers and one packed draft. After `/flush_cache`,
an 8434-token prompt restored 8384 tokens (131 pages) from Mooncake and computed
50 tokens. `cached_tokens_details` reported device=0 and host=8384; "host" is
the external-linker hit accounting field here, not proof of an L2 host pool.

The container could not open its RDMA HCAs (permission denied), so Mooncake
fell back to TCP. This validates the direct-linker cache path, not GPUDirect/RDMA
transport or performance. A temporary master used port 50191, test server 30191,
with 2 GiB total embedded store capacity. Only test-created processes are cleaned
up. The user's launch script and other services are not changed.

`20261119-161311-results.json` records a strict cold-versus-restored output
comparison that failed: both responses start with 12345, but their 32-token
continuations differ. Both were length-limited, not complete-answer accuracy
tests. The follow-up `20261119-162230-results.json` compares cold generation,
L1 reuse, then two L3 restores with a successful GPU cache flush before each.
L1 reports device=8384/host=0, and L3 reports device=0/host=8384. L1 and both L3
restores have identical 32 output token IDs; cold generation differs from L1 as
well. The test passed this L1-versus-L3 equivalence check, not strict cold-versus-
cached equivalence or complete-answer accuracy. The cold/cache discrepancy is
not specific to L3 in this probe; its root cause is not established.

All temporary processes were cleaned up. Official and adapter tracked working
trees remain clean. No commit or push was made. Long-context, graphs, multi-node
transport, strict recompute equivalence, complete-answer accuracy and broad load
testing remain unvalidated. Validation assets and logs are in
`../.codex-qwen-l3-1119/`, outside the plugin repository.

Follow-up: removed the extra environment gate at the user's request. The twelve
focused tests pass with the variable unset; registration subtests also cover
legacy values `0` and `1`, and non-HCU registration leaves the registry and
supported-component set untouched. A separate process calls the actual plugin
entry point and applies all five hooks with the variable absent. Results are in
`../.codex-qwen-l3-1119/default-gate-validation.log`. `git diff --check` passes;
official and adapter tracked trees remain clean. Layout/topology guards and
official external-linker enablement are unchanged. Existing services need a
restart; no model service was started or stopped for this follow-up. Full-model
generation was not rerun, and the precision/transport limitations above remain.
## 2026-11-27 Qwen3.5 MTP 输入投影 INT8 加载

SGLang v0.5.22 基线为 `baa9bef`，adapter 为 `692a210`，plugin 基线为 `320be36`。在 HCU 的 Qwen3.5 MTP 构造后，已命中 CompressedTensors INT8 权重和激活配置的 `mtp.fc` 使用复制 Linear，沿用原来的参数名称与 loader，保留旧版 forward 的张量返回约定。排除、未匹配的层由原构造保留，上游已经使用其他 Linear 类型时跳过替换。

在 gfx936 双卡 TP2、NEXTN 3/1/4、FP8 E5M2 KV 与 Decode Graph 下，用 Qwen3.6-27B Channel-INT8 checkpoint 验证。两 rank 的 INT8 权重为 `[5120, 10240]`，加载后 FP32 scale 与磁盘 BF16 scale 的 5120 个值逐元素相同。重放 16 条 4096 输入、10 输出的历史文档请求，草稿接受率为 **128/156（82.05%）**，历史未修复为 33/342（9.65%），历史加载时反量化修复为 124/162（76.54%）。三个文本生成冒烟用例均通过。定向构造回归覆盖 BF16 排除、未命中、非 HCU 与空输入。本次覆盖这批请求的实际生成，未做吞吐基准或其他 checkpoint 的完整服务测试。

## HCU SageAttention 公共后端

HCU 显式选择 Sage 时复用 SGLang 的 `SageAttentionBackend` 和定长 `forward`，
变长调用使用 `sageattn_varlen`。调用方显式标记尾部补位且原始边界符合约定时，
只将有效 Q/K/V 和相应边界传入算子，避免补位 K 影响量化均值，再把输出尾段补零。
普通多文档保留所有有效段。月英 gfx92a BF16 算子验证中，仅改变 63 行补位 K 后，
513 行有效输出逐元素一致。此结果仅覆盖算子级验证。
安装与组件配置见[安装说明](installation.md#hcu-sageattention-可选依赖)。

## 2026-12-01 MiniMax H3 HTTP Spectrum 采样参数

基线为 SGLang `baa9befa38` 和插件 `68c4f31`。在 [MiniMax H3 插件](../hcu_sglang/multimodal_gen/minimax_h3.py) 注册 `MiniMaxH3SamplingParams.video_request_extra_fields()` 的 AFTER Hook，在原有字段集合上增加 `enable_spectrum` 和 `spectrum_params`。插件加载后，`POST /v1/videos` 可以按请求把布尔开关和配置对象传入上游采样参数。省略开关时沿用上游的关闭默认值。Spectrum 调度、并行限制和 Cache-DiT 互斥规则沿用上游。启动服务时使用常规 `sglang serve` 参数。

请求示例包含 `"enable_spectrum": true` 和 `"spectrum_params": {"warmup_steps": 15, "window_size": 5, "flex_window": 0.5}`。本提交包含 Hook、注册合同、专项测试和开发记录。现有镜像需安装包含本提交的插件版本才能接收这些字段。

复验使用 1130 Sol-Attn 镜像（ID `115f8ea2be8f1`），只读加载候选插件源码，设置 `HCU_ADAPTER_HOST=none`。经插件注册、真实 diffusion HookRegistry、`VideoGenerationsRequest` 和上游 `request_model_kwargs()` 验证，启用时采样对象得到 15 / 5 / 0.5，显式关闭或省略时保持关闭，已有 `quality` 字段照常透传。同一进程完成 diffusion 插件注册专项测试 9 项，L0 与导览快照检查通过。本次验证限于注册和请求参数转换。完整服务、视频生成及性能待验证。

## 2026-12-01 SGLang v0.5.23 的 DSA 缓存导入兼容

以插件 `990ef620` 和社区 SGLang `297e54fd10` 为基线。DSA 的索引读写和
`_set_k_and_s_triton` 写入 Hook 共用实际加载的模块。新版使用
`sglang.kernels.ops.kvcache.dsa_index_k_cache`，旧版使用
`sglang.kernels.ops.attention.dsa.index_buf_accessor`。同一缓存池使用原有的
`GetKAndS`、`SetKAndS` 及参数顺序。新版模块缺失时才尝试旧路径，内部依赖
缺失继续抛出原异常。

DeepSeek V4 缓存池按同一规则解析迁移到 `kvcache` 的主 KV 写入和 C128 清理
入口。CPU 回归覆盖两种 DSA 模块的读写参数、Hook 归属及依赖异常传播。
MiniMax 的模型专用入口保持原有选择。全量 `hcu` 入口与 HCU Graph、模型服务
仍需在目标环境分别复验。

## GLM DSA HiSparse 的 Mooncake 目的缓冲区选择

按 SGLang DAS `139b0439` 的 `send_kvcache` 处理 GLM DSA。Mooncake
根据 Decode 注册的全局层号选择 NextN 设备 KV 指针。Prefill 的 PP/CP
分片即使没有本地 NextN 条目，也能识别 Decode 侧的设备缓冲区。层号缺失、
数量与指针不符或缺少 draft 层时拒绝传输。

在 GLM-5.3 CT W4A8、DCP1/VP8 的四机 P/D 环境中，短请求和
6145-token 长请求完成生成。固定 Decode DP4 的冷缓存 A/B/A 实际重放，
两次 A 的输出 token 相同，B 的输出随输入改变。HiSparse 实际换入的
27 组抽样中，host 和 device 的 KV 字节一致。该验证使用 Plugin
`5e7442c1`、Adapter `db6e8c83` 和同一份修复文件。独立 release
组合的完整原生调用对照和性能对齐仍待验证。

## GDN SSM Replay

在 HCU `gfx936` 或 `gfx938` 的 Qwen GDN TP2、PP1 路径显式使用
`--enable-gdn-ssm-replay`，进程内可见的 HIP 设备须同构。启动检查要求显式开启 EAGLE 或 NEXTN 投机解码，
并指定 `--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`。
页大小为 64，状态布局要求每 rank 8 个 Q/K head、24 个 V head、维度 128，
FP32 SSM 和 BF16 Conv。该策略拥有 VERIFY 工作区，和已有 ReplaySSM 开关互斥。

三个 Triton 算子随插件打包，依次完成前处理、VERIFY 和融合提交。
开启 Radix 时，必须显式使用 `--mamba-radix-cache-strategy extra_buffer_lazy` 并开启 overlap。
使用 `--disable-radix-cache` 时，保留默认策略或显式选择 `no_buffer`，融合提交使用
`TRACK=False`，只写本轮接受前缀的 live 状态。

显存预算计入两部分及各自的一个 padding 槽。每个常驻槽每层
1,603,584 字节，每个 VERIFY 请求每层 127,360 字节，后者涵盖 FP32 K、δ、γ 和
六值 BF16 Conv 窗口。取消四步完整 SSM 快照。自动选择 Mamba 池容量时联合求解这两部分，
并发上限从每 worker 的 Mamba 槽位和 KV 容量共同确定。显式指定缓存槽位时仍检查预算。
预算使用 KV 上限生效前的请求上界，实际分配使用最终并发上限。

以 SGLang v0.5.22 的 `baa9bef` 和 plugin 的 `7c2e4db` 为验证基线。
使用真实 CLI 与运行时 Hook，覆盖 Radix 开启的 overlap、Radix 关闭、
无效 VERIFY 宽度、预算到池分配的字节对账及 KV 并发上限。
三个算子在 host-e gfx936 上对冻结的 HIP/Triton 参考链通过 16 项逐位验证，
Radix 开关各 8 项。专项 unittest 覆盖已有策略的 CLI 默认值以及 160 槽折算为
40 并发的预算。Linux 全量 unittest 与 release 基线有相同的 5 项错误。

清理前的 `13c69e9` 已在 host-d 的 Qwen3.8-27B INT8 TP2 Graph 服务完成六套
EvalScope 测试。KV 压测的 40 个请求各输入 40,320 token 并生成 7,168 token。
两次满池回退各涉及一个请求，两个请求都恢复，40 个请求全部完成。
清理后的算子验证在独立环境运行，整模型评测与回退压测沿用上述服务版本的记录。

PR #160 评审修订同步 release 基线 `cd0f9d5`。启动参数、模型和状态布局
不受支持时抛出 `ValueError`，设备不受支持或 Mamba/KV 显存不足时抛出
`RuntimeError`。这些校验在 `python -O` 下仍生效。启用已有 INT8 或 FP8
GDN forward 融合时，仅注册已选的融合包装，避免额外注册 Replay 包装。

本轮在普通与优化模式各通过 8 项 CPU 专项测试，覆盖 CLI、模型及设备准入、
状态布局和预算不足。使用替身依赖执行实际注册入口，验证 INT8、FP8 和
Replay 包装的选择，以及 Replay 关闭时调用原 forward。全量测试与 release
基线的 14 项环境错误一致。本轮硬件测试范围未覆盖 Triton kernel、设备分配和
整模型 Graph。

### 2026-12-02 gfx938 VERIFY 调优

按 VERIFY 输入张量的设备架构选择 launch 参数。`gfx938` 每个 CTA 使用 32 行、4 个 wave64，
`gfx936` 使用 8 行、1 个 wave64。此次设备准入扩展到同构 `gfx938`，仍需显式开启 replay。

此前在 host-c `gfx938` 上以 1350/875 MHz、48 层、CAP353 和 SCRATCH49 验证了同一份
VERIFY 源码。23 个 Graph batch 档的正反序对拍中，BF16 输出和 FP32 delta 逐位一致。
延迟的几何平均降幅为 13.74%，BS32 从 5.572 ms 降至 4.604 ms。
host-d `gfx936` 上 BS1/8/32/48 的 VERIFY 与原版逐位一致。使用原版 COMMIT 时，
host-e 的 Qwen3.8-27B Channel INT8 和 host-c 的 Qwen3.6-27B Channel FP8
分别通过 TP2、EAGLE 3/1/4、`extra_buffer_lazy` 的服务启动、实际生成和 replay 检查。

### 2026-12-02 COMMIT 去除 batch 特化

将 COMMIT grid 改为 `(tiles_per_request * batch, layers)`。由第一个 program ID 拆出请求和
tile，第二个 program ID 直接索引层。`batch` 仅用于设置 grid，`TRACK` 继续区分是否写 checkpoint。

host-d `gfx936` 锁频 1500/1800 MHz，host-c `gfx938` 锁频 1350/875 MHz。两边以
48 层、CAP353、SCRATCH65 对 BS1–64 每个整数做正反序 A/B 扫描。无 checkpoint 和全部写
checkpoint 两种模式的 FP32 SSM 与 BF16 Conv 写回均逐位一致。每种模式在每个架构上的
编译对象数均从 64 降到 1。热态 GPU Events 的延迟几何平均变化如下。

| 架构 | 无 checkpoint | 全部写 checkpoint |
| --- | ---: | ---: |
| `gfx936` | +0.13% | -0.08% |
| `gfx938` | +0.46% | +0.28% |

先前在 host-c 的 Qwen3.6-27B Channel FP8 TP2 服务中，以 C32、4096 输入、1024 输出
验证同一份 COMMIT 源码。首次遇到排空 batch 时，12 个编译对象减为 1 个。仅替换 COMMIT 的首波
吞吐从 830.8 升到 936.9 tok/s，叠加本节前述 VERIFY 调优后为 939.6 tok/s。

提交前确认两份 kernel 源码分别与实测版本逐字节一致。Windows 上普通与 `python -O` 模式各通过
10 项 replay 专项，覆盖设备准入、VERIFY 分派和不同 batch 的 COMMIT grid 与编译参数。
### 2026-12-06 Qwen4-35B-A3B TP2 ReplaySSM

Qwen4 TP2 的新增布局每 rank 为 8 个 Q/K head、16 个 V head、head dim 128，
Conv 为 4096 通道，SSM 状态为 FP32。启用时沿用
`--mamba-radix-cache-strategy extra_buffer_lazy --enable-gdn-ssm-replay`。
按实际 head 数分配 Log4 并计算缓存预算，GDN 提交后沿用现有 PLE 状态写回。
24 个 V head 的 Qwen3.5 布局继续使用原 launch 参数，Replay 仍需显式启用。

| gfx938 Qwen4 TP2 算子 | 按物理 Graph batch 选择 |
| --- | --- |
| FRONT | BS1–8 每个 CTA 处理两个位置。BS9 起处理四个位置，满足对齐且在 Torch Compile 外启用打包访问 |
| VERIFY | BS1–16 使用延迟归约的 32 行路径。BS17–39 使用普通 32 行，BS40 起使用 64 行，均为 4 个 wave64 |
| COMMIT | 每个 CTA 32 行、2 个 wave64，按实际请求数写回 |

算子来源为 `hcu_kernel` 的 [58356ff](https://github.com/Zhuwenbopro/hcu_kernel/commit/58356ff4fa37bd9cc97c66f778e5c959dbcaea0d)。
本分支专项测试在 Windows Python 3.14 普通和 `-O` 模式各通过 13 项，覆盖准入、缓存预算、分派及状态写回顺序。
L0 与离线导览快照通过。全量测试 275 项，和同环境 release 基线的 2 项失败、62 项错误、
37 项跳过名单一致。
先前 host-c gfx938 TP2 实验使用 BF16、FP8 E5M2 KV、EAGLE 3/1/4 和固定接受长度 3。
同输入的双 rank trace 各匹配 18 轮。与原始 `extra_buffer` + 原生 Triton VERIFY 相比，
Replay 在 C33–35 的相邻 GPU DRAFT 起点间隔缩短约 2.9%–3.4%（TP0 中位数）。
这组数字来自本次调优的实验部署，当前 release 提交的整套服务复测待执行。

#### gfx936 Qwen4 TP2 算子选路

`gfx936` 上仅对每 rank 16 个 V head 的 Qwen4 布局选择下表参数。BS 为物理 Graph batch。

| 算子 | BS | 参数 |
| --- | --- | --- |
| FRONT | 1–8 | 每个 CTA 处理 1 个位置 |
| FRONT | 9–16 | 每个 CTA 处理 2 个位置 |
| FRONT | 17–256 | 每个 CTA 处理 4 个位置。Conv 窗口按 4 字节对齐、权重按 8 字节对齐且位于 Torch Compile 外时使用打包访存 |
| FRONT | 257 起 | 每个 CTA 处理 4 个位置，使用通用访存 |
| VERIFY | 1–8 | 普通归约，每个 CTA 16 行、4 个 wave64 |
| VERIFY | 9 起 | 普通归约，每个 CTA 8 行、1 个 wave64 |

FRONT 各档为 2 个 wave64。打包条件不满足时沿用对应 batch 的位置分组与通用访存。

host-d GPU0 为 BW1000 `gfx936`，开放 80 个 CU，核心/HBM 锁频 1500/1800 MHz。
独立算子实验使用 Qwen4 TP2 的单 rank 布局、BF16 输入和 FP32 SSM、固定接受长度 3，
以 PR 原始提交 `9302de67` 的 `gfx936` 路径为对照，用 HIP Graph 和 GPU Events 计时。
下表的 30 层结果按每层单次算子调用归一化。

| 算子 | 测量范围 | 延迟下降（几何平均） | 代表点原版 → 调优 |
| --- | --- | ---: | --- |
| FRONT | 30 层，BS1–64 的 18 个代表点 | 25.1% | BS1 8.14 → 4.02 µs，BS32 13.60 → 11.74 µs |
| FRONT | 单层，BS1–256 逐点扫描 | 10.6% | |
| VERIFY | 30 层，BS1–8 逐点配对复测 | 21.3% | BS4 17.586 → 13.128 µs |

选路实验累计通过 1024 组候选与原 PR 路径的逐位对拍及 26 组边界用例。
最终采用的 VERIFY 小 batch 配置另在 BS1–17 逐点对拍，输出与 delta 均逐位一致。
VERIFY 与独立 HIP 参考的 FP32 delta 最大绝对差为 `2.38e-7`。将相同的 HIP delta 传给两个 COMMIT
实现时，14 组 FP32 SSM 和 BF16 Conv 写回逐位一致。

复核使用实验目录 `qwen4-replay-pr196-gfx936-20261206.BTw0yd` 下的 `routes-host-d.json`、
`model-summary/by_batch.csv`、`final-summary/by_batch.csv` 和 `retest-verify/sweep.csv`。
上述计时来自独立实验中的路由复扫。集成后直接调用插件的 FRONT、VERIFY launcher，
在同卡同频下对 BS1、8、9、16、17、32、64、128、255、256、257 做了逐位复验，
输出、Log4 和状态写回均与原 PR 路径一致。记录见该实验目录内的
`production-dispatch-jj043U/boundaries/checks.jsonl`。整套服务复测待执行。


## 2026-12-02 MiniMax CP Prefill 的多模态输入

在插件基线 `bfa2af8`、SGLang 0.5.23 和 BW1101 144 GiB 八卡 CP8EP8 下，
RealWorldQA 第 10 题输入 2,505 token，其中 2,255 是图像 token。服务在生成
8 个 token 后以 `stop` 结束，输出无法解析为选项。

SGLang 的 eager CP runner 通过 `prepare_cp_inputs` 在全序列上构造输入，随后
按 Zigzag 分片。MiniMax VL 缺少该方法时，runner 使用文本嵌入表处理图像占位
token。MiniMax CP 插件在模型构造后补齐这一方法，复用框架的 `prepare_mm_inputs`
填充图像嵌入，并传递模型要求的位置和流水线代理张量。已有的框架实现优先使用。

CPU 的 9 项 CP 回归通过。同一八卡服务切换输入准备逻辑后，第 10 题从
4 个乱码 token 变为正确选项 `A`，共生成 211 个 token 并正常结束。两组均为
2,505 输入 token 和零缓存命中。RealWorldQA 的整库分数需要在相同评测参数下单独复测。

## 2026-12-02 MiniMax MoE 路由的批次一致性

在 CP8EP8 的 AIME26 Q8 回放中，单请求和同批请求的第 4 层 MoE 输入一致。
FP32 路由投影的最大差异约为 `1.4e-6`，Top-K 专家 ID 一致，差异继续传入
BF16 专家结果。固定归约布局后，使用实际权重与已采集输入的第 4 层路由结果逐元素一致。

在 DP8EP8 的 rank 1 和 4 对照中，原路由的 30 个首 token 有 27 个 `answer`、
3 个 `factor`。固定归约布局的对照中，全部 30 个首 token 和 logprob 一致。
插件为支持的 gfx938 BF16 形状固定每个 Triton program 的行数，并用一次 launch
处理完整批次。真机对照和服务复验显式使用了 `SGLANG_MINIMAX_BATCH_INVARIANT_ROUTER=1`。
插件缺省为 `0`。启动注册回归覆盖缺省、显式 `1` 和显式 `0` 分别搭配原 GEMV 开关的六种
组合，逐项检查注册目标和绑定参数。[配置说明](configuration.md#minimax-moe-路由精度回放)

## 2026-12-03 Qwen GDN LoRA 0.5.22 回移

宿主基线为 SGLang v0.5.22 `baa9befa3815`，Plugin 基线为 `7bc6d7a7a11d`。本次迁移来源为飞书部署文档中的 `qwen35-gdn-lora-backport.patch`，SHA256 为 `542c2ae76eca3411b5d2662715a7ed6e57a16a475b4b825dc8c5b026e0c7fb35`。

Qwen 模型插件注册时为 LoRA 加载接入分组 `in_proj_qkv` 与 `in_proj_z` 的四切片布局，以及 `in_proj_b` 与 `in_proj_a` 的双切片布局。已有的分离 Q/K/V/Z 和预融合 QKVZ 继续由 SGLang 处理。`in_proj_ba` 复用框架的 LoRA 缓冲区及其 attention TP 分片规则。识别到安装包已经带有飞书补丁的 `_normalize_in_proj_ba` 时，保留安装包的归一化，避免重复展开 LoRA A。

从干净的 0.5.22 环境启用插件即可使用上述权重布局。读取 PEFT 配置时，插件把 `checkpoint-295` 的 `^(model\.language_model(?=\.).*\.(a|b|c))$` 形式展开为模块列表，保留原始配置。启动推导、显式目标子集检查和热加载容量检查共用展开后的列表。原有列表和 `all-linear`、`all` 仍由 SGLang 处理。可在 `--lora-paths` 使用原始 `checkpoint-295` 目录。`--lora-target-modules` 接受空格分隔的模块名，新增可选项为 `in_proj_qkvz`、`in_proj_ba` 与 `out_proj`。

在 host-d 的 SGLang 0.5.22 环境使用独立 Python 进程运行 `tests/runtime/qwen_gdn_lora_cpu.py`。原始权重回移的三项用例在插件和飞书附件上均通过，覆盖 A/B 张量、模块识别和 attention TP 缓冲区。后续补充磁盘和字典配置、12 项展开、目标子集与热加载容量检查、错误输入和参数解析用例。

合入候选基于 `release/sglang_v0.5.22` 的 `823310c13986`。该基线上的 L0、导览快照及 6 项 LoRA 定向测试通过。host-d 容器上的 269 项单测在候选和基线均有 3 个失败、5 个错误、17 项跳过，失败项一致。以 SGLang 0.5.22、HCU Adapter `99df3d`、gfx936 TP2 和 Triton LoRA 复验 Qwen3.6-27B Channel INT8 的 eager 首 token 前向。两个适配器共用同一份合成权重，两张卡均将 `in_proj_qkvz` 与 `in_proj_ba` 加载到 LoRA 缓冲区。三条提示词共完成 27 个请求，每条在 16–17 个相同 token ID 上比较 logprobs，列表版与正则版最大绝对差均为 0，相对基座的最大绝对差为 0.328–0.638。本次使用合成 GDN 权重，真实 `checkpoint-295`、Graph 和 MTP 尚未验收。

## 2026-12-04 Diffusion 在线 FP8 权重粒度与计算分发

在 SGLang v0.5.22 `baa9befa38` 和 adapter `a3c8ead` 上，按配置在普通在线
FP8 Linear 加载时量化 E4M3FN 权重。`auto` 和 `per_channel` 保存 FP32
`[N,1]` 权重 scale，`per_tensor` 保存 FP32 标量 scale。`stock` 交给框架选择。
加载使用 PyTorch 的归约和 dtype 转换。

前向使用 `_supports_fp8(device)` 的缓存结果选择计算路径。FP8 路线按 token
量化激活，按权重粒度和输入契约选 LightOp 或 PyTorch rowwise scaled MM。
W8A16 路线以原 BF16/FP16 激活和反量化后的权重执行 `F.linear`。
已选算子的错误直接传播。完整配置见 [FP8 配置](configuration.md#diffusion-在线-fp8-权重粒度)。

此前的 Qwen-Image-2.1 单卡 BW1100 验证使用 eager、默认 Attention、1024×1024、
40 steps、CFG=1、batch 1，五组相同 prompt/seed。排除预热后的平均客户端时间
依次为 BF16 12.890 s、逐张量 FP8 9.691 s、逐通道 FP8 9.616 s、逐通道 W8A16
13.694 s。三条量化路线相对 BF16 的平均 RGB PSNR 分别为 24.63、25.50、27.64 dB。
模型基准中使用了独立构建的 channelwise 扩展，W8A16 由测试程序在 gfx938 上
模拟设备能力触发。此前单层 W8A16 的 BF16/FP16 输出与显式反量化后调用
`F.linear` 的参考逐位相同。

本次候选在 BW1100 上验证了两条原生 FP8 路线共用同一份设备探针缓存，
并用能力覆盖验证了 W8A16。使用单独重编译的 LightOp 扩展通过原生算子专项
22 项（含 Graph replay）。插件 CPU 定向测试 32 项通过、1 项跳过、
7 个子用例通过。整模型、其他架构和完整 LightOp wheel 尚未复验。

调整默认值后，在 BW1100 上以未设置权重粒度变量的配置通过单层加载和原生
channelwise GEMM 数值检查。CPU 定向测试 33 项通过、1 项跳过、
12 个子用例通过。

将量化方案和计算分发独立后，在 BW1100 上分别用逐通道和逐张量权重验证
LightOp 与 PyTorch 的 FP8 数值对照。通过覆盖能力结果验证两种粒度的 W8A16，
输出与显式反量化后调用 `F.linear` 逐位相同。CPU 定向测试 34 项通过、
1 项跳过、11 个子用例通过。整模型尚未复验。


## 2026-12-08 PD aux 单发送者（默认关闭）

CP8 的 PD prefill 下，`MooncakeKVManager.send_aux` 让每个 CP rank 各写一遍 aux。
GLM-5.2 的 trace 显示同一 room 的 8 个 rank 写向完全相同的 10 段目标地址，单请求
即 80 条 RDMA WRITE 落在同一个 slot 上，多个 DMA 引擎竞争同一 cacheline。

上游 `_should_skip_cp_replicated_state_transfer` 已对 CP 复制的 state 采用「只让
rank 0 发送」，aux 没有同等处理。插件新增 AROUND hook，在 `send_aux` 入口复用该
判据：非 0 号 CP rank 直接返回 0，返回语义与上游 `_transfer_data` 一致。TCP aux
路径，以及 layer-split、cp-tp 共享、page-sharded KV、HCU sharded KDA state 保持
原有发送。

开关 `SGLANG_HCU_PD_AUX_SINGLE_SENDER` 缺省为 `0`，需显式开启。5 项单测与 L0 门禁
通过；真实服务的写者计数、精度与性能复验未执行，见
[验证记录](pd-aux-single-sender-validation-20261208.md)。

## 2026-12-08 Qwen4-35B BF16 PLE 主机内存分配

基于 `release/sglang_v0.5.22` 的 `80f4621`。启动进程前手动执行
`export HSA_USERPTR_FOR_PAGED_MEM=0`，并沿用 `--ple-offload-embedding`。
该变量由 HSA 在进程级读取，Plugin 和 Adapter 均不代设。Plugin 仅在
Qwen4-35B-A3B 的 BF16 ngram 表构造时改变分配策略。其他模型的分配代码保持原样。

`hcu_sglang/models/qwen/ple.py` 根据文本配置识别正式权重和 model-view。
从 meta 占位权重直接创建 `torch.empty(..., device="cpu", pin_memory=True)`，
随后由原加载器写入权重。未设置变量、值非 `0` 或 `SGLANG_PLE_PIN_MEMORY=off`
时沿用普通 CPU 表和 hostRegister。分配遇到 OOM 时记录告警并回退到这条路径，
此时表仍可能使用 USERPTR。映射、权重加载、Graph gather 和 INT8/FP8 路径不变。

在 gfx936、PyTorch 2.13.0 和原版 Adapter `68487b3` 上，跟踪 HIP 和 KFD 分配。
64 MiB 普通 CPU 张量调用 `.pin_memory()` 后得到新地址，128 MiB 直接分配的
张量也调用了 `hipHostMalloc`。两种写法在变量为 `0` 时均得到 GTT，为 `1`
时均得到 USERPTR，两种内存的 `is_pinned()` 都为真。meta 张量不能直接 pin。

`tests/runtime/qwen4_ple_prefetch.py` 新增 11 项，覆盖环境变量、模型匹配、
meta 构造、OOM 回退、权重加载器绑定和分片内外的读取。与 PLE probe、activation
合跑时，修改前 14 项通过，修改后 25 项通过。两次相同的 5 项 activation 失败：
当前镜像中 SGLang 的 `_short_conv` 与 Plugin 的源码指纹不匹配。

全尺寸探针使用 model-view 配置和 SGLang 的词表分片构造器，提供 TP2 的逻辑
rank 和预分配输出，跳过进程组和整模加载。每个 BF16 分片形状为
`[80001792, 128]`，有效大小约 19.07 GiB，PyTorch 向 HIP 申请了 32 GiB。
单进程切卡时，默认捕获流在第二张卡上仍指向第一张卡，变更输入后读到旧结果。
仅用 PyTorch 加法即可复现，显式为每张卡指定本卡捕获流后两卡均正确。
按每卡一个独立进程复测，两块表均为 GTT，未触发大表 hostRegister。
每个进程写入首、中、末三行，改变两次索引顺序后 Graph 回放均与预期逐位一致。
未重启线上服务，未验证整模生成、吞吐和秒级停顿是否消失。

## 2026-12-06 Qwen4 正式 checkpoint 与 QSA 多行验证

基于 release/sglang_v0.5.22 的 2859f07，使用 SGLang v0.5.22 官方
baa9befa3815。插件从原始 Qwen4-35B-A3B 的 qwen4_moe 配置构建
Qwen4ExpConfig，保留来源模型类型。Flash-Next BF16 配方识别其原有
checkpoint，带 Qwen4 来源标识的配置沿用显式 TP 参数。

主 attention 的 K、V 在投影与 RoPE 后、缓存写入前走 FP4 舍入。KV
存储格式继续由启动参数选择。已有原生 FP4 实现的框架继续运行原实现。
聚合部署在旧版 QSA 上按验证行数扩展 pending ring，并将同一槽距用于
索引、eager metadata 和 Graph capture/replay。MTP 3/1/4 时槽数为 8。
源码来源见 [QSA 来源清单](../tests/contracts/qwen4_qsa_mtp_sources.json)。

host-c gfx938、DTK 26.10 实测使用 20261205-2238 镜像，加载原始 checkpoint。
配置为 TP2 / EP1、BF16 权重、FP8 E5M2 KV、EAGLE 3/1/4、extra_buffer、
PLE offload、73,728 上下文和 294,912 token KV 池。两个 rank 均报告
torch.float8_e5m2 和八槽状态环，并完成 breakable Prefill Graph 与
BS48 VERIFY Graph 捕获。原生和 OpenAI 文本请求均正确回答 391。
3,898 token 的检索请求正确返回 48217，均正常停止。自然 MTP 在另一条
40-token 输出中执行 10 轮 VERIFY，接受 29/30 个 draft token。
48 条短请求均生成 64 token，17 步命中 BS48 Graph。

原装镜像的 Adapter 在 gfx938 Prefill Graph 捕获中请求 67,584 B LDS，
超过 65,536 B 上限。验证容器沿用既有的 Adapter 局部修复，将 QSA
prefill 的 gfx936 LDS 保护扩展到 gfx938。Plugin 候选代码保持相同，
SGLang 核心沿用镜像原装文件。启动使用 checkpoint 自带的
tokenizer-compat/chat_template.jinja。源码哈希、启动参数、服务日志、
原始请求和响应保存在验证目录。

配置及 FP4 定向测试 31 项通过，容器内 QSA 状态环专项 5 项通过。
Windows unittest 全量与固定基线的 2 项失败、62 项错误及 37 项跳过一致。
本次验证覆盖单节点聚合部署及文本生成。跨节点 P/D、多模态、全量准确率
及性能留待独立验证。

## 2026-12-17 Qwen4 正式 checkpoint 移植到 SGLang 1.0.0 发版线

基于 `release/sglang_v1.0.0` 的 `49f9c3d`，上游 v1.0.0 为 `168f85b3`。正式权重
`Qwen/Qwen4-35B-A3B`（`model_type: qwen4_moe`）在这条线上无法启动：`qwen4_moe`
别名、`slimquant_w8a8` 转换、KV FP4 回环和 QSA MTP pending 环此前只存在于
`release/sglang_v0.5.22`。owner 于 2026-12-17 决定正式权重纳入 1.0.0。本次从
0.5.22 线挑入 `932d32a`（#213）、`8da175a`（#197）和 `0f61fa0`，保留原作者；
`perf(qwen4)` 各笔、`recipes.py` 和 `launch_configs/` 不随带，优化点进 main。

与 0.5.22 的差异有三处。`HfModelConfigParser.parse` 位于
`sglang.srt.hf_transformers.config`，配置钩子随之迁移；`fake_quant_compressed_kv`
位于 `sglang.kernels.ops.quantization.fp4_fake_quant`，导入时保留 0.5.22 的路径
回退；[QSA 来源清单](../tests/contracts/qwen4_qsa_mtp_sources.json) 按上游 v1.0.0
的 `graph_metadata.py`、`qsa_kv_pool.py` 和 `metadata.py` 记录哈希，2 个目标文件、
3 个来源文件和许可证哈希均已对账。清单本身不由单测读取。

adapter-das #152 把 `mapped_host_dtk`、`hcu_env` 和 `lightop_metadata` 挪到
`hcu_adapter.infra`，1.0.0 线的 adapter 只在新路径提供。`ple.py` 的 5 处、
`layer_split_pipeline.py`、`detection.py` 和 `hisparse_host_registration.py` 改为
经 `hcu_sglang/utils/adapter_modules.py` 解析：先取当前名，模块缺失才回退旧名，
模块存在但自身导入失败时原样抛出。本树全部 `hcu_adapter` 导入在 adapter 的
`release/sglang_v1.0.0` 和 `main` 上均可解析（静态审计）。

在回归镜像 `sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-20261215-1815` 的 CPU 容器内
（host-c，本树优先于镜像内插件），`tests/test_qwen4_ple_mapped_host.py` 4 项、
`tests/runtime/qwen4_ple_prefetch.py` 10 项通过、5 项因无卡跳过、
`tests/runtime/test_qwen4_released_config.py` 6 项、`tests/test_qwen4_kv_fp4.py`
2 项（7 个子测试）、`tests/runtime/test_qwen4_qsa_pending_ring.py` 5 项、
`tests/test_adapter_modules.py` 6 项通过。L0 通过（1109 个 Python 文件）。

真卡验证在 host-f 的 gpu6、gpu7 上进行（镜像同上，修复树优先于镜像内插件）。
`tests/runtime/qwen4_ple_prefetch.py` 带 `HCU_PLUGIN_RUN_GPU_TESTS=1`：在只含 #290 的
树上 2 项通过、2 项失败（两条 live graph 用例报 `No module named
'hcu_adapter.mapped_host_dtk'`），在含本次改动的树上 15 项通过。
`tests/runtime/test_qwen4_qsa_pending_ring.py` 5 项通过。镜像的 adapter 只在
`hcu_adapter.infra` 下提供该模块。

发布版权重按 dashhub-143 参数启动（TP2、EAGLE 3/1/4、FP8 E4M3 KV、PLE offload、
`HSA_USERPTR_FOR_PAGED_MEM=0`）：已越过 `KeyError: 'qwen4_moe'`，配置被别名到
`qwen4_exp`（日志 `Setting page size to 64 for compressed QSA`）。此后暴露两处，
都是本线对上游 v1.0.0 的适配欠账。其一，`hcu_sglang/mem_cache/gdn_ssm_replay.py`
的启动校验读取 v1.0.0 已删除的 `enable_dp_attention`，凡带 `--enable-gdn-ssm-replay`
的启动都停在 `resolve_once`；`current_dsa/dcp.py` 与 `layers/attention/hisparse.py`
读取同样已被删除的 `enable_pdmux`。三处改为按宿主有的名字读取，各带回归测试；上游
v0.5.22 有而 v1.0.0 没有的 12 个 ServerArgs 字段，本树已不再访问。其二，修后进入
模型构建，`Load weight begin` 之后停在 `hcu_sglang/layers/moe/topk_source.py:846`：
`TypeError: TopKConfig.__init__() got an unexpected keyword argument
'num_fused_shared_experts'`。`hcu_sglang/layers/moe/routing.py` 在 HCU 上无条件用这份
拷贝替换上游的 `TopK.__init__`、`forward_cuda`、`select_experts` 等，拷贝的底是上游
v0.5.22 的 `topk.py`；v1.0.0 把 `TopKConfig.num_fused_shared_experts` 换成了
`shared_experts`，并新增 `runner_backend`、`routing_method_type`、`layer_id`。按函数
比对，拷贝所替换的 12 个函数里有 10 个上游与 HCU 两侧都改过。这一处未修：发布版权重
没有加载成功；同一钩子对所有 MoE 模型生效，按代码路径它们都会停在这里，真卡上只在
Qwen4-35B-A3B 观察到。

本线首个请求路径仍停在 `hcu_sglang/prefill_admission.py:433`（见 #290），整模生成、
吞吐和精度均未验证。对比报告中 dashhub 配方使用的 `--enable-dp-attention` 与
`--disable-cuda-graph` 在 SGLang 1.0 已改名，由配方负责人处理。

## 2026-12-17 路由拷贝对齐 SGLang 1.0.0

基于 `release/sglang_v1.0.0` 的 `e356301`，上游 v1.0.0 为 `168f85b3`。上一章留下的断点：
`hcu_sglang/layers/moe/routing.py` 在 HCU 上把 `topk_source.py`、`hash_topk_source.py`
的 12 个属性挂到上游路由模块上，拷贝的底是上游 v0.5.22 的 `topk.py`、`hash_topk.py`，
在 1.0.0 镜像上 MoE 模型停在模型构建（`TypeError: TopKConfig.__init__() got an
unexpected keyword argument 'num_fused_shared_experts'`）。本次以 v1.0.0 的两个文件为底，
把 HCU 相对 v0.5.22 的改动逐函数搬过来，整文件替换拷贝；`routing.py` 只改一处目标名。
12 个被替换的属性里有 10 个上游与 HCU 两侧都改过。

逐行合并会留下四处文本合得上、语义已经坏了的地方，都改为以 v1.0.0 的函数文本重建：

- `TopK.__init__`：模拟均衡（`SGLANG_SIMULATED_EXPERT_BALANCE`）的校验读 waterfill
  开关，v1.0.0 把这个开关挪到 `get_model().shared_experts` 之后一行才赋值。
- `_post_process_topk_ids`、`select_experts`：v1.0.0 把局部变量 `num_fused_shared_experts`
  改名为 `num_shared_topk_slots`，HCU 行按新名跟随。
- `precomputed_topk_postprocess_is_noop` 改名为 `can_postprocess_precomputed_topk`，钩子
  目标与[来源对齐清单](../tests/contracts/hcu_source_alignment_targets.json) 同步；HCU 对
  它的附加条件（模拟均衡开启时返回 False）保留。
- `select_experts` 经局部别名 `_biased_topk` 调用四个后端实现：HCU 行里这个调用的关键字
  一并跟了局部变量的新名，被调函数的形参却仍叫 `num_fused_shared_experts`，真卡上
  `routing_gpu` 3 项红（`TypeError: … unexpected keyword argument 'num_shared_topk_slots'`）。
  关键字保持被调函数的形参名；对账测试为此加一项（见下）。

有意丢弃的只有三条 `ImportError` 包装，它们包着的 `trtllm_lora_temp`、JIT Kimi 融合门和
`eplb_map_record_fused` 在 v1.0.0 的这些路径上已不再到达。`TopKConfig`、
`StandardTopKOutput` 等类型不再在拷贝里定义，改为从上游模块取别名（`TopKConfig =
N.TopKConfig`），路由输出类型只此一份。

审计按行多重集合比对：`topk_source.py` 3255 行（v1.0.0 上游 2678 行），HCU 增量
+754/−151 行全部在，缺的 7 行即上面三条包装；上游 v1.0.0 新增行缺 24 行，是类型定义换成
别名、CUDA 分支的 LP 段换成 HCU 变体；上游已删行回流 0；拷贝相对 v1.0.0 上游 +732/−155 行。
`hash_topk_source.py` 343 行（上游 296 行），对上游的差恰好是 HCU 增量 +58/−11。两份拷贝读取而未绑定的名字 0、
v1.0.0 已没有的导入 0、调用关键字越界 0、读取 v1.0.0 没有的 `TopKConfig` 字段 0。
`multimodal/dsv41/vl_routing.py` 从拷贝导入 7 个名字、按关键字调用 `_post_process_topk_ids`，
均仍在且签名未变（静态核对，DSV4.1 未运行）。

测试三部分。`tests/test_topk_source_parity.py`（新增）只读已安装的上游源码、不导入：
拷贝与上游共有的函数签名一致，只多出 HCU 自己带默认值的参数；`TopKConfig` 只用上游有的
字段构造和读取；12 个挂钩目标上游与拷贝都有且已声明；无未绑定名；拷贝调用自己的函数时
（含经局部别名的调用）只传被调函数收下的关键字和位置参数。以 v1.0.0 源码为准，旧拷贝 8 项
里 5 项红，新拷贝 8 项通过。`tests/runtime/routing_cpu.py`、`routing_gpu.py`
随 v1.0.0 的接口改写：共享专家布局取自 `get_model().shared_experts`，`HashTopK` 的 topk
只数路由专家，`is_draft` 取代范围开关。`tests/runtime/topk_differential_gpu.py`（新增）：
同一批输入分别走上游函数和挂钩后的模块，选中的专家及权重须一致。上游参照在挂钩前取自
已安装模块并存进容器（`HookRegistry` 会把仍持有被替换函数的模块属性一并改写，`reset()`
不还原），跑参照时把 12 个上游属性放回原位——上游 `TopK.forward_cuda` 按模块全局名调
`select_experts`，不还原比的是拷贝对拷贝。上游自己的内核路径在这块卡上跑不了的用例按
跳过处理并写明报错，不计为通过。

真卡（host-c，BW1100 两张卡，1.0.0 回归镜像，本树优先于镜像内的插件）：

| 轮 | 树 | 结果 |
|---|---|---|
| q4g1 | 发版线 + 重建的拷贝（差分测试修正前） | 对账 8 过；`routing_cpu` 7 过；`routing_gpu` 8 过；差分 6 过 2 败；填充 2 过；DSV4 算子 6 过；负载感知流水 2 过 |
| q4h1 | 同上 + 差分测试两处修正 | 差分 8 过、0 跳过：上游参照在卡上实际跑通 |
| q4g1 对照 | 发版线原拷贝跑同一批新测试 | `routing_cpu` 4 败 3 过；`routing_gpu` 7 败 1 过；差分在收集期即错（`module 'sglang.srt.layers.moe.topk' has no attribute 'precomputed_topk_postprocess_is_noop'`） |

差分的两处修正都在测试里：`HashTopK` 取错了模块；"挂钩前取到的上游函数"这条守卫按函数名
判断，被 torch.compile 包装过的函数换了名字，改为按所在文件判断。

整模型两轮。发布版权重的 Qwen4-35B-A3B（dashhub-143 参数，TP2）越过模型构建与权重加载
（`Load weight end`，34.43 GB），此后停在另一份拷贝，见下一章。图捕获下的运行另用 4 层、
8 专家、top-2 的 Qwen3MoE 小配置（随机权重，`--load-format dummy`）验证：模型构建、prefill
图捕获 42 档（122 s）、decode 图捕获 bs 1–48、`Application startup complete` 均完成；就绪后
调度器第一轮即停在本线既有的终点 `hcu_sglang/prefill_admission.py:433`（#290 已记），
整模生成、吞吐与精度仍未验证。

未覆盖：[来源对齐清单](../tests/contracts/hcu_source_alignment_targets.json) 的 `official_sha`
仍记上游 v0.5.22（`baa9befa`），清单本身没有对 1.0.0 重出；main 上的两份拷贝仍是 v0.5.22
版，随 1.0.0 适配挑回 main 时带上这一章的拷贝与测试。

## 2026-12-17 Mamba 池拷贝对齐 SGLang 1.0.0

上一章的发布版权重越过模型构建后停在 `hcu_sglang/mem_cache/mamba_pool.py:536`：
`TypeError: __init__() got an unexpected keyword argument 'replayssm_request_ring'`。
`mamba_pool.py` 在 HCU 上用自己的 `MambaPool.__init__`、`_should_fuse_slot_ops`、
`conv_window_dedup_enabled` 盖住上游的同名函数（以 `types.FunctionType` 绑进上游模块的
命名空间执行），构造函数的底是上游 v0.5.22；v1.0.0 加了 `replayssm_request_ring`、
`allocate_intermediate_ssm` 两个参数，并设 `self.replayssm_request_ring` 供注意力后端读。

做法同上一章：以 v1.0.0 的构造函数为底，把 HCU 相对 v0.5.22 的 8 处改动（GDN SSM 重放、
HCU 的 KDA 重放路径）搬过来，脚本逐处精确替换，每处必须恰好命中一次。对拷贝 +43/−16 行，
恰是上游两个 tag 之间的改动量；HCU 增量合并前后都是 +37/−5，没有丢行。两侧改到同一行的
只有一处——逐 draft 的中间态 SSM 缓存开关，GDN 重放开启或调用方不分配时都不分配——取并集。
另两个函数上游在两个 tag 之间没有变化。

`tests/test_mamba_pool_source_parity.py`（新增）同样只读已安装的上游源码、不导入：模块里的
三份拷贝签名与上游一致；构造函数设到 `self` 上的属性不缺上游的任何一项（只对签名的话，
属性没设会晚一步才在注意力后端里炸）；三个挂钩目标在来源对齐清单里。1.0.0 镜像上旧拷贝
2 败 1 过，新拷贝 3 过。发布版权重的 Qwen4-35B-A3B 越过池构造（`Mamba Cache is allocated.
max_mamba_cache_size: 705`，GDN 重放下中间态缓存 0.00 GB；`KV Cache is allocated`）。
上游 v1.0.0 两个新参数背后的 ReplaySSM 路径、HCU 的 KDA 重放路径没有运行。

下一处断点没有修：`hcu_sglang/layers/attention/linear/kda_backend.py:1231` 读
`pool.mamba_translate_is_fusable`，这是上游 v0.5.22 `HybridReqToTokenPool` 的属性，v1.0.0
已删。插件的线性注意力后端是上游方法级的整套拷贝（该文件 2200 行），上游
`layers/attention/linear/` 在两个 tag 之间改了 21 个文件、+2129/−358 行，属于 fork 特性对
v1.0.0 的语义适配，与 `prefill_admission.py:433` 同类。混合线性注意力的模型（发布版权重的
Qwen4-35B-A3B、Qwen3.5/3.6-35B-A3B、Qwen3.8-Flash-Next）在这条线上都停在注意力后端初始化，
到不了图捕获。

顺带做了一次签名审计（本机，只读两个 tag 的源码，脚本不入仓）：来源对齐清单的 890 个
挂钩目标里，对 v1.0.0 签名未变 649、已变 113、上游已删 28，另有 100 个在 v0.5.22 上也解析
不到（条件定义或别名导出的名字）。已删的 28 个里 17 个出现在启动日志的 `skipped 29 hook
target(s) absent in this SGLang build` 中。已变与已删的 141 个里只有 53 个能在字面量写目标名
的 `HookRegistry.register` 调用里对上钩子类型（AROUND 31、REPLACE 20、AFTER 4），其余经
循环拼接登记，静态对不上。字面量登记的 REPLACE 里有 4 个替换函数缺上游 v1.0.0 的参数：
`PrefillBootstrapQueue.__init__`（`draft_kv_ring`）、
`SchedulerDisaggregationPrefillMixin.maybe_send_cached_prefix_chunk`（`allow_send`）、
`DeepEPDispatcher.__init__`（`runner_backend`）、`BufferModePipeline.__init__`（第二个位置
参数改名，另加 `further_window_components`）。这四处都没有动：PD 分离、DeepEP、SWA 三条
路径本轮验证不了，签名之外是否还有属性级的漂移也没有查。

## 2026-12-17 Qwen3-8B 单卡适配

- 基线：Plugin e356301、Adapter 5055932、镜像 SGLang 1.0.0。适配 Qwen3 构造参数与 QK Norm/RoPE；按上游接口保留新版缓存匹配、调度、ForwardBatch 初始化及 ScheduleBatch.copy。同步 FA 内核注册与查询参数、Prefill Graph 回放参数。
- BW1100 单卡 BF16、TP1、page size 64、Triton、关闭 Prefill Graph，保留 Decode Graph 和前缀缓存。源码调试显式设置 HCU_USE_INSTALLED_NATIVE=1 复用镜像扩展。短请求 4/4，重复 208-token 请求 2/2（第二次缓存 192 token），4 并发共享前缀算术 16/16，随后 /health 200。
- 首轮遗留（后续见下）：FA3 路径出现过分页内核 VMFault 或重复输出；Triton 开启 Prefill Graph 时重复前缀曾触发 VMFault。以上仅为功能冒烟，不代表正式精度、性能、多卡或全量 CI 通过。

### 同日复验：Qwen3-8B FA3 与 Breakable Prefill Graph

- 1.0 按 `_fa_kernels` 分派。为两种布局绑定 HCU 的 v3 接口，保留其他版本；标准 BSHD 实机验证，BHSD 仅接口测试。
- 旧 runner 仅设置插件自己的图上下文，上游 RadixAttention 无法据此选择图断点。新版在保留插件上下文的同时进入上游 `_prefill_forward_context`，由上游管理实时请求与有效 token 范围。旧接口分支保留。
- BW1100 单卡 BF16、TP1、page size 64：先关闭 Prefill Graph 验证 HCU FA，再启用 Prefill/Decode Graph 与 Radix Cache。跟踪记录 `fa_varlen_bshd`；短请求 4/4，重复前缀 2/2（命中 192 token 且图回放开启），4 并发 16/16，64 至 2048 六组边界前后各两次 36/36，健康检查 200，无 VMFault。FA 接口 6 项及图上下文 1 项通过。未覆盖其他模型、多卡、量化、全量 CI，未复测 Triton 开启 Prefill Graph。

## 2026-12-17 Qwen3 MoE、双卡与图文回归

- 首轮验证基于 e356301，临时保留上游共享专家路由，避免向新版 TopKConfig 传入 num_fused_shared_experts。发布分支已通过 #296 更新路由实现，本次集成保留 56d5f06 的路由和测试，不再提交临时绕行。
- `layers/attention/flashattention_backend.py`：HCU FA3 + FP8 KV 路径无 out 时可能返回 BF16，导致 FP16 o_proj 在 decode 捕获时失败。按量化前的 Q 类型恢复 FP16 输出，不转换 LSE。增加 FA3 分派、图上下文与输出类型回归测试。
- BW1100 96 GiB，镜像 SGLang 1.0.0，FA3，page size 64。Qwen3-30B-A3B TP1 FP16、Qwen3-32B TP2 BF16 均用 E4M3 KV、默认 scale 1.0；各 13 个基础/前缀/并发和 36 个跨页边界请求通过，Prefill/Decode Graph 开启。Qwen3-VL-4B-Instruct BF16 TP1 15/15，含红蓝纯色图片，运行时未开启 Prefill Graph。三者健康检查 200。FA 接口 7 项、路由定向 2 项通过。
- 验证范围不含 VL TP4、复杂视觉、其他 MoE 架构、正式精度与性能；不是全量 CI。复现记录在容器 debug/20261217-models。
- 集成复测：保留 #296 路由后，Qwen3-30B-A3B 使用相同配置重启，基础与并发 13/13、跨页 36/36，健康检查 200。其余模型的结果来自集成前。

## Kimi K2.7 Code：HCU 自动选择 W4A16 MoE

SGLang 1.0 的 TopK 从模型配置计算共享槽，DeepSeek V2 路由只传路由专家数并绑定专家后端。MLA 初始化同步 CP decode 的延迟归约配置。HCU 以 CUDA 平台语义运行时，compressed-tensors 的自动分支可能选择 CUDA Marlin。插件复用上游 Triton 支持判定，仅对 pack-quantized、无输入量化的静态对称 INT4 分组权重（32/128、无 actorder）在 auto 下选择 WNA16 Triton；保留显式选择和原 W4A8 路由。

验证：BW1100 TP2 使用真实前两层权重，显式 Triton 和 auto 均完成加载；运行 compressed_w4a8_int8 的分组路由、未命中回退及 W4A8 选择测试，3 项通过。另在 8×96 GiB BW1100 完成 61 层 TP8 加载、预热和两条对话冒烟验证（FP8 KV、关闭图模式）。未覆盖全模型精度、性能及分布式专家并行。

## 2026-12-18 默认请求路径与线性注意力一族对齐 SGLang 1.0.0

基于 `release/sglang_v1.0.0` 的 `f81ea10`，上游 v1.0.0 为 `168f85b3`，回归镜像
`sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-20261215-1815`。上一章留下两处断点：`hcu_sglang/prefill_admission.py:433`
（调度器第一轮即停）与 `hcu_sglang/layers/attention/linear/kda_backend.py:1231`（读上游 v1.0.0 已删的
`pool.mamba_translate_is_fusable`）。根因相同：插件在这些地方持有上游 v0.5.22 的方法级整套拷贝加 HCU 行，上游在
两个 tag 之间把其中一部分收编进了主线，另一部分改了签名和读的属性。十笔提交逐族处理，两种做法：

- 宿主能力门：上游 v1.0.0 已经带着 HCU 当初加的那组行为时，插件不再安装自己的拷贝，用宿主的。门按宿主类上的
  一组方法名判断（缺一个都不算），v0.5.22 宿主照旧。
- 三路合并重建：拷贝、v0.5.22 宿主、v1.0.0 宿主逐函数比对，以 v1.0.0 的函数文本为底，把 HCU 相对 v0.5.22 的
  增量搬过去；三方相同的覆盖不再声明和绑定。每族配一份对账测试：拷贝是宿主方法加声明的 HCU 行、仍收下宿主的
  每个参数、登记的恰是声明的、拷贝读的全局名都有绑定。

| 族 | 文件 | v1.0.0 上的断点（带卡实测） | 做法 | 留下的 |
|---|---|---|---|---|
| PrefillAdder / check_prefill | `prefill_admission.py`、`prefill_memory_budget.py` | 第一个请求 `add_one_req`：`AttributeError: _mamba_gap_budget_for_req` | 能力门，三个方法名 | 两份拷贝都不装 |
| ScheduleBatch 回放 | `prefill_graph_sync.py` | — | 六个方法重建 | mamba 轨迹位置经 `_gather_mamba_track_indices` 在设备上取；`convert_decode_to_extend` 与宿主相同，不装 |
| ForwardBatch | `forward_batch.py` | `init_new` 不收 `input_ids_from_graph` | 八个方法重建 | 迭代计划经 `model_runner.runner_ids` 绑定；CP token counts、PD hidden capture、encoder SWA replay rows、Qwen4 compact prefill 保留；`logical_forward_mode` 宿主已有同款，不装 |
| Prefill 图运行器 | `prefill_graph_runner.py` | 回放读 `ForwardBatch.kv_loc_plan` | 13 个覆盖三路合并 | 9 个与宿主相同不装，文件 1311 → 614 行；留 `__init__`、`_configure_cp_bcg_capture`、`_execute_body_capture`、`_trim_logits_output`，不覆盖 `_prefill_forward_context` |
| 线性注意力后端（KDA / GDN / 混合） | `linear/kda_backend.py`、`gdn_source.py`、`gdn_commit.py`、`kda_replayssm.py`、`speculative_kda.py` | 注意力后端初始化 `kda_backend.py:1231` | 17 个拷贝重建 | 4 个与宿主相同不装；层状态经 `state_layer_cache(layer_id)`；MTP 提交收 `state_slots`；HCU 的 KDA fold 内核只在宿主不传请求级 ring 时跑 |
| Radix 树 / 前缀缓存 | `tree_protocol.py`、`prefix_protocol.py` | 首个非空树查找：`_match_post_processor() missing 2 required positional arguments` | 树核 helper 三路合并 | 逐出拷贝 256 行不装，宿主自带 `evict_until(satisfied=...)` 与 `evict_for_alloc(demand)` |
| Qwen3 注意力 | `models/qwen/qwen3.py`、`qwen3_source.py` | decoder layer 传 `enable_prefill_qk_norm_rope`，v0.5.22 的拷贝构造器不收 | 以 v1.0.0 构造为底重建 | 只留 `__init__` 与 `forward_prepare_native`（HCU 融合 QK-norm + RoPE + 写 KV 分支） |
| FlashAttention 后端 | `flashattention_backend.py` | 线头配镜像自带的 adapter：`--attention-backend fa3` 的调度器 `No module named 'sgl_fa3'`；VL 模型默认路径即构造 FA 后端 | 三个导入名的构造期替身，由插件自己的钩子应答 | 相对 #297 增量：`sgl_fa3` 与 `flash_attention_v3` 两个名字、逐名复原 `sys.modules`、两个包装器显式收 `ver` |
| MambaComponent | `mem_cache/cpu_cache.py` | GDN 模型第一个请求的缓存检查点：`AttributeError: 'MambaComponent' object has no attribute 'int8_ckpt_pool'` | 能力门，三个方法名 | 五个拷贝不装；拷贝文本、登记表、钉源码字节的清单不动 |
| 缓存测试 | `tests/runtime/cpu_cache_cpu.py` | 线头 3 failed / 19 passed（CPU-only 与带卡同） | 三个期望跟随 v1.0.0 的宿主 | 不改产品代码 |

对账测试（新增，不用卡）：`test_prefill_admission_host_gate`、`test_prefill_graph_sync_source_parity`、
`test_req_auxiliary_swa_host_hit`、`test_forward_batch_source_parity`、`test_linear_attention_source_parity`、
`test_mamba_component_host_gate`；`tests/runtime/` 里驱动这些拷贝的脚本按 v1.0.0 读的东西改了替身。

FlashAttention 一处的边界量清楚了（kdl1，线头插件、工作目录与导入路径已核对）：线头的 `around_init` 只替身
`sgl_kernel.flash_attn` 一个名字，v1.0.0 的构造器从 `sgl_fa3` 与 `flash_attention_v3` 两处导入（宿主
`flashattention_backend.py:427-432`）；镜像里没有 `sgl_fa3`，adapter 线头 `2def0b26` 在加载时给它建别名（#367），
镜像自带的 adapter 构建（12-15）没有。所以线头在 fa3 下配 adapter 线头起得来（就绪 161 s，冒烟六项全过），配镜像
自带的 adapter 起不来。本分支让插件自己的钩子应答这三个导入名，两种 adapter 下都起得来。

与 #297、#301、#304 的关系。#297 在 ForwardBatch、树核、`Req` 三处放的是 `hasattr` 探针，命中即在 1.0.0 上不登拷贝；
本分支只对 PrefillAdder / check_prefill 与 MambaComponent 用门（宿主确已收编），这三处改为在 v1.0.0 文本上重建保留——
宿主没有 HCU 的 CP / PD hidden / encoder SWA / Qwen4 compact prefill 行，也没有 `Req` 的 12 个 `external_kv_*` 字段。
发版线上在途的两个 ready PR 也改同一批文件：#304（Qwen3.8 Flash Next W4A8 DPEP 移植，基于同一线头）对 prefill
admission / 内存预算 / `needs_host_load_back` / MambaComponent 拷贝 / `speculative_kda` 提交放的是同类探针（命中即跳过
HCU 行），对 KDA 后端在 `MambaAttnBackendBase` 有 `state_layer_cache` 时只装状态槽钩子；#301（GLM-5.3 运行时）改了
ReplaySSM 提交的签名（`pending`、延迟提交）。本地试合并（不落地）：本分支对 #304 冲突 7 个文件 11 处，对 #301 冲突
3 个文件 15 处，对 #302 无重叠。合入先后与冲突的解法由 owner 定；先合入的一方不动，后合入的一方解决。

真卡（nmz46，BW1100 两张卡，gfx938，1.0.0 回归镜像，树优先于镜像内的插件）：

| 轮 | 树 | 结果 |
|---|---|---|
| kdg1（00:59–01:31） | 前八笔 | 11 个单测文件全 rc=0，合计 177 passed + 6 subtests，7 skipped 设计内；Qwen2.5-0.5B 发版线模型套件四门全 PASS（216 s）；fa3 冒烟 passed（就绪 126 s）；adapter 线头 `2def0b26` 叠加后 fa3 冒烟 passed（121 s）；Qwen3.5-4B 三个变体都停在 MambaComponent 断点 |
| kdi1（01:47–02:03） | 加第九笔 | 门测试 6 passed；`test_cpu_cache_sources` 3 passed + 28 subtests；`qwen35_fp8_fa.py` 90 passed；`flashattention_interface_cpu.py` 7 passed + 12 subtests；Qwen3.5-4B 两个变体端到端答完（就绪 247 s / 147 s，长提示、8 并发、前缀命中、日志无异常各 5 项），冒烟判 failed 只因锚点问题的 64 token 预算被思考文本占满 |
| kdi2（02:13–02:23） | 同上 | Qwen3.5-4B 默认 triton 与 fa3 两个变体的冒烟六项全过（就绪 247 s / 151 s；锚点按 `</think>` 之后的回答判：Paris、7）；线头 `f81ea10` 的 `qwen35_fp8_fa.py` 报错文本：72 个在构造器读请求池的 `max_context_len`（线头测试的替身没跟上 v1.0.0），2 个是测试调宿主方法没传 `ver` |
| kdk1（02:24–02:32） | 分支（见注） | fa3 冒烟两次 passed（就绪 181 s / 138 s，镜像自带 adapter / adapter 线头叠加）。这一轮本意是量线头，但脚本的工作目录留在 fix 树里，Python 优先从当前目录导入，服务导入的是分支的插件：按分支的重复测量记，不作线头证据 |
| kdl1（02:33–02:40） | 线头插件（工作目录 = 线头树，导入的服务插件路径已打印核对） | 线头在 fa3 下：配镜像自带 adapter 起不来（调度器 `No module named 'sgl_fa3'`，130 s 后退出）；配 adapter 线头叠加 passed（就绪 161 s） |
| kdm1（02:43–02:46） | 重建后的树（十笔） | `cpu_cache_cpu.py` 带卡：21 passed，1 failed 是 `test_gpu_was_not_initialized`（文件的无卡前提，带卡必败） |

线头对照（同一容器、同一镜像、带卡）：`tests/runtime/qwen35_fp8_fa.py` 在线头 `f81ea10` 上 74 failed / 12 passed，
本分支 90 passed；`flashattention_interface_cpu.py` 线头 7 passed + 12 subtests，与本分支相同。

CPU-only 容器（nmz26，1.0.0 镜像）：r21a 上 11 个目标全绿（`qwen35_fp8_fa.py` 90 passed 在内）；r22h / r22b 上
`tests/runtime/cpu_cache_cpu.py` 在线头与本分支（第十笔之前）上同为 3 failed / 19 passed；r23a（重建后的树）上
`cpu_cache_cpu.py` 22 passed，`qwen35_fp8_fa.py` 90 passed，`test_cpu_cache_sources` 3 passed + 28 subtests，
`test_mamba_component_host_gate` 6 passed。本机 L0 GREEN。

教训两条。一是文件名带 `cpu` 不等于 CPU-only 容器能跑：`register()` 会导入 lightop，lightop 在导入期就要设备——CPU 链的
目标清单按"是否调用 `register()` / 导入 lightop"分，不按文件名。二是让服务跑另一棵树的插件时，光把它放到
`PYTHONPATH` 最前面不够：轮次运行器把工作目录设在 fix 树里，Python 先从当前目录找包；要同时改工作目录，并在起服务前
把"服务会导入哪份插件"打印出来核对（kdk1 因此作废一轮）。

没验到的：

- FA3 + FP8 E5M2 KV 没有端到端证据。保留 fa3 的门（`server_args_hooks.py` 的 `around_qwen4_fa3_fp8_fallback`）按设计只对
  gfx936 开（#14），nmz46、nmz26 都是 gfx938：带卡探针实测门的其余条件都成立，只有架构一条不成立，宿主照常回退
  triton；回退后配显式打开的 HCU FA 布局，第一个请求死在宿主 `decode_attention.py:210`（KV 缓冲 4 维）。gfx936 上这条
  路径本系列没有验证。
- 同一张缓存登记表里另有 11 个拷贝与 v1.0.0 宿主文本有差异，全在 PD / HiCache / L3 存储后端路径上：只定位。
- KDA 模型没有端到端（`fix_kda_backend.py` 带卡 8 passed + 2 subtests 是内核级）；更大的 GDN 模型（发布版权重的
  Qwen4-35B-A3B 一类）没有起服务；MTP / 投机解码下的 ReplaySSM 提交没有整模验证。
- [来源对齐清单](../tests/contracts/hcu_source_alignment_targets.json) 的 `official_sha` 仍是上游 v0.5.22（`baa9befa`），
  清单没有对 1.0.0 重出；main 挑回时 c3 / c4 / c5 不再声明的那些 v0.5.22 拷贝要按宿主能力保留新旧两套，或把 main 的
  支持下限定到 1.0.0。

## Kimi K2.7 全量评测时的 KV 回收兼容

- 复现：连续混合图文与文本请求，分页 decode 申请空间时，旧回收钩子把 `KVDemand` 误作 `EvictParams`，读取 `num_tokens` 失败。
- 范围：`mem_cache/prefix_protocol.py` 在提供 `evict_pool_shortfalls` 的版本保留原生基类和统一缓存的回收入口及内部遍历，旧版本仍注册原有钩子。需求总量不等于待释放的差额。
- 验证：在 HCU 容器运行 `python tests/runtime/fix_kv_demand.py -v`，两项通过。模拟可用 64、需求 64 不触发回收，需求 192 仅请求释放 128。旧 `fix_prefix_protocol.py` 运行 6 项有 4 项报错，涉及旧组件构造和旧回收接口；尚未验证旧版、混合池和整套模型精度。

## Kimi K3 的 KDA 状态路由适配

- 复现：双机 PP2 × TP8 加载 INT4 后，在初始化 KDA 时读取已移除的 `mamba_translate_is_fusable` 失败。
- 范围：`layers/attention/linear/kda_backend.py` 对具有 `state_layer_cache` 的运行时复用原生基类初始化，由原生 router 确定本地层及物理状态索引；保留 HCU handoff 缓冲和旧池访问分支。启动前使用 `HCU_SLIMQUANT=0` 避免两侧同时注册。
- 验证：`python tests/runtime/fix_kda_state_router.py -v` 两项通过，覆盖旧池访问和模拟路由下的全局层 70 → 本地层 3、状态槽转换。该测试不证明实机数值对齐、图回放、推测解码或多轮对话。

## Kimi K3 / K3.1 INT4 混合精度与缓存布局

- K3 双机 PP2 × TP8，分层 60,33。专家量化检查点的 dense 层保持 BF16；带新版状态路由的 Kimi KDA prefill 即使 gate 为四维也需对原始 beta 做 sigmoid。使用 Triton MoE 和 Triton 线性注意力 prefill，关闭图回放和 radix，非思考模式下三轮中文记忆、加法、英译均正常结束。
- K3.1 根据 modules_to_not_convert 识别混合投影，加载时只对 Q/K/V 按通道解量化，保留原始 BF16 gate。运行 python tests/runtime/fix_kimi_mixed.py -v 验证专家限定与混合分片，两项通过。该路径以额外显存换取兼容性。
- HCU Indexer 使用独立投影；DSA 池接受新版构造参数，拒绝未实现的 FP4 索引。K3.1 强制 FP8 KV；当 prefill、decode 同为 hcu_mla 时使用原始 MLA 行宽，避免将拼接行写入带块级 scale 的 DSA 池。其他后端保留原布局。短文本不验证超出 index_topk 的稀疏检索、长上下文精度或性能。

## Prefix Cache 新版 Python 树的 FULL 匹配与回收回归

- 在 HCU 容器执行 `python tests/runtime/fix_prefix_protocol.py -v`。用 TreeSlot 创建真实 Python 树，按新版 evict_until 检验提前停止，并按 KVDemand 检验基础缓存共享池回收；旧接口分支保留。
- 修复测试构造后，SWA 已回收但 FULL 仍在的 8 token 前缀只匹配 FULL 时命中 0。tree_protocol.py 在新版仅适配 _create_match_validators，普通请求仍调用原生方法；普通、仅 FULL、再普通的命中长度分别为 0、8、0。
- 修复后 fix_prefix_protocol 6/6、fix_kv_demand 2/2 通过，取代前述四项报错记录。未覆盖 Rust 树、旧版运行时、HiCache 和模型端到端回归。

## 2026-12-17 Qwen3.8 Flash Next Mixed W4A8 适配 SGLang 1.0.0

### 适用范围与改动

在 plugin `56d5f06` 和 adapter `5055932` 上，对照 0.5.22 的 `4b68cc8` 和
`f5c72b2` 迁移混合 W4A8 权重。目标是 BF16、TP4、attention DP4、EP4、E5M2 KV、
page 64、INT8 ngram PLE offload 和 EAGLE 3/1/4。1.0.0 使用 `--attn-dp-size 4`。
通过 `python -m hcu_sglang.launch_server` 启动，包内 YAML 按本地 checkpoint 和参数匹配。
环境变量优先于 adapter 配置、命令行派生值和配方默认值。两仓分别安装，保留匹配镜像的
原生 sgl_kernel 动态库。配方默认关闭 adapter 的 SlimQuant 注册。显式请求 Marlin 时，
即使基础名称已经注册，仍保留它的原有提供方。

- 混合注意力使用官方 state pool、layer router、物理状态槽及图回放。额外交接行只在
  GDN HIP 开启时刷新。adapter 增加可选 `aiter_hip` VERIFY 和 HIP JIT、PDL 处理。
- 使用 1.0.0 的请求、预算、调度同步、批次初始化和前缀树校验。纯 prefill 满足布局要求时
  保留 compact、local routing 和 INT8 交接。DeepEP 的 dispatcher 接收每个 runner 的 backend。
- QSA 传递 `max_row_keys`，通过 KV 层访问器读写，打包分块读取显式使用
  `SLOT_INDICES=False`。fast top-k 保留平分时的逻辑索引顺序，支持省略起点。
  gfx936 上根据布局、数据类型、头数和 FA 符号选择分页路径。回退时压实含空洞的索引，
  保持图内 scratch 的生命周期。确定性开关为 `SGLANG_HCU_QSA_DETERMINISTIC`。
- PD 在该配方命中时复用官方 KVStorage、队列和状态传输，通过注册钩子处理提前消费、
  请求配对、负载分配、异步 rank 查询、超时及注册重试。保留其他模型的版本限制。
  `allow_send=False` 允许记录前缀边界，禁止提前传输。
- 核对 PLE 临时卷积输出和 AITER 0.1.9 激活分支。SiLU 原地计算与激活量化融合仍需显式开启。
  新版 AITER 自带融合路径，私有替换在每个 chunk 初始化量化结果，避免不同分支复用旧值。

### 验证范围

在 DTK 26.10、SGLang 1.0.0、gfx938 上运行 adapter 目标测试、plugin 单元测试、
Qwen4 运行时和 PD 队列测试。单独开启 GPU 测试验证 GDN、PLE、缓存、图回放与
fast top-k 的 512/2048 宽度、空行、显式及省略行起点、同分和长行边界。
分别解析 Mooncake P/D 参数，确认默认分配为 `round_robin` 和 `total_requests`。
实际 gfx938 按已有保护使用 Triton。gfx936 的 FA 原生分页路径、跨机 PD 传输、
完整数据集精度和吞吐对比仍待验证。

整模预热时还需要跳过旧版 CPU cache 对 MambaComponent 和回读上下文的覆盖。
在该配方下，checkpoint 和回读由 1.0.0 管理物理状态槽，避免依赖已移除的
`int8_ckpt_pool`。保留其他 CPU cache 注册项。回归测试覆盖该选择、关闭配方后的
原始行为、D 端活跃 rank 和显式路由的优先级。

四卡实测加载 131 个分片和 MTP 草稿模型，目标验证、草稿解码和扩展捕图完成。
日志确认 compact、局部路由和 INT8 交接均命中。单实例四条 4236 到 4371 token 的输入
固定到不同 rank，第二轮缓存命中 4224、4224、4288、4352 token。温度为零时，原始长文本
自由续写仍有差异，未验证与 0.5.22 逐 token 对齐。使用聊天模板关闭思考后，
约 5600 token 的首句城市提取两轮均为 4/4。
可选 SiLU 和 INT8 融合核以 BF16 宽度 1280 的 gate/up 输入对比 PyTorch，
测 0、1、127、128、129、1024、1027 行，最大码差 1，scale 最大绝对差小于 4e-9。

### DP 和 EP 分角色验证

对照 plugin #68、#105、#175 和 #179，P 使用 attention DP2/EP2，D 使用
attention DP4/EP4。对应的 `--tp-size` 分别为 2 和 4。两个服务内的 attention TP
及 MoE TP 均为 1。P 开启 prefill delayer，不开投机。D 关闭 TP LM head all-to-all，
开启 EAGLE 3/1/4 和 `--enable-linear-replayssm-spec`。D 预热发现旧的 speculative_kda
提交会访问已移除的请求池方法。该配方改用 1.0.0 的 speculative commit，
通过 layer_router 获取状态池，并原样传递 verify 保存的物理 state_slots。
保留 speculative_compat 刷新当前草稿宽度的逻辑。

PD 分块请求在下一次准入时可能离开 chunked 槽，而新步的 inflight 计数在
run_batch 内才增加。在这两者之间提前处理结果，会触发错误的 optimistic requeue
并清空 extend_end。改在 process_prefill_chunk 保存边界之后、get_new_batch_prefill
准入之前处理，避开 forward_launched 到 forward_recorded 之间禁止释放 KV 的区间。
测试直接走 1.0.0 的分离式调度入口检查执行顺序和单次消费。

同机 Mooncake TCP 的 1P1D 验证中，P 端保持 DP2/EP2。PLE offload 时两个 rank
加载耗时约 630 和 644 秒，预热期间有 rank 长时间等待 HIP 加载 GDN 内核，
该配置未完成传输验证。另以 `--no-ple-offload-embedding` 将 P 的 PLE 放到显存，
静态内存比例调到 0.91，D 保留 PLE offload。两端上下文 16384、总 token 上限
65536。单请求和 4 路并发生成共 5 次通过，覆盖全部 D rank。四路并发的
4614 到 4650 token 聊天请求跨越 4096 分块，首句城市提取两轮共 8/8 正确，
第二轮有两条命中 4608 token。未验证双机 6P1D、长上下文容量或性能等价。

### PLE offload 启动复查

与 0.5.22 对照，PLE 量化探测和 adapter 的主机映射实现逐字节相同。
PLE 表分配、权重加载、映射视图、gather、W4A8 重排和 AITER 专家加载后处理的
函数语法树一致。主机注册的变化集中在 adapter 模块解析和 HIP runtime 调用写法。
慢启动日志显示自动探测缺少 pynvml，跳过了 NUMA 绑定。补充
[DPEP 启动示例](../examples/README.md#qwen38-flash-next-mixed-w4a8)，
按可见卡顺序显式传递节点，保留默认锁页策略。两仓运行时保持原有行为。

同机同卡复查 P 端 DP2/EP2，保持 PLE offload 和静态比例 0.75。
继续使用 `SGLANG_PLE_PIN_MEMORY=off` 时，补齐绑定后两个 rank 的权重加载耗时
40.07、46.85 秒，PD 预热约 4 秒。使用默认锁页策略时分别为 40.43、43.90 秒，
预热约 3 秒。计时仅覆盖日志标记的加载和预热阶段，机器负载与文件缓存未固定。
D 端 DP4/EP4 开启 PLE offload、EAGLE 3/1/4、ReplaySSM 和解码图。
六个 rank 均映射 INT8 表。同机 Mooncake TCP 下 5 条生成请求完成，
跨分块首句城市提取两轮共 8/8 正确，第二轮 4 条各命中 4608 token。
两端健康检查返回 200。无绑定的旧测试仅用于诊断，生产节点需按实际拓扑配置。

### PD 的 SIGTERM 退出与其他精度适配复查

对照官方 0.5.22 和 1.0.0，P 端的 CommonKVBootstrapServer 在独立守护线程上运行
uvloop。两个版本都提供 close，但常规 SIGTERM 收尾没有回收这个线程。整模原日志在
HTTP 关闭后两次出现 uvloop 回调进入 PyGILState_Ensure 时的段错误，退出码 139。
使用真实 Mooncake bootstrap 和模拟的 watchdog 返回，原路径仍有一个运行中的循环
和一个清理任务。单独调用 close 又会留下未取消的任务。

在 Qwen4 PD 的 TokenizerManager.sigterm_watchdog 返回时，插件在所属循环上
取消 bootstrap 后台任务，再调用原生 close 并检查线程是否已退出。请求排空和
scheduler 退出仍沿用宿主逻辑。无 bootstrap 的 D 端跳过清理。最小复现中线程退出、
循环关闭、任务数归零。旧版替换的非 overlap prefill 循环也补回 deferred 请求回放，
优先使用宿主方法。1.0.0 原生队列保留 ingest_requests。

补齐 Flash Next BF16、Channel FP8、Channel INT8 配方，区分 35B BF16 与
Flash Next 的并行约束，识别正式 qwen4_moe 的 slimquant_w8a8 配置。
W16A16 EP 按本地专家数选型，传全局专家数与映射。使用模拟算子检查 MoE-C
权重重排和映射。在 gfx938 上没有对应 MoE-C 表，实测 AITER Triton 回退。
BF16 输入与权重，K=2048、中间维度 512、全局 256 个专家、top-k 8，
本地 128 或 64 个专家、1 或 32 个 token，对照同输入的 FP32 SiLU 逐专家
加权结果，四组相对 L2 误差均低于 0.43%。该测试构造单 rank 的专家映射，
没有测试跨卡通信或 gfx936 MoE-C 实际执行。

单元测试覆盖配方选择、参数覆盖、EP 布局、deferred 回放和后台线程回收。
在 gfx938 上以 P DP2/EP2、D DP4/EP4 验证同机 Mooncake TCP，双方均开启
PLE offload，D 启用 EAGLE 3/1/4 和 ReplaySSM。每轮完成 5 条生成请求和
两批共 8 条跨分块城市提取，健康检查均为 200。整模覆盖 Mixed W4A8，
其余精度仅覆盖配方或算子。未验证多机、强制退出、启动中断和长时间负载。

两次独立启动分别先停 P 和先停 D。P 从收到 SIGTERM 到确认 bootstrap 线程退出
分别约 8 秒和 6 秒，均早于 HTTP 关闭完成。两次 P 和 D 退出码均为 0，
未再出现段错误或未回收任务提示。仍有 nanobind 引用泄漏警告，来源未定位。
插件 unittest 共 625 项，跳过 26 项，其余通过。专项 pytest 通过 242 项，
跳过 63 项。两仓 L0 通过。

## 2026-12-17 Qwen3.8 W4A8 在 gfx938 上的 QSA 和 PD

本轮在 1.0.0 插件中修改 QSA、HC mix、状态写回和 Mooncake P 端调度。
Adapter、上游调度循环、Router 和 FA 二进制保持不变。两端使用同一镜像
`e0e9236a66d7`，核对了两机的 FA、sgl_kernel、模型配置和 tokenizer 文件哈希。

- 以输入张量所在卡的架构判断 gfx936 或 gfx938。仍检查张量布局、数据类型、
  头数、缩放和 FA 接口。分页选点以 4 个 128 维 BF16 查询头对 1 个压缩键头，
  选 512 个组，展开到 2048 个位置并补齐最多 3 个尾部位置。保留负数掩码。
  选点与注意力分开调度。在 gfx938 上压缩键数至少 8192、启用 key 分段且
  未指定确定性选点时，长 prefill 使用分段 MQA 和原有 top-k。
  设置 `SGLANG_HCU_QSA_PREFILL_KEY_SPAN=0` 可以恢复融合分页选点。
  解码保持融合选点。分页注意力使用 24 个查询头、2 个 KV 头、头维 256 和 64 token 页。
- P 端 wait 模式在等待上一批结果时按宿主能力轮询 transfer queue。
  Mixed W4A8 配方对 Mooncake prefill 打开
  `SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING`。下一次 forward 前，
  仅在分片组大小、attention CP 和 PP 均为 1 时，给新提交且已握手的末块一次
  补轮询机会。宿主负责确认完成、释放请求和响应客户端。
  `SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS` 的配方值为 500，显式设为 0 可取消补轮询。
- 用 `HCU_PLUGIN_RUN_GPU_TESTS=1` 运行 `tests/runtime` 下的
  `qwen4_qsa_paged_long.py`、`qwen4_qsa_native_decode.py`、
  `qwen4_qsa_split_key.py`、`qwen4_qsa_kv.py`、`qwen4_split_hc_mix.py`、
  `qwen4_flat_state_scatter.py` 和 `qwen4_v1_launch.py`。
  长度 250000 和 8455 的乱序页表上，prefill、decode 和换页后图重放共 30 行
  的有效位置集合均与 FP32 参考一致。以相同 E5M2 KV 反量化后计算 FP32 参考，
  prefill 最大绝对误差 0.0000891 以内。HC mix 使用 BF16 输入和权重，
  覆盖 1、4、16 行，绝对和相对容差分别为 0.004 和 0.015。
  FP32 状态按层、源行和步号写回，逐元素一致。ReplaySSM 服务不经过该写回路径。
- 在 250000 上下文、35600 个新增 token 上，4 次热测中位数为融合选点 380.17 ms、
  分段选点 133.32 ms、分页 FP8 注意力 40.11 ms、打包后 Triton 注意力 111.83 ms。
  另一次同输入比较有 3 行各差一个组，交换组的 FP32 分数差最大约 0.00000763。
  不能据此保证不同选点路径逐 token 一致。未在 gfx936 复测，其他模型的端到端精度待验。

双机 6P1D 使用 6 个两卡 attention DP2/EP2 的 P 和 1 个四卡 attention DP4/EP4
的 D，PLE offload、Mooncake RDMA、EAGLE 3/1/4 和 ReplaySSM。默认 500 ms
补轮询下仍观察到同机末块跨越下一次 forward。仅在与 D 同机的两个 P 上显式设置
`SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS=2500`，其余四个 P 保留 500 ms。
同机 P 两个 rank 分别在 706 和 711 ms 内完成一次补轮询。

250000 输入、实际复用 214400，14 并发各 42 条，固定输出 1000。
清缓存重新预热后重复一次。两轮 P90 TTFT 为 10.795 和 12.325 秒，
P90 TPOT 为 20.16 和 19.30 ms，吞吐 486.75 和 492.34 输出 token/s。
D 发出后到客户端可见的最大间隔分别为 166.3 和 0.3 ms。
两轮超 10 秒的请求在 D 端均已超标。12 并发、36 条、输出 1250 的一轮
P90 TTFT 为 8.582 秒，P90 TPOT 为 20.97 ms，吞吐 459.19 输出 token/s。
闭环补发受生成内容和投机接受长度影响。当前不满足 14 并发的 10 秒目标。

同一算子组合、500 ms 配方下，250000 token 城市检索首次 10 条正确、2 条
在共用卡期间触发 KV 等待超时。清缓存重新测量 12 条全部正确。
GSM8K 前 128 题，生成上限 512 时 119 题正确，仅放宽截断题至 2048 后
合计 123 题正确。没有验证完整数据集、长稳或其他拓扑的超时设置。

## 2026-12-18 Qwen3.8 与 Kimi KDA 状态初始化兼容

同步 SGLang 1.0.0 分支的 Kimi 修复后，先运行
`tests/runtime/fix_kda_state_router.py` 复现 KDA 初始化缺少 `handoff_rows_list`。
在有 `state_layer_cache` 的版本，注册 Qwen4 状态槽钩子前绑定上游的初始化方法。
该方法先调用原生构造函数建立状态路由，再初始化 HCU 交接缓冲区。
旧版池和 Qwen4 的图捕获、重放及 ReplaySSM 提交路径保持不变。
核对上游 Indexer 的独立投影与 Kimi SlimQuant 的混合 QKVG 变化后，
更新两份 AST 校验记录，保留原始来源摘要。

与 adapter 的 GLM 默认配置合并结果组合验证。gfx938、DTK 26.10、SGLang 1.0.0
环境下，KDA 状态路由、Kimi 混合精度、KV 回收及前缀匹配共 12 项通过。
Qwen4 等专项 251 项通过、64 项跳过，实卡算子测试 60 项和 16 个子用例通过。
unittest 共 625 项，26 项跳过，其余通过。未重跑整模精度和 6P1D 性能。

## 2026-12-18 Qwen3.8 DPEP 与 DeepSeek-V4.1 分离部署兼容

SGLang 1.0.0 使用 KVStorage 时，DeepSeek-V4.1 的传输注册会提前返回。
合入该分支后，`tests/runtime/qwen4_v1_launch.py` 从
`disaggregation.register_hooks` 复现了 Qwen4 预填充排空、末块轮询、解码端
rank 查询和退出清理钩子未注册的问题。现在先识别 Qwen4 的存储配置，
交给原有 PD 开关选择钩子。DeepSeek-V4.1 保留 Mooncake 校验和 CP 分层传输。
其他模型继续执行原有 KVStorage 限制。

Qwen4 保留原生批次初始化和紧凑预填充路径。其他模型沿用上游的初始化保护
和 MLP 同步。存在 DPShutdownVote 时使用原生调度批和退出投票。
在插件环境字段注册之前，按默认关闭处理 Qwen4 开关。

在 gfx938、DTK 26.10、SGLang 1.0.0 环境执行定向回归。
新增的五项注册和参数检查通过，覆盖 Qwen4 PD 开关、非 Qwen4 存储注册、
预填充和解码参数校验。独立运行 release_shapes_cpu 的 27 项及 4 个子用例通过，
FA3 接口的 9 项和 DeepSeek-V4.1 的 CP、Engram 测试 18 项通过。
Qwen4 实卡测试组 65 项及 16 个子用例通过，包含上述五项新检查。
未重跑整模 DPEP、6P1D 性能或完整精度评测。

## 2026-12-18 Qwen3.8 与 GLM-5.3 的启动和状态提交兼容

合入 GLM-5.3 和 Flash 的启动默认值后，Qwen4 仍从模型配方读取配置。
在 SGLang 1.0.0 的状态路由接口上，Qwen4 KVStorage 保留原生元数据和
验证后提交入口。GDN 使用验证阶段传入的物理工作槽和跟踪槽，直接调用
未传槽时从当前前向批次获取。其他模型保留上游 KDA 元数据和延迟提交，
替换推测解码提交函数前检查状态路由和槽转交接口。

使用 gfx938 和 SGLang 1.0.0 运行回归。GLM-5.3 相关单测 41 项、Kimi
状态路由和缓存等 12 项、Qwen4 实卡测试组 65 项及 16 个子用例通过。
DeepEP 低延迟分发测试最初缺少新增的 runner_backend 字段，按调度器
初始化接口补齐并检查传参后，相关接口测试组 43 项通过。
未重跑整模 DPEP、长输入性能及完整精度集。

## 2026-12-18 Qwen3.8 DPEP 与 KVStorage 分离注册

合入 SGLang 1.0.0 的通用 P/D 和 EPD 支持时，直接使用通用入口会漏掉
Qwen4 预填充排空钩子，还会在关闭 Qwen4 PD 时安装其他模型的传输包装。
在 disaggregation.register_hooks 中先识别 Qwen4 KVStorage，按配方开关
注册专用调度、rank 查询和退出清理。其他模型使用通用队列、跨 rank
预分配回滚、GLM 布局检查和 DeepSeek-V4.1 状态描述。KVStorage 的
Prefill 和 Decode 均由原生参数校验处理，保留原生异常。

在 gfx938、SGLang 1.0.0 环境用 qwen4_v1_launch.py 验证四种开关组合和
两种参数校验路径，六项通过。分别从插件入口连续注册两次再应用钩子，
确认两种配置的钩子各自生效且没有重复。使用 1.0.0 参考源码运行
test_pd_kv_storage.py 的 25 项测试通过，跨 rank 故障采用模拟输入。
未重跑整模 DPEP、跨机传输、长输入性能或完整精度评测。

## 2026-12-18 SGLang 1.0.0 EPLB 静态专家放置兼容

SGLang 1.0.0 的 `expert_location.py` 用 `_compact_candidates` 和 `_nearest_expert_dispatch` 向量化静态分派，移除了 `_logical_to_all_physical_raw`。插件在选择策略前调用该私有函数，导致两种策略都抛出 `AttributeError`。`_compute_logical_to_all_physical_map` 仍负责构建整张映射表。

- `hcu_sglang/eplb/placement.py` 从已转到 CPU 的三维映射中按层和逻辑专家取行，转成列表后仅去掉 `-1`。这保留了 0.5.22 的候选顺序、随机抽取顺序和两种策略的分配规则。
- `hcu_sglang/eplb/minimax_m31.py` 的预填充统计原先在比较普通 `EXTEND` 时也会访问已删除的 `ForwardMode.SPLIT_PREFILL`。现在仅在枚举提供该成员时额外接受拆分预填充。
- 对照 1.0.0 参考源码，核对了专家位置辅助函数和元数据、并行配置视图、`ServerArgs` 的静态方法与类方法，以及含可选分支的 22 处 Hook 注册。21 个不同目标均可解析并通过参数绑定。`ep_static_dispatch_policy` 由插件配置提供，未向上游参数对象增写字段。`ExpertLocationDispatchInfo.init_new` 的 Hook 已能接收 `is_draft`，HCU 分支仍忽略该值，上游在值为真时返回空。本次未改动这条分支。

使用 Python 3.12.16 执行 `-m unittest discover -s tests -p test_eplb_placement_v100.py -v`。修复前复现两处缺失符号，修复后 4 项均通过。新测试检查放置入口签名、辅助函数、两层四个 rank 的 `nearest` 和 `locality_fair` 完整输出及新旧枚举。固定输出来自修复前实现配合旧取行语义和 1.0.0 的标量辅助函数，覆盖行内填充、非排序副本、单副本和跨节点选择。另以四组种子、不同拓扑和两种策略对拍 656 份 rank 映射，结果一致。

`tools/build_guide.py` 重建及 `--check`、迁移计划快照检查、`ci/l0_gate.py` 和 `git diff --check` 通过。全量 `-m unittest discover -s tests -v` 从 412 项增至 416 项，前后均有 2 项失败、62 项报错和 64 项跳过，失败及报错用例名单相同。两处既有 AST 快照与 Indexer、SlimQuant 实现不符。缺少 torch、pytest、numpy 分别导致 58、2、1 项报错，另 1 项因沙箱禁止绑定本地端口而报错。

本次使用标准库张量替身和源码契约检查。未验证真实 torch 张量、两个版本的完整运行时加载、设备执行、分布式服务或浏览器渲染。导览由工具生成，脱敏检查按新增内容和导览条目增量进行。
## FA3 双 tile 分页注意力的奇数查询行（G 组）

- 复现：SGLang 1.0.0、adapter 8d7ec4b、plugin 55c9f56、BW1100 TP2、flash_attn 2.8.4+dtk2610.torch2130.2612151946.gc4d69b。DeepSeek-R1-Distill-Qwen-32B 使用 BF16 Q/K/V、FA3、page 64，开启 HND 和 Triton VLLM FA 环境开关。两种图均捕获完成，启动预热在 breakable prefill 回放时报 `PA with two Q tiles requires an even number of query rows`。
- 边界：每卡 Q/KV 头数 20/4，维度 128。实测等长 1～16 token 中 7、9、11 失败（每 KV 头 35、45、55 行）。仅对等长、因果、无 LSE 的 BF16 分页 varlen 调用，在双 tile 奇数行且补齐后仍不超过 64 行时，每条序列左补一个零查询并重建 Q 偏移，输出移除补行。右对齐的因果掩码保持原有位置，不改 KV、页表或实际 KV 长度。普通 decode 和不等长批次不变。
- 检查：`python tests/runtime/flashattention_interface_cpu.py -v` 9/9。真卡对照 FP32 因果注意力，批量 1/2、查询长 5/7/8/9/11/12、前缀 0/1/63/64/337、BSHD/BHSD 共 120 组，最大绝对误差 0.01121 以内（阈值 0.03）。原配置预热通过，7/9/11 token 未缓存请求均走图并生成正确首都；中英文对话正常结束。未验证 BW1000、其他 wheel 版本或性能。

## 2026-12-17 DeepSeek-V4.1 Flash 1017 的 IFB 和 PD 分离适配

本次在 SGLang 1.0.0、Python 3.12、DTK 26.10 的 HCU 容器中验证 W4A8、EP8 和 DSPARK。
将 adapter 和 plugin 的源码根目录依次放在 `PYTHONPATH` 开头，核对三个角色的模块来源，
并对比容器中已编译的 `sgl_kernel` 扩展哈希。启动时以 `--engram-config '{"placement":"cpu"}'`
选择每个 TP rank 的主机表，设置 `SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0` 使用集合通信。

| 路径 | 与 1.0 接口的对应关系 | 验证边界 |
| --- | --- | --- |
| Engram | 由上游解析配置、划分列、加载权重。HCU 取 HIP 映射地址，关闭依赖 NVIDIA 设备查询的排序读取。传递输入 token，打包验证按 `extend_bs` 和起始位置交给原生哈希函数 | 两张表的主机注册及分片读取已观察到。变长验证的哈希与 PyTorch 相同，历史状态不变 |
| MoE | 共享专家数取运行时配置。TopK 与 HashTopK 构造时只传路由专家数，由路由器追加共享槽。DeepEP 保留 runner backend，EPLB 排除填充值 `-1` | 检查构造、放置与捕图参数。尚未对全部路由分支做同输入数值比对 |
| V4.1 索引器 | 从模型配置传递 `index_n_heads` 和 `index_topk`，保留旧版工厂的调用形状 | 构造参数与上游一致，未验证的量化分支不据此推断精度 |
| mHC | 使用 `layernorm.mhc.mhc_combine` 合并四路残差。主模型与 DSPARK 共享入口 | 在 HCU 上用 FP32 和 BF16 输入，形状为 `[1/6/128, 4, 5120]`，对照 FP32 加权求和后转 BF16，最大绝对误差 0.0078125 |
| 批调度 | 具有 `DPShutdownVote` 的版本保留原生调度批、退出投票与排空状态。原生批没有 CP 计数时使用空值，SWA 窗口由各自的 slot 决定 | 本次目标为 interleave CP。Zigzag 的多 DP 分片计数未验证 |
| CP8 Prefill 与 DP8 Decode | DeepSeek-V4.1 的 Mooncake 路径交给原生 KVStorage 注册和传输。按层和 C1/C2 的 KV、索引及比例因子区分缓冲区，按持有层传页与状态 | CPU 测试验证按标识匹配、复制的索引页和分片状态。其他模型的旧 PD 限制保留 |

在 `tests/runtime` 下运行 `python3 -m unittest release_shapes_cpu deepep_current cp_state_descriptors engram_host_pointer.EngramPointerCPU`，
42 项通过。另跑 `v4_defaults_cpu dsv4_ops_cpu v4_engram_idle v4_execution_current v4_transfer_imports dsv4_registry_current deepep_graph_cpu`
共 40 项通过。`python3 -m pytest -q test_dsv41_engram_hash_hcu.py` 在设备上通过 9 项。
迁移文件的反向替换清单保留原始来源哈希。按 LF 检查 79 个清单条目，目标哈希均匹配。

IFB 在同一台设备上连续两次因主机内存注册失败退出。临时放开驱动的系统内存限制后通过该步骤，
另两台设备保持原设置也能注册。一次在主模型加载结束后恢复限额的运行，两秒后在草稿模型分配
40 MiB 时失败，运行时报告尚余约 15 GiB 显存。此后对照覆盖完整服务生命周期。

IFB 在图捕获第六个批次前后显存不足。将三端的 `--mem-fraction-static` 分别设为
IFB 0.82、Prefill 0.80、Decode 0.83，保留原有的批量上限。DSPARK worker 从 proposer 读取分片接受
和接受率估计配置，未启用延迟写入时将草稿 KV 句柄置空。IFB 与 Decode 完成图捕获后进入 HTTP 预热。

预热时，1.0 的前缀匹配会传入 `defer_cow_slot`。具有 KVStorage 的版本沿用上游前缀协议、
请求对象、预填充准入及预算，避免调用旧版的 `_mamba_gap_budget_for_req`。HCU 分页池没有独立请求窗口，
按基类的 `request_window` 缺省值声明 `request_window_memory` 为空。实测在容器加载插件后，
上述三项调度入口来自上游，DSPARK 构造入口来自插件。检查前缀参数、窗口预算和按请求重置的空值分支通过。

IFB 第一次预热时，空闲 rank 传入 `input_ids_from_graph`，活动 rank 仍要求旧的 `return_kv_loc_plan`。
1.0 下保留原生 `ForwardBatch.init_new`、DSPARK 预填充及 KV 写入方法，使它们共享 `iteration_ids`。
容器内通过 `load_plugins()` 核对调用来源和签名，HCU 的 MLP 同步方法与草稿模型仍生效。

IFB 在静态显存比例 0.82 下通过预热，`/health` 和聊天请求均返回 200，计算 27 + 15 得到 42。
GSM8K 与 GPQA 并跑时 hipBLASLt 报显存不足，单个 rank 退出，其余 rank 等待 DeepEP。
0.74 低于加载主模型和草稿模型后测得的 KV 预算下限 0.767。改为 0.80 后，捕图结束可用显存为 6.70 GB，
再次通过预热和相同的聊天检查。测试完成后服务退出，临时驱动参数已恢复并复读为 `N`。

沿用 1.0.0 适配代码和同一组权重，通过 EvalScope 1.4.1 评测。GSM8K 和 GPQA 使用
`extra_body` 传递 `reasoning_effort=max`。切换显存比例后按样本 ID 复用 867 和 15 条预测，
用 `--use-cache` 分别串行补齐，原有预测内容的哈希保持一致。HumanEval 在 0.82 时完成。

| IFB 数据集 | 正确数 / 评分数 | 准确率 | 达到输出上限 |
| --- | --- | --- | --- |
| GSM8K | 1279 / 1319 | 96.97% | 10 |
| HumanEval | 155 / 164 | 94.51% | 0 |
| GPQA Diamond | 45 / 50 | 90.00% | 2 |

三组最终预测的样本 ID 各自唯一，均无空回答或错误记录。达到上限的回答保留计分。
GPQA Diamond 使用脚本默认的 50 题子集。PD 端到端传输及精度需独立验证。

## 2026-12-18 DeepSeek-V4.1 的 CP8 分层预填充

Decode 已完成分离模式预热。Prefill 在短请求进入 C2 的预填充内核时触发设备地址 0 访问故障。
核对编译输入后发现，该内核直接将压缩缓存指针用于写入，而不持有对应层的 rank 返回空缓冲区。
普通 extend 在分层池上改走已有的分步压缩和按层写入接口，所有 rank 继续更新索引 K 和配对状态。
已分片的长请求沿用原有 CP 路径，普通非分层池继续使用融合内核。

分离预热通过后，路由器指定 Prefill 的引导端口 8998，健康检查和短请求成功，Decode 收到 RDMA 确认。
长请求暴露当前 LightOp BF16x3 的行数限制。gfx936 上以 128 行强制选择该内核会抛异常，
Prefill 进程退出后 Decode 报握手中止。Prefill 和 IFB 启动环境统一设置
`SGLANG_DSV4_HC_BF16X3_MIN_ROWS=4096`。测试按设备选择支持的行数，比较等于阈值和低于阈值两个分支，
保留原有误差要求。

用同一请求重放。两端预热通过且路由器标记健康后，1,821 token 的输入请求计算 37 × 12，回答 444。
18 token 的输入请求计算 27 + 15，回答 42。两次 HTTP 200，结束原因为 `stop`，Decode 记录了 RDMA 就绪确认。
Prefill 运行分层写入修正后的代码，Decode 在修改前已启动，本次保留了该进程。
本次修改仅影响分层池的预填充分支。脚本静态显存比例为 Prefill 0.80、Decode 0.83。

| PD 数据集 | 正确数 / 评分数 | 准确率 | 达到输出上限 |
| --- | --- | --- | --- |
| GSM8K | 1270 / 1319 | 96.29% | 9 |
| HumanEval | 154 / 164 | 93.90% | 0 |
| GPQA Diamond | 47 / 50 | 94.00% | 1 |

使用与 IFB 相同的三个测试脚本，串行完成各组。按样本 ID 核对全部 1,533 道题的评审输入与参考答案，
两种模式逐条一致。PD 三组也均无空回答或请求错误记录。各组仅测一次，GPQA 使用随机采样，
不能仅据分差判断部署方式对精度的影响。未验证满上下文、所有量化分支或长时间多组并跑稳定性。

在 `tests/runtime` 目录运行上述两组 CPU 测试，新增短预填充分层与非分层路径的回归后共通过 83 项。
执行 `python3 -m pytest -q test_dsv41_cp_pool_norm.py test_dsv41_cp_projections.py`，通过 9 项。
此前 Linux 全量测试有换行、校验清单和 Qwen 测试桩问题，本次未验证全量通过。

### 2026-12-18 与 SGLang 1.0.0 发布分支合并验证

仅当运行时没有 KVStorage 且 PrefillAdder 提供 `_mamba_gap_budget_for_req` 时才注册旧版预填充钩子。
若存在 KVStorage 或 `init_new` 接收 `iteration_ids`，保留原生初始化，继续注册 HCU 的 MLP 同步方法。
静态专家放置沿用发布分支过滤 `-1` 的实现，MoE 保留 TopK 后端绑定与 V4.1 的 HashTopK 路由。

合并后在 SGLang 1.0.0 容器运行 83 项定向 CPU 测试及 8 项 KV 回收和前缀匹配测试，均通过。
本地 EPLB 静态放置回归 4 项通过。上文的设备推理和精度结果来自合并前，本次没有重跑。

### 2026-12-18 与默认请求路径分支（#305）合并后的钩子口径

同日合入的 `fix/release-sglang-v1.0.0-prefill-admission-1217`（#305）在 1.0.0 的函数文本上重建了 `Req` 与
`ForwardBatch` 一族。上文「具有 KVStorage 的版本沿用上游前缀协议、请求对象、预填充准入及预算」和上一节的两句
口径因此有变化，按该分支 owner 当日的决定：

- 具有 KVStorage 的宿主上，`ForwardBatch.init_new` 与 `Req` 改由插件绑定重建版，重建版 `init_new` 收
  `iteration_ids` 与 `input_ids_from_graph`。`dp_pure_prefill`、`orig_seq_lens_cpu`、`pd_hidden_capture_layer_ids`
  只有重建版 `init_new` 会设，`models/qwen/qwen4_exp.py` 与 V4 `hcu_backend/backend.py` 不带保护地读前两个。
  预填充准入与预算两份拷贝仍不装。`tests/runtime/release_shapes_cpu.py` 的
  `test_forward_batch_init_follows_iteration_ids` 改钉这一条。
- 前缀协议、`MatchPrefixParams` 与树核 helper 仍沿用上游，`cache_retention.py` 的门保留。#305 的
  `_MatchPrefixParams` 没有宿主的 `defer_cow_slot`，在 1.0.0 上绑定后，`match_kv_cache` 的字段过滤会把 IFB
  传入的这项丢掉。

上文 IFB 与 PD 的设备推理和精度数字是在请求路径全部沿用上游时量的。「重建版 `Req` / `init_new` 加原生前缀协议」
这一组合没有人在设备上重跑过。

同日再合入 #301、#313、#311、#302 与 #314（线头 `31eaf781`）。KDA 一族里 #301 与本分支各自对 1.0.0 做过
适配，合并以本分支在宿主文本上重建的拷贝为底，只叠 #301 叠在宿主之上的增量：空批次的零输出与空元数据、
TileLang 验证的预热、延迟提交的 `pending`、状态槽经 v2p 表映射时不预热 fused 变体、verify 布局只挂在
`spec_info` 上时从那里读。#301 的 `Mamba2Metadata.prepare_mixed` 拷贝与 1.0.0 宿主原文逐行相同，不声明也不
绑定。#301 测试里的替身按重建后的拷贝补了宿主自有方法，`__init__` 一条改为跑完整的拷贝（#307 的提前返回
不保留，见上）。请求级 ring 传入时本分支不让 HCU fold 内核跑，这个条件同时加在
延迟提交上：此时既不立即折叠，也不延后（#316 之后 fold 一半有变化，见下）。GLM-5.3 与 MTP 在这一组合上
没有设备验证。

再合入 #304（Qwen3.8 Flash Next W4A8 DPEP，线头 `14827e08`）。#304 在 `forward_batch`、`prefill_graph_sync`、
`speculative_kda`、`disaggregation`、`cpu_cache` 的注册入口上按 Qwen4 KV 存储模式（`SGLANG_HCU_QWEN4_W4A8`
或 `SGLANG_HCU_QWEN4_KV_STORAGE`）提前返回，这一模式保持 #304 作者验证过的样子：请求路径走宿主自己的，
本分支的预填充准入在该模式下不生效。`prefill_request.py` 里 #304 的 `ChainPrefillBudget` 探针换成同一模式的
判断，其余情况绑定重建版 `Req`（口径同上）。`prefill_admission` 与 `prefill_memory_budget` 两处门取并集，任一
命中即不装。GDN 拷贝仍按 1.0.0 宿主原文读层缓存，#304 的 `layer_cache_for` 在 1.0.0 上解析到同一个调用，只
保留在 `gdn_commit.py` 的插件自有函数里。KDA 后端的 `update_mamba_state_after_mtp_verify` 取本分支重建的拷贝；
`register_hooks` 保留 #304 的模式分支，另一分支用本分支的绑定清单。Qwen3.8 在合并后的树上没有设备验证。

再合入 #316（线头 `6523f8f4`）。#316 给 HCU 的递归内核和 fold 内核补了请求级 ring 的行号，按它的口径，
上面「请求级 ring 传入时本分支不让 HCU fold 内核跑」不再成立：`commit_kda_replayssm_after_verify` 的 HCU
分支去掉 ring 条件，ring 行号一并传给 fold 内核。非 HCU 分支仍是 1.0.0 宿主原文的调用（本分支的 fold 模块
就是宿主内核模块的拷贝，#316 在旧文本上绕到宿主模块去的那段不搬）。延迟提交上的 ring 条件保留：#316 没有
让延迟提交认识请求级 ring，建池时 ring 开启本来也不装延迟提交。KDA 后端的 `_hcu_forward_extend` 取 #316
的 target-verify 重排：ring 开启时走 `fused_sigmoid_gating_delta_rule_update` 并带 ring 行号，
`replayssm_pending` 一律传给 `target_verify`；TileLang 验证的预热在 ring 开启时不做。`_forward_metadata`
与 `_replay_metadata` 里 #316 给 `metadata.replayssm_ring_indices` 赋值的几行是对旧文本的适配，1.0.0 宿主
原文构造 `ForwardMetadata` 时已经传了这一项，不搬；`update_mamba_state_after_mtp_verify` 里 `routed` 一段
同理。`speculative_kda.py` 与本分支合并前的文本一字不差。#316 的两条新测试按 v1.0.0 文本的读法改了替身
（池经 layer router 取，层缓存走 `state_layer_cache`）。请求级 ring 在合并后的树上没有设备验证。

## 2026-12-17 GLM-5.3 与 Flash 适配 SGLang 1.0.0

在 56d5f069 上对照 1.0.0 解包源码，按 #260、#270、#138、#241、#242、#250、#271 分支移植。范围为插件启动默认值、主模型注意力与缓存、Flash 量化加载、KDA 和多模态处理，以及对应测试与来源契约。保留现有注册冲突检查、路由、Mamba 池和 pdmux 处理。调度与 P/D 存储改造由各自分支负责。此处记录工作区变更，未提交。

在插件注册和服务入口读取本地权重配置。HCU 上按主模型 W4A8、Channel FP8 及 Flash INT8、W4A8、Channel FP8 选择默认值。显式环境变量优先。DCP4 默认关闭融合 top-k，prefill 默认关闭 PP 推测，独立编码进程跳过语言模型算子设置。

| 分支 | 1.0.0 入口与插件处理 | 需要在设备上比对的输入和状态 |
|---|---|---|
| 主模型 IFB | HiSparse JIT 转发设备位置和主机绑定。图捕获期间跳过 FP8 scaled_mm 探测。LightOp RoPE 检查接口和 BF16 输入 | 四种 JIT 组合的驻留位置、主机行跨度、命中顺序和换入结果。DCP4 与 HiSparse 分开验证 |
| 草稿专家 | 复核 #219，保留 1.0.0 draft_model_build_scope 中的专家加载逻辑 | 比对草稿与目标专家的物理编号、权重和首 token 并列候选 |
| Flash DSA | 两个后端共用逻辑页校验。KPool 1 和 4 对应 64 和 256，物理索引页均为 64。TP8 BF16 KV 保留 GLM 专用后端 | FP8 KV 无旋转维时每行 528 字节。核对 INT8 索引每行 128 个值及 FP32 缩放、尾部顺序、负一填充、ragged MQA 和草稿扩展 |
| Flash KDA 与 mHC | 通过 1.0.0 的 Mamba 槽分配器重置延迟提交状态。预热 TileLang verify。按设备解析 adapter 的 mHC 函数 | 线性草稿 2 至 8 个 token，top-k 为 1。逐步核对接受长度、FP32 检查点、环形缓存、槽复用和图重放 |
| Flash 加载 | 转换前按视觉、语言及 NextN 层筛选。SlimQuant 分离路由和共享专家，DeepEP INT8 普通模式按 256 对齐 | 分开核对裁剪 INT8、混合 W4A8 和 Channel FP8，检查权重打包、缩放、共享专家输出及图像和视频输入 |

本机 Python 3.12 的 24 项 GLM 专项测试通过。使用独立抽取的函数和 CPU 张量核对了 SlimQuant 权重与缩放，以及 KPool 尾部填充。导览重建、快照校验、L0 和差异空白检查通过。浏览器启动审批未成功，未验证截图与交互。全量测试运行 576 项，未修改基线运行 558 项。两次同有 37 项跳过、19 项报错，报错用例一致，涉及缺少 Triton、AITER 及本地 HTTP 监听权限。动态钩子签名检查缺少 AITER。

尚未在 DCU 启动服务。25 套配置的实际算子命中、同输入数值、精度和性能均待验证。需逐角色采集容器镜像及核心算子共享库哈希，并核实 adapter 加载顺序、mHC 桥接和缺省路径。

### GLM-5.3 审查修复与 1.0.0 接口复核

2026-12-17 在上述工作区继续修复八项审查问题和两项接口差异。只调整插件运行时、GLM 回归和相应来源契约，保留来源哈希。未改动分离部署代码。

- GLM 专用 DSA 在 KPool 为 4 时保留 256 个 token 的分配页与 64 个 token 的主 KV 物理页。预填充、解码、验证和草稿更新使用官方 `build_pooled_page_table_64` 构造独立索引表，每页 64 个压缩槽。关闭 LightOp 解码收集后，528 字节的 KV 行按有效索引解量化，FlashMLA sparse 保留尾部及负一填充。
- Flash 草稿改用 1.0.0 的注意力并行度。服务参数别名按最后一次指定解析。TileLang 验证关闭、草稿宽度超出 2 至 8、树形草稿或启用 Mamba 跟踪时使用即时提交。KDA 复用官方基类初始化和当前状态映射表。DSA 池接收 UE8M0 缩放、FP8 写入转换与 FP4 索引选项。
- GLM 自有模型分开加载 SlimQuant 的 W8A8 共享专家和 INT4 路由专家。DeepEP HIPC 打包后通过官方更新检查拒绝在线改权。NextN 加载统一四种语言层前缀。

本机使用 Python 3.12、已有 CPU Torch 和解包的官方 1.0.0 源码。GLM 专项 44 项通过，含新增回归 13 项。单独抽取官方函数与插件联测，主 KV 页号 [4, 5, 6, 7] 转为 [1]，同址换批后 [12, 13, 14, 15] 转为 [3]。260 个 token 的预填充在压缩页 [2, 1] 上写入槽 128 至 191 和槽 64。核对了池构造参数顺序和默认值、KDA 重放读取新映射、官方更新检查拒绝打包层。设备内核使用替身，未在 DCU 上验证 TP8 BF16 KV、图重放、精度或性能。

本次修改文件的 Ruff 对照无新增诊断。全量单测修改前 576 项，修改后 589 项，两次均跳过 37 项且相同 19 项报错，其中 17 项缺 Triton，1 项缺 AITER，1 项无法绑定本机 HTTP 端口。

已通过导览重建与快照检查、L0、Python 语法和差异空白检查。无头浏览器启动审批请求失败，未验收本次宽窄屏截图、搜索和导航交互。

### 2026-12-18 合入 Kimi 缓存兼容改动

将 #301 迁到 #307 后，KDA 按运行时能力选择状态路由或旧池。空批次通过已导入的元数据模块构造返回值，避免遮蔽非空批次的原生绑定。保留 Kimi 的 beta 激活、GLM 的 ReplaySSM 和 TileLang 验证。HCU 拒绝 FP4 索引，预填充与解码都使用 hcu_mla 时沿用原始 MLA 行宽。按来源契约更新 Indexer 类和 SlimQuant 模块的当前 AST 指纹，保留来源记录。

本机 Python 3.12 与 CPU Torch 2.6 通过 37 项 GLM-5.3 测试和 83 项契约及相关回归。未运行整套测试、HCU 实机生成、图回放或精度和性能验证。

### 2026-12-18 KDA 验证布局、空批次与旧版提交钩子

对照 SGLang 1.0.0 的 `hybrid_linear_attn_backend.py`，图捕获和回放共用 `init_forward_metadata_out_graph`。插件的 `_replay_metadata` 接收该入口传入的 `ragged_verify_layout`，按批次大小和草稿宽度补齐布局，原地更新 `query_start_loc`。EAGLE 直接验证优先读批次布局，缺失时兼容旧版 `spec_info`。空批次在刷新请求行之前返回。官方两个后端均从 `mamba2_metadata` 导入 `ForwardMetadata`，空批次和正常批次使用同一类。缺少 `state_layer_cache` 或 `relayed_commit_state_slots` 时，保留原有提交逻辑。

本次仅改 KDA 后端、推测解码提交钩子、GLM 运行时测试及开发记录和导览。四项回归在修复前均失败。Python 3.12 与 CPU Torch 2.6 下，GLM-5.3 测试 41 项、相关契约及回归 87 项通过。另抽取官方图入口、回放方法和元数据类联测，固定缓冲区依次得到 [0, 4, 8]、[0, 2, 5]、[0, 3, 3]、[0, 4, 4]，与原生偏移、缓存及跟踪索引一致。首次及已有请求行时的空批次均返回 [0]、空缓存索引和零逻辑 token。

扩展检查中，L2Norm 和 Qwen 链接器因环境缺少 SGLang、Triton 或 AITER 报错，依赖外部源码的比对跳过。未运行需要拉取 Git 引用的迁移测试、浏览器交互、HCU 图捕获与重放、模型精度或性能验证。
## 2026-12-18 SGLang 1.0.0 多 AROUND 注册审计

在 55c9f567 上读取两个 SRT 入口，使用官方 1.0.0 的 HookRegistry 和环境字段，在 CPU 子进程模拟 HCU 与算子依赖。首次执行已有多层包装，再次直接调用还会追加注册。两个互斥入口现在共用进程内注册状态，先检查 MiniMax 是否被选中。重入不追加，注册异常原样抛出，部分失败后在注册表重置前拒绝重试，避免重复应用已有副作用。

按注册先后列出本次观测到的 19 个目标。位置相对 `hcu_sglang/`，从左至右为内层到外层。除标注已移除的位置外，行号对应修复后的注册调用。可选项包含 GEMM、同时打开的 Qwen INT8 和 FP8 融合，以及 MiniMax HiSparse、CP 和诊断。逐项条件见 `hook_guard.SAFE_AROUND_PAIRS`。

| 完整目标 | 注册位置 | 调用与回退 |
|---|---|---|
| `sglang.srt.model_executor.model_runner.ModelRunner.load_model` | `weight_cache/__init__.py:50` → `layers/gemm/hooks.py:92` | 加载时设置草稿上下文，返回后才做可选 GEMM 转换。 |
| `sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.prepare_paged_mha_query` | `layers/attention/flashattention_backend.py:50` → `layers/attention/flashattention_backend.py:50` | 同文件第 42、46 行分别处理无 RoPE 的 BF16 查询和缺失的 descale。外层先调用内层，保留现有顺序契约。 |
| `sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend.init_forward_metadata` | `layers/attention/dsa_empty_batch.py:55` → `mem_cache/glm5_layer_split.py:185` | 分层页配置总会继续调用，内层只接管空验证批次。 |
| `hcu_sglang.layers.attention.glm5_next.dsa_backend.NativeSparseAttnBackend.init_forward_metadata` | `layers/attention/dsa_empty_batch.py:60` → `mem_cache/glm5_layer_split.py:190` | 自有后端复用相同的页配置和空验证逻辑。 |
| `sglang.srt.layers.quantization.w8a8_int8.W8A8Int8MoEMethod.process_weights_after_loading` | `layers/moe/deepep_fp8.py:729` → `layers/quantization/w8a8_lightop.py:200` | LightOp 与 DeepGEMM 加 DeepEP 的后端选择互斥。 |
| `sglang.srt.layers.quantization.compressed_tensors.compressed_tensors.CompressedTensorsConfig.get_moe_scheme` | `layers/quantization/w8a8_aiter.py:111` → `layers/quantization/compressed_w4a8_int8_moe.py:182` | 外层处理无激活量化或通道 INT4，内层先调用原方法再处理动态 INT8 的特定异常。 |
| `sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head` | `layers/quantization/channelwise_fp8_heads.py:31` → `layers/glm53_decode.py:678` → `layers/gemm/hooks.py:92` | 可选 BF16 提供方优先，未命中进入 GLM 非 FP32 或通道 FP8 的 FP32 路径。显式传入 `out=None` 时仍可命中 GEMM 和通道 FP8。传入缓冲区时交给原方法。 |
| `sglang.srt.mem_cache.storage.mooncake_store.mooncake_store.MooncakeStore._get_hybrid_page_component_keys` | `mem_cache/cpu_cache.py:169` → `mem_cache/qwen_direct_linker.py:295` | Qwen 专用格式生成打包键，其他布局交给 CPU 缓存分支。 |
| `sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_hybrid_linear_kv_pool` | `mem_cache/glm5_index_cache.py:59` → `mem_cache/hcu_mha_pool.py:216` | MHA 类替换后继续调用，GLM 索引上下文在退出时恢复。 |
| `sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost._backup_from_device_per_layer` | `mem_cache/glm5_layer_split.py:218` → `mem_cache/dsa_layer_split_integration.py:303` | 打包草稿仅由所属分片备份，其他情况沿用内层映射。 |
| `sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.load_to_device_per_layer` | `mem_cache/glm5_layer_split.py:223` → `mem_cache/dsa_layer_split_integration.py:299` | 打包草稿仅由所属分片加载，其他情况沿用内层映射。 |
| `sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward` | `models/qwen/qwen3_5.py:37` → `models/qwen/qwen3_5.py:56` | 输出投影的 FP8 和动态对称 INT8 量化类型互斥。 |
| `sglang.srt.models.qwen3_5.Qwen3_5AttentionDecoderLayer.forward` | `models/qwen/qwen3_5.py:73` → `models/qwen/qwen3_5.py:73` | INT8 与 FP8 各自管理投影上下文，都调用原方法。 |
| `sglang.srt.models.qwen3_5.Qwen3_5LinearDecoderLayer.forward` | `models/qwen/qwen3_5.py:73` → `models/qwen/qwen3_5.py:73` | 与注意力解码层相同，投影改为 GDN 输入。 |
| `sglang.srt.models.qwen2_moe.Qwen2MoeMLP.forward` | `models/qwen/silu_int8.py:24` → `models/qwen/silu_fp8.py:20` | 动态对称 INT8 与可接收 FP8 输入的下投影分开选择。 |
| `sglang.srt.speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2._forward_decode` | `models/minimax_m31_seq_lens.py:167` → `models/minimax_m31_hisparse.py:200` | HiSparse 分支自行消费已发布长度，未命中由内层消费后调用原方法。 |
| `sglang.srt.models.minimax_m3.MiniMaxM3MoE.forward_deepep` | `layers/moe/minimax_m31_prefill_overlap.py:179` → `models/minimax_m31_decode_diagnostics.py:112` | 预填充分支按条件接管，外层诊断总会继续调用。保留原有 DeepEP 注册入口，未启用或验证实验性 HIPC 分支。 |
| `sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent.build_external_linker_transfer` | `mem_cache/cpu_cache.py:169` → `mem_cache/qwen_direct_linker.py:292`（基线，已移除外层） | 外层完全覆盖内层，传输键与槽位分配相同。完整入口只注册内层，保留独立模块调用行为。 |
| `sglang.srt.mem_cache.unified_cache.components.mamba.MambaComponent.update_external_linker_load` | `mem_cache/cpu_cache.py:169` → `mem_cache/qwen_direct_linker.py:292`（基线，已移除外层） | 外层覆盖准备和取消阶段，内层已负责相同的请求状态交接。完整入口只注册内层，保留独立模块调用行为。 |

过滤器核对完整目标、条数、插件名、发行包及警告格式。只有 LM head 与 MiniMax MoE 允许三层。其他插件参与、来源未知、额外层数或未知目标继续告警。设置 `HCU_HOOK_KNOWN_PAIRS=0` 可恢复提示。

- 用官方 1.0.0 注册器和离线替身分别运行五组 CPU 注册回归。默认 HCU 和可选组合分别有 10 和 15 个多层目标，MiniMax 可选组合有 2 个，Kimi 精简入口与 MiniMax 默认入口均无多层目标。
- `tests/test_around_hook_pairs.py` 比对重复注册、`reset()` 和直接清空注册表后的完整目标、个数与顺序。两个 Mamba 外部链接器仍各由 CPU 缓存注册一次。缓存索引、DSpark、MiniMax 诊断与 GEMM 按注册表补回钩子，避免重复修改宿主类。
- 本地检查覆盖 L0、导览构建和契约测试。契约检查使用官方源码片段和 CPU 依赖替身。保留此前核对的 Indexer 和 SlimQuant 实现指纹与来源指纹。本次修复的文件未被 JSON 中的 AST 指纹覆盖。未验证设备推理、浏览器截图或远端 CI。
## 2026-12-17 MiniMax H3 TeaCache 迁移到 SGLang 1.0.0

基于 `release/sglang_v1.0.0` 的 `e356301`，迁移 0.5.22 的 #267（`92ca9a1`）。
上游 H3 默认拒绝 TeaCache，插件仅对基础采样器显式开启的请求接管校验与跳步，
复用 DiT 的 Spectrum 分支入口而不启用 Spectrum。保留 1.0.0 独立扩散注册表，
新增 7 个 Hook 并同步目标清单和注册测试。未开启时沿用原路径。

请求使用 `quality="lossless"`、`enable_teacache=true`，可选
`teacache_params={"teacache_thresh":0.1}`。关闭 Spectrum、Cache-DiT、rollout、
编译、breakable CUDA Graph 和 FSDP，保持 AdaLN 常驻。缓存按请求隔离；
SP/TP 使用跨卡判定，逐层卸载时先预取第 0 层，再计算探针。Sol-Attn 切换步强制计算。

验证使用 0.5.22 Cookbook 依赖镜像、上游 `v1.0.0` 的 `python/`、本插件及
adapter-das `5055932` 源码优先。运行 `python -m pytest -q tests/test_minimax_h3*.py tests/test_diffusion_plugin_registration.py`：
30 项通过、11 个子测试通过，25 项独占 GPU 融合测试跳过。独立进程调用
`minimax_h3.register_hooks(HookRegistry)` 和扩散注册表 `apply_hooks()`，确认新增
7 个目标均已应用，实际构造采样参数验证默认关闭、显式开启及视频字段透传。
环境有 DTK 解包告警，未验证完整 1.0.0 镜像、真实多卡推理、视频精度和性能。

## 2026-12-17 SGLang 1.0.0 的 GLM 分离与 KVStorage

本次在发版线的 HCU 插件中适配 GLM-5.3 P/D 与 GLM-5.3-Flash EPD。
以解包的 SGLang 1.0.0 为准，按 `hcu-plugin-dev` 核对插件入口、运行时归属和
验证边界。范围限于 `disagg/`、分离注册入口、草稿 VP 校验、测试和本页导览。
历史记录中的分离签名缺口在本节跟踪，调度器、注意力和模型量化的其他迁移另行验证。

1. `integration.py` 按存储能力选择挂钩。1.0 直接使用原生队列、传输类和请求所有权，
   保留 `move_transferred_with_outcomes` 的失败裁决、延迟释放和首 token 提交。
   `admission.py` 在官方预分配函数的容量分支上加入跨 rank 表决和失败处理，
   上游条件或分配位置不匹配时停止适配。`storage_queues.py` 检查前缀、增量、
   每个窗口的尾长及树缓存，失败时释放本次新取的行、状态、增量页与 HiSparse 主机资源。
2. Prefill 在注意力 TP 和 CP 组内按请求及房间号对齐，先预留元数据再初始化发送端。
   PP 使用原生异步共识表和流水线消息传递前缀及准备结果，全部阶段同意后才转移请求。
   `pp_nextn.py` 补齐非首段 CP 输入、末段嵌入权重、草稿内存查询范围和种子坐标。
   无 MTP 的 P 清空未写入的草稿字段，用负一表示缺失的 Index-K 种子。
   有 MTP 的 PP2 P 沿用官方 EAGLE relay，要求单层、关闭 overlap 及 PP spec 开关。
   草稿 VP 大于一时要求 PP、CP、DCP 均为一。
3. `kv_storage.py` 将静态 MLA、Index-K 和压缩尾部的指针按 LayerSplit 归属映射到
   模型层号，草稿从目标层数起编号。沿用原生状态注册顺序，静态池的 sub-pool 与
   wire key 保留空值，具名池使用存储返回的值。KDA 沿 MAMBA 组件按重复层号、
   切片维度与外层行数配对。EPD 比较实际缓存布局和字节跨度，允许 E/P 裁剪 INT8
   与 D SlimQuant W4A8 使用不同权重量化。保留原有 0.5.22 调用入口。

本机验证使用 Python 3.12。将 `SGLANG_SOURCE_ROOT` 指向含 `sglang/` 的解包目录，
运行 `python3.12 -m unittest discover -s tests -p test_pd_kv_storage.py -v`。
19 项专项测试通过。测试执行上游选定的 Python 函数，以 CPU 张量、模拟进程组和模拟传输端检查
层配对、状态注册、KDA 传输地址、窗口分配、回滚、队列交接、PP2 与 CP 末行。
完整仓库测试在同环境的基线和改动版均有 19 个错误，涉及 Triton、AITER 导入和
本地监听权限。导览重建、快照校验、L0、Python 语法与空白检查通过。
本机无头浏览器启动后退出，未完成实际截图、目录交互和窄屏验收。

尚未进行多机 DCU 验收。需分别检查各角色镜像和共享库版本、实际挂钩命中与
RDMA 注册范围、分片写入及 ACK 后复用，核对 PP2 无 MTP 的 P 对接启用 MTP 的 D
时草稿首轮行为，以及 PP2 带 MTP 的末段接力。后续分开验证 CP 交错、LayerSplit、
HiSparse、HiCache 和外部存储，再做混合量化 EPD 同输入算子对齐、首 token
并列检查、长序列精度及并发压测。本次 CPU 结果不能证明上述配置已经通过实机验收。

### 2026-12-17 KVStorage P/D 复审修复

本轮只改动 `disagg/pp_nextn.py`、`disagg/storage_queues.py`、`graph_setup.py`、
`tests/test_pd_kv_storage.py` 和本页及其离线导览。运行时路径均相对 `hcu_sglang/`。

1. 第 02、03 套使用 Mooncake 时，两端在注册时交换每个辅助缓冲区的行宽。
   P 端按本地行宽读取，按 D 端行宽定位。D 端缺少行宽或行宽不足时由上游拒绝。
   无 MTP 的 P 把首个草稿概率置零。D 在传输和恢复完成、校验结束、缓存入树前，
   按请求行表清零独立草稿池中尚未受缓存保护的已提交 KV、对应 Index-K 页和该行的压缩尾部。
   保留目标 KV、共享前缀和有种子的请求。首轮把已接收的末 token 作为概率为 1 的候选，
   隐状态置零，缺失的 DSA 种子交给 EAGLE 即时重算，候选仍由目标模型验证。
   这条回退没有重算真实提示词草稿 KV，首轮及后续接受率仍需实测。
   无种子 GLM 路径限单层 top-1 EAGLE、独立 DSA 草稿池和页对齐共享前缀，
   不支持 DCP 分片草稿行或 HiSparse。
2. 第 16 套在构造和初始化草稿图之前分别保存目标末段的 TP 组。DeepGEMM 首次预算和
   刷新均使用该组，单卡跳过归约。退出或抛异常时恢复外层上下文。
3. Decode 预分配期间暂存当前请求的 Session 接管调用。全组成功后再交接行和锁，
   否则按原回滚路径释放资源，允许同一 Session 用新请求重试。

使用同一份 1.0.0 源码和 Python 3.12.16 复验。新增 4 项用例均在修复前失败，
修复后专项 23 项全部通过。实测覆盖 64 字节写入 8192 字节行的非零槽位、
64 token 分页下的 BF16 和带缩放 Index-K、混合有无种子的批次、草稿图内 PP 改为 1
且 TP 被替换、跨 rank 表决失败后的流式 Session 重试。另在 CPU 上执行官方
`_commit_transfer_to_req`、`get_new_prebuilt_batch` 到 `draft_forward` 的选定函数，
用模拟模型和 131 token 输入验证 5/1/6，开启和关闭 overlap 时各 4 次草稿前向
读取的历史均为有限值。进程组单测使用模拟通信。本机 Gloo 绑定回环端口受限，
未完成四进程验证。未实测多机 DCU、RDMA、真实图重放、模型精度和性能。

专项之外，Ruff、Python 编译、导览重建和快照校验、6 项导览测试、L0 与
`git diff --check` 通过。新增章节锚点可解析。与改动前对照，本页有 3 个既有的
Qwen-Image 和 Diffusion 目录锚点未解析，本轮未修改。无头浏览器启动后退出，
未完成桌面和窄屏截图及交互验收。

### 2026-12-18 KVStorage 与 DeepSeek-V4.1 分离注册合并验证

在 SGLang 1.0.0 上，分离入口先注册通用 P/D 和 GLM5，再注册 DeepSeek-V4.1
的状态布局、CP 索引过滤和重复状态传输判断。两个模型共用的 `setup_state_kv_args`
先由 KVStorage 包装原生调用，随后由 V4.1 钩子补齐对应池的传输描述。
KVStorage 的 Prefill 和 Decode 均沿用原生参数解析，旧版 GLM Radix MTP
放行逻辑仅作用于没有 KVStorage 的版本。

本轮用 Python 3.12 和 SGLang 1.0.0 源码执行 KVStorage 专项 23 项、
版本兼容 26 项、DeepSeek-V4.1 预填充调度 3 项、契约与导览 53 项，均通过。
版本兼容测试在导入时模拟了本机缺失的 AITER 兼容初始化。迁移契约测试通过
复制本地测试仓库对象和设置引用准备数据。另用原生 HookRegistry 模拟 HCU
注册，以模拟存储和原生调用返回值检查两种布局的包装顺序和结果。
未在 DCU 上验证多机 P/D、EPD、RDMA、图重放、模型精度和性能。

本页历史记录中的机器标识改为占位符。离线导览在构建时替换内网地址、用户主目录和
文档中的节点代号，保留原始 CI 配置与测试输入。L0、导览快照校验、桌面和窄屏
截图、搜索与章节跳转检查通过。全仓发现运行 610 项，跳过 31 项。另有 4 项因
缺少 AITER 或 LightOp 报错，2 项因 Indexer 和 SlimQuant 的 AST 哈希与契约
不符而失败。直接从合并基线重算得到相同差异，本轮未修改这些实现和契约。

### 2026-12-18 流式 Session 续轮预分配失败回滚

SGLang 1.0.0 的 Decode 预分配先调用 `commit_prealloc` 更新
`kv_committed_len`，再申请增量 KV。复用行从 64 扩到 128 个 token 失败时，
原先只回滚了分配长度，原生释放检查因提交长度仍为 128 而触发断言。
`storage_queues.py` 在全局失败时恢复复用行原有的分配长度、提交长度和滑窗
淘汰位置。仅释放本次分配返回的新位置，跳过与旧前缀共用的尾页。
原生释放按恢复后的长度读取行，扩展区的索引不再参与释放。HiSparse 要求
零前缀，不走本例的续轮增量路径。新行和准入队列的失败处理保持不变。

`tests/test_pd_kv_storage.py` 使用原生准入、预分配和释放函数，覆盖本地
分配失败和模拟双 rank 部分失败。Rank 0 分配失败，Rank 1 成功写入新增的
64 个位置后收到全局失败信号。修复前 Rank 1 以提交长度 64、分配长度 128
触发原生断言。修复后仅 Rank 1 释放一次增量，两端均以 64/64 进入原生释放，
各自仅释放一次原有的 64 个 token。Python 3.12 下 KVStorage 25 项、
AROUND Hook 3 项和版本兼容 26 项通过，版本兼容测试在导入时模拟了本机
缺失的 AITER 兼容初始化。未在 DCU 上实测多机流式会话。

## HCU MLA 在可分段预填充图中处理带前缀的请求

- SGLang 1.0 的通用图分支选择吸收式 MLA，将位置编码与低秩 K 拼接。HCU 的 EXTEND 路径转交 FlashAttention，写 FP8 KV 时缺少单独的 RoPE 张量，首层即失败。
- 调整 DeepSeek 后端选择和分块 MHA 核心：仅在非 CP、非推测的 HCU MLA 可分段预填充图中选择分块 MHA，按回放时实际行数和前缀执行注意力，补零其余输出。保留原有解码、普通预填充及其他后端路径。专家 GEMM 由独立 adapter 仓库处理。
- 运行 `python tests/runtime/hcu_mla_prefill_graph.py -v`，分支和有效行测试 2/2 通过。Kimi-K2.7-Code INT4 两层 TP8、BF16、FP8 E4M3 KV、page 64，预填充图和解码图捕获通过；23、9300、9370 token 请求均生成 4 token，最后一次命中 9280 token 前缀。两层用例不验证语义。未覆盖 CP、推测解码、全量数据集及其他模型。
- 完整模型 TP8 复测：保留 131072 上下文配置、8192 分块及预填充和解码图，8 个 TP rank 均记录 Marlin 两阶段 GEMM。默认聊天模板的问候、上下文记忆与算术、Python 函数、8728 token 跨块标记提取均正常停止。未压测最大上下文及 64 并发。

## 2026-12-18 SGLang 1.0.0 KDA 投机状态与 HookRegistry 空表复位

在 `14827e08`（#304）上合入 #316，修改 KDA 后端、投机提交、ReplaySSM 内核、延迟提交建池条件及 Hook 注册保护。保留 Qwen4 KVStorage 的原生投机提交入口和 `_install_state_slot_hooks` 包装。

1. 普通 EAGLE 验证提交和 KDA 直接提交优先使用显式传入的 `state_slots`。省略时使用本次 forward 保存的槽位，避免请求行复用后写错状态。带 `state_pool` 的后端沿用 #304 的解析逻辑。
2. 在 `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`、HiCache 和 ReplaySSM 同时开启时，验证和提交都用物理槽读写持久状态，用 `state_slots.ring` 对应的请求行读写草稿窗口。两个池的容量可以不同。
3. 自适应草稿宽度从建池起禁用延迟提交，每轮直接提交。满足原有条件的固定宽度仍可延迟提交。
4. `hook_guard.register_once()` 在空表且零写入时失败，允许在 `reset()` 或 `clear()` 后重试。部分写入和缺少 `_hooks` 的情况仍受重复注册保护。

对照官方 SGLang 1.0.0 源码核查槽位、建池及注册表复位流程。本地 Torch CPU 环境通过 GLM 运行时、AROUND Hook、Hook 保护和工具契约共 50 项测试。工具契约在临时仓库中以本地对象复制和 `update-ref` 准备引用，保留原断言。另用官方 `forward_state_slots` 核对两种池、显式传槽与请求行开关的 8 种组合。L0 和离线导览检查通过。全仓测试受本地依赖限制，未执行 HCU 多卡、设备图回放和端到端精度验证。

## 2026-12-18 Qwen4-35B BF16 PLE 启动默认值

在 SGLang 1.0.0 分支的 Qwen4-35B-A3B BF16 配方中补齐 #213 所需的启动环境。
触发条件、覆盖方式和回退行为见[配置管理](configuration.md#qwen4-35b-a3b-bf16-的-ple-offload)。

模型配置与 BF16 PLE 表匹配、命令行显式启用 `--ple-offload-embedding` 且后端为
`pinned` 时，Plugin 在启动阶段自动补充 `HSA_USERPTR_FOR_PAGED_MEM=0`。
启动与分配阶段共用 PLE 结构判断。保留显式配置、关闭 pin 的选项和 GTT 不足时的注册回退。
Adapter 和其他模型的启动默认值保持不变。

在 Linux CPU 环境使用 SGLang 1.0.0 运行 96 项相关测试，全部通过。
另用模拟的 HCU 检测跑通 5 组真实进程重启测试。全仓 unittest 与基线 `d2bb01e`
均运行 703 项，出现相同的 2 项失败、9 项错误，另跳过 51 项。
本次未在 1.0.0 上验证 HCU 双卡分配、融合算子或端到端精度。
## 2026-12-19 FLUX.2-klein-9B FP8 权重和 gfx938 融合

沿用 SGLang 1.0.0 加载迭代器，支持直接加载官方打包的 E4M3 FP8 checkpoint。加载时校验 QKV、SwiGLU 和 AdaLN 的形状并按目标参数布局拆分。等 scale 的投影分片保留 FP8 原字节，静态标量 GEMM 沿用 `torch._scaled_mm`。

单卡 gfx938 的 FLUX.2-klein-9B 启用残差门控、带或不带残差的 AdaLN、单流 Q/K RMSNorm 和 VAE ResNet GroupNorm + SiLU。融合入口保持 BF16 中间舍入，并按布局和形状逐位比较后启用。AdaLN 在至少 1024 行且所有指针满足 16 B 对齐时使用 `dwordx4`，小形状和仅 8 B 对齐的输入使用 `dwordx2`。VAE 非连续布局回到原生。HIP 源码随 wheel 打包，运行时由现有容器中的 `hipcc` 编译，失败时沿原调用链回退。

早期隔离实验使用社区 SGLang 1.0.0、BW1101 gfx938、BF16、单卡 eager、1024×1024、4 步。各配置 15 次，基线、联合 8 B 和联合 16 B 混合版 HTTP 中位数分别为 1750.91、1686.94、1684.31 ms，同提示词和轮次的 JPEG SHA-256 一致。16 B 算子对拍覆盖五种行数、四种输入种子和有无残差。该性能数据来自隔离实验，验证范围集中于单卡 eager。

### 2026-12-23 Klein 9B gfx936 LayerNorm modulation

基线为 SGLang 1.0.0、adapter-das `b6c8735e`、sglang-plugin-das `a4288e0`、DTK 26.10 和 Torch 2.13.0，单卡 BW1000/gfx936（64 GB）。将原完整 HIP AdaLN 编译到 gfx936 后，88 组输入均出现 NaN。隔离探针观察到 `v_rcp_f32` 内联汇编对部分倒数输入返回 Inf。更换除法或编译器 reciprocal intrinsic 后仍有 52/88 组与 PyTorch LayerNorm 的 BF16 结果逐位不一致。

采用原生 LayerNorm 与 HIP 缩放、偏移融合的两阶段实现。`_flux2_norm_modulate` 的 AROUND Hook 接受单卡 gfx936、Klein 9B、连续 BF16 `[1, S, 4096]`、`S >= 512`、无 affine 的 LayerNorm（`eps=1e-6`）及满足 8 B 对齐的 modulation 行。HIP 保留每一步 BF16 舍入，编译缓存含目标架构。既有逐位验证和回退机制继续使用。原 gfx938 完整归约路径以及其他融合 Hook 的 gfx938 准入沿用原实现。

直接调用实际源码的 HIP 入口，覆盖 11 种行数、两种对齐、四个种子，88/88 组逐位一致。包含 100 次调用的三轮 GPU event 中位值，512 行的 LayerNorm + modulation 从 60.15 μs 降为 46.09 μs，1024 行从 98.60 μs 降为 55.39 μs，4096 行从 311.84 μs 降为 185.92 μs。

在真实单卡 BF16 服务中记录到 512、544、1024、1536、4096、4608 行的 Hook 验证成功。固定提示词、seed 42、4 步，512×512 和 1024×1024 各三轮，生成 PNG 的 SHA-256 全部与优化前对应图片一致。1024×1024 首次基线推理耗时 3.939 s，优化后分别为 3.583、3.372、3.361 s。基线只执行一次，端到端性能数据用于功能回归参考。新增 runtime 测试 21 项全部通过，既有 diffusion 注册测试在 release 基线和本改动均出现相同的 13 项失败（模拟平台缺少 `is_cuda` 等接口）。本次未验证 gfx938 硬件或多卡 FLUX。

### 2026-12-19 Klein 9B FP8 FlashAttention

通过[配置开关](configuration.md#flux2-klein-9b-的-fp8-flashattention)在现有 diffusion 注册器中按需注册双流与单流 forward Hook。复用原投影、输出层和单流 RMSNorm 归约。双流按文本、图像分别写入连续的 QKV 缓冲区，单流直接读取合并投影的跨步视图。Triton 保留归一化及 RoPE 的 BF16 舍入，按本次 DTK 复数乘法的运算顺序处理每八行中的最后两行。V 在前处理的另一个程序组转换，FA 读取三路 E4M3FN，输出 BF16。使用单位缩放，未引入动态缩放。

在 BW1101 gfx938、SGLang 1.0.0、官方 FP8 权重、torch_sdpa、单卡 eager 下，固定 1024×1024、4 步、seed 42、guidance 1，5 条提示词各 3 轮。原插件和开启后的 HTTP 中位耗时分别为 1280.30 和 1069.13 ms。两条流均打印命中日志，64×64 预热走原路径。开启后 15 张 JPEG 的 SHA-256 与独立 FP8 转换参考全部相同。此前隔离实验逐字节对齐 640 层次的 QKV，插件服务验证的是最终图片。未验证与 BF16 的画质等价性、其他软件版本和其他硬件。两组启动均记录了 AITER 注册告警，本路径直接调用 flash-attn。

## 2026-12-18 DSA backend get_schedule 1.0.0 兼容

承接 GLM-5.2-Channel-INT4-w4a8 起服。现象：DSA backend 构造阶段报 `TypeError: 'NoneType' object is not callable`，堆栈为 `current_dsa/backend.py` 的 `_validate_flashmla_sparse_q8_backend(mixed_chunk_enabled=get_schedule().enable_mixed_chunk, ...)`。

- 原因：`current_dsa/backend.py` 用 `get_schedule = getattr(native, "get_schedule", None)` 从 `dsa_backend` 取跨版本符号；SGLang 1.0.0 的 `dsa_backend` 不再 re-export `get_schedule`（该函数在 `sglang.srt.runtime_context`），取到 None 后调用即崩。
- 修改：`hcu_sglang/layers/attention/current_dsa/backend.py` 补 fallback——`native` 无 `get_schedule` 时从 `sglang.srt.runtime_context` 导入，保证 compat 符号解析到可调用对象。
- 回归：`tests/runtime/dsa_flashmla_current.py` 新增 `test_get_schedule_compat_symbol_resolves`，断言 `B.get_schedule` 可调用。

## 2026-12-18 DSA backend mixed_chunk_enabled 1.0.0 兼容

承接 GLM-5.2-Channel-INT4-w4a8 起服。现象：DSA backend 构造阶段报 `TypeError: _validate_flashmla_sparse_q8_backend() got an unexpected keyword argument 'mixed_chunk_enabled'`。

- 原因：SGLang 1.0.0 的 `_validate_flashmla_sparse_q8_backend`（`dsa_backend.py:595`）已移除 `mixed_chunk_enabled` 参数；`enable_mixed_chunk` 相关校验在 1.0.0 的 `dsa_backend` 中已整体移除（无等价替代）。
- 修改：`hcu_sglang/layers/attention/current_dsa/backend.py` 删除 `_validate_flashmla_sparse_q8_backend` 调用里的 `mixed_chunk_enabled` 实参。
- 回归：`tests/runtime/dsa_flashmla_current.py` 新增 `test_flashmla_q8_validation_drops_removed_mixed_chunk_arg`，AST 检查该调用不再传 `mixed_chunk_enabled`。
- 验证：`py_compile` 通过；S5 上 GLM-5.2 INT4 起服到 ready。
- 未验证：DSA backend 构造全链路及 GLM-5.2 INT4 全链路精度。

## 2026-12-18 DSA backend Q8KV8 env 1.0.0 兼容

承接 GLM-5.2-Channel-INT4-w4a8 起服。现象：DSA backend 构造阶段报 `AttributeError: 'Envs' object has no attribute 'SGLANG_ENABLE_DSA_Q8KV8_TOPK_LENGTH'`。

- 原因：`current_dsa/backend.py` 读取 `SGLANG_ENABLE_DSA_Q8KV8_TOPK_LENGTH` 与 `SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION` 两个 Q8KV8 开关，但这两个 HCU 专用 env 未在 sglang 1.0.0 的 `envs` 注册（插件只在 backend 引用、未在 `environ.py` 注册）。
- 修改：`hcu_sglang/environ.py` 的 `_ENV_SPECS` 增补 `SGLANG_ENABLE_DSA_Q8KV8_TOPK_LENGTH`、`SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION`（均为 `EnvBool` 默认 `False`），由 `register_envs()` 安装到 `Envs`。
- 回归：`tests/runtime/dsa_flashmla_current.py` 新增 `test_q8kv8_env_fields_are_registered`，校验两个字段注册且默认 False。
- 验证：`py_compile` 通过；S5 上 GLM-5.2 INT4 起服到 ready。
- 未验证：Q8KV8 prefill 实际命中及 GLM-5.2 INT4 全链路精度。

## 2026-12-19 Qwen4-35B-A3B SlimQuant INT8 TP2 专家权重

SGLang 1.0.0 在 gfx936 和 gfx938 上显式选择 AITER，使用 BF16 激活、动态逐 token 量化、标准 TP2 分发、EP1、DP1、SiLU 且关闭 LoRA 时，优先匹配免重排 ASM。未命中 ASM 后，仅对 Qwen4 的 256 个专家、每卡中间维度 256、隐藏维度 2048、top-k 8 探测 AITER `moe_c`。其他形状及后端沿用原有选择。

旧路径在首次前向时给每层 W13 和 W2 分别附加 256 和 128 MiB 的重排缓存。新路径在加载后逐矩阵重排并写回原存储，保留参数对象、地址和加载器。重新加载前恢复原布局。各批次固定使用同一布局，缺少匹配配置时明确报错，避免其他内核误读权重。

使用海光 Qwen4-35B-A3B-channel-w8a8-slimquant 验证。两种卡型的单层同输入对比覆盖 1、4、48、192、2048 和 4096 行，输出与原 AITER 路径逐元素一致，恢复后的权重与原始字节一致。BW1000 64G 和 BW1100 96G 均以 `--mem-fraction-static 0.90` 完成图捕获和文本生成，保留 EAGLE 3/1/4。测试覆盖参数恢复和重复加载，未验证在线热更新、144G、全量精度或吞吐。

## 2026-12-19 Qwen4-35B-A3B BF16 默认使用原生分页 QSA 解码

SGLang 1.0.0 使用三维 KV 缓存时，原配方在 EAGLE Verify 图捕获期间进入 FlashAttention 的 varlen 实现。该实现通过 `.item()` 读取查询长度，触发捕获期间禁止的主机同步。

仅在 `qwen4-35b-a3b-bf16.yaml` 中将 `SGLANG_HCU_QSA_DECODE_IMPL` 默认设为 `native-paged`。显式环境变量和部署配置仍可覆盖默认值。全局默认、其他精度、Prefill 选项和原生算子的适用条件保持不变。不支持原生分页的输入仍沿用既有回退路径。

使用 SGLang 1.0.0 镜像，仅替换插件。BW1000 64G（E5M2 KV）和 BW1100 144G（E4M3 KV）均沿用原 Cookbook 的 TP2、`--mem-fraction-static 0.90` 和 EAGLE 3/1/4，未显式指定 QSA 实现。日志确认每台机器的两个 TP 进程均启用原生分页解码，并完成 Prefill、Verify 和 Draft 图捕获。两种机型各通过 6 个对话用例，批大小 1 和 48 的续写结果均符合预期，正常结束且投机验证计数非零。BW1100 96G 仅检查配方解析，未做实机测试。未验证 PD 分离、全量精度和吞吐。

## 2026-12-19 不完整 256 K tile 的批不再经 LightOp 分发进 smooth ASM

承接 Hy3-Channel-INT8-w8a8 在 SGLang 1.0.0 上 TP8 的模型 CI：提示为 17 或 31 个 token 的请求输出乱码，16 个 token 的请求正常，服务端无报错。与中英文、图回放和分词无关。

- 原因：TP8 下每个 rank 的共享专家 down 投影是 N=4096、K=192（1536 / 8）。多于 16 token 的批经 LightOp 公共分发（`lightop/gemmopt.py::gemm_w8a8_smooth` 的 `m > 16` 分支）不看 K，一律交给 smooth ASM 内核 `gemm_w8a8_smooth_asm`；该内核在 K 不是完整 256 tile 时算错，出错范围随 N 变化：N=4096 和 3072 时 17–32 token 整批非有限值，N=2048 到 64 token，N=1536 到 96，N=1024 到 128；K=384（一个半 tile）在 N 不超过 2048 时同样出错；K 是 256 整倍数时全部正确。17→20、31→32 的补齐批正落在其中。证据：CI 镜像 `sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-20261218-2204`（LightOp 0.6.0）单卡直调包装的两轮 K×M×N 扫描；TP8 单层随机权重玩具在 17→20 token 的批上复现非有限 logits。
- 修改：`hcu_sglang/layers/quantization/quant_ops.py::triton_scaled_mm` 在 HCU 上对 K 不是 256 整倍数、多于 16 token 的二维批直接调用 LightOp 自己的 Triton 内核（`lightop._lmslim_native.layers.gemm.int8_utils.matmul_int8`，即其分发器拒绝形状时的回退），有 bias 时同公共接口相加；与 `SGLANG_HCU_W8A8_USE_LIGHTOP` 的取值无关，与插件自己直调 ASM 的“完整 K tile”规则一致。16 token 及以下的批不经过该内核，路径不变。内核本身的缺陷在 LightOp，需另转 LightOp 组。
- 回归：`tests/runtime/quant_ops_gpu.py` 新增两条——(N=4096, K=192, 17/20/24/32 token)、K=320/448、N=2048/1024/1536 的出错点与图回放重放，断言不调用 ASM、输出有限且对浮点参考一致，并保留 K=512 仍走 ASM 的对照；`tests/runtime/quant_ops_dispatch.py` 新增两条分发用例，`test_tuned_configuration_bias_partial_k_and_large_m_preserve_triton` 的部分 K 变体改为断言直接走 Triton 内核。
- 验证：同一份用例打到修复前的线头（`daa6769b`），带卡两条红（调用了 ASM；回放数值对不上），修复树上 5 条全过；分发用例在修复树上 9 条全过；本机 L0 passed（1182 py）。修复树上 N=4096、K∈{64,128,192,256,320,384,448,512,768,1664}、M=1..256 的扫描全部无错。TP8 单层随机权重玩具（`--load-format dummy`）换成修复树后，6 个批次（含 17→20 token 的补齐批）回放与 eager 逐位相同、logits 全部有限，而修复前 17 token 批的 logits 为 NaN。
- 代价：N=4096、K=192 时 64–256 token 的批由 ASM 换成 Triton，每次调用慢约 0.05 ms（0.08 对 0.03）；2048 token 起 Triton 更快；解码批不变。
- 未验证：整机真实模型 17–32 token 请求的端到端复验（等空节点）。
- 补记（2026-12-20）：本笔没有更新 `tests/contracts/runtime_owned_sources.json`，`quant_ops.py` 的目标哈希与声明的增量都对不上，`tests/test_runtime_owned_sources.py` 在本线为红（2 failed，本笔之前 4 passed）。已把新增的辅助函数与规则块登记为两条反向替换并刷新目标哈希，回放后得到上游源哈希。
- 补记二（2026-12-20）：#333（`be511398`）合入后同一行再次对不上。它把 `_dsv41_prefill_arch` 接在 `_lightop_triton_int8_mm` 后面，中间只隔一个空行（上游源文件是两个），又在 `if dsv41_prefill:` 分支后多留一个空行；登记的 4 条增量删得掉它加的四个块，但这两处空行位移没有登记，声明的目标哈希也不是该文件的哈希。线头在 LF 导出上是 2 failed / 3 passed（127 个子用例），其余 63 行都过。在它的 4 条之后补两条空行增量（各 `once`），并按合并后的文件重算目标哈希；这一行 14 条增量回放后得到上游源哈希。

## DeepSeek V4.1 Flash 1214 的 INT4 Engram 和 P/D 投票

- 将临时兼容模块中的查表逻辑移入 plugin。HCU 上的 `deepseek_v41` 声明 `engram_embed_quant=int4` 时，解码层选用 `Int4Engram`，其他量化格式沿用原实现。无需覆盖 SGLang 安装文件或改动 adapter。
- 仅支持每个 TP rank 独立持有的 CPU 分片，行宽 256，每 32 个值共用一个 BF16 缩放因子，零点为 8。加载时检查 `weight_packed`、`weight_scale`、`weight_shape` 的类型、形状和完整性。非本分片的行输出零，继续使用 SGLang 的通信路径。
- Decode 预分配阶段的可选条件可能为 `None`。投票前将其转为布尔值，当前 rank 以 0 参与归约，避免 `int(None)` 异常。
- SGLang 1.0.0 容器中，`pytest -q tests/runtime/test_engram_int4.py` 通过 4 项，指定 `SGLANG_SOURCE_ROOT` 后 `python -m unittest discover -s tests -p test_pd_kv_storage.py` 通过 26 项。抽取 1214 权重第 1、14 层的首段、中段和尾段，各取 64 行，INT32 和 INT64 索引的 DCU 输出均与 CPU 解包结果逐元素相等。
- 两个分片在单卡上分别验证。本次未用集成后的 plugin 重启完整模型或复跑多机精度。此前 IFB 与 P/D 分数来自临时兼容模块。

## 2026-12-20 SGLang 1.0.0 上的 DeepSeek V4.1 Flash P/D 优化

### 迁移范围

在 `d0e8a17` 上对照本地 `main` 的 `3bdbf7a`，逐项合入以下运行时代码及配套测试，保留 1.0.0 的模型加载、KV 存储和共享专家接口。adapter 不变。

| 来源 | 合入内容 |
| --- | --- |
| `a1b135d` | 挑选 DSPARK 分块预填充、P/D 轮询和完成队列相关改动。保留 1.0.0 已有的图捕获回退和原生缓存插入结果复用。 |
| `63c5dcb` | mHC 预填充投影的 whole-K Triton 路径。 |
| `ac69725` | CP 解码稀疏 KV 的索引顺序和边界处理。 |
| `2322db5` | 限制 LayerSplit CP 预填充时稠密 MQA logits 的临时空间。 |
| `3bdbf7a` | W4A8 投影和 MoE、DSPARK、DeepEP、窗口 KV 传输、NUMA 以及多模态 EPD 依赖。保留上游来源记录及 EPD 示例。 |

### 1.0.0 接口处理

- 保留原有 INT4 Engram 分片选择和 Decode 预分配投票。共享专家路由读取 `num_shared_topk_slots`，视觉路由已追加的共享列不参与路由专家重映射。
- 沿用 1.0.0 的压缩线性层和草稿 logits 注册入口，分别分派量化输入及词表并行路径，避免重复注册。同版本多模态类型从 `req_types` 和 `multimodal.modality` 导入。
- 记录变更后的实现哈希，保留历史来源哈希和逆向还原规则。单测按 1.0.0 的原生 mHC 和路由接口构建测试桩。

### 验证边界

在 gfx936 上，小于 4096 行的非空输入避开不支持该形状的 BF16x3。BF16 FlashMLA 同时使用主 KV 和额外 KV 时回退至分块 PyTorch 实现。原生 1.0.0 使用插入返回的节点保护缓存，不重复挂接旧版 SWA checkpoint 回查逻辑。

SGLang 1.0.0 同镜像隔离测试通过 116 个专项用例及 75 个子用例，另有 26 个 P/D KV 存储用例通过。通用单测发现扩散模型 FP8 注册列表预期缺少 requantize_with_max_scale，在原提交 d0e8a17 的同一测试中复现。未验证 EPD 多模态集群、其他芯片及所有可选算子的同输入数值对齐。服务压测与完整题集结果另行记录。

双机首启暴露两个仅在实际服务配置下触发的问题。预填充融合边界按 1.0.0 从 layernorm 导入 RMSNorm 内核。原生模型没有 determine_num_fused_shared_experts 时，沿用 1.0.0 的 get_num_fused_shared_experts 读取加载器选择。静态检查通过，双机结果另记。

统一预填充会在 P 进程加载 HCU mHC 边界，设备检测改用 sglang.srt.utils 的 1.0.0 导出。D 进程没有启用该路径。

DSPARK 草稿层在 SGLang 1.0.0 上关闭 `uses_expert_location`，让原生加载器按 EP rank 分配逻辑专家，避免套用主模型的静态专家重排表。旧版继续使用 `_weight_loader_physical`。在安装 1.0.0 的环境中执行 `python3 tests/runtime/dspark_expert_loading_cpu.py` 可验证权重与量化尺度的分片、共享专家及主模型重排。

当前 1.0.0 adapter 缺少 `sgl_kernel.dsv41_int8`。未开启打包服务时，gfx936 上符合形状的 WoA 投影沿用本分支的原生 HIP 内核，其余投影使用原有逐组 INT8 实现。提供新模块的环境继续使用服务入口。`HCU_PLUGIN_RUN_GPU_TESTS=1 python3 tests/runtime/channelwise_int8_native.py` 已验证数值、图回放和双流。

SGLang 1.0.0 的原生 `StateType` 没有 `DSV41_SWA_WINDOW`。DSPARK 握手和传输通过插件协议识别窗口组件，兼容原生双 SWA 布局。`test_dsv41_pd_window_transfer.py` 直接传入原生 SWA 和插件窗口枚举，避免替换原生枚举后漏测。

## 2026-12-20 GLM-5.3 Channel W4A8 的 DeepEP 默认 runner

2026-12-18 CI F 组未指定 MoE runner 时，DeepEP 保留了 `auto`，量化分发落入仅支持标准分发和 EP=1 的 Triton 路径。现在 `server_args_hooks.py` 在 SGLang 1.0.0 完成 A2A 解析后、草稿模型继承默认值和运行时初始化前，通过参数声明将匹配的 `auto` 解析为 `deep_gemm`。显式 runner 和非 DeepEP 的 TP8 路径保持原行为。

识别复用 `serve_defaults.py` 中的主模型类型、层数、隐藏维度、专家数和 compressed-tensors 量化组检查。优先读取 `hf_config`，缺少量化信息时读取模型目录的 `config.json`。仅对 HCU 上的 GLM-5.3 Channel INT4 权重和动态 token INT8 激活启用。量化方法选择和 Triton 的 EP=1 限制均未改动。

本地 CPU 回归覆盖配置来源、字符串与枚举、显式选择、设备及模型排除条件，并验证分发构造出 `HCUW4A8Int8DeepEPMoEMethod`。隔离运行官方解析和初始化函数，确认草稿默认继承及显式值保留。GLM 运行时、启动默认值、钩子与工具契约用例通过，工具契约使用本地对象准备测试引用。额外源码快照检查仍有基线已有的 `quant_ops.py` 哈希差异。未在 HCU 实机运行 F 组或验证生成精度。

## 2026-12-21 HCU current_dsa Indexer 禁用 CUDA 专属融合路径

- 原因：HCU 在 `adapter` 侧将 `_is_cuda` 暴露为 `True`。`hcu_sglang/layers/attention/current_dsa/indexer.py` 中 `Indexer.__init__` 判断 `use_dsa_indexer_fusion` 时未排除 `_is_hcu`，导致构建了仅 CUDA 路径使用的 `wk_weights_proj` 而未创建 `wk` / `weights_proj`；而 `_is_hcu` 的前向分支（`_get_q_k_bf16`、`_weights_proj_bf16_in_fp32_out` 等）均直接访问 `self.wk` 与 `self.weights_proj`，在 GLM-5.3 验证图捕获时必现 `AttributeError: 'Indexer' object has no attribute 'wk'`。同时 `hcu_sglang/serve_defaults.py` 的 `_GLM53_BASE` 未补齐与 `adapter` 约定由插件接管的 `SGLANG_DISABLE_DSA_INDEXER_FUSION=1`。
- 改动：
  - `hcu_sglang/layers/attention/current_dsa/indexer.py`：`self.use_dsa_indexer_fusion` 条件补充 `and not _is_hcu`（与 `glm5_next/indexer.py` 保持一致），保留非 HCU CUDA 原有融合路径。
  - `hcu_sglang/serve_defaults.py`：`_GLM53_BASE` 补充 `"SGLANG_DISABLE_DSA_INDEXER_FUSION": "1"`。
  - `tests/contracts/runtime_reviewed_definitions.json`：刷新 `Indexer` 与 `Indexer.__init__` 的 `owned_ast_sha256` 及适配说明。
  - `tests/test_dsa_indexer_hcu_fusion.py`、`tests/test_glm53_serve_defaults.py`：新增并补齐 HCU/非 HCU CUDA 构造与默认环境变量回归单测。
- 实际验证：
  - 本地 L0 门禁：`python3 ci/l0_gate.py`、`python3 tools/build_migration_plan.py --check`、`python3 tools/build_guide.py --check`、`git diff --check` 通过；`tests/test_dsa_indexer_hcu_fusion.py`、`tests/test_runtime_triage.py`、`tests/test_runtime_owned_sources.py`、`tests/test_glm53_serve_defaults.py` 全通过。
  - 8 卡 gfx938 144G 实机（SGLang 1.0.0 容器同步本修复 + `release/sglang_v1.0.0` 最新插件/适配层 + `#335`/`#394`）：`GLM-5.3-Channel-FP8-w8a8` IFB `DP8EP8` 与 `DCP4` 两套配方均完成权重加载、CUDA Graph 捕获并正常就绪（`/v1/models` 200），算术请求（`17 * 23`）均输出正确结果 `391`。
- 未验证：
  - `GLM-5.3-Channel-INT4-w4a8`（TP8 / DP8EP8 / DCP4）与完整精度基准评测待实机空闲节点复验；`GLM-5.3-Flash` 实机复读与 VMFault 属独立问题，不在本笔改动范围。

## 2026-12-21 DeepSeek-R1 的 FlashMLA 索引和共享专家路由

基于 `release/sglang_v1.0.0` 的 `7d56ab8`，保留已有的 FA3、请求调度和 TopKConfig 适配。HCU MLA 的普通执行、图捕获和回放统一调用宿主索引内核，按输出宽度计算第二维网格。旧宿主缺少分块函数时使用一维网格。DeepSeek-V2 优先读取宿主暴露的融合专家数，带偏置的分组路由按门控实际输出宽度计数，仅在已有共享列时将其排除在路由重映射之外。

CPU 用例 `tests/test_deepseek_mla_routing.py` 验证空输入、一维和二维网格、8 个路由专家加 1 个共享专家的门控入参，以及有无共享列时的重映射输入。未在此分支运行 HCU 推理或验证生成精度。本机未安装 SGLang，宿主路由源码对比跳过。

## 2026-12-21 GLM-5.3-Flash 共享专家与 MTP seed 修复

### 主模型和 NextN 独立计算共享专家

GLM-5.3-Flash Channel FP8 在 TP8、IFB 和 HiCache 下出现严重复读。此前逐层排查发现，主模型只提供了共享专家融合的禁用条件。SGLang 1.0.0 的 `resolve_shared_experts_config()` 因缺少计数方法，返回允许融合但融合数为 0 的配置。权重加载器把共享专家改名为 `experts.288`，MoE 跳过独立计算，路由却只产生 8 列，45 个 MoE 层均漏算共享专家。此前测试的 LightOp 版本在请求 8 路并融合 1 个共享专家时只保留 7 个路由专家，请求 9 路则不受支持。

`glm5_next/model.py` 在 HCU 上明确禁用融合，保留 8 个路由专家和独立的 `mlp.shared_experts`。两个主模型入口继承同一判断，纯视觉模式不构建语言层。补齐 `num_fusable_shared_experts()` 后，满足原有条件的非 HCU 路径可以报告共享专家数。加载器统一读取 `get_num_fused_shared_experts()`，不再由开关反推数量。

在 EAGLE 模式下，SGLang 1.0.0 的 `_config_draft_model()` 会将 `Glm5NextForConditionalGeneration` 切到对应的 NextN 类，保留 `Glm5NextForCausalLM` 原名。纯文本 NextN 的验证使用显式架构名。上游 `_initialize_model()` 分别解析主模型和草稿模型，在构造时临时应用配置并保存到各自实例。

NextN 继承的 DeepSeek 判断在请求强制融合时会跳过架构检查。`glm5_next/nextn.py` 的两个草稿入口在 HCU 上复用主模型判断，其他设备保留父类策略。草稿构造器已读取解析后的数量，加载时仅取预测层并映射到 `model.decoder.mlp.shared_experts`。主模型跳过该层。量化精度与路由核均未改动。

`tests/test_glm5_next_shared_experts_fusion.py` 用 `SGLANG_SOURCE_ROOT` 指向含 `sglang/` 的 1.0.0 源码目录，在 CPU 隔离硬件依赖，执行官方初始化、解析函数和模型权重加载方法。覆盖 FP8、INT8、W4A8、无量化、显式禁用和强制融合，检查主模型与草稿的配置和独立权重去向。两处源码差异登记在 `owned_model_sources.json`，保留原始来源哈希。

### 首次 draft extend 的 MTP seed 转换

DP8EP8 IFB 首题预填充时，NextN 的 `IndexTopKShareState.publish()` 已通过 SGLang 1.0.0 的 `write_mtp_seed()` 将逻辑位置映射为物理槽位。再次用槽位 256 到 283 查询仅 28 项的页表会越界。删除 `deepseek_nextn/methods/model.py` 发布后的重复调用及其模型开关，清理 `index_share.py` 中仅供该调用使用的两个函数。保留 worker 的 seed 策略与 Hook。

DSA 元数据按 `effective_forward_mode` 选转换方式，写入 seed 时传入当前 `forward_mode`。本例参与选行的请求原本就是 `EXTEND`，MLP 同步不会重标这类行。其他模式被重标为 `EXTEND` 时两者可能不同，旧的二次转换也要求原模式为 `EXTEND`。本次未改共享写入函数或 DSA 后端。

`tests/test_nextn_mtp_seed_single_localize.py` 在 CPU 执行 NextN 前向和发布路径，用 28 项页表模拟后端。修复前第二次查表触发 `IndexError`，修复后只转换一次，`[1, 2051]` 的 int32 seed 槽位及 `-1` 填充正确，源索引保持不变。worker 策略、GLM 相关回归和已审查定义合约通过。

此前直接运行 `tests/runtime/index_topk_share_cpu.py` 缺少 AITER。隔离硬件依赖后，SGLang 1.0.0 对函数执行 REPLACE 时生成包装函数，第 25 行的对象身份断言失败。另行核对包装目标，并在 CPU 执行公开写入和发布两条路径，选行时调用实际 DSA 转换方法，未选行时检查行序，两者均通过。

### 验证边界

本地 GLM、MTP seed、`index_share_scope_cpu.py`、模型来源和运行时合约回归通过。已在 8 卡 HCU（gfx938）上按完整原版配置实机复验两套 GLM-5.3-Flash Channel FP8 配方（TP8 + HiCache + EAGLE 3 steps 与 DP8EP8 + HiCache + EAGLE 5 steps）：主模型与 NextN 草稿模型在 TP8 下均确认自动命中 HCU 独立共享专家路径，两套服务均正常就绪，算术与中文问答请求全部 HTTP 200 正常停止、零复读、零 VMFault。导览已重建，浏览器连接不可用，未验收交互和窄屏截图；全量精度评测集、并发压测与长期稳定性尚未在本轮覆盖。

## 2026-12-21 EPD Encoder 媒体异常导入兼容

SGLang 1.0.0 将 `CLIENT_MEDIA_EXCEPTIONS` 移至 `sglang.srt.multimodal.media_io`。插件在解析 `EncoderMetaRegistry.publish` 和处理 `_stage_errors` 时仍从旧位置导入，导致健康检查返回 503。`hcu_sglang/disagg/encoder_errors.py` 统一延迟读取新位置，仅在缺少对应模块或符号时回退到 `sglang.srt.utils`。核对了 `disagg/` 的导入、`encoder_error_methods.py` 的运行时名称和 Encoder Hook 目标，保留现有方法及合约。

`tests/test_encoder_client_media_exceptions.py` 覆盖仅新位置、仅旧位置和两者共存的情况，3 项通过。`tests/runtime/dsv41_epd_cpu.py` 将固定快照中的请求类型与模态枚举映射到新版导入路径，保留旧异常来源和哈希校验。错误协议 5 项通过。该脚本全量 21 项中有 1 项仍在插件中查找已由宿主提供的 `can_replay_locally`，基线运行时代码也可复现，未调整图回放策略或断言。

单卡 GLM-5.3-Flash FP8 Encoder 启动一次，约 41.4 秒开始监听。首次 `/health` 在编译期间超过 30 秒，返回 503。同一进程启动后约 104.9 秒观测到首次 HTTP 200，随后再次返回 200，两次正文均为空。服务日志未出现上述媒体异常导入错误。停服后核对了原文件哈希、显存和端口。未验证跨角色联调或生成精度。

## 2026-12-21：HCU KDA 支持 FlashKDA 预填充

- `kda_backend.py` 将后端检查和原始 beta 激活交给 `kda_hcu.py`。在 `SGLANG_KDA_USE_HCU_OP=1` 下，指定 `--linear-attn-prefill-backend flashkda` 时仅在普通 BF16、头维 128、等形 Q/K/V、原始 beta、无快照且满足社区长度与安全门条件时进入 FlashKDA。保留按槽位读写 `[N,H,V,K]` 状态，捕获期间以及不满足条件时使用 HCU 分块实现；解码和验证仍要求 Triton。将预填充后端设回 `triton` 可回退。
- 更新 `tests/test_linear_attention_source_parity.py` 差异清单，容器内 8 项通过。`tests/runtime/kimi_flashkda.py` 在 BW1100 上 3 项通过：后端约束、原始 beta 与回退分支、两段变长输入（96、128 token，2 头，槽位 3、1）同输入对比 HCU 分块实现的输出与写回状态（rtol 0.03、atol 0.003）。未覆盖投机解码、极限并发和数据集精度。

## 2026-12-21：Kimi K3 系列 INT4 的 AITER W4A8 MoE

- `slimquant_w4a8_marlin.py` 在标准 TP、INT4 W4A8 开启、LightOp Marlin MoE 关闭且后端为 `auto` 时，在权重重排前根据 `SGLANG_ROCM_USE_AITER_MOE` 选择 AITER 或 Triton。显式后端优先。AITER 选核和执行均传入模型激活类型；SiTU 使用 `gemm1_alpha` 和 `gemm1_clamp_limit`，分别对应 4 和 25。可显式设置 `SGLANG_W4A8_TPMOE_BACKEND=triton` 后重启回退。
- `tests/runtime/fix_kimi_mixed.py` 4 项通过；单卡合成输入按 TP8 分片（896 专家、K=3584、N1=768、top-k=16）验证 M=1、128 输出非零且有限，未做逐元素精度对比。SGLang 1.0.0 配合 Adapter，双机 TP8 + PP2（60/33 层）关闭 DSpark 和 CPU Offload，Kimi-K3 INT4 和 Kimi-K3.1-Pro INT4 均命中 AITER `moe_c` 及 FlashKDA，完成捕图和四轮对话（提取、问候、记忆与计算、英译）。未验证数据集精度、性能和其他并行策略。离线导览已在仓库外重建并校验。由于整行内嵌历史内容触发术语合规检查，本次 PR 保留发布分支原快照，待单独处理导览更新；未做浏览器视觉验收。

## 2026-12-21 Qwen3.8-Flash-Next 的 QSA 捕图与 PLE 分片归约

- BF16、Channel FP8 和 Channel INT8 配方默认使用 `SGLANG_HCU_QSA_DECODE_IMPL=native-paged`，显式环境变量优先。W4A8 配方已有该默认值。
- `dp_reduce_scatter_etp` 在小消息和布局不匹配时都将 all-reduce 的返回值传给 `dp_scatter`。当通信后端返回新张量时，原输入仍是当前分片。保留原有阈值和两条 reduce-scatter 路径。
- 在 gfx938 上运行配方、PLE 和 QSA 原生解码测试，58 项通过。新增用例覆盖默认值、显式覆盖、原地归约和返回新张量的归约。另以 BF16 TP8 单卡形状和 E4M3 KV 验证 decode、target verify 捕图及重放，结果与参考计算一致。
- 此前在 SGLang 1.0.0 镜像上显式选择 native-paged 后，FP8 和 INT8 的 TP4 服务均完成捕图。W4A8 在四个 DP rank 各运行三次相同的中等上下文请求，仅应用两处归约修复后通过数从 6/12 提高到 12/12。当前分支未重跑整模，未验证 BF16 八卡服务、BW1000 上的 hipBLAS 分配失败、数据集精度或性能。

## 2026-12-21 HY3 在 gfx936 上使用 FA3 和 E5M2 KV

基于 `release/sglang_v1.0.0` 的 `1530e3c`。HY3 缺少两处架构匹配，导致参数解析回退到 Triton，单独保留 FA3 又会将 Query 转成 FP8。将 `HYV3ForCausalLM` 加入 `server_args_hooks.py` 和 `flashattention_backend.py` 的已有分支，保留原有 Hook 注册点。SGLang 1.0 会将补丁传播到已导入的引用。

使用 BF16、FA3、page size 64、`fp8_e5m2` 和 `SGLANG_KV_LAYOUT_HCU_FA=1` 时，Prefill 和 Decode 保留 BF16 Query。显式设置 K/V scale 仍会报错。关闭该布局时保留原有回退行为。本次未扩展 E4M3 或其他架构。

在相同镜像中运行 `tests/runtime/qwen4_fa3_resolution.py` 和 `tests/runtime/qwen35_fp8_fa.py`，新增用例在原实现上有 7 项失败，修复后共 116 项通过。指定 `GPU_ARCHS=gfx936` 后，基线和候选的 unittest 均运行 810 项，失败 1 项、错误 2 项、跳过 56 项，失败和错误的用例相同。

在 gfx936 上以 TP8 启动 Hy3-Channel-INT8-w8a8，设置 `HCU_SLIMQUANT=0` 和 `--disable-prefill-cuda-graph`，保留解码图。启动日志确认保留 FA3，KV 分配类型为 `torch.float8_e5m2`。健康检查返回 200，5 条中英文算术和常识请求均回答正确并以 `stop` 结束。此版本未复测 GSM8K 或性能。

## 2026-12-21 CP 前缀共识兼容 SGLang 1.0.0 MatchResult

SGLang 1.0.0 将 `MatchResult.swa_host_hit_length` 替换为多窗口映射 `window_host_hit_lengths`。`hcu_sglang/mem_cache/cp_prefix_consensus.py` 仍在 `around_core_match` 中直接读取 `swa_host_hit_length`，导致混合模型启用 CP 和前缀缓存时在预热或首次请求阶段抛出 `AttributeError`。

改动将 `_MATCH_FIELDS` 拆出 `swa_host_hit_length`，新增 `_match_values`：存在 `swa_host_hit_length` 时保留原字段路径；不存在时按 `cache.window_slots()` 固定槽位顺序读取 `window_host_hit_lengths`（无窗口槽位时取最大值或 0），保证跨 rank 集合通信张量长度一致。

`tests/test_cp_prefix_consensus.py` 保留原有旧版字段用例，新增 SGLang 1.0.0 空窗口槽位及多窗口分歧回退用例。

2026-12-21 在双机 16 卡环境下，Flash FP8 CP8 实机预热通过，未再触发读取 `swa_host_hit_length` 时的崩溃。正文推理暴露的 `current_dsa` CP8 topk 布局失配将另案跟踪。

## 2026-12-21 HYV4 在 SGLang 1.0 上使用交错 Prefill CP

基于 `release/sglang_v1.0.0` 的 `1530e3c`。HYV4 专用的模型检查已通过时，宿主的 `handle_context_parallelism` 仍会在 HIP 上拒绝 HYV4。通过同名解析钩子复用已有的拓扑和原生 attn_sink 校验，在宿主函数副本中扩展对应的架构判断。保留原函数的并行度检查和策略初始化。未匹配的模型、未启用 CP 的请求和无法识别的宿主判断沿用原处理逻辑。

HYV4 参数解析不再写入 SGLANG_ENABLE_CP_V2。仅当主架构为 HYV4ForCausalLM、开启 Prefill CP 且初始化了 InterleaveCPStrategy 时，HCU 的 enable_cp_v2() 才为 HYV4 自动开启策略路径。GLM DSA 保留独立判断，GLM-5.3-Flash 和其他模型沿用原有开关逻辑。实际分片仍取决于批次类型和各副本的 token 数。

验证配置使用 HY4-preview Channel INT4 W4A8、gfx938、TP8/EP8/CP8、interleave、dense TP1、DeepEP auto、DSA flashmla_sparse/flashmla_kv、E4M3 KV、NEXTN 3/1/4、关闭 Prefill 图、显存比例 0.80、解码图最大批量 16。模型有 `swiglu_limit=10.0`，默认 LightOp Marlin 路径在权重后处理时报错。启动前设置下列变量，使两种 DeepEP 模式共用 HIPC 权重布局。插件默认值保持不变。

```bash
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
```

收窄模型判断前，在 gfx938 上使用 SGLang 1.0.0 启动成功。健康检查返回 200，中文多轮和英文算术共 3 个回答正确。GSM8K 测试集前 200 题使用零样本对话、关闭思考、温度 0、top_p 1、最大输出 4096 token、并发 16，答对 193 题（96.5%），全部正常结束。另一节点的早期临时版本同题答对 192 题，跨节点对比不能证明单项改动提升了精度。

收窄判断后新增 HYV4 交错策略、关闭 Prefill CP 和 Zigzag 策略的回归测试。尚未重跑整模型。

## 2026-12-21 GLM-5.3-Flash 旧式 Prefill CP 的交错切分

- SGLang 1.0.0 在模型创建旧式 `attn_cp_metadata` 前初始化 `current_dsa`。原版 CP8 下，31 个真实 token 补齐为 32，每个 rank 只有 4 行 Q，短序列 KPool 却返回了 `[31, 2051]`。本地在原版复现了行数断言。
- `cp_helpers.py` 和 `dsa_utils.py` 共用切分判断。`current_dsa` 用 `is_glm5_next_hcu` 识别模型，仅为这类模型打开 `allow_legacy_uneven`。旧式交错切分排除草稿输入，用真实总长度检查下限，用补齐后的物理长度计算本地行数。其他模型保留真实总长度整除条件。无 KPool 的 `GlmMoeDsaForCausalLM` 在 31 个 token 时保留 31 行有效查询。保留 TopK 行数断言和末尾补 `-1` 的行为。
- CP-v2 策略激活时由策略切分查询。未激活时，Glm5Next 按模型入口的物理长度判断是否切分。模型可能在计划生成后将元数据换成旧式 `ContextParallelMetadata`，因此 KPool 和 MLA 按实际元数据类型选择收集方式。旧式路径直接收集并恢复交错顺序，原生 CP-v2 沿用策略。
- `current_dsa/backend.py` 给 KPool 保留全局压缩计划，用当前 rank 的请求、页表和有效行生成查询计划。`kpool_indexer.py` 在压缩前一起收集 K 和门控分数，恢复全局顺序并去掉补齐行。DeepseekV2 的 `attention.py` 在普通 MLA 路径恢复全局 KV，保留与缓存位置对应的物理行。延迟处理旋转位置编码的路径沿用原逻辑。
- 将仓库根目录和含 `sglang/` 的 1.0.0 源码目录加入 `PYTHONPATH`，用 Python 3.12 和 CPU PyTorch 运行 `python3.12 tests/runtime/test_dsa_cp_interleave.py -v`，10 项通过。覆盖 CP8 的 1、4、7、8、9、30、31、32、33 个 token、多请求 `[3, 5, 23]`、草稿、解码、目标验证、CP-v2，以及超过 2048 行的压缩、查询计划和 MLA。31 个 token 时，rank 0 得到 `[1, 9, 17, 25]`，rank 7 得到 `[8, 16, 24]`，末行补齐为 `-1`。
- 使用官方 CP-v2 补齐函数验证 31 个 token 时每个 rank 有 8 行物理输入。修补前在 32 个 token 时复现了压缩计划访问第 32 行、K 和门控分数仅有 4 行的越界。修补后开启 `SGLANG_DSA_KPOOL_DEBUG_BOUNDS=1`，在 32 和 2056 个 token 下分别验证策略未激活和模型覆盖策略元数据两条路径，压缩输入均只收集一次，写入边界检查通过。
- L0 和 `git diff --check` 通过。隔离设备相关的导入后，既有测试通过 100 项，跳过 2 项多卡测试。额外的全仓测试有 35 项环境依赖错误，和干净基线的报错用例一致。本地用模拟集合通信和设备算子检查分支命中、数据顺序与行数，尚未验证双机实卡通信、缓存写回、整模精度、图重放和性能。

## 2026-12-21 EPD 多模态接收器按注意力副本同步

SGLang 1.0.0 在 PP 首段只向目标 Attn-DP 副本广播工作请求。原接收器使用整个 TP 组同步启动错误、等待状态和失败信息，会等待未收到请求的副本。它还会把全 TP 人数传给 Encoder，导致 Mooncake 的完成计数或 ZMQ 的注册地址数量无法按预期达到阈值。

`hcu_sglang/disaggregation.py` 注册 `disagg/encoder_receiver.py` 中的两个 Hook，目标同步到 `tests/contracts/hcu_source_alignment_targets.json`。仅在调度器使用 Mooncake 或 ZMQ-to-Scheduler 且 Attn-DP 大于 1 时改变通信范围。保留原 TP rank、线程名和动态端口分配。Tokenizer、纯 TP 和 CP 与 TP 共享通信组的路径保持原行为。

- `MMReceiverBase.__init__` 完成后，接收人数取 Attn-TP 宽度乘以 CP 宽度。CP 为 1 时用 Attn-TP 组，只有 CP 跨多个 rank 时用 CP 组。两者均大于 1 时，先沿 Attn-TP 收集对象，再沿 CP 收集并按原 rank 顺序展开。
- `MMReceiverBase._process_waiting_requests` 仅对两维均需通信的副本，在执行期间通过带引用计数和 `finally` 还原的轻量分派上下文将针对复合副本 CPU 组的 `torch.distributed.all_reduce` 依次转发到 Attn-TP 与 CP 两个现有 CPU 组，不依赖运行时源码反编译，兼容前序 Hook 包装，也不新建进程组。
- `tests/test_epd_mm_receiver.py` 的无外部依赖回归用例默认覆盖全拓扑放置、三维混合两阶段 `all_gather_object` 与 `all_reduce`、前序 Hook 兼容、非目标组透传以及异常还原；令 `SGLANG_SOURCE_ROOT` 指向官方 1.0.0 解包目录时，额外执行全部官方接收器与 Encoder 释放端到端测试（8 项全通过）。
- 本地 L0、已有相关 CPU 测试 66 项、窗口传输及预填充准入测试 9 项、Python 语法和差异空白检查通过。离线导览在忽略目录重建并校验，保留仓库原快照。旧版 `tests/runtime/dsv41_epd_cpu.py` 固定的源码哈希与本次解包版本不同，未改动校验或计入通过项。未覆盖真实跨机集合通信、传输、整模生成、精度或性能。

## 2026-12-21 为 Qwen4-35B BF16 pinned PLE 设置分配阈值

在 Qwen4-35B-A3B BF16 启动配方中复用 PLE 形状、精度与 pinned 后端检查。启用 pinned offload 且 USERPTR 关闭时，自动设置 `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024`。保留已有分配器配置和显式覆盖，不改动内存分配实现。

在 SGLang 1.0.0 环境中运行 85 项配方及启动测试，全部通过。另对照 9 份 27B 配置和 1 份 35B 配置，检查默认值及显式覆盖。在 gfx936 双卡上清除全部 8 项手动配置后，Qwen4-35B-A3B BF16 两个 rank 都记录了 19.07 GiB 的锁页表。图捕获、健康检查和 3 个生成用例通过。未验证完整精度和性能。

## 2026-12-21 为 Qwen 27B 默认启用 AITER 线性注意力

新增 Qwen 27B 启动配方。识别 BF16 和逐通道 FP8、INT8 的稠密模型，在导入线性注意力模块前提供 `SGLANG_USE_AITER_LINEAR_ATTN=1`。保留配置文件和显式环境的优先级，不改动计算内核。

在 SGLang 1.0.0 环境中运行 95 项配方及启动测试，全部通过。另对照 9 份 27B 配置和 1 份 35B 配置，检查默认值及显式覆盖。在 gfx936 双卡上使用合并后的 27B 配方验证 Qwen3.6 BF16 和 Qwen3.8 INT8，各 3 个问答及 MTP 计数通过。测试将 Mamba 池上限设为 48，最大并发设为 8。未验证完整精度和性能。

## 2026-12-21 为 Qwen 27B 默认启用 HCU Causal Conv1D

新增 Qwen 27B 启动配方。识别 BF16 和逐通道 FP8、INT8 的稠密模型，默认提供 `SGLANG_USE_CAUSAL_CONV1D=1`。保留配置文件和显式环境的优先级，沿用 GDN 已有的卷积实现及导入失败回退。

在 SGLang 1.0.0 环境中运行 95 项配方及启动测试，全部通过。另对照 9 份 27B 配置和 1 份 35B 配置，检查默认值及显式覆盖。在 gfx936 双卡上使用合并后的 27B 配方验证 Qwen3.6 BF16 和 Qwen3.8 INT8，各 3 个问答及 MTP 计数通过。测试将 Mamba 池上限设为 48，最大并发设为 8。未验证完整精度和性能。

## 2026-12-22 HY4-preview Channel FP8 W8A8 专家层加载

本次提交独立适配 SGLang 1.0.0 的 FP8 权重加载。交错 Prefill CP8 的整模配置还需 #346 的 HIP 并行校验修复。请求 `slimquant_marlin` 且 compressed-tensors 元数据为 `float-quantized` 时，延迟注册入口选择 `compressed-tensors`，与实际配置类的 FP8 选择一致。这一选择适用于所有匹配该格式的模型。整数量化和缺少格式的配置保持原行为。

HYV4 主模型与 NEXTN 加载期间，融合专家权重加载函数查找的 `w13_weight_scale_inv`、`w2_weight_scale_inv` 可能只有不带 `_inv` 的通道量化参数。仅在原键缺失且通道形状匹配时为本次调用提供别名，保留宿主的 gate/up 拆分及 EP 分配。加载结束或抛错后恢复原处理方式。

gfx938 实机验证使用整理前的临时补丁，配置为 TP8/EP8、交错 CP8、DeepEP auto、DSA FlashMLA、E4M3 KV、NEXTN 3/1/4，设置 `SGLANG_USE_DEEPGEMM_MOE=1` 和 `SGLANG_USE_FP8_W8A8_MOE=1`。不传已移除的 `--enable-dp-attention`。专家 scale 未匹配告警由 1248 条降至 0，三条对话正确。GSM8K 前 200 题零样本、关闭思考、温度 0、并发 16，答对 193 题，无截断。

整理版使用插件 Hook 限制加载范围，去掉临时打印。同镜像验证主模型及 NEXTN 的两种 scale 写入，HYV4 FP8、Prefill CP 和 HY4 W4A8 共 20 项测试通过。未用整理版重跑整模、GSM8K 或性能测试。

## 2026-12-21 为 Qwen 27B 的 FA3 单实例启用 HCU KV 布局

仅为 Qwen 27B 的 BF16 和逐通道 FP8、INT8 单实例 FA3 启动自动设置 `SGLANG_KV_LAYOUT_HCU_FA=1`。未指定 FA3、分开指定预填充或解码后端、P/D 分离时都跳过。保留配置文件和显式环境的优先级，公共 KV 布局默认值不变。

在 SGLang 1.0.0 环境中运行 101 项配方及启动测试，全部通过。另对照 9 份 27B 配置和 1 份 35B 配置，检查默认值及显式覆盖。在 gfx936 双卡上使用合并后的 27B 配方验证 Qwen3.6 BF16 和 Qwen3.8 INT8，各 3 个问答及 MTP 计数通过。测试将 Mamba 池上限设为 48，最大并发设为 8。未验证跨节点传输、完整精度和性能。

## 2026-12-21 GLM-5.3 主模型与 NextN 的 Prefill CP 行对齐

在 `b4701bee` 上用 SGLang 1.0.0 源码和 CPU 张量复现了 44 token 提示词的错位。44 个 token、CP4 时，模型保留 44 行 Q，Indexer 的 `ks` 只有 11 行。`current_dsa/indexer.py` 的 `_get_topk_ragged` 按这 11 行回填，余下 33 行保持为 `-1`。修复后每个 rank 按 `rank::4` 取 11 行，Q 与缓存长度数组都补到 12 行。合并四个 rank 的有效 TopK 后覆盖原始 44 行。

修改前全仓检索了 CP 开关、批次激活、轮转切分、行数补齐、NextN 方法及其导入别名，对照官方源码逐条核对了调用方。

- 官方 `environ.py` 已移除 `SGLANG_ENABLE_CP_V2`。`cp_token_counts.py` 对 HCU 已生效的 `InterleaveCPStrategy` 使用官方 `is_glm_moe_dsa`，只匹配 `GlmMoeDsaForCausalLM` 和 `GlmMoeDsaForCausalLMNextN`，不要求旧开关。W4A8 与 FP8 共用判断，使用这两个架构名的其他版本也走同一分支。`cp_runtime.py` 保留策略的 `can_apply` 和 DP 全零否决，排除同步时临时改成 EXTEND 的解码、空闲、草稿扩展和目标验证。
- 官方 `models/glm4_moe.py` 中主模型继承 DeepSeekV2 前向。`EagerRunner._execute_extend` 先准备 CP 元数据，再初始化注意力后端。`_execute_extend_cp` 通过 `cp_shard_model_inputs` 一次切分嵌入、位置、输入 ID 和等长的草稿隐藏状态。主模型的 `deepseek_v2/hooks/model.py` 只加首层 KV 预取。退出上下文时恢复共享批次状态。
- `dsa_utils.py` 对普通 GLM 的 interleave 直接复用批次的 `is_cp_active`，即使长度整除也不能单独切元数据。`current_dsa/cp_helpers.py` 已直接导出该函数。`backend.py` 依同一策略切请求、展开长度、`ks/ke` 和请求索引，同时对无缓存前缀的 `TopkTransformMethod.RAGGED` 路径（`flashmla_sparse`、`triton_sparse_mla`、`flashmla_sparse_q8`）在 `bs_idx_cpu` 过滤掉部分请求时一律生成并应用 `ragged_fresh_kv_rows`，避免非 KPool 普通 GLM 合批时过滤后的 `topk_indices_offset` 与完整拼接 KV 错位跨请求读错行。`pad_dsa_cache_seqlens` 经 `cal_padded_tokens` 读取 `per_rank_actual_token`，无需再改补齐算法。
- `models/deepseek/deepseek_nextn/methods/model.py` 在策略激活时跳过旧式隐藏状态和位置切分，以及对应的手动收集。可发布的 TopK 由 `IndexTopKShareState.update` 收集一次。仅恢复策略而保留原 NextN 前向的对照中，解码层收到 3 行，预期为 12 行。保留 MoE gate 和 DeepSeekV4 也会引用的私有开关。
- PR #349 的 Glm5Next 仍在模型内建立旧式 `ContextParallelMetadata`，保留按物理行切分、草稿限制、KPool 和 MLA 收集。DeepSeekV2、V3、V3.2、V4、HYV4、MiniMax 和 Muse 的开关策略不变。`forward_batch.py` 沿用策略的 MoE 有效行数及补齐逻辑，只有 Zigzag 使用同步的 DP 分片计数。LayerSplit 的层归属、草稿暂存区与 KV 预取、HiCache 写回确认均未修改。

将仓库根目录和官方 1.0.0 解包目录加入 `PYTHONPATH`，在装有 CPU PyTorch 的 Python 3.12 环境运行 `python3.12 -m unittest tests.runtime.test_glm53_cp_active_alignment tests.runtime.test_dsa_cp_interleave`。新增 8 项和既有 10 项通过。覆盖 CP4 和 CP8 全部 rank，单请求 33、43、44、45、48、64、3185 个 token，合批 `[3, 40]`、`[3, 5, 36]` 与 `[7, 1, 40]` 的 RAGGED 鲜 KV 行归属校验，以及普通 GLM 和 Flash 的 NextN 切分次数。测试执行实际策略、元数据生成、Indexer 回填与 `forward_extend` 代码，用 CPU 替代设备算子、解码层及集合通信。

本地 L0、语法和差异空白检查通过。扩展检查包括隔离设备依赖后运行的 CPU 测试。`tests/runtime/cleanup_cp_utils_cpu.py` 的配置用例在干净基线和本次改动上均失败，测试传入服务参数，当前实现读取环境配置。缺少设备库、完整框架依赖及本地通信权限的用例未完成。目标 8 卡 HCU 节点仍需用 W4A8 和 FP8 核对 44 token 与边界长度生成、各 rank 有效 TopK、多请求合批、NextN 通信、LayerSplit 和 HiCache 读写、图重放、端到端精度与性能。

## 2026-12-22 Kimi-K2.7-Code INT4 启动配置

`hcu_sglang/recipes.py` 从本地权重配置识别 KimiK25 架构、文本 MoE 形状、BF16 与 compressed-tensors 对称分组 INT4（组长 32，无激活量化）。`launch_configs/kimi-k27-code-w4a16.yaml` 只在 gfx938、TP8、PP1、EP1 和自动 MoE runner 下启用。不依赖目录名；具有相同配置的权重也会匹配。沿用显式环境变量、配置文件、配方默认值的优先级，不修改 Adapter 或算子实现。

从启动脚本移除 `SGLANG_USE_LIGHTOP`、`SGLANG_USE_OPT_CAT`、`SGLANG_USE_MARLIN_W4A16_MOE` 和 `SGLANG_ROCM_USE_AITER_MOE` 后，启动日志确认四项由配方设为 1。`tests/test_recipe_apply_dryrun.py` 覆盖默认值、显式覆盖及不匹配路径。四个相关测试文件共 64 项及 21 个子测试通过。SGLang 1.0.0 与 Adapter 联合启动时，8 个 rank 均记录 Marlin GEMM1+2 图捕获（M=8192、1）；中文问候、多轮记忆与计算、代码生成、8728 token 分块检索均通过，与显式配置的最终文本一致。未逐一跟踪其他算子调用，未验证全量精度、性能或其他设备。

## 2026-12-22 Kimi-K3 与 Kimi-K3.1-Pro INT4 双机配置

`hcu_sglang/recipes.py` 识别 K3 的 `compression_config` 和 K3.1 的 `quantization_config`。`hcu_sglang/launch_configs/kimi-k3-w4a8.yaml` 要求 gfx938、对应架构、93 层 896 专家、BF16、SlimQuant W4A8 权重、`slimquant_w4a8_marlin`、TP8 PP2 EP1、自动 MoE runner 和 FlashKDA 预填充。默认开启 KDA HCU 算子与 INT4 W4A8，关闭 Lightop W4A8 Marlin MoE；显式环境变量优先。异构节点分层仍由部署端设置，不写入模型配方。

`tests/test_recipe_apply_dryrun.py` 补充两种配置、手动覆盖及不匹配场景，相关四个测试文件通过 66 项和 21 个子测试。SGLang 1.0.0 双机 60/33 分层，未启用 DSpark 或 CPU Offload；每个模型两节点的 16 个 rank 均有 AITER `moe_c` 和 FlashKDA 预填充日志。每个模型四轮对话正常结束，回答分别与精简前记录一致。未验证全量精度、吞吐或其他拓扑。

## 2026-12-22 GLM-5.3-Flash 整数量化的 DeepEP runner

单机 IFB 使用 EAGLE 和 DeepEP auto 时，原来的 runner 声明仅覆盖非 Flash 的通道 W4A8。Flash 的 `slimquant_w4a8` 和 `w8a8_int8` 都在检查 `config_groups` 前完成识别，HCU 启动默认开启 `SGLANG_USE_DEEPGEMM_MOE`。原来的主模型和草稿 runner 仍为 `auto`，普通 INT8 和 SlimQuant 混合 INT8 专家均无法通过 `deepgemm_int8.requested()`，可能回到上游已弃用的 masked 或 contiguous 分支。

- `serve_defaults.py` 和 `server_args_hooks.py` 对这两种 Flash 量化在 HCU DeepEP 下声明 `deep_gemm`，保留明确指定的其他 runner 和显式关闭的环境开关。SGLang 1.0.0 的 `field_order.py` 只定义构造参数顺序。`pipeline.py` 先执行 `handle_a2a_moe`，再由投机解码钩子调用 `_speculative_moe_runner_default` 继承主模型配置。草稿显式为 `auto` 且使用 DeepEP 时单独解析。
- EAGLE 构造和捕图时切换当前 MoE 后端，INT8 从 `get_moe_runner_backend()` 和 `get_moe_a2a_backend()` 取值。SlimQuant 的 INT4 专家根据 HCU、DeepGEMM 环境开关和 DeepEP A2A 选择 HIPC，不检查 runner。保留启动前的 `HCU_SLIMQUANT=0`。若检查点用 `ignore` 排除整个 NextN 层，`models/glm5_next/nextn.py` 会使用 BF16，需另核实该分支。
- `tests/test_glm53_serve_defaults.py` 用无分组的两种配置和 TP8、DP1、Attn-DP8、EP8、EAGLE 5/1/6 参数复现修复前 runner 仍为 `auto`。修复后验证层初始化和两种分发格式，模拟通信与计算内核。指定 `SGLANG_SOURCE_ROOT` 指向 1.0.0 解包根目录后，使用上游默认值函数、运行时初始化、草稿上下文、getter 和 W8A8 类。GLM5 相关 CPU 测试 64 项通过，另用上游声明与视图验证 12 组配置组合。
- 本地 L0、Python 语法、差异空白和临时目录导览校验通过。两套 Python 环境分别发现 595 和 726 项测试，报错 83 和 36 项，报错用例与各自基线一致。后者从本机缓存加载 PyTorch，仍缺 SGLang、Triton、AITER 等依赖，沙箱也禁止本机端口绑定。未读取线上检查点，未验证 HCU 算子 ABI、实际 NextN 层类型、捕图、换输入重放、精度或性能。
- 补充修复 Flash INT8 的压缩检查点识别。SGLang 1.0.0 允许显式 `--quantization w8a8_int8` 搭配 `compressed-tensors` 或 `compressed_tensors`。启动默认值和 DeepEP runner 共用量化判断，缺少分组时接受该参数，分组中权重或输入激活明确为浮点或非 8 位时不按 INT8 处理。测试模型路径统一使用 `/models/`。
- 修复前两种压缩写法各有一例未开启默认开关、一例主 runner 停在 `auto`。修复后覆盖未指定方法、原生 INT8 和两种压缩写法各自有无分组的组合，检查环境开关、主模型与草稿 runner 和 `deepgemm_int8.requested()`，另验证 FP8 分组保留原有默认值和 runner。两套 Python 3.12 环境加载本机缓存的 PyTorch 并指定 1.0.0 源码后，GLM5 CPU 测试各通过 65 项。此次修改的两个 Python 文件通过 Ruff，已有的 `server_args_hooks.py` 仍有导入顺序、类型导入和重复定义告警。未做实机验证。

## 2026-12-22 GLM 单组 LightOp 门控的共享专家列

GLM-4.7、GLM-5、GLM-5.1 和 GLM-5.2 的 FP8 / INT8 配置启用融合共享专家时，对照 LightOp 的 `csrc/moe_fused_gate.cu`，160 和 256 个专家的单组门控支持 8 列，传入含 1 个共享专家的 9 列会被拒绝；8 组、每次选 4 组的 DeepSeek-R1 可以直接传入 9 列。

- `hcu_sglang/layers/moe/topk_source.py` 保留 #337 的 `top_k_for_gate`。两个 LightOp 开关共用 `biased_grouped_topk_gpu` 的拆分条件。仅当开启归一化、分组数和选组数均为 1、专家数为 128、160、192、256、288、384 或 512、有共享列、路由宽度属于 7、8、14、22 且总宽度不在此集合时拆分。算子始终归一化，因此全局开启 LightOp 且 `renormalize=False` 时仍按原宽度调用，不支持的配置保留原报错。
- GLM 以 8 个路由专家、0 个共享专家调用门控，再补共享列。共享 ID 从物理路由专家数起逐列递增。256 个逻辑专家加 8 个冗余专家时，首个共享 ID 为 264。原生 LightOp 和 HIP JIT 输出的共享 ID 也按冗余数量平移。路由权重已乘系数时共享权重为 1，否则取系数倒数。标准 EP 的共享系数仍只在后处理乘一次。
- `select_experts` 不再推断门控是否拆分。`_post_process_topk_ids` 根据输出宽度识别共享列，采集、EPLB 求解、映射和记录只接收路由列。HIP/HCU 映射后合回共享列，普通路径将补齐行 ID 全部置 0，DeepEP 跳过补齐 token 时将整行置为 `-1` 并输出 `int64`。保留 MegaMoE 及显式预追加入口，按 rank 分配的共享槽仍由后处理追加。
- 修复前在 CPU 上复现了 JIT 和 DeepSeek-R1 原生输出的静态映射越界、冗余专家与多共享列 ID 错误、DeepEP 共享列漏掩码及关闭归一化时的错误拆分。修复后，Python 3.12 加载本机缓存的 PyTorch 2.15.0，`tests/test_lightop_moe_fused_gate.py` 12 项和 `test_deepseek_mla_routing.py` 3 项通过。测试执行实际分派与后处理，模拟设备门控和 EPLB，覆盖静态及负载感知路径。
- L0、Ruff（`E9,F63,F7,F82`）、语法和空白检查通过。Ruff 默认规则的 168 条诊断与修补前一致。全量发现 736 项，跳过 110 项，44 项报错与同环境干净基线逐项一致，涉及缺少运行时依赖和本地测试端口绑定受限。离线导览在临时目录重建并校验，仓库快照未改。未核验容器中的 LightOp 二进制、实卡调用、图重放、分布式通信、整模精度或性能，六条 CI 尚未重跑。

## 2026-12-22 SGLang 1.0.0 HiSparse TopK、分离式发送与验证阶段换入修复

- `current_dsa/dsa_topk_backend.py` 在 HiSparse 或原生算子开关开启时调用 1.0.0 的 `fast_topk`，透传 `row_starts` 并返回索引。普通路径仍使用 `fast_topk_v2`。三个 HiSparse 缓存传输头文件统一用 `kDLGPU` 校验设备。
- `disagg/kv_storage.py` 在非压缩的推测解码传输中核对两端层号。仅当发送分片只有主模型层、接收端另有 draft 层时，去掉本次发送的设备端 draft 索引，保留主机索引和原生层配对。若本端持有 draft，仍传递设备索引。
- `current_dsa/backend.py` 在阶段选择和 HiSparse 换入时使用 `effective_forward_mode`。MLP 同步暂时把模式改为 `EXTEND` 时，原始 `TARGET_VERIFY` 仍调用 `swap_in_selected_pages`，避免 2048 个页地址被映成零；同时当 MLP 同步补齐 `q` 行数超过 `num_reqs * num_steps` 时，仅截取有效行送入换入并在换入后补回 `-1` 对齐行数，避免 `view` 崩溃或行数失配。
- CPU 回归用 Python 3.12 和 SGLang 1.0.0 解包源码运行 `test_dsa_topk_backend_hisparse.py`、`test_hisparse_pd.py`，13 项通过。覆盖 TopK 接口与回退、三份头文件、发送钩子注册与原生分发、有无 draft、普通及压缩路径、异常透传以及 MLP 同步补齐前后的验证阶段换入。换入反例修复前调用 0 次，修复后调用 1 次并核对注意力实际收到的页表。
- 已有 8 卡端到端实测中，双端均加载修复。GLM-5.3 W4A8 PD + HiSparse 使用 P 端 CP4 + LayerSplit、D 端 Attn-DP4 + EP4，`top_k=2048`、设备缓冲 4096、主机比 2。输入 33、3185、5484、5485、5837 tokens 的 5 条样本均无缓存命中，全部回答正确。3 条超过 4096 tokens 的请求在 4 个 rank 的 `target_verify` CUDA Graph 重放中均触发冷换入（`skip_io=False`）。P 端 `around_send_kvcache` 发送成功 20/20，无 HTTP 500。本次本地未重跑实机，未测吞吐性能与全量 benchmark。

## 2026-12-22 采样惩罚与投机验证

HCU 插件在 SGLang 1.0.0 的采样接口上实现 [上游 #52035](https://github.com/sgl-project/sglang/pull/52035) 的提交计数和 [上游 #52054](https://github.com/sgl-project/sglang/pull/52054) 的逐位置惩罚语义。上游新版已移除 `sampling.penaltylib`，缺少该包时跳过本组注册。随上游采样框架升级应移除此兼容实现。

- `sampling_penalties.py` 在构建采样批次时接管支持算法的非零惩罚。调度器只重排请求记录，采样端在首次使用或批次变化时建立设备计数表。重新入批时从已有输出恢复。普通采样沿用 `sampling.py` 的 Sampler Hook 并提交采样结果，避免从调度端滞后的输出或提示词末尾重复计数。
- EAGLE 系列和 NGRAM 逐行计算从根之后到当前节点的历史。已提交的根不再计入，兄弟路径相互隔离。先减去频次和出现惩罚，按最短生成长度屏蔽停止符，再根据正负号缩放重复词的 logits。只按接受索引和有效长度写回采样结果，包含本轮 bonus。已有 GLM 策略包装仍委托原函数，新增包装只提交一次。DFLASH 和 DSPARK 共用链式计算，带惩罚时不走跳过 logits 调整的快速路径。Hook 目标和组合登记见合约及 `hook_guard.py`。

以下为同步前的验证记录（旧证据，不外推）。整模验证基于 `release/sglang_v1.0.0@1aae0e0`，推送前同步至 `570ff1f`。采样相关代码、测试及合约与同步前相同。

- 在 BW1100 96G 双卡、SGLang 1.0.0、adapter `c47f26` 上使用 Qwen3.5-35B-A3B BF16、TP2、FP8 E5M2 KV。EAGLE 步数 3、topk 1、验证宽度 4。固定输入按相同生成前缀比较候选与未出现参考 ID 的 logprob 差，容差 0.001。基线 presence 有 642/3744 处超差，frequency 有 1430/3744 处。带图修复版分别为 0/3744 和 0/3354，分母随输出分歧而变化。重复惩罚的 206 个可比位置均符合缩放公式。最短生成长度 2、3、4、5、7、10 的停止位置全部正确。关闭 EAGLE 后也验证了上述四项。
- CPU 与 BW1100 上分别用官方 1.0.1 的 PyTorch 计数和验证逻辑作对照，FP32、BF16 随机链和分叉树的 860160 个 logits 及计数均相同。两种设备均通过原生 SamplingBatchInfo 构造、合并、筛选、Hook 分发及链式调整检查。7 项新增回归覆盖历史重放、重复 ID、拒绝分支、最短长度、异常恢复和 GLM 策略组合。
- 两份独立临时源码树都补了空的 tests 包入口以免第三方同名包遮蔽。HCU 镜像下全量 unittest 基线 857 项、修复版 864 项，各跳过 59 项，均仅 diffusion FP8 默认注册列表断言失败。未修改该模块。尚未跑 NGRAM、DFLASH、DSPARK、EAGLE3 或 STANDALONE 的整模服务，未测大批量显存和吞吐。PyTorch 验证路径会按验证行和词表宽度分配临时张量。五路请求拆分预填充时观察到零惩罚对照也可能存在 logits 差异，具体原因待查。
- CI 配置服务验证后补充了无效 ID 的长度过滤、最后一个带惩罚请求退出时的状态清理和 Hook 配对声明。最终代码用重启后的相同镜像再跑，关闭 prefill 图并将 decode 图批次上限设为 8。presence、frequency、repetition 三组超差分别为 0/3744、0/3354、0/206，最短长度 6 组均符合预期，确定性短问正常返回 8。原 CI 的八种编程语言问题按原参数并发重放 4 次，未改分支全部返回八行，带图修复版有 3 次返回八行，1 次在 8192 token 截断且正文为空。随机回答仍可能反复计数，未复跑 CI 判重器。

## 2026-12-22 HCU LayerSplit 线性 FP8 Index-K 缓存读写对齐

在 HCU 上启用 `index_kpool=1` 的原生 FP8 Index-K 缓存时，LightOp 融合写入按行连续布局写入缓存；常规 `IndexKeyCache` 通过 `_hcu_linear_fp8_index_cache` 显式走线性读取 `GetKAndS.triton`。但开启 `--enable-dsa-cache-layer-split` 后，缓存类为子类 `LayerSplitIndexKeyCache` 且 `layer_shard_enabled=True`，原判断将其排除，导致 Prefill 读取回退到 `GetKAndS.execute` 并在默认 preshuffle 门控开启时按 16×16 交错格式误读，超过 `index_topk` 窗口的长上下文推理出现回答异常与复读。同时 `_set_linear_k_and_scale` 仍向 SGLang 1.0.0 的 `_set_k_and_s_triton_kernel` 传递旧参数名 `BUF_NUMEL_PER_PAGE`，与 1.0.0 实际签名 `BUF_PAGE_STRIDE` 不匹配。

- `hcu_sglang/mem_cache/dsa_index_key_cache.py`：移除 `_hcu_linear_fp8_index_cache` 对 `type(self) is IndexKeyCache` 与 `not layer_shard_enabled` 的排除条件，使 `LayerSplitIndexKeyCache` 在 `index_kpool=1` 的原生 FP8 场景下共用线性读取 `GetKAndS.triton` 与 `PRESHUFFLE_TILE=0` 线性写入；`_set_linear_k_and_scale` 在插件内计算页步长，按写入内核签名选择页参数；`IndexKeyCache.move` 在线性缓存下按 `index_page_size` 与 `_kernel_view` 移动 token。不影响 `index_kpool=4`（Flash FP8 KPool）、INT8、BF16 及 Decode LightOp 路径，不新增或修改环境变量默认值。
- `hcu_sglang/mem_cache/dsa_cache_layer_split.py`：`LayerSplitIndexKeyCache` 显式保留 `_storage_page_size = self.pool.page_size` 以维持 owner buffer、remote scratch、broadcast 与 CPU 卸载的物理页宽不变，新增 `_index_page_view` 在读写、镜像拷贝与备用写入视图处对齐 `index_page_size`。
- `tests/test_dsa_layersplit_linear_cache.py`：指定官方 1.0.0 源码根目录后，在模拟 preshuffle 门控开启的环境下验证普通与 LayerSplit 线性读写命中、owner 镜像、compact 广播、跨页移动、CPU 卸载恢复、带行间填充的 `BUF_PAGE_STRIDE` 写入，以及 `kpool=4` FP8/INT8/BF16 非目标路径，5/5 通过（修复前基线反向复现 9 项断言失败与 4 项签名错误）。注：线上生产建池由 `dsa_page.py` 约束为 `page_size == 64 * index_kpool`，128/256 页宽仅在缓存组件层验证。
- 实机常规 PD 回归（单机 8 卡分 4 卡 CP4 + LayerSplit Prefill 与 4 卡常规 DP4EP4 Decode，默认 preshuffle 门控开启，叠加已有 CP 切分修复）：33 / 3185 / 5484 / 5485 token 四条测试请求全部 `stop` 且精准答对（`cached_tokens=0`，5484/5485 分别生成 75/72 token，四个 Prefill rank 均命中 `LayerSplitIndexKeyCache` 的线性 `GetKAndS.triton` 分支，修复前同配置 5484/5485 均复读至长度上限）。
- 本地 `python3 ci/l0_gate.py`、Ruff 0.12.1、已有 DSA/cache 单测（45 tests，2 skipped，另补跑 MQA 调度 3/3）、Python 语法检查及 `git diff --check` 均通过。尚未覆盖全量数据集精度评测与性能基准对比。

PR #369 评审修复。较早的宿主缺少私有函数 `_page_stride`，线性写入会抛出 `AttributeError`。插件现在检查页内连续性，单页取页宽，多页取实际行步长，并要求步长不小于页宽且按 4 字节对齐。写入时优先读取 Triton 内核的 `arg_names`，缺失时用 `inspect.signature`。仅声明 `BUF_NUMEL_PER_PAGE` 的旧接口要求缓冲区连续，传入每页元素数。其余接口传入 `BUF_PAGE_STRIDE`，允许行间填充。

本次在指定的 1.0.0 参考源码上运行 CPU 回归，模拟宿主缺少该函数和新旧内核签名。修复前 5 个子用例复现异常，修复后 `tests/test_dsa_layersplit_linear_cache.py` 7/7 通过，覆盖单页、连续多页、行间填充、页内不连续、页重叠与步长未对齐。`ci/l0_gate.py`、Ruff 0.17.8、`py_compile` 和 `git diff --check` 均通过。本次未在旧宿主或真实设备上运行内核，上述实机结果来自此前验证。

## 2026-12-22 Qwen4 共享专家输入精度

Qwen3.8 Flash Next Mixed W4A8 在 compact prefill 开启本地路由和
`SGLANG_QWEN4_ROUTED_INT8` 时，用 INT8 反量化后的激活调用了独立共享专家和
门控。路由专家需要的预量化输入不能替代这一路的原始 BF16 激活。

- 在 `models/qwen/qwen4_exp.py` 的 `around_dp_gather` 中，对存在独立共享专家的本地 INT8 路径，将原始激活和 TopK 权重、索引放入同一次分组 Gatherv。共享专家使用聚合结果，路由专家使用聚合后按 token 量化的 codes/scales。未改变无共享专家、非本地路由和关闭 INT8 时的行为。
- `tests/test_qwen4_shared_gather.py` 覆盖不等长分片、共享输入、路由次序和预量化数据的单次交接。旧实现传输 INT8，修复后传输 BF16。
- 2026-12-22，SGLang 1.0.0、DTK 26.10、64 GiB HCU 四卡，TP4、注意力 DP4、EP4、EAGLE、FP8 E5M2 KV。原始 dashhub-303 请求及四组路由复测 13/13 正确。16 个同模板校验码样本从 13/16 提升到 16/16，四个不同长度的并发请求均正确。未修改探针。该小样本不代表全量精度。
- 独立共享专家路径的激活从每元素 1 字节及每行一个 scale 增至每元素 2 字节，各 rank 对聚合后的激活执行量化。尚未评估长上下文吞吐、PD 和其他架构。

## 2026-12-22 修复 DSA HiCache 紧凑 Index-K 与 LayerSplit 的层映射

在 `0a3581be` 和 SGLang 1.0.0 上，用 78 层、21 个索引层复现了官方 `memory_pool.py:5657` 的越界。官方 KV 描述已按归属截取本地层，Indexer 仍以本地层号访问紧凑数组。插件的旧 `host_pool_decls` 入口在该版本已失效。`mem_cache/dsa.py` 和 `dsa_pool_methods.py` 改接 `get_device_pool_infos`，按 KV 层顺序取本 rank 的索引层，以起始层加本地层号查紧凑下标，对外保留模型层号。物理页取缓存分配宽度，保留索引算子的页宽和压缩比。

LayerSplit 非拥有层的 KV 和 Index-K 都有零行占位，远端暂存区独立。`glm53_index_k_host.py` 让主机池仅为实际拥有的层分配空间，跳过空索引池和非本地草稿的传输，按完整物理页批量写回，按控制器层号逐层回读。固定容量按相同层数预算折算。`page_first_direct` 初始化按层取视图。`dsa_layer_split_integration.py`、`glm5_layer_split.py` 将新版草稿映射交给官方主机池。统一前缀树继续按 KV 的 token 页派生索引池传输，保留原有哈希和逐层完成事件。LayerSplit 仍限于 L1/L2，动态挂载 L3 与启动检查一致。

同步更新钩子目标清单。设置 `SGLANG_SOURCE_ROOT` 指向 1.0.0 解包目录并将其加入 `PYTHONPATH`，运行 `python3.12 -m unittest -v tests.test_dsa_hicache`，11 项通过。用官方配置、组装器、控制器和 L2 传输代码检查常规稀疏及全层索引、四个 rank、单层草稿、空索引池、FP8、INT8、BF16、压缩页和宽页。CPU 张量代替设备分配和底层拷贝算子，分别检查主机页内容、回读字节和事件顺序。覆盖 `page_first` 的 kernel、`page_first_direct` 的 direct 及 `layer_first` 的两种后端。临时合入 #369 的两个运行时文件后，连同该分支的测试共 16 项通过。

### 2026-12-22 复核 LayerSplit 主机容量、Hybrid 索引池和 L3 限制

在 SGLang 1.0.0 的官方组装路径上复现了 19 层分片少一页、Hybrid 包装后空 BF16 索引池越界和外部 linker 漏检。`glm53_index_k_host.py` 按最大分片层数和预留草稿层数精确换算固定容量，调用官方 PP 容量同步后按物理页对齐并保留一页填充。比例模式沿用官方计算，两种模式均仅按本地层分配。配置阶段保留 Hybrid 根池供官方合并描述，插件按内层 DSA 池过滤空索引、构建非空索引池并拒绝动态挂载 L3。`layer_split_pipeline.py` 在启动时同时检查存储后端和外部 linker。钩子目标未变。

使用 Python 3.12、CPU PyTorch 和官方源码运行 `tests.test_dsa_hicache`，15 项通过。78 层、CP4、每层每 token 576 字节、每页 64 个 token、固定 288 GB 时，四个 rank 各有 390,626 页、25,000,064 个 token。比例 1.2、设备容量 256 个 token 时各有 5 页。大容量用例运行官方主机池构造，用 meta 张量检查分配形状和字节数，跳过空闲槽初始化。压缩开关两种状态均验证页写回和回读。扩展回归含上述用例，共 181 项通过，7 项及 1 个测试类因设备、依赖或配套源码布局要求跳过。

### 2026-12-23 实机验证记录（变基至 `ad221bfe`）

- 实机环境：SGLang 1.0.0 + DTK 26.10，8×144G HCU，`GLM-5.3-Channel-INT4-w4a8`（`compressed-tensors`），单机 4P+4D、`--enable-dsa-cache-layer-split`、`--enable-hierarchical-cache`、固定 `--hicache-size 2`、`--moe-a2a-backend deepep --deepep-mode normal`、`--cuda-graph-backend-prefill disabled`。
- 实测结果：P/D 服务及 Router 全部健康就绪，4 个 Prefill rank 主机页数完全一致（均为 2269 页），紧凑 Index-K 广播正常；7 轮多轮前缀复用与驱逐回读冒烟全部正常结束（重复前缀每次命中 2112 tokens；设备驱逐后触发 Host 回读命中 2112 / Device 0，回读后生成 token 与基线完全一致）。未单独在实机构造 Hybrid 空索引池或真实 L3 存储后端压测。

## 2026-12-22 GLM-5.3 Channel FP8 纯 TP8 的专家权重保留

GLM-5.3 Channel FP8 W8A8 在 TP8 IFB、EP1、A2A 为 `none` 时使用普通 `FusedMoE`。压缩 FP8 的加载钩子在两个 MoE 开关开启时误做 DeepGEMM 重排并删除 `w13_weight` 和 `w2_weight`。首次捕获 BS=16 时，官方 Triton 路径在 `get_triton_quant_info()` 读取第一项权重时报错。

- 在含 #379 的 `release/sglang_v1.0.0` 上同步 #376（现已变基至 `ad221bfe`），`layers/moe/deepep_fp8.py` 在初始化、权重加载和专家执行时共用同一判断。仅 HCU 上的 `DeepEPMoE` 实例、A2A 为 `deepep`、量化方案为 `CompressedTensorsW8A8Fp8MoE` 且权重按通道量化时才可能重排。仍要求 SiLU、`gemm1_alpha` 和 `gemm1_clamp_limit` 均为空，且未启用 `local_shared_experts_without_dispatch`。
- `SGLANG_USE_DEEPGEMM_MOE` 和 `SGLANG_USE_FP8_W8A8_MOE` 任一显式关闭即退出。未设置或开启时，`deep_gemm` 可用，`auto` 仅在 `backend_selection.will_use_aiter_moe()` 为假时可用。两项均为 `1` 也遵守此规则。其他 runner 均沿用原路径。保留 #379 的 `hcu_legacy_groupgemm`、`hcu_w8a8_fp8_dispatch` 和 INT8 分发逻辑。
- `tests/test_glm53_serve_defaults.py` 使用 SGLang 1.0.0 源码和 CPU PyTorch，交叉覆盖两类层、三种 A2A、五种 runner、两个开关各三种取值及 AITER 开关，共 540 组。检查初始化标志、原权重对象和 Triton 量化信息，模拟打包并检查 IFB 的 contiguous 和 decode 的 masked 调用次数。用 `d2bee46b` 的函数按各组环境重算导入时开关，复现 54 组错误放行和 12 组普通层权重缺失。修复后全部通过。
- 本地 Python 3.12 验证中，GLM-5.3 默认配置 16 项、HCU 运行时 7 项均通过。L0、Ruff（`E9,F63,F7,F82`）、语法和差异空白检查通过。
- 实机验证（SGLang 1.0.0、DTK 26.10、8×144G HCU，GLM-5.3-Channel-FP8-w8a8 纯 TP8 IFB、`--moe-a2a-backend none`、`--cuda-graph-backend-prefill disabled`、`--mem-fraction-static 0.85`，配套 `adapter-das` AITER MoE 原地重排修复）：8 卡权重加载通过（原 `w13_weight` 缺失报错未复现）、BS=16 Decode CUDA Graph 捕获通过、Prefill+Decode 混合冒烟通过，EvalScope `HumanEval`（`temperature=1, top_p=0.95`）实测 **163/164（99.39%，0 报错、0 截断）**。未在本次验证中复测多机 DeepEP 吞吐基准。

## 2026-12-22 SGLang 1.0.0 多 HTTP worker 量化校验

`--tokenizer-worker-num` 大于 1 时，Uvicorn 的普通和端口复用分支直接构造 `Config`，Granian 把应用路径传给 `target`。三条路径都绕过 `uvicorn.run`。原先子进程直接导入官方应用，初始化 TokenizerManager 时，`ModelConfig._verify_quantization()` 报 `Unknown quantization method: slimquant_w4a8`。

- `hcu_sglang/http_worker.py` 在 `is_hcu()` 成立时用 `setdefault` 设置 `SGLANG_HTTP_SERVER_APP_PATH`，保留显式值、非 HCU 路径与旧版 `uvicorn.run` Hook。官方 `environ.py` 的 `EnvField.get()` 每次读取环境，先导入模块也能读到后设的值。单 worker 仍直接使用应用对象。
- 无可见设备时，插件主入口在注册量化 Hook 前返回。仅在解析 `hcu_sglang.http_worker:app` 的无卡进程中，先登记一次校验 Hook，再由 `load_plugins()` 应用。校验时才导入官方量化表，复用现有方法注册、冲突检查和 HIP 校验逻辑。其他无卡角色的注册范围不变。
- `tests/test_http_worker.py` 在独立子进程中使用官方环境字段、Uvicorn 导入器、插件加载器和模型配置校验方法，覆盖 HCU / 非 HCU 路径注入、用户显式覆盖、有卡/无卡设备可见性及检查点量化识别。旧代码和仅注入路径的中间版本均复现原异常；修复后全部通过。
- 本地使用 Python 3.12、CPU Torch 及官方 1.0.0 源码通过新增及受影响单测、L0、`py_compile` 与 `git diff --check`。

**2026-12-23 真实容器 8 HTTP worker A/B 验证（0 显存）**

SGLang 1.0.0 与 Uvicorn 0.58.0 使用同一份 GLM-5.3-Flash-W4A8-INT4 检查点配置，设置 `--quantization slimquant_w4a8 --tokenizer-worker-num 8`。两组插件仅 `http_worker.py` 不同。每组由 Uvicorn 创建 8 个独立进程，逐进程检查应用入口、调用栈和量化校验结果。

- 基线 `24e2aa2c` 的 8 个进程均导入官方应用，从 `init_multi_tokenizer` 进入 `TokenizerManager.init_model_config`，在 `ModelConfig._verify_quantization` 全部复现上述异常。
- 加入修复后，8 个进程均通过 `hcu_sglang.http_worker:app` 加载插件，命中量化注册逻辑并通过官方校验，量化方法均为 `slimquant_w4a8`。原异常出现 0 次。
- 另用模型配置副本校验 `slimquant_marlin`。原检查点配置解析为 `slimquant_w4a8_marlin`，构造的 `compressed-tensors`（`pack-quantized`）配置解析为 `slimquant_marlin`，两项各 8/8 通过。未加载对应权重执行计算。

测试隔离设备节点，关闭 adapter 自动加载并隔离可选 vLLM 依赖。父进程模拟平台识别结果，调用插件入口注册函数，预设服务参数和调度器占位信息，跳过完整启动参数解析。所有子进程可见设备数为 0，均未初始化设备。验证止于模型配置初始化，未覆盖完整服务就绪、端口复用或 Granian。8 卡端到端推理待空闲节点或 CI 复验。

## 2026-12-22 HCU MLA 投机验证宽度

- `hcu_sglang/layers/attention/hcu_mla_backend.py` 改用 `get_spec().speculative_num_draft_tokens`。DSpark block size 7 对应运行时验证宽度 8，直接读取未指定的启动值会在捕图时将 Tensor 与 None 相加。
- `python tests/test_hcu_mla_page_size.py` 三项通过，覆盖运行时宽度 8 和未启用投机时的 None。Kimi-K3.1-Pro INT4 取前 21 层，配合五层 BF16 DSpark、TP4 PP1、`--linear-attn-verify-backend triton`，完成 BS 1–4 捕图和解码图重放。两次 `/generate` 各输出 32 token、验证 31 次、提议 217 token，均无接受。未验证多 token 接受分支、完整模型、精度或加速效果。
- 后续在 `server_args_hooks.py` 的模型解析阶段为 HCU Kimi K3/K3.1 DSPARK 设置缺省 Triton Verify，不覆盖显式配置。`tests/runtime/kimi_dspark_defaults.py` 与上述 MLA 测试合计 16 项通过。去掉 Verify 启动参数后，K3.1 裁层复测解析为 triton，两次请求统计与上次一致；K3 仅测配置。
- Kimi K3 INT4 裁层复测：`models/deepseek/deepseek_v2/methods/attention.py` 补齐 `attn_type` 和 `sliding_window_size` 并传入 MQA、DCP MQA、MHA。原接口在五层 MLA 草稿初始化时报未知关键字。将 K3DSparkModel 临时映射到 DSparkDraftModel MLA 并转换投影和归一化权重名称后，TP4 PP1 前 21 层自动选择 Triton Verify，BS 1–4 捕图和解码重放通过。两次请求各 32 token、31 次验证、217 次提议、接受数 0。未验证原始草稿直接加载、转换等价性、完整模型或 DCP 分支。

## 2026-12-21 MiniMax H3 的 Sparge Top-K packed attention

基线：官方 `168f85b`、Adapter `c47f26e`、Plugin `ea15bee`、sparge-attn-das `4520870`。原先 gfx936 进入 CUDA capability 检查报 `found 9.3`，且官方 Sparge 只实现四维 forward。现在 `attention.py` 的 CUDA/ROCm 选择 Hook 仅在 HCU 显式选择 SPARGE_ATTN 时加载 `hcu_sparge_attn.py`。Adapter 的 HcuDiffusionPlatform 经 super 命中 CUDA Hook，FA2 仍选 Adapter。新实现继承官方四维逻辑和 topk 校验，三维自注意力共用 int32 offsets，按 H3 契约裁尾、回填零。Ulysses 通信仍由官方负责。不支持 Ring。

启用：`--component-attention-backends transformer=sparge_attn --attention-backend-config '{"topk":0.5,"precision":"int8_bf16"}'`。默认 topk=0.5、precision=int8。需安装支持 precision 和 cu_seqlens_q/k 的 DAS wheel，不是 CUDA 同名包。INT4 单段 KV 上限 65536；int8_fp8 仅 gfx938/gfx92a。

复现：镜像 `1.0.0-ubuntu22.04-dtk2610-py3.12-sf_b090-20261220-2203`，挂载主机 `/opt/hyhal`，在算子源码目录执行 `SPARGE_GFX_ARCHS=gfx936 MAX_JOBS=8 pip install . --no-build-isolation --no-deps`。保留镜像中的插件 entry point，PYTHONPATH 依次前置 Plugin、官方 python、Adapter 源码目录。在 Plugin 根目录运行：

```bash
python -m pytest -q tests/test_diffusion_{sparge,sage}_backend.py
python tests/integration/sparge_h3.py
torchrun --standalone --nproc-per-node=2 tests/integration/sparge_h3.py
```

验证：选择与 Sage 回归 17 项通过。gfx936 上通过实际 H3 attention core 调用，比对同输入直接调用 DAS 算子，BF16、4 heads、D=128、scale=128^-0.5、非因果、topk=0.75；单卡 int8/int8_bf16/int4 共 15 项逐元素一致，覆盖非连续输入、尾部 padding、多段含空段、短序列、全 padding 和零 token。`_qattn` SHA256 `14c8b24ee0a4a137cc58d93bb92fd3d57dbbad3a15d399dd463587dc5fde5135`。未验证整模型生成、相对 dense 的质量与性能、图捕获或 FP8。

双卡 Ulysses（ring_degree=1）同三种精度各测尾 padding、含空段多段、短序列，9 组 × 2 ranks 全部与完整序列直接调用后的对应分片逐元素一致。镜像初始化存在 Unbundle Objects Z_DATA_ERROR 日志，未阻断上述测试。

### 配置扩展（基于 5c149fd）

官方构造器只接受标量 topk，且无法在选择 CDF 时关闭默认 topk。Plugin 的 `sparge_config.py` 统一校验参数，`hcu_sparge_attn.py` 保留官方四维 forward 的 dense 回退与三维 packed 入口。配置在创建实现时读取，不修改共享配置。推荐 JSON；多后端共享时把 Sparge 参数全部放进 `sparge_attn` 子对象，存在该子对象时不合并外层配置。未知的 Sparge 字段报错。

```bash
--component-attention-backends transformer=sparge_attn \
--attention-backend-config '{"precision":"int8_bf16","cdfthreshd":0.85,"smooth_k":true,"simthreshd1":-0.1,"pvthreshd":50,"attention_sink":false,"return_sparsity":false}'
```

- `topk` 与 `cdfthreshd` 均为 (0,1]，必须且只能激活一个；只填 CDF 自动关闭默认 Top-K。两者及 `simthreshd1`、`pvthreshd` 支持标量或逐头数组。数组长度按当前 TP 分片的 Ulysses 交换前头数填写，或按交换后本地头数填写（各 rank 复用相同数组）。首次调用时校验长度并缓存设备向量。
- `smooth_k` 默认 true，`attention_sink`、`return_sparsity` 默认 false；默认阈值见示例。稀疏率为本 rank 每次实际算子调用的 INFO 日志，不改变返回结构；统计会增加同步，测速时关闭。
- `is_causal`、`scale` 默认跟随模型，覆盖会改变语义。`output_dtype` 默认 `query.dtype`，也可选 fp16/float16 或 bf16/bfloat16；仅指定算子输出，交还框架时恢复输入 dtype。`tensor_layout` 仅 NHD，offsets 由框架提供，不开放 mask 和 dropout。

同上镜像、硬件、源码与验证命令，新增 CDF、逐头参数、显式 scale/causal、FP16 算子输出和稀疏率用例。单测 20 项通过，单卡 25 项、双卡 Ulysses 15 组 × 2 ranks 与 DAS 直调逐元素一致。另用官方 JSON 解析器验证四维 Top-K 和嵌套 CDF 两例，确认 INFO 输出。未验证整模型质量、性能、图捕获、TP 多卡或 FP8。

### 2026-12-21 MiniMax H3 TeaCache 放行 SPARGE_ATTN

在 Plugin `6d8abca` 上，T2VA 使用 `transformer=sparge_attn`、`topk=0.5`、`precision=int8_bf16` 和 `enable_teacache=true` 时，DiT forward 进入 `around_spectrum_requested` 被旧白名单拒绝。仅补充 SPARGE_ATTN，保持未知后端拒绝、PDD 检查及 SOL_ATTN 专属 dense_steps 刷新逻辑不变。

在 1221 基础镜像中使用安装的 SGLang 和 Adapter，以 Plugin 源码根目录为 PYTHONPATH，运行 `HIP_VISIBLE_DEVICES=1 python -m pytest -q -p no:cacheprovider tests/test_minimax_h3_teacache.py tests/test_diffusion_sparge_backend.py`，17 项通过。新增用例使用真实 forward context 检查 sp_ws=1/8 的准入、步号和未知后端拒绝，非实际八卡执行。此前隐藏设备并使用本地上游源码时，收集阶段因 norm_infer 导入失败。未重打镜像或验证组合出片。

### 2026-12-22 SpargeAttention 后端命名

将 HCU 专用实现移至 `hcu_sparge_attn.py`，同步更新 `attention.py` 的导入与动态路径。`transformer=sparge_attn` 配置和计算逻辑不变。已验证动态加载 `HcuSpargeAttentionBackend` 并解析到 `HcuSpargeAttentionImpl`；Sparge、Sage 和 TeaCache 回归通过 33 项测试及 27 项子测试。未重跑端到端生成或浏览器验收。

## 2026-12-23 Hunyuan 推理解析器避免思考内 `<tool_calls>` 草稿提前截断

在 SGLang 1.0.0 中，`HunyuanDetector` 继承 `BaseReasoningFormatDetector` 并将 `tool_start_token` 设为 `<tool_calls>`。当模型在 `<think>...</think>` 内部先写出 `<tool_calls>` 调用草稿、随后正常闭合 `</think>` 并输出真实调用时，上游 `_detect_and_parse_impl` 会在首个 `<tool_calls>` 处提前结束思考，把草稿与真实调用一并送入工具解析器，导致单次请求返回多余工具调用。

- 新增 `hcu_sglang/reasoning_parser.py` 并在 `hcu_sglang/__init__.py` 注册 `AROUND` Hook，仅在 HCU 且实例为 `HunyuanDetector` 时生效：当完整文本中存在 `think_end_token` 时优先按 `think_end_token` 切分思考与正文；缺失 `think_end_token`、非推理文本、非 `HunyuanDetector` 或非 HCU 路径均直接委托上游原实现。
- 新增 `tests/test_hunyuan_reasoning_parser.py`（6 项单元测试），覆盖思考内 `<tool_calls>` 草稿、带后缀的 `<think:opensource>` 标记、缺失 `</think>` 回退、非 Hunyuan 解析器隔离、非 HCU 跳过及 Hook 注册。本地通过 `python3 ci/l0_gate.py` 与 `tests/test_hunyuan_reasoning_parser.py`；另在 SGLang 1.0.0 容器中使用真实 `HunyuanDetector` 与 `HunyuanToolCallParser` 验证端到端解析。未修改流式逐 token 解析路径及非 Hunyuan 模型。

## MiniMax-H3 BF16 Diffusers 权重加载（2026-12-23）

基于 `4a4a984`，在 `MiniMaxH3DiTModel.__init__` 后包装原有的权重预处理器。仅在 HCU 非量化 Diffusers 路径中，当完整转换流不含 `rope.inv_freq` 时，按 `rope_theta`（默认 10000）与 `rope_inv_freq_len` 在 CPU 上生成 FP32 频率。已有张量原样保留，不写权重目录，不改变原生布局的加载路径。同步更新注册契约和回归测试。

验证：在 SGLang 1.0.0 容器中使用 BF16 索引的 638 个键和 meta 占位张量执行真实格式转换，原路径缺少该键，补齐的 16 个 FP32 值与临时权重脚本结果逐位一致。另在 SGLang 1.0.0（20261220-2203）镜像只读挂载新插件，直接加载 14 个 BF16 分片，八卡 TP2 × SP4 全常驻，11 步 TeaCache、seed 1101 的 MP4 与原补权重脚本基线 SHA256 完全相同，全片解码通过。未验证其他并行配置。

## 2026-12-23 本地模型自动加载 chat_template.json

Qwen3-ASR-1.7B 在 SGLang 1.0.0 中可以通过生成健康检查，但 processor 和 tokenizer 都没有提供聊天模板。未指定 `--chat-template` 时，单条文本和音频请求在 `/v1/chat/completions` 均返回 HTTP 400。

将 [sglang-das #669](https://github.com/HYGON-AI/sglang-das/pull/669) 的回退逻辑迁入 `hcu_sglang/chat_template.py`。Plugin 入口在 HCU 上为 `TemplateManager._resolve_hf_chat_template` 注册 AROUND Hook。保留显式模板、内置匹配及原方法返回的模板。仅在 tokenizer 已初始化、原方法未解析到模板且模型目录有 `chat_template.json` 时读取其中的非空字符串 `chat_template`，交回 SGLang 处理。缺文件保留原返回值，JSON 格式或字段错误直接报错。同步更新 Hook 目标清单并增加 7 个单测。

在 Plugin `4a4a984` 加本次改动、Adapter `634010a` 和 SGLang 1.0.0 上通过 `PYTHONPATH` 加载 Plugin 源码。Linux 容器通过模板、Hook 注册及相邻解析器测试共 33 项。单卡 gfx938，TP1，BF16，FA3，关闭 prefill/decode CUDA Graph，未传模板参数。日志确认读取模型目录的 JSON 并识别为 OpenAI 格式。生成健康检查、单条文本和静音 WAV 请求均返回 HTTP 200。另用 16 kHz 单声道合成英文语音确认转写内容，记录到 44 个音频 token。启用 `--reasoning-parser qwen3` 时转写默认在 `reasoning_content`，请求设置 `separate_reasoning=false` 后在 `content`。未验证多卡、流式请求、其他模型或语料集准确率。

## 2026-12-23 DeepSeek V4 NextN 草稿权重加载

模型 CI 的 dashhub-862 在加载 EAGLE 草稿权重时失败。SGLang 1.0.0 的 NextN 直接初始化 `nn.Module`，跳过主模型的构造方法，共享加载逻辑先后读到缺失的 `encoder_only` 和 `channelwise_fp8`。在 `deepseek_v4/hooks/causal_lm.py` 中仅为 HCU 上的 NextN 注册构造后 Hook，缺失的两个字段分别默认为 `False`，保留已设置的值。

- 用本地 SGLang 1.0.0 源码中的 NextN 构造与加载方法、HookRegistry 和 CPU PyTorch 隔离执行 `tests/runtime/v4_execution_current.py` 新增用例。修复前复现 `encoder_only` 异常，修复后 `mtp.0.e_proj.weight` 正确写入草稿投影层。模拟并行环境后，空权重、加载后处理和预编译入口检查通过。
- `tests/runtime/dsv41_epd_cpu.py` 中角色构造和已有属性保留检查通过。全套 21 项中 20 项通过，另 1 项图回放测试在基线上也因找不到 `can_replay_locally` 抛出 `StopIteration`。尚未使用 BW1100 八卡和完整 FP8 权重验证图捕获及推理。

## 2026-12-23 GLM-5.2 INT4 AITER DeepEP 捕图修复

`SlimQuantW4A8Int8AiterMoEMethod` 在 DeepEP 分支按 HIPC 布局打包专家权重后直接返回，未设置分派标志。GLM-5.2 INT4 在 EAGLE target verify 捕图时，`around_run_moe_core` 因此回落到上游废弃的 masked 路径，报 `forward_deepgemm_masked is deprecated`。在 HCU 上复用 `slimquant_deepep.configure_layer`，按实际 DeepEP 模式配置 masked 和 contiguous 分派。未改权重布局、scale 或非 DeepEP 路径。

- `dff3bb3c` 上用 CPU 张量运行 `tests/runtime/deepep_w4a8.py`，模拟设备属性和打包内核。新增用例在修复前的 auto、low_latency、normal 三个子项均未调用 `set_quant_config`，修复后均通过，样例 scale 不变。原文件 15/16 通过，修复后 16/17 通过；两者均在 `test_auto_low_latency_removes_the_shared_weight_padding` 因测试层缺少 `dispatcher` 报错。
- 此前在 `98751f9b` 上用同一配置调用加诊断日志做八卡隔离验证：SGLang 1.0.0、`slimquant_w4a8_marlin`、AITER、TP8/EP8、Attention DP8、DeepEP auto、EAGLE 3/1/4，关闭 prefill Graph，decode Graph full。原包启动失败；补丁下八个 rank 完成 target verify 捕图（BS 1–4），服务就绪，短答和 HumanEval 各 3/3。GPQA Diamond 严格评分 0/3（两条格式错误），未进入全量。未在当前提交上重跑八卡或验证其他模型，不作精度和性能结论。

## 2026-12-24 DeepSeek V4 NextN 草稿图捕获

dashhub-862 显式设置 `--moe-runner-backend deep_gemm` 后通过主模型图捕获，随后 NextN 走 CUDA 单张量分支，对 HCU decoder 返回的四元组调用 `flatten` 失败。在 `deepseek_v4/hooks/decoder.py` 注册构造前 Hook，仅当 NextN 引用 `DeepseekV4PlatformDecoderLayer` 时将 NextN 模块的 `_is_cuda` 设为 `False`，复用上游四值解包和延迟 `hc_post` 处理。该设置在进程内持续生效。同步更新 Hook 目标清单和构造分支测试。

- 基于 `a4288e0` 在 BW1100 八卡使用带诊断打印的临时版本验证。SGLang 1.0.0、DeepSeek V4 Flash Channel FP8、TP8、Attention DP8、DeepEP auto、EAGLE 3/1/4 下，主模型和草稿图捕获完成。5 条算术题及 1 条连续生成请求均通过。启动脚本仍需显式选择 `deep_gemm`。
- 本地去掉诊断打印后，用 SGLang 1.0.0 HookRegistry 和 NextN 构造方法隔离验证。新增用例修复前失败，修复后 HCU 和其他 decoder 分支均通过。CPU 模拟 decoder 和投影，验证上游前向方法处理 0 和 2 个 token 时的四值解包及延迟 `hc_post`。未对去掉打印的版本重跑八卡或全量精度。
## 2026-12-24 DeepEP auto 下的 Channel FP8 配方兼容

在 `release/sglang_v1.0.0` 的 `a4288e06` 上复查 #376。SGLang 1.0.0 的 DeepEP 支持 AITER，单独开启 `SGLANG_ROCM_USE_AITER_MOE` 就能让 `will_use_aiter_moe()` 返回真，导致 DeepSeek-V4-Flash 等模型的显式 Channel FP8 配方在 `auto` 下被拦截。

- 仅修改 `layers/moe/deepep_fp8.py` 的开关判断。原先被拦截的 `auto` 仅在 `SGLANG_USE_DEEPGEMM_MOE`、`SGLANG_USE_FP8_W8A8_MOE`、`SGLANG_ROCM_USE_AITER_MOE` 同时开启，且全局 `SGLANG_USE_AITER` 和 `SGLANG_INT4_WEIGHT` 均未开启时放行。前三项每次调用读 `get_bool_env_var`，后两项读官方 `envs` 字段的 `.get()`。保留 HCU、DeepEP、层类型、量化、激活和显式关闭检查，显式 runner 与共享后端选择逻辑保持原样。
- 核对 `deepep_current.py` 的默认 GroupGEMM 路径。初始化传入的 `hcu_legacy_groupgemm` 和 `hcu_w8a8_fp8_dispatch` 让 normal 使用逐 token FP8 和 256 对齐，低延迟使用逐 token 缩放。即使导入时缓存的 FP8 开关为假，逐层标志仍然生效。通信代码未改。
- 指定 SGLang 1.0.0 解包根目录为 `SGLANG_SOURCE_ROOT`，用 Python 3.12 和 CPU PyTorch 执行 `tests/test_glm53_serve_defaults.py`。矩阵覆盖 2592 组，基线有 4 个开关判断失败子项，修复后通过。仅符合条件的 `DeepEPMoE` 重排权重，普通层保留原权重。IFB 和 decode 分别执行 contiguous 和 masked 分支，检查两次 GEMM 消费的权重对象、合并格式与回退调用。与 `tests/test_hcu_runtime.py` 合计 23 项通过。
- 测试模拟了打包、通信和设备算子。未在 HCU 上验证多卡通信、实际内核调用、Graph 重放、端到端精度或性能。
## 2026-12-24 W8A8 INT8 DeepGEMM 在 gfx936/gfx938 auto 模式下共用 pair32 重排权重

Hy3-Channel-INT8-w8a8 在 BW1000（64 GiB，`gfx936`）启用 TP8DP8 + `--deepep-mode auto` + `--quantization slimquant_marlin` 时，`prepare_w8a8_int8_deepgemm_weights` 对每层 `w13_weight`/`w2_weight` 分别调用 `pack_i8_weight_pair32` 和 `marlin_i8_contiguous_weight` 打包两次；在 `gfx936`/`gfx938` 非 ASM 路径且安装的 DeepGEMM 已把两个包装器统一到 pair32 时，两者输出同一布局但各自占用独立显存，导致 MoE 权重显存翻倍并在后处理阶段 OOM。注意 `configuration.md` 记载钉定的 gedf118 包在 `gfx936` 上 contiguous 包装器返回三维 vendor 布局，与 masked 的七维 pair32 不是同一种排列，不能无条件共享。

- 修改 `hcu_sglang/layers/quantization/hcu_deepgemm_w8a8_utils.py`：当 `arch in ("gfx936", "gfx938")`、`not use_asm` 且同时需要 contiguous 与 masked 布局时，先按 `configuration.md` 的顺序打包 masked 布局，再执行 contiguous 打包并校验其输出：为七维 pair32 时丢弃多打的副本，让 `w13_weight_deepgemm_masked`/`w2_weight_deepgemm_masked` 与 `w13_weight_deepgemm`/`w2_weight_deepgemm` 注册同一张量引用；钉定 gedf118 包返回三维 vendor 布局时保持两种布局分别打包；同时改为逐张量（`w13` 后 `w2`）打包并立即释放原权重引用，降低后处理峰值显存。ASM 路径、纯 normal、纯 low_latency 及其他架构保持不变。
- 更新 `tests/test_int8_deepgemm_weight_dispatch.py`：pair32 统一的包下验证 masked 先打包、副本丢弃后缓冲区对象共用；新增 gedf118（三维 vendor 布局）回退用例验证两种布局分别打包且顺序保持 masked 先行；通过本地 `python ci/l0_gate.py` 并在 SGLang 1.0.0 容器中运行 `tests.test_int8_deepgemm_weight_dispatch` 与 `tests.runtime.compressed_int8`（28/28 通过）。
- 在 BW1000 8 卡（`gfx936`，64 GiB/卡）与 12-23 镜像（`sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-sf_b090-20261223-2203`）上，通过 `PYTHONPATH` 加载本分支代码，按 `dashhub-284` 完整命令实测 `Hy3-Channel-INT8-w8a8` TP8DP8 + `--deepep-mode auto` + `NEXTN`（2/1/3）+ `slimquant_marlin` + `fp8_e5m2` KV：主模型加载后每卡显存 `42.87 GB`（剩余 `19.68 GB`，不再 OOM），NextN 占 `2.43 GB`（剩余 `17.25 GB`），KV Cache 分配 `50752` tokens，655 s 服务就绪；中英文 `get_weather` 工具调用均返回 `num_calls=1`，基础问答（`42`、`巴黎。`）正确。未测全量 benchmark 精度或吞吐性能。

## 2026-12-24 MiniMax M3.1 DSpark 捕图时补齐 HIP Verify 初始化

SGLang 1.0.0 按 `is_hip()` 的返回值导入稀疏注意力的 HIP 辅助模块并初始化后端。
HCU Adapter 暴露 CUDA 语义时跳过这两步。原插件只恢复了实例上的 `is_hip`，
导致 Target Verify 捕图期间 `forward_decode` 找不到 `_hip.verify_num_draft`。

修复沿用 `_restore_hip_verify`，保留原有 HIP、DSpark 及线性草稿链检查。
缺少模块绑定时使用上游的 `minimax_sparse_backend_hip`，每个后端实例调用一次
`init_sparse_backend`，随后再启用 HIP Verify。保留原生初始化过的实例和非 DSpark 路径。

在八张 gfx938 96 GB 上以 SGLang 1.0.0、Channel FP8 W8A8、TP8、Attention DP8、
EP1、内置 TP MoE、FP8 KV、DSpark 7+1 和 32K 上下文复验。
先复现未绑定模块的异常，再用本分支插件验证，八个 rank 完成 Target Verify 和
Draft 捕图。算术 9/9、并发数列 16/16。8 条长文检索在上限 1024 时有一条因长度
截断，改为 4096 后同组复测 8/8。未做全量精度、性能或其他硬件与量化组合的验收。

## 2026-12-17 MiniMax-M3 FP8 EPLB 适配

- 基线：SGLang 1.0.0 容器 `sglang_1.0.0_ycy_minimaxm3`、Adapter `2def0b26`、Plugin `f81ea10f`，8×BW1100(96G)。原 Cookbook 的 P 脚本删除已废弃的 `SGLANG_ENABLE_CP_V2`，D 脚本将 `--dp-size 8 --enable-dp-attention` 替换为 `--attn-dp-size 8`；其余服务参数沿用原配置。
- P 首次使用上游源码覆盖启动，在 EPLB 映射初始化时因 SGLang 1.0.0 删除 `_logical_to_all_physical_raw` 而失败。该私有函数原本只从映射行提取非 `-1` 的物理专家 ID；插件改为在本地完成相同提取，避免依赖该上游私有函数。Adapter 未修改。
- EPLB 修复后，P 进入模型构造，又因替换版 `DeepEPDispatcher.__init__` 未接收上游新增的 `runner_backend` 而失败。对齐上游构造函数：接收并传入内部 dispatcher 基类，保留该属性；未改变现有 DeepEP 算法。
- 权重加载完成后，decode graph 预热通过 `HybridAttentionBackend.forward` 用关键字 `q/k/v/layer/forward_batch` 调用基类；旧 `around_forward` 固定要求位置参数而失败。改为按位置或关键字读取空闲 rank 所需的 `q/layer/forward_batch`，原调用参数原样透传，避免影响非空闲路径。
- 后续图捕获在 `DeepEPMoE.run_moe_core` 遇到上游 `forward_deepgemm_masked is deprecated` 断言。插件旧 grouped DeepGEMM 路径排除了带 `gemm1_alpha` 的模型；M3 需要 alpha=1.702、clamp=7.0 的 SwiGLU-OAI。实际层构造探针显示量化外层为 `CompressedTensorsFusedMoEMethod`，Channel FP8 scheme 保存在 `layer.scheme`，首层号为 3。
- 尝试让这类层使用上游 Triton runner，图捕获又因 DeepEP 的 `DeepEPLLDispatchOutput` 没有标准 dispatch 所需的 `topk_output` 而失败。因此恢复 P/D 脚本的 `--moe-runner-backend deep_gemm`，保留现有 DeepEP grouped GEMM，并在激活阶段为带 alpha 的模型调用 SGLang SwiGLU-OAI split kernel 后执行逐 token FP8 量化。masked 路径先清零未被 GEMM 写入的 padding 行。无 alpha 的已有路径保持原融合激活。
- 新路径完成全部三个 decode graph shape 后，调度循环因上游新增 `shutdown_vote`、`drain_column` 参数而失败。同步扩展插件的 MLP sync 行布局：保留上游的关闭投票第 11 列、drain 第 12 列，插件 CP token 计数移至第 13 列；更新 local/fallback/gather/finalize 和结果回写，避免只吞参数而丢失关闭或 drain 语义。
- P 随后 ready，`/health` 为 200，但原始生成和 chat 各一条都出现乱码/重复字符并以长度上限结束，不能认定模型正确。模型目录的 `kv-cache-scales.safetensors` 有 60 层独立 K/V scale 共 120 个，实际值并非 1.0；SGLang 日志明确警告未加载并回退为 1.0。P/D 脚本显式传 `--quantization-param-path`，插件仅给缺少该方法的 MiniMax-M3 causal/VL 模型类补 scale 加载方法，严格检查文件 key、正数/有限性和层数。实际生成复验待做。
- 首轮 scale 加载因 `k_scale/v_scale` 是已注册 `Parameter`，不能替换为 float 而失败。改为原位写入 Parameter 并同步 `k_scale_float/v_scale_float`；60 层模拟层与真实校准文件的定向加载检查通过。实际服务复验待做。
- P 复验中 8/8 worker 均记录了校准 scale 加载、没有默认 1.0 警告，服务 ready 且 `/health` 200；但同一条 1+1 chat 仍是乱码/重复字符、`finish_reason=length`，因此功能验收失败。已停止 P 并释放 8 卡，转 D 脚本隔离共用与 P 专有路径。P 的根因仍待定位。
- D 首次加载草稿模型时，SGLang 1.0.0 的 `load_kv_cache_scales` 使用目标模型的 FP8 KV dtype 和全局校准文件，误将目标校准文件传给 BF16 KV 的 `LlamaForCausalLMEagle3` 草稿模型。新增 around hook：仅当模型配置为该 EAGLE3 草稿、草稿 KV 参数为 BF16 时跳过 scale 加载；目标模型仍按原流程加载。容器 Python 3.12 语法检查通过。真实 D 重启中目标与草稿各 8 个 worker 均完成加载，target/draft graph 捕获通过；启动预热完成后 `/health` 为 200。温度 0 的三条 chat 请求分别回答 `2`、`12`、`Blue`，均以 `stop` 结束。测试后向主进程发送 SIGINT 释放 8 卡。
- 阶段验证：D 启动、健康检查与三条实际生成通过；原 FA3 P 虽启动、健康检查通过，但实际生成异常。后续 P 对照试验与当前可用配置见下。尚未验证性能或 PD 组合。
- P 定位试验 1：临时脚本把 CP 从 8 改为 1，并关闭 `--enable-prefill-cp` 与 query-sharded CP，其余 P 关键配置（FA3、FlashMLA、DeepEP、FP8）保留。8 卡加载、图捕获、启动预热完成，`/health` 200，但同一条 1+1 chat 输出乱码并以 `length` 结束。因此异常并非仅由 CP 开关引起；该试验不能证明 FA3、FlashMLA 或专家路径正确。试验脚本为仓外诊断文件，不是正式部署配置。
- P 定位试验 2：沿用无 CP 脚本，另将 prefill 注意力改为 Triton，并关闭两个 gfx938 FlashMLA 优化开关；其余 FP8/DeepEP 配置沿用。服务 ready、`/health` 200，1+1 和 3×4 分别回答 `2`、`12`，均以 `stop` 结束。说明这组 P 的权重和专家路径至少可完成短请求，问题落在试验 1 与 2 之间的 FA3/FlashMLA 路径；尚不能区分两者。
- P 定位试验 3：沿用无 CP 与 FA3 配置，仅关闭两个 gfx938 FlashMLA 优化开关。服务 ready、`/health` 200，但 1+1 仍输出乱码并以 `length` 结束。与试验 2 对照，当前 FA3 prefill 路径是主要嫌疑；FlashMLA 开关单独关闭不足以修复。尚需确认 CP8+Triton 能否工作，以及 FA3 路径的具体数值偏差。
- P 定位试验 4：保留原 CP8、FP8、DeepEP、EPLB、图和其余参数，只把 `--prefill-attention-backend fa3` 改成 `triton`。服务 ready、`/health` 200，三条短 chat 分别回答 `2`、`12`、`Blue` 且 `finish_reason=stop`；一条 6591-token 长请求回答 `12` 且正常结束，日志记录新 prefill token 6463，覆盖脚本设定的 4096-token CP 门槛。正式 P 脚本已做同一行修改，与通过测试的诊断脚本逐字节相同，`bash -n` 通过。此变更可能影响 P 的吞吐/TTFT，尚未跑性能基准；FA3 的数值根因也未定位。

### 2026-12-18 MiniMax-M3 FA3 FP8 varlen 缩放诊断

- 同一 nmz26 / 1.0.0 容器、同一 dirty 基线继续排查。实际 FlashAttention 为 `2.8.4+dtk2610.torch2130.2612151946.gc4d69b`；`libflash_attention.so` SHA256 为 `6570678e6554a0755529f36cb17800e61ef528baa29f1cf2dcfabb48f3985658`。旧 0.5.22 容器当前的该库哈希相同，不能据此声称是本轮升级了 wheel 导致回归。
- 算子级复现使用实际 wheel 的 paged / contiguous varlen 入口、E4M3 Q/K/V、head dim 128、8 Q heads / 1 KV head。只改变非 1 的 K/V descale，输出完全不变；常量 V=64、V descale=1/64 时仍输出约 64，预期为 1。BF16 分页对拍误差约 7e-5 RMS；FP8 page64 / page128 均失败，不能归因为 page128 本身。使用已量化输入构建独立 FP32 oracle，新增 GPU 回归修复前 relative RMS=627.3459，门槛为 0.02。
- 在现有 HCU FA 封装中针对 gfx938 MiniMax-M3 + FA3 + E4M3 KV 的静态逐层 scale 路径修正：从已加载的 `k_scale_float/v_scale_float` 传递请求局部 ContextVar；K scale 合入 native softmax scale，V scale 作用于 native 输出，同时不再向 native 重复传 descale。保留 FP8 Q/K/V 和原 native 内核，不把 KV 展开为 BF16。原位 cache、页表、窗口和因果配置不变；LSE 不乘 V scale，并补齐对 native 的 return_softmax_lse 传递。其他模型与 backend 保留原路径。
- 静态 scale 缺失或非法时在改写任何上下文前报错；正常返回或异常退出都恢复上下文。回归覆盖模型/架构/FA 版本/缓存类型的准入、关闭路径、输出与 LSE、异常恢复及真实 GPU 数值。
- 第一轮修复后随机输入与 FP32 oracle 的 relative RMS=0.0267858，未通过最初 0.02 的断言。保留该失败；另测原生 FP8 概率量化近似有相近量级偏差，不能把该残差归为已修复或直接放宽容差。回归拆开检查：随机输入与同输入、等价缩放的 native direct 必须逐值一致；另用二值 K/V、QK 差值为 ln(2) 的解析用例，保留原 0.02 / atol 0.003 的独立 FP32 检查。随机输入对 FP32 的误差继续单独报告，不作正式精度通过结论。
- 诊断探针第一轮因 source patcher 的缩进规则而在加载后退出，没有取得模型数值证据。探针留在仓外，修正后先做生成代码语法预检。真实模型同输入对拍、修复后回归、原 CP8 FA3 服务与 D 回归仍待完成；尚无正式精度或性能结论。
- 修复后的定向回归 21 项、12 个 subtest 通过。随机输入与 native direct 逐值一致；解析用例对独立 FP32 oracle 的 relative RMS=0.00192423。Dumper 诊断配置两次在模型构造时显存不足，本次暂改为环境变量控制的本地临时探针，正式复验前删除探针接线；该显存失败尚未归因，不能宣称修改 mem fraction 即可解决。
- 临时探针服务完成原始错误复现和同进程启用缩放修正的对照：关闭修正时 1+1 乱码、length；启用修正并 flush cache 后，三个短问答、6591-token 长输入、重复长输入和两路并发共 7/7 正确且 stop，decode graph 保持开启。重复长输入命中 6528-token cache。实际 dense attention 为 Q `[198,64,128]`、4 KV heads、BSHD page128，K scale=0.02406529、V scale=0.006321498；同输入独立 FP32 对拍原输出 RMS=52.36217、修正后 RMS=0.00257023，参考 RMS=0.32874268，支持缩放失效归因。
- 临时探针接线已从运行时代码删除；P 正式脚本恢复 `--prefill-attention-backend fa3`，正式无探针复验待做。Adapter、SGLang 源码和 native wheel 未修改。
- 同次跟踪发现长输入实际 Q 仍为 `[6463,64,128]`，没有 CP 分片。`cp_token_counts.enable_cp_v2` 仍读取插件注册的默认 false 旧字段，而 SGLang 1.0 的 `REMOVED_ENVS` 已声明该开关删除、通用 prefill CP 只有 strategy 实现。先前仅超过 4096-token 不证明 CP 路径命中。CP 开关迁移及真实 CP8 复验待完成。
- CP 准入回归按真实插件环境注册后，修复前 3 失败 / 3 通过；失败覆盖 HCU strategy 可用性和真实 CP batch 向 strategy 的分发。`cp_token_counts.enable_cp_v2` 改为 1.0 的通用平台规则，移除 HCU 对已删除环境变量的依赖；仍由 CP 配置、mode、strategy 和全局计数决定 batch 是否进入 CP，NPU/MUSA 平台限制保持。该修改限定在当前 1.0 release 工作树，尚未声称支持旧版宿主。正式 CP8 服务复验待做。
- 无临时探针的 FA + CP 定向回归 27 项、12 个 subtest 通过。复验前已等待自有测试进程及显存完全释放。沿用可选 `HCU_ATTN_TRACE`，为新增 M3 缩放命中记录增加 Q shape、max query length 和 page size，均取 Python metadata，不读取 GPU tensor 或在 graph 中同步；用于区分配置 CP8 与实际分片调用。
- 正式 CP8 首次实际进入上游 Zigzag materialize_full_kv，启动预热暴露 MiniMaxHybridAttnBackend 缺少 token_to_kv_pool；不是 FA3 数值回归。Adapter 的 prefill_cp 通过 post-import 为该类补缺失池访问委托，保留上游已有属性；具体契约和回归见 adapter-das 的 docs/minimax-m3-cp-pools.md。修复后的正式分布式服务验证待做，之前 7/7 仅属 CP 未实际激活时的 FA3 结果。
- 池访问修复后，FA3 已实际处理 CP8 的本地 Q（预热各 rank 为 12/13 行）；随后 MiniMax 稀疏层普通缓存写入报 32 对 198 行不匹配。根因为完整 hcu 入口没有注册现有 MiniMax sparse CP Hook，该 Hook 只在独立 hcu_minimax_m31 入口且 HCU_PREFILL_CP=1 时注册。完整入口现为 HCU 注册相同窄 Hook，由运行时 is_cp_active 决定是否执行；不启用独立入口的其他候选优化，也不新增环境变量。补齐 1.0 的 out_quant 参数：非 CP 完整透传，CP 分段保留现有 BF16 输出合并，由输出投影继续量化，与上游 padding 禁融合输出量化的约定一致。
- 初版入口测试漏调 load_plugins，缺注册断言不能作为有效 red 基线；原始服务 traceback 和完整入口源码证明缺接线，out_quant 修复前另有真实 TypeError。补齐公开 load_plugins 后，真实 HookRegistry/实际方法已包装断言、非 CP 参数透传及已有 CP 单测共 10 项、13 个 subtest 通过。新增真实后端 forward_extend 的严格全局行数存储检查，验证 gather→store 顺序与输出合并；仅 GPU kernel 以 CPU 张量替身隔离。完整服务复验待做。
- 最终生产代码下 FA3/CP 开关回归再次 27 PASS、12 个 subtest，入口及实际后端行数测试 3 PASS；前次已有 CP 单测 8 项、13 个 subtest 通过。Adapter 池接口 5 项、CPU 算子 38 项及双仓 L0 通过。随后正式 P 重启在构造权重阶段 OOM：KFD/容器归属确认另一容器 zyq-glm53-tp8-gptq26 同时加载 GLM-5.3 INT4 八卡任务，各卡约占 52 GB。已退出本次 M3 失败进程和失效就绪客户端，没有停止其他任务。正式 FA3+CP8 的 7 项生成验证和最终代码下的 D 复验仍待资源释放；无新增 TPS/TTFT 或完整精度结论。

### 2026-12-21 MiniMax-M3 P/D 服务复验

- 环境：nmz26，容器 `sglang_1.0.0_ycy_minimaxm3`，SGLang 1.0.0；Adapter `release/sglang_v1.0.0` 的 `2def0b2` 加本地池代理修改，Plugin 同分支 `f81ea10` 加本地修改。两仓经 `release_1.0.0_m3/overlay` 加载。SGLang 源码及原生库未修改；运行时代码较上一节未再改动。
- P：八卡空闲后执行 `serve_channel_fp8_prefill_v1.sh`。8/8 worker 完成目标权重和 KV scale 加载，Decode Graph 捕获通过，服务 ready。启动预热时 8 rank 均记录 `query-sharded Zigzag sparse prefill active`；FA3 trace 中每 rank 局部 Q 为 12/13 行、page128，确认 CP8 和缩放修复均被实际调用。7 项确定性 chat 检查（`2`、`12`、`Blue`、6591-token 长输入 `12`、重复长输入 `12`、并发 `8/24`）全部与预期完全一致，`finish_reason=stop`。长请求日志记录新 prefill token 6463；重复请求记录 cached token 6528。此前 32 对 198 行的稀疏写入错误未重现。
- D：P 主进程 SIGINT 退出且八卡显存释放后执行 `serve_channel_fp8_decode_page128_v1.sh`。8/8 worker 的 FP8 目标模型和 BF16 EAGLE3 草稿模型完成加载，目标 verify 及草稿 decode/extend Graph 捕获通过；`/health` 为 200。使用同一组 7 项请求，答案均与预期完全一致且 `finish_reason=stop`。测试后向自有 D 主进程发送 SIGINT，确认相关进程退出。
- 证据保存于工作区根目录 `diagnostics/fa3-20261221/`：`p-smoke.json`、`d-smoke.json`、`p-fa3-trace.jsonl`、`p-service.log`、`d-service.log`。两仓没有 commit/push。两次服务退出日志中的 `CancelledError`/`KeyboardInterrupt` 出现在主动 SIGINT 后，启动及请求期间未见同类 traceback。
- 文档更新后以外置 `plugin-guide.html` 重建并通过 `--check`，Plugin L0 与双仓 `git diff --check` 通过。本节点主机和目标容器均未找到浏览器可执行文件，因此离线导览的实际浏览器渲染、交互与窄屏显示未检查。
- 验证边界：这是所列请求的功能 smoke，不是完整模型精度或受控性能验收。P 运行期间 `wanghl_op_test` 容器在 7 号卡运行调优；D 运行期间同一容器又在 7 号卡运行基准任务。因此两套服务的单次耗时都不可用于 TPS/TTFT 对比。未测标准负载下 TPS、TTFT，也未进行 P/D 分离部署。

### 2026-12-23 MiniMax-M3 上游同步与待复验范围

- 在保留本地 M3 修改的前提下，将 Plugin 快进到 `release/sglang_v1.0.0@a4288e0`，对应 Adapter 快进到 `b6c8735`。两仓原始差异及未跟踪文件已备份于工作区 `diagnostics/upstream-sync-20261223/`。两仓仍通过同一 overlay 加载，容器和 SGLang 1.0.0 源码未更换。
- 上游 `f6a16a3` 已实现与本地等价的 EPLB 映射行过滤，故去掉本地重复差异。DeepEP dispatcher 的 `runner_backend` 兼容也已在上游，最终不再保留本地改动。上游仍未提供 M3 KV scale 加载、EAGLE BF16 草稿隔离、FA3 E4M3 缩放补偿、M3 SwiGLU-OAI Channel FP8 及统一入口的稀疏 CP 注册，这些差异继续保留。
- 上游 CP 准入增加了 GLM-5.3 与 HYV4 的模型特例；本地原先移除整个 HCU 准入门会扩大影响范围。合并后改为仅给 MiniMax-M3 文本/VL 模型的 Zigzag prefill CP 加特例，保留上游其他模型的准入和显式旧开关逻辑。上游 FA3 新增 BF16 page64 奇数 Q 行填充，和本地 M3 E4M3 scale 补偿合并在同一 varlen 出口；两个 dtype 条件互斥，填充后再应用 V scale。
- 在目标容器完成 Adapter 池访问测试 5 项、Plugin M3/CP/EPLB 定向检查 30 passed、2 GPU skipped、8 subtests passed，GLM-5.3 CP 对齐检查 10 passed、126 subtests passed；双仓 L0 均通过。随后将 GPU 1 单独暴露给 FA3 缩放数值测试，全部 14 项通过，包括先前跳过的 2 项 GPU 用例。扩展回归中另有 `tests/runtime/deepep_current.py` 两项失败：上游测试替身缺少当前运行时读取的 `comm_experts`，相关运行时代码与测试均无本地差异；其余 27 项与 50 个子测试通过。八卡 P/D 服务仍待 nmz26 0 号卡被其他任务释放，旧版 7/7 不能作为本次上游组合的验收结果。
- 增补 Channel FP8 MoE 回归时发现旧配置替身没有可选的 `gemm1_alpha` 属性；本地新分支将缺失值按 `None` 处理，保持无 alpha 的旧融合路径，相关 M3/DeepEP 测试随后 14/14 通过。另一个旧 `prefill_sync_cpu.py` 测试文件仍按已变化的宿主构造接口编写，其中 4 项失败；该文件无本地差异，不能据此宣称当前 M3 服务路径失败。

### 2026-12-25 MiniMax-M3 PR 基线核对与复验边界

- 2026-12-23，在 nmz26 的 `sglang_1.0.0_ycy_minimaxm3` 容器中，以 Adapter `b6c8735` 加 M3 池代理提交、Plugin `a4288e0` 加 M3 修复提交，通过同一工作区 overlay 分别启动八卡 P、D IFB 服务。两边的七条确定性请求均返回预期答案且 `finish_reason=stop`；包含 6192 prompt tokens 的长输入、重复输入和并发请求。P 的八个 rank 均记录 `query-sharded Zigzag sparse prefill active`；D 的八个 rank 均完成 target verify、draft decode、draft extend 三类 CUDA Graph 捕获。证据位于工作区 `diagnostics/upstream-sync-20261223/` 的 `p-smoke.json`、`d-smoke.json`、两份 service log 和 `run-status.json`。这次是功能 smoke，没有受控 TPS/TTFT 或完整精度结论。
- 2026-12-25 再次获取上游：Adapter release 为 `00540f1`，Plugin release 为 `f7bd84e`。本 M3 提交重放到 Plugin 新基线时，唯一 Git 文本冲突是本开发记录末尾双方新增的历史段落；保留双方内容。`deepep_fp8.py` 自动合并了上游 DeepEP auto 准入调整和本地 M3 SwiGLU-OAI 激活，两个改动落在不同函数区域，未删减任一分支。Adapter 池代理重放到新基线没有冲突。
- 在 SGLang 1.0.0 容器中，Plugin L0 通过；禁用设备的 CP strategy 准入用例 11/11 通过，上游 `test_glm53_serve_defaults.py` 为 15 passed、1 skipped、30 subtests passed，覆盖同文件 DeepEP auto 准入的相关门控。Adapter L0 和池接口 5/5 也通过。L0 必须从 checkout overlay 读取 Adapter catalog；若读取容器中旧安装包会错误报告四个“未知算子”及 tier matrix 过期，这不是本次 M3 差异。
- 这次 nmz26 的八张卡均被其他任务占用，未启动 rebase 后的 P/D 服务。隐藏全部 HCU 后尝试执行 Plugin 的完整 M3 定向集，得到 20 passed、2 skipped、6 failed：两项 Hook 注册断言因 `is_hcu()` 为假而未安装 Hook，四项 FA3 参数用例因容器的 `flash_attn` 仅在设备可见时导出 `flash_attn_varlen_func` 而失败。该隐藏设备运行不能作为 HCU 路径验收；后续需在有空闲卡时补齐 Plugin GPU 定向用例和新组合的八卡 P/D 服务。此前 2026-12-23 的 7/7 结果只归属于当时的上游基线，不冒充本次 rebase 后实测。

## 2026-12-25 MiniMax-H3 BF16 OutProj 的 hipBLASLt 路径

在 SGLang 1.0.0 的 HCU Diffusion 插件中，`MiniMaxH3DiTModel.post_load_weights` 只标记主干 Block 的 `attn.out_proj`。在 `UnquantizedLinearMethod.apply` 中检查标记及形状。gfx936 的连续 BF16 输入 `[27312, 3584]` 和权重 `[5376, 3584]` 使用 hipBLASLt 零工作区 GEMM，FP32 累加，BF16 输出。原有 RowParallelLinear 负责 TP 归约。设置 `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_OUTPROJ_HIPBLASLT=0` 并重新加载模型可关闭该路径。

- `multimodal_gen/minimax_h3_outproj.py` 和 `multimodal_gen/csrc/minimax_h3_outproj.cpp` 负责派发和原生调用。包内提供 C++ 源码，按源码、SDK 头文件和共享库哈希缓存编译产物。缓存命中时直接读取，首次编译通过文件锁和原子替换发布。当前 HIP stream 上执行，未匹配形状、带 bias、梯度、编译、图捕获或缺少候选时回退到原调用。同步更新包数据、注册目标、注册测试和算子测试。
- 实测环境为 DTK 26.10、Python 3.12、PyTorch 2.13、SGLang 1.0.0、adapter-das `7368595` 和 plugin 基线 `f7bd84e`，8 张 gfx936，TP=2、SP=4、Ulysses=4。未启用 H3 Linear FA。L0、12 项 Diffusion 注册测试和 3 项 OutProj 测试通过。两份 TP 权重分片的单卡对照与 PyTorch hipBLASLt 逐位一致。3 步独立 trace 中各卡 150 次命中 `MT256x256x64`。该 trace 使用优化缓存命中逻辑前的版本，首次加载包含共享文件锁等待。
- 相同 15 秒 t2va 请求，1344×768、24 fps、362 帧、131 文本 token、总长 109,248，种子 42，50 步，关闭 profiler，两个版本各运行一次。去噪阶段从 554.08 秒降至 530.47 秒，节省 23.61 秒（4.26%）。端到端从 573.49 秒降至 548.73 秒，节省 24.76 秒（4.32%）。两条视频均有音轨，逐帧解码比较的平均 SSIM 为 0.80858，输出存在差异。
- 对照覆盖单请求 BF16 推理。未验证图重放、其他架构、并发和完整视频质量数据集。

## 2026-12-25 MiniMax-H3 OutProj 支持动态行数

沿用 H3 主干 BF16 OutProj 的 `UnquantizedLinearMethod.apply` 入口和原有开关。Python 以每卡 `M >= 27200`、`N=5376`、`K=3584` 判断是否进入 hipBLASLt。原生接口接收实际行数，按线程、设备和行数缓存矩阵描述符及零工作区方案，每个设备最多保留 16 种行数。未命中时沿用原调用。

- gfx936、DTK 26.10、TP=2、SP=4。两张卡复测时，rocBLAS 在 `M=27187` 切换到 `128×128×32`。H3 按 64 个总 token 对齐，故首个慢点为 `M=27200`，总长 108800。
- 对第 0 层 TP rank 0 BF16 权重及随机输入，按 16 行步长从 27200 到 32768 的 349 个形状全部命中，输出均与 PyTorch hipBLASLt 逐位一致。交替使用多个行数后再次调用 27200，通过形状和精度检查。`M=27200` 的单次耗时从 13.12 ms 降至 3.33 ms，`M=27296` 从 13.23 ms 降至 3.33 ms。各点为 7 轮、每轮 3 次调用的 GPU 事件耗时中位数。
- 8 卡服务用 15 秒、1344×768、362 帧和 87 个文本 token 的请求验证，补齐后总长 109184，每卡 27296 行。采集其中一个去噪步，按 CPU launch 与 GPU 事件关联，各卡 50 次命中，平均约 3.30 ms。视频和音轨生成成功。
- 通过 L0 和 3 项 OutProj 测试。未测更长序列、图重放和并发。
## 2026-12-24 DeepSeek V4 MegaMoE 启动预分配

将 DeepSeek V4 Pro 的本地部署从 Plugin `f81ea10f` 加旧启动修复对齐至 `release/sglang_v1.0.0` 的 `a4288e069c02f823130ad748c13d5b2f31c0bea1`，同时使用 Adapter `b6c8735e7eee02eca20bf8eb4afae1408c79a63b`。旧分支和完整 Git bundle 保留。旧八项启动修复中，CP 参数校验、EPLB padding、模型方法接收者、HashTopK、Indexer 参数、SWA slot 和 DP shutdown 协议均采用本次上游对应实现；不把旧补丁整包重放到新版。当前 SGLang 的 DPShutdownVote 及 13 列 metadata 使用原生路径，Plugin 旧 CP 同步分支不注册。

剩余问题在 MegaMoE 公共 `allocate_mega_moe_buffers()`：运行时 forward 已由 HCU Plugin 接管，但启动预分配仍调用原生 `_mega_moe_buffer`，进入 CUDA buffer factory，且不携带 HCU runtime 与 W4A8 量化模式。在 `hcu_sglang/layers/moe/mega_moe.py` 为此入口注册 AROUND Hook，复用现有 HCU buffer 工厂和缓存，按实际 EP group、专家数、形状及 routed/shared topk 分配。非 HCU 委托有效原实现。同步登记 Hook 目标，并新增 `tests/runtime/mega_preallocation_cpu.py` 的公共入口和非 HCU 回退测试。

- 在 SGLang 1.0.0、Torch 2.13.0 的部署容器中使用上述 Adapter/Plugin 源码，CPU 测试隐藏设备且模拟 buffer factory。未修复上游的公共入口确实调用 CUDA 工厂；修复后两项测试通过，断言 HCU 工厂收到 `runtime=megamoe`、`quant_mode=w4a8` 和 routed6/shared1 的 topk7。
- 相同组合下 `v4_execution_current.py` 10 项、`v4_defaults_cpu.py` 10 项、`hcu_mega_compat.py` 4 项通过。项目隔离的四项 CPU 接口回归覆盖 EPLB padding、HashTopK 共享槽、Indexer 实参和 SWA slot 原样透传，全部通过。
- 另以四进程 CPU Gloo 验证 Plugin 注册后保留原生 DP shutdown/drain 路径，DP4、DP2/CP2、WORLD reduce 及 scheduler 回调均通过，metadata 宽度为 13。该验证不等同于 HCU CP8/EP8/PP2 推理验证。
- 两节点显卡仍被其他进程占用；本次尚未运行完整权重启动、HCU buffer 分配、生成或模型 HumanEval，不能据 CPU/源码检查宣称精度和性能通过。保留服务与真实权重占卡的后续验证条件。

## 2026-12-25 MiniMax-H3 主干 BF16 算子优化

基于 `release/sglang_v1.0.0` 的 `753757f`。新增 `packaging/h3_bf16_ops.hip`、编译脚本和插件分派，接入主干调制与注意力入口，同步注册合同及测试。通过[安装说明](installation.md)构建 wheel。独立构建验证使用 DTK 26.10、HIP PyTorch 2.13.0、Python 3.12 和 gfx936。下列性能与精度实验使用同一份 HIP 和分派源码，测量环境是 `f7bd84e` 工作区加同期 OutProj 及可选 FA 改动，单算子测试未调用这两个扩展。

- `H3_BF16_OPS` 默认为 1。仅在非量化的 `blocks.*` 内使用，退出或异常时恢复作用域。保留上游 AdaLN 质量门控、旧版 4 头开关、FA 选择和原有两次 Ulysses 通信。按张量的设备、类型、布局和对齐情况分派，沿用模型提供的有效索引。对 RoPE 缓存和调制表的索引值不执行同步读回。
- 编译时使用 `-ffp-contract=off`。AdaLN 使用 512 线程和 8 个 wave，复现当前 Triton 归约顺序与显式 FMA。残差保留乘法与加法之间的 BF16 舍入。SwiGLU 使用硬件 exp2、精确除法及激活后舍入。Q/K 每头分配 16 个线程，前 96 维应用 NeoX 旋转，后 32 维保留归一化结果，V 直接打包。输出重排按连续输出地址分配线程。
- 检查 DTK 生成的 gfx936 汇编，命中 `global_load_dwordx4`、`global_store_dwordx4`、`v_pk_mul_f32`、`v_pk_add_f32`、`v_pk_fma_f32`、`v_perm_b32` 和 `v_exp_f32`。六个入口的私有段大小均为 0。

隔离安装 wheel，使用真实首层归一化权重和合成输入，在非默认流上交替调用框架与优化实现。每次恢复原始输入，预热 5 次，记录 30 次 GPU 事件的中位数。表格单位为微秒，每格按原实现 → 优化实现列出。Q/K 基准使用当前服务已编译的 SGLang QK-Norm + RoPE 内核和原打包函数。下表不包含 FA、通信或矩阵乘法。

| 算子 | 5 秒形状，9456 行 | 15 秒形状，27312 行 |
| --- | ---: | ---: |
| RMSNorm + AdaLN | 186.24 → 163.84 | 521.44 → 462.00 |
| 门控残差 + RMSNorm + AdaLN | 356.32 → 337.28 | 1015.04 → 955.52 |
| 门控残差 | 265.92 → 244.08 | 763.92 → 685.28 |
| SwiGLU | 510.72 → 334.88 | 1457.60 → 947.20 |
| Q/K RMSNorm + RoPE + QKV 打包 | 1288.00 → 343.04 | 3688.00 → 981.60 |
| 输出重排 | 225.60 → 104.48 | 634.40 → 302.40 |
| 各项中位数之和 | 2832.80 → 1527.60 | 8080.40 → 4334.00 |

17、9456 和 27312 行的输出及原位残差逐位相同。SwiGLU 固定上投影为 1，遍历 65536 个 BF16 激活编码，同类 NaN 视作相等，未发现差异。结论仅覆盖受测输入与工具链。

另用非量化第 0 层权重与合成输入，手工组装 SGLang 主干块，使用 PyTorch 切分投影、TP2 和 Ulysses4 的真实通信及原版 FA。两种长度下八张卡均命中六项优化，首层输出逐位相同且全部有限。每轮取八卡最大 GPU 时间，交错测 12 轮取中位数，9456 行从 37.87 ms 降至 36.69 ms，27312 行从 218.32 ms 降至 214.46 ms。该对照包含输入复制，不涉及完整采样。

通过 L0 和离线构建，分别确认 DTK 生成的平台 wheel 包含共享库，缺少 aicc 时保留通用 wheel。含相同算子源码的实验 wheel 上 5 个专项测试均通过。未跑远程 Nightly，未验证图捕获性能及其他设备。
## 2026-12-25 MiniMax-H3 主干 QKV、FC1 和 FC2 的 gfx936 BF16 GEMM

沿用 `MiniMaxH3DiTModel.post_load_weights` 和 `UnquantizedLinearMethod.apply` 两个入口。只为主干的下列三类层打标，保留 TP 权重分片、Q/K/V 和 gate/up 排列、SwiGLU 以及行并行归约。开关默认启用，启动前单独置为 `0` 可关闭对应优化。OutProj 沿用原有开关、分派和 hipBLASLt 实现。

| 主干投影 | 每卡 N × K | 输入行步长（元素） | 独立开关 |
| --- | --- | --- | --- |
| `attn.qkv_proj` | 10752 × 5376 | 5376 | `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_QKV_GEMM` |
| `mlp.fc1` | 14336 × 5376 | 5376 | `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FC1_GEMM` |
| `mlp.fc2` | 5376 × 7168 | 7168 或 14336 | `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_FC2_GEMM` |

- 输入 `[M, K]` 与连续权重 `[N, K]` 必须为同卡、16 字节对齐的 BF16 张量，无偏置且末维步长为 1。仅当 `1024 <= M <= 32768` 且 M 为 16 的倍数时尝试。梯度、编译、图捕获和其他布局回退原调用。
- `minimax_h3_gemm.hip` 将 TileLang HCU 实验内核整理成按 N、K 和输入行步长特化的模板。每个线程块用 512 个线程计算 256×256 输出，K 每次推进 32。两个 LDS 槽共 64 KiB，每轮把四次全局读取和六组 LDS 读取穿插到 64 条 BF16 MMAC 中。按 16 行屏蔽尾块无效读写，FP32 累加后一次转为 BF16。
- 原地 SwiGLU 将结果写回 FC1 输出的前半行。FC2 直接读取步长为 `(14336, 1)` 的视图，权重行步长和归约维度仍为 7168，无需复制激活。
- `minimax_h3_gemm.py` 首次命中时用 DTK 的 `aicc` 和 TileLang HCU 头文件将四个入口编译到同一 HSACO。按源码、头文件、编译器文件内容与参数缓存。多进程通过文件锁和原子替换共享缓存，进程内按设备加载，跟随当前流发射。编译或加载失败会告警并回退，发射错误直接上报。
- 在仓库根目录执行 `python -m unittest discover -s tests -p 'test_minimax_h3_gemm.py' -v`。确认设备用例实际执行，检查独立开关、形状、尾块、非默认流与原地 SwiGLU 布局。
- 在 DTK 26.10、PyTorch 2.13、TileLang HCU 0.1.15 和 SGLang 1.0.0 上，使用首层两份 TP 权重分别抽测 80 种 M。QKV、FC1、原地 SwiGLU 后的 FC2 和连续 FC2 共 640 次与原始 apply 逐位一致。8 张 gfx936 逐卡使用测试权重验证 M 为 9456、18384、27296 时的命中与 M 为 1025 时的回退。GEMM、OutProj 和 Diffusion 注册共 21 项测试通过，wheel 包含设备源码。
- 单卡用首份权重交替计时，每个实现各取 48 个设备事件区间的中位数。M 为 27296 时 FC1 从 12.742 降至 12.242 ms，带步长的 FC2 从 6.618 降至 6.268 ms。该轮只测算子，未测并发及其他工具链。

## 2026-12-25 MiniMax-H3 GEMM 缓存命中时跳过编译器版本探测

八卡服务首次复测时，八个进程在检查缓存前运行 `aicc --version` 均超时，导致每个进程缓存了不可用状态，预热虽成功但三项 GEMM 均未命中。改为在进程首次构建缓存键时分块读取 aicc 以及同一 DTK 下的 aillvm clang++ 文件内容。命中磁盘缓存无需启动编译器，编译器文件变化会重新构建。重启前后设备模块的反汇编一致。

- 新增缓存测试，覆盖首次编译、清除进程内缓存后复用磁盘产物，以及 aicc 或 clang++ 内容改变时重新构建。GEMM、OutProj 与 Diffusion 注册共 22 项测试通过。
- 在 gfx936 八卡、TP2、SP4、Ulysses4 上，预先构建新缓存后重启服务。沿用六项 BF16 优化的 HIP 模块加载方式，未使用打包的共享库。每个长度先做 3 步预热，每卡抽查 QKV、FC1 和 FC2 的前两次输出，与 F.linear 逐位一致。正式请求各 50 步，三项 GEMM 每项每卡命中 2500 次，FC2 行步长为 14336。OutProj 保留原有门槛。
- 1344×768、固定种子的 5、10、15 秒请求客户端分别耗时 94.53、270.19、537.54 秒，原始 MP4 分别与实验版 QKV 和六项优化的对应输出逐字节一致。此轮服务使用 #440 的 233fb0e 加缓存修复与六项优化，非当前发布分支的整包部署。每种时长各测一次，未验证八卡同时冷编译及并发请求。

## 2026-12-25 MiniMax M3.1 Flash 迁移到 SGLang 1.0.0

从发布分支 `753757f` 对照项目分支 `6a8106e`，保留已有的 1.0.0 HIP Verify、
CP 和 HTTP Worker 实现。新增功能和回退条件见[配置说明](configuration.md#minimax-m31-flash-请求策略与校验错误)。

- 服务入口沿用一次性注册和 `hcu_sglang.http_worker:app`，显式指定的 ASGI 应用优先。
  恢复 DeepEP 专用注册及图捕获，按 SGLang 的架构查询接口只在目标 HIP W4A8
  模型的 DSpark DP 解析期间允许 DeepEP。保留原有后端和其他模型校验。
- 目标分发器接收 INT8，每个专家按 256 行对齐。专用 HIPC 权重保持原始宽度和
  检查点缩放，分别进入 normal 和 low-latency 核心。通用 W4A8 配置不会覆盖它。
- 静态 DSpark 保留 7 个草稿、8 个验证位置。无捕图批次时跳过专用预热。
  HiSparse 的 FP8 索引按 32 个位置分组，未对齐尾部按有效目标页回写，填充行不参与。
  移入 Mooncake 按头换页和可选验证宽度。E54 保持 HiSparse 关闭。
- 组合验证使用 adapter `b8c6e680`、SGLang 1.0.0、Torch 2.13.0 和 DTK 26.10。
  在无设备容器中模拟 gfx938 设备信息，使用 E54 启动参数解析 Prefill 和 Decode，
  分别应用 58 和 52 个 Hook。M3.1 专项 137 项通过、2 项需设备。DeepEP W4A8
  的 18 个 CPU 用例通过。Triton 解释器验证了 FP8 验证组的跨页、对齐与填充场景。
  此阶段尚待实际双机图回放、精度和吞吐验证。未迁入外部编译产物或 MoRI 功能。

### 2026-12-26 独立入口的量化字段

首次真机启动中，Prefill 的 7 个 FP8 打包测试通过。Decode 构建专家层时，
独立入口未注册 `SGLANG_W4A8_TPMOE_BACKEND`，导致 SlimQuant 无法读取已设置的
`lightop`。独立入口在注册量化处理前补齐缺失字段，保留宿主已有的字段和环境取值。
此路径不触发通用入口的 HCU 默认值替换。新增专项入口测试，双机重启后再核实权重加载。

### 2026-12-26 Decode 自动选择通信模式

复测中已读到 `lightop` 并完成权重加载。Decode 捕图的共享专家分支遇到组合阶段
回调注册错误。E54 选择 `auto`，执行时解析为低延迟模式。按迁移来源检查当前实际
分发器和接收回调状态，普通模式和未开启接收回调时仍然拒绝注册。新增覆盖注册、
调用、移除和拒绝路径的用例。此调整只涉及 plugin，保留镜像内原始 DeepEP 库。

### 2026-12-26 CP Prefill 草稿词表收集

Decode 的 8 个批次捕图成功，服务启动并完成参数对照。Prefill 加载权重后，
DSpark 分片词表收集默认探测 NVLink，在 HIP 上访问了未定义的 `pynvml`。
MiniMax M3.1 HIP W4A8 的 DeepEP CP Prefill 解析时指定使用原生通信组收集词表，
保留分片、精度和显式配置。覆盖非目标模型、Decode、单 CP 及非 HIP 回退。

### 2026-12-26 使用 SGLang 1.0.0 的草稿 TP 上下文

两个角色参数已对齐 E54，Prefill 实际选择 `NcclVocabGather`，Router 发现两个健康节点。
首个短请求在 Decode 提交隐藏状态时触发 TP 组重复切换。1.0.0 的
`DSparkWorkerV2._forward_decode` 已在 `_draft_context()` 中调用 `commit_hidden`，
删除旧版本的二次包装和构造函数 Hook。入口回归检查和宿主源码契约分别验证这一边界。

### 2026-12-26 MiniMax M3.1 Flash 的 PD 环境默认值

在两台 8 卡 BW1101 96 GiB 上验证 TP8 EP8、CP8 Prefill 与 DP8 Decode 的
W4A8、Mooncake、DeepEP、FP8 KV、DSpark 7+1 配置。E54 负载为 110000 输入、
96% 热前缀、750 输出、280 RPM、1200 秒。保留模型路由权重的 FP32 精度后，
HumanEval 为 157/164，AIME26 为 56/60，MATH-500 为 489/500。5600 次压测全部成功，
含排空吞吐为 3451.99 token/s，TTFT P50 为 2361.57 ms，单请求 TPS P50 为 64.38。
以上数据来自显式设置。随后用 plugin `640029c` 配合 adapter `1aeed5bc`，
移除 Prefill 的 42 项和 Decode 的 46 项显式设置。两端各 8 个调度进程均继承对应值。
HumanEval、AIME26、MATH-500 的 724 个样本逐条判分与显式设置一致。
默认配置下三轮分别为 3417.65、3414.63、3454.26 token/s。16800 次请求全部成功，
总输出除以三轮含排空耗时为 3428.75 token/s，E54 为 3423.39 token/s。
前两轮分别低 0.17% 和 0.26%，排空耗时受低接受长度的尾部请求影响。
合并全部请求后 TTFT P50 为 2412.80 ms，单请求 TPS P50 为 64.77。

配套 adapter 的 `hcu_adapter.infra.minimax_m31_launch` 在启动进程核对模型目录名、
配置和并行参数，并在导入 torch 前设置平台默认值。专用 `hcu_minimax_m31` 入口在选择
Hook 前读取该模块的 `active_role`，通过 `serve_defaults` 设置模型、量化与各角色选项。
未加载匹配的 adapter、使用通用入口、非 PD、非目标模型或 `HCU_MODEL_ENV=0` 时跳过。
工作进程继承启动环境。环境中显式设置的值优先。需要使用原 BF16 路由时设置
`SGLANG_OPT_USE_BF16_ROUTER_GEMM=1`。显式选择固定归约也保留 BF16 路由，
但同时显式设置路由精度时以精度选项为准。部署脚本继续负责设备、地址、网卡与路径。

运行 `python -m unittest discover -s tests -p test_minimax_m31_serve_defaults.py -v`
检查角色隔离、显式覆盖与插件入口顺序。未验证其他量化、不同路由权重或并行规模。

## 2026-12-28 MiniMax-H3 单机八卡 IPC 通信与投影直写

### 启用条件

基于 `release/sglang_v1.0.0` 的 `936347b`。在 DTK 环境执行 `bash packaging/build.sh`，将 IPC 入口编入 `h3_bf16_ops.so`。在全部进程启动前设置 `H3_IPC_COMM=1`，保留 `H3_BF16_OPS=1`。默认关闭。设为 `0` 恢复框架通信，QKV、FC1、FC2 和 OutProj 的独立开关继续生效。

仅覆盖单机 8 张 gfx936、设备号等于全局 rank、TP2 相邻卡、Ulysses4 奇偶分组、Ring1 和支持原生对端原子操作的设备。主干为未量化 BF16，使用 FA、28 个本地头、头维度 128、六份已准备好的 AdaLN 参数，每卡行数 M 沿用 BF16 算子的范围 1 至 100000，实际还受显存、布局与后端支持范围限制。IPC 无需 M 为 16 的倍数，GEMM 仍按自身条件独立分派。图捕获、编译、稀疏注意力、保留 Cache-DiT 输入残差及不支持的投影或布局继续走原路径。

### 每个主干块的四次数据交换

1. 在 Q/K 归一化、RoPE 和 QKV 打包时按每组 7 个头选择目标卡。按源卡组内编号写入对端的 `[4M, 7, 384]` 分段，FA 按最后一维拆成 Q、K、V 视图。
2. FA 输出按目标行和源卡头组写入对端 `[M, 3584]`，回传时完成合头。
3. OutProj 将 TP 部分和直接写入本卡 `[M, 5376]`。后续门控与 AdaLN 融合核读取邻卡部分和，按 FP32 相加后舍入为 BF16，保留门控乘法和残差加法之间的舍入。
4. FC2 从原地 SwiGLU 产生的行步长 14336 视图或连续输入读取，向另一块 `[M, 5376]` 写入部分和。门控核完成邻卡求和与残差更新。QKV 和 FC1 保留原有 Linear Hook。两个行并行投影通过 `out=` 指定目标，提供方未命中时用 `partial_into` 写同一视图，每次投影只发布一次就绪通知。

### 生命周期与回退

`minimax_h3.py` 为去噪循环创建请求作用域，`minimax_h3_modulation.py` 在主干块入口调用 `minimax_h3_ipc.py`。八卡通过 CPU 进程组核对开关与拓扑。每次执行主干时在第一层检查全栈，包括层顺序、投影、归一化、共享的输入布局和逐层 AdaLN 表。用一次 CPU all-reduce 比较层数、行数和可用性，后续层只在本地按顺序取用已检查的参数。若任意卡的任意一层不符合条件，该次前向全组沿用框架路径，下一次前向重新评估。每步完整执行一次 50 层主干时，50 步的分派检查由 2500 次降至 50 次。该计数不含请求初始化、扩容和释放。执行中层顺序、原地隐藏状态或流改变会直接报错。首次命中时分别确认分配和映射是否全组成功，失败时统一回退。块内一旦发出 IPC 操作，单卡不得自行切换路径。

按首次命中的行数分配每卡 50176 × M 字节数据区和 2 KiB 细粒度信号区。9456、18384 和 27312 行分别占 452.48、879.70 和 1306.92 MiB 数据区。同一请求后续前向行数缩短时复用前缀，超出容量时在前向边界全组同步、解除旧映射并按新行数重新分配。结束时先同步，所有卡关闭对端映射后再释放本卡资源。此容量未扣除被替代的中转区。

SP 和 TP 各维护独立轮次号。生产者先在同流记录 `hipEventReleaseToSystem` 事件，再以系统作用域的 release store 更新各对端中自己独占的 64 位槽。GPU 通过 acquire load 轮询本卡各槽，所有对端轮次达到当前值后才能消费。普通显存仅靠 Flag 曾读到旧数据，不能省略发布前的事件。同组两块数据区交替使用，下一次通知同时确认上一块已消费。要求同组单流同序执行。按设备报告的固定频率将 60 秒换算为 `wall_clock64()` 刻度。无法获取频率时在分配前拒绝启用。轮询超时触发设备 trap，需要停止该组进程并恢复服务。

### 验证范围

在 BW1000、DTK 26.10、PyTorch HIP 2.13、SGLang 1.0.0 和 adapter-das `7368595` 上验证。容器镜像 ID 为 `sha256:a0a23061e3219205fe8dfd10f3bdafb701bebf59296ebd6f541f55ea1b3939e6`。本次从提交候选的源文件独立编译，`h3_bf16_ops.so` 的 SHA-256 为 `5955007a58660929c387184cbbaf1def9d4037cfb05a41b8416b589c165c89d1`。IPC、GEMM、BF16、OutProj 与暂存区生命周期共 27 项专项测试通过。

初次八卡回放使用核心周期计时，在第二轮 SP 同步出现设备异常。队列转储中六个进程停在 SP 第 2 轮，另外两个进程停在 TP 第 1 轮，未确定最初延迟来源。改用固定频率计时并保留超时退出，避免核心频率变化影响等待上限。测试设备报告 25000 kHz。

在初版 `75587f2` 上使用第 0 层真实权重、合成输入和八卡进程组，按 9456 → 27312 → 9456 行各回放 12 次。刻意让 rank 0 和 5 在第 2 轮 SP 通知前各迟到 8 秒。与同一 GEMM 配置下的框架通信逐位对照，36 次差异均为零，每卡 FC2 向 IPC 视图直写 36 次，SP、TP 各 72 轮。另让 rank 3 单独保留残差，三次均触发全组回退。

动态行数版在同一请求中切换 9440 → 9456 → 9457 → 18384 → 27312 → 27328 → 9456 行。用真实第 0 层权重和合成输入构造多层回放，18384 行复用该层权重连续执行 50 层。逐组与同配置框架通信比较，输出逐位一致。每卡共命中 IPC 66 次，跨步长 FC2 直写命中 64 次。9457 行的两层使用通用投影，IPC 正常执行。在 3 层回放中，仅 rank 3 的末层保留残差时，第一层前就达成全组回退，恢复后下一次前向重新命中 IPC。

L0 和导览检查通过。相同容器隐藏 GPU，目标分支运行 1021 项，跳过 92 项。本分支运行 1033 项，跳过 93 项。两边均有 5 项失败和 3 项错误，涉及 HY4、TeaCache 导入、FP8 注册与来源校验，失败和错误用例名一致。

固定 9456 行、相同已分配缓冲区和预热后的 GEMM，交替运行原逐层分派与整栈分派。复用第 0 层权重回放 50 层，结果逐位一致。分别记录主机提交返回和同步等待 GPU 完成的时间，各轮取八卡最大值再求中位数。单次回放排除前 2 轮，采样 7 轮，提交时间从 93.283 降至 53.283 ms，完成时间从 1709.276 增至 1714.511 ms。连续三次回放排除首轮，采样 5 轮，折算每次提交从 89.798 降至 55.388 ms，完成时间从 1708.544 增至 1709.989 ms。CPU 提交更快，未观察到主干完成时间降低。

### 前期性能与整片对照

以下为同一环境中的历史实测。真实第 0 层 TP 权重配合合成输入，每轮取八卡最大 GPU 事件时间，再取中位数。IPC 初版与框架共用六项 BF16 算子和已有 OutProj。非默认流连续调用同一块五次，预热 2 轮测 7 轮，9456 行由 179.9674 降至 174.8924 ms，27312 行由 1021.3125 降至 1006.9025 ms。计时包含输入复制和块级检查，排除首次分配映射和结束释放。

整片使用原版 FA、Diffusers BF16 Transformer、1344×768、24 FPS、50 步。每个时长保持请求与种子一致，预热后各测一次。RCCL 为六项 BF16 算子和 OutProj 的实验版，IPC 为 `54e79f8`，组合版 `6591c2f` 在 #442 的 `50c051d` 上加入 IPC 和 FC2 直写。仅测试副本增加逐卡计数。缓存探测修复由 #442 单独维护。

| 请求 | RCCL 服务端 | IPC 服务端 | IPC 加 GEMM 服务端 | 组合版去噪 | 组合版端到端 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 秒 | 95.4336 s | 92.3610 s | 91.6052 s | 87.8103 s | 91.6948 s |
| 15 秒 | 539.9410 s | 531.9334 s | 528.4199 s | 517.8870 s | 528.6973 s |

每份请求的两种 IPC 配置都在每卡命中 2500 个主干块，SP、TP 各 5000 轮。组合版每卡 QKV、FC1、跨步长 FC2 各 2500 次，15 秒 OutProj 命中 2500 次。各时长三份 MP4 逐字节一致，解码的 124 帧和 362 帧以及 PCM 样本差异均为零。阶段日志使用主机计时，15 秒 RCCL 至 IPC 的阶段外时间由 7.8177 s 降至 0.1892 s，不能将总差值归为通信内核耗时。未在移除 #442 的提交候选上复测整片，也未验证并发、单卡崩溃和超时恢复。

## 2026-12-28 MiniMax-H3 视频 VAE 的缩放残差

在 SGLang 1.0.0 的视频 VAE ViT 解码块中，原 Triton 算子通过 `mul.rn.f32` 和 `=f,f,f` 控制乘法舍入。gfx936 上编译失败，错误为 `couldn't allocate output register for constraint 'f'`。插件在 `base_module.try_fused_scaled_residual_add_exact` 接入 `minimax_h3_vae_residual.py`。通过 HCU 的 `v_mul_f32` 和向量寄存器约束 `=v,v,v` 单独执行 FP32 乘法，随后加上残差。实测汇编为 `v_mul_f32`、`v_pk_add_f32`。Triton 在首次调用时编译。

仅用于 gfx936、同卡连续张量、推理模式、FP16 或 BF16 激活及 FP32 缩放和残差。缩放向量长度等于激活最后一维，输出独立存储。图捕获、编译模式或布局不符时交由 VAE 的 PyTorch 表达式处理。非 HIP 或 CPU 输入沿用原函数。通过 `python -m unittest discover -s tests -p test_minimax_h3_vae_ownership.py -v` 检查回退和逐位一致性。

### 单卡验证

DTK 26.10、PyTorch HIP 2.13、BW1000、adapter-das `7368595`，在原实验版插件副本中替换三个 H3 Python 文件。T2VA 使用 FL2VA 配置和 BF16 Diffusers transformer，输入为 5 秒橘猫，1344×768、24 FPS、seed 42、2 步。启用 `--layerwise-offload-components text_encoder dit --dit-layerwise-resident-layers 16 --dit-layerwise-residency-lifetime permanent --dit-offload-prefetch-size 4 --layerwise-prefetch-size text_encoder=1 --layerwise-resident-layers text_encoder=0 --pin-cpu-memory true`。视频和音频 VAE 常驻。

- 16 个 DiT 主干块、2 个 token_refiner 块常驻。主干预取 4 层，文本预取 1 层。单卡完整文本编码器和两份 VAE 张量分别占 48.09、5.20 和 0.56 GiB。启动后显存分配 32.87 GiB。去噪阶段全进程分配峰值 40.72 GiB，保留峰值 46.65 GiB。
- 视频解码实际输入 `[1,1797,2048]`，FP16 激活，FP32 残差与缩放。14,112 次均命中，首个真实输出与 PyTorch 逐位相同。对照为同一请求在 28 个主干块常驻、预取 1 层、未锁页并使用 PyTorch 残差的版本。MP4 的 SHA-256 均为 `bb65e6a584b71793e8f6021970ba5840a3bdd7c1a957bc2abdcd168aa8b5d77a`，包含 124 帧和 AAC 音轨。
- 另测 FP16、BF16 各四个形状，逐位一致。VAE 与插件注册共 16 项专项测试通过。首轮测试脚本的计数器变量冲突已修复，测量时加入阶段同步和首个真实输入对照。未验证其他卡型及长视频。

## 2026-12-28 MiniMax-H3 单卡 Q/K RMSNorm 与 RoPE

基于插件 `936347b` 和 adapter-das `7368595`，沿用 #435 的预编译库和 `H3_BF16_OPS`。在 gfx936 的 BF16 主干中，TP1、Ulysses1、Ring1、FA 路径通过 `MiniMaxH3Attention._attend` 分派。按 `[T,3,56,128]` 的 QKV 视图检查张量形状、行跨度、地址、缓存与索引。16 个线程处理一个头，复用原 `norm_rope` 的归约顺序及 BF16 舍入，原位更新 Q/K。前 96 维采用 NeoX 旋转，尾部 32 维保留归一化结果，V 保持原位。后续使用 SGLang 注意力核心和原始序列边界。

通过 `bash packaging/build_h3_bf16_ops.sh` 构建。旧库缺少新符号、关闭 BF16 优化、布局不符、捕获和量化路径沿用原分派。单卡入口允许上游 JIT 探测失败。原 4 头实验开关继续优先。运行 `python -m unittest discover -s tests -p 'test_minimax_h3_bf16_ops.py' -v` 检查视图、缺符号回退和当 JIT 不可用时的分派。

在 DTK 26.10、HIP PyTorch 2.13、SGLang 1.0.0 上验证。镜像 SHA-256 为 `a0a23061e3219205fe8dfd10f3bdafb701bebf59296ebd6f541f55ea1b3939e6`。对照库是原服务实际加载的 `qknorm_rope_128_96` JIT，SHA-256 为 `78e35632d9c768f778046a291b8be52f637bd06c84b5b805ff7a6ceda466f52b`。首版 HIP 库 SHA-256 为 `59aec1a84d1c13e6531feb5d181c94930dc245b847c3c6d1aecff5349ed154a4`。使用第 0 层真实归一化权重、随机 BF16 输入、随机 int64 位置，1、17、257 和 37824 行均与对照库逐位相同。每次恢复输入，交替预热 5 轮，再取 30 轮 GPU 事件中位数，37824 行由 7.729 ms 降至 2.019 ms。

单卡 5 秒、124 帧、50 步服务请求中，上游 JIT 编译失败后，首个主干块实际调用 HIP 路径。该输入的 Q、K、V 逐位差异均为零。另在干净的插件代码副本上运行 BF16 算子、Q/K 派发和注册测试，共 22 项通过。逐位对照以受测输入和缓存的融合 JIT 为准，尚未验证 15 秒单卡输入和其他设备。

## 2026-12-28 MiniMax-H3 单卡 BF16 GEMM 与 SwiGLU

在上述单卡测试中，GPU trace 涵盖 82 次主干注意力和 331 次矩阵乘。按各流事件时长之和，FA 占 55.58%，FC1 占 12.94%，QKV 占 9.59%，FC2 占 7.88%，H2D 占 7.28%，OutProj 占 3.15%，SwiGLU 占 1.47%。搬运与计算重叠。该窗口包含排队中的 GPU 任务，各事件时长比例不能直接换算成端到端加速。

在 `minimax_h3_gemm.hip` 中复用 #440 的算子模板，按权重形状选择 TP1 的投影特化。单卡 GEMM 支持 1024 至 65536 行且为 16 的倍数。保留原有精度、对齐、设备和图捕获检查。FC2 支持连续输入和原地 SwiGLU 的跨行视图。OutProj 复用原投影开关。`h3_bf16_ops.hip` 的 SwiGLU 增加 28672 列入口，返回前 14336 列的视图，行跨度仍为 28672。旧库缺少符号时由框架处理。

首层真实权重、随机 BF16 输入，M 为 37824。原始与特化交错计时，GEMM 预热 4 次后取 18 次 GPU 事件中位数，SwiGLU 预热 5 次后取 30 次。各项输出逐位一致，SwiGLU 后半行保持原值。

| 算子 | 权重 N × K | 输入行跨度 | 原实现 ms | 特化 ms |
| --- | ---: | ---: | ---: | ---: |
| FC1 | 28672 × 5376 | 5376 | 35.303 | 34.042 |
| QKV | 21504 × 5376 | 5376 | 26.374 | 25.550 |
| FC2 | 5376 × 14336 | 28672 | 21.392 | 20.602 |
| OutProj | 5376 × 7168 | 7168 | 8.831 | 8.428 |
| SwiGLU | 无 | 28672 | 4.021 | 2.605 |

使用 DTK 26.10 构建 `h3_bf16_ops.so`，SHA-256 为 `10d9e34e1095a6c3ced2c864e505aa6d73cfe61581f710d6c4d7c9895610fe75`。GEMM 首次派发时编译的 HSACO 为 `7deb8f5c1e397ed9ef56ccba26e5d12e1be3e78ff8216121ba324525108f0677`。运行 BF16 算子、Q/K、GEMM、OutProj 和插件注册测试，共 32 项通过。额外验证 1040 行及非默认流的单卡投影路径。未验证其他型号、15 秒输入及并发。

单卡服务使用上述组合，另加载单卡 VAE 残差实现。5 秒橘猫请求采用 1344×768、124 帧、50 步、seed 42、DiT 常驻 16 层、预取 4 层和锁页内存。四个投影、SwiGLU 和 Q/K 各命中 2500 次。服务端 659.988 秒，去噪 634.328 秒，服务端报告峰值 46090 MB。与相同请求的首轮单次结果相比，服务端耗时下降 3.78%，去噪下降 3.06%。组合版与仅启用单卡 Q/K 新路径的采样轮输出 MP4 逐字节相同，SHA-256 为 `6274ceb1041e287e9b47f685bb981ae21e92ef1489e23ee652e12687c1051f85`。相较首轮缓存 JIT 版本，解码后的音频逐样本相同，视频 PSNR 为 45.87 dB。未确认画面差异的来源。

### 发布分支集成验证

在 `release/sglang_v1.0.0` 的 `3164771` 上保留 #442 的编译缓存与 #445 的目标缓冲区接口。单卡 OutProj 将可选输出缓冲区传给 GEMM。执行 `bash packaging/build_h3_bf16_ops.sh`，库 SHA-256 为 `10c7aad034e0bf2f95405e8e76517173c34963167cc127063a7dcc44da496118`。在同一设备用上述原 JIT 动态库复核 1、17、257、37824 行，Q、K、V 的位差异均为零。单卡环境运行插件注册、BF16、GEMM、OutProj、Q/K、视频 VAE 和 IPC 专项测试，共 49 项。上述 50 步计时来自合并发布分支改动前的实验版，未在集成版本重跑 50 步和多卡推理。
## 2026-12-28 GLM-5.3-Flash 整数量化的 DeepGEMM 默认路径

仅修改 `hcu_sglang/serve_defaults.py`、`tests/test_glm53_serve_defaults.py` 和本记录。Flash INT8 与 W4A8 启动时不再注入 `SGLANG_INT8_DEEPGEMM_ASM=1`，保留用户显式值。权重打包和 DeepEP 分发沿用同一默认关闭的开关。

支持 pair32 的 HCU 上，INT8 DeepEP 的 normal 沿用 contiguous，low_latency 默认使用 masked pair32（MODE=1001）。auto 仅在 contiguous 也返回七维 pair32 时按 #409 共享权重，三维布局仍分开保存。显式启用 ASM 仍会选择原 masked ASM 路径。

本地复现两种量化的旧默认值后，修复后的回归用例、12 项权重分发测试和 72 组启动参数检查通过。参数检查覆盖 IFB、预填充、解码和独立编码器，交叉三种 DeepEP 模式及未设置、显式关闭、显式开启。全量单测受依赖缺失、平台差异和基线哈希不一致影响，未通过。未实测 HCU 内核、dense MODE=1002 网格写入、实际显存、图重放、性能或端到端精度。

## 2026-12-28 迁移 Qwen3-MoE compressed-tensors 路由 gate 量化修复

将 0.5.18 的 [sglang-das #492](https://github.com/HYGON-AI/sglang-das/pull/492) 迁移至 SGLang 1.0.0 插件。上游 `Qwen3MoeSparseMoeBlock.__init__` 仅对 `modelslim` 传递 `quant_config` 给路由 `self.gate`，导致 `Qwen3-Coder-480B-A35B-Instruct` 等 `compressed-tensors` FP8 权重的 `gate` 层丢弃 `weight_scale` 直接硬转 BF16，引发路由错乱与输出乱码。

- 修改 `hcu_sglang/models/qwen/qwen3_moe.py`：在 HCU 上为 `sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.__init__` 注册 `AROUND` Hook；当 `quant_config.get_name() == "compressed_tensors"` 时以该 `quant_config` 重建 `self.gate = ReplicatedLinear(..., quant_config=quant_config, prefix=add_prefix("gate", prefix))`（若检查点忽略 `gate` 层，由 `CompressedTensorsConfig` 自动回退非量化线性层）。不影响 `modelslim`、在线 `fp8`、`bf16` 及非 HCU 路径。
- 新增 `tests/test_qwen3_moe_gate_quant.py`（3 项单测），通过本地 `python ci/l0_gate.py` 与 `python -m unittest tests/test_qwen3_moe_gate_quant.py -v`。当前无可用卡，未在 HCU 上进行 `Qwen3-Coder-480B-A35B-Instruct` 实卡整模推理验证。

## 2026-12-24 跨 DP Decode Graph 准入与 DeepEP 状态

SGLang 1.0.0 已提供 `DPShutdownVote`，旧的 prefill 同步入口在该版本跳过注册。插件在 `__init__.py` 单独注册 `decode_graph_sync.py`，并更新 Hook 目标清单。范围限于共享 DeepEP 的跨 DP Decode、Full Prefill 准入和相关 Graph 通信状态。

1. 在调度器已有的两列投票中携带准入结果及通信签名，检查完整的活跃 rank 行。目标模型和 draft extend 共用 decode 票，draft 还需通过 draft 票。保留停机、排空、空批次和 PREBUILT 处理。按各阶段实际请求池的捕获档位、输入宽度和后端 key 检查，允许本地档位不同且通信兼容的图。需要全量 MLP gather 时按全局最大请求数选择档位，捕获能力表不一致时保守回退。
2. `forward_batch.py` 已复制两张票，并在 idle 返回前调用 `init_mlp_sync_metadata`。在该方法完成后关联本轮决策，保留主模型与草稿模型各自的 token 计数。解析后端时给实际 runner 绑定一次准入检查，保留宿主原有判据。仅对运行时才能确定的 seed、采样和图变体等条件，在首次规划前用已有 TP 组对应的 CPU 组补充投票。同批次重复查询复用结果。多步 EAGLE 检查实际重放的所有步骤，单图多步只检查聚合图。
3. `deepep_graph.py` 在正式图体采集实际 dispatch、combine 和清理顺序，按后端及完整 `ShapeKey` 记录模式、布局、通信签名和缓冲区身份。预规划期间不改变已接管的图的通信状态。重捕、清空和无通信图分别处理。`layers/moe/deepep_current.py` 将预分配与调度分开，按目标容量、隐藏维度、专家数、有效 top-k 和量化分组核验低延迟布局。模式和布局同时变化时只清理一次，图内已执行的清理不重复提交。
4. 盲审修复在调度器汇总后、各 rank 取本地计数前检查完整的 `global_num_tokens`。Full Prefill 开启 `SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER` 且有零 token 的 rank 时，整组本轮走 eager，避免单侧清理缓冲区。沿用已有汇总，无额外通信。
5. 独立 Prefill 跳过 Decode 草稿阶段。Decode 将没有 `capture_bs` 的 `EagerRunner` 和宿主未创建 runner 的 draft extend 记为带阶段名和宽度的 eager 签名。全组一致时保留其余阶段的 Graph 资格。单侧缺图、空捕获表或缺少目标 key 仍会否决对应投票。

本次在 `tests/runtime/decode_graph_sync_cpu.py` 新增 4 项回归，修复前出现 2 项断言失败和 2 项属性错误。修复后用 1.0.0 参考源码的调度、准入及图后端方法模拟设备和通信，宿主和插件批次元数据路径各通过 34 项专项检查。另用宿主方法核对了 Full Prefill 的两侧否决、DSpark 无图草稿和 EAGLE 仅关闭 draft extend 的两种来源（显式禁用、后端不支持）。两侧请求数为 2 和 5 时统一走 eager，2 和 3 且通信兼容时允许重放。通信序列由测试模拟，第二轮只检查到首次 draft dispatch 前。

本地 L0、CI Ruff 规则及差异空白检查通过。盲审前的全仓 unittest 共 794 项，跳过 129 项、错误 32 项、失败 4 项。与干净基线的异常项一致，涉及缺失的宿主和算子依赖，以及既有来源与语法树指纹差异。未改动这些无关契约。尚未验证完整插件加载、八卡 DCP 实际通信、Breakable 回调、换输入重放、端到端精度及性能。

## 2026-12-28 GLM-5.3 W4A8 的 HCU Ragged MQA 显存回退

在 SGLang 1.0.0 的 EAGLE 草稿模型预填充过程中，DSA Indexer 申请约 1.3 GiB 的 logits 时曾触发八卡 OOM。本次改动位于 `hcu_sglang/layers/attention/current_dsa/indexer.py`，保持启动参数和量化方式不变。

- 在 HCU 上首次测量时，设备容量不超过 64 GiB 或可用显存低于 8 GiB 时，将单块 FP32 logits 的逻辑预算限制为 512 MiB，同时保留更小的预算。显式预算路径也会检查显存。实际分配还包括算子的对齐开销和工作区。
- 整块和分块计算共用同一 HCU 调用。发生 `torch.OutOfMemoryError` 后，退出异常处理、清理空闲缓存，按本次失败矩阵的逻辑大小和现有预算中较小者减半，按设备记住新的上限。从失败行重排剩余查询，保留各请求组的 K 范围和全局写回位置。每块写回后释放 logits。Graph 捕获期间、单行仍失败或出现其他类型异常时直接抛出。
- 本次只调整 `_get_topk_ragged` 及其预算路径。未改动 CP、Paged MQA、LightOp 内核或 `serve_defaults.py`。取消验证进程的插件覆盖路径并重启即可恢复安装版本。

验证基线为 `4a4a984e`。容器内安装的 HCU 插件版本为 `1.0.0+hcu.2612251939.g7e5016.sglang1.0.0`，其 Indexer 与本地修改前的 SHA-256 均为 `cfd21e2fa85419be7eff8482a0c2ef26c2d3b53a679f6d7c5cbaa352519fd8e2`。在 gfx936 上使用 LightOp 0.6.0（`6db7fc`）的真实 BF16 MQA，固定 32 个头、头维度 128，注入首次分配异常。用 PyTorch TopK 比较恢复结果与整块输出。Q=2112、K=65536 时，首次 2048 行回退到 1024 行，logits 及 Top 2048 完全一致。Q=64、K=4096 时，最大绝对误差为 1.53e-5，所有行的索引集合一致，3 行的排序有差别。该检查未覆盖真实内存碎片和融合 TopK 的全部输入。

本地执行 `python -m unittest discover -s tests -p 'test_mqa*.py'`，22 项通过，含 13 项新的预算与回退测试。

## 2026-12-28 DeepSeek-V4.1 单机 DP8 与 CP8 的 MegaMoE 视觉输入

单机 IFB 使用 MegaMoE 时，V4.1 会跳过视觉编码器。将主分支 #414 的 DP8 开关移植到 1.0.0，并为 CP8 的交错切分新增独立开关。两者均默认关闭，仅适用于 HCU 上 PP1、TP8、EP8 和 DeepGEMM MegaMoE 的组合。

- Attention DP8、CP1 使用 `SGLANG_HCU_DSV41_DP8_MEGAMOE_VISION=1`。
- Attention DP1、CP8 使用 `SGLANG_HCU_DSV41_CP8_MEGAMOE_VISION=1`，同时指定 `--enable-prefill-cp --cp-strategy interleave`。

`hcu_sglang/environ.py` 注册开关。`current_v4/execution/core.py` 在单机拓扑检查时按配置加载视觉塔，仍在 CP 切分前生成图像嵌入。主模型首次加载权重时检查视觉编码器、投影、图像参数和视觉路由偏置。缺失时启动失败。保留原有分离部署、其他通信后端和草稿模型加载逻辑。

单机 8 × 144 GiB HCU 使用 DeepSeek-V4.1-Flash-1214 Channel FP8 W8A8，在 SGLang 1.0.0 镜像内仅替换上述两个运行时文件。DP8 使用 DSpark 5，CP8 使用 32K 分块和每卡 4096 token 的 MegaMoE 容量。关闭对应开关并重启即可恢复原来的视觉支持范围。

在 20261227-2203 镜像的 DeepGEMM 2.1.0（`g0bf1ba`）中，每卡容量设为 4096 时，短输入可能出现重复输出。未改动插件的纯文本服务也能复现。独立八卡 FP8 MegaMoE 对照中，每卡 1、3、8、32 个 token 的输出与 BF16 参考的余弦相似度约 0.28～0.32。CP8 启动时设置 `DG_MEGA_CFG_ACTUAL=0`，按容量选择内核。抽测 25 种形状（每卡 1～4096 个 token），余弦相似度均高于 0.9988，相同输入跨卡和重复执行的结果一致。插件不强制设置此变量。

EvalScope 1.16.0 通过 OpenAI 兼容接口流式评测。每套跑一轮，使用 `seed=42`、`reasoning_effort=max`、`temperature=1.0`、`top_p=0.95` 和 `repetition_penalty=1.05`。服务保留模型原生上下文 1,048,576。

| EvalScope | Max tokens | Decode · DP8EP8 | Prefill · CP8EP8 |
|---|---:|---:|---:|
| HumanEval | 32,768 | 163/164 (99.39%) | 163/164 (99.39%) |
| GPQA Diamond | 65,536 | 186/198 (93.94%) | 186/198 (93.94%) |
| RealWorldQA | 49,152 | 643/765 (84.05%) | 640/765 (83.66%) |
| MathVista testmini | 98,304 | 856/1,000 (85.60%) | 853/1,000 (85.30%) |

逐条核对 4,254 条预测、判分与汇总报告，无缺题、重复或请求错误。DP8 在 HumanEval、GPQA Diamond、RealWorldQA 各有一题达到输出上限，CP8 在 GPQA Diamond 有一题达到上限。四题均未输出最终答案，按错误保留，单题复查不替换原分。

两种配置均通过图文并发检查。CP8 的 32,768、32,769 和 65,543 token 检索请求均正确返回指定内容。`tests/runtime/test_dsv41_megamoe_vision.py` 覆盖开关、拓扑、权重检查和原有分支。`test_dsv41_mm_padding.py` 使用两组特征生成不同的图像占位值。本地 L0 和导览检查通过，镜像内视觉开关、图像占位和 CP 尾部布局共 13 项测试全部通过。 既有编码器和分离部署 CPU 测试依赖的宿主源码指纹不匹配，未执行。合入后新镜像、多机分离部署及其他量化配置尚待验证。

## 2026-12-28 MiniMax-H3 BF16 GEMM 支持任意尾行

在 `release/sglang_v1.0.0` 的 `1774f01` 上，`minimax_h3_gemm.py` 取消 QKV、FC1、FC2 的 M 对齐检查。gfx936 上 TP1 支持 1024 至 65536 行，TP2 支持 1024 至 32768 行。保留原有 BF16、指针对齐、布局和图捕获检查。三个投影继续使用 `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_` 前缀的 `QKV_GEMM`、`FC1_GEMM`、`FC2_GEMM` 开关，关闭或不满足条件时交给框架。移除定制 OutProj 符号及其派发。TP1 OutProj 走框架，TP2 保留原有 hipBLASLt 入口和 M≥27200 条件。

`minimax_h3_gemm.hip` 按各线程负责的组内行号 r 计算有效输入组数 `(M + 15 - r) >> 4`，以输出缓冲区的 `M × N × 2` 字节范围保护写回。保留 256 × 256 × 32 分块和双缓冲流水线。TP1 在 M 非 16 倍数时，QKV 和 FC1 的分组调度参数为 7，FC2 为 3。其余情况沿用 5。FC2 支持连续输入和原地 SwiGLU 的双倍行跨度视图。

在 gfx936、HIP 7.2.26365、PyTorch 2.13.0 下运行 MiniMax-H3 和插件注册专项测试，共 68 项通过。另以首层权重和随机 BF16 激活在非默认流回放。每种布局测试 TP1 的 271 个 M 和 TP2 的 272 个 M，覆盖行数上下界及 M 对 256 的全部余数。2172 组结果与框架 linear 逐位一致，前后各 256 行保护区不变。GEMM HSACO 的 SHA-256 为 `9b27901c9b99c6dad94a19a34a50067d8e994cf9b76670d1eb0962c1f921566b`。

同卡交替测量 3 轮，每轮预热后取 12 个 HIP Event 样本。比较 36 个原来可派发的对齐形状，新旧定制内核的耗时降幅中位数为 TP1 0.33%、TP2 0.19%。新支持的 TP1 13656 行下，QKV、FC1、跨步长 FC2 分别比框架快 3.76%、4.13%、27.25%。小 M 和连续 FC2 可能变慢，TP1 的 4728 行连续 FC2 比框架慢 20.43%。本轮验证覆盖单卡分片算子，未测多卡集合通信、图重放或整视频性能。

## 2026-12-28 MiniMax-H3 默认启用 QKV 分块流水

### 启用与回退

在 `3164771` 的单机八卡 BF16 IPC 路径上开发，现已适配 #454 的 `50da43e`。在 DTK 环境运行 `bash packaging/build_h3_bf16_ops.sh` 重新编译 IPC 入口。GEMM 通过原有 aicc 和 TileLang HCU 缓存按源码摘要重建。在全部进程设置 `H3_BF16_OPS=1`、`H3_IPC_COMM=1`，保留主干 QKV GEMM。符合条件时，未设置 `H3_IPC_QKV_PIPELINE` 和设为 `1` 都会启用 Panel 4 分块流水。显式设为 `0` 恢复 Panel 5 整矩阵 IPC。IPC 总开关仍默认关闭。

`minimax_h3_ipc.py` 在主干入口检查所有层的权重、布局与投影标记。QKV 流水要求每卡 M 在 1024 至 32768 之间。沿用 #454 的按行掩码和输出范围保护，允许非 16 倍数的尾行。缺少原生打包入口、QKV 标记或 GEMM 符号时保留原路径。使用已有的一次 CPU 集合通信核对层数、M 和流水选择，若各卡选择不同，整栈在启动 IPC 前回退。已经发起通信后沿用原有超时和错误处理。

### GEMM 遍历和通信粒度

- `csrc/minimax_h3_gemm.hip` 保留原 Panel 5 入口，新增的 `minimax_h3_qkv_ready` 使用 Panel 4。每次投影只启动一次 GEMM。CTA 按每组四个行块遍历，每个 CTA 写回一个 256×256 输出块并执行设备内存栅栏和块内同步后，由一个线程递增本地行块计数。
- `minimax_h3_pipeline.py` 以 `N // 256` 计算每个行块需要完成的列块数。QKV 的 (N, K) 为 (10752, 5376)，每个行块等待 42 个 CTA。每个请求独立持有 8 KiB 本地计数区和两枚事件。每个进程按设备缓存一条普通优先级（`priority=0`）的 QKV 打包流，跨请求复用。主流清零后通知辅助流，返回前主流等待辅助流完成。
- `packaging/h3_ipc.h` 的辅助流消费核按 256 行依次轮询计数，完成 Q/K RMSNorm、RoPE 和 QKV 打包，直接写入目标卡。各行块独立就绪，无需等齐四个行块。尾块按实际有效行数处理。所有 QKV 写完后仍执行一次 SP 组握手，随后启动 FA。
- 已移除实验性 FC2 流水配置、分段同步和两个带通知的 FC2 内核。保留原 FC2 GEMM 开关、连续与行步长 14336 输入、IPC 部分和直写，每层 FC2 只发布一次 TP 就绪通知，再完成双卡求和与门控。FC1 和 OutProj 分派保持原样。

### 固定普通优先级流与队列校验

DTK 可以把多条普通逻辑流映射到同一硬件队列。只设置 `priority=0` 无法保证 QKV GEMM 与打包并行。流水初始化时调用 `duExtStreamCreateWithCUMask` 创建一条非阻塞流，按设备 CU 数构造全掩码。gfx936 上 80 个 CU 对应 `ffffffff ffffffff 0000ffff`，没有划走 GEMM 的 CU。用 `torch.cuda.ExternalStream` 包装 HIP 句柄，缓存期间保持所有权，包装失败或包装对象释放时调用 `hipStreamDestroy`。不枚举候选流，不修改全局队列映射。

每个请求首次满足流水条件时，在主流和打包流各记录一次事件以触发队列分配。检查辅助流优先级，调用 `duStreamGetHwQueue` 核对两条流的队列 ID。只允许已确认异队列的请求进入流水，不依赖绝对队列号。缺少 DTK 接口、查询失败或两流共用队列时记录告警，当前请求不重复尝试。各卡都不可用时走整矩阵 IPC，卡间结果不一致时沿用整栈回退。每层没有新增队列查询或设备同步。

### 性能依据与适用范围

在引入 #454 和固定流前，使用单机 8 张 gfx936、BF16、TP2、Ulysses4、Ring1、FA，在 1344×768、15 秒、M=27296 的实际模型上对照。逐层随机交错测试，排除第 0 步，后 6 步每层覆盖 6 种配置，统计 50 层、8 张卡上从 QKV GEMM 开始到 FA 输入就绪的 GPU 事件均值。原 IPC 用时 13.147 ms，Panel 4 逻辑流共享硬件队列时为 13.235 ms，使用不同队列时为 11.114 ms。同队列可能导致两个内核串行。更换 Panel 不能保证不同逻辑流使用不同硬件队列。

同一服务另做 50 步对照，橘猫提示词、seed 42、24 FPS。各组预热 2 步，正式运行一次，每卡 2500 层。4 份 362 帧 MP4 逐字节一致。

| 早期方案 | DiT | 服务端 |
| --- | ---: | ---: |
| Panel 5 整矩阵 IPC | 517.013 s | 527.168 s |
| Panel 4 流水，未记录队列 | 517.256 s | 527.427 s |
| Panel 5 流水，未记录队列 | 515.030 s | 525.224 s |
| Panel 4 流水，实验中选择不同队列 | 511.864 s | 522.088 s |

最后一组服务端少用 5.080 秒（0.96%）。正式实现仅复用固定辅助流，未引入实验中的动态选流。上表不能用于推断本次提交的 50 步收益。此前 5 秒 50 步对照中，原 IPC、只开 QKV、同时开 QKV 和 FC2 各两次，服务端均值分别为 91.399、90.949 和 91.675 秒，因此保留整矩阵 FC2。

### 基于 #454 的尾行与早期高优先级流验证（82a1de3）

将分块通知叠加在 #454 的 `50da43e` 上，保留 TP1 的尾行调度。TP2 整矩阵 GEMM 继续使用 Panel 5，带就绪通知的 QKV 使用 Panel 4。QKV、FC1 和 FC2 的 BF16 GEMM 不再要求 M 为 16 的倍数。OutProj 保留原有派发。

用临时包加载重新编译的 IPC 库，在 gfx936 上运行 MiniMax-H3 专项 65 项和扩散插件注册 12 项，均通过。服务并存时先前两次套件在 OutProj 用例出现显存不足和启动失败，测试进程关闭显存缓存后通过。检查 M=1025、9457、32767 的投影输出、就绪计数和写入保护区，另在 M=1025 用本卡四个目标缓冲区验证 QKV 打包、RMSNorm 和 RoPE，与框架 linear 加原打包算子逐位一致。

通过运行中服务的测试 Hook 加载上述 GEMM、IPC 和流水实现。连续两次发送 15 秒、2 步、M=27296 的同输入请求。各卡两次使用同一辅助流句柄，DTK 查询主流对应硬件队列 1，辅助流对应硬件队列 5。队列号取决于进程和运行时，代码未硬编码。每次每卡 QKV 流水、FC1、FC2 和 OutProj 均命中 100 次。两份原始 MP4 与历史同输入 2 步基线逐字节一致。未测固定流版本的 50 步性能、非对齐 M 八卡端到端及并发请求。

对上述固定流实现，以相同 BF16 权重、橘猫提示词、seed 42 和分辨率，在同一服务内通过测试 Hook 切换 `H3_IPC_QKV_PIPELINE`。各配置先预热 2 步。5 秒请求 M=9456，按关、开、开、关运行，每次 10 步。服务端均值从 21.668 秒变为 21.770 秒，DiT 从 18.008 秒变为 18.117 秒。4 份 MP4 逐字节一致。每卡每次运行 500 层，开启时流水命中 500 次。该形状下未观察到加速。

### 全 CU 掩码普通优先级流实测

在 gfx936 上关闭测试进程的显存缓存后，MiniMax-H3 专项 68 项通过，覆盖全掩码生成、包装失败时释放句柄、异队列校验、失败回退和非对齐尾块的数值验证。环境仍打印嵌入对象解压的 `Z_DATA_ERROR` 信息。

单卡独立进程先使用默认流，再分别使用 0、5、32 条普通流。主流队列 ID 均为 1，固定打包流的队列 ID 分别为 2、5、5，优先级均为 0。用事件验证双向等待及数据依赖。全掩码允许相同掩码的其他流共享队列，校验只保证该请求初始化时主流与打包流分离。

在已有八卡 gfx936 服务中通过测试 Hook 加载本次实现，保持 TP2、SP4、BF16、FA、1344×768、橘猫提示词和 seed 42。先运行 5 秒 2 步预热。关闭流水时使用 Panel 5 整矩阵 IPC，开启时使用 Panel 4 分块流水。表内用时单位为秒。

| 视频与每卡行数 | 步数与顺序 | 服务端关 → 开 | DiT 关 → 开 |
| --- | --- | ---: | ---: |
| 5 秒，9456 | 10 步，关开开关，各两轮均值 | 21.712 → 21.358 | 18.057 → 17.707 |
| 15 秒，27296 | 5 步，开关各一轮 | 62.221 → 61.931 | 52.047 → 51.714 |

八卡均为主流队列 1、打包流队列 6、优先级 0。各卡打包流句柄跨请求不变。5 秒和 15 秒开启时每卡分别命中 500 和 250 层，关闭时均为 0。15 秒开关两组每卡 OutProj 均命中 hipBLASLt 250 次。每种时长内原始 MP4 的 SHA-256 一致。服务端耗时分别降低 1.63% 和 0.47%。15 秒仅一组短步数对照，未验证 50 步收益、进程外重映射、并发请求或其他 DTK 版本。
