# hcu_sglang 开发迁移记录

MiniMax-M3 本轮非 PD 验证入口与修复范围见 [验证记录](minimax-m3-validation.md)。

> **本文用途**：持续记录本仓 `hcu_sglang` 每次代码迁移或开发完成的步骤、提交范围、实际验证与未完成条件。2026-10-28 起，本仓从仅维护方法推进到同时维护运行时代码；早期方法库限制不再禁止当前包落地。

## 时间索引

- [2026-12-07 EPD Encoder 异常响应](#2026-12-07-epd-encoder-异常响应)
- [2026-12-06 DSV4.1 Prefill SWA checkpoint](#2026-12-06-dsv41-prefill-swa-checkpoint)
- [2026-12-02：核实并复用 LightOp 基线，DeepEP copy5 源码追溯](#2026-12-02-核实并复用-lightop-基线deepep-copy5-源码追溯)
- [2026-11-30：DSPARK 临时诊断代码清理](#2026-11-30-dspark-临时诊断代码清理)
- [2026-11-27：DSPARK CT 专家加载绕过 target 重排](#2026-11-27-dspark-ct-专家加载绕过-target-重排)
- [2026-11-27：DSPARK KV 采集修正与传输核对](#2026-11-27-dspark-kv-采集修正与传输核对)
- [2026-11-27：DSPARK 专家权重与实际 GEMM 单轮隔离诊断](#2026-11-27-dspark-专家权重与实际-gemm-单轮隔离诊断)
- [2026-11-26：DSPARK FFN 单轮采集](#2026-11-26-dspark-ffn-单轮采集)
- [2026-11-26：DSPARK stage 边界采集与离线判定](#2026-11-26-dspark-stage-边界采集与离线判定)
- [2026-11-26：DSPARK base 生成链有界诊断](#2026-11-26-dspark-base-生成链有界诊断)
- [2026-11-25：DSPARK 真实采样入口有界诊断](#2026-11-25-dspark-真实采样入口有界诊断)

开发与验证记录按日期从早到晚排列；同一天沿用原记录顺序，未提供具体时刻的条目不推定先后。跨日执行的历史记录按起始日期归档，保留原文中的实际执行日期与验证边界。

- [2026-10-26：V3 实施与验证](#2026-10-26-v3-2026-10-26-实施与验证记录)
- [2026-10-27：方法库导览与统一入口](#2026-10-27-v3-方法库导览与统一任务入口实施记录)
- [2026-10-28：运行时代码迁入](#2026-10-28-运行时代码迁入与入口验证)
- [2026-10-29：继续迁移与四卡验证](#6-2026-10-29-分阶段继续迁移)
- [2026-10-30：后端与模型路径同步](#20-2026-10-30-dsa-indexer-当前-hcu-producerconsumer-同步)
- [2026-11-01：分支迁移与八卡验证](#35-2026-11-01-rmsnormgemma-hcu-分支继续迁移)
- [2026-11-02：DAS 分支逻辑对齐](#das-分支逻辑对齐2026-11-02)
- [2026-11-04：Qwen4-Exp W4A8 与 INT8 PLE](#2026-11-04-qwen4-exp-w4a8-与-int8-ple-适配)
- [2026-11-04：HCU MHA KV 单流构造试验](#2026-11-04-hcu-mha-kv-单流构造试验)
- [2026-11-04：GDN 投影单流构造试验](#2026-11-04-gdn-投影单流构造试验)
- [2026-11-04：KV 与 GDN 单流提交验证](#2026-11-04-kv-与-gdn-单流提交验证)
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
- [2026-11-19：DeepSeek-V4 compression JIT](#2026-11-19-deepseek-v4-compression-jit)
- [2026-11-20：DeepSeek-V4 PD transfer import](#2026-11-20-deepseek-v4-pd-transfer-import)
- [2026-11-20：MoriDAS Masked INT8 GEMM 写入契约](#2026-11-20-moridas-masked-int8-gemm-写入契约)
- [2026-11-20：Qwen-Image 2.1 四卡 Ulysses 直收](#2026-11-20-qwen-image-21-四卡-ulysses-直收)
- [2026-11-23：Qwen-Image 2.1 Ulysses 直收 PR 同步](#2026-11-23-qwen-image-21-ulysses-直收-pr-同步)
- [2026-11-24：Qwen-Image 2.1 Ulysses 直收 release 更新](#2026-11-24-qwen-image-21-ulysses-直收-release-更新)
- [2026-11-24：Diffusion FP8 W8A16 回退](#2026-11-24-diffusion-fp8-w8a16-回退)
- [2026-11-26：NMZ Channel FP8 适配合入 0.5.22 release](#2026-11-26-nmz-channel-fp8-适配合入-0522-release)
- [2026-11-27：GLM Flash CP Prefill 与 Mooncake 分离接入](#2026-11-27-glm-flash-cp-prefill-与-mooncake-分离接入)
- [2026-11-27：GDN 与 KDA VERIFY 掩码延迟求值](#2026-11-27-gdn-与-kda-verify-掩码延迟求值)
- [2026-12-01 GLM-5.3 CT W4A8 0.5.22 回移](#2026-12-01-glm-53-ct-w4a8-0522-回移)
- [2026-12-02 Qwen3.8 6P1D 调度与排空](#2026-12-02-qwen38-6p1d-调度与排空)
- [2026-12-03 Qwen3.8 YAML 启动配方](#2026-12-03-qwen38-yaml-启动配方)
- [2026-12-03 CT W4A8 masked HiPC 返回值兼容](#2026-12-03-ct-w4a8-masked-hipc-返回值兼容)
- [2026-12-03 Qwen GDN LoRA 0.5.22 回移](#2026-12-03-qwen-gdn-lora-0522-回移)
- [2026-12-04 DeepSeek V4.1 W4A8 合入后起服与精度复验](#2026-12-04-deepseek-v41-w4a8-合入后起服与精度复验)
- [2026-12-05 DeepSeek V4.1 HCU P/D SBO 启动兼容](#2026-12-05-deepseek-v41-hcu-pd-sbo-启动兼容)
- [2026-12-05 Mooncake L4 合入 dev4.1](#2026-12-05-mooncake-l4-合入-dev41)
- [2026-12-10 PD prefill deferred-replay 官方宿主兼容](#2026-12-10-pd-prefill-deferred-replay-官方宿主兼容)
- [2026-12-05 QSA 分页确定性选点](#2026-12-05-qsa-分页确定性选点)
- [2026-12-05 Qwen4 BF16 DP/EP 的 MoE-C 接入](#2026-12-05-qwen4-bf16-dpep-的-moe-c-接入)
- [2026-12-06 Mooncake Store 本地缓冲区接线](#2026-12-06-mooncake-store-本地缓冲区接线)
- [2026-12-08 Qwen4-35B BF16 PLE 主机内存分配](#2026-12-08-qwen4-35b-bf16-ple-主机内存分配)
- [2026-12-08 Qwen4-35B 前向单流开关](#2026-12-08-qwen4-35b-前向单流开关)
- [2026-12-09 GLM-5.3 Flash FP8 同步 release/sglang_v0.5.22](#2026-12-09-glm-53-flash-fp8-同步-releasesglang_v0522)
- [2026-12-10 Qwen4-35B VERIFY MoE 路由五合一](#2026-12-10-qwen4-35b-verify-moe-路由五合一)
- [2026-12-10 GLM-5.3 W4A8 21 笔全链路优化与 PD/CP 修复同步](#2026-12-10-glm-53-w4a8-21-笔全链路优化与-pdcp-修复同步)
- [2026-12-10 GLM-5.3 Flash FP8 线性变基同步与 Prefill 超时日志修复](#2026-12-10-glm-53-flash-fp8-线性变基同步与-prefill-超时日志修复)
- [2026-12-10 GLM-5.3 Flash FP8 0.5.18 对齐与评审缺陷修复](#2026-12-10-glm-53-flash-fp8-0518-对齐与评审缺陷修复)
- [附录：布局、操作方式与汇总](#附录布局操作方式与汇总)

两份早期独立开发记录已全文收录。历史结果不代表当前代码已重新验证。

## 2026-12-10 PD prefill deferred-replay 官方宿主兼容

基于 `release/sglang_v0.5.22`（镜像 `sglang:0.5.22-ubuntu22.04-dtk2610-py3.12-20261208-1416`，
宿主 SGLang `0.5.22`、Plugin `0.3.2.dev77+hcu.2612071703.g60a48ea`）。现象：
Qwen3-0.6B 以 `--disaggregation-mode prefill --disable-overlap-schedule` 起服，
权重加载与 KV 分配全部完成后，第一个 scheduler 迭代即退出，堆栈为
`hcu_sglang/disagg/prefill.py:1519 → AttributeError: 'Scheduler' object has no attribute '_process_deferred_reqs'`。
同一脚本在 0.5.18 上正常。

原因：插件用 `HookType.REPLACE` 整体替换了 `event_loop_normal_disagg_prefill` 与
`event_loop_overlap_disagg_prefill`，两份实现都按内部 fork 的 forward-ingress 模型编写。
内部 fork 在 forward 运行期间由 `_forward_with_waiting_queue_ingress` 把无法即时处理的
控制请求塞进 `Scheduler._forward_deferred_reqs`，再由 `_process_deferred_reqs` 在下一轮循环
开头回放。官方 0.5.22 没有 ingress 线程，`_forward_deferred_reqs`、`_process_deferred_reqs`
以及 `_init_waiting_queue_prefetch_runtime`、`_begin_scheduler_iteration` 全都不存在。
后两者此前已在 `hcu_sglang/disagg/scheduler.py` 装了 no-op 兜底，deferred-replay 这一处漏了，
所以只有「非 overlap + PD prefill」这条最早进入 `_process_deferred_reqs` 的路径被打中；
overlap 路径走 `ingest_requests`，不碰这个方法，因此只有该组合报错。

修改范围：`hcu_sglang/disagg/scheduler.py` 的 `register_hooks` 增加
`_process_deferred_reqs` 的兜底，语义与既有两个兜底一致——只在宿主缺失时安装，
宿主自带实现永远优先；无 ingress 线程时队列必然为空，兜底为 no-op，队列非空才回放一次并清空。
`tests/runtime/fix_pd_official_host.py` 增补三项用例：缺失时安装 no-op、队列只回放一次、
宿主已有实现不被覆盖。

本次实际验证：nmz26 容器 `yht-qwen38-0522`，gfx936 上 Qwen3-0.6B。
补丁前用 BUG.txt 原始脚本复现 AttributeError；补丁后同脚本 P 端起服到
`The server is fired up and ready to roll!`，`/health` 返回 200，不再出现该异常。
对照实验去掉 `--disable-overlap-schedule` 后未打补丁也能起服，确认只有
非 overlap 路径触发。随后起 decode（同容器另一张卡）、
`sglang_router --pd-disaggregation --mini-lb`，经 router 发出 3 条
`/generate` 请求全部 200 且返回正常文本，PD 传输链路通。

GSM8K smoke（200 题、5-shot、`--api completion`、temperature 0、
`--max-tokens 512`、16 并发）：PD 分离 0.400（80/200），单实例非 PD 对照
0.405（81/200），差 1 题，属同规模抽样波动，PD 链路未引入精度退化。绝对
分数受 Qwen3-0.6B 规模与 thinking 模板限制，不是本次改动引入。首轮曾跑出
0.0，经查是上一轮遗留 router 仍占用 8400、新 router 绑定失败
（`address already in use`），请求打到失去后端的旧进程返回 500，属无效数据，
清理后重跑得到上述结果。

`tests/runtime/fix_pd_official_host.py` 11 项全部通过。
未验证：未跑全量 GSM8K 或其它精度基准，未验证 overlap 路径与 PP、DP attention、
HiCache、大规模 EP 组合，也未在 0.5.18 宿主上回归（该镜像是内部 fork，该方法
原生存在，属既有用法）。

## 2026-12-05 QSA 分页确定性选点

基于 `release/sglang_v0.5.22@e56dbe4`。保留 FA 路径的自动分派和
Triton reader 回退。Prefill 和 Decode 的共用 selector 在显式设置
`SGLANG_HCU_QSA_DETERMINISTIC=1` 时传入 `deterministic=True`。默认关闭。
旧 FA 缺少该参数时沿用原 SGLang 选点。

当前基线通过 18 项 QSA 单测、9 项启动配方单测、L0 和导览一致性检查。
实机结果来自同一参数适配的早期基线 `20d8fc6`。DTK 26.10 和 FA `126c629`
上，513 个同分块取 512 个，关闭参数的 32 次调用出现两种选中集合，
开启后的 64 次调用均选中逻辑索引 1 至 512。6P1D 图片 A/B 每轮 575 条，
原验收通过数从 571 增至 575，严格格式通过数从 478 增至 561。
本次同步的 GPU 回放、图片精度和性能待实机复验。

## 2026-12-03 CT W4A8 masked HiPC 返回值兼容

CT W4A8 的 masked HiPC custom op 调用 DeepGEMM 写入预分配输出，再返回该输出 Tensor。回移 `2a074840efb14cb23762e8b2aee90429c906df0f` 中 `hcu_sglang/layers/moe/ct_w4a8.py` 的返回值修复，兼容 vendor 返回 `None` 或 launch metadata。

本地验证执行 L0 结构门禁、Python 语法检查和 PR 合规检查。实机请求与图重放未执行。
## 2026-12-03 Qwen GDN LoRA 0.5.22 回移

宿主基线为 SGLang v0.5.22 `baa9befa3815`，Plugin 基线为 `7bc6d7a7a11d`。本次迁移来源为飞书部署文档中的 `qwen35-gdn-lora-backport.patch`，SHA256 为 `542c2ae76eca3411b5d2662715a7ed6e57a16a475b4b825dc8c5b026e0c7fb35`。

Qwen 模型插件注册时为 LoRA 加载接入分组 `in_proj_qkv` 与 `in_proj_z` 的四切片布局，以及 `in_proj_b` 与 `in_proj_a` 的双切片布局。已有的分离 Q/K/V/Z 和预融合 QKVZ 继续由 SGLang 处理。`in_proj_ba` 复用框架的 LoRA 缓冲区及其 attention TP 分片规则。识别到安装包已经带有飞书补丁的 `_normalize_in_proj_ba` 时，保留安装包的归一化，避免重复展开 LoRA A。

从干净的 0.5.22 环境启用插件即可使用上述权重布局。读取 PEFT 配置时，插件把 `checkpoint-295` 的 `^(model\.language_model(?=\.).*\.(a|b|c))$` 形式展开为模块列表，保留原始配置。启动推导、显式目标子集检查和热加载容量检查共用展开后的列表。原有列表和 `all-linear`、`all` 仍由 SGLang 处理。可在 `--lora-paths` 使用原始 `checkpoint-295` 目录。`--lora-target-modules` 接受空格分隔的模块名，新增可选项为 `in_proj_qkvz`、`in_proj_ba` 与 `out_proj`。

在 BW47 的 SGLang 0.5.22 环境使用独立 Python 进程运行 `tests/runtime/qwen_gdn_lora_cpu.py`。原始权重回移的三项用例在插件和飞书附件上均通过，覆盖 A/B 张量、模块识别和 attention TP 缓冲区。后续补充磁盘和字典配置、12 项展开、目标子集与热加载容量检查、错误输入和参数解析用例。

合入候选基于 `release/sglang_v0.5.22` 的 `823310c13986`。该基线上的 L0、导览快照及 6 项 LoRA 定向测试通过。BW47 容器上的 269 项单测在候选和基线均有 3 个失败、5 个错误、17 项跳过，失败项一致。以 SGLang 0.5.22、HCU Adapter `99df3d`、gfx936 TP2 和 Triton LoRA 复验 Qwen3.6-27B Channel INT8 的 eager 首 token 前向。两个适配器共用同一份合成权重，两张卡均将 `in_proj_qkvz` 与 `in_proj_ba` 加载到 LoRA 缓冲区。三条提示词共完成 27 个请求，每条在 16–17 个相同 token ID 上比较 logprobs，列表版与正则版最大绝对差均为 0，相对基座的最大绝对差为 0.328–0.638。本次使用合成 GDN 权重，真实 `checkpoint-295`、Graph 和 MTP 尚未验收。

## 2026-12-03 Qwen3.8 YAML 启动配方

移植 YAML 配方提交 `3cc52ee`。本地分支基于 0.5.22 合入 #175 的提交
`7bc6d7a`。服务最初使用的 #175 分支提交 `2d80e05` 与合入提交的文件树一致。
Mixed W4A8 YAML 接管原有 Python 默认值并保留 Mooncake 角色、Prefill delayer、
FA 分页选点和实际 Prefill rank 查询的适用条件。读取本地 checkpoint 的量化信息，
支持 CLI 的空格和等号形式。重启 Python 时保留模块入口，Adapter 的内置配置
继续由 Adapter 处理。配置优先级和可选覆盖见 [配置手册](configuration.md#qwen4-w4a8-启动默认值)。

节点 1 和 6 的 6P1D 服务使用原版 Router 0.3.2，16 个 scheduler 都读到预期的
角色默认值。文本和历史失败单图 smoke 返回预期结果。250K/1250 C12 与 60K/6000
C32 均通过 SLA，P90 TTFT 分别为 5.85 秒和 3.08 秒，P90 TPOT 分别为 16.37 毫秒和
18.67 毫秒。40 项定向测试通过。其余三种 YAML 配方与 Adapter `builtin` 兼容走
定向测试，实机覆盖 Mixed W4A8 自动匹配。工作环境缺少浏览器，导览只做静态检查。

## 2026-12-02 Qwen3.8 6P1D 调度与排空

宿主 SGLang v0.5.22 `baa9befa`，Plugin 基线 `4d5d0421`，Adapter `0fa5d711`。HCU Qwen4 BF16 W4A8 Mooncake 部署启用 `SGLANG_HCU_PD_BALANCE=1`，Prefill 轮询同一实例的可用 attention DP，Decode 单 Tokenizer 进程直接根据未结束请求数在可用 rank 间分流，等载时轮询。多 Tokenizer、弹性 EP 与其他负载均衡模式交给宿主分流。显式 rank 路由继续生效。

`SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT` 默认 100 秒，限制 P 等待 D 的 KV 索引和 D 等待 P 的 room rank。配置为 0 时采用原 bootstrap 配置。Decode 的 Mooncake 等待默认 100 秒，可通过 `SGLANG_DISAGGREGATION_WAITING_TIMEOUT` 覆盖。后台 rank 查询按 P endpoint 合并，调度线程在结果完成后读取映射。发送 KV 后的清理由原 Mooncake abort 和 ACK 处理。

定向检查覆盖 P/D 环境默认值和显式覆盖、rank 查询超时、慢查询与其他请求独立推进以及注册重试。节点 1 和 6 使用原版 Router 0.3.2，250K/1250 C12 与 60K/6000 C32 均通过 SLA，P90 TTFT 分别为 7.652 秒和 3.119 秒，P90 TPOT 分别为 15.09 毫秒和 18.27 毫秒。60K 输出吞吐为 1,731.62 token/s，D 最长排队为 0.884 毫秒。缺失的 P/D 握手在约 100 秒终止，客户端断开和慢查询故障注入后队列归零。250K 性能仍低于历史最佳，原始多阶段长稳轮次未复跑。

## 2026-12-01 GLM-5.3 CT W4A8 0.5.22 回移

本轮宿主为 SGLang v0.5.22 `baa9befa`，Plugin 基线为 `7c2e4db`，Adapter 基线为 `8e61f3e`。原生来源为 `glm5.3-w4a8@139b0439d9`，模型量化保持 compressed-tensors。

- CP grammar 复用 fork `2ded92b`。HCU 仅在 PP 首阶段、DP attention 与 CP>1 同时生效时，追加同一 attention DP 副本的 CP CPU 集合通信。
- GLM-5.3 Channel INT4 的 FP8 KV HiSparse 启用范围覆盖统一服务与 PD Decode。容量 hook 继续只为 PD Decode 发布 host 逻辑容量，统一服务沿用设备容量。现有 PP、DCP、MTP 和后端门控继续生效。
- `SGLANG_HISPARSE_HOST_REGISTER_CHUNK_MIB` 针对 GLM HiSparse 的 layer-first MLA host KV，沿用宿主的分段释放和地址访问。未设置时走宿主默认注册，显式 `0` 使用 mapped 整块对照，正值使用 mapped 分块和可重试错误的缩块逻辑。分块由 Adapter 的 `hcu_adapter.mapped_host_dtk.register_mapped_host_chunks` 执行。`hipHostMalloc` 分配仍由宿主管理。两组对照固定同一模型、host KV 容量和设备。
- DSA DCP 允许选择现有 A2A 通信路径。EAGLE eager decode 采用当前 step 的 DCP DSA backend，在 DP padding 改变形状后允许重新规划。CUDA Graph 捕获沿用宿主计划。Channel INT4 W4A8 与已有 Channel FP8 均可按显式 `index_share_for_mtp_iteration` 进入现有 DCP EAGLE 索引复用路径。
- HCU 上 GLM-5.3 Channel FP8 与 W4A8 的 `compressed-tensors` 配方可选择 Mooncake 分离部署、DCP2/4/8 与 FP8 KV。DSA 模型配置沿用实际 PD 角色，未指定的 DSA 后端选用 `flashmla_kv`。Decode 准入使用分配器的逻辑容量。Prefill CP 大于 1 时，握手要求 P 侧使用 DSA cache layer split，或 P、D 两侧都启用 `SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER`。各 Prefill rank 发送本地物理页中的有效 token 数。
- Mooncake DCP P/D 通过 `SGLANG_DCP_PACKED_TRANSFER=1` 启用有界 packing。单个宿主 staging buffer 上限为 `SGLANG_DCP_PACK_BUFFER_MB`，默认 32 MiB。较长请求按 Prefill 物理页顺序切分，各段复用宿主的目标与 draft 地址规划及同步传输。原有 custom memory pool 路线沿用宿主分发。

在 CPU 上用 0.5.22 宿主的模型配置入口复现了两种权重格式的旧版拒绝。新 Hook 通过了两种格式、P/D 两种角色、DCP2/4/8 和 AG/RS、A2A 的 24 组配置检查。Bootstrap 的 PUT/GET 在缺少 rank 时返回未就绪，重复注册更新同一 rank 的地址和能力。传输检查覆盖 560 组 rank、前缀和分块尾页的 target/draft 地址，以及 10 个逻辑容量边界。

NextN draft 使用 DCP 时，未压缩的 index-K 以 64 个 token 为一页。gfx936 的 INT8 页含 8192 字节 K 和 256 字节 FP32 scale。分配器为填充保留整个虚拟页 0，因此 index-K 的持久缓冲区与反量化工作区也须覆盖这段空间。实测 DCP2 下，可用容量为 256 个 token 的分配器返回位置 128 至 383，需要 6 个物理页。局部验证覆盖跨页读写、LightOp paged MQA 和同址换输入的 Graph 重放。

完整模型的各 rank 调用、Graph 换输入重放、性能和真实请求精度待复验。独立 gfx938 MegaMoE 的 Graph 容量参数和 EPLB 归并仍需与可用的运行库 ABI 核对。

## 2026-11-26 GLM-5.3 IFB Draft seed 槽位转换

GLM-5.3 Channel FP8 的 IFB 初始 Draft Prefill 开启 seed 复用时，fused RAGGED TopK 记录拼接 KV 中的位置，首轮 fused PAGED Draft Decode 使用本地 KV 槽位。在 NextN 发布并选出每请求的 seed 行后，使用现有 DSA 后端逻辑转换 capture buffer。保留原 Prefill TopK 和正常 Draft Extend 的 PAGED 结果。

200Ki@97% c4 的原配置已定位故障在首轮 Draft Decode 消费 seed 时。槽位转换后的同输入复验中，TP0–7 都执行转换，四条请求各返回 16 token 和 198656 cached tokens，VMFault 计数为 0。双开关配置的完整调用核验和端到端精度待测。
## 2026-12-07 EPD Encoder 异常响应

- PR 审查指出 `/encode` 会把未知异常原文放进 HTTP 500 响应。沿同一请求核对后，DP worker 的错误回传、Mooncake metadata 和暂存的 embedding 错误也可能携带异常原文。
- `encoder_error_methods.py` 为未知异常统一返回 `Internal encoder error`。`encoder_errors.py` 在暂存错误前保留服务端异常堆栈，再调用有效的原生 `_stage_errors` 生成通用错误。专用 `MMError`、媒体异常和超时沿用现有状态码与消息。同步更新 Hook 合同及回归。
- SGLang 0.5.22 的 CPU 夹具在修复前复现直接 HTTP 和暂存错误两条路径。修复后 EPD CPU 20/20 通过，包含 FastAPI 路由、DP worker 错误回传、metadata、原生暂存入口、服务端堆栈及专用错误。设备编码、实际多 rank 和跨节点传输未在本机运行。

## 2026-12-06 DSV4.1 Prefill SWA checkpoint

- 故障来自 EPD P 端的 `UnifiedRadixCache.checkpoint_into_tree`。日志显示 `cache_protected_len=256, len(new_indices)=0, page_aligned_len=256`，scheduler 退出后出现 SIGQUIT 和 NCCL 清理。原始日志 SHA256 `11a9a29757895e4924a3d8eee1bade66b93e4357d57cfc3f90c9c721b2d7a2c8`。插件起点 `e7abab4035564222b528e0e2f9e8ef7155a11706`，本地 SGLang 0.5.22 的断言位置与堆栈一致，远端安装文件哈希待核对。
- Decoder SWA bounded replay 在准入时允许 Full KV 命中并预留需重算的 SWA 尾部。CPU 反例中，checkpoint 页对齐后只覆盖已锁定的 Full KV，SWA 校验将同一段匹配退回根节点。修复通过两个 HCU AROUND Hook 将 Full KV 匹配限制在同一个 cache 和请求的 checkpoint 内，且对齐长度必须等于已保护前缀。新页的发布、Mamba、可借用 SWA 的流式请求和原生锁、页写入及断言继续走各自的原有流程。
- 修改范围为 `mem_cache/prefix_protocol.py`、当前 Hook 目标合同、专项回归和本记录及导览。对照保留 SGLang 0.5.22 的 checkpoint 和断言，修复前两项同边界复现 256→0。修复后专项 CPU 5/5、EPD CPU 19/19。专项使用原生 checkpoint 代码和插件 SWA 校验器，以夹具提供缓存树匹配、分配器和锁，覆盖重复 checkpoint、完成 checkpoint、新页校验以及请求作用域复位。直接导入完整缓存模块在本机受 Windows 缺少 `resource` 等依赖阻碍。全仓 unittest 运行 136 项，5 failures、7 errors、13 skipped，涉及审计、等价性、重建、ledger、Windows symlink 权限和 SGLang 依赖。日志保存在 `artifacts/prefill-swa-checkpoint-20261206/`。
- 本轮未验证现场 HCU 的 P/D 协作、实际页面分配器、设备生成及 adapter 与插件组合。部署后按原 P 启动配置复跑同一请求，确认冷请求和再次命中缓存的请求均生成正常结果，并核对 KV 传输及请求释放。
- 2026-12-07 合并工作区的 EPD D 配方。它移除脚本中的模拟接受长度设置，启用 Verify compact gather、masked HIPC 调参和 INT8 Indexer。INT8 Indexer 启动要求 P、D 使用相同的 Index-K 布局，并加载兼容的 LightOp INT8 ABI。本次提交未重跑现场服务。
- L0 通过，离线导览已重建并通过 `--check`。Chrome 1440px 和 390px 实际截图已检查，搜索、记录锚点和窄屏菜单通过。

## 2026-12-02 核实并复用 LightOp 基线，DeepEP copy5 源码追溯

- 目标与来源：用户明确要求核实并复用基线LightOp/DeepEP优化源码，随后确认以其指定sglang-das项目为基线（HEAD `75f1e451fcd59a71be287c081f9502a32d7671c5`）。本仓运行时未改，保留用户现有D脚本变更和ZIP；LightOp来源使用[17bba8c](https://github.com/Rich-Bao/lightop/commit/17bba8c08b377a0273dfcd68f3da649f7a2718a5)，compact引入提交[16af73d8](https://github.com/Rich-Bao/lightop/commit/16af73d8b22d4298feeb63e16879e276fd962ad9)。不以本地源码/wheel标识代替远端已加载文件哈希。
- 核实：下载目录LightOp基线wheel的version.py报告17bba8c，原生扩展存在trace中的compact wave1/wave2符号；从同源Git提交读取原文件。当前LightOp HEAD a6895c7d与来源只在本次两份目标文件上存在compact/测试差异，其他模块不回退。
- 实现归属与范围：在独立 `${LIGHTOP_ROOT}` 原生仓直接复用 `csrc/kernels/gated_activation/fuse_silu_mul_clamp_quant.cu` 和 `test/ci_tests/test_fuse_silu_mul_clamp_quant.py`，逐字等同来源。2026-12-01的row-index候选及自加ABI标记/测试已按先前manifest逐项确认未被用户修改，归档后移除；原生导出恢复当前HEAD，不再需要 `LIGHTOP_SWIGLU_COMPACT_EP`。源码保留原许可和已有注释，不添加说明性生成标记。
- 分发与数学：来源在gfx936/BF16/SiLU/无smooth/hidden2304、round_silu=True以及指定专家布局/容量/expect_m范围内自动选择 `swiglu_compact_rows<1/2>`，直接wave scan有效行并量化，不额外申请row-index工作区，不读取CPU count；其他输入走来源fallback，未改round_silu默认值或激活/量化数学。边界和构建命令在LightOp `docs/swiglu_baseline_reuse.md`。
- DeepEP追溯：只读stock与copy5 wheel，buffer.py相同，copy5扩展有 `DSV41_DEEPEP_COMBINE_COPY_OPT`，stock没有；native模板签名匹配基线现象，但尚不能确认copy5是服务实际加载包。基线项目与当前plugin两个 `_combine_core` 定义AST一致，groupgemm均zero_copy=False；基线项目未包含copy5原生源码或固定其wheel，所带build_sgl_deepep.sh要求外部源码且为CUDA13构建，不能恢复HCU copy5。已在ignored目录获取HYGON-AI/DeepEP-das公开源码；主仓和已查公开fork均未解析到ac3937a，已查公开主线和历史adaptive文件未找到copy5开关实现。wheel构建目录指向 `${BASELINE_NATIVE_ROOT}/1125/dsv41-side-framework-1125/a12r2n10/deepep-copy5-wheel/source`，另有1124的 `deepep-copy-build/source`。copy5源码尚待提供；不将公开不同算法或新写优化伪装成基线复用，不把旧DTK `.so` 安装到当前环境。
- 实际检查：LightOp两份目标文件与17bba8c逐字校验、补丁反向只读检查、Python语法及差异空白检查通过；624组独立CPU行索引/静态调度检查通过。来源366项gfx936分发/数值设备矩阵完成收集后全部skip（本机CPU Torch），不是GPU通过。本仓L0通过（675个Python、8个Skill），导览重建、快照及新增索引锚点检查通过；未运行无关的全仓工具测试。导览仅同步记录，未执行浏览器截图/交互/窄屏验收。
- 未验证与交付：无HIP编译器/HCU/远端服务，原生编译、device bitwise、Graph、LightOp收益、DeepEP原生迁入、跨rank通信与真实接受率待验。补丁、来源hash、退役候选和测试摘要保存在ignored `artifacts/native-baseline-reuse-20261202`；不修改原始trace，不提交、推送或部署。
- 同日补充核对完整调用链：两个 `_combine_core` AST相同只说明底层调用参数一致，不代表整个MoE/dispatcher生命周期相同。基线 `ep_moe/layer.py` 在W4A8 LL专家计算后调用 `record_combine_input_ready_event()`；当前 `deepep_w4a8.run_masked_moe_core` 没有调用，事件配置/record方法/wait消费者虽已存在，pending不会由该路径置位。该同步链可以按基线补齐，但不是已确认的kernel延迟根因，也不是zero-copy优化。
- dispatcher差异：基线用 `_active_dispatcher` 固定dispatch到combine_b期间的实现，并在finally清除；当前每阶段重新resolve。基线另有AUTO/extend下的CP尾部LL切换，依赖tail token运行时字段、模型阶段和量化布局配套。当前固定low_latency的D性能测试不命中此CP尾部分支，不能把它当作该测试的主要加速项。
- SwiGLU差异：routed W4A8 masked两边都把BF16 gate-up、mask_m、expect_m和limit传入LightOp EP接口，未显式改round_silu，均为True；原生compact来源复用状态如上。另一个shared/dense INT8 clamp分支中，基线RowParallelLinear采用能力检查后的round_silu=False，并允许HCU按层启用；当前row_fusion仍依赖全局开关并使用默认True。复用这部分必须同时核对MLP门控和BF16输入限制，不能把False套到routed EP来追求命中compact。本次仅对照并记录这些差异，未修改运行时或宣称性能通过；ignored `current-baseline-callers.json` 保存本次AST结果。

### Rebase 后的本仓调用链对齐

- 当前输入：用户已撤销此前LightOp改动并重新rebase；重新读取 `${LIGHTOP_ROOT}` HEAD `e60d0181b8f2c0ec38167c2f4e25e2995e559dd9`，工作树干净。该版本提供product-only rounding能力检查和 `round_silu=False`，没有 `swiglu_compact_rows`；EP仍使用expert/grid_y调度。新 `group_matmul_swiglu_quant` 面向ND grouped projection，没有本路径所需的clamp/masked接口，不能直接替换。前文“本机LightOp已迁入compact”仅记录撤销前状态，旧交付包不代表当前LightOp内容；本轮没有重新修改LightOp。
- 本仓实现：`row_fusion.py` 按基线在HCU加载product-rounding能力，通过检查才绑定 `round_silu=False`，支持按层 `fused_silu_mul_int8_quant_enabled`，缺能力时保持既有MLP回退；MLP融合入口补BF16限制。routed W4A8 EP调用和默认True保持基线数学；FP8路径不在本轮修改范围。
- DeepEP同步：masked HIPC配置统一启用既有producer event，在GEMM2返回后记录；`deepep_current.register_hooks` 给官方 `MaybeTboDeepEPDispatcher` 补上基线的单inner转发方法，双inner按基线明确拒绝，避免调用点存在而包装类方法缺失。配置、专家生产者、包装类、底层record与combine等待消费者均已检查。dispatcher按基线锁定 `_active_dispatcher` 并在combine_b的finally清理；两个native `_combine_core` 和zero_copy=False参数没有改动。未新增Hook注册目标；不从基线工作树动态导入运行时代码。
- 范围：四个运行时文件、相关回归fixture和本记录/导览；保留用户D脚本及ZIP。CP尾部AUTO切换还依赖模型、运行时字段和多布局配置，不包含在本次固定low_latency D链路修复中；DeepEP copy5原生源码仍缺，不能将本轮同步修复宣称为copy5加速。
- 实际验证：在隔离HEAD源码快照执行四项新回归，修改前3 failures、1 error；修改后CPU专项22/22通过，覆盖shared舍入能力启停、BF16/FP32门控、masked输入与两次GEMM、producer记录、当前/overlap流等待、重复记录拒绝、固定dispatcher与异常清理、TBO拒绝和zero_copy透传。昂贵框架导入/硬件通信使用fixture，不能代替HCU数学/Graph验证。dispatch_a/b、combine_a/b及两个native combine核心与指定基线AST一致。L0通过（675个Python、8个Skill）；系统Python全仓unittest 135项，5 failures、7 errors、13 skipped，涉及审计/等价性/重建/ledger、Windows权限及缺少依赖，不能记作全仓通过。直接导入row_fusion_current的额外测试受Windows缺resource阻碍，改用专项fixture执行本次能力分支，未宣称前者通过。
- 证据与限制：日志和源对照位于ignored `artifacts/baseline-callchain-alignment-20261202`。导览重建/快照及差异空白检查按本次最终文件执行；未执行浏览器截图/交互/窄屏验收。无HCU和远程D服务，本次不编译安装LightOp、不验证GPU数值/Graph/性能/真实接受率，不提交或推送。

### 最新 trace 后补齐 shared 专家融合初始化

- 新证据：用户最新rank4 trace SHA256 `beca88c83fdb0adc1d40532af3f994718e4391adbcf5d99df8c8d09ada42b68f`，10轮bs7/world8；每轮target span59.305ms、1464个kernel，combine10.723ms。仍有40次独立clamp、169次INT8量化，无shared二维round_silu=False融合和compact。历史同rank4 target59.455ms、combine10.976ms，变化较小；相对上次rank6的变化不能当作单补丁因果。
- 遗漏与修复：上次RowParallelLinear能力检查/舍入修复未覆盖基线V4.1构造中的 `opt_shared_expert_into_fused_silu_mul_quant`，仅设置全局变量仍可能因CT down_proj未opt-in而保持旧路径。本次沿 `DeepseekV4DecoderLayerBase.__init__`→新helper→既有 `opt_into_int8_operand` 补齐初始化，在HCU V4.1创建MoE后执行，helper除docstring外与基线AST一致；仅动态对称channel INT8消费者声明输入能力。补齐row_fusion的FP8按层标记与HCU加载条件，与基线helper配套；保留native capability、不支持scheme和显式关闭回退。未新增Hook目标，不从基线动态import。
- 范围与验证：新增运行时改动为execution/core.py、execution/hip.py和row_fusion.py，更新两份针对性回归及本记录；保留此前修改、用户D脚本和ZIP。新回归修改前缺helper失败；修改后CPU专项23/23、真实decoder构造生命周期5/5，覆盖初始化调用、开关默认/关闭、不支持scheme、消费者实际接收q/scale且不重做量化。L0通过（675个Python、8个Skill）；本次全仓unittest135项为5 failures、7 errors、13 skipped，审计/等价性/ledger及Windows依赖/权限等检查未全过，日志保留，不能宣称全仓通过。导览重建/快照与差异空白检查通过。测试mock硬件、昂贵模型组件和GEMM，不代表设备数学/Graph通过。
- 交付与边界：报告/统计/日志在ignored `artifacts/trace-review-20261202-latest-rank4`。部署需更新安装并重启D重新capture，旧trace不作为新补丁验收；可显式设置INT8融合为1、FP8融合为0固定路径，但不得绕过native product-rounding能力检查。LightOp compact与DeepEP copy5原生缺口保持pending；无HCU，不宣称性能、真实接受或Graph已恢复。不提交、推送或改原始trace；导览仅同步记录，未执行截图/交互/窄屏验收。

## 2026-11-30 DSPARK 临时诊断代码清理

- 输入与目标：用户确认当前接受率和接受长度恢复正常，要求移除定位问题时插入的代码。该确认是用户现场反馈，不冒称本机重新执行 HCU 验收。工作树已有大量变更，保留既有功能及脏输入，不清理来源仓库、不提交或推送。
- 步骤与范围：先将涉及文件和 SHA256 清单保存到 ignored `artifacts/dspark-diagnostic-cleanup-20261130/before`，再移除临时 Markov/base、stage/FFN、KV、专家权重探针、三个离线分析模块及五份专用探针测试；删除入口 register、optional Hook 目标合同、worker prefill/decode、masked MoE core 与 CT 转换的采集调用，以及 sampler 的 `.item()`/`.tolist()` 诊断和 prefill 初始化日志。FlashMLA 仅移除 kernel-image 元数据捕获/日志包装，保留 backend 分发、BF16 支持和异常原样传播。
- 保留边界：草稿专家 `_skip_expert_location` 的 physical loader 修复及其 9 项回归保留；VP/Markov/量化/投影、KV 写入、EP/TP 处理、已有官方 observability 和用户选择的 Graph/folded/采样配置均未改动。官方和 adapter 源码未修改。收到的服务器启动包中 `SGLANG_DSPARK_DEBUG_DUMP=core,reqs` 属官方诊断开关，部署时应取消该 export；本仓当前 examples 没有此 export，未覆盖用户服务器脚本或历史压缩包。
- 文档与证据：当前配置页移除已退役变量说明，排障入口改为历史状态，Skill 参考移除旧采集操作；保留历史记录的当时验证语义、原始日志及快照。运行时包不再提供诊断模块，不执行旧 probe 命令；更新部署时应按实际安装方式更新插件，并重启 P/D 载入新代码，已有采样目录无需删除。
- 测试与限制：本次专项及仓库检查结果在下方补记。无 HCU/远程进程/完整模型，实际 Graph replay、清理后整模型生成与性能未本机验证。导览只同步文档，既有浏览器 host 不可用，本次未做截图/交互/窄屏验收，不以结构或 DOM 检查替代。
- 本次验证：CPU Torch venv + 官方 0.5.22，专家加载 9/9、decode 19/19、decode 优化/VP 13/13、草稿加载 6/6、上下文 3/3、EPD 19/19，共 69 项通过。sampler eager/capture 分支显式拒绝 `.item()`、`.tolist()`、`.cpu()` 同步读取仍通过；FlashMLA 参数透传及异常原样传播通过；VP 包含真实两进程 Gloo。首轮优化测试暴露既有注册 fixture 未包含 proposer 导出，补齐真实 proposer 导出后暴露目标合同漏列，已补记实际存在的两项 proposer Hook；未更改其运行时实现，原失败日志保留。AST 对比确认专家加载修复的两处函数体与清理前完全一致，扫描运行时代码未发现本轮临时诊断标记或引用残留。
- 仓库检查：L0 通过（675 个 Python、8 个 Skill）；系统 Python 全仓 unittest 135 项，5 failures、7 errors、13 skipped，涉及审计/等价性/重建/ledger 断言、Windows symlink 权限及缺少 sglang 等依赖；不能记作全仓通过，未执行撤销清理的基线重跑。完整日志保存在本次 artifacts。导览重建及 `--check`、相关差异空白检查通过；历史原始运行证据未修改。
- 后续测试清理：用户要求删除无用测试，在前述五份专用探针测试已归档移除的基础上，继续删除 `dsv41_decode_cpu.py` 中源自临时 FlashMLA 诊断包装、仅检查直接透传的用例；BF16 KV/掩码/Graph、EPD、VP 和专家加载错位回归仍保留。未修改运行时代码；本次清理前测试文件保存到 ignored `artifacts/dspark-test-cleanup-20261130`。CPU decode 18/18、L0 通过，导览重建/快照及相关 diff 检查通过；未重跑全仓或实机，前述全仓失败不记作本次通过。

## 2026-11-27 DSPARK CT 专家加载绕过 target 重排

- 输入与证据：用户提供 `dspark-expert-BOTvXLpC.tar.gz`，SHA256 `8b8cfb969c742926e31f487b47e4e3b33807496bf3b2afc74f3e95b9db1cd5e0`。只读 CPU 分析发现 stage 0/expert 7 的 W1、W3 packed 与两份 scale 哈希均对应历史 checkpoint 的 expert 88；stage 0/expert 87 与 stage 2/expert 11 的 loaded W13/W2 CT 整数已全为 0，offset-8 解码为 -8。四个专家的 loaded→converted 逐值一致。历史 checkpoint 哈希不冒充本次重读完整 checkpoint；本地没有完整模型。原包缺 live/FFN/stage 与 response/status，不能据此验收 GEMM 或接受率。
- 首次分歧：草稿 stage 已设置 `_skip_expert_location=True`，路由以 `is_nextn` 跳过 target 重排；官方 0.5.22 `FusedMoE.weight_loader` 仍无条件使用全局 target 专家位置表。保留官方 public/physical loader、真实 CT 切片与复制的 CPU 反例，在有非恒等全局表时复现错位，修复前 8 项测试出现 20 个失败子用例。
- 实现及归属：按 `hcu-plugin-triage` 定位后转 `hcu-plugin-dev`，仅在本插件新增 CT DeepEP/MegaMoE quant loader 闭包保存 layer，在实际加载时读取草稿标记并调用其已有 `_weight_loader_physical`；保留 EP 本地化、TP 切片、全局参数与 shared slot。未标记/target 保留传入的有效 loader（含合法前序包装），不修改全局 metadata。官方和 adapter 源码未修改，无新全局 Hook；现有 quant 构造入口与注册范围不变。
- 修改范围：`hcu_sglang/layers/quantization/slimquant_w4a8_marlin.py` 两处加载代码、`tests/runtime/dspark_expert_loading_cpu.py` 与本记录/导览。保留已有脏输入，不清理、不提交。ignored `artifacts/dspark-expert-loader-fix-20261127` 保存源匹配补丁脚本、直接 checkpoint 对拍及复测说明；运行中错误权重需通过重启 D 重新加载，不能以热改文件修复。
- 本次实际验证：Windows CPU Torch venv + 官方 0.5.22 源码，专家加载 9/9，专家探针 8/8，已有草稿加载 6/6、decode 20/20 通过。覆盖 EP8 各存储 rank、stage 0/2、TP2 的 W1/W3/W2 及 scale、非本地/无加载状态、global 参数、shared slot、target 有效 loader 调用和 metadata 不变，并执行草稿 stage 的真实标记设置时机。昂贵 decoder 构造为 fixture；未宣称完整模型构造或 GPU 数学通过。
- 仓库检查：L0 通过（688 个 Python、8 个 Skill）；系统 Python 全仓 unittest 135 项为 5 failures、7 errors、13 skipped，涉及审计/等价性/来源/ledger 断言、Windows symlink 权限及系统缺少 sglang 等依赖。本轮未移除修改重跑基线，不能认定这些全为既有失败。日志与前后反例均保存在本次结果目录。
- 交付检查：补丁脚本在隔离目录实际通过源匹配、备份、重复应用及来源漂移拒绝；直接 checkpoint CLI 的合成 safetensors/4 专家快照通过，篡改权重和缺失证据均返回失败。两个 Bash 脚本通过 Git Bash `-n`，真实 HTTP/服务流程未执行。导览重建、`--check` 与相关 diff 空白检查通过。输入插件 HEAD `f9145926f54c6d1945e0fe8cccaf5103ce362f27`、adapter HEAD `58c986d81a5f0079fbb5c895b81c6a5b69806c81`；两仓工作树未清理，官方 0.5.22 为无 Git 元数据的源码快照。
- 未验证项：无 HCU、完整 checkpoint 或远程进程访问；实际加载哈希复验、接受率恢复、Graph 和完整模型生成 pending。不得继续把独立 native 回放 no-kernel-image 称为已确认的接受率根因。导览只同步文档内容，浏览器 host 先前不可用，本次未执行截图/交互/窄屏验收，不以结构检查替代。

## 2026-10-26 V3 2026-10-26 实施与验证记录

> **用途**：记录 `plugin-v3-1026.txt` 指定输入下的插件开发、内嵌源码生成、HCU 逻辑对照及本轮验证。执行跨 2026-10-26 至 2026-10-27（Asia/Shanghai）。方法库保留 Skill、工具和记录，运行时代码位于独立 `output-code` 仓库。

> **当前交付**：以下 §1–7 保留各阶段快照；正式输出、最终验证和限制统一见 [§8](#2026-10-26-8-最终交付与需求验收)。

### 2026-10-26 1. 固定输入与产物

工作根目录以 `${BASE}` 表示；下表保留历史相对布局，不要求当前部署沿用。`${BASE}` 仅是历史位置标识，执行任务使用 [路径配置](configuration.md#1-当前工具的路径配置) 中的本地变量。

| 对象 | 路径及版本 | 状态与用途 |
|---|---|---|
| 社区输入 | `input-code/sglang`；`baa9befa381511cd4d56f83980951e5a45fffc6d` | 干净来源，提供当前框架和正式插件接口 |
| HCU 输入 | `input-code/sglang-das`；`15c7204b7a3b6edaa222cff80018d8e5f2b2ad0e` | 干净来源；较上轮增加 139 个文件改动 |
| 插件输出 | `output-code/sglang-plugin`；v0.3.1，`39038d5394c23e6b918e6e50911ee5292a1e4d34` | 独立包 `sglang_dcu_plugin`，入口 `dcu` |
| 回溯输出 | `output-code/sglang-das` | 由上述社区与插件两个干净输入生成，清单记录来源 SHA |
| 方法库 | `hcu-sglang-plugin` | 本文、Skill、抽取工具修正与验证记录 |
| 执行容器 | 历史验证容器 | Python 3.10.12；宿主 Python 3.6 不用于工具执行 |
| 证据目录 | `hcu-sglang-plugin/artifacts/v3-20261026` | 原始日志、资源准入、响应、哈希与逻辑对照，Git 忽略 |

开始执行时 `output-code` 不存在。插件起点从保留的源码快照恢复，运行时逐文件与历史 `45e67e0` wheel 一致，记录见 `baseline-recovery.json`；新仓库恢复提交为 `bb76e1b`，没有冒充恢复原仓库已移除的 Git 历史。历史验证结果没有计入本轮通过数量。

### 2026-10-26 2. 已实现模块与证据边界

| 模块 / 实现位置（插件仓库内） | 本轮建设内容 | 本轮证据与限制 |
|---|---|---|
| 注册与参数解析：`__init__.py`、`server_args*.py` | 保留正式入口，新增配置与通信目标，目标合同更新为 210 项 | 严格 loader 检查非空、预期集合、全量 apply、实际来源与三个 resolution seam；注册不代表所有分支均已执行 |
| V4.1 配置：`configs.py` | HCU Channel FP8 转为 compressed-tensors channel-weight / token-activation 配置，接在官方规范化入口之后 | 通过真实 `DeepseekV41Config` 构造入口；其他量化格式和非 HCU 保留基线。未运行完整 V4.1 模型 |
| 通信：`distributed.py` | HCU native all-reduce 在 Graph capture 中使用 copy-in，保留 disabled/shape 准入和非 capture 的有效基线 | CPU 分支断言及真实 TP4：每 rank 两个 Graph 分配，三轮按 rank 交叉选择重放；不外推 AITER Fabric、DP 模型或全部拓扑 |
| 方法抽取：`models/deepseek/**/methods` | 七个 V2/V4/NextN 构造函数显式绑定拥有类；修复八处二次常量限定 | 修复前八项执行失败，修复后通过；覆盖构造父类边界和 MHC norm 分支，不能替代整模型构造与生成 |
| 常量别名：`models/deepseek/hook_utils.py` | 覆盖前保存旧引用，仅刷新已存在的 DeepSeek 消费者别名；缺失属性不视为 `None` 别名 | 两项修复前失败 / 修复后通过；不向无关 vendor 模块注入属性 |
| JIT 原生资源：`jit_overlay` | 更新 `c1.cuh`、`c2.cuh`、`c_plan.cuh`、`fp4_indexer_rope.cuh`、`fp4_utils.cuh` | 283 个 native 文件及一项许可资源，共 284 项与当前 HCU / embedded 哈希一致。新增 FP4/压缩算子的完整数值验证未执行 |
| MiniMax 与层边界：`models/minimax_m2*`、`layers/layer_boundary.py` 等 | 保留 residual-stream 与 FFN 出口归约契约；没有重新引入旧生产者重复 all-reduce | 当前 CPU、GPU 与本轮 TP4 服务结果。该兼容实现与历史 fork 文本可不同，需按最终输出与归约所有权比较 |
| 内嵌集成 | 复制 442 个 plugin 文件，注入官方 bootstrap、loader、依赖、许可及 package-data | 448 项生成清单通过；SGLang 入口 bootstrap 替代外部 `usercustomize.py`，属于显式集成差异 |

### 2026-10-26 3. 故障复现与工具修正

#### 2026-10-26 3.1 常量重写与类闭包

旧正则先把 `_is_hcu` 改成 `C._is_hcu`，又在下一轮替换 `_is_hcu`，产生 `C.C._is_hcu`。类方法抽成普通函数后，原来的 `super()` 也失去隐式 `__class__` 闭包。仅检查 AST、注册和 apply 均无法发现这些执行错误。

当前 [方法同步工具](../tools/sync_deepseek_methods.py) 根据 AST Name 的 UTF-8 字节位置修改引用：不改变属性名、字符串和注释；重复执行不会再次限定；遇到本地同名变量拒绝猜测。构造方法使用明确拥有类和 receiver；保留普通装饰器，遇到 classmethod/staticmethod/property 描述符时要求先声明绑定契约。该改进不代表历史抽取 profile 已适配当前 HCU 的类拆分，`--check` 仍需完整预检。

回归包括真实函数执行、父类调用、重复变换、中文文本偏移、局部变量冲突、装饰器行为以及来源符号漂移时不写输出。方法库完整门禁结果单独记录，不计入插件测试数。

#### 2026-10-26 3.2 预导入别名

旧 patcher 先修改 owner 常量，再调用传播函数；传播函数读到的已是新对象，因而跳过旧消费者。修正后先捕获旧值并限制作用域，只更新明确存在、仍引用旧对象的 DeepSeek 消费者。测试同时检查无关模块和缺失属性，避免修复变成全局副作用。

#### 2026-10-26 3.3 执行身份

容器 root 执行只读 Git 审计时触发仓库所有权检查。审计、源码构建及回溯改由源码 UID 执行；运行服务沿用容器已有合法设备用户。未修改全局 Git safe.directory、HOME、系统 Rust 或设备权限。

### 2026-10-26 4. 源码、内嵌与 HCU 逻辑对照

本轮执行了三个不同层次的比较，原始结果为 `fork-logic-comparison.json`：

1. **产物保真**：442 个内嵌插件文件逐字节等于本轮插件；448 项生成清单核验通过。启动集成使用生成器定义的 bootstrap 映射，不能把不生成全局 `usercustomize.py` 误报为丢文件，也不能忽略入口顺序。
2. **来源保真**：284 项 JIT 资源逐项比较当前 HCU、插件、embedded 三方；Channel FP8 转换 helper 的 AST 与当前 HCU 相同。
3. **行为与版本差异**：检查整个 `python/sglang` 当前树，社区与 HCU 有 1206 项内容不同、387 项 HCU 独有、20 项社区独有。抽查的 24 个方法中，21 项需要适配/陈旧行为复核，3 项源拥有类或方法已变更。不能把文件名、签名、AST 相似或 210 个目标全部 apply 当成整个 fork 逻辑等价。

**对照结论：本轮交付形态和明确验证的契约已有证据；整个 HCU fork 的全逻辑等价尚未证明。** 当前 HCU 的 CP LayerSplit 全链路、候选/分页 FP4 索引、PD/DSpark 辅助状态、V4.1 中间 chunk decoder、EnGram、W4A8/DeepEP，以及 AOT `rope_fp4` 构建导出没有在本轮形成完整运行验收。这些能力不得标记为已迁移或已验证。

对旧源码差异的处理遵循当前 caller/consumer 契约。例如 MiniMax 的框架 `FfnExit` 已负责归约，保留 fork 旧生产者归约会重复求和；此处应保留有回归与服务证据的适配差异，不能为了文本相等恢复旧操作。

### 2026-10-26 5. 验证矩阵

| 检查 | 插件形态 | 内嵌形态 | 原始证据 |
|---|---|---|---|
| CPU 与契约 | 304 passed / 8 skipped | 304 passed / 8 skipped | `plugin-cpu-final.log`、`embedded-cpu.log` |
| 严格加载 | 210/210，三个 resolution seam | 210/210，屏蔽外部入口 | `plugin-runtime-final.json`、`embedded-runtime.json` |
| 单设备 GPU / Graph | 8 passed | 8 passed | `plugin-gpu-final.log`、`embedded-gpu.log` |
| TP4 native collective Graph | 四 rank × 三轮通过 | 四 rank × 三轮通过 | `plugin-collective-graph-final/rank-*.json`、`embedded-collective-graph/rank-*.json` |
| MiniMax TP4 服务 | health 200；`2、2、Paris`；正常 stop；自有进程清理 | health 200；`2、2、Paris`；正常 stop；自有进程清理 | `*-service-attempt1/*-service-result.json` 与原始响应 |
| 方法库门禁 | L0 通过；45 项工具单测通过 | 同一方法库，不重复计数 | `method-l0-final.json`、`method-tests-final.log` |

原始配方为上级 `minimax-debug/d.sh`；本轮按已有授权使用物理 4–7 卡 TP4，仅修改 TP 数和 NUMA 列表，保留 FA3、FP8 权重/KV、Graph、context 131072、chunk/prefill 和服务端口。`recipe-manifest.json` 保存原文与派生脚本哈希、精确差异及可见设备映射。

确定性响应通过 [响应校验工具](../tools/validate_generation_response.py) 校验实际模型、完整最终答案、正常 stop 和控制字符。该 checkpoint 在本次响应 content 中返回闭合前导 think 段，使用本次明确允许的 `allow_think_prefix`，未将 `enable_thinking=False` 宣称为全局停用思考的保证。重复请求记为 repeat，不作为 cache hit 证据；本轮不宣称 TP8、数据集精度或性能已通过。

### 2026-10-26 6. 复现与 Skill 入口

- 三方输入/差异审计：按 [迁移指南](migration.md) 调用 [迁移 Skill](../skills/sglang-hcu-plugin-migration/SKILL.md)，固定本轮 SHA 后生成新的审计和台账。
- 修改能力或抽取方法：按 [插件开发指南](plugins.md) 调用 [开发 Skill](../skills/hcu-plugin-dev/SKILL.md)，先保留真实构造、装饰器、状态与出口边界，再执行对应回归。
- 生成新 embedded：按 [回溯指南](backtracking.md) 调用 [回溯 Skill](../skills/hcu-plugin-backtrack/SKILL.md)。两个生成输入为 official/plugin；提供的 HCU 输入用于独立逻辑对照，不替换生成来源。
- 安装交付：按 [安装指南](installation.md) 使用已有源代码或 wheel，先验证实际解释器和模块来源，再运行目标服务。

证据脚本在本轮 ignored artifacts 中固定路径与 profile，只作为可复现实验记录；未来版本按对应操作指南重新固定输入和执行范围，不复用本页通过状态。

### 2026-10-26 7. 逻辑对齐后续工作

以下保留 v0.3.1 起的检查点与后续开发过程；各阶段的 pending 状态按当时范围解释，当前需求验收见 §8。完整 HCU fork 的所有模型与分支等价不属于这些局部通过结论。

后续开发位于独立的 `output-code/.sglang-plugin-v3-parity`（分支 `v3-hcu-parity`），以本页插件提交为起点。初始提交 `f2394ab` 迁移了 CP LayerSplit 的十个模块及分页/状态/描述符回归；后续 `0.3.2.dev1` 已接入父池、容量预算、工厂和握手规范化，进展见 §7.2。完整模型前向与 PD 网络字节传输尚未闭合，不能标记为可启用的完整 LayerSplit 服务。


#### 2026-10-26 7.1 CP 索引重排的设备准入修复

候选第二次局部回归为 23 项通过、1 项失败：HCU 主机上的 CPU 张量进入 LightOP 的 device-only remap，报 `indices must be device int32 or int64`。设备能力与输入 tensor 的实际设备不是同一个条件；当前候选同时检查 HCU 与 `indices.is_cuda`，CPU 张量使用原 PyTorch 路径。

修复后，候选局部测试为 **32 passed / 136 subtests passed**，证据 `cp-layer-split-candidate-attempt3.log`。新增对照包含真实 LightOP 的 int32/int64、乱序页、静态负值 padding、缺页、负 token ID，以及三轮变输入 Graph 重放；CPU 路径另检查不导入设备专用依赖。状态机测试中的部分边界沿用 HCU 的 AST 节点提取方式，不能代替完整模块导入、pool 构造或模型运行。方法来源及适配哈希在候选 `source-provenance.json`，能力接线状态在 `PARITY-CANDIDATE.md`。


#### 2026-10-26 7.2 CP 父池、容量与握手接线

候选 `0.3.2.dev1` 的实现提交为 `fe45284b9f17e0fde572d72a0751e9b8cddebb56`，显式 GPU 测试准入提交为 `1f1ff9d75d0857e5914b8fa328bce8acafd9cf87`。与最初仅搬迁模块的检查点相比，本次保留当前 HCU 的完整缓存池类，复用 AST 相同的官方值类型和独立 unified pool，通过正式 class REPLACE 接入五个缓存池类。同步迁移 DSV4 预算器、CP 工厂、容量 MIN 及 DSpark 全局描述符规范化。原有六个局部池 Hook 由一致的池构造/状态契约替代，候选的 HCU 目标集合变为 214 项。

声明的父池、INT8 helper、masked store、预算类、工厂及握手共 37 个类/函数节点，在明确 namespace 和插件进程选项映射后与当前 HCU AST 一致，证据 `hcu-pool-source-comparison.json`。该对照覆盖声明的节点与复用边界，不能替代其余模型/网络链路审阅。

本次增加了真实父池和四个 CP rank 的构造、公共工厂、分配缓冲与传输描述符、masked BF16 Graph，以及 packed FP4 threshold / RNE 舍入和变位置 Graph 读写。四卡验证使用真实 PyNCCL、真实 `ServerArgs` 投影和池分配，覆盖三轮 SWA/低压缩比 KV、非 owner 未预取拒绝、空查询 rank 参与、共享 staging 重用、容量最小值和真实分片/未分片池握手；没有启动 DeepSeek 模型引擎。

| 检查 | 候选源码 | 候选内嵌 | 原始证据 |
|---|---|---|---|
| 原有 CPU 回归 | 304 passed | 本阶段未重复全量 CPU；按改动执行下列池/设备验证 | `cp-parent-baseline-cpu.log` |
| CP CPU 合约 | 40 passed / 1 skipped，138 subtests；排除 11 个 GPU 用例 | 局部合约 38 passed / 2 skipped，2 subtests；排除读取候选源码的 AST 测试，包含实际池和设备边界 | `candidate-cp-cpu-final.log`、`candidate-embedded-cp-contracts.log` |
| 显式 GPU lane | 18 passed / 1 skipped | 18 passed / 1 skipped | `candidate-gpu-optin-final.log`、`candidate-embedded-gpu-optin-final.log` |
| CP4 真实池/通信 | 四 rank 全部通过 | 四 rank 全部通过 | `cp-tp4-pool-attempt2/rank-*.json`、`candidate-embedded-tp4-pool/rank-*.json` |
| 严格加载 | 214/214，正确源码来源 | 214/214，屏蔽外部入口并固定内嵌来源 | `candidate-pool-runtime-final.json`、`candidate-embedded-runtime.json` |

GPU lane 包含原有八项和新增十项实际通过用例。最初未设置 opt-in 的原有 GPU 运行仅产生八项 skip，该日志不计通过；随后明确设置 `HCU_PLUGIN_RUN_GPU_TESTS=1` 执行。CPU 与内嵌局部 lane 范围不同，不按通过数直接比较覆盖率。

回溯产物位于 `output-code/.sglang-das-v3-parity`，由干净候选和官方两输入生成。466 项清单核验通过，含 460 个插件文件。内嵌检查屏蔽外部入口，并确认 SGLang 与插件模块均来自该输出树。AST 提取测试若通过测试路径定位候选源码，就不能计作 embedded 覆盖；因此内嵌局部回归排除了这类测试，另以实际导入、构造和设备行为验收。

首轮 CP4 失败是验证器误把 PyNCCL 初始化后的默认 `disabled=True` 当作不可用。直接探针确认 RCCL 2.22.3 与基础符号正常；当前先验证 `available`，再在 `change_state(enable=True)` 作用域内断言真实归约数值，随后执行池广播。初始失败日志保留，没有把跳过 collective 当作通过。

两项 INT8 池用例要求源实现支持的 gfx936；当前节点为 gfx938，按 gate 跳过。此处不声明该特性已在本节点验证。候选 wheel 已构建并核对 460 个插件文件及新增 provenance 资源；尚未把它作为隔离 wheel 安装形态运行，不计作 wheel 运行验收。

CP 父池阶段结束时仍待完成正式启用入口、模型 prefetch/write/read 消费者、prefill/decode 描述符生产、Mooncake 追加字段及匹配复制和 DSpark 辅助状态。后续 PD 协议进展见 §7.3；整体集成完成后再合入正式输出并重新验收服务。`HCU_PLUGIN_CP_CACHE_LAYER_SPLIT` 目前仅供候选池/通信契约使用，不是完整模型能力承诺。


#### 2026-10-26 7.3 PD 描述符生产、协商与复制

候选升级为 `0.3.2.dev2`，提交 `f9a838c0de11e369bee70125c9703d06636c6763`，仍位于独立 `output-code/.sglang-plugin-v3-parity`。本阶段从公开 `setup_state_kv_args` 补齐 V4 描述符生产，将 CP 拓扑、KV 布局、类型信息接入 HTTP bootstrap，连接 decode 真实 receiver 构造、ZMQ 注册与 prefill peer 发布。注册消息保留旧 0–19 字段（ZMQ 帧），20/21/22 分别追加 state formats、state types 和 V4 描述符；短旧消息仍可解析。

复制入口按照 `(family, global layer)` 匹配指针和每项字节跨度。对来源实现保留的两处问题，本次补充了失败反例与适配：

- 描述符合法但目标顺序不同，位置式 stride 前检可能先返回 `-1`；函数级四项反例覆盖未缓存 verdict、单批/分批/线程路径。现在描述符路径由身份匹配检查 ABI，位置式检查继续用于原有路径。
- 状态组件已按类型和重复次序解析目标组件，目标描述符却仍用原索引；一项重排反例在修复前拒绝合法布局。现在指针、长度、索引与描述符都沿解析后的目标组件读取。

peer 发布前检查描述符与指针/stride 数量、二进制字段与 JSON 中 KV 大小的一致性；坏的重新注册会撤销旧有效 verdict。上游 worker 保留原控制流，只增加其当前注册快照的描述符参数，保证与该次指针列表一致，未改成重新读取可变 peer 表。

32 个 HCU 来源节点及一个上游 worker 调用适配完成明确映射后的 AST 对照，包含 async HTTP handler、classmethod 恢复、显式 super owner、文档字符串缩进及上述功能修复。`pd/pd-source-comparison.json` 和插件内 `disagg/source-provenance.json` 保存范围与哈希。该结论不覆盖未迁移模型及流式状态分支。

| 验证 | 源码形态 | 内嵌形态 | 证据（本轮 artifacts 下） |
|---|---|---|---|
| CPU 基础与合约 | 369 passed / 1 skipped；11 GPU deselected，138 subtests | 本阶段按 PD 改动面验证下列项 | `pd/full-cpu-attempt1.log` |
| 新增写入 drain / 公开链路 | 3 passed（2 个 drain、1 个隔离公开入口） | PD 单测及公开链路共 28 passed | `pd/drain-public-integration.log`、`pd/embedded-contracts.log` |
| 严格加载 | 241/241，正确来源 | 241/241，外部入口屏蔽 | `pd/runtime-final.json`、`pd/embedded-runtime.json` |
| 原生 Mooncake TCP 公开链路 | 通过 | 通过 | `pd/native-public-path-final.json`、`pd/embedded-native-public.json` |
| 显式 GPU lane | 18 passed / 1 skipped | 18 passed / 1 skipped | `pd/gpu-optin.log`、`pd/embedded-gpu.log` |

公开链路采用真实 CPU 池分配、HTTP/ZMQ 协商、真实 receiver 构造和原生 Mooncake TCP session / memory registration。通过公开 KV 与状态发送方法后，逐字节比较目标缓冲，包括未应写入区域。独立的有界 CPU engine 模式保留作回归，它与原生 TCP 证据分开记录；两者均明确不是模型服务或 RDMA 硬件验收。恢复旧 peer 前检的正常顺序组合对照也通过，因此不将函数级失败反例描述为所有基线调用都会失败。

新增写入完成测试覆盖一个 future 异常或返回错误、另一写入仍在执行的情况：确认 helper 等待已启动写入结束后才返回或抛出，防止提前释放 buffer。CPU 失败处理证据不等同于完整流式源事件/ACK 生命周期已闭合。

回溯使用干净的官方 `baa9befa...` 与候选 `f9a838c...` 两个输入，475 项清单核验通过，其中 469 个插件文件；证据 `pd/embedded-manifest-verify.json`。内嵌加载屏蔽外部入口，原生 TCP 验证器同时固定 SGLang 与插件的实际导入根路径。

已验证的 v0.3.1 主输出与其 448 项生成清单保留。本阶段没有把新候选的协议/设备结果写成重新通过 MiniMax 模型服务。

下一阶段仍需模型 prefetch/write/read 消费者、DSpark hidden-state 流式生产与 ACK、source event / 在途 buffer 生命周期、候选索引/稀疏 prefill、W4A8/DeepEP 和其余模型 caller 差异。整体目标仍在进行，不将本阶段协议路径通过写作完整 HCU fork 等价。


#### 2026-10-26 7.4 MQA 类图、缓存读取与原生边界

候选 `0.3.2.dev3` 的实现提交为 `5b182d7f8e39cd1637ca2c10bafb033c9e619911`。从当前 HCU 保留完整 `MqaAttentionBase`、`MQALayer` 与 `DSparkAttention` 类，替代四个旧 MQA 方法 Hook；DSpark 显式继承候选基类，避免仅更新模块别名仍留下旧继承关系。后端新增 metadata prepare、tail reset、普通/sparse-prefill 缓存读取及原生 FlashMLA 接口，HCU 严格目标集合为 246 项。

实际池与 ForwardContext 回归覆盖 CP 空查询的 prepare→SWA/extra prefetch→wait→返回顺序；旧 forward 在同一边界的反例为 1 failed / 1 passed，保留于 `attention/empty-cp-before.log`。普通 attention 的页索引和 sparse-prefill 独立 flat indices 分别重映射，检查共享 metadata 未被改写。昂贵计算和通信载荷可替换，但不绕过决定调用顺序的控制流。

真实 GPU 验证中发现并修复三项问题：

- 独立无 residual 的 RMS 进入当前环境缺少的 vLLM `_C.rms_norm`；HCU 设备路径改用实际可用 LightOp，连续/非连续输入及变输入 Graph 有独立参考。原 residual 和 batch-invariant 路径按现有契约保留。
- overlay 哈希和 extra include 正确，但 loader 的 `DEFAULT_INCLUDE + extra` 使官方同名头文件仍优先，真实 JIT 报缺少 HIP warp 宏。注册时在 BuildSpec 冻结前调整共享默认列表的有效优先级，验证引用、幂等和非 HCU 分支；没有修改输入源码或全局工具链。
- 当前 FlashMLA dtype matcher 拒绝 FP8 FNUZ typed carrier；在 HCU native 入参边界使用 uint8 view，保持 pointer、shape、stride 与 bytes。BF16 和非 HCU 保持各自载体。

24 个来源节点/构造器后缀、9 个实际复用的官方 HIP helper 完成限定 AST 对照，证据 `attention/source-comparison.json`；插件内 `models/deepseek/current_v4/source-provenance.json` 记录源/目标哈希、装饰器映射、carrier 适配及命名空间边界。构造器沿官方初始化后追加 HCU 选项，不把整个 HCU 后端构造器标记为搬迁完成。

小型 MQA 使用真实 GPU 权重、norm、RoPE、KV store、FlashMLA 和输出投影，分别执行 FP8 与 BF16 gather。Q 对独立 PyTorch 参考、输出对直接原生 attention 加独立投影参考均为最大差值 0。backend metadata 由显式 fixture 提供；这不是完整模型引擎，也不是原生 attention 算法的独立 FP32 精度证明。

当前回溯由干净官方与 `5b182d7...` 两输入生成，482 项清单通过，其中 476 个插件文件。wheel 的全部 476 个插件文件与候选逐字节一致，含新 provenance；wheel 资源验证不计作隔离安装运行验证。验证结果及边界如下表。

| 验证 | 候选源码 | 候选内嵌 | 证据（本轮 artifacts 下） |
|---|---|---|---|
| CPU 基础与合约 | 384 passed / 1 skipped，16 GPU deselected，138 subtests | attention 与 CP 导入/构造合约 40 passed / 1 skipped，16 GPU deselected，2 subtests；排除从候选测试路径读源码的 AST 用例 | `attention/full-cpu-corrected.log`、`attention/embedded-contracts.log` |
| 严格加载 | 246/246 | 246/246，屏蔽外部入口 | `attention/runtime-final.json`、`attention/embedded-runtime.json` |
| 显式 GPU / Graph | 23 passed / 1 skipped | 23 passed / 1 skipped | `attention/gpu-regression.log`、`attention/embedded-gpu-attempt2.log` |
| 小型 MQA FP8 / BF16 gather | 两种模式均通过 | 两种模式均通过，实际后端来自内嵌树 | `attention/mqa-gpu-attempt5.json`、`attention/mqa-bf16-gpu.json`、`attention/embedded-mqa-*.json` |

GPU lane 新增 packed KV/upconvert、变选择与长度 Graph、超过 int32 的 4GiB output stride，以及独立 RMS；gfx936 专用 INT8 用例在当前 gfx938 继续跳过。首次 CPU 回归的唯一失败是旧注册测试同时要求并禁止 class REPLACE，修正为按平台检查目标集合后全量通过。

内嵌 GPU 首轮为 22 passed / 1 failed / 1 skipped：MiniMax 测试的 PyTorch 参考在 `hipblasCreate` 报分配失败。该例隔离运行通过，同一完整 GPU 组重跑为 23 passed / 1 skipped；未改生产代码，也未确定首次失败的根因，保留 `attention/embedded-gpu.log` 与 `attention/embedded-router-isolated.log`。

完整 CP compressor/indexer、DecoderReplayTail runner/模型循环、DSpark streaming source-event/ACK、W4A8/DeepEP 和完整 DeepSeek 服务仍待集成。本阶段不替换原 v0.3.1 主输出，也未将局部 attention 结果记作重新通过 MiniMax 服务。相关经验与开发 Skill 使用方式见 [类图与空查询](development-methodology.md#14-attention-类图与空查询通信顺序)、[JIT 头文件](development-methodology.md#15-jit-实际头文件优先级) 和 [原生接口](development-methodology.md#16-原生算子-provider-与-fp8-carrier)。


本阶段保留性审计还发现官方索引文件 SHA 从 `606b51f2...` 变为 `acca1b00...`，mtime 对应回溯来源检查；HEAD 和源码工作区均未变，当前 index tree 与 HEAD tree 同为 `27762040...`，暂存 diff 为空。原始索引字节未备份，故不声称原索引字节保持不变，细节见 `attention/official-index-refresh.json`。生成器现对子进程设置 `GIT_OPTIONAL_LOCKS=0`，新增真实双来源 mtime 反例；旧实现两项子检查失败，修复后方法工具 46 项单测通过。后续实际回溯再次检查前后输入索引哈希，结果保存在 `attention/index-preservation-regeneration.json`。这一修复不修改插件实现，内嵌运行结论仍限定于已核验的相同产物字节。


#### 2026-10-26 7.5 低压缩比缓存的持久写入边界

候选 `0.3.2.dev4` 已提交为 `02e11c96418310bd3a69fcdfc606c988aea29791`：正式接入 C1/C2 decode、C2 prefill 的 Python wrapper 与 backend `_low_ratio_compress_fused`，新增四个目标，HCU 合同总数为 250。该调用点使用 `get_extra_key_buffer_for_write`，不再把读取用紧凑 staging 当持久 KV；非 owner 取得 None，由 Python 零页载体与既有 native no-store 分支配合，继续计算 latent、维护 C2 ring 并发布复制的索引 K。

7 个 HCU 来源函数完成 AST 对照，仅调整模块级相对 import 路径；使用的 `c1.cuh`、`c2.cuh` 与固定 HCU 来源逐字节一致。证据为 `compressor/source-comparison.json` 和插件内 `compressor-provenance.json`，不动态导入 fork。

反例分为两层：旧 wrapper 的三个无主 KV 场景在 `.view` 处失败；旧 backend 的六个池边界对照为 3 failed / 3 passed，失败均为非 owner 错把读 staging 传作写目标。新的六个真实 CP 池边界均通过，断言 no-store 的同时仍发布索引 latent，且共享 staging 字节不变。首版测试误以为读 getter 在所有阶段均应抛错，改为按实际池生命周期验证写入所有权，没有为迎合测试修改生产池行为。

原生六项 GPU 验证覆盖 C1、C2 decode、C2 prefill 的 owner/no-store，每项三轮变输入 Graph；对照独立 PyTorch latent 与 pair-state 参考，另检查 V4 页内 payload、scale 和保留区的写入范围。正式 loader 的函数 REPLACE 使用 `functools.wraps` 保留原 metadata，首次 provider 断言因把 `__module__` 当实现来源而失败；后续从正式公开函数调用验证实际行为，由严格加载报告核对目标。

| 验证 | 源码形态 | 内嵌形态 | 证据（本轮 artifacts 下） |
|---|---|---|---|
| CPU | 390 passed / 1 skipped，22 GPU deselected，138 subtests | 本阶段按 attention/写入改动验证，18 passed，11 GPU deselected | `compressor/full-cpu.log`、`compressor/embedded-contracts.log` |
| 严格加载 | 250/250 | 250/250，屏蔽外部入口且固定内嵌来源 | `compressor/runtime-final.json`、`compressor/embedded-runtime.json` |
| 显式 GPU / Graph | 29 passed / 1 skipped | 29 passed / 1 skipped | `compressor/gpu-full.log`、`compressor/embedded-gpu.log` |

回溯的 485 项文件哈希通过，包含 479 个插件文件；输入索引前后相同，见 `compressor/index-preservation-reconstruction.json`。wheel 内全部 479 个插件文件与当前候选相同，含新增来源记录；仅做资源核验，尚未作隔离 wheel 运行验收。

完整 CP query-lens、candidate/top-k indexer、模型循环和流式 ACK 生命周期仍待集成；本节不构成完整 CP 模型服务声明。新增经验与开发 Skill 的检查入口见 [持久写入边界案例](development-methodology.md#18-缓存读取-staging-与持久写入目标)。


#### 2026-10-26 7.6 完整后端依赖图与 CP 入口集成

候选进入 `0.3.2.dev5`，在此前逐方法接线后改为完整 `DeepseekV4AttnBackend` 类及相关 metadata、C1/C2/C4 indexer、compressor、候选与 CP strategy 依赖图。固定 HCU 来源的 42 个模块共 482 个顶层类/函数节点、9 个额外桥接函数节点完成声明映射后的 AST 对照；`backend/source-comparison.json` 与插件内 `hcu_backend/source-provenance.json` 分开记录原始哈希、导入路由、来源缺口和有意修正。旧后端成员 Hook 已退出，避免 class REPLACE 后再由旧方法覆盖。新增状态与 API 后 HCU 严格目标集合为 363 项。

新增十个 ForwardBatch 字段采用继承官方记录的 dataclass 声明，保留原有方法，使构造、复制及 pickle 保留新增状态。ServerArgs 继续使用固定官方 schema；`--enable-cp-cache-layer-split`（别名 `--hcu-cp-cache-layer-split`）和 `--disable-cp-cache-layer-split` 转为进程选项并由 worker 继承。CLI 解析及完整 ModelConfig 派生分别验证，不将仅解析成功当作运行时配置完整。

正式启用检查复用当前 HCU LayerSplit 约束：DeepSeek V4.1、compression ratio 0/1/2、prefill PD、interleave CP、CP>1、PP1、Mooncake 与 Compressor V2，且 prefill Graph disabled。HiSparse/HiCache、encoder SWA replay、单独 staging transport、Q8 sparse prefill 和不支持的 speculative 组合仍被拒绝。这些是来源的支持边界，不为通过测试删除约束。

本阶段复现并处理以下数据接口问题：

- Torch 候选源在宽度 259 时给出未对齐 FP32 行，原生 selector 拒绝。对齐 carrier 仅在该 caller 准备，低层 selector 的非法 dtype/offset/stride 拒绝保持不变；三种布局的变输入 Graph 与独立 mask/ID oracle 验证实际 copy 和只读合同。
- legacy/interleave 的 Python list/tuple 被当成 Tensor 使用 range 高级索引；interleave 四 rank 的反例均失败，修复为 slice 后通过，Tensor 路径保持来源行为。

BF16 KV 对照还复现旧 compressor Hook 读取环境变量的接口错误：代码导入 `environ` 模块，却按 `envs` 对象访问 descriptor，旧单测又向错误模块添加虚构属性。Hook 改为读取实际 `envs`，两项回归改为注册实际 descriptor 并通过环境变量驱动分支；CPU 两项通过后继续执行真实 BF16 设备复验，见 [配置对象案例](development-methodology.md#22-环境变量对象与测试替身的接口一致性)。

输入 HCU 源码还保留 graph selector 对缺失 `glm5_next` 模块的无条件 HCU 导入，节点工作区与固定 HEAD 均确认文件不存在。候选移除该失效分支并保留可用模型的官方选择行为；该条作为来源缺口记录，不声明迁移了 GLM5Next HCU 优化。

真实 GPU 层链路采用实际 pool、SWA allocator、声明的 ForwardBatch、公共 metadata 初始化与两层随机权重 MQA。验证包括 ratio 1、ratio 2、264-token 候选源/消费者，以及 1030-token 跨页 top-k（从 1025 个历史位置选择 512 项）。确认命中原生 dense logits、候选 logits 与 paged sparse consumer；原生评分对同一 packed K 的独立 FP32 运算，输出对 FP32 评分的参考路径，已执行场景最终输出最大差为 0。该参考不构成独立 FP32 attention 算法或模型准确率验证。

真实四 rank 使用公开模型并行初始化，新增第二个 CP communicator 沿来源分区创建；验证 equal/variable all-to-all、peer 零计数、整 rank 空输入/空接收、两个通信器的双 stream 归约及销毁。`backend/collectives-tp4/rank-*.json` 保存逐 rank 结果；不是模型引擎或 RDMA 传输验收。

| 验证 | 源码形态 | 内嵌形态 | 证据（本轮 artifacts 下） |
|---|---|---|---|
| CPU 基础与合约 | 最后完整回归 425 passed / 1 skipped，147 subtests；配置对象 2 passed；池视图相关 37 passed | 65 passed，9 subtests | `backend/full-cpu-final.log`、`backend/bf16-view-after.log`、`backend/embedded-contracts-final.log` |
| 严格加载 | 363/363 passed | 363/363 passed | `backend/runtime-final.json` |
| GPU / Graph | 37 passed / 1 skipped，13 subtests | 待记录 | `backend/gpu-regression-attempt1.log` |
| 实际 allocator / metadata / MQA | ratio 1/2、候选/paged consumer、跨页 top-k 均通过 | 待记录 | `backend/gpu-public-*.json` |
| CP4 独立通信器与交换 | 四 rank 均通过 | 待记录 | `backend/collectives-tp4/rank-*.json` |
| CP4 完整后端/层链路 | FP8；显式匹配批次参考，四 rank 最大差 0 | BF16；四 rank 最大差 0，实际来源为内嵌目录 | `backend/cp-mqa-tp4-*` |

新增的完整模型配置与四卡层探针暴露了合成 HF fixture 缺失 `sliding_window` / `index_head_dim`；补齐实际 ModelConfig 所需字段后再验证，不修改生产代码绕过配置派生。原始失败与每轮后续结果均保留。

设备验证前按已有授权释放了 `debug_lzg` 在物理 4–7 卡的四个调优进程，核对 cmdline、容器与进程 start-time 后发送 SIGTERM；保留该容器在前四卡的服务。`backend/stopped-tuners.json` 和设备/PID 快照记录实际范围，未将整容器停止记作执行结果。

本阶段仍未宣称完整 decoder/model loop、DSpark streaming source-event/ACK、W4A8/DeepEP、AOT FP4 或完整 HCU fork 等价。最终集成后仍须生成正式输出并重验原 MiniMax 配方。当前使用方法按 [插件开发指南](plugins.md#使用-skill-开发插件能力) 调用开发 Skill，选择 [前向记录](development-methodology.md#19-前向批次-schema-与复制生命周期)、[评分行对齐](development-methodology.md#20-候选评分的行对齐与消费边界) 或 [序列分片](development-methodology.md#21-python-序列分片与-tensor-高级索引) 对应回归，历史案例不构成全部任务的固定检查清单。

候选后端集成提交为 `19ec9e554a0cc27ab112bc143ba205f278692f46`。本次生成包含 532 个插件文件、538 项清单文件，逐项哈希核验通过；生成前后两个来源的索引字节哈希保持不变。wheel 的 532 个插件文件逐字节相符；尚未执行隔离 wheel 运行验收。

CP4 与单卡原生完整批次的对照仍未通过原数值阈值（`rtol=0.02`、`atol=0.003`）：四层最大绝对差约 0.01733。首层 Q 与单卡输入相同，首层注意力输出已有差异；该结果不能写成完整 CP 模型验收通过。关闭参考 compressor 融合后偏差未消失，继续检查实际原生输入与独立数学参考。相关原始失败保存在 `backend/cp-mqa-tp4-*.log`。

网络恢复后，后四卡被其他用户容器的 TP8 MiniMax 服务占用。按已有授权尝试停止容器，但节点权限以创建者不是当前执行用户而拒绝，未绕过权限或记录为停止成功。随后诊断在每卡约 7.6–8.0 GB 剩余显存下执行，探针设置约 3.9 GB 的 PyTorch 单进程分配上限；这不是设备空闲或独占的声明，也不构成性能测试。完整服务复验与需要较大显存的 GPU 回归仍需满足资源条件。

首层原生输入捕获与独立对照已完成：15 个查询的 Q、解码 KV 集合和 FP32 数学输出一致（`backend/cp-native-input-comparison.json`）。单卡重放相同输入时，完整批次与 CP 批次形状原生输出差为 0.0078125，按相同批次形状执行则与 CP 输出差为 0（`backend/native-shape-replay.json`）。验证器新增显式 `--match-reference-native-batch`，用于隔离这一因素；完整批次结果与匹配批次结果分别记录，未修改原阈值或生产注意力实现。见 [数值参考案例](development-methodology.md#23-原生计算批次形状与数值参考)。

BF16 设备复验在修复配置读取后进一步暴露 SWA 视图的单位错误：父池 getter 继承了来源中 packed FP8 的 584 字节宽度，但实际 BF16 分配的最后轴应为 512 个元素。修复前，真实父池及四个 CP rank 的五项 BF16 consumer view 均失败，五项 FP8 对照通过；修复后后端与父池合计 37 项 CPU 测试通过。该来源修正保留 FP8 和 uniform-FP8 行为，单独保存为 `backend/bf16-view-source-comparison.json`，不纳入 42 个后端模块原样映射的声明。修复提交 `afc6205dd1a0f1979cfab9bf1f3272d2db14f46c`，前一个验证器提交为 `6db84b4f27ce0c1da1a4068c6d3633f724b02032`。

最终内嵌 BF16 四卡复验通过：`backend/embedded-cp-mqa-tp4-bf16/rank-*.json` 四项均为 passed，四层 Q、注意力输出和最终层输出与参考逐元素一致，最大差为 0；实际 SGLang/plugin 路径均位于候选内嵌目录。使用显式匹配原生批次形状及 Torch compressor 参考；本次 BF16 逐层完整原生批次与匹配批次的差也均为 0。该结果限定于真实 allocator、metadata、CP 池与小型随机权重 MQA 层链路，不是完整模型引擎或 PD 服务验收。内嵌 CPU 最终回归为 65 passed、9 subtests；源池相关回归为 37 passed。

本检查点最终候选为 `afc6205dd1a0f1979cfab9bf1f3272d2db14f46c`，由该干净提交重新生成内嵌源码并重建 wheel。方法库仅保存文档、Skill 和工具，未放入运行时包；原 v0.3.1 主输出与其 448 项内嵌清单继续保留。候选尚未替换主输出，完整 MiniMax 配方的新候选服务复验仍需可用设备，历史通过结果不继承为本候选通过。

### 2026-10-26 8. 最终交付与需求验收

2026-10-27 在历史验证容器完成本轮验证，并将已验证提交同步到正式输出。运行时代码继续位于方法库之外；方法库的 HEAD 和暂存区保留原状，文档及 Skill 更新保存在工作区。

| 产物 | 正式位置（工作根目录下） | 来源与状态 |
|---|---|---|
| 源码插件 | `output-code/sglang-plugin` | v0.3.2.dev5，干净提交 `afc6205dd1a0f1979cfab9bf1f3272d2db14f46c` |
| 内嵌源码 | `output-code/sglang-das` | official `baa9befa381511cd4d56f83980951e5a45fffc6d` + 上述插件；538 项清单、532 个插件文件逐项核验 |
| wheel | `output-code/dist/sglang_dcu_plugin-0.3.2.dev5-py3-none-any.whl` | SHA256 `c2260d30015e932faf33c09082758dee675113785353717a2750f75775544fac`；独立 CPU 安装/加载已验证 |
| v0.3.1 回退 | 插件分支 `validated/v0.3.1-before-v3-1026`；`output-code/.sglang-das-v0.3.1-validated-backup` | 旧插件 `39038d5` 和原 448 项内嵌文件保留 |

#### 2026-10-26 8.1 最终验证矩阵

下列日志相对 `artifacts/v3-20261026/backend/`。服务原始响应分别位于上级 `backend-source-service-attempt3/` 与 `backend-embedded-service-attempt2/`。

| 验证 | 源码插件 | 内嵌源码 | wheel |
|---|---|---|---|
| 完整 CPU 合约 | 435 passed / 1 skipped，147 subtests | 435 passed / 1 skipped，147 subtests | 435 passed / 1 skipped，147 subtests |
| 严格加载 | 363/363，三个具名 seam | 363/363，屏蔽外部入口 | 363/363，实际模块来自独立安装目录 |
| GPU / Graph | 37 passed / 1 skipped，13 subtests | 37 passed / 1 skipped，13 subtests | 未执行 |
| TP4 native all-reduce Graph | 四 rank × 两套捕获分配 × 三轮重放，通过 | 同范围通过 | 未执行 |
| MiniMax TP4 服务 | 自有 health 200；最终答案 `2`、`2`、`Paris`；正常 stop；清理通过 | 同范围通过 | 未执行 |

CPU 日志为 `final-source-cpu.log`、`final-embedded-cpu.log`、`final-wheel-cpu.log`；GPU 为 `final-source-gpu.log`、`final-embedded-gpu.log`；通信为 `final-*-collective-graph/rank-*.json`。部分 AST 抽取用例读取外部测试仓源码，因此独立加载、启动隔离和实际模块路径另行核对，不由总测试数推断产物来源。

服务仍使用原 `minimax-debug/d.sh` 的用户授权派生配方，仅将 TP8 改 TP4、NUMA 改为 `2 2 3 3`，物理卡为 4–7。保留 FA3、FP8 权重/KV、Graph、context 131072、chunk/prefill 等参数。每轮在待测目录下验证新进程来源，识别自有监听者后调用真实生成并按完整最终答案验收；前导 think 只按本轮明确允许的闭合前缀处理。重复请求不作为 cache hit 证据，也不作性能结论。

服务验证实际执行于候选目录；正式输出具有相同提交与 532 个相同插件文件，并在正式目录另做严格加载和模块来源验证。最终来源报告为 `delivery-source-runtime.json`、`delivery-embedded-runtime.json`；wheel 为 `final-wheel-runtime.json`、`final-wheel-startup.json`。

#### 2026-10-26 8.2 HCU 逻辑对照结论

`delivery-fork-logic-comparison.json` 比较正式内嵌核心与固定 HCU 当前树，列出 1208 个内容不同文件、387 个 HCU 独有文件及 20 个内嵌核心独有文件；这些计数是审阅清单，不直接代表行为相同或不同。生成器以官方源码为核心，HCU 行为经插件注册接入。

532 个插件文件与生成树相同，284 项当前 JIT 来源资源核验通过；完整后端的 42 个模块、482 个顶层节点、9 个桥接节点及十个前向字段有声明映射对照，BF16 SWA 维度修正单独记录。GLM 缺失模块导入、Python 序列切片、候选评分行对齐、FP8 原生载体和 BF16 元素维度均是明确的适配/修正。

**结论：明确迁移的节点及已执行契约有来源和行为证据；没有宣称整个 HCU fork 全逻辑等价。** 完整 DeepSeek 模型引擎、全部 decoder/DSpark streaming source-event/ACK、W4A8/DeepEP shared-expert、AOT FP4 构建导出及所有原生分支仍未形成全范围验收。CP4 的原生完整批次数值差异与显式匹配批次对照分别保留，详见 §7.6，不将对照选项解释为生产精度修复。

#### 2026-10-26 8.3 需求与证据对应

| 原需求 | 实际交付与证据 |
|---|---|
| 1. 使用给定社区/HCU 完善插件 | 正式源码提交 `afc6205dd1a0f1979cfab9bf1f3272d2db14f46c`；各模块及修复见 §2、§7 |
| 2. official/plugin 两输入回溯 | 正式内嵌目录、来源 manifest 与 538 项文件核验 |
| 3. 空闲 GPU 测两种形态 | 指定容器内两份 GPU/Graph 与 TP4 native collective 通过 |
| 4. 原 d.sh 服务 | 两份本轮服务报告、配方哈希、三次生成和自有进程清理 |
| 5. 记录已完成功能模块 | 本文各阶段实现表、当前提交与支持边界 |
| 6. 比较 HCU 逻辑 | 正式核心差异清单、迁移节点映射及明确差异/未验证范围 |
| 6. 迭代 Skill 与文档 | [经验索引](development-methodology.md)、开发 Skill 的状态/原生/数值/来源测试契约及操作文档 |

最终逐项检查保存在 `backend/requirements-completion-audit.json`，包含来源保护、正式输出、测试、服务、文档与未覆盖边界。上述结论限定于本轮固定输入和执行配置；公共 PyPI 发布、TP8、全模型精度和性能不在通过声明内。

## 2026-10-27 V3 方法库导览与统一任务入口实施记录

> **本文用途**：记录 2026-10-27 方法库导航、统一 Skill 和 README 的建设范围、验证方法与限制。此次修改仅涉及方法库，不修改外部插件或内嵌运行时代码。

### 2026-10-27 1. 需求与交付对应

| 需求 | 实现 | 使用入口 |
|---|---|---|
| 修复网页导航与界面使用问题 | 离线文档阅读器、内部文档及章节路由、全文检索与类型筛选、搜索空态、请求复制反馈、窄屏导航状态；区分方法库和外部运行时 | [architecture.html](../architecture.html) |
| 新增总 Skill 检索并管理现有方法 | 新增统一入口，先识别意图并检索当前目录，再选择专项 Skill；利用已有信息，必要时补问，并在输入齐备后继续已授权任务 | [hcu-plugin-assistant](../skills/hcu-plugin-assistant/SKILL.md) |
| 从使用者角度完善 README | 补全文件树、功能及场景、简化调用方式，加入开发、安装和排障案例，说明人工使用、路径配置、维护检查及运行时边界 | [根 README](../README.md) |

统一入口是 Agent 的任务执行指引，不是单独运行的调度服务。它通过读取专项 `SKILL.md` 衔接执行；无需先安装全部 Skill 或修改客户端全局配置。总数为 1 个统一入口和 7 个专项 Skill。

### 2026-10-27 2. 网页构建与维护

网页的布局和交互维护在 [源模板](../templates/architecture.html)，由 [build_guide.py](../tools/build_guide.py) 读取当前共享文本构建。输出只写入 `architecture.html`；运行 `--check` 时不写入，快照过期返回非零。模板与内容不手工双份维护。

页面内嵌文档、Skill、参考和方法工具的阅读内容及检索信息，不依赖外部字体、脚本、CDN 或浏览时的目录请求。操作指南之间的链接转换为阅读器路由，源文件另有明确入口。外部网页链接保留为用户主动访问的链接。相对路径不得越出方法库，代码与原文按文本转义，不能关闭内嵌数据脚本或执行原文中的 HTML。

阅读器支持当前资料使用的标题、链接、代码块、列表和表格；Mermaid 图表以可展开源码展示，图形查看可使用支持 Mermaid 的 Markdown 编辑器。它不声称实现完整的 GitHub Markdown 渲染器。

新增构建工具后，本库共有 10 个方法工具。[runner 配方](../.workflow/l0-gate.yml)、[CI 说明](ci.md) 和 [仓库约定](../AGENTS.md) 已同步快照维护规则。实际平台自动 CI 接入状态保持原有范围。

### 2026-10-27 3. 统一入口的任务选择与补问

统一入口先枚举实际存在的 `skills/*/SKILL.md`，读取文档索引，再按目标、症状、组件和版本词搜索。候选表是初筛提示；实际文件的描述与适用范围是判断依据。根据阶段选择必要输入，避免将所有任务字段一次交给使用者填写。

| 场景 | 要求的处理方式 |
|---|---|
| 只问“怎样开发新插件” | 提供初始化指南和最小案例，不因缺少机器路径而阻断方法咨询 |
| 要求实际创建工程，尚未提供写入位置 | 选择初始化 Skill，询问外部新目录；等待时仍可解释结构、检查已有官方输入 |
| 已提供路径、日志或版本 | 优先读取和核实，不重复索取可得到的信息 |
| pip 或入口发现异常 | 选择安装 Skill，先核对解释器、metadata 和模块来源 |
| 已加载后的 Graph、TP 或数值回归 | 选择诊断 Skill，检索相似经验并定位本次首次分叉 |
| 要求生成 embedded 并对照 HCU | 选择回溯 Skill；HCU 作为独立比较来源，不伪装为生成器的第三输入 |
| 一个请求包含多项交付 | 按真实依赖衔接，不强制顺序执行全部专项 Skill |
| 找不到匹配入口 | 说明候选与差异，询问期望产物，不编造 Skill 或擅自扩展范围 |

上述行为完成了指引和调用资料的一致性审阅。此次没有把这些案例当作已执行的外部工程创建、安装或模型服务任务；Skill 元信息校验也不证明任意 Agent 都能正确理解所有自然语言请求。

### 2026-10-27 4. 验证与证据边界

| 检查 | 本轮结果及范围 |
|---|---|
| L0 | 通过：18 个 Python 文件、8 个 Skill；结构、资源链接和方法库阶段边界 |
| 工具契约测试 | 53 项通过；新增网页构建用例覆盖离线内链、代码与数据转义、表格代码中的管道符、目录边界和只读快照检查 |
| Skill 元信息 | 8 个入口通过 `quick_validate.py`；新入口与对应 UI 提示一致 |
| 文档与网页内链 | 文件、标题锚点、生成阅读器路由及内嵌原文一致性检查通过；计数以证据 JSON 为准 |
| 网页交互 | 无网络 JSDOM 测试通过：任务与章节跳转、跨文档链接、历史返回、错误路由恢复、检索及筛选、复制成功和拒绝反馈、窄屏菜单与 Escape |
| 响应式检查 | 检查样式规则及 390 / 1440 宽度下的 DOM 菜单状态；未测量真实浏览器布局几何 |
| 实际浏览器与截图 | 未执行：内置浏览器安全策略拒绝 `file://` 页面打开；未换用其他浏览器或方式绕过拒绝 |
| 外部插件、GPU 与模型服务 | 本轮未执行，不引用历史运行结果充当本次验证 |

证据位于方法库 ignored 目录 `artifacts/v3-20261027/`：`local-validation.json`、`guide-qa.json`、文档检查结果、远端检查日志及最终需求验收报告。ignored 证据需另行保管，不随 clone 自动分发。

新导航、Skill、文档和工具已落入方法库；原有未提交改动按原状保留。本轮不会自动提交或推送现有工作区。

## 2026-10-28 运行时代码迁入与入口验证

## 2. 迁移与提交台账

| 日期 / 步骤 | 完成内容 | 提交记录 | 验证与边界 |
|---|---|---|---|
| 2026-10-28 / M01 运行时代码迁入 | 525 个来源文件；180 个 Python 文件仅改命名空间；239 个源 Python 文件 AST 对照；286 个原生资源/许可证按原字节保留 | [`4d82a16`](https://github.com/Sherlolo/hcu-sglang-plugin/commit/4d82a1663a54c5d4075c5215acc2d91dcfc66750) | 本次静态迁入对照通过；不把旧 GPU/模型结果记为新包验证 |
| 2026-10-28 / M02 安装与启动入口 | 本仓打包定义、`hcu` 入口、显式 launcher、命名空间可选严格加载工具、阶段门禁及当前使用文档 | 同一代码提交 `4d82a16` | 65 项仓库测试、源码/wheel 各 363/363 项 Hook 和 3 个具名接口通过；完整服务未执行 |
| 2026-10-28 / M03 HCU 发现入口 | entry point 改为 `hcu = hcu_sglang:register`；版本 `0.3.2.dev7`；同步当前安装与开发说明 | [`443eb83`](https://github.com/Sherlolo/hcu-sglang-plugin/commit/443eb83eb56d91ec5a86c1c53989419fb0077667) | 源码/wheel 各 363/363 项 Hook、3 个具名接口；旧 `hcu` 名称隔离通过 |

代码提交：`4d82a1663a54c5d4075c5215acc2d91dcfc66750`，标题 `feat: import HCU runtime as hcu_sglang with isolated packaging`，共 557 个变更文件。范围包括 526 个运行时包文件、根打包定义、迁入清单、当前使用文档与 Skill、结构门禁和运行验证工具/测试；未迁入输出仓的 docs、scripts 或 tests。其后提交 `c8ba45a` 仅回填该代码 SHA 并重建导览。

当前入口在 M03 改为 `hcu`；M01/M02 中的 `hcu` 与 dev6 验证结果保留历史含义。

当前代码来源是已存在实现的迁入，不是宣称整个 DAS fork 已完成转换。模型能力、Native、CP/EP/PD 的历史范围仍以对应来源记录为线索，本命名空间必须建立自己的产物与运行证据。

## 4. 实际验证记录

### M01/M02：首次迁入（dev6 / hcu）

验证日期：2026-10-28。实际环境为 Python 3.10.12 与既有 HCU/DTK 依赖容器；官方源码固定在上述 `baa9befa`。安装、构建和仓库测试使用源码所属用户；真实 Hook 加载使用容器原有的可访问设备的执行身份。没有修改设备权限或共享 site-packages。

| 检查 | 实际结果 | ignored 原始证据（相对仓库根） |
|---|---|---|
| 在线来源核验 | 525 个来源/目标 SHA256 一致；official、fork、来源 plugin 的 HEAD 与干净状态保持 | `artifacts/v3-20261028/provenance.json` |
| 结构及仓库测试 | L0：261 个 Python、8 个 Skill；65 项 unittest 通过 | `artifacts/v3-20261028/l0.log`、`tests.log` |
| 源码隔离安装与冷导入 | distribution `hcu-sglang-plugin==0.3.2.dev6`，唯一 `hcu = hcu_sglang:register`；冷导入未载入 Torch/AITER/旧包 | `artifacts/v3-20261028/source-install.log`、`source-cold-import.log` |
| 源码真实加载 | 363 项目标集合完全匹配且全部应用；3 个具名 resolution 接口；软错误与未应用列表为空；未导入旧包 | `artifacts/v3-20261028/source-hooks.json`、`source-hooks.log` |
| wheel 构建与完整性 | wheel 内 526 个包文件路径/字节与源码一致；未携带外部 docs/tools、旧包或全局 Python 启动文件 | `artifacts/v3-20261028/runtime-validation.json`、`build-wheel.log` |
| 隔离 wheel 安装与冷导入 | 从独立 target、仓库外 cwd 导入；唯一新入口；冷导入无 Torch/AITER/旧包 | `artifacts/v3-20261028/wheel-install.log`、`wheel-cold-import.log` |
| wheel 真实加载 | 未将仓库根加入 PYTHONPATH；实际导入来自 wheel target；363/363 项和 3 个具名接口通过，无加载软错误或旧包导入 | `artifacts/v3-20261028/wheel-hooks.json`、`wheel-hooks.log` |
| 显式 CLI 参数入口 | 源码和 wheel 的 `python3 -m hcu_sglang --help` 均 exit 0；只证明参数入口可用 | `artifacts/v3-20261028/source-cli.log`、`wheel-cli.log` |
| 文档与 Skill | 8 个 Skill 元信息、导览快照及链接/锚点校验通过；迁移计划保持原三方快照并链接当前记录 | `artifacts/v3-20261028/local-validation.json`、`guide-qa.json` |

本次 wheel 为 `hcu_sglang_plugin-0.3.2.dev6-py3-none-any.whl`，SHA256：`dc992c7a420148204cee1e0a9274ca590ea555189fb9bc58d74b606e1f720e8a`。它包含 Python 与原生源码资源，实际运行仍依赖兼容 vendor 库及工具链；没有发布公共 PyPI 版本。

复现构建和隔离 wheel 安装（`ARTIFACTS` 为本次独立可写目录）：

```bash
python3 -m pip wheel --no-deps --no-build-isolation --wheel-dir "$ARTIFACTS/wheels" .
python3 -m pip install --no-deps --no-build-isolation --target "$ARTIFACTS/wheel-site" \
  "$ARTIFACTS/wheels/hcu_sglang_plugin-0.3.2.dev6-py3-none-any.whl"
```

wheel 加载进程在仓库外执行，只将固定官方 `python/` 与本次 `wheel-site/` 加入 PYTHONPATH，并将严格验证工具的 `--plugin-root` 指向 `wheel-site/`。目标合同仍使用本仓迁入清单。

**环境排查记录**：首次用无容器 passwd 记录的普通 UID 验证时，Torch 默认缓存落到不可写目录，AITER 随后尝试写不可用的用户 JIT 目录。配置本次任务的 `XDG_CACHE_HOME`、`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`、`AITER_JIT_DIR` 后缓存问题消除；首次 AITER 原生依赖构建完成。随后普通 UID 报设备不可用，而容器原有执行身份可见 8 张设备，真实加载因此使用后者。失败尝试日志保存在 `artifacts/v3-20261028/failed-attempts/`，不能将编译耗时或 loader 捕获异常后的退出视为加载通过。

**未执行范围**：新命名空间的模型生成、GPU 数值/Graph/多卡服务及 embedded 产物未在本轮复验。真实 Hook 加载使用了设备环境，但不能代替这些验收；旧命名空间的历史结果仅作为后续回归线索。

### M03：HCU 插件发现入口（dev7 / hcu）

代码提交：`443eb83eb56d91ec5a86c1c53989419fb0077667`（`fix: discover HCU plugin through the hcu entry point`，13 个文件）。

将根打包元数据入口改为 `hcu = hcu_sglang:register`，开发版本更新为 `0.3.2.dev7`。运行时实现及 363 项目标合同不变；同步当前安装说明、开发指南和 Skill，保留旧产物的历史入口。实际执行环境沿用固定官方 `baa9befa` 与 Python 3.10.12 / HCU 容器。源码与 wheel 均从新的隔离 target 安装；构建/安装使用源码所属用户，设备加载使用容器原有执行身份。

| 检查 | 本次结果 | ignored 证据（目录 `artifacts/hcu-entrypoint-20261028/`） |
|---|---|---|
| 安装 metadata 与冷导入 | dev7 仅提供 `hcu → hcu_sglang:register`；源码及 wheel 冷导入均无 Torch/AITER/旧包 | `source-cold-import.log`、`wheel-cold-import.log` |
| `SGLANG_PLUGINS=hcu` 源码加载 | 363/363 目标全部应用、3 个具名接口，无加载软错误或旧包导入 | `source-hooks.json`、`source-hooks.log` |
| `SGLANG_PLUGINS=hcu` wheel 加载 | 从仓库外 cwd、隔离 wheel target 加载，363/363 和 3 个具名接口通过 | `wheel-hooks.json`、`wheel-hooks.log` |
| 旧名称隔离 | 新进程设置 `SGLANG_PLUGINS=hcu`，0 项 Hook，新包未导入 | `old-name-isolation.log` |
| wheel 完整性 | 526 个包文件路径及字节与源码一致，无旧包或全局启动文件 | `runtime-validation.json` |
| 仓库门禁 | L0 与 65 项 unittest 通过；两个更新的 Skill、链接/锚点和导览快照校验通过 | `l0.log`、`tests.log`、`guide-qa.json` |

本次 wheel：`hcu_sglang_plugin-0.3.2.dev7-py3-none-any.whl`，SHA256：`5d61be21697b03c9c5e21cf26c7ec74a161357f7af15e93b0bf2c2e911740ecd`。新版本更新安装元数据后采用 `export SGLANG_PLUGINS=hcu`；dev6 的 `hcu` 结果不作为 dev7 的实际加载证据。本轮未执行模型服务、数值或 Graph 复验。

构建首次使用设备执行身份时被 Git 所有权校验拒绝，已改用源码所属用户完成构建；保留失败日志，未修改全局 Git 信任配置。

## 6. 2026-10-29 分阶段继续迁移

输入保持 official `baa9befa`、DAS `15c7204b`；本轮起点为本仓 `405b8dc`。输入只读，不推送远程。原固定盘点含 3,010 个非 same 路径，其中运行时范围差异 1,614 个；本轮执行台账将全部非 same 路径纳入，未审核项保持 pending，不能把 450 条历史映射线索当作当前行为覆盖。

| 阶段 | 本轮实施 | 退出条件与当前边界 |
|---|---|---|
| M0 基线与迁移工具 | 当前/旧包识别；清单和处置目标发现；抽取/签名 CLI；v4 embedded；全差异执行台账 | 离线契约与新包隔离加载夹具；当前类 profile 仍可能拒绝漂移 |
| M1 基础与量化 | 延续既有实现，逐项处置尚未完成 | shape/dtype/依赖/回退行为验证后更新人工决定 |
| M2 Attention/KV/模型 | 延续既有实现，逐项处置尚未完成 | 构造、状态与消费者、数值、Graph 和指定模型分别验收 |
| M3 通信/PD/扩展 | 新增 HCU StandardDispatcher 哨兵映射修复 | 公共 dispatcher CPU 回归；真实 EP 多进程、GPU Graph 与模型仍待验收 |
| M4 产物与交付 | 当前包 embedded 生成与核验能力 | 新包实际源码/wheel/embedded 严格加载分别记录；不代表全 DAS 等价 |

### StandardDispatcher 来源与行为

来源 `python/sglang/srt/layers/moe/token_dispatcher/standard.py` 的 helper 与 dispatch 方法迁入 `hcu_sglang/layers/moe/standard_dispatcher.py`。只把官方模块全局名显式限定为 `S.*`，保留来源注释；新增 HCU AROUND 门控与顶层注册。非 HCU 交还传入 original，保留前序包装。没有从 DAS 动态导入。

原始反例：映射 `[0, 1, -1, -1, 2]` 下，输入 `-1` 被 Python 负索引映射为共享专家 `2`；修复后负数与超出全局表的 ID 均保持 `-1`。正常 routed/shared IDs、DP pad 的后置屏蔽、空 batch 和跳过映射分别验证。当前完整目标集合为 [当前合同](hcu-sglang-development.md#历史-json-快照)（`hcu-sglang-targets.json`）；原迁入 manifest 的 363 项保持历史快照。

运行测试要求固定 official python 与本仓在 PYTHONPATH，使用已有兼容 HCU/Torch 容器，从仓库根执行：

```bash
python3 tests/runtime/standard_dispatcher.py
python3 tools/build_migration_execution.py --check
python3 tools/build_guide.py --check
python3 ci/l0_gate.py
python3 -m unittest discover -s tests -v
```

本次原始证据在 `artifacts/v3-20261029/`。逐路径台账的 implemented 只表示对应文件范围的代码接入，不是全领域完成。GLM5-next、Muse Spark、各 KV/Graph/native 分支等仍需逐项迁移与完整验收；本轮不宣称全量 DAS 转换完成。

### 本轮本地提交与实际检查

本地工具提交 `af5c635`：当前包识别、清单/处置/抽取/签名和 v4 内嵌工具，含旧包兼容与新包隔离夹具。运行时提交 `42fe693`：StandardDispatcher 修复、当前 364 项 Hook 合同、公共 dispatcher 回归和全差异执行台账。提交均未推送。

| 检查 | 实际结果 | 本轮证据 |
|---|---|---|
| L0 / 离线契约 | 267 个 Python、8 个 Skill；70 项 unittest 通过 | `l0.log`、`tests.log` |
| 真实公共 dispatcher | 4 项 CPU 张量测试通过，含原行为反例、EP 映射与共享专家、DP pad、空 batch 和跳过映射 | `dispatcher.log` |
| 源码严格加载 | 364/364 项应用、3 个具名 seam、无加载软错误与旧包导入；集合与当前合同一致 | `source-hooks.json`、`source-hooks.log` |
| 隔离 wheel 加载 | 仓库外 cwd、独立 wheel-site；364/364 与 3 个 seam 通过 | `wheel-hooks.json`、`wheel-hooks.log` |
| wheel 构建 | 本地 dev7 产物 SHA256 `d4ed63db35ee5ad9ef42a058e1bde39205bed60dc254c3b314d002c5abec3fea`，与历史同版本产物按 SHA 区分 | `wheel-build.log`、`artifact-checks.json` |
| Skill 与网页 | 3 个修改 Skill 的 validator 通过；重建导览、实际桌面和 390px 窄屏阅读器与导航开关检查 | 本次浏览器观察；快照门禁日志 |

测试环境为已有 HCU/DTK 容器、Python 3.10.12、Torch 2.11.0；公共 dispatcher 测试使用 CPU 张量并只控制设备/并行环境及昂贵通信条件，保留真实官方构造和 dispatch。节点宿主 Python 3.6、本机 Python 3.9 均不作为本项目验证解释器。首次未安装 AITER bootstrap 的测试导入失败，加入与 launcher 相同的兼容启动后通过；失败日志不能当作通过证据。


### 本轮实际 embedded 复验

从干净本地提交 `08b027e3228ace34537a5cf4a3e334f00ef9b747` 与固定官方 `baa9befa` 生成独立 `embedded-hcu` 源码树，迁入 527 个包文件；532 项 manifest 哈希全部通过。禁用所有外部 entry point、仓库外 cwd，仅加入产物 `python/` 后，364/364 项 Hook 和 3 个具名 seam 均通过，官方与插件模块均来自该产物，无旧包导入。证据为 `embedded-build.log`、`embedded-hashes.json`、`embedded-hooks.json` 和 `embedded-hooks.log`。产物位于本任务新建的 sibling `tmp/hcu-embedded-v3-20261029/`，不是原始 DAS fork 的逐文件复刻，也未执行模型/Graph/多进程 EP。

当前来源的方法同步预检明确失败在 `DeepseekV4DecoderLayer`：DAS 当前提供 Base/Cuda/Platform 拆分类。工具退出 2、不写任何输出；本次通过包名适配不等于该旧 profile 可直接执行。下一步须审查现有 `current_v4` 接入与平台类继承、状态和消费者，再决定删除旧抽取目标或补充精确 profile，不能将类名机械替换后覆盖既有适配。原始诊断见 `method-preflight.log`。

本轮结束时 official/DAS 两输入 HEAD 与起点相同、工作区干净。全量迁移总任务保持 in-progress；台账剩余 3,009 个未审核路径不等于 3,009 项缺失实现。

## 7. 2026-10-29 模型服务测试中的 spawn 启动修复

本轮以 cookbook 的 SGLang 0.5.18 单机八卡配方为参考，在已有 HCU 容器中运行本仓插件与固定官方 0.5.22 源码；它不是在容器预装 DAS 0.5.18 上加载插件的兼容声明。用户选定代表模型 Qwen3、MiniMax、GLM/DeepSeek，原始请求、响应、配方和运行记录保存在用户指定测试工作目录。

首次 Qwen3-235B-A22B-Instruct-2507 TP8 服务在加载权重前退出：父进程虽有 AITER shim，`runpy` 将主模块身份换成官方 launcher，spawn worker 在反序列化 scheduler 时先导入 quantization，触发旧 AITER 缺少可选 `gemm.fused` API。此前仅父进程的 Hook apply 不能覆盖此路径。

新增 `hcu_sglang.launch_server` 作为 spawn 可重入入口，在模块导入时仅安装惰性 shim；包 CLI/console 入口将主模块设为该入口，再以不替换主模块身份的方式执行官方 launcher。worker 在解析 scheduler 目标前先恢复相同 bootstrap，不安装全局 sitecustomize/usercustomize，不伪造真实 Quark kernel；真调用缺失 kernel 仍抛出原有 NotImplementedError。

版本更新为 `0.3.2.dev8`。真实 spawn 隔离夹具在旧 dev7 上失败、在修复后通过；71 项 unittest 和 L0（268 个 Python、8 个 Skill）通过。dev8 wheel 含 528 个包文件，逐路径/字节与源码相同，SHA256 `457e064d8d7a57413038ca453330604ef0ede781f79be33f6221eadb8d32f5b5`。同一 Qwen3 TP8 配方复跑已越过原失败点并进入八 rank 权重加载；最终生成结果在后续记录中补充。

测试工作目录内证据：`logs/spawn-regression-original.log`、`logs/spawn-regression-fixed.log`、`logs/repository-tests.log`、`logs/l0.log`、`artifact-dev8.json` 及 `runs/qwen3-235b-instruct-tp8-attempt2/`、`runs/qwen3-235b-instruct-tp8-attempt4/`。前者保留原始启动失败；后者为修复后的独立运行。

## 8. 2026-10-29 量化 CLI 与 forward-context KV 归属修复

GLM-5 INT4 W4A8 的 cookbook 配方首先在参数解析阶段被拒绝：运行时量化 registry 已有 `slimquant_w4a8` 和 `slimquant_w4a8_marlin`，CLI choices 却只加入 `w4a8_int8`。`server_args.py` 现在从同一 registry 常量导出全部三个名称；保持原有选择、幂等性和量化实现的惰性加载。真实 CLI help 已包含这些名称，离线回归检查实际 argparse 接受与不提前导入 Torch/量化实现。

随后用空闲四卡的小型 Qwen3 诊断完整 forward，确认 Torch/HIP 当前设备与张量设备一致，并在 Graph warmup 复现 `ForwardBatch` 不再拥有 `token_to_kv_pool` 的异常。固定官方在 `model_executor.forward_context.get_token_to_kv_pool()` 从当前 backend 解析 KV 池；共享 fused rotary、Qwen2 融合路径和模型公共融合判定均改用此接口，不补写旧字段、不缓存单一全局池。

真实 forward-context 回归在旧 dev9 wheel 上失败、在修复源码上通过：无旧 pool 字段的 batch，在外层/内层/恢复后的 context 中分别写入对应 KV 张量并保留融合 store 标记。昂贵的融合数学 kernel 被替换成可观察的 CPU 写入，官方 context 与实际池选择未 mock。证据为测试工作目录 `logs/kv-context-original.log`、`logs/kv-context-fixed.log` 与 `tests/runtime/fused_kv_context.py`。

当前开发版本为 `0.3.2.dev10`，wheel SHA256 `239e573e98ed5b159d84534a1bccf4ce18d06ef0e550c67bd05034281da71146`。CLI 修复后的 72 项离线 unittest 通过；模型结果另行记录，不将解析或 CPU 写入测试当作整模型精度通过。

## 9. 2026-10-29 四卡代表模型复验与融合门控修复

用户在 GPU 0–3 被其他服务占用后授权先验证四卡服务；使用物理 GPU 4–7、独立 ROCR 可见映射，保留其他服务。Qwen3-30B-A3B-Instruct-2507 BF16 TP4 在 dev10 中完成权重加载，越过 init_cublas 后于 Graph warmup 的模型公共 helper 导入处失败。原始证据为测试工作目录 runs/qwen3-30b-instruct-tp4-attempt1/；不是精度通过。

按失败路径对照固定 DAS models/utils.py，现有迁入 helper 使用已删除的 is_prefill_context_parallel_enabled，且通配导入不会导入私有 _is_cuda/_is_hip 标志。当前改为显式导入和官方 layers.cp.utils.is_cp_active(forward_batch)，保留 DAS 对 HCU 的 CUDA/BF16/非 SWA 门控、当前 CP 与 dcp_kv_mask 限制，其他 HIP 平台沿当前官方门控；池仍由真实 forward context 提供。不运行 DAS 对照服务，不动态导入 DAS 实现。

开发版本 dev11；新增 tests/runtime/model_utils_fusion.py 验证真实 helper 导入、forward-context 池、当前 CP 分支、DCP mask、SWA/dtype 和非 HCU 路径。修复前反例、修复后检查、wheel 与模型复验结果见下文；CPU 和打包检查不代表模型通过。

实际检查：dev10 wheel 在 logs/model-utils-original-attempt2.log 复现已删除 API 的 ImportError；修复后 logs/model-utils-fixed.log 的 3 项真实 helper/forward-context CPU 回归通过。72 项离线 unittest 与 L0 通过（logs/repository-tests-dev11.log、logs/l0-dev11.log）。dev11 wheel SHA256 e7badb052105ea5f06be25f92249427bb2e6fdcfd8931615730352ce4b5e07be，528 个包文件与源码和隔离安装目录逐字节一致，见 artifact-dev11.json。

相同四卡 Qwen3 配方的 dev11 attempt2 在权重和 16K KV 缓存加载后，仍于未修改的 init_cublas 16x16 FP16 矩阵乘法触发 rocBLAS Tensile kernel 缺失；15:53:57 终止，已记录自有进程清理为空、端口无监听。此轮没有请求或模型精度通过；Graph 原失败点的完整模型复验仍 pending。固定 DAS 与官方 attention_backend_setup 文件相同、init_cublas 调用及辅助函数相同，未据此认定环境或插件为最终根因。

## 10. 2026-10-29 按触发路径对齐 DAS 的 AITER 通信逻辑

用户明确要求插件与 DAS 的实现路径对应，不以关闭优化路径代替修复。本轮新增 distributed_aiter.py，迁入固定 DAS custom_all_reduce.py 的三个函数：AITER 注册选项、工作空间大小与完整 dispatcher；现有 HCU dispatch Hook 懒加载该实现，非 HCU 保留传入 original。HCU auto 不再按旧 SGLANG_USE_AITER_AR 默认关闭 AITER，而沿 DAS 的确定性判断与 AITER 导入选择。显式后端参数在 helper 层保留；官方 CLI/GroupCoordinator 的新增后端字段及 strict-Fabric 组合尚未在此轮移植，不宣称该组合已支持。

迁入保留 GraphSafeAiterCustomAllreduce：Graph warmup 运行真实 all-reduce/fused AR RMS、传递 live residual，capture 与 piecewise 路径交还 AITER 父类；IPC 注册受 memory-saver 及 DeepSeek-V3/GLM 特定拓扑约束，Fabric/auto 使用 copy-in。保留 DAS 的环境值校验、显式 aiter 与确定性模式拒绝、auto 下仅 ImportError 回退；不吞 kernel 错误。

来源文件 SHA256 为 2fe4be4c81564948b96d283e66f326f6a37b46ccc13b29fde051c581eb7834f9。只做模块全局名限定、HCU 检测入口及相对导入适配；还原这些适配后三个函数的 AST 与 DAS 完全一致。生产运行不动态导入 DAS。静态核对、修复前后 CPU 回归、wheel 和服务结果分别记录；当前准备的开发版本 dev12 不代表模型或 GPU collective 已通过。

实际执行：dev11 在 logs/aiter-align-original.log 的默认 HCU 后端反例失败；修复后 logs/aiter-align-fixed.log 的 6 项针对性 CPU 回归、72 项仓库 unittest 和 L0（272 个 Python、8 个 Skill）通过。dev12 wheel SHA256 30fbb912c349aed615c8febc8631f4e765b873cec7be40df9e6046162cf8c758，529 个包文件与源码、隔离安装逐字节一致。Qwen3 四卡 attempt4 的四个 rank 均记录 AITER IPC、copy-in，越过 BLAS 初始化后在 Graph 暴露 fused_topk 旧签名不接受 num_fused_shared_experts；没有生成请求或模型精度通过。此过程同时经历节点重启及主机内存恢复，不能据此将先前 rocBLAS 错误单独归因为通信选择。

## 11. 2026-10-29 MoE top-k 当前调用契约与 DAS 分支对齐

Qwen3 TP4 dev12 在 Graph warmup 经真实 select_experts 调用，因旧 REPLACE 的 fused_topk 缺少 num_fused_shared_experts 参数退出。固定 DAS 与官方 fused_topk 函数去除唯一 HCU LightOp 分支后 AST 完全一致；两输入文件哈希已与本次来源核对。插件改为 AROUND，完整保留官方的 11 项参数，非 HCU 及其他分支委托传入 original，保留已有包装。

仅在 HCU/softmax/原有 SGLANG_USE_FUSED_TOPK_SOFTMAX 开关启用、且不优先命中 AITER 分支时执行 DAS 的 LightOp topk_softmax。AITER 优先级、sigmoid、路由缩放、共享专家数、packed 输出与非 padding token 数交还固定官方的相同实现，不吞 kernel 错误，不用忽略新参数规避启动异常。版本 dev13；公共 HookRegistry 分发和 CPU 消费者回归、wheel、模型复验分别记录。

实际回归：dev12 wheel 在 logs/topk-original.log 通过真实 HookRegistry 包装的公共入口复现同一个 num_fused_shared_experts TypeError；修复后 logs/topk-fixed.log 的 6 项公共 Hook/CPU 消费者测试通过。72 项仓库 unittest、L0（273 个 Python、8 个 Skill）通过。dev13 wheel SHA256 8f7f9a0d69e6e96c2d180905f11932a4d9f799022c64d59d3d8491fda2b98b6e，529 个包文件与源码、独立安装一致。来源逻辑核对见测试目录 source-diff/topk-source-alignment.json。

模型复验：runs/qwen3-30b-instruct-tp4-aiter-attempt5/ 使用物理 GPU 4–7、官方 0.5.22、dev13 wheel、DAS 对应 AITER IPC 路径及正常 Graph，完成 batch 1/2/4/8 捕获。六个确定性请求严格 6/6 通过：323、北京、Paris、4、10、重复 323，全部 finish_reason=stop。17:31:25 完成，cleanup_remaining_pids 为空、端口无监听。仅代表该四卡短请求 profile，不外推为 235B 八卡、数据集精度、吞吐或全部 DAS 等价。

## 12. 2026-10-29 GLM/DeepSeek Decoder 退役旧替换并恢复当前 stage

GLM-5 INT4 TP4 在加载权重前被旧 Decoder 构造器拒绝 skip_rope。固定官方与 DAS 的 DeepseekV2DecoderLayer 全部方法已相同；当前实现使用 attn_boundary/ffn_boundary，旧插件仍使用 layer_communicator 且 forward 多出 residual 参数。按实际调用/消费边界成对退役该类的 __init__/forward Hook 和两份不再使用的旧实现，使用当前官方与 DAS 相同的真实类，不复制旧函数后仅添加参数。

当前 Hook 合同去掉这两个目标，变为 362 项；迁入 manifest 及历史 364 项验证保留原义。新增 tests/runtime/deepseek_decoder.py 经真实注册入口验证当前构造、skip_rope/build_stages、NextN NoPE、归约 owner 及 native forward 对 stage 字段的消费。版本 dev14；实际 CPU、wheel 和模型结果在执行后补充。

## 13. 2026-10-29 当前 DeepSeek V2 调用契约与 DAS 数据流同步

GLM-5 INT4 TP4 dev14 仍在加载权重前失败：旧 Attention 构造器给当前 ColumnParallelLinear 传入已删除的 tp_rank。逐项审查后，本轮从固定 DAS 同步现有 24 个注册方法，覆盖 MLP、MoE 与 MLA/MHA/ROCm/CPU attention；保留当前 parallel_group、skip_rope、输入量化载体、非 padding token、共享专家与归约 owner 的完整参数和消费路径。只限定实际 provider 的全局名、显式 super owner 和插件依赖导入；移除文档字符串缩进影响后，24 个方法的规范化 AST 均与 DAS 相同。旧全量同步 profile 仍因 V4 类拆分预检失败，本次没有绕过预检运行它。

DAS 新增但固定官方没有的 fused_rms_quant、GLM5-next 模型类型谓词与 MoE graph 输出桥接放入插件命名空间。运行不导入 DAS 源码。W4A8 线性层同步 supports_prequantized_input 和显式 INT8/FP32 输入检查，显式 q/scale 不再依赖无关 RMS 开关；保持原 GEMM 后端。该谓词不代表完整 GLM5-next attention 后端迁移已完成。

同时核实并修正共享 Qwen/Bailing fused rotary 门控：沿 DAS 的 SGLANG_USE_FUSED_RMS_ROTARY 默认关闭语义，Qwen3-MoE 保留原生融合分支优先级。已有 dev13 Qwen 6/6 属于旧版本结果；当前版本必须另行复验，不能将旧请求记作新版本通过。

开发版本 dev15。tests/runtime/current_v2_dataflow.py 检查量化载体经真实 prepare 到线性层的传递、真实 CPU 数学消费、非法载体拒绝、graph 共享输出所有权与 Qwen 分支门控；仅替换昂贵外部 kernel。实际 CPU/仓库门禁、隔离 wheel 与 GLM/DeepSeek 服务结果记录于测试目录，不以静态同步证明整模型精度。

实际检查：24 项规范化方法 AST 核对通过；5 项当前 V2/W4A8/graph/Qwen CPU 回归、72 项仓库 unittest 与 L0（276 个 Python、8 个 Skill）通过，证据为 current-v2-ast.json、logs/current-v2-dataflow-dev15.log、logs/repository-tests-dev15.log、logs/l0-dev15.log。dev14 GLM attempt2 保留原 ColumnParallelLinear tp_rank 异常；新模型启动与请求结果另记。MiniMax-M2.5 BF16 TP4 dev13 已完成 6/6 严格请求检查，属于该版本四卡短请求结果。

## 14. 2026-10-29 GLM EAGLE NextN 当前 stage 同步

GLM-5 INT4 TP4 dev15 四个 rank 已加载目标模型，在 EAGLE 草稿初始化触发旧 NextN 的 is_dsa_enable_prefill_cp NameError；原实现同时保留已删除的 Decoder CP 参数、residual 参数和三值返回。按固定 DAS 同步现有两项 NextN Hook，使用 layer_stack、skip_rope、当前 residual_batch 边界与两值 Decoder 返回，保持 IndexTopKShareState 更新/发布顺序和 SBO stream 选择，不关闭 EAGLE。

两项规范化方法 AST 与固定 DAS 相同；缺失的 legacy CP helper 复用插件现有 HCU backend provider，CP-v2 可用门控按 DAS HCU 默认关闭语义读取环境值，避免读取官方已废弃的 EnvBool registry 名称。通用 CP/GLM5-next 全路径尚未验证，不能从本轮 attn_cp_size=1 的配方外推。生产运行不导入 DAS 源码。版本 dev16，tests/runtime/nextn_current.py 通过真实公共 Hook 调用核对当前构造器契约、SBO stream 和 forward 的 residual/返回消费顺序；实际门禁、wheel 和模型结果另记。

## 15. 2026-10-29 DSA KV 池与 DSpark 解析路径同步

GLM dev16 目标/草稿加载越过 NextN 后，在 KV 池构造因 index_kpool 参数失败；DeepSeek-V4 dev16 首轮在解析阶段因原始 device=None 被旧包装器读取而失败。本轮分别沿触发边界对照固定 DAS，不运行 DAS 对照服务。

DSA 池迁入当前构造与缓存方法命名空间，34 项方法的规范化 AST 与 DAS 相同。现有 AROUND 转发所有参数，在 HCU 消费完整 index_kpool/compress、tail、request、DCP 和 indexer_layer_ids；非 HCU 委托原函数。缓存 facade 同步紧凑全局层映射，保留当前 FP8/BF16/INT8 模式选择、真实缓存读写/搬移和共享 workspace 所有权。INT8 helpers 保留 gfx936 opt-in 限制，读取环境值以适配官方未提供的新 EnvBool；本次 gfx938 FP8 配方不构成 gfx936 INT8 的整模型验证。DAS 的 _should_allocate_index_layer 在当前来源误带 property，但实际消费者调用该方法；保留官方同一函数体的 callable 绑定。facade 补齐通过现有 GetKAndS 消费的连续 K/scale 接口，避免当前 DAS 方法调用不存在的 facade 名称。新增 host_pool_decls Hook，当前合同变为 363 项，历史 362/364 项结果不改写。

DSpark 同步 DAS 的 _handle_dspark 与 PD/CP 资格判断，读取真实 resolving_view，沿 declare_resolution 写入决策，不再临时改写原始 device。保留 HCU DeepEP target/draft runner、静态 verify 与 CP/PD 限制。其他平台沿传入 original；运行不导入 DAS 源码。完整 PD/CP、INT8 GPU kernel 与长请求仍未验证。

开发版本 dev17。5 项 tests/runtime/dsa_dspark_current.py 通过真实公共 Hook 检查构造参数、page/压缩 tail、紧凑层读写、key/scale 搬移、非 HCU 参数保留和真实解析 overlay；仅替换外部 MLA 分配与昂贵 kernel/配置文件读取。证据为 current-dsa-audit.json、current-dspark-audit.json、logs/dsa-dspark-current-dev17.log。仓库门禁、独立 wheel 与模型复验另记。

已有 dev16 四卡复验：Qwen3-30B-A3B-Instruct-2507 attempt6、MiniMax-M2.5 BF16 attempt2 各 6/6 严格通过，Graph 保持开启，均清理自有进程且端口无监听；当前 GLM/DeepSeek 尚未通过，不将启动进展记作精度结果。

## 16. 2026-10-29 DSA HCU FlashMLA metadata 与 Graph 路径同步

GLM dev17 已加载目标/草稿并分配 KV，在 Graph 初始化误调用 CUDA sgl_kernel.flashmla_ops。固定 DAS 使用 flash_mla.flash_mla_interface 和对象 scheduler metadata。本轮迁入当前完整 DSA backend/multistep 类及 metadata producer/manager/indexer 依赖，HCU 注册两个类替换；其他平台沿原类。六个选择出的定义还原命名空间导入后 AST 与 DAS 相同，实际 package/probe 记录在测试目录。相同的 kpool mixin 与其他依赖复用固定官方，不动态导入 DAS。

保留 HCU metadata wrapper 的创建、刷新、Graph 消费、MLP-sync 实际行裁剪和输出补齐；不将 backend 对象塞入旧 CUDA tensor metadata 结构。补齐两个 EnvBoolWithAlias 字段，类型、默认 false 和旧名称沿 DAS；保留原始用户输入与环境兼容。CP helper 复用现有 HCU provider 和原生 kernel；本轮 TP4 非 CP 不外推 CP/PD 验证。

版本 dev18，当前 Hook 合同变为 365 项。tests/runtime/dsa_flashmla_current.py 的两项 CPU 回归通过：真实 producer 到 attention 消费边界传递新 scheduler 对象/num_splits，真实补齐行还原，HCU 保留 fresh source 对象而 CUDA 保留 tensor 地址；仅替换外部 FlashMLA kernel。证据 logs/dsa-flashmla-current-dev18.log、current-dsa-backend-audit.json；实际 wheel 与服务复验另记。DeepSeek-V4 dev17 尚在旧模型 get_pp_group 构造路径失败，Base/Cuda/Platform 拆分的迁移继续处理中。

## 17. 2026-10-29 DSA backend 实际 entry point 注册修复

dev18 wheel 的 542 个文件通过字节验证，但完整 Hook 合同检查发现两个 DSA 类未注册：新增调用仅放入旧 layers.attention.register_hooks，实际入口 hcu_sglang.register_optimizations 使用显式模块列表。修正在实际入口导入与调用 current_dsa；版本 dev19。保留 dev18 的失败合同证据，不将其 363 项已应用结果称为 365 项通过，也不将 dev18 GLM 复跑当作新后端验证。下一轮先确认完整 wheel 合同通过，再启动服务。

## 18. 2026-10-29 DSA TopK 当前依赖与 paged v2 门控同步

dev19 完整 wheel 的 365/365 Hook 与 3 个 seam 均通过；GLM 实际 Graph 已越过 CUDA FlashMLA 扩展错误，在当前 metadata producer 调用旧 DSATopKBackend.should_use_topk_v2_paged 时失败。同步固定 DAS TopK dependency 模块并让 backend/indexer 使用同一枚举与方法，避免新旧 consumer 混合；补齐 SGLANG_HCU_TOPK_V2_PAGED EnvBool 默认 false，沿 DAS 对 HCU paged v2 的明确 opt-in，保留 ragged v2 的 layout/dtype 条件。版本 dev20，完整服务复验继续；没有请求或模型精度通过。

## 19. 2026-10-29 DSA indexer HCU Hadamard 路径同步

GLM dev20 已越过 FlashMLA metadata 与 TopK 接口，实际 Graph warmup 的 Indexer forward 在 native HIP 旋转导入 fast_hadamard_transform 时失败。固定 DAS 对 HCU 默认使用缓存 dense Hadamard 矩阵及 F.linear，显式 SGLANG_USE_FAST_HADAMARD_TRANSFORM 才选择扩展。本轮迁入该缓存、数学消费和完整 rotate_activation(apply_scale=True) 函数，保留 power-of-two 校验与归一化开关；不以其他旋转或随机矩阵替代。显式 fast 扩展开关缺包仍正常报错。版本 dev21，当前合同 366 项；真实 CPU/GPU 数学与完整服务复验另记。

## 20. 2026-10-30 DSA indexer 当前 HCU producer/consumer 同步

在已触发的 Indexer 路径继续核对，native HIP logits 分支仍断言 page_size=1，而 DAS/HCU 当前池使用 page_size=64。本轮不启动这个已知不匹配的 dev21 全模型组合；dev21 三项 CPU/GPU Hadamard 回归通过，真实 BF16 GPU 最大绝对误差 0.0171714，属于单算子证据。

迁入固定 DAS 的完整 Indexer 类及当前本地 helper，HCU 通过原 module 和 DeepseekV2 的实际构造别名注册同一实现，避免只替换类定义后原 caller 仍持有旧类。保留 HCU FP8/BF16/INT8 cache 读视图、LightOp dense/sparse logits 分发、与 mask TopK 配对的资格检查、head-gate scale 和 logits scratch 预算；既有相同依赖复用官方，Hadamard 复用已验证的 DAS 实现。sparse producer 只有匹配的 consumer/API/布局/门控全部满足才可运行，未命中沿 DAS dense producer。运行不动态导入 DAS。

版本 dev22，合同 368 项；隔离暂存导入已通过，CPU/GPU 消费者、来源 AST、wheel 与完整服务结果继续记录。gfx936 INT8 与 CP/PD 仍未执行整模型验证，不能从 gfx938 TP4 profile 外推。


本轮实际检查：Indexer 与两个 HCU logits helper 规范化 AST 均与固定 DAS 相同；4 项消费者回归通过，涵盖 owner/broadcast 读存储、page64 packed ABI、dense clean-logits 参数、sparse producer/consumer 配对门控以及真实 HCU head-gate Triton 数学。72 项仓库 unittest 通过。依赖字段审计补齐 DAS 保留的 SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB EnvFloat(None)，无全局预算覆盖；证据 current-dsa-indexer-audit.json、logs/dsa-indexer-current-dev22.log、logs/repository-tests-dev22.log。

## 21. 2026-10-30 HCU paged-MQA 后端选择依赖同步

GLM dev22 在资源检查停止两轮后，使用通过准入的物理 GPU 0/1/6/7 越过前述路径，进入新 Indexer 的 paged logits 分发；其残留原生枚举缺少 is_lightop。迁入 DAS 当前 DSAPagedMQALogitsBackend，并让 Indexer 使用该同一枚举。HCU auto/显式 lightop 选择 page64 LightOp；普通 HIP auto 仍选择 AITER；不支持的显式后端正常拒绝，不把 HCU 当普通 HIP。当前配方使用 auto，不宣称已验证所有显式 CLI choices。版本 dev23，合同仍 368 项，模型复验继续。

## 22. 2026-10-30 四卡 W4A8 Triton producer/consumer 路径同步

GLM dev23 已越过 attention/indexer，在真实 MoE warmup 触发已安装 LightOp Marlin 对 E=256,N=512,K=6144 的 unsupported size。当前 DAS auto 同样优先选择可导入的 LightOp，不能把它记作 plugin 独有精度错误；DAS 另提供显式 SGLANG_W4A8_TPMOE_BACKEND=triton，而旧插件仅 auto/lightop/aiter。本轮同步固定 DAS 的完整 SlimQuant Marlin 配置/后端实现和独立后端规范化/context helper，保留 auto 的原选择，四卡新配方明确选择 Triton。

权重生产端必须在载入前选择后端：Triton 保留原 packed INT4 权重，消费同一 channel scale，沿 DAS 的 chunk、block 适配、align、两次 GEMM、激活、路由/共享输出与缩放；不能把已 Marlin repack 的权重直接送入 Triton。版本 dev24。当前仅选择标准 TP4/EP1 路径；完整 DeepEP W4A8 与 DSpark override 尚未执行模型验证。CPU/GPU 数学、完整 wheel 和实际请求结果另记。


Triton GPU 数学夹具首先复现原生 align 的 HCU 320-thread launch 超过 256-thread bounds，随后非法访存。固定 DAS 的同一 align 明确记录并修复该问题。本轮补齐其 HCU Triton count/prefix/sort、padding sentinel 和无效专家映射，公共入口 AROUND 在其他平台委托原实现；当前合同 369 项。原故障证据 logs/w4a8-triton-current-dev24.log 保留，修复后数学测试另记，不把崩溃夹具称为通过。


实际数学检查：修复公共 HCU align 后，随机 INT4 两层 MoE/SiLU/路由/缩放的 GPU 输出与显式参考完全相同，最大绝对误差 0。另以 E=256、N=512、K=6144、top-k=8 的 GLM 四卡真实权重形状执行 warmup、Graph capture 与 replay，零输入/零权重结果正确；共 3 项检查通过。旧夹具的高/低 nibble 顺序错误已修正，失败日志保留；不是通过修改数学容差或算子绕过。证据 logs/w4a8-triton-current-dev24-graph.log 与 w4a8-source-alignment.json。完整模型请求仍待复验。

## 23. 2026-10-30 DeepSeek V4 当前 Base/Platform 执行接入

DeepSeek dev17 的旧模型替换仍调用已删除的 get_pp_group。按当前 DAS 拆分迁入 DecoderLayerBase/Platform 与 NonCudaDecoderMixin、模型/输出包装和所需 mHC/transport provider。模型、causal class 继续保留官方类身份，经原公共入口调用当前方法；显式 super owner 适配保证原类与派生类实例均只执行一次 nn.Module 初始化。当前 Model/causal 共 13 个实际不同方法沿 DAS 同步，旧 Decoder 三个方法替换退役为完整 Platform 类替换；注册同步更新所有已导入的 NextN 构造别名。

14 个选择定义还原 provider 导入、super owner/base 和未启用 mxscale 的惰性导入后 AST 与 DAS 相同。8 个 mHC 数据/状态类与官方 AST 完全相同，复用其类型身份，使 target、attention、DSpark 生产/消费一致；仅把 _mix_stats_impl/post 两项 HCU 差异函数接入同一当前实现。当前合同 376 项。固定 DAS 的 AITER in-tree helper 与版本化 CSV/JSON 原样打包，保留其 upstream-first 能力检查；当前容器缺少三项 gfx950 tuning API，沿 DAS 原逻辑记录 skip，不将其称为实际 tuning 验证。

HCU 不执行的 CUDA row-bucket replay/tail boundary 依赖改为首次实际使用时导入；当前 HCU maybe_create 按 DAS 返回 None。显式 dense-mxscale 仍需基线实际支持的接口，本轮保留默认 false 并仅在原 opt-in 分支导入该接口，不宣称 gfx950/CUDA tail/CP/PD 已迁移验证。没有为缺失算子制造成功结果或替代数学。

版本 dev25；真实原模型类入口、PP group/五 stream、Platform 状态、NextN 已导入别名和 mHC 状态身份的 CPU 回归、完整 wheel 与 GPU 模型复验分别记录。静态/构造通过不代表 DeepSeek 精度通过。证据 v4-execution-source-audit.json、v4-shared-mhc-types.json、v4-execution-env-specs.json 与 logs/v4-execution-current-dev25.log。


GLM dev24 已越过 Triton MoE，在 EAGLE draft forward 的 CP 资格 helper 读取旧 enable_prefill_context_parallel 字段时失败。固定 DAS parallel_hook 为 legacy CP 从 enable_prefill_cp 与当前 attention backend 派生该 alias；官方 bag 没有此字段。共享 HCU helper 现优先使用真实 legacy 字段，缺失时按同一派生条件读取当前 getter，排除 dsa/dsv4 的 MLA legacy alias；不伪造全局 bag 属性。NextN 公共 forward 回归改为真实经过 CP-disabled helper 分支，避免仅在 enable_cp_v2=True 时跳过原失败点。完整 CP/PD 仍未验证。

## 24. 2026-10-30 EAGLE 当前 KV plan 返回与 hidden-state 规则同步

GLM dev25 完成 target/draft Graph 后，在服务 warmup 的 EAGLE draft 调用触发旧包装器按二值解包当前三值返回。prepare_for_draft 已返回 (ForwardBatch, graph_flag, kv_loc_plan)，runner 位于第五个 positional 参数。包装器现只读取第一项补齐 DAS 的 mHC pre-norm 条件，原返回容器、KV plan 和其他项按身份完整返回；普通 GLM 不改 hidden-state 标志。

同时核对固定 DAS eagle_utils.eagle_prepare_for_verify 与官方均明确 return_hidden_states_before_norm=False；旧 HCU wrapper 强行改 True 已不对应当前路径，退役此一项 Hook 与函数。当前合同 375 项；不通过丢弃 plan、关闭 EAGLE 或伪造返回规避异常。版本 dev26，公共入口/调用者三值消费与完整服务复验另记。


DeepSeek dev25 已加载目标权重并进入 mHC Graph，旧 hcu_sglang.kernels.mhc 仍从官方 DSA utils 导入被移除的 round-robin CP 名称。改为同仓已接入的当前 HCU compat provider，保留当前拓扑与 round-robin/interleave 判定；实际模块导入和服务路径继续复验，不设置虚构 CP 状态。

## 25. 2026-10-30 GLM 精度失败与当前 DAS mHC 同步

GLM-5 INT4 dev26 attempt17 已完成 target/draft Graph、warmup 和 HTTP 请求，但算术、中文、英文三个响应均乱码且耗尽 1024 token，不能作为精度通过。主动终止余下请求，控制器清理完成，残余 PID 为空且端口关闭。实际 checkpoint 的三个 dense INT8 投影与 FP32 INT8 matmul/scale 参考误差均为 0；这只排查局部量化投影，未证明模型正确。

DeepSeek V4 dev26 attempt4 在 Graph 捕获进入旧 mHC 的 TileLang Allocate monkey patch 时失败。对照固定 DAS，当前 mHC 已删除该旧补丁并增加 HCU 小 batch split-K、AITER 物理维度压紧等路径。本次整体同步其 mHC 模块，只将 is_hcu 导入改为 plugin 检测；模块内所有顶层函数/类 AST 与固定 DAS 一致。没有通过关闭 Graph、mHC 或 AITER 避开问题。

真实 HCU 运行 8 token、4×7168 hidden 的 mHC pre，对照同源 _mhc_pre_torch：post 最大绝对误差 1.85e-6，comb 8.8e-7，BF16 activation 0.0078125；Graph 捕获及 replay 通过。初次探针误用了另一历史 mhc_pre_torch 辅助函数（其 post 额外乘 2），失败原日志保留，改用当前实际 dispatch 的 _mhc_pre_torch；生产公式未为测试修改。dev27 整体服务复验另记，GLM 精度仍待修复。Qwen3 dev26 attempt7 六请求再次通过；MiniMax dev26 attempt3 正在复验。

## 26. 2026-10-30 MLA INT8 反量化的 None block size 分支同步

继续排查 GLM 精度时发现旧 post_load_weights 通过 hasattr(weight_block_size) 判断 block quantization。当前 QuantizationConfig 即使 channel INT8 也显式带 weight_block_size=None，因此旧分支跳过 channel scale，w_kc/w_vc 留为原始 INT8。固定 DAS 已改为检查实际 block size 是否非 None；plugin 同步其整个 INT8 分支，分支 AST 与 DAS 一致。该修改保留 MLA 路径和 checkpoint scale，不改变注意力/量化后端配置。

新增以显式 None block size、非均匀 channel scale 的实际 post_load_weights 数值回归，检查拆分出的 w_kc/w_vc 是 BF16 且精确对应反量化值；旧 wheel 失败证据与修复后结果均单独保存。该局部问题修复不等同 GLM 整体精度通过，后续完整六请求复验另记。另补充 256 experts、高位 expert IDs 的真实 HCU W4A8 单算子数值参考通过，最大误差 0。

DeepSeek dev27 attempt5 已越过 mHC 并完成 decode Graph，在 verify Graph 遇到 HIP metadata factory 返回 None，而 HCU FlashMLA consumer 要求 FlashMLASchedMeta 对象。沿用当前 DAS HCU backend 的对象 metadata 路径，新增 HIP factory 的 HCU 定向 Hook，通过同源 get_flashmla_op 访问当前 flash_mla_interface provider；非 HCU 仍调用原 factory。合同增至 376 项。

## 27. 2026-10-30 GLM 六请求通过与 RowParallelLinear 融合能力接入

GLM dev28 attempt18-admission-retry2 使用原 EAGLE、FP8 KV、正常 Graph 和显式 DAS Triton W4A8，在四卡上严格 6/6 通过：323、北京、Paris、4、10、重复 323，均 finish_reason=stop。目标 verify batch 1–8、draft decode/extend Graph 已捕获；04:28:33 清理完成，无残余 PID、端口关闭。一次准入资源竞争只造成未启动的 pending_resources，随后控制器自动重试，没有同时启动两个模型。

DeepSeek dev28 attempt6 越过 HCU FlashMLA metadata 后，在共享 MLP 查询 RowParallelLinear.supports_fused_silu_mul_fp8_quant_input 时失败。同步 DAS 两个能力谓词与完整 Row forward 的融合输入消费实现，仅对 HCU 新量化参数的调用进入该实现；普通调用和非 HCU 交还原 forward。保留环境门控、kernel 可用性和真实 consumer trait 的组合判断，不用恒 False 或关闭配方开关代替缺失 API。新增 FP8 EnvBool 的默认 false 与 DAS 相同；DPSKV4 原有独立融合开关保持原值。

三个方法只限定真实官方全局 provider；能力方法挂到当前真实 RowParallelLinear，新增已有 forward 入口的 AROUND Hook，合同 377 项。回归覆盖能力/consumer 配对、FP8 q/scale/输出 dtype 经当前 Row forward 到 quant method、默认及非 HCU 委托。外部 LightOp 数学在该 CPU 数据流夹具中替换为可观察 quant producer，不能作为其 GPU 精度证据；完整 DeepSeek 服务继续复验。

## 28. 2026-10-30 共享 MLP 构造门控同步

进一步核对已失败的共享 MLP 路径，官方 DeepseekV2MLP.__init__ 将所有 HIP 都设为 use_fused_clamp_act_mul=True，而固定 DAS 明确是 HIP 且非 HCU 且 SGLANG_OPT_USE_FUSED_CLAMP_ACT_MUL。此前只同步 forward 留下初始化分支差异。本次迁入完整当前构造器；除该赋值外两个输入构造器 AST 完全一致，其他初始化、parallel_group 和权重处理没有省略。按 DAS 添加默认 True 的环境字段，HCU 选择 DAS 的后续 clamp 路径；这是源码中的平台资格判断，不是为跑通测试关闭配方开关。

新增构造器 Hook 后合同为 378 项。真实公共类构造回归保留 nn.Module 初始化，替换昂贵线性分配，验证 HCU 与普通 HIP/环境门控；完整 DeepSeek 服务仍需新版本复验。dev29 的第七轮在资源等待中出现多次准入竞争，实际 run_id 以控制器记录为准；未启动的 pending_resources 不计为模型失败或请求结果。

## 29. 2026-10-30 BW1100 DeepEP ABI、buffer 与量化路径同步

DeepSeek dev29 第七轮实际失败在普通 HIP AITER fused-clamp 包不存在，dev30 已按 DAS HCU 构造门控越过该路径。dev30 attempt8 随后在 Graph 的 low-latency dispatch 被 vendor Buffer 拒绝 use_fp8 参数。固定 DAS 已通过签名检测区分 upstream use_fp8 与 BW1100 quant_type/topk_weight ABI；本次迁入完整 DeepEP dispatcher 模块，保留 normal/low-latency、量化生产/消费、combine、event/overlap，以及 target/draft 共用最大布局 buffer 的管理。

仅替换现有 DeepEPBuffer 和 DeepEPDispatcher 两个公开类，其他 AST 相同的数据/配置类型复用官方身份；合同 380 项。HCU DeepGEMM 能力探测复用 DAS 的真实 deepgemm 导入检查，量化布局另要求实际选择 deep_gemm runner，不能因包已安装就切换 AITER/SlimQuant 的 dispatch。没有安装/替换系统 DeepEP，也不通过关闭 DeepEP、speculative 或 Graph 绕过错误。

CPU 回归覆盖 quant_type=0/2/3 与权重/scale contract、不支持 NVFP4 的明确拒绝、backend/能力/SlimQuant 选择、真实公共 dispatcher 模式选择及 target/draft 最大 buffer 布局保留。通信 kernel 由可观察 vendor stub 替代，不能当作真实多卡通信或模型验收；新 wheel 的四卡完整服务继续验证。


同一失败边界继续核对量化消费，当前官方 DeepEPMoE 没有 DAS 的 HCU channel-FP8 grouped GEMM 分支。因此同步其已验证的 legacy channel-FP8 producer/consumer：完整权重 pack/非持久 buffer、普通及 masked FP8 两层 GEMM、LightOp scatter/gather 资格与 fallback、SiLU clamp/FP8 quant。只在 DAS 同一 channel-FP8/SILU/非 OAI/无 local-shared 条件进入；其他模式委托原实现。旧配置类没有新增 local_shared_experts_without_dispatch 字段时读取其 DAS 默认 False，不声明该 opt-in 功能已支持。构造器同步 legacy flags 和 dispatcher quant config；checkpoint 后按 Source 打包并删除 canonical 权重，保留逻辑 shape。两个现有公开方法新增 AROUND 后合同 382 项；量化后处理复用已有合同目标。运行没有动态导入 DAS 源码。

## 30. 2026-10-30 V4 输出收尾 helper 接到真实模型类

DeepSeek dev31 attempt9 的 target verify Graph 已通过完整 body，包括 DeepEP vendor dispatch、HCU channel-FP8 grouped GEMM 和全部模型层，随后在输出收尾缺少 logits_from_body_output。该 helper 已位于当前 DAS 的 owned causal class，但实际公共 causal 类保留官方身份，原注册只覆盖已有方法交集，遗漏了这个新增方法。

HCU 注册现在把同一已迁入的 helper 接到真实官方 causal 类；不更改数学，不伪造隐藏状态。继续保留既有 forward Hook 及 Native 类身份，合同仍为 382 项；只补齐当前基线缺少的能力方法。公共 forward 回归直接走真实模型类到 helper/logits_processor，检查 pre-hc-head、aux/PD capture 和输出 flatten 的实际消费。Source body/helper 已成对同步，Graph 和完整请求须在新 wheel 复验。

## 31. 2026-10-30 normal DeepEP FP8 全局依赖补齐

DeepSeek dev32 attempt10 进入 normal channel-FP8 分发消费，在已迁入的 contiguous GEMM helper 读 get_offloader 时因遗漏导入失败。该 helper 的源模块额外导入当前官方已有的 get_offloader 与 copy_list_to_gpu_no_ce；本次显式接入这两个真实 provider，保留禁用 copy-engine 时的无 copy-engine GPU 计数搬移分支。

新增 normal 两层 GEMM/quant/scatter/gather 的 CPU 数据流回归，使用真实公共 DTO，检查 count、scale、clamp 与输出传递；外部 GPU kernels 由可观察 stub 代替。同步检查该 owned 模块顶层函数的实际引用全局名均存在，防止只跑 masked 路径而遗漏 normal 依赖。没有改精度容差或关闭 normal dispatch；合同仍 382 项，完整服务由下一轮验证。


全局依赖检查又发现 Native ep_moe module 不再 re-export scatter/gather/m_indices；相同检查在缺失时明确失败。对照 Source，scatter/gather 的现行 HCU-aware 实现亦不同于官方，不能只导入名字相似的旧实现。本次把两个入口及其实际函数依赖闭包和 m_indices fallback 放入 owned kernel provider，保留 Source LightOp 资格与原 Triton fallback；只适配 is_hcu 检测导入，所有选中函数 AST 与 Source 同一实现。未改变其他官方调用方。

## 32. 2026-10-30 V4 target/draft backend 分流同步

继续审查启动失败链，发现固定 DAS attention_registry.create_dsv4_backend 明确用 HIP 且非 HCU 才进入 DeepseekV4HipRadixBackend；当前插件遗漏该分流，前述 DeepSeek 轮次实际仍选普通 HIP 类。现在对现有 registry 函数及 draft decode/prefill 工厂增加 HCU AROUND，按 DAS 同一路径进入 V4 factory；其他平台委托原调用。registry dict 保存 callable，不会仅因模块函数被 Hook 自动更新，因此一并接好实际 ATTENTION_BACKENDS['dsv4'] 字典入口，保留原 callable 供非 HCU 委托。

当前配方 auto/FlashMLA 选择已迁入的 owned HCU Base/Multistep backend；不通过临时篡改 is_hip 或平台全局值选路。显式 TRTLLM/Mega、CP/PD 等模式不因本轮而新增验收。合同增至 385 项。前述普通 HIP 分支没有模型通过记录；正确 HCU backend 的真实服务验证另记。

dev33 已完成 6 项 normal/masked/全局依赖/权重别名/DTO/HCU kernel 回归；11 个 owned EP kernel 定义 AST 与固定 DAS 相同。真实 HCU byte scatter、per-token scale 与路由加权 gather 最大绝对误差 0，m_indices 有效行及 -1 padding 精确匹配。这些属于单算子证据，不能代替完整模型请求。

## 33. 2026-10-30 四卡代表模型验证结果

当前运行时代码提交 `86f3f70ac72e673627c816f546eaf647cb045cf9`，wheel `0.3.2.dev34`，SHA256 `45b88367f9fc3f9462eed414d24279fb7176dacb5f9c588733f0e7e0479d415a`；本地提交，未推送。当前源码/安装文件逐字节核验和 385 项完整 Hook 合同均通过，各次实际版本见下表。

| 模型 | 实际 wheel 目录 | 运行 ID | 物理 GPU | 严格请求 |
|---|---|---|---|---|
| qwen3-30b-instruct-tp4 | `site-dev26` | `qwen3-30b-instruct-tp4-aiter-attempt7` | 0,1,6,7 | 6/6 |
| minimax-m25-bf16-tp4 | `site-dev26` | `minimax-m25-bf16-tp4-attempt3` | 0,1,6,7 | 6/6 |
| glm5-int4-tp4 | `site-dev28` | `glm5-int4-tp4-attempt18-admission-retry2` | 0,1,6,7 | 6/6 |
| deepseekv4-fp8-tp4 | `site-dev34` | `deepseekv4-fp8-tp4-attempt12` | 0,1,6,7 | 6/6 |

六个确定性检查为算术、中文、英文、短阅读、代码结果与重复请求；最终答案及 stop 条件均严格通过。各服务结束后自有进程清理为空，端口关闭。Graph、EAGLE/DSPARK 与 DeepEP 按对应配方记录，具体捕获模式和参数偏移见原始运行配置与日志。

环境仍为固定官方 SGLang 0.5.22 加隔离插件，既有容器提供 DAS 0.5.18 依赖，cookbook 0.5.18 仅为配方参考。用户授权四卡 profile；本表不外推完整八卡配方、数据集精度分数、长上下文或性能基准。全量迁移台账保持独立状态。

仅在启动/精度失败处对照固定 DAS 代码，未启动 DAS 对照服务。原始证据在指定 test-model 目录的 README.md、results.json、runs/、artifact-dev 各版本 JSON 和 wheel-hooks-dev 各版本 JSON；历史失败完整保留。

DeepSeek dev34 attempt12 的日志明确记录 HCU owned DeepseekV4AttnBackend，用于 target/draft 的 backend 选择已与 DAS HCU 分流对应。attempt11 在静态比例 0.8 下因 target/draft 权重合计超过 KV 预算停止，框架测得最低可用比例 0.8175；成功轮使用 0.9，并保留 16K KV、8K context、Graph max batch 8、每卡至少 132000 MiB 空闲的准入检查。该变化为测试 profile 的显式容量调整，未更改运行时代码或隐藏原内存检查。

## 34. 2026-10-30 HCU 安装命名与文档一致性核验

当前 `pyproject.toml` 的 distribution、Python 包和 general plugin 入口分别为 `hcu-sglang-plugin`、`hcu_sglang`、`hcu`。本轮从干净代码提交构建 `hcu_sglang_plugin-0.3.2.dev34-py3-none-any.whl`，检查 wheel metadata/entry_points 和包目录，再隔离安装并在源码目录外检查 import 来源。唯一 general plugin 入口为 `hcu = hcu_sglang:register`，console script 为 `hcu-sglang-serve`；无旧包目录或 `hcu` 入口。该 wheel 的 SHA256 为 `79150616eb8c55e984317554addeed9faad82af42fe811d2f76516e8fc012675`，与前文远程历史构建分别记录，不因版本号相同替换历史文件哈希。

修正安装指南的 wheel/editable、metadata、严格加载合同、服务及卸载示例，当前合同显式指定 `--plugin-package hcu_sglang` 并先初始化 AITER 兼容。同步配置、回溯、排障、README 和相关 Skill 中仍将当前实现称作旧包的说明；旧版本实施记录、来源清单、兼容工具接口和历史文件名保持其来源语义。硬件接口 `is_hcu()` 不属于插件入口改名范围。

本轮仓库 72 项离线测试、L0 的 333 个 Python 文件/8 个 Skill、全部 Skill 元信息及 Markdown 链接/标题锚点检查通过。网页从原始文档重新构建，不直接修改生成 HTML。检查证据保存在本次 ignored artifacts 中。本轮未修改运行时行为、未在本机执行 HCU Hook/模型服务；wheel 名称与入口检查不作为模型精度或设备可用性验收。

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

bw46 HCU 4/5 在同一容器、同一 DTK 和同一 TP2 配置串行运行基线与融合版，MTP NEXTN 3/1/4，decode Graph BS=1。两个 rank 均确认 QKV、GDN 大投影和 MLP gate/up 使用预量化结果。两个基线实例的五个贪心样本逐字一致。对比融合版，计数和短算术两个样本一致，其余三个样本的文本有变化。短算术正常停止，计数生成 64 token 并执行 16 轮 verify。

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

以 plugin release `c47683ec` 和 SGLang v0.5.22 `baa9befa` 为基线。CPU 合同覆盖开关、设备和量化方案准入、provider 选择、prefill/decode/target verify 的 FP8 数据直通及 TP2 reduction。gfx938 kernel 可离线编译。nmz26 满卡，模型规模的 gfx938 数值、Graph 重放和性能待验证。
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

## 2026-11-26 NMZ Channel FP8 适配合入 0.5.22 release

- 范围为 GLM-5.3 Flash Channel FP8 的 HCU IFB 与 P/D。基线为插件 release `792f7d4` 和 SGLang v0.5.22 `baa9bef`，以功能分支 `43bb7b8` 为迁移来源。
- Release 保留现有 DSA 注册、KPool FP8 数据布局、Draft Extend 固定宽度与原生图捕获。NMZ 新增窄范围的 FlashMLA 长度对齐、空 verify 和可选 eager head gate。KPool 的查询量化及 cache 布局遵循 release 实现。
- 接入 GLM5Next 旧版视觉 processor。视觉 RoPE Hook 调整 0.5.22 现有位置嵌入方法的输出 dtype。Mooncake 接收和单图布局复用 release 的 P/D 注册与调度。
- 保留现有 W4A8、QSA、HiSparse、MoriDAS 和普通 mHC 分发。NMZ 增量包含 mHC 原生开关、gfx938 masked FP8 MODE 1001、显式 BF16 router、Draft 概率与 KDA ReplaySSM，以及 P/D prefill 的队列与 hidden metadata 调整。
- 本轮交付范围为冲突解决和本地门禁。八 rank 真实请求、Graph 同址换输入、端到端精度与性能需要用合并后的组合重新验证。

## 2026-11-27 GLM Flash CP Prefill 与 Mooncake 分离接入

- 在 Plugin `7165a1f`、Adapter `7ea3a71` 和 SGLang `baa9bef` 的组合上，CP Prefill 在分离启动检查退出。关闭 CP 后，模型构造又因旧 GLM indexer 模块路径退出。旧冻结组合在同机 E1/P8/D4 上完成过真图请求，P 使用 CP8。
- 恢复 GLM5Next HCU Prefill 的 CP-TP 组共享解析和 Mooncake 状态传输 Hook。沿用历史约束，包括 `interleave`、Mooncake、同一 TP/CP 组、单 PP/DP/DCP、原生 MTP top-k 1 和 Decode attention TP1。每个 Prefill CP rank 发送自己的线性状态，KV 及可复制状态由负责的 rank 发送。
- Attention 构造沿用宿主已绑定的 `Indexer` 与 `IndexerKPool`。普通与 KPool 路径继续使用模型的 `index_kpool` 选择。
- 分离实跑中 P 的 CP8 已就绪，D 在 Verify 图捕获时因 KPool 写计划为空退出。针对 4:1 KPool 的 Flash FP8 P/D 保留 256 的逻辑页和 64 的索引页，P 与 D 使用一致的布局。528 字节无 RoPE FP8 KV 写入沿用宿主分块量化和 Triton 写入。
- D 的 KPool 写计划生成后，Verify 将原始 TopK 与尾部 token 一起交给 FlashMLA。对于 attention CP1 与 528 字节缓存，复用 LightOp 从 FP8 缓存 gather 并解量化到 BF16，保留尾部索引并以 `-1` 填齐 64 列边界。Graph 捕获使用预分配的 gather 输出。
- 该组合完成 E1/P CP8/D4 启动及 D 的三类 MTP Graph 捕获，首张真图完成编码。P 原先在 HCU 自有 KDA 路径读取了未创建的通用 dispatcher。仅通用 dispatcher 负责初始化 checkpoint 元数据；实装 LightOp 未导出 v2 ragged TopK 时沿用现有 ragged 实现。
- 完整 E/P/D 真图、跨 rank 状态迁移、Graph 同址换输入、性能和数据集精度仍待分别复验。

## 2026-11-27 GLM Flash Channel FP8 IFB KPool

- 原样 Plugin `1947346`、Adapter `7ea3a71`、宿主 `baa9bef` 在八卡 IFB 启动时将逻辑页设为 64。八个 rank 开始捕获 Target Verify Graph，rank 2 在 `_forward_cuda_target_verify` 因缺少 KPool 写计划退出。
- 对 CP1、DCP1 的 Flash Channel FP8 IFB 复用已接入的 256 逻辑页、64 索引页和 528 字节 KV 的 FlashMLA gather。使用原有 Channel FP8 权重、动态 per-token FP8 激活以及 FP8 KV 读写。调用、同址换输入重放、性能与端到端精度分别复验。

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

本轮接手 KV/PD/distributed/native 共 104 条；其中本范围 CPU-first 为 19 条。新增 [CPU 方法实现](../hcu_sglang/mem_cache/cpu_cache_methods.py) 与 [窄 Hook](../hcu_sglang/mem_cache/cpu_cache.py)，由 allocation 注册入口接入。当前抽取 token-major Mamba 共享 entry 偏移、超大多模态条目拒绝、HF3FS/SeaweedFS Mamba TP 键、TensorCast packed 检查、StorageAttachment 双窗口阈值/清理及 Mamba external-linker 生命周期，保留官方类身份和非 HCU original 回退。来源定义与文件 SHA 见 [独立合同](../tests/contracts/cpu_cache_sources.json)。此处为进行中记录，尚未完成本轮验证；不记 verified，也不据此关闭其余条目。


## 2026-11-05 CPU 缓存许可、来源登记与文件头门禁

按本轮合规审查，给 [CPU 方法副本](../hcu_sglang/mem_cache/cpu_cache_methods.py) 原样恢复 Tensorcast 的 SPDX 与 SGLang 版权两行，并补入 [第三方清单](../THIRD_PARTY_NOTICES.md)。方法正文未改动；[逐定义合同](../tests/contracts/cpu_cache_sources.json) 继续固定 20 个来源定义，不把局部抽取描述为整文件等价。

运行时来源合同 新增 extracted_files 与 adapter_files：前者固定 CPU 方法目标 SHA、七个来源文件 SHA 并引用逐定义合同；后者登记 CPU Hook、模型 registry 和五个 entries 文件的目标 SHA、所接来源 SHA，明确为本仓原创接线，不伪装成来源整文件副本。原 files 的可逆差异语义保留。两份来源合同同时保存来源原始头部行供离线检查。

[L0](../ci/l0_gate.py) 按来源注册表检查：来源路径、SHA256、原始头部与 source_declaration 必须齐全；有声明时逐字保留，只有一种声明时保留该声明；无声明时明确登记“来源无声明”，不补造归属。抽取副本逐来源登记，原创接线仅核验来源记录，不强制复制来源头。新增 门禁回归 覆盖无声明、部分声明、元数据缺失、正文伪造头部、替换原版权、空文件绕过和原创适配边界；扩展 来源测试 核验新登记与去重。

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

回读固定 DAS HEAD，核对 CP LayerSplit 包入口、deepseek_v4_layout、pool_base、transfer 四份现有 owned 文件。逐字节反转声明的 import 差异后均恢复来源 SHA，计算正文没有其他变化；来源没有声明时仅登记“来源无声明”。完整映射和静态调用方见 [本批审查](../plans/hcu-kv-cpu-review-20261105.json) 与 来源合同。V4 sizing 和 CP pool 调用 layout、CP pool 继承 base；公开 setup-state 适配及 owned protocol/Mooncake 使用 transfer。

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

固定 DAS HEAD 的 layer_split.py 仅含 MainKVPagePlan、_build_unique_physical_pages、build_main_kv_page_plan 三个定义。本轮在 [既有 owned 模块](../hcu_sglang/mem_cache/dsa_cache_layer_split.py) 恢复来源 docstring 与完整声明，三个定义含 decorator 逐字相同；未修改 page-plan 算法。来源 SHA256 为 1c253a2104e15179f8585d35c17f70c3bcc41cabaf1dad041d9aa61ea23efa30。在 定义合同 增加第九组，并在 来源合同 明确仅覆盖这三个定义；其余 LayerSplit pool 不据此关闭。正式 dsa 注册、DSA utils 与 GLM CP 调用链已静态审查。[本批审查](../plans/hcu-kv-cpu-review-20261105.json) 和 [迁移处置](../plans/sglang-das-decisions.json) 登记本条 implemented，累计 12 条，104 条中其余 92 条未因本批工作闭合，不晋升 validated/verified。

容器 Python 3.10.12、Torch 2.11.0，HIP/ROCR/CUDA_VISIBLE_DEVICES 均为 -1。完整模块测试 dsa_plan_fix 尚未加载：首次导入触发 GPU 属性探测，加入显式硬件夹具后仍在 fp8_utils 的 capability 比较报 TypeError；两次均退出 1，不能计通过。改用固定源码显式 namespace，来源与 owned 各 7 例：空批、history/current 去重与 dummy 过滤、重复 request、非法 page、负 length、请求行不足、表容量越界；包含 dataclass 对象身份断言。合计 14 例通过，进程退出 0、4.217 秒，CUDA 未初始化。日志及脚本为 artifacts/kv-cpu-20261105/page-plan-mha-cpu-diagnostic*；完整导入失败日志 page-plan-runtime* 保留。此结果不代表真实模块/Hook/CP consumer 执行。

同一 namespace 探针核对 MHA.set_kv_buffer：DAS 有 FP8 clamp，插件继承官方方法而在 _store_kv_layer 实现 HCU page 布局。首次探针预期官方将越界值写成 NaN，但该断言失败（退出 1、4.855 秒）；复核实测 Torch 2.11.0 CPU 的直接 cast 已将 +/-1000 饱和为 +/-448，两侧写入字节均为 [126,254]、NaN 数为 0。因此未复现 CPU 数值差异；仅登记静态 clamp 差异和 HCU/真实模型范围未验证，不记实证缺陷，不作为 r04 归因。失败日志 page-plan-mha-cpu-probe* 与新诊断产物分别保留，诊断中的 runner import 与官方 storage callback 均为显式夹具。

未验证：完整模块/正式 Hook 的 page-plan CPU 用例、真实 CP/PD、多进程、GPU、模型数值与性能、wheel、导览浏览器渲染/交互/窄屏。未改 MHA 算法，未启动服务，未 commit/push。容量差按已确认口径归档：A 权重驻留后可用显存少 0.29 GB，KV 少 8064 token，Mamba 槽 652 对 654，原因未定位，不视为已对齐。本轮门禁结果随后追加。


page-plan 批实际门禁（宿主 Python 3.10.19）：execution build/check、guide build/check、git diff --check 全部退出 0；L0 653 个 Python、8 个 Skill、0 errors，23.294 秒；全仓 unittest 157 项、144 通过、13 skipped，测试 10.134 秒、进程 10.293 秒，退出 0。此前 GLM 合同三处失败本轮未再出现，不覆盖旧失败记录。命令、返回码和合同前后 SHA 见 artifacts/kv-cpu-20261105/page-plan-gate-results.json；此结果是下面两份来源合同登记前的快照。

### 2026-11-05 cleanup 与 CP utils 完整副本审查

[cleanup](../hcu_sglang/mem_cache/cleanup.py) 与 [CP utils](../hcu_sglang/mem_cache/cp_cache_layer_split/utils.py) 均与固定 DAS 来源逐字节相同，无反向替换；SHA256 分别为 a3a347d73b6cdf1e48f4ef446d6b7ec51f14f17afac969d4abdf42731c3c0b3c、ebc80c484f4abbb729a3c32853e14c63b38e1b0c14689a72f28ac8a1679ecec8。两来源无声明，只在 来源合同 登记“来源无声明”，不补造归属。现有 common/PD prefill 与 CP pool_base/layout 调用方已审查；PD 正式注册路径为顶层 disaggregation → disagg.integration → prefill.register_hooks。回读共享处置表发现这两条原已 implemented，因此本轮仅增强审查/来源合同和 CPU 证据，不重复算状态晋升。本批审查共覆盖 14 条 implemented，104 条中另 90 条未因本批审查闭合；均不晋升 validated/verified。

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

同时清除插件侧的空钩子：`hcu_sglang/models/qwen/qwen3_5.py` 的 AROUND 直接 `return original(...)`，四个 import 均未使用，DAS 的 qwen3_5 也没有接 fused RMSNorm+RoPE。已从 [插件入口](../hcu_sglang/__init__.py) 移除该模块的导入与 `register()`，并从目标合同删除该字符串，新增 回归 断言入口不再引用该模块、全插件没有模块注册该目标、合同不再声明它。源文件本体尚未删除，等用户确认后再删，避免违反“删文件先问用户”。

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

配套实验（26 上做，一轮只改一个变量，命中条件只有 `max_abs == 0`）：① 把 `bf16_gemm_backend`/`fp8_gemm_runner_backend` 固定为与 B 相同实现；② 若①不为 0，只停 `layer_boundary` 钩子、其它全留。gfx936/47 的观测不得外推到 26。

**后续实测（2026-11-06）：判据B 已作废。** B-vs-B 两轮（47、同 prompt、同 greedy、各重启一次）逐位相同——27/27 张量键一致、五层 max_abs 全 0.000e+00、64 层哈希全等、embed 相同。同侧噪声基线为零，故 A-vs-B 的差异不能归因噪声；数值结论只剩两种：找到算子并对齐，或如实记为“数值不等价、源头未定位”。判据定义、作废依据与未验证项见 `artifacts/kv-cpu-20261105/criterion-b-noise-baseline.json`。未 commit、未 push。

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

**二、26 与 47 两台机器的 `sgl_kernel.l2norm` 可用性（实测，互相矛盾的说法已裁定）**

```text
26（nmz26，容器 yangyn_sglang_plugin_1022，镜像 562c59c8…，torch 2.11.0，sgl_kernel 0.4.6.post1）
  直接 hasattr(torch.ops.sgl_kernel, "l2norm")          → False（新进程、未导入 sgl_kernel 时）
  from sgl_kernel import l2norm                          → ImportError: cannot import name 'l2norm'
  执行 DAS 原始 try/except 之后                          → _has_l2norm_cuda = True，算子 sgl_kernel.l2norm
47（bw47，容器 sglang-agent，同版本 sgl_kernel）
  同样路径                                                → _has_l2norm_cuda = True，算子 sgl_kernel.l2norm
```

结论：**两台机器上 vendor 快车道都可用**。26 上出现「不可用」的读法来自检查顺序——`from sgl_kernel import l2norm` 虽然抛 ImportError，但这次失败导入已经把 sgl_kernel 的算子库加载进来并注册了 `torch.ops.sgl_kernel.l2norm`，所以 DAS 的 `except` 分支随后 `hasattr` 得到 True。新进程里先直接 `hasattr`、或先查 `torch.ops.sgl_kernel`，才会得到 False/ModuleNotFoundError。因此「这条 1 ulp 分歧是 47 特有、26 上两侧都回落 Triton」不能用该现象支撑，仍须在 26 上跑 A/B 的 layer 0 对比。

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

**七、l2norm 闭环：47 上从 layer 0 到 layer 63 逐层零差**

kimi 在 47（gfx936、BF16 KV）上完成验证：迁移落地后 A 侧两次独立启动（`/flush_cache` 后）自证 `A_m1 = A_m2 = 4f33666a`，`max_abs 0.0`；新 A 与 `B_ref` 在 `|1081` 键上逐层比较，layer 0/1/4/8/16/32/48/63 全部 `max_abs = 0.000e+00`，两侧哈希同值（`4f33666a / 544deb94 / 40b91b8e / e49ccccd / 2bdb650c / 4a5dbfe6 / c7d8f2d4 / 85a35a27`）。迁移前的旧 A 基线 `7919f29e` 作废。

因此本条的定性是：**这是「少迁一个文件」导致的系统性差异，不是 kernel 不兼容**。DAS 给 `fla/l2norm.py` 增加了 vendor 快车道，插件没有迁这个文件，A 就一直走官方 Triton，B 走 vendor 算子；两侧调用点相同、权重逐字节相同，差异只来自同一个调用点落到不同实现。迁入后级联放大消失，原先按端点反推的「约 16%/层」放大率不再成立。**不需要在「逐位一致」和「融合性能」之间取舍**：vendor 算子本来就比 Triton 快。

**方法沉淀（可提前发现同类问题）**：这类缺口可以用「运行时 op 集合 A-vs-B 对账」提前暴露——**B 有而 A 没有的算子即嫌疑**。本轮的 `sgl_kernel.l2norm.default` 就是先从那轮 ops 差集里看到的（当时因 R8 未通过只作旁证），再由三树静态比对定位到具体文件。以后每次 A/B 轮次都应顺带落一份 op 集合差集，作为「少迁实现」类缺口的早期信号；注意该差集本身不能作为数值结论，只能作为线索，数值结论仍须双侧 R8 通过后按 ulp 归一化给出。

**边界（如实框住）**：结论只在 47 上成立；26（gfx938、fp8 KV）才是目标环境，未复核；性能影响未测；`r02`/`r08` 两条文本分叉在新代码下未重跑；旧 A 代码下产出的一切数值结论（BF16 `r04` 18.64 nats、各轮 layer 0 `1.562e-2`、`r02`/`r08` fail、`f1dc72a1` 相关轮次）随根因修复全部失效，须用新代码重跑后才可再次引用。未 commit、未 push。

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

**三、环境口径**：闭环与门禁脚本需 Python 3.10（`from __future__ import annotations`），宿主机默认 `python3` 是 3.6，直接跑会 SyntaxError 并被误判为回归；容器 `yangyn_sglang_plugin_1022` 内 `python3` 为 3.10.12，本轮全部门禁均在容器内执行。

验证：closure 重建 `files 1464 / implemented 130 / in_progress 66 / pending 646 / separate_component 592 / upstream 30 / missing_decision 0`，`--check` rc 0；全仓 `Ran 187 tests, OK (skipped=13)`；`L0 passed`（672 Python / 8 Skill / 0 errors）。未 commit、未 push。

**十、阶段二支撑：0.6B 逐层 dump 驱动参数化与 pending 待办补齐**

**一、`ab.sh` 新增 `layerdump` 子命令（0.6B / 27B 同一脚本，参数全走环境变量）**

```text
AB_MODEL                模型路径（容器内路径）
AB_TP                   TP 大小（config.env 由写死 TP=2 改为 ${AB_TP:-2}）
CARDS                   卡号（沿用原有变量）
AB_MEM_FRAC             显存比例（沿用；26 上 0.6B 建议 0.12–0.15）
AB_KV_DTYPE             KV 类型（沿用；26 目标 fp8_e4m3）
AB_CONTAINER            容器名（config.env 新增 ${AB_CONTAINER:-yangyn_sglang_plugin_1022}，47 上为 sglang-agent）
ATTN_DUMP_TOKENS        dump 命中 token（默认 1078；0.6B 短请求需显式传小值）
ATTN_DUMP_MODEL_MODULES 需要打层钩的模型模块（默认 sglang.srt.models.qwen3_5,sglang.srt.models.qwen3）
PORT_A / PORT_B / RUN_ID / OUT 沿用
```

`layerdump` 的流程：清掉容器内旧 dump → 起 A → 等就绪 → 发 `requests.jsonl` 首条请求 → `docker cp` 取回 `layer-dump / layer0-ops / layer0-weights / layer0-taps / tensors.pt` → 停 A → 对 B 重复 → 容器内跑 `compare_dumps.py` 比对。两侧 PYTHONPATH 前置 `dump_shim` 并注入 `ATTN_DUMP_SIDE/TOKENS/MODEL_MODULES`，仍只 kill 自己 pidfile 里的进程。

26 上 0.6B 的调用示例（`/mnt/qwen3/Qwen3-0.6B` 为容器内实际路径）：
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

实际验证（bw47 / `yht-plugin-qwen38-dtk2610-bw47-1104` / DTK2610 / 物理卡 4,5,6,7 / 2026-11-05）：PD 拓扑为 P `TP2+EP2`（卡 4,5）、D `TP2+EP2 + attention-DP2`（卡 6,7）、mooncake over TCP；`17*23` 端到端返回 391 且 `finish_reason=stop`。SLA（1024 输出、radix cache 开启、实测缓存命中 85%）三档 TTFT/TPOT P90 为 64K 1.62s/15.39ms、128K 3.15s/18.88ms、256K 9.96s/15.53ms，均满足 10s/15s/15s 与 30/40/50ms 门限；同机 IFB 单实例（TP4+attention-DP4+EP4）为 1.59s/15.96ms、3.63s/14.23ms、12.48s/17.51ms。回归：新增 `tests/runtime/fix_pd_official_host.py` 8 项；既有 PD runtime 测试 `fix_pd_transport`(8)、`fix_pd_decode_hicache`(5)、`fix_pd_dspark_worker`(6)、`replay_validation_cpu`(5) 全通过；L0 门禁通过（583 Python / 8 skills）。

未验证模式：本次 PD 因节点资源受限只跑通 TP2，未测 TP4+TP4 同口径；decode 侧 radix cache、PD 下的 HiCache/HiSparse、DeepEP、PD 角色切换、多节点与 RDMA（本机无 IB，mooncake 走 TCP）、其他模型/量化均未验证。`_send_kv_metadata` 的 hook 注册使本仓实现在官方线上首次真正生效；与官方 v0.5.22 逐行比对，本函数除按接收方签名过滤未知 kwarg 外与官方完全一致（官方本就含同一 time_stats 记录），注册 hook 的净行为变化即 kwargs 过滤本身。完整 unittest 套件在本容器内 20 分钟未跑完，中途仅 `test_tool_contracts.test_verifier_cli_failure_is_nonzero` 报 ERROR，已在未改动的干净工作树上复现同错，与本提交无关。
**已由 kimi 在 47 上取到的 traceback 校正（该假设作废，lightop RMSNorm 无关）**：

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

验证边界：以上为静态排除，未实际运行；`0.6B 在 47 上 B 是否同样失败`是区分「模型相关」与「机器相关」的关键实验，由 kimi 的 47 对照顺带给出。未 commit、未 push。

**十二、阶段二验收记录（47：精度与性能；26：精度已验证、性能未验证）**

本节的数字全部来自 47（gfx936、BF16 KV、Qwen3.6-27B-INT8-w8a8、TP2）与 47 上的 0.6B 缺陷复现。**26 的精度结论见本节下文（A1=A2 与 A=B 文本均 8/8 逐字一致、逐层 dump 45 键张量全等）；26 的性能未验证（用户要求停止，只有一轮标定，不作结论）。**

**一、精度（47）**

```text
l2norm 迁入后 A/B 逐层 dump：layer 0/1/4/8/16/32/48/63 全部 max_abs = 0.000e+00（|1081 键）
A 侧两次独立启动逐位相同（A_m1 = A_m2 = 4f33666a）；旧基线 7919f29e 作废
确定性文本：r02、r08 在新代码下 A/B 逐字一致（8/8 请求；独立复算 id/text/usage 哈希
  r02 两侧 d3582051242f、r08 两侧 d372fb258587）
```

**二、性能（47，同配方）**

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

**三、26（目标环境）——精度已验证、性能未验证**

26 上已取得（本轮之前的窗口，本 bot 本轮独立复算）：

```text
文本   A1/A2/B1 三次运行的 8 条请求：A1==A2 8/8、A==B 8/8（按 text + prompt_tokens + completion_tokens 哈希；
       r02 99 字符/54 token，r08 430 字符/225 token）
张量   test-results/ab/dump26/{A,B}/tensors.pt：45 个键两侧全存在、形状一致、torch.equal 全等（mismatched 0）
       注意 layer.json 只含 layer_0_in / layer_63 两个哈希键且两侧相同，kimi 报的“8 层×3 行”来自 tensors.pt
性能   仅一轮标定（test-results/runs/verify26-cal-A）：该轮 8 并发 token 集 {r01 4, r02 42, r03 18, r04 6,
       r05 4, r06 32, r07 51, r08 208}，与 47 不同 → 26 性能「未验证（用户要求停止）」，不进性能结论表
遗留    layer.json 的 sha 与 fa.json 在 26 上存在首调用捕获缺陷（A 的 json sha 与自身张量重算不符；
       FA 页 1/2 不同但 layer_4 逐位相同），这两份快照不能用于 A/B 比对，已记工具 todo
```

27B TP2 仍起不来：`yuanyuan` 的 `rye_sglang_dpsk-v41` 占 119.5–120.8 GB/卡（Total 147.44 GB，余 26.6–28.3 GB），
`rest_memory` 为负 → 容量不足，非参数问题。0.6B 替代路径不可用：B 侧 fused rotary dtype 缺陷（见第十一节）。

**R18 口径（批组成）**：26 上同一请求串行 54 token、并发 42 token；47 是 33/54。这是批形状影响输出的又一次体现，
两侧行为一致、各机自身稳定，**不写成跨机差异证据**。


**推送前基线**：`HEAD = 6005118`（164 文件，+64136/−1628，分支 main，ahead 1 / behind 0，未 fetch）。
本节与交付记录的文档同步（SHA、性能 R19 口径、26 结论、R18 表述）作为其后的一次补丁提交；
push 到 origin 仍未执行，等用户明确确认。

**四、已知不透明点：插件不是透明替换**

两侧在 HCU 上都走 `rotary_embedding/base.py` 的 fallback 分支，差别在被调 kernel：A 由插件的
`HcuRotaryFallback`（`hcu_sglang/layers/rotary.py:85-107`）在调用前把 fp32 `cos_sin_cache` 转成 `query.dtype`
（带 memo、不改原张量），B 无此包装，fp32 cache 直接进入 `sgl_kernel.rotary_embedding`。
证据为插件代码 + `tests/test_rotary_fallback_dtype.py`（3 项 CPU 通过），**不是运行期取证**（两侧分支命中日志未打印）。
含义：27B 上逐位一致只说明该模型上这层转换无副作用，**不等于插件对所有模型都是 no-op**。

本提交的干净分支 `feat/qwen38-pd-disagg-clean` 于 2026-11-06 基于 upstream 最新 `release/sglang_v0.5.22@c6b0998` 直接 cherry-pick 实测提交 `a1a57ef` 生成，无冲突；三处缺陷在最新上游仍全部存在（`prefill.py:1459` / `prefill.py:1998,2072,2428,2642` / `decode.py:2386`）。改动文件与 `a1a57ef` 逐字节相同，L0（584 Python / 8 skills）与 `fix_pd_official_host.py` 8/8 在该分支复跑通过，服务与 SLA 结论沿用同日 bw47 实测。配套 adapter 无需改动：upstream `release/sglang_v0.5.22@0d5d73b` 与实测用 `2d43c67` 整树哈希同为 `f7c1dc4`。
未 commit、未 push。


## 2026-11-04 保留 HCU 底座已声明的 ServerArgs 字段

完成模块/行为：`hcu_sglang/server_args.py` 在安装兼容属性前，通过底座的 `field_names` 查询真实声明字段。已声明的 `minimax_opt`、`hy3_sp` 保留底座实现；仅未声明字段沿用现有兼容处理。HYGON-AI/sglang-das 的 `v0.5.22.plugin`（`15c7204b7a3b`）已声明这两个可写构造字段，原先用只读 property 覆盖后，`ServerArgs` 初始化报 `AttributeError: property ... has no setter`，GLM-5.3 CT W4A8 服务无法继续启动。

实际验证：在 DTK26.10 配套镜像中导入指定底座的真实 `ServerArgs`，执行 `ensure_choices` 后，以 `minimax_opt=True`、`hy3_sp=True` 构造成功且值保留。组合服务已越过此错误，随后因缺少 Python `soundfile` 依赖退出；构造检查日志为任务产物中的 `server-args-constructor-check.log`，服务对照日志为 `server-combined-v2.log`、`server-combined-v3.log`。底座跟踪源码未修改，未新增单测。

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

在节点 21 直接执行实际 JIT API，对 BF16/FP16、GPT-J/NeoX、连续/带 stride 视图的 8 种组合做 FP32 参考计算并按输出类型舍入；全部通过，Q/K 最大绝对误差均为 0。证据为任务产物 `rope-jit-check-v3.log`、`rope-jit-check.json`。组合 v7 已越过 RoPE，随后停在独立的 MLA concat CUDA 头文件缺失问题。本次仅提交 RoPE 兼容修复和记录，未新增单测；完整模型及 P/D 验收继续进行。

## 2026-11-04 MLA concat JIT 的 HIP 拷贝与空批次

MLA concat overlay 的 CUDA 专用头文件和 PTX 访存阻止组合 v7 warmup。沿用 adapter 既有可移植处理：HIP 使用现有公共头、逻辑 32-lane ID 与相同类型的直接加载/存储；保留 CUDA 路径及原版权来源说明。TensorMatcher 在 HIP 校验 ROCm 设备，launch 使用 256 threads，并对零元素输入直接返回，避免零 grid 导致 invalid configuration。拼接始终只拷贝原始 BF16 位模式，没有反量化或修改激活量化。

节点 21 的实际 JIT API 检查完成 11 个输入组合：Q 的 8/64 heads、连续/带 stride、空/非空，以及 K 的广播拷贝和空输入；全部与 Torch 拼接精确一致。8 个非空组合另在 graph 捕获后改写输入、清空输出，再 replay，结果仍精确一致。证据为 `concat-mla-check-v4.log`、`concat-mla-check.json`。检查只注册所需 JIT overlay、使用实际编译核；全模型验证继续进行，未新增单测。

## 2026-11-04 CT W4A8 的 DeepEP 低延迟 INT8 分发

四节点 v3 的 prefill PP2/CP8 已就绪，decode TP16/DP16/EP16 在目标 graph 捕获时由原生 W4A8 消费者拒绝激活类型。指定底座在 `CompressedTensorsConfig.get_quant_method` 中为合格的 CT channel W4A8 + DeepEP + DeepGEMM 选择 `HCUW4A8Int8DeepEPMoEMethod`，保留 CT checkpoint 配置与加载格式，复用其 W4A8 专家实现；该方法已声明 normal/low-latency INT8 和 producer event。独立 CT scheme 的 BF16 normal 配置不是此次 DeepEP 实际入口。

首次修复 b6d8448 给低延迟 setter 补写配置并放开 DeepGEMM 下的 W4A8 vendor 分支，v4 仍由同一消费者校验拒绝。随后 bootstrap 检查确认 native/TBO 均实际引用 plugin dispatcher，但 adapter 的旧 `HCU_DEEPEP_BRIDGE` 已把 vendor `quant_type` API 包成 `use_fp8`，使 plugin 的 ABI 检测为 false。原始失败和 CPU 检查保留于 `candidate-pd/server-v4-node23.log`、`candidate-pd/dispatcher-bootstrap-v1.json`；setter AST 检查仅证明配置赋值，不证明实际路径生效。

现撤去多余的 setter 补写，保留唯一必要的 plugin 行为：已有 `hcu_w4a8_int8_dispatch` 契约可进入 vendor INT8 分支，即使 runner 为 DeepGEMM。关联 adapter 配方设置已有 `HCU_DEEPEP_BRIDGE=0`，保留原生 vendor API，让底座/plugin 处理两种 API。没有修改 checkpoint、重打 SlimQuant 标签、删除 INT8/FP32-scale 校验或关闭目标 graph；实际 P/D 复验继续进行。未新增单测。

## 2026-11-04 MTP 融合 EH norm 的 HIP launch bound

decode v5 已越过原 INT8 错误，但 MTP graph 的实际日志提示 hidden6144 的 EH norm 按 768 threads 启动，而设备代码缺省 launch bound 为 256；不能将后续 graph 捕获完成视为该算子数值有效。overlay 在 HIP 下以现有 `host::norm::get_cta_threads` 声明准确 launch bound，保留线程数、归约、权重乘法与输出拼接；CUDA 路径保留原声明。TensorMatcher 在 HIP 使用真实 ROCm 设备类型。

节点 23 通过实际 JIT API 完成 20 个组合：BF16/FP16、hidden6144 的 0/1/6/128 tokens、连续/行 stride，以及 hidden7168/8192。按底座既有 FP32 参考和 `rtol=atol=1e-2` 检查全部通过，16 个非空组合各做两次变输入/权重且清空输出后的 graph replay，共 32 次；未改变误差门限。原始 launch-bound 日志、编译日志和结果保留在任务产物 `candidate-pd/server-v5-node23.log`、`candidate-pd/fused-eh-norm-check-v1.log`、`candidate-pd/fused-eh-norm-check-v1.json`。此组件检查不代表完整 MTP、生成或 P/D 通过，未新增单测。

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

按用户指定，VP 迁移以原生镜像实际实现为准，源码参照为 [maxiaobetter/sglang-das 的 glm5.3-w4a8 分支](https://github.com/maxiaobetter/sglang-das/tree/ac17298aeae1b149a17c4ce964619c782832d6a4)。固定提交与逐文件 SHA256 保存在 [VP 来源记录](../plans/glm53-vp-source.json)。从节点 23 原生容器只读提取的 VP 核心、EAGLE worker、logits processor、speculative 参数校验四个文件均与该提交逐字节一致。

镜像的 worker 显式传入 TP / 节点数作为 local_world_size，并持有 draft_lm_head_vp 状态；不能用之前 HYGON 盘点基线的另一份实现替换。全量 HYGON / 社区差异清单保留其原始基线，VP 的实际迁移来源单独固定，不能将两个来源混作同一版本。

此次完成来源核验，未修改推理代码，未验证迁移后的分发、数值或 graph。后续须以这份镜像实现核对参数入口、状态、collective、logits 消费及 graph 重放，再形成 plugin 运行时提交。

## 2026-11-05 VP 插件迁移候选

新增 `hcu_sglang/speculative_vp/`，归属 plugin，未改社区 SGLang 或 adapter 运行时。核心 `core.py` 与上述镜像文件逐字节相同，保留节点内分组、权重分片连续转置、固定 gather 缓冲区、RCCL 捕获前预热、scale/softcap 顺序与确定性 top-1 合并。

接入链为 CLI → plugin 进程配置 → 配置解析后约束检查 → EagleDraftWorker.init_lm_head → plugin 核心 → LogitsProcessor.forward → EagleDraftWorker.draft_forward。命令行沿用 `--speculative-draft-lm-head-vp-size`，由 `HCU_PLUGIN_DRAFT_LM_HEAD_VP_SIZE` 传给子进程，默认 1；没有修改社区冻结配置字段。社区 attention DP 字段为 attn_dp_size，因此将镜像的旧 dp_size/enable_dp_attention 检查映射到该字段，未放宽 TP=attention DP、CP1、PP1、节点内整组等约束。

初始化在当前有效 init_lm_head 完成共享后读取 draft 模型的 lm_head.weight，worker 与 logits processor 持有同一 VP 实例。LogitsMetadata 的 AFTER 钩子携带原生 spec_input_type 门控；只有 EAGLE_DRAFT 的 decode/idle 使用 VP，prefill、draft extend、普通 LM-head 与关闭状态回到当前有效 original。保留社区 LayerNorm SP 的 gather。输出复用既有 plugin LogitsProcessorOutput，top-1 的紧凑分数不作为完整词表概率使用。

消费者基于固定社区 draft_forward 保留当前接口，只补入镜像的 VP 三处行为：关闭 CUDA topk1 链直接写入、消费 VP token/probability 并递增位置、按真实词表大小检查 token 范围。拒绝采样、动态步数、多层 EAGLE、LoRA、FP32 LM-head、token map 等不支持组合仍拒绝。Graph 继续经 worker 的 draft_forward 调用；未添加另一份 graph runner。

验证状态：源码一致性及静态接口核对已执行；本地 CI 等价 lint、语法与结构门禁记录见本次提交。真实 collective、所有参与 rank 的 idle/non-idle、同输入输出对拍、更换输入 graph replay、初始化共享权重的实际身份及元数据旧引用仍未验证。此候选不得直接替换正在进行精度排查的主对话环境；先补齐上述组件证据，再做整模型验证。全量归属整理仍在进行，VP 候选不代表 LayerSplit 或其他功能已经完成。

## 2026-11-05 LayerSplit 接线与镜像增量候选

核对节点 21 原生容器的 DSA LayerSplit 池、KVCacheConfigurator、ModelRunner 和 CP helper，四个文件与用户指定 ac17298 分支逐字节一致，见 [LayerSplit 来源](../plans/glm53-layersplit-source.json)。既有 plugin 池方法与镜像逐项 AST 对照，除两项环境变量能力缺失及三项社区接口兼容外，方法 AST 相同；该检查不是执行验证。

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

参考环境为 bw46 `zhuwenbo_sgl_1024` SGLang 0.5.18，TP4 NEXTN 3/1/4 eager；对 LightOp 做了 top-k/top-p 频数测试。0522 使用 `--kv-cache-dtype fp8_e5m2` 时，在随机采样前的 full-attention KV stride 解析处出现 `ValueError: unexpected KV buffer ndim=4`，故服务验证使用默认 KV dtype，不能与参考配置作严格性能 A/B。测试日志和 trace 位于 bw46 的 `/sgl/deploy-bw46-qwen38-20261109/mtp-random-adapt-20261109/` 及 `/sgl/deploy-bw46-qwen38-20261109/decodegraph-vision-20261109-01/`。


## 2026-11-20 Attention 输出的 sigmoid mul 和 INT8 量化

新增独立 Triton 接口 `sigmoid_mul_per_token_int8_quant(attn_output, gate)`。
输入为连续的 BF16 attention 输出和同设备的 BF16 gate。gate 支持最后一维步长为 1
的二维张量及三维分头视图。以 [SGLang FP8 分支](https://github.com/sgl-project/sglang/blob/baa9befa381511cd4d56f83980951e5a45fffc6d/python/sglang/kernels/ops/elementwise/elementwise.py#L419)
为参考，按 token 计算 sigmoid × attention output，先舍入到 BF16，再用整行 FP32
absmax、1e-10 下限和 nearbyint 生成 INT8 激活与每 token 一个 FP32 scale。
算子保持输入只读。

bw46 HCU 上，TP2 的 3,072 宽分片和 1、4、16、128、512、2,048 token 的带 stride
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


bw46 使用同一 plugin 工作树、相同 Qwen3.8-27B Channel INT8、TP2、MTP NEXTN 3/1/4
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

本次只恢复请求级 mRoPE 设备缓存、聚合入口、两个目标合同和针对性测试；沿用上游其他新增内容，重新生成导览。原始迁入和 GPU/服务/性能结果仍归属于上节记录的旧组合，不冒充更新后的重跑结果。同步前后的证据位于 `${REAPPLY_EVIDENCE_ROOT}`（本次为 `/sgl/mrope-reapply-latest-20261109-01`）。此前用户要求的 node1 图片测试和 trace 已完成并关闭服务。本次同步后 14 项针对性回归通过（mRoPE 10 项、已合入 sampling 4 项），L0、导览生成/快照检查和 git diff --check 通过；未重启模型，未在新组合重测 GPU/模型服务与性能。当前服务器无浏览器可执行文件，导览实际浏览器渲染、交互及窄屏检查仍未执行。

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

验证环境：节点 bw46，容器 `yht-plugin-qwen38-dtk2610-bw46-1103`，8×BW1000 64GB，镜像 DTK 26.10。单实例 TP4/DP4/EP4、EAGLE 3/1/4，4 卡，端口 8291。脚本 `811/verify16/run_hook_check.sh`（新增，直接 exec + `python3 -u`，日志由外层重定向）。基线 `0f329e9`，改动 `2c52c9e`。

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

## 2026-11-10 bw47 单实例 DP2/EP2 验证：与 PD 分离无关

问题：2026-11-09 那批 hook 噪音是否只在 PD 分离下出现。结论：**与部署形态无关**。`load_plugins()` 在每个进程启动时都调用一次 `apply_hooks()` 并遍历全部注册目标，PD 分离只是把进程数翻倍，所以条数看起来更多；单实例同样会全量触发。CuTeDSL 提示同理，属 adapter bootstrap 的依赖探测。

验证环境：节点 bw47，容器 `yht-plugin-qwen38-dtk2610-bw47-1104`，单实例 TP2/DP2/EP2（原计划 TP4，因卡 0/3/4/5/6 被其他租户占用，改用空闲的卡 1、2），端口 8291，脚本 `811/verify16/run_bw47_ifb.sh`（新增）。改动 `2c52c9e` + adapter `a39bdf6`。

结果（664 行，`Application startup complete` 出现，`/health` 200，`1+1=` 返回正确算术序列）：

| 指标 | 值 |
|---|---|
| `Traceback (most recent call last)` | **0** |
| `Failed to apply hooks to` | **0** |
| `Multiple AROUND hooks` | **0** |
| `hcu hook guard: skipped` | 5（各进程各一条，各列同一组 14 个目标） |
| `CuTeDSL fallback skipped` | 6（一条 WARNING，非堆栈） |
| `Application startup complete` | 1 |

这条链路同时补上了 bw46 那次缺的「到 ready + 推理」验证。

bw47 环境本身跑不动这套组合，需要先补五项前置条件（均为容器差异，与代码无关）：

1. `pip install ipython`：`sglang/utils.py` 顶层 `from IPython.display import`，缺失会让 adapter 的 `platform_seam`、`dist_bc` 等 seam 连锁失败。
2. `pip install gguf`：缺失时 adapter 的 slimquant 桥接装不上。
3. `pip install scipy`：`hcu_sglang.layers.attention.current_dsa.rotation` 顶层 `from scipy.linalg import hadamard`，缺失会让插件 `register()` 在 `current_dsa` 处中断，**后续所有注册（含 `slimquant_w4a8_marlin` 量化方法）全部丢失**，表现为 `--quantization slimquant_w4a8_marlin` 报 invalid choice —— 这个症状极具误导性，容易被当成 ABI 问题。
4. `pip install soundfile`：`sglang.srt.entrypoints.openai.audio_chunking` 顶层导入。
5. `pip install -e . --no-deps --no-build-isolation`：bw47 没有 editable 安装，`sglang.srt.plugins` entry_point 为空（`[]`），插件完全不会被加载。安装前需 `git config --global --add safe.directory` 两仓路径，否则 setuptools 读版本号时因 dubious ownership 失败。

`hook_guard` 在 bw47 上还额外验证了一个设计点：`apply_hooks` 用 `try/finally` 发汇总，即使 `register()` 中途抛异常（如上述缺 scipy），汇总仍会照常打印——日志里能看到汇总行出现在 `register()` 失败之后。
## 2026-11-20 Qwen MLP 的 SiLU + mul + INT8 量化

`SGLANG_HCU_QWEN_SILU_INT8_FUSION=1` 启用 HCU 上 Qwen3.5/3.8 所用
`Qwen2MoeMLP.forward` 的 `gate_up_proj → SiLU + mul + 逐 token INT8 量化 → down_proj`。
开关默认关闭，与输入归一化和 GDN 输出融合独立。通过
`lightop.activation.fuse_silu_mul_quant` 将 INT8 激活和 FP32 scale 直接交给
动态对称 compressed-tensors W8A8 的 rank-local `down_proj`。GEMM 输出 dtype
和 TP reduction 沿用现有路径。FP4、sequence parallel、编译、RL 确定性模式、
不兼容输入和缺少 LightOp 入口均继续走原有路径。

在 bw46 上按 Qwen3.8-27B INT8 TP2 的 rank-local 8,704 维 MLP 宽度做算子对拍。
随机 BF16 输入的 1、4、32、128、512、2,048 token 的 INT8 激活与 FP32 scale
均匹配现有两算子路径。全零行的融合与基线 scale 分别为 0 和约 7.87e-13，
反量化结果均为 0。新增门控和投影用例及既有 GDN 用例共 5 项通过。

同卡 Graph replay 微测按每次 activation + quant 的耗时统计。分片宽度 8,704，
1 token 为 8.54 → 6.83 微秒，4 token 为 8.67 → 6.87 微秒，
512 token 为 45.24 → 30.32 微秒。六个点耗时比为 1.25–1.49×。

bw46 以 TP2、MTP NEXTN 3/1/4、完整 verify Graph BS1 同时打开 GDN 和 MLP 融合。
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
721 个包文件与安装目录、plugin 源码一致。nmz107 在 2026-11-05 第八轮使用
原始 TP8/DP1/EP1、DSPARK、完整 decode Graph 配方启动，五题得到 323、
Berlin、Tokyo、LANTERN-8306、12，均为 stop。请求后健康检查 HTTP 200。
官方仓库与验证副本的 10,592 个 tracked 文件哈希一致。此结果覆盖本次短问答；
原始 JSON 和服务日志在验证目录 logs/nmz107/attempt-8。两项修复均位于 plugin。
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

On bw46, with official revision baa9bef and the adapter revision above, the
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

bw46 isolation: disabling five optimization flags restored deterministic output;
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
`yht-pd-w4a8`（tilelang 0.1.15+dtk2604、HIP 后端）编译后生成的设备码为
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
容器 `yht-pd-w4a8`、tilelang 0.1.15+dtk2604、单卡 HCU4 显式
`HCU_PLUGIN_RUN_GPU_TESTS=1` 执行。性能侧独立探针（非仓库测试）测得
rows=513/span=1024 由0.208ms降至0.149ms、rows=1025/span=1024 由0.298ms降至
0.218ms、rows=2049/span=4096 由0.549ms降至0.414ms，rows为32倍数时无差异；
该组数据来自探针而非服务，不能外推为端到端收益。

未验证：未重跑全量GPU/Graph、模型精度、smoke或SLA；未重启容器、未改动在用
服务源码。CPU discovery 结果与改动前一致（139 tests，1 failure + 2 errors
来自 `sglang.srt.arg_groups.arg_utils` 缺 `field_names`，属既有环境缺失）；
L0 通过，导览已重建并通过快照检查，生成页未做浏览器渲染复验。尚未push。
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
提交记录。容器/GPU 组合 e2e 已跑（2026-11-07，nmz26 debug_lzg26，GPU0,1 tp2，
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

在用户指定的 `yangyn_sglang_plugin_1022` 容器（Python 3.10.12，已安装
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
DTK26.10/Python3.12 镜像中的真实插件发现、构造和 AROUND 分发已通过：两组八 rank 的 Q/K 共 32 项逐元素匹配原生；同一 Graph 更换输入后重放两组 Q/K，也均逐元素匹配。FP32 canonical cache 对象未变，typed memo 为 BF16，关闭开关后的构造保持原分支。记录为任务产物 `rope-runtime-v4.json`；固定参考和捕获哈希见 adapter-das `docs/glm5.3-w4a8-attention-alignment.json`。offsets 与融合 KV-store 保留原语义，但本轮组件不声称覆盖这些调用。移除观测后的六组模型数值合同仍待复测；组件通过不等于模型精度通过。


## 2026-11-12 MoriDAS 独立插件后端首版

基于 SGLang v0.5.22 `baa9befa3815` 和 HCU Plugin `60e37ce`，参考 `sglang-das-main` 的 `96a468c..e35c100`。插件注册 `mori-das`，复用 DeepEP Low-Latency 模型入口与数据协议，接入独立的 MoriDAS dispatcher。首轮通过 5 项 CPU 契约测试。

## 2026-11-19 MoriDAS 与 0.5.22 发布分支合并

- Plugin 基线更新到 `708a332`，配套 Adapter `69955d8`。MoriDAS 按实际 dispatcher 进入独立的 INT8 core，使用原有权重布局和注册 Combine buffer。默认 kernel 为 `InterNodeV1LLChunkedSync`，SwiGLU clamp 读取模型上限并沿用现有融合开关。
- DSpark 的 target 和 draft 均可选择 MoriDAS。DP 元数据同步和 Graph 投票沿用 Plugin 通用实现。合入前的 BS128 调度对照中，两种实现各完成 4096 条请求，均启用 DP 元数据同步和 `stream_interval=16`。
- 合并后的定向回归通过 31 项和 9 个子用例。Plugin 全量单测 197 项通过，13 项跳过。
- 初测遇到 Mori UniqueId TCP 建环错误。后续使用 Mori 注册重试版 `0.1.dev292+g2ce4cc7.tcpretry.20261119`，开启 `SGLANG_HCU_JIT_OVERLAY=1` 解决 HCU JIT 符号缺失。双节点 TP16 / Attention DP16 / EP16、BS1、SingleChunk、L2 flush、HBM DBR 下，关闭和开启 DSpark 的 Full CUDA Graph FakeDecode 各完成 32/32 条，Mean TPOT 分别为 65.74 ms 和 20.92 ms。此次复测覆盖服务启动、图捕获和性能，模型精度另行验证。

支持范围、文件职责及调用路径见 [MoriDAS 插件后端开发导读](moridas-plugin-v1-development.md)。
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

## GLM5.2 INT4：PR #87 回移至 0.5.22 发布分支

目标为 release/sglang_v0.5.22，基点 708a332b0b14372badaebdb79e53c3a061571421，仅移植已合入 main 的 #87（59b217a）。保留发布分支现有记录，重新生成导览。本次验收范围仍为单请求；既有 GPU 与性能证据来自原固定组合，不记为发布分支的新 GPU 复验。发布分支验收：15 项定向 CPU 测试通过；导览生成与一致性检查通过；L0 检查通过（665 个 Python 文件、8 项技能）。全量测试：回移分支 184 项，干净基线 180 项，两者均为 3 errors、13 skipped；逐项对照错误集合完全一致，无新增失败。三个共有错误涉及 HY4 compressed config/checkpoint 与 mrope_delta，未计为本次通过。未运行新的 GPU 服务或数据集评测，既有单请求性能及对话证据沿用 #87 的固定组合。

## 2026-11-19 nmz16 Qwen3.6-35B E4M3 KV Prefill

使用 DTK 26.10 插件镜像、SGLang v0.5.22、adapter release `bcec3e0`、TP4。Graph On / Off 均在第一次真实 Prefill 进入 FA3 的 varlen 分支时触发 `NameError: _current_max_seq_len_k`。release backport `708a332` 留下了一个没有生产者的变量引用。调用方省略 `max_seqlen_k` 时，继续沿用页表列数乘页尺寸的上界。显式长度照常透传，保留 BSHD / BHSD 和原有 vendor 分发。

真实 wrapper 的 CPU 探针替换 vendor 算子，覆盖 E4M3 KV 两种布局、显式和省略的最大长度。修复前复现相同 NameError，修复后检查传入 wheel 的参数。整模、性能和精度仍待 GPU 复验。


## 2026-11-19 Qwen3.6 Channel FP8 checkpoint 精度

在 nmz16 用相同 Channel FP8 checkpoint、TP4、E4M3 KV、FA3、EAGLE 和 0.84 静态显存比例对照。DAS 参考全量 HumanEval 96.34%、GSM8K 96.66%。社区和插件组合的原配置为 71.34% 和 79.38%。

对同一批输入逐层采样。第 0 层输入一致，QKV/Z 投影误差较小，B/A 投影先出现异常。checkpoint 中 `in_proj_b.weight` 和 `in_proj_a.weight` 均为 BF16 且不带 FP8 scale。CLI 显式选 `w8a8_fp8` 后，社区 `W8A8Fp8Config.from_config` 丢失 compressed-tensors 的 `ignore`，以 `W8A8Fp8LinearMethod` 创建 B/A 权重并读取不存在的 scale。

插件在已有量化注册链保留 checkpoint 的 ignore 和 packed mapping，在真实 HCU 的 LinearBase 量化选择中复用社区匹配函数。Qwen 的 merged B/A 对应两个原始投影名，两者都被忽略时才落到 BF16。普通 FP8 线性、MoE、其他 checkpoint 和非 HCU 路径维持上游分发。新增 CPU 回归覆盖忽略项、保留 FP8、混合 shard 拒绝和非 HCU 回退。

固定五个 HumanEval prompt，四 rank 的 20 份 B/A 权重逐元素匹配 checkpoint，实际使用 BF16，FP32 参考输出的最大 NRMSE 低于 0.2%。真实服务修复前后及数据集报告见任务目录。社区 SGLang 与 adapter 无源码改动。


## 2026-11-19 Qwen3.6-35B-A3B 启动默认值

HCU 插件在 CLI 进程注册时为 `Qwen3.6-35B-A3B` 和 `Qwen3.6-35B-A3B-Channel-fp8` 补齐启动配方的环境变量。应用入口为 `hcu_sglang.register`，在导入读取开关的 Hook 模块前完成，各 spawn worker 继承父进程的环境。按 CLI 模型路径末级名称匹配，支持 `sglang serve` 和 `python -m sglang.launch_server`。程序化调用、其他模型和非 HCU 保持现有配置。

两种模型默认启用 `SGLANG_ENABLE_SPEC_V2`、`SGLANG_USE_FUSED_TOPK_SOFTMAX`、`SGLANG_USE_LIGHTOP`、`SGLANG_USE_CAUSAL_CONV1D`、`SGLANG_USE_AITER_LINEAR_ATTN` 和 `SGLANG_ROCM_USE_AITER_MOE`。Channel FP8 额外默认启用 `SGLANG_USE_MODELSCOPE`，使用该值时镜像需安装 ModelScope。每个变量可独立显式覆盖，包含设为 `0`。模型量化、KV 数据类型、Graph 和并行参数仍由启动命令指定。

回归测试覆盖标准 CLI、位置参数、兼容启动入口、显式禁用、其他模型与非 HCU。与 W8A8 FP8 checkpoint 排除项测试合计 11 项通过。完整 EvalScope 在本次默认值变更前运行，当前实机复核关注零 `export` 启动与子进程继承。
nmz16 gfx938 两组 TP4 在移除配方环境变量后，均完成 eager Prefill / Full Decode 启动和确定性短答，结束原因为 `stop`。两组的六个进程均继承各自配方，只有 Channel FP8 注入 ModelScope 默认值。

## 2026-11-19 GLM-5.3 Channel FP8 基础运行时

以官方 SGLang v0.5.22 为宿主。移入 fork 的 Channel FP8 量化、MoE、MLA、
KV/index cache 和模型 Hook，并加入显式的 prefill、decode 候选开关。部署所需
算子入口、模型条件和供应商扩展来源见[配置管理](configuration.md)。
上游的模型注册及 P/D 调度入口保留，沿用 Scheduler 注册时安装的兼容方法。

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

bw46 使用 Qwen3.8-27B Channel INT8、TP2、MTP NEXTN 3/1/4 和完整 decode Graph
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

验证（容器 `yht-pd-w4a8`、DTK2604、单卡 HCU4）：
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

## HY3 release 分支补齐（2026-11-23）

基线为 `release/sglang_v0.5.22` 的 `1d51ae5`。本次按 main PR #46
（`484e674`）与 #88（`708328a`）逐项补齐：HY3 在官方类上接入方法、
NEXTN 使用独立层边界并恢复临时配置、缓存命中后按实际计算 token 数裁剪输出；
INT8 分发保留原生量化接口，gfx936/gfx938 使用公开 pair32 权重排列及普通、
低延迟两次 GEMM；合法零行矩阵直接返回空结果；非融合 INT8 RoPE 使用独立
转换缓存，保留其他消费者共享的原始表。

release 已有 Channel FP8 连续 scale、每 token scale 和 GLM FP8 优化，
均保留。DeepEP 清理缓冲区继续按当前包签名判断 `num_topk`，没有退回 main
较旧的固定传参。保留 release 的环境变量、KV 布局和推理参数默认值。
配套 Adapter release 补齐原生分发引用、空闲输入、HIP Graph 查询及厂商 FA
启动检查。DeepGEMM 包仍须提供公开 pair32 pack/contiguous/masked 接口。

本次验证：L0（714 Python、8 Skill）、导览生成快照和差异空白检查通过。
S7 容器 Python 3.12 / PyTorch 2.11.0、官方 SGLang
`baa9befa381511cd4d56f83980951e5a45fffc6d`，配套本次 Adapter 候选，
设置 `HCU_ADAPTER_HOST=none`，没有隐藏 GPU。以下专项共 43 项通过、无跳过：

- `tests/test_hunyuan_method_hooks.py`、
  `tests/runtime/forward_batch_cached_prefill_cpu.py`、
  `tests/runtime/deepep_current.py`、`tests/runtime/compressed_int8.py`、
  `tests/runtime/quant_ops_dispatch.py`：40 项通过，另有 14 个 subtest。
- `tests/runtime/fix_attention_models.py -k hy3`：2 项通过，另有 4 个 subtest。
- `HCU_PLUGIN_RUN_LAYER_FIX_TESTS=1` 下执行
  `tests/test_fix_layers_moe.py -k int8_deepgemm_postload`：1 项通过。

原 release 对照复现了两处缺陷：热缓存裁剪两例失败，空输入四个子例仍调用
计算内核；冷缓存用例通过。候选的对应检查全部通过。

上述测试验证构造、参数、输出裁剪、缓存隔离及计算调用合同；部分昂贵计算使用
测试替身，没有执行完整 HY3 服务、数据集精度或性能对照。历史模型输出、精度
和 trace 不作为这份 release 组合的验收结果。没有修改用户脚本或启停模型服务。

导览页已做桌面渲染检查；交互和窄屏检查未完成。Adapter 配置页新增 Graph 项
可以显示，但原 release 的 `mamba_state_scatter` 缺少 UI 默认值，原版与候选均
在后续渲染时报错；该已有缺陷未在本次扩大修改范围。
`fix_attention_models.py` 仅运行 HY3 两项，其他模型没有在本轮验收。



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
## GLM-5.3 CT W4A8 四节点 P/D 配方回移（SGLang 0.5.22）

同步主线 #23 的 `SGLANG_HCU_W8A8_USE_LIGHTOP` 注册项。GLM-5.3 的 CT checkpoint 同时包含 channel INT4 专家和 W8A8 Linear。P、D 配方显式设为 `1` 时，Linear 的 `quant_ops.triton_scaled_mm` 将输入、scale、bias 和调优参数交给 `lightop.gemm_ops.triton_scaled_mm`。默认值为 false，保留原有小 M 调优。专家继续由 `HCUW4A8Int8DeepEPMoEMethod` 处理，normal 与 low-latency 的 dispatcher 输出均为 INT8。

本次验证范围为环境注册和分发选择。四节点真实请求、变输入 Graph replay、性能和数据集精度留待配套 adapter 部署后验证。

发布分支的 GLM-5.3 Channel FP8 配方允许省略量化 CLI 参数。官方 0.5.22 按 checkpoint 解析量化后，GLM DSA 的 top-1 EAGLE 非 greedy verify 复用已有的目标 token 采样和树匹配。CUDA 平台兼容模式下，按宿主的 attention TP 或 TP 组同步三个 verify 输出；宿主走 HIP 分支时由宿主同步。自动识别同时检查 Channel FP8 配置和已解析的 compressed-tensors 方式。显式 CT、greedy、rejection sampling 和 watermark 沿用既有分发。检测可见 HIP 设备的架构失败时，启动报告原始异常，便于定位缺少的设备元数据。隔离验证覆盖分发条件和失败后重试；gfx938 真实请求及跨 rank 重放待验证。

### GLM-5.3 compressed-tensors TP8/EP1 W4A8

合设 IFB 使用与 P/D 相同的 mixed INT4/INT8 compressed-tensors checkpoint。
在 HCU 上选择标准 TP8/EP1 分发、默认 MoE runner 和
`SGLANG_W4A8_TPMOE_BACKEND=lightop`，配套 adapter 设置 `HCU_W4A8_MOE=native`。
主模型与 NextN 按 checkpoint 的专家 scheme 分发。W8A8 共享专家独立加载；
路由专家先按 TP 分片，再转换 CT 的 nibble 顺序和逐通道 scale，重排为 TP Marlin，
由 LightOp 以动态 INT8 激活执行。双流模式保留共享专家输入，路由系数只应用一次。
DeepEP P/D 继续使用已有的 contiguous/masked 路径。

离线使用官方 v0.5.22 的分片函数核对了八个 TP rank 的合成 gate/up/down 权重和 scale。
镜像内 LightOp ABI、实际 kernel、换输入 Graph 重放、性能与真实请求精度待上卡验证。

## 2026-11-20：MoriDAS Masked INT8 GEMM 写入契约

基于 `27c42b6`，修正 `hcu_sglang/layers/moe/mori_das.py` 的
`sglang::mori_grouped_i8_gemm_nt_masked`。SGLang 启用 `--enable-torch-compile`
时按 batch size 编译模型 forward。MoriDAS 的两个 GEMM 以自定义算子节点留在图中，
GEMM 由 DeepGEMM 执行。算子声明 `output` 可写，真实实现和 fake 实现返回 `None`；
两处调用继续读取各自的输出缓冲区。DeepEP 有独立的 INT8 core，直接调用 DeepGEMM
并沿用自身的 SwiGLU 量化封装。

源码树的 MoriDAS 定向单测通过 14 项。536 gfx936 上的真实 masked GEMM 通过
`opcheck` 的 schema 和 FakeTensor 检查。使用当前 `run_moe_core()`、真实 DeepGEMM
和 LightOp，编译图记录了两个 GEMM 节点、切片 clamp 和 SwiGLU 量化节点。Inductor
与 eager 的有效行逐元素一致，保留了探针传入的 GEMM2 输出地址。Full CUDA Graph
更换输入重放两次，与同输入 eager 结果一致。

组件探针用调用方缓冲区模拟 Combine buffer。双节点真实注册缓冲区、Combine 和完整模型
开启 Torch Compile 的执行仍待验证。

### MoriDAS 通信的 Dynamo 边界

`MoriDasDispatcher.dispatch_b()` 和 `combine_b()` 使用 `@torch._dynamo.disable()`，
与 DeepEP 的 B 阶段对齐。开启 `torch.compile` 时，两个原生通信调用在 Dynamo 图外执行，
先前定义的写入契约仍让两个 GEMM 位于可编译图中。SGLang 的 Decode 编译允许在这些
显式边界分段。此改动不改变 CUDA Graph 的捕获配置。

536 上的定向单测通过 15 项。新增回归在修复前观察到 Dispatch 在追踪中执行，修复后
两个通信调用均在图外，状态机正常回到初始状态。真实 DeepGEMM 和 LightOp 加通信替身
的组件探针在 `aot_eager` 和 Inductor 下均与 eager 逐元素一致，且 Combine 入口收到
调用方提供的原始 GEMM2 输出地址。普通 CUDA Graph 更换输入重放两次也通过。真实双节点
RDMA 与注册通信缓冲区仍待服务验证。

### HY3 release 同步冲突处理（2026-11-23）

HY3 分支同步公司 release `fae0bc6`。`around_ep_init` 保留 MoriDAS 对自身
分发配置的所有权和 `set_quant_config` 能力检查；DeepEP W8A8 使用
`hcu_w8a8_int8_dispatch`，同时设置普通、低延迟和通用输出类型为 INT8，
不将 W8A8 标记为 W4A8 或 legacy GroupGEMM。已有其他配置保留。
定向回归通过实际 DeepEP AUTO dispatcher 的两种实现检查输出类型与配置，
另检查 MoriDAS 配置不被 DeepEP 初始化覆盖。本次未启停模型服务，
完整模型精度和性能不属于此次合并检查。

S7 `lzj_1103` 中与 adapter release `d715496` 加 HY3 适配组合验证：
Plugin 定向 66 项、HY3 RoPE 2 项、INT8 postload 1 项通过，无跳过；
另有 31 个 subtest。Adapter 定向 44 项和 6 个 subtest 通过。
两仓 L0、导览快照与配置档位表检查通过；本次没有重做导览交互和窄屏验收。

## GLM-5.3 W4A8 HiSparse PD Decode 容量

对齐框架 [#70](https://github.com/maxiaobetter/sglang-das/pull/70) 的 Channel W4A8、FP8 KV、DCP=1 配置。目标 Index-K 与逻辑分配器按完整页取整，MTP draft 从分配器读取相同的地址空间。PD Decode worker 用逻辑池容量计算请求上限，设备热池仍按物理容量分配。发布基线的 Mooncake MLA host 注册已使用 CPU 张量地址。

本次验证限于本地容量计算、配置分发与静态检查。真实双节点 Mooncake、EAGLE 换输入回放、1M 请求输出及性能仍待验证。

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

启用 `SGLANG_PLUGINS=hcu`，设置 `--attention-backend subblock_sparse_attn` 和
`--component-attention-backends text_encoder=torch_sdpa,transformer=subblock_sparse_attn`。
前 10 步使用稠密注意力，后续符合稀疏条件的请求调用 [AITER 的 `bsa_attn_blk64_fwd`](https://github.com/HYGON-AI/aiter-das/blob/69b7b0/docs/subblock_sparse_attn.md)（gfx936/gfx938、BF16、head_dim 128）。

安装与镜像 Torch 版本匹配的 AITER。RoPE 优先调用已注册的 Torch 算子，1507 镜像可通过 `sgl_kernel.minimax_h3_rotary_embedding` 调用同一实现。

已在 gfx938 上完成数值与 MiniMax-H3 四卡 T2VA 功能验证。

将插件 [#116](https://github.com/HYGON-AI/sglang-plugin-das/pull/116) 的整页容量和长请求准入覆盖到 GLM-5.3 Channel FP8 的 HiSparse PD Decode。Index-K 与逻辑分配器使用同一个整页容量，MTP draft 继续从 target 分配器取逻辑地址空间。单服务 Prefill 的准入口径仍由设备池决定。Mooncake 的 host KV 注册沿用发布基线的 CPU 张量地址。

本地探针使用 Channel FP8、W4A8 两组权重配置，覆盖倍率 1.5 下的整页取整、worker 上报容量与模型上下文上限，并核对 IFB 和关闭 HiSparse 时的现有分发。真实双节点 Mooncake、长请求和 EAGLE 换输入重放仍待实机验证。



在 IFB 池初始化复用 Index-K 和逻辑分配器的完整页取整，使小数倍率可以传给两类池的构造流程。IFB worker 仍使用设备池计算请求上限，因为整个 Prefill 的 KV 在搬到 host 前需要设备页。

CPU 探针核对倍率 1.5、整数倍率回退和 IFB worker 的设备容量。硬件验收单独记录。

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

## 2026-11-23 DeepSeek V4 0731 HCU MegaMoE Prefill

在 SGLang 0.5.22 的 CUDA 平台语义下，Plugin 用参数校验 Hook 接入真实 HCU 的 `slimquant_marlin` MegaMoE Prefill 路径。Hook 根据 HCU、MoE 后端、MegaMoE runtime 和 overlap 配置选择兼容分支。量化格式由后续的权重准备和执行路径处理。其他配置交回原校验函数。

测试部署使用 CP8/EP8、每 rank 4096 token cap，从 0.5.18 的 `91cdff` 包提取的源码重编译 `megamoe` Python 3.12 扩展。目标为 DTK 26.10、`gfx936` 和 code object v5。DSPARK draft 与 Decode 继续使用 DeepEP 和 DeepGEMM。

完整参数解析、W4A8 GPU 原语和 1P1D 冒烟通过。请求日志记录 `runtime=megamoe quant=w4a8 cap=4096 factory=megamoe`，Prefill worker 加载了新扩展。相同输入 ID 的单请求 4K/128K 场景各生成 1024 token，缓存命中为 0，端到端分别耗时 6.99 秒和 11.12 秒。当前验证覆盖 CP8/EP8 的 W4A8 Prefill。

移除部署角色和量化判断后，复验了 Hook 的放行与回退分支。上述 GPU 和性能结果来自此前的 W4A8 Prefill 部署。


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

容器 ltx23-sglang0522 / GPU2 / 30052 已去掉旧外部 hook 目录和环境开关，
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

在 `ltx23-sglang0522` / BW1000 / DTK 26.10 的组合环境，11 项 FP8 专项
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

使用仅包含本次候选文件的独立源码副本，在 `ltx23-sglang0522` / GPU5 /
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

在现有 `ltx23-sglang0522` / GPU5 / gfx936 组合环境中，16 项专项测试通过，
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

在 `ltx23-sglang0522` / gfx936 / Triton 3.6.0 上，用 LTX-2.5 的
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
## 2026-11-27 GDN 与 KDA VERIFY 掩码延迟求值

在 `release/sglang_v0.5.22` 上回移 SGLang 的 VERIFY 掩码延迟求值。
插件在 GDN `forward_extend` 和 KDA 回退到社区实现的 `_forward_target_verify`
调用点将 `cache_indices >= 0` 包装成 callable。PP Spec 关闭时直接返回默认索引。
开启时计算掩码，沿用社区实现的请求槽位、填充行和 `int32` 输出。已延迟求值的
社区方法直接透传。KDA 的 HCU 专用实现沿用自己的索引路径。
[官方 PR #48414](https://github.com/sgl-project/sglang/pull/48414) ·
[官方合并提交 6321f714](https://github.com/sgl-project/sglang/commit/6321f714ddd9c5da511b0cfefa0ebabc4277cf36)

三个 CPU 单测覆盖比较次数、填充行和已修复方法透传。针对社区版本 `baa9befa`
的实际 GDN、KDA 方法及索引 helper，使用 CPU 替身在下游消费点比较修复前后：
关闭 PP Spec 时每次 VERIFY 的掩码比较从 1 次降到 0 次，默认索引保持一致。
开启时两版均比较 1 次，请求槽位、填充行和输出 dtype 一致。
整模型 HCU Graph、重抓 trace 和端到端性能尚未验证。

## 2026-11-29 W8A8 INT8 pair32 contiguous dispatch

The release baseline is `f6d5d9910683f7f3e78cb4ffa989dcf8b6cdbce5`.
Its INT8 preparation already packs non-ASM gfx936/gfx938 auto/low-latency
weights with `pack_i8_weight_pair32`. However, contiguous execution still
calls `m_grouped_i8_gemm_nt_contiguous(..., shuffle_unique=0)` unconditionally.
With DeepGEMM `fc246fc`, that generic gfx936 route selects the ASM interface,
which expects a three-dimensional weight instead of the prepared pair32
layout. Auto-mode prefill therefore fails before producing a MoE result.

Preparation now records whether it selected the shared pair32 layout.
The contiguous helper uses `m_grouped_int8_gemm_nt_contiguous_wasp_pair32`
for that layout. Other prepared layouts retain their existing generic call.
The current release's masked public interface and existing packing are
preserved; no extra packing or new layout conversion is introduced.

Validation used gfx936, the installed DeepGEMM `fc246fc` code-object-v5
extension and official SGLang `baa9befa381511cd4d56f83980951e5a45fffc6d`.
The focused real-GPU test reproduced the generic-interface shape rejection
before this fix. After the fix, all three new GPU tests passed: contiguous
auto/normal MoE, masked auto/low-latency MoE including an empty expert, and
CUDA Graph replay with changed activations, scales and token counts. Results
are compared against independent Torch GEMM references. The tests also check
idempotent preparation, non-persistent buffers and shared auto-mode storage.
The existing compressed-INT8 suite passed all 16 tests. The existing layer/MoE
suite passed 12 tests with its separate owned-GPU-lane test skipped.

Changes are limited to the layout-owned contiguous dispatch, its GPU
regression and this record plus the generated guide. Evidence is kept outside
Git in `artifacts/env-cleanup-20261129/release-*.log` in the deployment work
directory. These are component checks against the release checkout. The
running deployment uses its earlier plugin checkout with the equivalent INT8
repair and separately installed native packages; it is not an end-to-end
validation of all intervening release changes. gfx938 execution, multi-node
DeepEP transport, broad model accuracy and performance are unvalidated here.
## HCU SageAttention 公共后端

HCU 显式选择 Sage 时复用 SGLang 的 `SageAttentionBackend` 和定长 `forward`，
变长调用使用 `sageattn_varlen`。调用方显式标记尾部补位且原始边界符合约定时，
只将有效 Q/K/V 和相应边界传入算子，避免补位 K 影响量化均值，再把输出尾段补零。
普通多文档保留所有有效段。月英 gfx92a BF16 算子验证中，仅改变 63 行补位 K 后，
513 行有效输出逐元素一致。此结果仅覆盖算子级验证。
安装与组件配置见[安装说明](installation.md#hcu-sageattention-可选依赖)。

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
三个算子在 BW46 gfx936 上对冻结的 HIP/Triton 参考链通过 16 项逐位验证，
Radix 开关各 8 项。专项 unittest 覆盖已有策略的 CLI 默认值以及 160 槽折算为
40 并发的预算。Linux 全量 unittest 与 release 基线有相同的 5 项错误。

清理前的 `13c69e9` 已在 BW47 的 Qwen3.8-27B INT8 TP2 Graph 服务完成六套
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

此前在 nmz26 `gfx938` 上以 1350/875 MHz、48 层、CAP353 和 SCRATCH49 验证了同一份
VERIFY 源码。23 个 Graph batch 档的正反序对拍中，BF16 输出和 FP32 delta 逐位一致。
延迟的几何平均降幅为 13.74%，BS32 从 5.572 ms 降至 4.604 ms。
BW47 `gfx936` 上 BS1/8/32/48 的 VERIFY 与原版逐位一致。使用原版 COMMIT 时，
BW46 的 Qwen3.8-27B Channel INT8 和 nmz26 的 Qwen3.6-27B Channel FP8
分别通过 TP2、EAGLE 3/1/4、`extra_buffer_lazy` 的服务启动、实际生成和 replay 检查。

### 2026-12-02 COMMIT 去除 batch 特化

将 COMMIT grid 改为 `(tiles_per_request * batch, layers)`。由第一个 program ID 拆出请求和
tile，第二个 program ID 直接索引层。`batch` 仅用于设置 grid，`TRACK` 继续区分是否写 checkpoint。

BW47 `gfx936` 锁频 1500/1800 MHz，nmz26 `gfx938` 锁频 1350/875 MHz。两边以
48 层、CAP353、SCRATCH65 对 BS1–64 每个整数做正反序 A/B 扫描。无 checkpoint 和全部写
checkpoint 两种模式的 FP32 SSM 与 BF16 Conv 写回均逐位一致。每种模式在每个架构上的
编译对象数均从 64 降到 1。热态 GPU Events 的延迟几何平均变化如下。

| 架构 | 无 checkpoint | 全部写 checkpoint |
| --- | ---: | ---: |
| `gfx936` | +0.13% | -0.08% |
| `gfx938` | +0.46% | +0.28% |

先前在 nmz26 的 Qwen3.6-27B Channel FP8 TP2 服务中，以 C32、4096 输入、1024 输出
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
先前 nmz26 gfx938 TP2 实验使用 BF16、FP8 E5M2 KV、EAGLE 3/1/4 和固定接受长度 3。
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

BW47 GPU0 为 BW1000 `gfx936`，开放 80 个 CU，核心/HBM 锁频 1500/1800 MHz。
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

复核使用实验目录 `qwen4-replay-pr196-gfx936-20261206.BTw0yd` 下的 `routes-bw47.json`、
`model-summary/by_batch.csv`、`final-summary/by_batch.csv` 和 `retest-verify/sweep.csv`。
上述计时来自独立实验中的路由复扫。集成后直接调用插件的 FRONT、VERIFY launcher，
在同卡同频下对 BS1、8、9、16、17、32、64、128、255、256、257 做了逐位复验，
输出、Log4 和状态写回均与原 PR 路径一致。记录见该实验目录内的
`production-dispatch-jj043U/boundaries/checks.jsonl`。整套服务复测待执行。

## 2026-12-02 QSA paged 选点融合

容器 FlashAttention 提供 `qsa_paged_select_tokens_func`。它在一次调用里完成
paged MQA 打分、top-k 选块、索引展开和可见尾块补齐，取代上游
`QSAIndexer.select_decode_tokens` 中「打分 → top-k → 展开」三趟带 HBM 往返的链。
本轮只做静态分析与适配，未起服务，也没有 GPU 实测。

- 新增 `hcu_sglang/models/qwen/qsa_select.py`，在
  `sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_decode_tokens`
  上注册 AROUND Hook；开关 `SGLANG_HCU_QSA_FUSED_SELECT` 默认关闭。
- 契约按容器内 FA 2.8.4 的 Python 文档核对：输入为 BF16 `q [rows, heads, dim]`、
  compressed `k_cache [pages, compressed_page_size, 1, dim]`、页表、行请求映射、
  零基 int64 位置和 int32 序列长度；输出 int32 `[rows, token_topk + compress_ratio - 1]`，
  请求内相对位置，未用槽 `-1`，块内升序。文档只承诺「未用槽为 -1、同分块的顺序未定义」，
  不保证有效项前缀紧凑。
- 因此接入点限定 `SGLANG_HCU_QSA_DECODE_IMPL=native-paged`。compact 路径按
  `cu_k` valid count 打包，依赖前缀紧凑；FA 分页 sparse attention 逐列屏蔽负值并保留重复，
  可直接消费融合结果。`defer_expansion` 的语义就是推迟展开，融合结果已展开，故在其生效时接管；
  若显式关闭 fused select，仍按原样透传 `defer_expansion`。
- Prefill 不接：`select_prefill_tokens` 走 packed ragged 的 `qsa_mqa_prefill`，
  不吃压缩页表。当前 Qwen3.8-Flash-Next 配方 `block_topk=512` 且 `compress_ratio=4`
  满足融合内核的 `select512` / `select_expand_ratio4` 特化，`gfx936` 才准入。
- gate 覆盖 gfx936、BF16 Q 与 compressed cache、`indexer_kv_heads=1`、page 内单头、
  head_dim 一致、行数一致、`max_model_len >= indexer_budget`。任一不满足回退上游三段式；
  返回契约不符（dtype/形状）直接报错，不回退。

新增 `tests/test_qsa_fused_select.py` 的 16 项 CPU 测试：10 项 gate 正反例、开关关闭与
`native-paged` 之外的透传、`defer_expansion` 关键字原样转交、契约不符报错、源码级约束。
`python3 ci/l0_gate.py` 通过（770 个 Python 文件）。全量
`python3 -m unittest discover -s tests` 为 267 项、14 个错误、37 skipped；与未改代码的
基线 251 项、14 个错误、37 skipped 的错误集相同，均为宿主缺 torch 的导入错误，本轮未新增失败。

未验证：融合内核与上游三段式的数值/索引对拍、真实池与 Graph 重放、端到端吞吐与精度、
`eagle`/`target_verify` 路径、非 gfx936 设备。后续两项指定工况的上机记录见下节。


## QSA 融合选点与长稳修复组合验证（2026-12-02）

在 `0f260117` 的融合选点分支上组合 `20efbd8` 的安全 Top-K、索引展开、Graph scratch 和 PD 失败处理，保留两处注册。只在 D 开启融合。使用 `cc621a098268` 中的 HCU FA `94dc1bf`、adapter `0fa5d711` 与官方 SGLang `baa9befa`。拓扑为 6P1D，P 为 TP2/attention-DP2，D 为 TP4/attention-DP4，FP8 E5M2 主 KV、BF16 indexer、EAGLE 3/1/4。

原静态 Review 的 compact 反例在实际 reader 入口处理。仅开启融合且 native reader 回退时，稳定压紧满足 `0 <= index < sequence_length` 的位置，保留重复及有效项相对顺序。NHD 和 BHSD 都使用压紧行，包括 MTP 后缀追加形成的空洞。成功执行 native reader 时保留 FA 返回顺序。压缩页表容量按 block top-k 比较。缺少可选 FA 导出时用有效原 selector，实际内核与契约异常继续传播。

FA 仍使用 FP32 logits workspace。同分 cutoff 成员与块顺序由 FA 决定，融合路径没有安全 JIT selector 的同分优先级。回退和 Prefill 使用 `20efbd8` 的确定性完整行筛选。17 项选择门控、可选导出及返回契约测试通过。3 项 CPU 回归覆盖实际 reader 分派的 native/NHD/BHSD，数值张量实际压紧，设备 reader 和 gather 由测试替身捕获。


按后续要求同时接通 Prefill 和 Decode。Prefill 在原 Q/K 投影及压缩写回之后，使用同一个 FA selector，查询端是逐 token 的逻辑位置和 `token_to_batch_idx`，K 端直接读压缩 cache。每个请求保留一行 page table 和序列长度，无需按 query 复制页表或逐层 gather ragged K。只覆盖当前 gfx936、TP1/CP1 的 ratio 4 和 Top-K 512 配方，传原始序列长度上界及 Prefill 的 FP32 logits workspace 配置。compact 回退在 reader 处使用 GPU 行扫描，保持有效项顺序和重复；CPU 路径保留相同契约。GPU 对拍覆盖混合长短行、非连续页号、压缩组边界与 Top-K 截断，按独立预期逐行校验。

6P1D 两档正式压测全部通过。250k/1250、并发12，36请求、实际缓存85.760%，TTFT P90 6.980s、TPOT P90 15.30ms、614.57输出token/s。60k/6000、并发32，96请求、实际缓存85.331%，TTFT P90 3.841s、TPOT P90 17.92ms、1472.38输出token/s。132次正式请求零失败且逐条命中预期前缀。12个P rank 和4个D rank 的日志均确认命中，文本和原始图片返回 `ok` 和 `5`。仅D开启的250k并发12同配置测得TTFT P90 10.341s。以上为单轮结果。同分集合和更广泛精度仍需独立验收。

Router 的 Rust 回移补丁、哈希清单和独立故障回归归档在部署工作目录。双端融合也在镜像原版 Router 0.3.2 上完成测试，精度 smoke 10/10，250k/C12 与 60k/C32 均通过约定的 P90 SLA。拆分前的实测 plugin 提交为 `f293097f787f2defc7668ce6605156da0d517d83`，评审版运行时代码与它一致。

HCU Qwen4 BF16 W4A8 启动配方通过 `serve_defaults.py` 缺省启用
`SGLANG_HCU_QSA_FUSED_SELECT=1`，覆盖部署指南中 Prefill 和 Decode 的
`sglang serve` 命令。显式设 `0` 可恢复原 selector。融合入口继续检查
gfx936、布局和 HCU FA 的导出，镜像缺少选点导出时走原 selector。
在 `cc621a098268` 容器内用部署指南两种角色的模型、量化和 dtype 参数
加载插件，确认两种角色均采用 `1` 和 native-paged reader，并能找到 FA
选点导出。8 项启动配方测试与 17 项 fused selector 测试通过。本次验证
范围为插件启动阶段与分派测试，模型和性能数据沿用前述显式开启的结果。

## 2026-11-13 CT W4A8 与 CP8/EP8、DP8/EP8 接线

- 固定输入：plugin 9258ceff、adapter 766879be；迁移参照 DAS d9e87ae5。保留已有源码与行尾。
- 当前 CT 的 INT4/channel 专家与 INT8/token 动态激活通过 plugin 专项路由接入已有 HIPC/DeepEP 与 prefill-only MegaMoE。三投影使用同一量化配置；DSV4.1 的 w1/w3/w2 别名按真实 checkpoint 匹配。
- plugin 对所支持的 DSV4.1 配置保留实际 activation 参数，避免 adapter 的 W4A16 回退覆盖本专项行为；普通配置与未启用 plugin 的有效基线保持不变。
- MegaMoE 从 canonical CT 权重转换后调用已有 builder，不能复用 DeepEP packed 布局；DeepEP 后处理沿 plugin dispatcher 检查 ABI 与 HIPC 布局，不引用官方不存在的私有全局量。
- 验证边界：首次服务诊断实际命中 WNA16，已停止并保留负证据。新增 CPU 契约与组合服务、Graph、精度验证待执行，尚不授予模型精度通过。


## 2026-11-13 HCU standalone MegaMoE Prefill compatibility

The specified CP8/EP8 Prefill command was rejected by the official CUDA SM90/SM100 gate before model loading. The plugin adds a narrow wrapper for its own HCU standalone `megamoe` runtime, requiring the provider and Prefill disaggregation, and rejecting either overlap mode. Other backends, runtimes and platforms retain the current original implementation. Global architecture/platform detection is unchanged.

Validation: four CPU contracts executed the public native check with the real HookRegistry and explicit platform/provider peers; all passed. Actual provider math, P/D readiness and HumanEval/GSM8K/MATH500 accuracy remain pending. Decode attempt02 was interrupted by container exit (Docker exit0, OOMKilled=false), with no completed load or accuracy result. No adapter source changes were made.


## 2026-11-13 Compressed-tensors checkpoint loader orientation

Decode attempt03 reproduced a native channel-scale copy failure: destination [1,1], checkpoint [2304,1]. The custom W4A8 method is outside the official name-based transpose list. Its parameter-owned loader now performs the same checkpoint transpose before delegating to the current native loader; native EP ownership and TP slicing remain delegated. Postload nibble/scale math is unchanged. CPU reproduction with real tensors and complete native loader functions covers original refusal and all gate/up/down packed weights and scales at TP1 and TP8 ranks0/7. Provider kernels, ready service and text accuracy remain pending.


## 2026-11-13 special INT8 projections and HCU replay boundary

Attempt04 exposed two migration gaps before any ready/accuracy result. HCU bounded replay must start after the final KV source, preserving the existing DAS/HIP protocol rather than importing the unavailable CUDA RowBucketGraphRunner. CPU6 already verifies that local predicate and unchanged HIP/CUDA behavior.

The checkpoint explicitly stores wo_a, LM head and Markov output in channelwise INT8 with dynamic token INT8 activations. The new image has none of the seven DAS private dsv41_int8 native ops. The plugin adds a functional Torch INT8/INT32 backend instead of installing unsupported adapter ops or ignoring scales. Quantization uses the original 1e-10 floor and round-away-from-zero; scale order remains FP32 accumulator times token scale times channel scale. Grouped attention, draft attention, target/shared/owned vocab heads and the current Markov step_bias consumer preserve canonical weights/scales and original TP/padded loaders. Nonmatching methods delegate unchanged. No reference fork is imported at runtime. This backend does not claim original BLASLt optimization or performance parity. Numerical, Graph and consumer validation is pending at patch preparation; model load/accuracy are not granted by this record.


## 2026-11-13 CP PD transfer namespace

Attempt05 Prefill advanced through model loading into Scheduler.init_disaggregation, then the plugin KV-manager caller imported CP transfer descriptors from an absent upstream package. Both Prefill and Decode callers must import the existing plugin-owned configure_v4_transfer; no upstream alias/stub, adapter change or transport algorithm change is needed. A focused test executes both actual caller branches and the real descriptor producer, including draft/state identities, reordered matching and malformed buffer rejection. CPU evidence only grants these branches; actual cross-node PD/readiness and accuracy remain pending. The preceding special projection CPU5, real GPU five-shape eager/Graph with three buffer states, and actual public CT config/Markov consumers passed; these do not themselves grant model accuracy.


## 2026-11-13 CP request-state descriptors

Attempt06 completed target and draft loading on all ranks. Prefill then rejected incomplete DSPARK descriptors. The full state producer also registers PD hidden rows and draft valid-from request rows, but the descriptor producer returned an empty list for both. Give these request-scoped positional buffers stable (state type, buffer index) identities; retain every handshake and cross-rank byte-stride check. Focused CPU tests execute the original full setup_state_kv_args producer, descriptor serialization, sharded/unsharded handshake and negative metadata cases. This does not qualify actual PD transport or model accuracy. Decode independently failed during Graph capture in the installed FlashMLA scheduler kernel with no compatible kernel image; its cause is still under investigation.


## 2026-11-13 FlashMLA native ABI isolation

The installed DTK2610 FlashMLA sparse scheduler fails on gfx936 without adapter or plugin loaded. Its raw code object uses ELF ABI 4 (Code Object V6). An isolated comparison compiled the same minimal kernel as V5 and V6, extracted real ELF payloads, queried the actual agent BASE profile, and loaded them through the current HSA runtime: V5 load/freeze/symbol lookup succeeded, while V6 and the installed scheduler returned invalid-code-object. This establishes a loader compatibility problem for these inputs, not a repaired vendor package. No original binary, ELF header, global runtime or device policy was modified. A compatible source rebuild remains needed for the native kernel path. The first comparison used a compiler fatbundle as though it were ELF and assumed FULL profile; it is invalid evidence and is retained separately.

The existing plugin Torch FlashMLA implementation passed nine independent packed-FP8 CPU-reference/GPU cases (batch 1/2, window 1/6, 64 heads, optional extra cache, three fixed-buffer states), with maximum absolute error 0.0009765625 and exact eager/Graph equality. The public load_plugins/attention-entrypoint lane also completed with return code zero and the same nine results. A fresh explicitly labelled diagnostic launch may set SGLANG_HACK_FLASHMLA_BACKEND=torch in its child environment only; the original p1/d1 bytes, Graph settings and other budgets remain unchanged. This is a functional diagnostic configuration, not native-kernel or model-accuracy acceptance.


## 2026-11-14 sparse-prefill coverage and MHC compiler ABI

Attempt07 completed all target/draft weight loads on both nodes. The Torch decode-attention lane advanced past the old FlashMLA scheduler failure, but Prefill separately called the native BF16 sparse-prefill primitive and hit the same incompatible vendor code object. Decode reached MHC post and failed looking up its generated TileLang kernel. The proposed plugin-only correction routes both existing HCU sparse-prefill callers through an explicit backend selector, preserving the native kernel branch and sparse-prefill setting. Its Torch implementation bounds query-chunk workspace and preserves output/max-logits/LSE, masks, lengths and sink semantics. The plugin MHC lazy compiler passes code-object-version=5 only on HCU, without changing kernel mathematics or global TileLang/runtime libraries. New private CPU and GPU/Graph lanes must pass before applying this candidate; no model or accuracy success is granted by this preparation.

## 2026-11-14 Engram 注册 host 指针的 HCU 映射

本次 scoped AROUND 仅在 HCU 上将已注册 host 地址通过当前已加载的 HIP runtime 查询设备地址，兼容 libgalaxyhip 与 libamdhip64 名称；非 HCU 委托现有 original_fn，映射失败严格拒绝。注册、表布局、装载与数学保持原 producer/consumer，不全局修改 is_hip。CPU 协议、真实小表 eager/Graph 与完整模型验收分别记录，本准备期尚未授予模型精度。

## 2026-11-14 HCU DeepEP combine 重叠能力边界

模型09的INT8 HIPC down GEMM不提供combine所需信号，官方compute_overlap_args仍生成overlap而meta缺block_m。按固定DAS参考的现有能力边界，新增窄AROUND：仅HCU的INT8/FP8或非3D masked布局返回无down/combine重叠；dispatch/shared重叠、数学、信号支持路径和非HCU原返回/异常保持。CPU重现原KeyError并通过真实预导入模型consumer和完整combine consumer验证；完整模型资格及精度另行执行，不能由CPU结果授予。

## 2026-11-14 CP materialize的现有HCU实现绑定

模型10双端完成Graph和ready，但首条真实PD chat的CP materialize non-v2分支仍导入官方已弃用NPU/MUSA shim。仅将该import指向本plugin已有hcu_cp_utils实现，不改算法、CP/CP-v2选择、adapter、默认flag或数学。新增public导出到完整helper的CPU反例和2D/3D/interleave/zigzag回归；8rank Gloo使用真实CPU collective和三次固定buffer状态，metadata/group facade为显式测试边界，不授予HCU/RCCL或模型精度。完整模型与精度须新的真实PD请求验证。


## 2026-11-14：Torch FlashMLA 回退的无效 KV 槽位隔离

本次只修 plugin 的分页和稀疏 prefill Torch 回退，adapter、原生 provider 和有效 KV 数值不变。
原路径把无效索引映射到占位槽，随后只屏蔽概率；占位槽中的 NaN 仍可通过零乘法污染输出。
现在在分数及 value 累加前屏蔽无效 K/V 操作数，保留有效位置的 NaN，不做全局数值替换。

修复前 CPU 反例与私有原/新对照覆盖长度屏蔽、全无效行、sink 和多 tile。
实际 GPU 私有对照覆盖分页/稀疏、8/64 heads、60 次 eager/Graph 变输入比较和4项有效 NaN 保留检查，全部通过。
最终代码仅移除私有原型新增的一行说明注释，与已测原型的完整 AST 相同；保留原有许可和注释。
新增显式 GPU 准入回归 [flashmla_masked_kv_gpu.py](../tests/runtime/flashmla_masked_kv_gpu.py)，
在既有 adapter/plugin 环境中用 `HCU_PLUGIN_RUN_GPU_TESTS=1 SGLANG_HACK_FLASHMLA_BACKEND=torch python tests/runtime/flashmla_masked_kv_gpu.py` 执行。
独立算子对照不代表实际 checkpoint、P/D 生成、精度或性能通过，模型根因仍需单独复验。


## 2026-11-14：HCU logits gather 保留官方通信回退

当前 native MultimemAllGatherer 在检查 multicast 能力前先分配并映射对称内存。
真实启动诊断在该链路出现非法地址访问；其它 rank 等待 rendezvous，不能把清理栈误判为首个故障。
插件只在 HCU 的 _build 边界返回 None，使用该原生类已有的 TP all-gather 回退；
其它平台委托有效 original，不新增 adapter 算法、不修改驱动或全局平台语义。
新增目标已加入当前 Hook 合同。

完整 native 类和实际 HookRegistry 注册/apply 的 CPU7 合同通过，框架/设备/通信是显式夹具。
私有 GPU35 的48项数值通过但通信组销毁超时，负结果保留；GPU36仅修正测试中 Graph 对象的释放顺序，
相同八卡输入和阈值下48项 eager/Graph对照及正常退出通过。
新增 [logits_gather_gpu.py](../tests/runtime/logits_gather_gpu.py) 经公开加载链回归，需显式
`HCU_PLUGIN_RUN_GPU_TESTS=1` 和一个新的 `HCU_PLUGIN_TEST_OUTPUT_DIR`，用 torchrun 启动8个进程。
运行时配置发布为测试元数据，通信、Graph和数值是真实设备执行；不授予 native symmetric-memory 路径或模型精度通过。


## 2026-11-15：DeepSeek V4.1 W4A8 32K Prefill 对齐

本轮以 `p_megamoe.sh` 和 `prefill_throughput.py` 的 32768 输入、1 输出、128 请求为目标。新增能力仅在 plugin；adapter 不变，不从 DAS fork 动态导入。

- HCU MegaMoE `deep_gemm` 分支接通已有 provider 的 W4A8 融合 consumer；W13 权重和 scale 同步转 tile256 gate/up 布局。保留 standalone megamoe，拒绝不支持的 H/I/专家数。配置准入仅开放 prefill 且无 SBO/TBO，检查实际 deepgemm 包，兼容 adapter 的无 spec 别名模块。
- 新增显式 `SGLANG_HCU_SPARSE_PREFILL_BACKEND=triton`，仅作用于 HCU sparse-prefill；空值保持既有选择，`torch` 明确回退。支持 BF16 Q/KV、INT32 稀疏索引与长度、FP32 sink、Dq=Dv512、单 KV head、1..64 Q heads；不支持的输入明确拒绝。paged decode 后端不变。
- 现装 FlashMLA 在 gfx936 实际报 no kernel image，未修改二进制/伪造架构。Triton 替代通过 mask、ragged、有效/无效 NaN、空候选、eager/变输入 Graph 回归；原生 EP8 DeepGEMM W4A8 对照包含实际 clamp10，max_abs=0.0068359375。CPU 布局/分发、公开 attention 入口与 L0 分开保存，不能代替整模型精度。
- 新脚本使用官方0.5.22与 Python3.12 provider，排除原 DAS PYTHONPATH 和 CPython3.10 LightOp overlay，保留原 BLAS 数据与预算。对齐实际服务、模型 sanity、8-rank trace 和无 profiler 性能须以该轮产物为准；旧全量精度不能移作新代码结论。

证据目录：`<artifact-root>/prefill32k-megamoe-compare01`。回归入口：`tests/runtime/deepgemm_w4a8_prefill.py`、`deepgemm_prefill_admission.py`、显式 GPU 准入的 `sparse_prefill_triton_gpu.py`，以及原 `flashmla_masked_kv_gpu.py`。恢复路径：关闭 sparse-prefill 覆盖并使用 megamoe 原 runtime；已封存 application01/admission-fix01/02 原字节与失败日志。

本轮后续对实际 topk640/128 做三组交替独立 kernel 计时，64-head tile 的数值检查通过且均超过2倍收益，故只将64 Q-head launch改为BLOCK_H64/warps8；其他head保持原配置。GPU kernel数学AST不变。该微测不能代替服务trace/吞吐；相应模型重载和边界回归单独记录。

同型号D节点的后续交替微测显示，64-head使用BLOCK_N32/warps8进一步降低资源占用候选的耗时：topk640约16.65→6.62ms、topk128约5.08→1.99ms，选定输出FP32参考通过。仅调整该head数的launch参数，其他输入仍保持原N64/warps4；单算子计时不计入正式模型成绩。原N128超64KiB共享内存反例保留。最终模型重载/数值边界/trace/无profiler性能独立验证。


## 2026-11-16 FlashMLA sparse Prefill native compatibility

The plugin accepts an explicit SGLANG_HCU_SPARSE_PREFILL_BACKEND=kernel override, independently of the paged decode Torch selection. The default, torch and triton paths remain selectable, and native exceptions propagate. The current private gfx936 candidate changes 28 ELF code-object ABI markers from V6 to V5 without recompiling ISA; it is experimental, not a vendor rebuild. BF16/head64 numeric, mask/NaN, three Graph updates and Q4096/KV32768/topk128,640,2048 tests passed. Other architectures and paged native decode are not qualified. Full model validation is pending. Use hcu-plugin-dev with the pinned package manifest and regression artifacts; do not copy the marker-only diagnostic as an untested deployment. The original installed package is retained for rollback.

The native sparse wrapper masks positions outside topk_length and pads candidate indices with -1 to a multiple of 128, matching the vendor block constraint without adding valid candidates. This preserves arbitrary-width public-entry metadata and masked-NaN semantics. CPU dispatch uses an explicit helper peer; actual padding and native execution require the public GPU lane.

### 2026-11-16 native FlashMLA sparse Prefill qualification

The task-private gfx936 compatibility package has passed native numeric/Graph17, public-entry64 and model sanity20/20. All eight scheduler mappings and the32K five-step trace independently identify the native FlashMLA provider; 105 sparse Prefill kernels execute. The same128 profile requests and three unprofiled128-request rounds completed. Model details, timings, exact SO hashes and rollback are in examples/deepseek_v41_w4a8/FLASHMLA_NATIVE_PREFILL.md.

This is an experimental ABI-tag compatibility package, not a vendor source rebuild or general FlashMLA qualification. The original installed SO remains unchanged. Only native BF16 sparse Prefill is selected; paged decode remains Torch. Full new dataset accuracy has not been rerun. No adapter behavior is added for this plugin feature.

### 2026-11-16 P-side paged attention backend

Prefill reuses the paged FlashMLA interface: a decode-named helper does not imply a generation Decode request. The P example now overrides the shared Torch backend to kernel after sourcing env.sh. The shared environment and D recipe stay unchanged. The private gfx936 provider passed13 independent FP8 paged numerical/Graph cases (SWA+extra,584B KV,H64/D512); model deployment and the next trace remain pending. This is an experimental compatibility provider, not general FlashMLA or full model accuracy qualification.

### 2026-11-16 P-side paged native profile completed

The P-only kernel override has been deployed with the unchanged private gfx936 compatibility provider. All eight ranks in the new five-step 32K Prefill trace contain105 BF16 sparse and95 FP8 paged native calls, with zero Torch paged/cache-unpack fallback calls. Independent FP8 numerical/Graph13 cases passed; the same20-prompt model quick check scored19/20. This is not full model accuracy or new unprofiled performance qualification. See examples/deepseek_v41_w4a8/ATTENTION_NATIVE_PATH_FIX.md and the preserved all-rank capture manifest. Adapter, Python runtime, shared env and D were not changed.

### 2026-11-16 plugin 性能优化记录归档

新增 examples/deepseek_v41_w4a8/PERFORMANCE_OPTIMIZATION.md，记录 DeepGEMM/Triton、BF16 FlashMLA 与 FP8 paged 原生路径各阶段的改动、prof结果、正式吞吐归属、数值/Graph和精度范围；在模型示例README增加当前记录入口。最新实际TP4为863.002ms、同组快测19/20，完整数据集和无prof性能尚未复测。本次仅更新文档与生成导览，没有运行模型、压测或修改运行时配置。

### 2026-11-16 grouped INT8 wo_a native candidate

The plugin now selects a scoped gfx936 BF16 G8/N1024/K4096 native projection: fused quantization, hipBLASLt strided-batched INT8 GEMM with INT32 accumulation, and fused scaling. CPU, G1 and unsupported types/shapes retain the original reference path. The C ABI library is built with the current HIP toolchain, without linking old Torch binaries. Numeric14 cases including tail/rounding/stride/Graph and two streams passed exact0 tolerance against the unchanged reference. Original launch-bound failure is retained; explicit512 thread bound fixed only the independent candidate. New P model/prof validation is pending. Adapter and D configuration are unchanged.

### 2026-11-16 wo_a native model/profile/performance validation completed

The scoped gfx936 BF16 G8/N1024/K4096 projection has passed exact numeric14, including three Graph updates and two streams. All8 ranks in the new five-step32K trace show200 native projections,200 fused quantizations and200 fused scales each; existing BF16/FP8 FlashMLA native paths remain. The same20-prompt quick check scored19/20; full dataset accuracy has not been rerun. Three identical128-request unprofiled rounds completed, median input throughput 42177.942 token/s. This P06 comparison includes both paged FlashMLA and wo_a changes, not wo_a alone, and does not establish complete historical DAS parity. See examples/deepseek_v41_w4a8/WOA_NATIVE_PATH_FIX.md. Original numerical failures and the operation-order fix are retained. CPU/G1/unsupported fallback, adapter, D and router are unchanged.

### 2026-11-16 measured performance gains recorded

Documented the measured P07-to-P08 wo_a profile reductions separately from the P06-to-P08 cumulative unprofiled gains: CPU wrapper -92.33%, representative GPU projection -37.89%, GPU step -12.00%; cumulative input throughput +63.13% and single-request TTFT -38.44%. The cumulative comparison includes FP8 paged and wo_a. Accuracy scope and remaining hipBLASLt GEMM gap are explicit. Documentation only; no runtime, configuration, service or new benchmark changes. See examples/deepseek_v41_w4a8/PERFORMANCE_OPTIMIZATION.md section8.1.

### 2026-11-16 trace-directed Prefill candidates

Plugin-only changes select the current-library MT256x256x32 grouped INT8 GEMM by exact kernel name and supported shape (M4096/G8/N1024/K4096), enable existing flat-row RoPE for HCU independently of CK/AITER, and provide a plugin-owned fused RoPE/FP4 Triton kernel for gfx936/BF16/D128 or512/rope64. Unsupported FP4 inputs preserve the previous path.283 algorithms were exact INT32;14 selected-projection cases including large Graph/streams passed exact BF16. RoPE/FP4 primitive77 and actual entry20 passed: FP4 exact, RoPE explicit BF16 rtol2^-7/atol2^-20 due to FMA order. Prior exact/one-ULP RoPE negatives and NaN propagation failure are retained; the final FP4 kernel propagates NaN before scale derivation. Adapter/D/router/CLI budgets remain unchanged. New full-model sanity/prof/unprofiled validation is pending.

### 2026-11-16 P09 Prefill validation completed

The three plugin-only candidates completed model20/20, same128 five-step all8 profiler and three unprofiled128 rounds with no errors. Median input throughput52,422.368token/s (+24.29% vsP08), single TTFT657.535ms (-18.95%), TP4 GPU step605.077ms (-20.32%). Local full219-member evidence/source/native/requests/inputs and full TP4 were independently verified; all15,574 kernel/runtime pairs and retained category hashes checked. RoPE uses the documented BF16 contract, FP4/wo_a remain exact in their stated cases. Full dataset accuracy and long-context matrix not rerun. Runtime source is frozen as measured, adapter/D/router unchanged; no commit/push. See examples/deepseek_v41_w4a8/PREFILL_TRACE_OPT09.md.


### DeepSeek V4.1 P16 Prefill空泡复验（2026-11-17）

参考`examples/deepseek_v41_w4a8/PREFILL_BUBBLE_FIX_P16.md`。Full索引分裂新增hook须登记`FullComponent.redistribute_on_node_split`；SWA异步snapshot消费遵守原sender依赖/abort，Extra复用按forward/source/ratio/写入和staging覆盖失效。CPU capture共识每步保留all-rank changed flag，不能单rank跳过。未通过的异步GPU metadata试验已回退。


### DeepSeek V4.1 Prefill：有界输出与CPU共识（P18）

该能力属于plugin，不修改adapter或全局LightOp。`dense_mqa_out.py`使用构造期有界FP32输出、实际Torch HIP编译flags与source/provider/ABI keyed cache；只覆盖当前HCU/gfx936/CP/bounded replay/P-prefill/非draft及原显式预算条件，其他流/不支持配置回原入口。设备数学、候选布局和无效值填充保持；工作区计入原预算，不在forward扩容。四个供应源保留LICENSE/SPDX及ORIGIN，准备快照与实际构建资格分开。

`bootstrap_vote.py`只省略HCU CPU/Gloo单rank轴且peer轴为多rankGloo的identity；不融合异步ready/prefix快照，不删除多rank共识或GPU完成边界。持久化回归为`tests/runtime/bootstrap_vote.py`、`dense_mqa_output_dispatch.py`、`dense_mqa_output_native.py`及`pd_hidden_capture_consensus.py`。目标目录保持658项，未为已有size1 guard新增无效hook。

当前same20=20/20，384无prof请求0错误，累计吞吐P09+5.14%；完整数据集未重跑。三窗口24raw显示已确认copy/分配/重复准备消除，同时保留9–34ms CPU控制平面慢值。详见`examples/deepseek_v41_w4a8/PREFILL_BUBBLE_FIX_P18.md`，不从CPU长条推算GPU空泡或宣称所有等待均可删。


## P19：Sparse Prefill cache-builder 标量同步消除（2026-11-17）

HCU CP 容量断言改用已有 CPU 长度/interleave 元数据；原生 producer、物理 padding、数学和 GPU 完成语义不改，非 HCU 保留原分支。详见 [P19 完整报告](../examples/deepseek_v41_w4a8/PREFILL_SPARSE_QUERY_SYNC_P19.md)。

同组20/20；无prof384请求零错误，吞吐中位 55206.683 token/s（相对P18 +0.166%，累计相对P09 +5.311%），单条 644.027ms。两独立窗口全8rank×5step：目标sum/item/scalar/sync全0。CPU140+3、真实HCU70+1和Graph3通过；有效metadata零容差。

本次只确认截图目标调用域，无全模型所有step空泡消除或完整新数据集授予；其他准入/CPU协议间隙见报告原值。运行policy58为87b451...，backend041c17...；原P18负链和native1–4 fixture失败保留。CPU wheel18042f8d，独立资格包60e4cd6f。


## 2026-11-17：PR #61 CI 合规与可移植测试修复

- 为已有 Hygon Copyright 的 async_indices.py 和 cache_index_views.py 补充与根 LICENSE 一致的 Apache-2.0 SPDX；两文件执行 AST 完全不变。
- compressed_w4a8 的 public consumer 回归改为读取 tests/fixtures/deepseek_v41_w4a8_quantization.json，固定真实模型 quantization_config 快照，不再依赖本机 /models 挂载。配置来源完整 config SHA256 为 10c6c3843b70f6d8bd8c0a1b23f112f004f729f0e05e469e88131f35cb151ced；fixture SHA256 为 7372cc44c29659b2b13c0685bdc16c6f97dc066ef694d9125fbf4914baa7d2cb。
- channelwise_int8 从当前 sglang 包的搜索路径定位 DSpark Markov 源码，去除固定 Python 版本和系统 site-packages 前缀；原消费者断言、数值和 GPU opt-in 不变，不用 skip 掩盖缺模型。
- 三份 Prefill 修复报告使用相对证据路径，保留原始 trace 名称与 SHA；architecture.html 由 build_guide 生成，不手工改内嵌 catalog。
- 本次仅改变许可证标注、测试输入/定位和文档，不改变运行时数学、设备行为、服务配置或历史精度/性能证据。CI 同版本扫描、路径回归和检查实际结果由本次修复 artifact 保存，不能以旧模型测试冒作新运行。
- 其余版权归属提示保留供维护者复核；已有第三方 LICENSE/ORIGIN 及原内核字节不改写。


本次实际结果：L0、导览 build/check 和差异检查通过；CI v2.0.13 同版本原生五项扫描在隔离 Git tree 上均为 0 blocker，原合规阻断 2→0，保留第三方归属/生成 catalog 的 38 项非阻断提示供人工复核。未创建提交、修改分支引用或暂存区；线上 Actions 要在后续提交推送后才能给出最终状态。

两个现有 runtime 文件实际运行共 14 项：13 个 CPU 用例通过，1 个 GPU 用例保持原 opt-in 跳过。另 4 项缺模型挂载/包路径迁移回归执行完整原/新测试方法，确认原版失败、修复版通过；fixture 与真实 quantization_config 逐值同、运行时两文件 AST 同。该 DTK 环境的 provider 导入需要真实设备元数据；隐藏设备的两次入口都在用例前失败并完整保留，不能称为 GPU-free 导入通过。成功入口显式关闭 GPU 数值测试，路径回归结束 torch.cuda.is_initialized=False。已有 torch/library.py 退出 weakref 清理告警保留，实际测试断言与子进程退出码均成功，不归于本次 SPDX/路径修复。没有新增模型、精度、性能或 profiler 任务。

## 2026-11-26 DeepSeek V4.1 特殊投影 FP8

将 DAS PR #616 的 checkpoint 判定、权重及逐行 scale 加载、逐 token 激活量化和 DeepGEMM 投影接入当前官方 v0.5.22 的 plugin。主模型和 DSpark 复用 wo_a 分组投影，Markov 按本 rank 的词表范围切分输出权重和 scale。LM head 共用已有 gather/crop 和 TP 所有权。官方 v0.5.22 的 DSpark greedy 与采样消费同一个 step_bias。插件在要求 FP32 logits 的主、草稿调用点保留输出精度。配置与兼容范围见 [配置管理](configuration.md)。

原始实现参照 [HYGON-AI/sglang-das PR 616](https://github.com/HYGON-AI/sglang-das/pull/616)。当前官方基线为 `baa9befa38`，adapter 基线为 `692a210`，plugin 改动基于 `5f285d0`。这里的决策属于新增 checkpoint 格式和 HCU 计算策略，复用既有 adapter 平台适配。关闭功能时 Hook 将原调用交还当前有效的实现。

专项验证覆盖 safetensors 元数据、target/draft 路径独立性、scale 装载、INT8 回退、Markov 非零 rank 行切片，以及 FP32 logits。大词表的 rank 内分块与 wo_a 共用 DeepGEMM 分派：FP32 逐组计算，BF16 批量计算。分块测试覆盖两种输出类型和拼接后的词表顺序。HCU 数值测试以独立 PyTorch 逐 token 量化和 FP32 matmul 对照 LM、Markov、分组 wo_a 三类输出。

原 TP 配方还启用了 LightOp paged KV 反量化。该版本 flat 接口只支持页大小 2、64、256。插件的两个 sparse-prefill 调用点分别按 SWA 与压缩 KV 的布局、物理页大小选择算子；其余页大小复用各入口已有的反量化实现并写入原 workspace 切片。对应路由回归见 `tests/runtime/test_flat_kv_dequant.py`。

2026-11-26 实机验收使用 DTK 26.10、Torch 2.13 和单节点 TP8，目标为 `DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head`。原配方保留 DSPARK block size 5 和 decode Graph。8 个 rank 均完成 wo_a、lm_head 与 Markov FP8 权重和逐行 scale 加载，生成请求和 Graph 回放通过。EvalScope 1.14.1 全量 HumanEval pass@1 为 161/164（98.17%），GSM8K 为 1286/1319（97.50%），两个数据集各覆盖全部题目且请求错误为 0。L0 和导览快照检查通过。固定官方 loader 检查中 662/662 个 Hook 已应用，目标清单仍有此前已知的 `DecodePreallocQueue._send_kv_metadata` 额外项；此次三个新增目标均在册。

### DeepSeek V4.1 single P 的权重缓存

`hcu_sglang.weight_cache` 扩展官方 v0.5.22 的 daemon 与 IPC loader。以相同 checkpoint、TP/CP/EP 拓扑、静态专家位置文件和冗余个数启动 daemon 及 client。先等待各 rank 的 Listening，再启动 client。检查各 rank 的 `Fetched … tensors from daemon`、`Loaded model via IPC` 和 daemon PID watchdog。核验专家位置文件内容摘要、量化配置和运行时拓扑，恢复非持久 buffer、后处理标志、host 表及层间别名。带互斥 host/进程句柄的模块通过 `export_ipc_host_state` 和 `attach_ipc_host_state` 转交。客户端在 meta 设备构造模型时直接生成 RoPE 形状占位张量，避免在进程缓存中留下 meta 张量。参考实现为 DAS fork 提交 `b5f3177a51`，入口和测试以本仓 weight_cache、`tests/runtime/test_weight_cache_channel_fp8.py` 为准。

### DeepSeek V4.1 standalone prefill with LP replica dispatch

The HCU MegaMoE admission hook accepts standalone prefill CP with `disaggregation_mode=null` and more than one CP rank. Overlap constraints and provider checks still apply. Target and empty MoE ranks share the same LP solver registry. Host and device water-filling return compact replica probabilities that the dispatch kernel must pair with the same integer map. LP solver coverage is in `tests/runtime/test_hcu_lplb_waterfill.py`. The BF16 NN transpose is engine-local. Model loading and post-IPC attachment prepare it again from current weights; graph replay does not build it.

### 2026-11-27 · V4.1 CP prefill、投影与 Engram 权重缓存

以 DAS `f4f913da31` 对照官方 `baa9befa38` 和 plugin `6af3b9b`。mHC 首层在 rank 按物理行拆分时延后 repeat。CP 输出只在 collective 已完成且缓冲区归当前消费者时运行 LightOp 重排。低比率 compressor 在完整等分的 4096 本地行上可先投影，同一个 gather 传输 KV（ratio 1）或 KV/score（ratio 2），后续状态写入仍由原 consumer 持有。带 encoder keep rows、非完整 chunk 的路径保留 gather-first。TF32/BF16x3 的行数切换和 DSpark prefill 草稿的 BF16 main projection 预打包见配置手册。

Engram 复用官方 embedding 的 lookup、加载完成和设备回退入口。HCU shared 通过本机 TP 成员组、NUMA 策略保存/恢复、单份 HSA 可导出分配与 peer attach 实现。每台机器的本地成员合作填完完整词表。daemon 输出 handle、span、逻辑字节数。client 在 meta 设备上只记录行数/大小，检查描述后映射本地指针和 tensor views。映射依赖 daemon 的生命周期。多进程专项测试覆盖跨进程查表、越界行置零、大小/模式错配与本机 rank 划分。运行设备测试时从进程启动就设置 `HSA_USERPTR_FOR_PAGED_MEM=0`。

HCU 的 CP 单 P 在非 speculative extend 的 attention→FFN 边界可使用 DeepGEMM Mega mHC。该实现同步生成 residual、供 FFN 使用的归一化输入和下一子层的 mixing stats。FFN 权重在磁盘加载时预打包，IPC client 从 daemon 的 extra state 恢复打包张量并重建本地引用；直接更新权重时保留已有缓冲区地址。`SGLANG_HCU_MEGA_MHC_OPT=0` 关闭打包并沿用 LightOp 路径。与 DAS `2362a51211` 一致，CP decode 和 target verify 不选择此分支。DAS 的 `SGLANG_HCU_FUSED_MHC_BOUNDARY` 是另一条 HCU decode/verify 路径，prefill extend 不消费该开关。

### DeepSeek V4.1 single-P 的 C1/C2 KV、MQA 与候选行

历史 DAS `73a7e0e7de` 按每个请求的实际压缩长度构造物理 ID，再用当前层的逻辑 TopK 去重。两条执行路径都保留注意力行内的顺序、重复索引和 SWA 后缀。全容量原位选择先完成 CP pool 的物理重映射；压缩布局携带 GPU int32 有效行计数，计数以后的容量不读写。Backend 仅在 eager HCU C1/C2 打开这个契约，原有 V4 页大小约束继续生效。
历史 DAS `e82f09d4a7` 允许多个请求共享单次预算内 MQA 调用，保留当前 plugin 的可复用 logits 输出缓冲、CP 的 K 偏移及候选 kernel 的 65535 行上限。`b5f3177a51` 的候选快路处理全窗口和有界 tail 的发布与消费；candidate block 的因果 mask 仍由选中的内核负责。
候选发布开关通过统一 typed EnvBool 消费，支持 0/1、false/true 和 no/yes。配置快关见 `docs/configuration.md`。专项测试 `tests/runtime/test_single_p_sparse.py` 对照跨请求的实际区间、空请求、padding、HCU C1/C2 的页表打包，以及 TopK 各路径与完整反量化的 BF16 结果。Hook 仍落在既有的 `DeepseekV4AttnBackend` 和 `SparsePrefillChunkCache`。这些算子/几何检查与模型精度、性能在不同层级验收。

### DeepSeek V4.1 Engram prefill hashing

The single-prefill model computes Engram hashes from global input IDs and positions
before selecting rank-local CP rows. The plugin wraps the Engram module's hash
call and its torch fallback because the adapter can select the official Triton
branch on HCU. Both routes share the LightOp `lightop.engram.engram_hash_ids_hcu`
export. The supported layout has two layers, four lookback columns and eight
heads per n-gram size. The kernel receives the real token count separately from
execution padding. The plugin passes scheduler-provided history directly or
selects the current request slots from the persistent history table. Official
`EngramHasher.forward` retains ownership of history commits, including pad rows.
Hash IDs stay int64. The public kernel seam returns int32 predecessor tokens
and the torch method returns int64 tokens. Target verification requires an
export with the fixed-length `block` interface. Decode and the separately
enabled official fused extend-and-commit path retain their original kernels.

The gate hook extends the official fused Triton gate to supported contiguous HCU
tensors when the official platform check would use torch. The combined adapter
and plugin also supports the platform's existing fused path. Both routes keep
the current effective hook target as their fallback.

### DeepSeek V4 weight-cache client reconstruction

On official v0.5.22 the HCU plugin installs the missing
`DeepseekV4ForCausalLM.post_ipc_weight_load` on the **official** class used by
the registry. After canonical parameters, host tables and extra state have been
mapped, this callback binds the client’s immutable mHC descriptors to those
parameters and their transferred packed operands. It reconstructs successor
links using the same Engram boundaries as disk loading and builds any local NN
operands. The daemon owns all checkpoint, quantization and layout rewrites.
The IPC loader verifies each deferred alias against the exported shape, dtype
and parameter/buffer role, then checks the deferred mHC tensors and scalars.
These steps use the same daemon handles across client restarts.

The native-class regression in `tests/runtime/v4_execution_current.py` replaces
meta tensors with mapped parameters, verifies object identity across successor
links and exercises the alias rejection paths.

### DeepSeek V4.1 channel-FP8 MegaMoE

For the compressed-tensors W8A8 FP8 MoE scheme, the existing post-load Hook
selects the HCU MegaMoE packer for channel weights and dynamic per-token
activation scales. The daemon packs each local expert once. The DeepGEMM
layout interleaves gate/up weights and channel scales, packs them, and stores
the resulting L1/L2 weight-scale pairs. The IPC client restores the tuples,
layout, built flag and runtime before graph capture. Its layout fingerprint
includes the packing revision and runtime. A daemon containing only the
checkpoint layout must be rebuilt. The native FP8 quantization method and
the compressed-tensors scheme have distinct post-load entry points.

With attention DP=1, an eager text-only extend uses ordinary TopK. Capture,
multimodal inputs and attention DP retain the vision-language gate. Under
LP dispatch, an empty rank consuming an expert map participates exactly once
in its layer's solve and still joins the MegaMoE collective. The implementation
uses the existing MegaMoE dispatch targets. The focused contracts are
`tests/runtime/test_weight_cache_channel_fp8.py` for packing and transfer and
`tests/runtime/test_dsv41_mega_routing.py` for routing and collective ownership.

The S4 launch diagnosed the original daemon with 40 unbuilt expert layers
and no packed L1/L2 pair. The subsequent client-side layer-link repair
reconstructed 12,783 aliases and 640 mHC tensors on each of the eight ranks
before graph capture exposed this independent packing gap. With the CT packer
enabled, metadata from all eight rebuilt daemon ranks showed 40 built expert
layers per rank. Each layer exported two weight/scale pairs containing a packed
FP8 device tensor and an FP32 channel-scale device tensor.

### Single-P indexed query preparation and decode capture

The dense V4.1 prefill indexer passes its full complex64 frequency table and
the real query positions into the existing `_rope_fq4` seam. After the BF16
query projection, LightOp rotates the final 64 channels, rounds to BF16, then
returns the per-32 UE8M0/E2M1 fake-quantized BF16 result. The contiguous query
has width 128. An unavailable export, a disabled switch or a different layout
uses the existing path. Sparse candidate consumers retain their own packed query
and C1/C2 compressed KV retains its separate per-16 E4M3 scale semantics.

For batches with fewer than eight new tokens on CP8, the ordinary dense extend
can read many cached keys from an earlier chunk, even with radix caching disabled.
When the reusable CP
query metadata is unavailable, the HCU indexer computes all request offsets and
visible C1/C2 slots in request order, then gathers FP4 payload and UE8M0 scales
from the existing index-K pool. The production cache API retains ownership of
layer synchronization and page interpretation.

Single P also captures decode batches. When the image lacks
`sgl_kernel.rope_fp4_fake_quant`, the supported 32/64-head query uses the HCU
two-stage FP4 pack from the DAS fork. It preserves torch complex multiplication
and BF16 rounding before packing, plus the BF16 round-trip on scaled head weights.
The result contains int8 payload, int32 UE8M0 scales and FP32 head weights. Kernels
receive current positions and projected data during replay. Both switches and
their supported geometries are documented in `docs/configuration.md`; the real
HCU caller, numerical and graph regressions are in
`tests/runtime/test_dsv41_indexer_q_prep.py`.

### DeepSeek V4.1 FP8 权重模型的 decode FlashMLA

独立 fork 的 `b5f3177a51` 在 HCU decode 时先读取 FP8 KV，在 BF16 输入上执行 FlashMLA。两个现有 V4 attention 后端入口共用同一配置与 workspace 生命周期。默认选用 V4 布局、每 token 584 字节的分页缓存，主池和压缩池按各自页步长读取。BF16 中间结果及紧凑索引仅属于本次 forward，eager 交给缓存分配器，捕获期间由 graph pool 跟随图生命周期保活。原始分页 KV 和逻辑输入位置继续由原池及 metadata 管理。

变长和变索引验证使用 `tests/runtime/test_dsv41_decode_bf16_gather.py`，分别检查 LightOp 与 Triton 的有效行、BF16 值、索引、双池与三次变输入 graph replay。W4A8 以及其它模型保持原有显式启用路径。配置见 [配置说明](configuration.md)。专项算子验证与 HumanEval 的同配方服务对照分别记账。


### DSV4.1 的 replicated FP8 shared MLP

single P MegaMoE 的共享专家拥有独立 gate/up 和 down 权重。decoder 在构造 replicated shared MLP 时为具备 CT 预量化能力的 down_proj 选择 LightOp。每行先将 gate 的上界和 up 的双侧界限制到模型给出的 swiglu_limit，再由该算子执行 SiLU、相乘和量化；down_proj 消费 E4M3FN、每行 FP32 scale 和原 BF16 dtype。routed 输出沿原路径与共享输出相加。

本模型默认在满足条件时启用。`SGLANG_USE_FUSED_SILU_MUL_FP8_QUANT=0` 关闭该实例的自动选择；非 replicated、非 BF16、无 dense shared、缺少 clamp-capable LightOp 或不接受这种 FP8 tuple 的布局继续走已有分发。用于精度诊断时，同一 gate/up 张量应同时留存 fused、分步两种算法及 golden 的行 scale、编码和 down 输出。定位依据是同输入的 shared/routed 输出代换和真实模型复测。

### DSV4.1 CP prefill 的 mHC residual 写回

gfx938 上，使用前一子层 pre 系数的 HC4、hidden 5120 CP 路径对连续 BF16 激活和 FP32 混合系数调用 AITER mHC post，与参考 fork 使用相同的 BF16 写回舍入。设置 `SGLANG_OPT_USE_AITER_MHC_POST=0`，或显式选择 `SGLANG_OPT_USE_TILELANG_MHC_POST=1`，可沿用既有分发。修改配置后重启 client。

### DSV4.1 channel-FP8 的 Q-LoRA 归一化

gfx938 上的 MQALayer 在当前 WQ-B 压缩张量 scheme 声明支持动态 token 量化时使用 LightOp 的 RMSNorm + FP8。每个 rank 的 indexer 使用归一化后的 BF16 行，当前 WQ-B 单独接收 E4M3FN 行、每行一个 FP32 scale 和原激活 dtype。归一化先按 BF16 舍入，scale 下限为 `1/(448*512)`。压缩张量配置负责检查通道权重、动态输入与 AITER 权重布局。现有 CT consumer 负责选择 GEMM 并消费该组参数。

`SGLANG_USE_FUSED_RMS_QUANT=0` 令新的服务进程使用已有 QNorm 和 WQ-B 分开处理的路径。该变量未显式设置时，本模型对满足条件的 WQ-B 默认启用融合；其他模型沿用各自配置。LightOp v2 可以直接读 packed Q 的带行间距视图，另写紧致的 BF16 结果。`SGLANG_HCU_OPT_QNORM_STRIDED=0` 或 v1 使用连续 Q 进行归一化。已连续的 Q 可原地写回，邻近 KV 保持原值。空、非 BF16、维度或对齐不支持、缺少可选 provider，以及 Megatron SP 的 gather 路径使用已有 QNorm。

在设备空闲时分别设置 `SGLANG_USE_LIGHTOP_CHANNEL_FP8=0` 和 `=1`，以独立进程运行 `python tests/runtime/test_dsv41_qnorm_fp8.py -v`，覆盖归一化、量化和 CT GEMM。模型对照需在同一 checkpoint、输入、rank 和 attention 配置下，用新进程分别显式设定 `SGLANG_USE_FUSED_RMS_QUANT=0/1` 并复验目标分叉。

V4.1 的 gfx938 HC4 / hidden 5120 CP 路径在 mHC combine 后对 BF16 行使用 HCU RMSNorm。显式设置 `SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=0` 可恢复原有 RMSNorm 分发。此处仅处理无额外量化、普通方差和乘权重约定的输入。


### 单 P overlap 的请求准入

`Scheduler.get_new_batch_prefill` 的 AROUND hook 仅在 DeepSeek-V4.1 HCU、CP prefill、DP1/PP1、普通 overlap 生成生效。先利用框架的在途结果队列和长度判据剔除已产生最后一个 token 的请求，同时清理已完成的运行请求，重新开放请求槽位。分块中间步仍可继续 prefill，beam 请求沿用框架的在途过滤条件。待交付采样结果使用原队列快照，KV 释放与流式交付仍由结果处理器完成。快关为 `SGLANG_DSV41_CP_PRUNE_FINISHING_PREFILL=0`。


DeepSeek-V4.1 的 channelwise wo_a 对连续的 token-major 输入先按每个 token、每个 group 量化，随后将 FP8 编码和 FP32 scale 分别转换为 group-major。权重分组、DeepGEMM 和输出张量布局沿用原契约。8 字节对齐的内维重排使用整字搬运，非连续输入和快关沿用原实现。该路径针对 TP8/CP8 trace 中逆 RoPE 后的 BF16 转置开销。


有界 SWA replay 的 CP 尾段从 CPU 已知的每请求 extend 长度和尾段长度推导轮转归属，并把每个 rank 的起点与本 rank 的每请求有效行数合并为一次异步传输。GPU 用固定输出大小选取行，保留 gather 顺序和每 rank 的独立 padding 行。常规尾段长度可由已有设备端 extend 长度截取得到，完整隐藏状态等要求保留全段时继续使用实际尾长。稀疏索引已知的 host 长度同样异步传输。尾段请求索引的 repeat_interleave 直接传入各请求实际尾长之和，避免 PyTorch 为推导输出尺寸同步读取设备标量。
## DeepSeek V4.1 多模态 padding（2026-11-13）

插件的 padding 入口改用官方 SGLang 的多模态 token padding 类，避免依赖
v0.5.22 的多模态数据对象没有提供的 `padding_sequence` 方法。回归用例
`tests/runtime/test_dsv41_mm_padding.py` 覆盖多图不同填充值、闭区间边界、
原始 token 不被修改及空输入；此用例不覆盖整模型 warmup。

## Channel INT4 / Token INT8 MoE（2026-11-13）

在官方 SGLang v0.5.22 与 adapter 组合下，为 compressed-tensors
pack-quantized、对称 channel INT4 权重及动态对称 token INT8 激活新增窄
get_moe_scheme Hook。其余方案保持原有 Hook/adapter 调用链，不改变模型的
dense W8A8、KV 或视觉配置。当前仅接入标准 dispatch、EP=1、Triton runner，
目标是 TP8 加 DSPARK 的现有启动配方；不宣称支持 DeepEP、CP 或 SBO。

实现对照 DAS 的 HCUCompressedTensorsW4A8Int8DynamicMoE：
DAS 基线 15192377411bf584501b85cb803d39b2b4ca8e69，源文件
python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_int8_moe.py，
文件 Git blob 779e16dc8bd6787ef78e65a154f3e6378e7afa47。
复用官方 packed 参数分配和 TP loader，通过参数回调补齐原实现依赖类名的
转置入口；不修改官方源码。INT32 offset-binary、低 nibble 优先的 checkpoint
在加载后转换为 LightOp 所需的有符号、高 nibble 优先字节格式，保留 packed
参数名与 loader 属性。LightOp 将 INT4 扩至 INT8 高四位，因此 scale 补偿除
以 16；重新加载前执行逆变换，不常驻展开 BF16 权重。

前向复用 plugin 的 fused_experts_impl_w4a8_triton，以及 K/N 整块约束，
GEMM1 和 GEMM2 均执行动态 INT8 激活量化。补充模型 swiglu_limit 的 clamp
语义，保留已有未设置 limit 的行为。HCU_W4A8_MOE=heal 仍须在 adapter
启动前设置，避免激活配置被默认 W4A16 兼容模式删除；当前脚本继续使用
--moe-runner-backend triton，无须为此增加 EP8 或更改官方仓库。

回归入口为 tests/runtime/compressed_w4a8_int8.py，在原组合环境执行，
GPU 用例需 HCU_TEST_W4A8_GPU=1 和空闲 HCU。覆盖真实 checkpoint 的
target/draft 配置、非目标格式回退、官方 loader 的 TP8 rank 0/7、
scale 与 nibble、重新加载，以及 384 专家、hidden=5120、inter=288 的
eager / Graph 数值对照。已验证小规模 GPU 与注册链；未启动完整模型，
整模型 warmup、生成精度与八 rank 分布式执行仍需后续验证。
导览仅重建及快照检查，未进行浏览器视觉验收。

## V4.1 直通 L3 设备池迁移（2026-11-16）

将 DAS 提交 2295a552a478164fe53fbc85f8fd1f3bdca5f22d 与
180f0f72a4ca43bd30d39e11cabea27888fbe10b 合并后的运行时代码迁入
hcu_sglang/mem_cache/dsv41_direct_linker.py。保留 C1/C2 KV、Indexer
payload/scale 的 FULL 页视图、CP 层归属及稀疏 SWA packed draft 映射。
在 HCU 池注册入口增加 AROUND Hook，仅对 ratio 1/2 分流，其余池调用
当前有效 original。packed draft 辅助逻辑为 plugin 私有，不改官方 helper。

当前支持范围保持原提交的限制：paged C1/C2 与页寻址 SWA、偶数 C2
FULL 页、连续 Indexer buffer，以及 SWA-only packed draft；拒绝 unified
KV 布局及有压缩池的 packed draft。未连接 Mooncake、未验证端到端命中恢复，
不将设备池组装完成解释为整模型 L3 验证通过。

按本次要求不携带原提交的测试增删，也不修改 tests/ 下的目标合同清单。
使用仓库外临时 CPU 检查验证映射和 Hook；正式 CI 目标清单及完整服务验证
另行处理。官方、adapter 和启动脚本均不修改。导览仅重建和快照检查，
没有进行浏览器视觉验收。

## External linker radix-cache validation (2026-11-17)

The plugin wraps the named `handle_hicache_ratio_default` and
`handle_cache_compatibility` resolution steps in
`hcu_sglang/server_args_hooks.py`. It rejects an effective configuration with
both `enable_unified_cache_external_linker` and `disable_radix_cache` enabled,
with an error asking the user to remove `--disable-radix-cache`. The first
step runs before model path resolution and the dummy-model early return;
the later step also checks cache-related declarations. Checks run before and
after the current effective previous handler, without rewriting either flag
or replacing valid baseline behavior. Official SGLang and adapter sources
are unchanged.

The initial implementation only registered a post-process pass. In this
official version the registry is not an automatically executed pipeline, so
the check was not reached at startup. The original 23 passing unit cases did
not establish startup reachability. Real-pipeline and launcher regressions
reproduced that omission before the named-step fix.

Regression coverage is in `tests/runtime/external_linker_cache_validation.py`:
the four flag combinations, conflicts introduced by resolved overrides,
one-time named-hook registration, real CLI parsing and `resolve_once()`, the
launcher boundary before model/service access, and previous-handler behavior.
In the official 0.5.22 plus adapter/plugin container, these fifteen tests and
the sixteen existing `qwen4_fa3_resolution.py` cases passed (31 total). No
model was loaded or restarted by these tests. The guide snapshot is rebuilt
and checked without browser visual QA.

## V4.1 HiSparse and DSPARK migration (2026-11-17)

Source: DAS commits `7ead84f7f6`, `bc2b06fafa`, and `bda41d6895` on
`feat/dpskv41-hisparse`. Target baseline: official `baa9befa38`, adapter
`e063ac0`, and plugin `17dcb4a`. The runtime extension belongs to plugin;
the existing adapter provides the HCU operator and platform compatibility.
The adapter also isolates the official JIT builder's Ninja child from host
bootstrap, after cold builds reproduced a native-library shutdown failure
in the Python Ninja launcher. No official source changes are required, and
deployment does not import the DAS checkout.

Implementation is under `hcu_sglang/hisparse/`, with existing HCU pool,
attention, PD decode, and DSPARK owners extended in place. C1/C2 main KV use
smaller GPU pools and host mirrors indexed by logical FULL pages. Indexer
payload/scales retain their full logical GPU capacity. Pool sizing prices
only main KV by `host_to_device_ratio`. PD preserves region order, replaces
only main-KV pointers with host addresses, and admits requests against the
minimum C1/C2 hot-buffer plus reserved-page/scratch capacity.

Single-token decode and fixed-width DSPARK share the same logical ownership.
DSPARK prepares the verify write page, swaps the logical Top-K union per
source pool, and backs up only accepted records before publishing the step.
Top-K reuse is scoped to a forward, physical KV source, ratio, and indexer
group. The LightOp candidate path publishes logical block IDs so sparse-row
offsets never become KV indices. CUDA Graph capture masks unadmitted rows;
replay supplies the real per-rank request count, including idle ranks.

The current official coordinator frees the rotated hot/scratch union, whereas
the migrated V4.1 transactions retain original allocation ownership. The
V4.1 child coordinator restores its original hot locations before inherited
cleanup; its speculative owner separately frees original scratch. This is
covered by GPU reclamation checks over consecutive verify rounds.

Supported scope remains PD decode on HCU, Mooncake, PP=1, CP=1 and DCP=1,
with separate packed C1/C2 pools. The decode server requires radix caching,
HiCache, and external linker to be disabled; prefill CUDA Graphs are disabled,
while full decode Graphs or eager execution are accepted. DSPARK requires
static, non-adaptive verify, width 2-16, `index_topk` a multiple of 64, and
`width * index_topk <= 8192`. In this official baseline, DSPARK block size 5
resolves to verify width 6. These are decode-side restrictions; the prefill
server need not enable HiSparse and may independently use its supported L3
configuration with a compatible PD layout.

Activation on an otherwise compatible decode recipe:

```bash
export SGLANG_RAGGED_VERIFY_MODE=static
# Append these arguments to the existing PD decode command:
--enable-hisparse \
--disable-radix-cache \
--hisparse-config '{"host_to_device_ratio":2,"device_buffer_size":4096}' \
--speculative-algorithm DSPARK \
--speculative-dspark-block-size 5 \
--cuda-graph-backend-prefill disabled \
--cuda-graph-backend-decode full
```

Validation uses `tests/runtime/dsv41_hisparse_cpu.py`,
`dsv41_hisparse_integration.py`, `dsv41_hisparse_gpu.py`, and
`dsv41_hisparse_dspark_gpu.py`, with GPU tests opted in via
`SGLANG_TEST_V41_HISPARSE_GPU=1`. Small HCU tests check byte-identical paged
transfers, admission and release, source sharing, Graph padding/idle rows,
and two speculative rounds with accepted/rejected records. Full-model PD
startup, RDMA transfer between two model servers, generation accuracy, and
throughput are not established by these tests and remain unverified. No
production server or launch script is restarted or changed by validation.

The applied online tree passed 113 focused tests (95 CPU and 18 small-GPU
cases, plus 12 subtests), with a clean process exit. Adapter Ninja/TVM-FFI
regressions passed 15 cases. The complete adapter bootstrap plus plugin
also reported 8 DSPARK GPU cases passed, but its main interpreter crashed
at shutdown in `rtnl_tc_unregister`; an import-only adapter process without
executing HiSparse also reproduced that shutdown failure. This unresolved
native cleanup issue is not counted as a clean combined-process pass.
Both repositories passed their L0 structural gates (adapter retains 31
pre-existing environment-access warnings). The generated guide passed its
snapshot check; browser layout inspection was not performed for this
runtime-only change.

Deployment must retain the existing plugin entry-point metadata on
`PYTHONPATH` (or an installed editable plugin). A source path alone does
not register `hcu` with SGLang's entry-point discovery. Parameter-resolution
probes must use the same complete bootstrap paths as the launch recipe.

The V4.1 target coordinator obtains its CPU group from
`sglang.srt.layers.dp_attention.get_dp_tp_group`, matching the official
0.5.22 ModelRunner. The integration regression exercises the target hook
without allocating model weights or starting a distributed job.

## 2026-11-19 HCU V4 HiCache Bidirectional AOT Transfers

The adapter MLA transfer wrappers now delegate to the installed native AOT
operators, matching the DAS GPU-index, pointer-table and byte-stride contract.
Empty transfers return before launching the native kernel. The plugin hooks
both V4 paged and state host pools on HCU with page-first layout, disables
staged-JIT write-back and avoids allocating its staging buffer. Other layouts
and platforms call the original initializer. Missing native schemas fail
explicitly; there is no silent fallback to cross-device torch indexing.

Validation: two adapter bridge tests and 20 GPU roundtrip combinations passed
(page-first/layer-first, 1/3 layers, 32/40/656/17408/149760 bytes per row).
Tests use shuffled page mappings, check untouched rows, and execute on a
non-default stream with an event completion fence. Three plugin tests passed
against the registered official methods and unrelated-platform/layout fallback.
The installed binary emitted a launch-bounds warning (1024 threads versus 256)
but all byte comparisons passed and both test processes exited successfully.
Full-model restart, multi-round recovery, multi-GPU transfer and performance
validation remain pending. No official source or launch script was changed.

### Follow-up: Restore Official Automatic Write-back Selection

The bidirectional-AOT override described above has been removed at the user's
request. V4 paged and state host pools now use the unmodified official staging
initializer: eligible pools select staged JIT when its module loads, and AOT
when the eligibility/load probe returns false. The repaired adapter AOT
wrappers remain in place, including the page-first host-to-device load path.
This is not a fallback for errors during staging allocation or kernel execution.
The selection regression covers successful/failed module loading and both
official pool dispatch branches with mocks; it does not validate JIT GPU data
movement or full-model behavior. Existing services require a restart to pick
up this change. No official source or launch script is modified.

## 2026-11-30 Upstream Rebase Verification

The local plugin changes were rebased onto `ebe2977` from
`HYGON-AI/sglang-plugin-das:proj/deepseek4.1`, alongside the adapter changes
rebased onto `0c55b81` from `HYGON-AI/adapter-das:release/sglang_v0.5.22`.
Graph initialization retains both the local V4.1 HiSparse coordinator setup
and the upstream FP8 decode-gather guard on BF16 FlashMLA workspaces. The
adapter retains native MLA AOT wrappers and their pointer/stride contract;
official automatic staged-JIT eligibility remains unchanged in the plugin.
Both upstream and local development notes are retained in the generated guide.

CPU verification passed four extracted-wrapper argument/dispatch tests and
the graph-initialization regression in
`tests/runtime/test_dsv41_hisparse_graph_init.py` (12 flag combinations).
These tests use mocks and do not execute native kernels. Changed Python
files passed syntax parsing, and the generated guide passed its snapshot
check. Container-based validation did not complete and was stopped. GPU
transfers, CUDA Graph replay, full-model inference and browser rendering were
not tested for this rebase. No running service or official SGLang source was
modified.

## 2026-11-26 DeepSeek V4.1 Prefill CP 迁移

参考 DAS 分支 `migration/dsv41-prefill-20261125` 的 `d1a52e3903091f0d1319cd2045c2198b62201b23`。用户提供的 32K trace 在 rank 4 的五步 GPU 时间包络中位数为 446.739 ms，实际全流未覆盖的步间时间为 0.272–0.295 ms。五步中 LightOp `short_cycles<5>` 原地重排 20 次，累计 5.380 ms。参考脚本采用 DeepEP Normal、Unified Prefill 与 tail low-latency，历史 Plugin P20 的 MegaMoE 样本仅作背景。当前参考源码的 CP aux arena 借用在提交中可见，附带 trace 中未观察到该调用。

- `hcu_cp_utils.py` 接入参考实现的 LightOp CP 原地重排。设置 `SGLANG_DSV4_CP_OUTPUT_INPLACE=1` 后，HCU CP8 的完整 32768×5120 BF16 eager gather 在原通信完成后重排行。兼容原 `gather_index`、Graph capture、provider 缺失和其他形状。
- `backend.py` 迁移 `cee1fd5e0` 的 CP 局部投影。设置 `SGLANG_OPT_DSV41_CP_LOCAL_COMPRESSOR_PROJECTION=1` 后，受限于单请求、32K 完整块、CP8 round-robin、C1 或融合 C2 的 HCU eager 路径，每个 rank 先投影本地数据，再汇聚投影结果。跨 rank 行序和后续 KV pooling、store 沿用原 consumer。两项开关默认关闭，可分别复测。
- CPU 路由与数据流检查分别通过 14 项和 19 项。Plugin 测试镜像 Python 3.12 / Torch 2.13 在 8 张 gfx936 上运行真实 RCCL all-gather，原地重排的结果逐位一致。跨 rank 取中位数的 gather 加重排耗时为 3.818 → 3.348 ms，GPU 分配峰值增量每 rank 为 640 → 320 MiB。
- 在原地重排已开启的条件下，以合成数据、真实 CP8 和 Torch BF16 GEMM 路径比较局部投影。C1 的 gather 输出为 320 → 32 MiB，耗时中位数为 4.030 → 0.649 ms。融合 C2 为 320 → 128 MiB，耗时为 4.512 → 1.680 ms。两个投影的最大绝对误差均为 0。CPU 覆盖后续 pooling 与写入，8 卡数据覆盖投影输出和通信。启动脚本的 Unified Prefill Normal/Tail MoE 调度、CP aux workspace 借用与整模型同负载指标仍需验证。
- Plugin 全局注册需要导入 PLE。当前 adapter `e7ff3f2b` 将 `mapped_host_dtk` 移至 `hcu_adapter.infra`。PLE 优先使用该路径，在模块缺失时保留旧路径兼容，模块内部依赖错误继续向上报告。
- 完整 P/D 和 32K Prefill 复测已完成。Plugin 环境的 shared Engram 在注册 101377628352 字节时失败，复测采用已有实跑记录的 `per_rank` 布局。P/D 原生算子检查保持启用。五步 rank 4 GPU 时间包络为 822.921 ms，对照 DAS 446.739 ms；八个 rank 的步中位数为 822.033–823.415 ms。每步实际命中 C2 本地投影三次、C1 一次，trace 中相应 BF16 gather 输出为 64 MiB 和 32 MiB。完整 trace 未出现满足原地重排条件的宽 gather。
- Plugin 五步 Normal dispatch 200 次，DAS 105 次。DAS 的 19 个尾层走 Low Latency Graph，Plugin 在尾层仍用 Normal。主线程 30 次 `hipStreamSynchronize` 合计 0.510 ms。关闭 profiler 后，同组 128 个 32K→1 请求全部完成，输入吞吐为 46,675.33 token/s，三个单请求 TTFT 中位 734.418 ms。DAS 附件与本次使用不同的 HIP runtime 和 Engram host 路径，整模性能尚未对齐，本次未重跑精度数据集。

## 2026-11-26 DeepSeek V4.1 Unified Prefill Graph

- 对照 DAS `f3a73695a`、`b4b0692d9`、`a8f200634`，使用原 `SGLANG_HCU_DSV41_UNIFIED_PREFILL=1` 开关接入单请求 32K、CP8/EP8 的 MoE Graph。层 0–20 走固定容量 Normal Graph，层 21–39 在 bounded replay 的全 rank 16 行边界走 Low Latency Graph。两种 Graph 捕获的是 MoE 内部路径，和 runner 的整模型 Graph 是不同配置。
- Normal 路径在 KV 规划前预留 arena，使用 64 行对齐的 `dispatch_scatter`、DeepGEMM HIPC MODE 1002 和 `combine_gather`。尾层恢复 LL16 通信布局后回放，通过已有 masked HIPC 权重布局调用 MODE 1162。保留原有路由和 shared expert，首次捕获在 8 rank 校验 Graph 与对应 eager 输出逐位一致。
- Normal arena 通过实际 `DeepseekV4ForCausalLM.precompile_kernels_after_loading` 入口注册，原预编译完成后执行。路由、容量、异常与实际 loader 接线等 5 项回归通过。当前候选覆盖完整 32K 单请求，其他形状保留既有行为。DAS 的额外 bucket 与跨 target/draft CP aux 借用待迁移。
- 8 张 gfx936 实测，全部 168 组 Normal 和 152 组 Low Latency 的 rank/layer 组合首次回放与对应 eager 输出逐位一致。每个 rank 的五步 trace 均记录 105 次 Normal Graph、95 次 Low Latency Graph。rank 4 GPU step 中位数为 822.921 → 579.440 ms，较上一版下降 29.59%，较 DAS 参考 446.739 ms 仍高 29.70%。同组 128 请求关闭 profiler 全部成功，输入吞吐 46,675.33 → 56,147.31 token/s，三次单请求 TTFT 中位 734.418 → 638.066 ms。未重跑整模型精度数据集。
- Normal arena 使主模型加载后的单卡显存约增加 2.94 GiB。Rank 4 在无 profiler 压测中记录 allocator 分配失败警告，服务和压测正常完成。GPU 步间仍有 51.334 ms 的最长未覆盖区间，显存告警与空泡原因待进一步定位。

## 2026-11-29 DeepSeek V4.1 32K C2 pooling

- `hcu_backend/backend.py` 将 HCU 大块 PyTorch C2 pooling 按 4096 行分块。BW 上的 32768×512 和带尾块的 4097×512 与原实现逐位一致。分块恢复了此前因 128 MiB 分配失败而中断的 32K 请求。
- 在现有 CP8 单请求 32K 局部投影分支调用容器自带的 LightOp `dsv41_pool_pairs_norm`。复用配对张量并传递归一化后、RoPE 前的 latent，保持索引计算和 KV 写入顺序。缺少可用 native 符号或不支持输入时走 PyTorch 路径。
- Python 3.12／Torch 2.13／DTK 2610 下，实际 32768×512 FP32 行间隔输入的 BF16 输出逐位一致，单算子中位数 2.852 → 0.325 ms。两条完整 32K 请求在分块和融合版之间首 token 与 logprob 一致。
- 同一组 128 个 32K→1 请求在两个版本均完成。融合版 8 个 rank 每步各命中三次融合算子。Rank 4 五步 GPU 中位数 569.574 → 556.733 ms，DAS 历史参考 446.739 ms。本次以带 profiler 的窗口比较，未测同条件下关闭 profiler 的吞吐。

## 2026-11-30 DeepSeek V4.1 `wo_a` K4096 固定量化

- `dsv41_int8_projection.cu` 在已有的 gfx936 `wo_a` 路径为 K4096 选择 512 线程的专用模板。每线程保存 8 个转换后的 FP32 激活值，归约完成后复用这 8 个值写 INT8。原 NaN 检测、饱和与舍入、FP32 scale、hipBLASLt GEMM 和输出缩放沿用现有计算。
- 使用服务容器中的 dcc 26.04 在隐藏设备的进程编译两版 gfx936。新模板的 8 条 BF16 全局读取指令位于首个 block barrier 前，归约后直接复用寄存器。旧版有两段循环各读一次。VGPR 用量由 11 增至 23，同为 0 字节 private segment。通用 K 分支的指令流在归一化局部跳转标签后与原版一致。
- 在同一张 gfx936 上，INT8 输出、FP32 scale、Graph 回放、非默认 stream 和完整 `woa_run` BF16 输出等 9 项与原实现逐位一致。M4096 单次量化中位数从 948.228 降到 486.739 μs，M16 从 7.941 降到 4.977 μs。
- 私有 P 运行同一量化源码，8 个 rank 均加载对应的 `projection.so`。同一组 128 条 32K→1 请求全部完成，8 个 rank 各采集 5 个 step，每步命中 21 次大形状和 19 次尾层 K4096 量化。两条固定请求的首 token 和 logprob 逐位一致。Rank 4 `wo_a` 量化累计从 20.153 降到 10.335 ms/step（−48.72%），GPU step 中位数从 557.242 降到 548.401 ms（−1.59%）。本轮验证覆盖单算子数值、固定请求和 profiler 窗口。

## 2026-11-30 DeepSeek V4.1 D-Spark 输出分块汇集

- P 端调用栈显示，打包的 D-Spark 辅助 hidden state 经 CP all-gather 后，行重排的 `reshape` 再申请 960 MiB 时失败。现有 LightOp 快路径的形状条件为 32768×5120。32K、三层、5120 hidden 的 BF16 辅助输出宽度为 15360。
- 对 HCU 的 round-robin packed 输出，将 512 MiB 及以上的等长分片接入已有分块 all-gather。每块直接写到按 token 排序的最终位置。32K CP8 的最终输出仍为 960 MiB，重排临时区为 63.98 MiB。带 `gather_index` 的尾段继续使用原索引。
- 本地对四种形状验证了分块及尾块的行顺序，对十二个分支用例验证了回退。测试使用 NumPy 模拟 rank 输入和通信。实际节点部署、八卡压测和峰值显存复测待执行。

### 复用 Normal MoE Graph 输出缓冲

- 参照 DAS 的 `reusable_cp_aux_workspace`，32K CP8/EP8、PP1 的 D-Spark packed 输出可借用同设备已预留的 `arena.down`。保持借用到 worker 完成 draft KV 注入，并用 stream event 排定与下次 Normal Graph 之间的顺序。
- 继续分块写入最终顺序。借用命中时，原 960 MiB 输出使用已有存储，另外需要约 64 MiB 临时区。Graph 捕获中、arena 正使用、输入和 arena 别名或运行条件不符时，使用独立输出缓冲。带索引的尾段仍使用原路径。
- 本地以 NumPy 通信对拍和显式 stream peer 验证了输出别名、分块行序、异常释放、跨 stream 等待和 PP2 回退。节点尚未部署或执行八卡复现。

### 省去 D-Spark 不消费的 pre-HC 汇集

- 新的 P 端调用栈在 D-Spark 辅助输出之前，于 `pre_hc_head` 的 CP 重排再分配 1.25 GiB 时失败。32K×4×5120 BF16 下，旧路径的 rank-major 汇集缓冲和 token-major 重排缓冲各占约 1.25 GiB。
- 参照 DAS，HCU 上已开启模型级 D-Spark aux 层捕获时省去 `pre_hc_head` 的跨 rank 汇集。保留 mHC 本地计算和归一化输出，让 logits 与 draft KV 继续消费已有的 aux。其余需要 pre-HC 的请求保留该输出，并复用现有大张量分块汇集。

## 2026-11-30 DeepSeek V4.1 D-Spark Decode top-p 归一化

- D 端随机采样验证经过 `dflash_utils._dflash_top_p_renorm_prob` 时，调用当前进程绑定的 FlashInfer 占位函数并抛出 `NotImplementedError`。
- 由 [speculative_compat.py](../hcu_sglang/speculative_compat.py) 注册 AROUND Hook。HCU 设备张量使用 SGLang 的 `top_p_renorm_probs_triton`，原样传入概率与每行阈值。CPU 张量和其他平台委托当前原函数。
- 本地以封存的官方 HookRegistry 和采样验证函数执行 14 项 CPU 合同，覆盖原故障、实际注册和预导入引用、随机采样分发与回退。另外两项定向单测通过。Triton provider、Torch 张量运算和设备检测使用替身。实际 HCU 数值、Graph 回放及 D 端原请求重放待验证。

## 2026-12-02 DeepSeek V4.1 Unified Prefill mHC 对齐

- 参照 DAS 提交 `c8dd6f14fb`。gfx936 的 Unified CP Prefill 在每 rank 4096 行的完整块使用 16 段 BF16x3 投影和每组 8 行的 Sinkhorn。attention 出口融合 post、combine 和 RMSNorm，向 FFN 传递归一化结果与下一组 mHC 系数。
- 保留 DAS 边界 kernel 的 BF16 RTZ 写回及累加顺序。使用 Plugin 已有的 BF16x3 投影 kernel 和加载后权重拆分入口。短块沿用已有 Mega mHC 路由。
- 容器内 3 项定向测试通过。两组 gfx936 实际张量数值对拍与 Graph 回放通过，其中 Graph 回放与候选 eager 逐位相同。两条固定 32K 请求前后首 token 均为 241、223，logprob 有差异。本轮未跑完整数据集。Windows 全量单测仍有历史同名的 27 项失败。
- 相同的 32K→1、并发 1、CPU/GPU 采集配置导出 8 个 rank，每 rank 5 步。逐 SHA 核查后，40 个 rank-step 的前段均命中 42 次 BF16x3、42 次 grouped Sinkhorn、21 次融合 attention 边界和 21 次 AITER FFN post。尾段均保留 19 次 Mega mHC，Normal 和 Low Latency Graph 仍分别覆盖 21 层和 19 层。
- Rank 4 第 3 步前 21 层 mHC 的 GPU kernel 累计为 45.233 → 26.354 ms，DAS 为 26.988 ms。五步 GPU 包络中位数为 491.555 → 502.754 ms，DAS 为 446.739 ms。同一第 3 步 GPU 活动未覆盖区间为 16.026 → 23.265 ms，DeepEP LL dispatch 累计为 0.676 → 11.214 ms。局部 mHC 耗时下降，整步 profiler 时间仍高于原生。结果限于本次 trace。

### LightOp BF16x3 的部分块限制

- 原版 `bench.sh` 的 112540-token 预热触发 gfx936 LightOp 对不足 4096 行的 BF16x3 调用拒绝。P 的 8 个 scheduler 抛出同一异常，D 因与 P 的 KV 传输断开而返回 0 个生成 token，客户端退出 1。
- 保留原有环境阈值，并在选择 LightOp BF16x3 前检查设备行数限制。gfx928/gfx936 的非空块至少需要 4096 行。更短的块使用已有 TF32 路径，4096 行的 Unified Prefill 优化继续适用。定向合同覆盖 128、4095 和 4096 行。

### 原版 Weiguan Prefill 压测的显存复测

- gfx936 原版脚本在 1K、128 请求的并发档触发 hipBLASLt OOM。Plugin 的 `wo_a` 形状 plan 保留各自的矩阵布局、算法和 workspace，按设备共享 hipBLASLt handle。单卡实测首个 plan 之后的 16 个测试形状均无额外显存分配，M16/69/4096 的 BF16 eager 和双流 Graph 输出逐位相同。
- P 静态显存比例 0.80 的测试跑完无前缀命中的 10 个并发档，随后在 93% 前缀命中的 112540-token 单请求档再次遇到 hipBLASLt OOM。该轮在 32K 无前缀命中档完成 16/128 时触发采集，8 个 rank 各有 5 个 32K step。Rank 4 GPU 中位数 455.284 ms，原生 DAS 446.739 ms，差 1.91%。第 3 步 GPU 活动未覆盖时间为 2.012 ms，DAS 为 2.070 ms。
- P 静态显存比例 0.75 的测试通过 20 个单请求档和 15 个完整并发档。第 16 个并发档为 32K、93% 前缀命中，完成 89/128 后退出码为 1。P 的多个 rank 分配失败，随后 hipBLASLt 报 OOM。退出前批次出现 15～16 条请求、32768 个新 token。无前缀命中的 32K 并发档完成 128/128；该档另取 8 rank 各 5 个稳态 step，Rank 4 GPU 中位数为 454.756 ms，较 DAS 的 446.739 ms 高 1.79%。
- DAS 源码参照 `50249499f9`，预留 workspace 复用参照 `89beebaee6`。两侧 `_profile_available_bytes` 的函数 AST 相同。原生启动记录为 0.88、full KV 容量 1522688、SWA 容量 104704，Rank 0 就绪时可用显存 7.32 GB。Plugin 此轮为 0.75、1163008、104704 和 15.04 GB。两侧的静态显存比例只是 KV 预算的输入之一。DAS Normal Graph 支持配置中的多请求和更多行数档位，多个档位共享 Graph 临时池。DAS 还允许 masked/contiguous HIPC 回退和 CP compressor 借用已预留的 MoE buffer。Plugin 当前 Graph 仅接单请求 32K 完整 extend，CP aux 借用也限定为每 rank 4096 行。该源码差异解释了需要优先检查的运行时分配路径，触发 hipBLASLt OOM 的具体上游调用仍待测量。

### Prefill 临时显存复用

- 参考节点 DAS `50249499f9` 上的 `ebeb52f6d9` 和 `89beebaee6`。在现有 Unified Prefill 的 Normal Graph arena 上加入 HIPC eager 路径与 CP gather 借用。借用按设备检查容量、别名和 Graph 捕获状态，沿用 arena stream event 排序。
- contiguous HIPC 复用激活、scale 及共享底层存储的 gate/up 和 down 缓冲。借用覆盖 scatter、两次 GEMM 与最终 gather，输出由独立缓冲承载。masked HIPC 的 gate/up 可复用，供后续 DeepEP combine 的输出仍由独立缓冲承载。
- legacy interleave CP 将 compressor 的全局行汇集到预留 buffer，投影在作用域内完成。已有本地投影、带索引的汇集、CP v2、TBO 和对称显存保留原路径。D-Spark aux 可按实际行数借用预留空间，使用可用的原地重排或分块 gather。是否借用与 collective 次数解耦。借用持续到 draft KV 消费结束。
- gfx936 节点的 8 项定向测试通过，包含 3 个本轮回归。MoE 调用验证使用真实设备存储和指针，GEMM、量化、scatter/gather 使用测试替身。跨流测试使用实际设备 stream 与 event。新回归在变更前的节点运行副本失败。单请求 32K Normal/LL Graph 的准入范围沿用现有实现。
- 在隔离 P 使用 `mem-fraction-static=0.80` 和 `max-total-tokens=1522688`，启动日志确认实际 full KV 容量为 1522688、Rank 0 可用显存 14.84 GB。原版 `bench.sh` 通过 20 个单请求档和 18 个并发档。32K、93% 前缀命中的 128 请求全部完成。98K、93% 前缀命中档到 113/128 时 P 端出现 hipBLASLt OOM。原路由 P 同一失败窗口恢复健康，控制器终止本轮客户端并移除本次临时 worker；整套矩阵仍待通过。
- 无前缀命中的 32K→1 档完成 128/128，在第 16 个请求完成后触发采集。8 个 rank 的 trace 均通过 SHA 核对并含 5 个匹配 step。Rank 4 GPU 中位数为 459.569 ms，原生 DAS 为 446.739 ms，差 2.87%。第 3 步 GPU 活动未覆盖时间为 2.002 ms，DAS 为 2.070 ms。此数据对应采集窗口和当前容器依赖。

### Prefill INT8 GEMM handle 分配

- 复现中，112540 token、93% 前缀并发档的 fatal 栈为 LightOp `scaled_mm → Plan::Plan → hipblasLtCreate → hipMalloc`。DTK 在创建每个 handle 时申请 25 MiB。故障 rank 三次申请返回状态 2。即使 `hipMemGetInfo` 报告约 5.47 GiB 空闲，该分配仍失败，原因尚未由抓取确定。
- 核对原生 DAS `50249499f9` 和其容器中的 LightOp。DAS 的常规 LightOp GEMM 使用调优的 ASM，原生 SGLang 仅将完整 CP8 chunk 的 `wq_b` 送入 channelwise hipBLASLt。Plugin 在 Unified Prefill 的动态对称 CT INT8 路径采用同款 channelwise 入口。其余命中当前 LightOp 缓存表的形状由 ASM 或已配置的 Triton 处理。修复落在 Plugin 量化分派，沿用现有启动开关和镜像依赖。
- gfx936 单卡对照各 11 个算例，检查的 BF16 输出切片与数学参考逐元素一致。原路径触发 6 次来自 LightOp Plan 构造的 handle 创建，修复路径为 0。该结果覆盖所测形状和调用入口。
- 隔离 P/D 复测在有效 full KV 1522688、静态比例 0.80 下完成 Weiguan 的 20 个单请求档和 20 个并发档。并发档均为 128/128，包含 98304 和 112540 token 的 93% 前缀命中档。未重现原 OOM。与历史 DAS JSON 相比，32K 并发吞吐差 −1.55%（无前缀命中）和 −4.55%（93% 命中）。GSM8K 1278/1319，HumanEval 159/164，均为本次全量实测。

## 2026-12-02 GLM W4A8 DeepEP prefill 与 LayerSplit KV

按原生 glm5.3-w4a8 提交 `5a1de24ce2` 迁入 eager CP 前缀的 packed KV pool writer。LayerSplit 在 gather 后更新所属层以及已预取的远端 scratch，跳过没有 compact 映射的行。普通池沿用现有 packed store。CT W4A8 DeepEP normal 在 top-k 前启动 shared expert，使用原有量化和权重布局。显式 `SGLANG_GLM_PREFILL_K1_INDIRECT_A=0` 优先于 prefill 总开关。Decode 复用已有 `SGLANG_LIGHTOP_FUSION_PHASES=verify,draft_decode` 分发。

原生 GLM-5.2 W4A8 在 gfx936 上的全量记录为 HumanEval 161/164、GSM8K 1289/1319、GPQA Diamond 179/198。本次 Plugin 移植的 GLM-5.2/5.3 W4A8 与 GLM-5.3 Channel FP8 实机调用、性能、精度待验。
## 2026-12-03 DeepSeek V4.1 P/D 部署配置迁移

- DAS 对照范围为 `3a5a23806f..7bc57984ac`，Plugin 基线为 `e1ecb3e`。两项迁移落在 Plugin，分别为 `3fc886dc9b` 的 HCU D-Spark RoPE 两块余量和 `32c8f5702c` 的 gfx936 masked HIPC 调度。
- RoPE 初始化以运行时解析出的最大 draft 宽度计算缓存长度，meta 分配和实际频率预计算使用同一长度。HIPC 调参默认关闭。启用后仅对已知 48 专家、W13/W2 形状和 `expected_m` 生效，保留已有 Prefill tail Graph 的调度。
- L0 和 14 项 CPU 分支及尺寸验证通过。隔离源码启动的 P/D 通过 HTTP 健康检查，D 完成八个 DP rank 的预热。真实 Decode 性能用两组模拟接收配置分别测试，单独抓取 trace。整体性能对齐和未迁移的缓存布局改动仍需验证。
- 同一隔离源码在 P/D 真实 DSPARK block 5 下各跑一轮 GSM8K 和 HumanEval。GSM8K 1282/1319（97.19%，相对历史 DAS 两轮 2569/2638 下降 0.19%），HumanEval 160/164（97.56%，相对历史 DAS 157/164 提升 1.91%）。1483 条响应成功，HumanEval 164 条 prompt token 数一致。GSM8K 的 4 条长度截断响应参与评分。

## 2026-12-04 DeepSeek V4.1 Decode 投影与 Verify MLA 优化

- 将以 `7dacdba` 为基线的隔离候选同步到本仓。三个运行时文件与节点八卡复测的源码一致。此前 P/D 精度结果对应 `7dacdba`。
- `wo_a` 在 M40 Draft 和 M48 Verify 的 G8、N1024、K4096 分组 INT8 投影优先选择已验证的 hipBLASLt 算法。保留已有权重布局、workspace 校验和默认 heuristic 回退。M4096 的算法选择沿用原逻辑。
- `SGLANG_HCU_DSV41_COMPACT_VERIFY_GATHER` 默认关闭。在 HCU D 端显式开启后，DeepSeek V4.1 的目标 Verify 在 48 行、64 heads 和受支持的 KV 形状下调用 LightOp compact gather 和 FlashMLA BF16 稀疏 attention。每次调用在当前 stream 分配临时缓冲。其它形状保留原有分派。
- gfx936 单卡 Graph 下，M40 完整投影从 173.79 降到 68.36 μs，M48 从 177.47 降到 70.88 μs，验证输出逐元素一致。BF16 MLA 的四组测试包含变化的 KV 索引和有效长度，对 FP32 参考的最大绝对误差为 0.00267。
- 128K→1024、BS8/C64、模拟接受长度 3.2，每版完成 128 请求。未开启 profiler 时，Plugin 吞吐从 2260.80 升至 2545.31 tok/s，平均 TPOT 从 25.27 降至 21.81 ms。DAS 基线为 3563.45 tok/s 和 16.35 ms。单独采集的八卡 trace 确认每 rank 40 层中有 38 层 Verify attention 使用 BF16 compact 路径。
- DeepEP combine 仍是最大的已测 kernel 差异。当前 DeepGEMM masked HIPC 拒绝对行 stride 为 5200 的张量直接输出。整体 Decode 性能对齐和本候选的 GSM8K、HumanEval 复测待完成。

## 2026-12-04 DeepSeek V4.1 P/D INT8 Indexer

- 对照 DAS `7bc57984ac` 接入 `SGLANG_DSV41_HCU_INT8_INDEXER`。Plugin 默认关闭该开关。启用后，C1/C2 使用原生 LightOp 的 INT8 RoPE 和量化，Index-K 每槽 132 字节，KV 容量按该布局计入。P/D 传输校验包含 Index-K 布局标识。
- Prefill 使用 INT8 候选稀疏算子或有显存上限的 INT8 dense logits。Decode 和 Verify 使用 INT8 全量及候选分页打分，绕过 FP4 schedule。关闭开关沿用已有 FP4 路径。
- 原容器的 LightOp 缺少此 INT8 ABI。使用 LightOp `9c42524b663228ca2140a734cf23ee46144fad73` 构建 gfx936、Python 3.12、Torch 2.13、DTK 2610 wheel，SHA256 为 `12d6530822c404c164dfe8956f2a9b9bb7324a7c2ba7f6a7fdb5f26a658924e4`。`12-03/p.sh` 和 `12-03/d.sh` 默认启用，在开启 INT8 时优先加载该 wheel 的独立目录。
- P/D 两节点分别用真实 gfx936 单卡验证了 C1/C2 的 Index-K 写入、Prefill dense、Decode 全量与候选打分和 Graph 回放。LightOp 官方 INT8 算子测试通过 164 项，15 项其它长上下文组合未选中。两份脚本在开关 0 和 1 下的入口、依赖路径和 P/D 角色检查通过，部署后的脚本通过双端 SHA256 和 `bash -n` 核对。
- 切换配置在下次以同一开关值启动 P/D 时生效。本次未重启运行中的模型服务，整模型精度和吞吐待复测。

## 2026-12-04 DeepSeek V4.1 Mooncake PD 的启动契约

在 HCU interleave prefill 中，官方参数记录由权重缓存子进程重新解析。插件 CLI 将
`--enable-cp-cache-layer-split` 写入随 spawn 继承的配置。replay 校验和目标模型 KV
pool 读取同一个 `cp_cache_layer_split_enabled()`。draft worker 保持自己的 KV pool。
该组合沿用 Mooncake、Compressor V2、禁用 prefill graph 等 LayerSplit 门禁。
DeepGEMM W8A8 逐通道专家在权重构建与已构建权重复用入口按每 rank 的 token 容量
配置 decode kernel，和参考 fork 的 W8A8 路径一致。

有界 replay 将每个请求的持久 KV 和位置 tag 放在同一个槽位对应的 ring，CP
prefill 只持有本 rank 所属层。Mooncake `dsv41_swa_window` 传输由全局层号与
KV/tag 类别配对，按 P、D 各自的请求槽位寻址；零行、sink 和本次 forward 的
读写 workspace 不上网。启动准入校验 ring 容量与 KV 格式。IPC client 映射
daemon 预打包权重后，在当前进程重新配置 DeepGEMM W8A8 的 decode 阈值。

## 2026-12-04 DeepSeek V4.1 合入 SGLang 0.5.22 的冲突整合

- 统一保留 DeepSeek V4.1 CT W4A8 的 checkpoint 别名和激活配置，在同一 CT Hook 下按 checkpoint 选择 DeepSeek 的 DeepEP/MegaMoE 路径或宿主已有的 GLM CT 分派。
- 保留 Prefill Graph 工作区借用和 gfx936 HIPC 调度，同时适配目标分支的输出宽度补齐与裁切。TopK 的公共路径每次只做一次 EPLB 映射，沿用 DeepEP 的 int64 与 MoriDAS 的 int32 padding 合同。
- 合并 P/D KV 窗口传输、HiSparse 的 HIP 编译分支与宿主指针映射，保留服务参数与 Hook 清单两边的入口。离线导览以 LF 检出重建。
- 本地 L0、导览一致性与 6 项导览单测通过，14 项定向检查使用明确的 CPU 替身验证分派与张量形状。Windows 全量 271 项测试与目标分支基线的失败、错误和跳过用例完全相同。整合版本的 GPU 实机、P/D 精度与性能留待目标镜像复验。

## 2026-12-04 DeepSeek V4.1 W4A8 合入后起服与精度复验

- 验证于 12 月 4 日开始，12 月 5 日完成。以合入提交 `8571858` 为基线。原版 IFB、P 和 D 均在权重加载时因 SlimQuant 的 `swiglu_limit` 重复声明退出。删除重复声明，并将通用 CT W4A8 HIPC 路由与 SlimQuant 的 masked 和 contiguous HIPC 路由区分开。gfx936 调优使用现有的架构查询。
- P 端 LayerSplit 的无页 rank 使用 HCU C1/C2 空页保护，继续输出 latent 和更新 C2 状态。有页 rank 沿用宿主构建入口。DeepEP 在 combine 边界释放保留的 dispatch 输出引用，修复本次 IFB 的 Graph 捕获 OOM，保持生产者事件的既有行为。
- gfx936 八卡 IFB 和跨节点 P/D 均通过起服及真实生成。IFB 并发 64 的 4K Prefill 和 Decode 吞吐较旧 Plugin 分别变化 +0.19% 和 +5.62%。P/D Prefill 完成 40 档，吞吐变化中位数 −1.12%。P/D Decode 128K→1024、并发 64 的吞吐为 2740.69 token/s，较旧 Plugin 提升 1.25%，平均 TPOT 为 20.02 ms。
- IFB 的 GSM8K 1283/1319、HumanEval 156/164，P/D 的 GSM8K 1275/1319、HumanEval 155/164。四项达到相对降幅不超过 5% 的门槛。P/D 首次在长压后复用 P 进程时发生 hipBLASLt OOM。用相同配置重启 P 后，全量精度复测零请求错误。长压后在同进程切换精度负载的 OOM 原因仍待定位。
- 定向 CPU 合同覆盖量化路由、空页源码选择与引用生命周期。三项容器单测在隐藏 GPU 时受设备初始化限制，未进入用例。节点运行时的六处源码改动与本地提交内容通过归档哈希核对，换行按 LF 归一化。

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
## 2026-12-05 DeepSeek V4.1 HCU P/D SBO 启动兼容

- 使用 SGLang 0.5.22、Plugin `fca5b3e` 和新镜像的原装依赖复测。P、D 在请求 `--enable-single-batch-overlap` 时，宿主 `initialize_moe_config` 把 HCU 的 CUDA 兼容能力值识别为 SM90，并在加载权重前报错。
- 在 Plugin 的 `batch_overlap.py` 注册初始化 Hook。对已识别的宿主门禁，仅在该函数的私有命名空间内使用 HCU 的平台判定。保留原函数的 MoE 参数、SBO 状态和其他平台行为。容器的 SGLang 和 adapter 继续使用镜像原装文件。
- 用镜像内的原始初始化函数和 HookRegistry 执行六项合同，覆盖原错误、HCU 上启用 SBO、已导入调用点、其他 MoE 标志和非 HCU 的 SM90／SM80 分支。同镜像运行新增的定向单测通过。实际 gfx936 P、D 八 rank 就绪时，`/server_info` 均报告 SBO 已启用。
- Decode 使用 128K 输入、1,024 输出、并发 64 和模拟接受长度 3.2。关闭与开启 SBO 两轮均完成 128 个请求。开启后输出吞吐从 2,521.30 提升至 2,802.83 token/s，平均 TPOT 从 21.43 降至 19.90 ms。IFB 沿用原有配置，在相同镜像中完成六个场景和 292 个请求。本轮精度验证覆盖生成冒烟。

## 2026-12-03 · DAS !27 的 Mooncake load-back 与提前发送

来源为 DAS MR !27 合入点 `00d6c63895`。目标基线为 official v0.5.22
`baa9befa3815`、adapter `1573258`、plugin `e77c086`。
`mooncake_load_back.py` 复用目标宿主的请求私有槽位与完成裁决。
构造每个组件和提交队列后同步各 rank 的结论，失败时取消已入队任务并
回滚分配。PD 提前发送检查 request-private 外部加载状态，保留 staging
第一次记录的前缀边界。现有 P/D drain、ACK 和退队生命周期继续负责回收。

Windows Python 3.13 上通过 4 项目标行为测试和 9 项现有 PD 退队契约检查。
真实 Hook apply、HCU collective、Mooncake 原生传输与生成路径需在目标镜像验证。

### DAS !27 的 DFS 健康门控

从 `00d6c63895` 保留独立的读写探测、超时和有效策略状态机。接入现有
Mooncake 构造与 warmup，并通过 UnifiedRadixCache 和 Decode offload 的现有
轮询边界同步策略。仅在实际配置 distributed DFS 时启用探测。
显式嵌套配置先于 CLI 和环境变量。SGLang 的原生 BatchGet/BatchPut 超时码可
立即收紧策略。本步骤保留 !27 单次探测 5 秒的配置，以便 !39 独立迁移。
来源的 15 个 CPU 状态机用例已适配导入并通过。

### DAS !27 的设备读取和等待队列 DFS 预取

支持可选的按页聚合与原生 ReadPlan，并沿用官方设备读取线程和 layer-ready
counter。目标宿主的 range metadata 继续负责目标指针，部分会话启动失败会
执行清理，最后一层完成标志延至普通读会话释放后。兼容协商和逐层 ReadLayout
采用 DAS !45 的公开接口，留旧包的 range 回退。

等待队列通过 `Scheduler._get_new_batch_prefill_raw` 接入。调度线程形成共同
RID 顺序并裁决准入，后台线程提前读取 DFS。预取会话用引用计数和正式读共享，
取消的任务在底层调用结束后才释放。此实现覆盖等待队列阶段，DAS 将模型
forward 移到线程后并发接收请求的 ingress 优化未接入。

4 项 CPU 回归验证整页 I/O 元数据、部分会话启动清理、预取的会话复用和取消
时序。HCU/DFS、ReadPlan 原生执行、各 attention rank 消息序和 GPU 数据正确性
需在部署镜像内验证。

### DAS !39 的 DFS 单次探测预算

来源 `6d68ce969a`。把 plugin 配置解析的单次探测默认值提高到 25 秒。
轮间等待、读写状态阈值、显式配置优先级和实际数据 I/O 超时保持原语义。
同一套 DFS 健康检查 15 项通过。

### DAS !45 的 Mooncake 包协商

来源 `6c193ad8ef`。统一使用已迁入的 `setup_store()` 协商旧包参数和
原生预取开关。诊断 HTTP 使用系统分配端口，旧包可关闭可选端点；
tenant 和 SSD 放置参数缺失时明确失败。历史抽取哈希保留，适配后的
定义另记哈希。18 项纯 CPU 包协商用例通过，真实 wheel 与 Master RPC
仍需在部署环境验证。

### DAS !45 的预取、加载与客户端指标

等待队列记录入队、提交、跳过、任务结果和 ready-to-claim 延迟。Direct
Linker 记录逻辑恢复 token 与加载耗时。SGLang HTTP 和 gRPC sidecar 暴露
内嵌 client 推送的累计快照。接收流程继承官方 API key，保留序列去重、原子
写入、过期摘除与失败日志。Master 统计通过原生服务端点注册接入，真实
物理读和消费指标依赖配套原生 RPC。

7 项 CPU 测试覆盖序列、非法内容、过期、TLS 参数、日志、HTTP 和 gRPC
sidecar 认证。HTTP/gRPC 用例使用官方 v0.5.22 的真实轻量 auth 模块。
官方 v0.5.22 的健康请求使用单请求和响应时间戳，保留其现有 heartbeat 语义。
当前没有 forward-ingress 路径，故无此来源的 `forward_received` 样本。

### DAS !45 的独立 Router 源码补丁

以官方 v0.5.22 的 `baa9befa381511cd4d56f83980951e5a45fffc6d` 为基线，
重放 `6c193ad8ef` 相对第一父提交的 7 个 `sgl-model-gateway` 文件。
PD 选择与结果收敛采用 !45 的一次双派发，保留官方派发阶段的
WorkerLoadGuard。SSE outcome、worker 归因与日志限流随 Router 原生包交付。

在官方 SGLang 源码仓按以下步骤应用并测试。补丁文件为
[`sglang-v0.5.22-router-mr45.patch`](../patches/sglang-v0.5.22-router-mr45.patch)。

```bash
test "$(git rev-parse HEAD)" = baa9befa381511cd4d56f83980951e5a45fffc6d
git apply --check "$ROUTER_PATCH"
git apply "$ROUTER_PATCH"
cargo test --manifest-path sgl-model-gateway/Cargo.toml routers::http::pd_router
cargo test --manifest-path sgl-model-gateway/Cargo.toml routers::streaming_utils
```

本轮在原样官方文件上执行了 `git apply --check`，并解析了 6 个 Rust 文件。
当前机器缺 Cargo，未执行编译、Rust 测试及 Router wheel 构建。实际交付时
从同一源码构建和安装独立 Router wheel，再跑单侧失败及正常流。只更新
Python Engine wheel 的部署继续使用当前 Router 的行为。

## 2026-12-05 Mooncake L4 合入 dev4.1

目标分支为 `sglang_v0.5.22_dev4.1`，合入前基线为 `fca5b3e`。
按原顺序逐条迁入 `L4_hi_cache` 上的 `d839038`、`a712e5c`、`ff367b9`、
`1fd5633`、`7a441dc`、`298abb7`、`fd2485c` 和 `4c9d834`。
每笔目标提交保留来源 SHA。已有 DeepSeek V4.1 的 PD 退队、SWA 请求窗口和量化改动随目标基线保留。

目标分支的运行入口未注册旧 CPU Cache Hook 组。迁入 Store 参数协商时，
在现有 Mooncake DFS 集成入口注册官方 `MooncakeStore.__init__` 的 AROUND Hook。
它复用缓存配置的装饰逻辑，接通初始化参数协商及诊断端口配置。
其余 CPU Cache Hook 沿用目标分支的启用状态。

在 Windows 上对本次整合执行了 49 项 Mooncake 测试、3 项 Store 源码及注册入口测试、
10 项 PD 退队测试和 6 项离线导览测试，全部通过。L0 门禁通过。
同一环境中的全量测试由基线的 271 项增至候选分支的 323 项，
两次运行的 3 项失败、53 项错误和 37 项跳过均对应同一批测试。
Router 补丁在官方 v0.5.22 文件上通过应用检查与实际应用，涉及的 6 个 Rust 文件通过语法解析。

真实 HCU 多卡、Mooncake DFS 读写与缓存命中、Rust Cargo 编译和独立 Router wheel 的运行仍待验证。
参数、回退与分层部署说明见 [Mooncake L4 与 PD Router 迁移说明](mooncake-l4-migration.md)。

`sglang_v0.5.22_L4_hicache` 在 release 的 `7d11ad2` 上重放 `fca5b3e` 之后的八笔 L4 提交。
release 已压缩合入旧分支的 DeepSeek V4.1 历史，同时带有 HCU SBO 启动修复和部署示例更新。
重放时合并两份开发记录和时间索引，按 release 的文档和测试重新生成离线导览。
本地 L0 和 68 项 L4、PD 与导览定向用例通过。相同 Windows 环境中，
全量测试的失败、错误和跳过项与 release 基线逐项一致。SBO 专项运行测试需要 PyTorch，本次环境缺少该依赖。

## 2026-12-05 Qwen4 paged sparse GQA head 分组

基于 `release/sglang_v0.5.22@20d8fc6`。QSA decode 和 paged prefill
按 FA paged 接口的要求检查正整数 Q/KV head 比例。FA 的 packed prefill
接口继续使用其 1–16 分组限制。已有 KV 布局、dtype、设备和 Graph
检查继续适用。

在 bw46 DTK2610、gfx936、镜像 `6d002051af81` 上验证。先复现了
4:1 和 8:1 在原分支没有进入 paged decode 的回归。随后用 BF16、
E4M3FN 和 E5M2 KV 直调 FA，逐一验证 1:1 到 17:1，并抽测 24:1、
32:1、64:1、128:1、257:1，66 个样本均通过 FP32 对拍。零 Q head
和非整除 head 数均被 FA 拒绝。插件 GPU 单测 7 项通过，覆盖真实
KV pool、4:1 和 8:1 的变输入 Graph replay，以及 17:1 的 eager 调用。
TP4、TP4/EP4、TP2、TP2/EP2 的所有 rank 均使用 FP8 paged decode。
TP4、TP4/EP4 和 TP2 的长输入性能请求也命中 FP8 paged prefill。
EP1 使用 AITER MoE，EP2 和 EP4 使用 Triton MoE。

验证范围为单机 Qwen4-35B-A3B、BF16 权重、E4M3FN KV 和 EAGLE
的 smoke。全量精度、多机、其他 HCU 架构及原生 FA kernel 调优留待
独立验证。

### QSA 默认选择 FA paged attention

Prefill、decode 和 BF16 压缩 K 选点自动使用满足条件的 FA 接口。旧的
三个 QSA 路径开关及 W4A8 配方注入已移除。Prefill 和 decode 的
Triton 回退覆盖未支持的输入或缺失的 FA 导出。回退的 KV gather
保留索引的顺序和重复。FA 内核错误继续由调用方处理。

在 bw46 DTK2610 上运行专项 CPU 测试 24 项和 GPU 测试 23 项，
其中 GPU 测试覆盖 NHD 和 BHSD、真实 KV pool、空行、Graph replay、
缺失 FA 导出、非整除 head 比例、CP 和架构回退。

未设置 QSA 路径变量时，Qwen4-35B-A3B 的 TP4、TP4/EP4、TP2
和 TP2/EP2 四种布局均通过健康检查。所有 rank 命中 FA FP8 paged
decode 和 FA selector。TP4 和 TP4/EP4 也记录到 FA FP8 paged prefill。
每种布局文本 10/10、原生图像 1/1、性能请求 24/24。OpenAI Chat
图像用例仍受镜像的模板丢图问题影响。L0 通过。全量 unittest 中的
MiniMax H3 USP 导入错误与此前的 upstream 基线复现一致。

## 2026-12-06 Mooncake Store 本地缓冲区接线

PR #198 的代码质量检查发现构造器对 `DEFAULT_LOCAL_BUFFER_SIZE` 的隐式引用。
构造时从宿主 SGLang 的 Mooncake Store 模块显式读取该值，并传给常规和
standalone 两种初始化入口。两条路径继续使用宿主解析的缓冲区大小。
CPU 回归先复现缺少隐式全局变量时的错误，再确认两个入口均收到宿主设置的值。

## GLM-5.3 CT W4A8 独立 MegaMoE eager prefill

在 gfx938 EP8、MoE TP1 上显式选择 `--moe-a2a-backend megamoe`、`SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe`、`--quantization compressed-tensors` 并关闭 CUDA graph。CT 专家沿原 checkpoint loader 读取 INT4 权重，转换为 HIPC 布局，使用 checkpoint 的真实 per-channel scale。共享专家单独计算，路由按物理 EP rank 合并 BF16 部分和。空本地 rank 仍参与集合通信。

参照原生 `glm5.3-w4a8@5a1de24ce2` 和独立库 `Sherlolo/DeepGEMM-megamoe-w8a8@91cdff7`。该库的 W4A8 接口支持 eager；GLM H6144/topk8 经 staging helper 走 LightOp 逐 token INT8 量化。支持 capacity_num_tokens 参数的运行库可以接收当前步容量。目标容器 wheel ABI、各 rank 调用、性能与真实请求精度待验。

## 2026-12-03 Qwen3.8-27B TP2 AllReduce、Gemma RMSNorm 与逐 token 量化

在 `e77c0865` 的 Qwen decoder FFN 输入边界注册完成 `ATTN_TP` 求和的候选。
目标 runner 加载模型后按层核对实际 Gemma 后端、量化 scheme 和 GateUp 投影，
两个 rank 就支持的层与数据类型达成一致后创建通信缓冲。在可处理的调用中，
Gluon 直接读取本地 partial 和 peer 的 IPC 缓冲，写出新的 BF16 residual，
并向 `gate_up_proj` 交付量化激活和 `[M,1]` 的 FP32 scale。两个 rank
各持有一组双缓冲，跨层复用，捕图之前准备，释放时先关闭 peer 映射。
开关及模型白名单见[配置说明](configuration.md#qwen38-27b-tp2-gluon-通信与量化融合)。

调优内核来自 [gfx936 INT8](https://github.com/Zhuwenbopro/hcu_kernel/blob/d6852811c0504836e93e910b030abf5f73673dce/triton_allreduce_gemma_rmsnorm/gfx936/tp2_gluon_tuned.py)
和 [gfx938 INT8/FP8](https://github.com/Zhuwenbopro/hcu_kernel/blob/d6852811c0504836e93e910b030abf5f73673dce/triton_allreduce_gemma_rmsnorm/gfx938/quant938_release.py)。
移植后保留按行数选择的 grid、wave 和规约顺序，插件自行管理 HIP IPC，
并在设备同步超时时报告错误。超出缓冲容量的 batch 交回原有 FFN 准备逻辑。
独立的 GDN 输入、Q/K 按 head 归一化与 MTP 草稿模型继续沿用各自的路径。

BW47 的 gfx936 INT8 和 nmz26 的 gfx938 FP8 都用两张卡做了 eager 和
更换输入后的 Graph replay 对照。参考路径使用 RCCL、服务默认的
`sgl_kernel.gemma_fused_add_rmsnorm` 和 GateUp 自己的逐 token 量化函数。
结构化输入的 12 组逐位一致。真实 checkpoint 的第一层 norm 权重配随机
BF16 输入，`M=1/16/81/161/2049` 各跑三次，每种精度每 rank 共比较
35,450,880 个量化值，均有 2 个值相差一级，所有 scale、residual 和两
rank 的输出均逐位一致。上述两机覆盖 gfx936 INT8、gfx938 FP8。

BW47 的 Qwen3.8 INT8 验证中，两个 rank 都为 64 个 FFN 边界完成初始化并
分派了融合算子。较小 Graph 的启用和关闭服务各通过三个确定性问题。
按 48 个最大请求、240 个 Mamba slot、GDN SSM replay 及 NEXTN 3/1/4
运行时，启用和关闭服务都通过这三个问题，输出 token 一致。关闭服务
完成并发 1、4 的短负载。
nmz26 已验证 FP8 关闭服务的小 Graph 冒烟。指定的完整 FP8 参数在关闭
基线加载模型时因其他服务占用全部 GPU 而显存不足，未取得完整服务 A/B。
两机使用的预装 adapter 与插件会同时注册 SlimQuant，服务验证设置
`HCU_SLIMQUANT=0`。仓库 L0 通过，在同一 BW47 安装环境与原始基线相比，
全量 unittest 没有新增失败用例。

### 插件 wheel 的文件组织

`hcu_sglang.kernels.communication.tp2_gemma_quant` 随插件分发，包含
gfx936、gfx938 的 Gluon 内核、公共规约、HIP IPC 和通信缓冲管理。
`hcu_sglang.models.qwen.ffn_allreduce_quant` 负责 checkpoint 准入、数值
后端选择以及 attention 到 GateUp 的交接。插件通过包内相对导入加载内核，
算子使用运行环境提供的 Torch、Triton 和 HIP。模型接线还使用 adapter 提供的
`sgl_kernel.layernorm` 和 Gemma 后端配置，由 SGLang 当前有效的 Gemma 实现
决定 norm 的输入精度。

### 更新 adapter 后的双卡验证

两台节点都安装了来自 `adapter-das` 提交 `b508c4b` 的 `hcu-adapter` 和
`sgl-kernel`，以及同一份从插件提交 `7a1e965` 构建的 wheel。在干净工作目录中
用安装包启动，两边都复现了 adapter 和插件同时注册 `slimquant_w4a8` 的冲突。
设置 `HCU_SLIMQUANT=0` 后由插件注册该名称，目标模型可继续使用 TP2 Gluon。

新版 adapter 在两台节点的 `auto` 模式均选中 LightOp。下表将融合输出与
RCCL、实际 Gemma 后端和 GateUp 量化的分步输出对照。每行使用相应 checkpoint
第一层的 FFN norm 权重和随机输入，在两张卡上执行 eager 和两次更换输入的
Graph replay，每个 rank 比较 35,450,880 个量化码。

| 架构和量化 | 与分步实现相差一级的量化码 / rank | scale 与 residual | 两个 rank 的输出 |
|---|---:|---|---|
| gfx936 INT8 | 19 | 逐位一致 | 逐位一致 |
| gfx938 FP8 | 6 | 逐位一致 | 逐位一致 |
| gfx938 INT8 | 23 | 逐位一致 | 逐位一致 |

gfx936 INT8 和 gfx938 FP8 另各完成 12 个结构化输入用例，量化码、scale 和
residual 都逐位一致。屏蔽 GPU 运行的全量 unittest 共 513 项，35 项跳过，
6 项因导入时需要可见 GPU 报错。相同的 6 项错误可在同环境的原始基线复现。

BW47 的 INT8 服务在物理卡 2、3 上按 NEXTN 3/1/4、GDN SSM replay、
240 个 Mamba slot 和 48 个最大请求运行。关闭与开启融合时，健康检查均返回
200，三次确定性问答分别答出 42、Paris 和 2, 4, 6，每个回答的 token 序列
在两次运行中一致。开启时两个 rank 均为 64 个 FFN 边界完成初始化并记录实际
分派，关闭时没有分派。两台机器的 TP worker 都映射了安装包的 `native_ops`。

nmz26 的 FP8 服务按 EAGLE 3/1/4、`extra_buffer`、E4M3 KV 和
`SGLANG_KV_LAYOUT_HCU_FA=1` 启动。关闭与开启融合时，健康检查均返回 200，
两个确定性问答分别答出 42 和 Tokyo，一次生成的 10 个 token ID 完全相同。
开启时每个 rank 为 64 个 FFN 边界完成初始化，实际请求的 trace 在两个 rank
分别捕获 97 和 95 个 gfx938 融合 kernel 事件。关闭服务使用物理卡 6、7，
开启服务使用物理卡 4、5。这次对照只验证功能与输出。

### 融合扩展到 MLP 输出和最终归一化

两种目标 checkpoint 继续共用 `SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT`。
缺省值开启，设置为 `0` 后各处恢复同一安装环境下的原路径。适用范围见
[配置说明](configuration.md#qwen38-27b-tp2-gluon-通信与量化融合)。

同层 `gate_up_proj` 入口继续完成 attention TP 的待求和结果。跨层入口从
上游的 `UnreducedOutput` 读取上一层 dense MLP 的 TP partial，仅在两个通信组
的成员顺序一致、输入行没有重新分片且没有额外 residual add 时接受。Full attention
直接把逐 token 量化的激活交给 `qkv_proj`。GDN 在同一次 kernel 调用中额外
写出归一化后的 BF16，供 `in_proj_ba` 使用，`in_proj_qkvz` 接收量化结果。
归一化前写回的 BF16 residual 和供 BA 使用的 BF16 激活是两份输出。

末层 dense MLP 在普通 TP 输出布局下将归约交给最终 Gemma RMSNorm。此路径
只产生 BF16 归一化结果和更新后的 residual，LM head 沿用现有输入格式。
每个 rank 的同组通信缓冲用于三种输出模式。模式分别预编译并对齐两张卡的
CTA 驻留上限。整层数学与原路径的对齐使用实际 Gemma fused-add 实现。

两台架构的双卡算子验证均覆盖 `M=1/4/16/65/122/129/256/2049`、三种输出
模式及更换两批输入后的 Graph replay。以真实 checkpoint 的 norm 权重和两组
rank BF16 输入对照 RCCL、Gemma norm 和原逐 token 量化。每种输出模式每 rank
比较 40,581,120 个激活值。gfx936 INT8 与 gfx938 FP8 的量化值分别有 19 和
7 个相差一个相邻码。需要 BF16 激活的模式分别有 191 和 187 个值相差 1 ULP。
所有 scale、更新后的 residual 和跨 rank 输出在这些样本中逐位一致。

两机使用同一份 `0.3.2.dev77` wheel，SHA256 为
`8ec91ce674067926f8f0058fda66a0899fccd56a55168ab008426b9f8a36ecd0`。
SGLang 安装版本为 0.5.22，Qwen 模型和关键 layer boundary 文件与相应 tag
逐字节一致。[SGLang v0.5.22 源码](https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d)

nmz26 在物理卡 4、5 使用同一套 FP8 EAGLE 3/1/4、E4M3 KV 配方做启停对照。
两个确定性问题输出一致，另一条 11-token 输入请求的 32 个输出 token ID
逐项一致。两 rank 的 prefill 都执行 128 次融合，13 张 target VERIFY 图每张
各执行 128 次，13 张 draft 图都没有执行该融合。每张 target VERIFY 图总共有
1,096 个 GPU kernel。

BW47 在物理卡 2、3 使用原 INT8 NEXTN 3/1/4、GDN SSM replay、E5M2 KV
配方和同一组请求做对照。三个确定性问答在开关两侧的输出 token 一致。开放式
11-token 提示的 32 个生成 token 中前 6 个一致，开启融合的 token 序列与仅
融合 GateUp 的上一版逐项一致。两 rank 的 prefill 都执行 128 次融合，12 张
target VERIFY 图每张各执行 128 次，12 张 draft 图均未执行该融合。
每张 target VERIFY 图总共有 968 个 GPU kernel。这些生成请求用于验收功能
和开关。

### MTP 草稿融合与 AITER Gemma 终点实验

对同一白名单 checkpoint 内的一层 dense MTP，复用 FFN 入口和终点归一化的
接口。`o_proj` 后的 attention TP partial 归约后与 residual 相加，对 5120
维进行 Gemma RMSNorm，再为 `gate_up_proj` 产生逐 token INT8/FP8。
`down_proj` 后的 TP partial 与最终 Gemma RMSNorm 合并，给 BF16 LM head
提供归一化后的激活。进入 MTP decoder 之前的 BF16 FC 有两个独立归一化输入，
其 embedding 归约没有这两个边界的 residual 契约。草稿与目标的 IPC 数据槽和
信号独立，草稿每 rank 另用约 160 MiB。支持原有 DECODE、EXTEND 及草稿专用
DRAFT_EXTEND_V2 调度。

`SGLANG_HCU_QWEN38_TP2_AR_NORM_BACKEND=aiter` 为两个模型的终点归一化选择
AITER IPC 的原生 Gemma 接口，传入原始 BF16 权重，由内核在 FP32 中执行
`1 + weight`。Graph 通过预注册缓冲 copy-in。小输入选一阶段，超过 128 KiB
选两阶段，两卡和输入均须满足 AITER 的 fused AR 准入。其余情况由同一终点
入口尝试 Gluon。量化入口使用现有 Gluon。统一关闭开关同时覆盖目标、草稿和
终点后端。[AITER Gemma 接口](https://github.com/HYGON-AI/aiter-das/blob/719082ee3ab9641bd767e114e0554fe6544e914f/aiter/dist/device_communicators/custom_all_reduce.py#L1115-L1183)

双卡算子对照使用实际 MTP 权重，将 AITER 原生 Gemma 与 RCCL、当前
LightOp Gemma 的拆分执行比较，并在 Graph 捕获后更换两次输入。gfx936 的
终点样本每 rank 比较 10,337,280 个 BF16 值，88 个相差 1 ULP。gfx938 的
终点样本每 rank 比较 2,196,480 个值，14 个相差 1 ULP，`M=1/4/16`
的结果逐位一致。两边的 residual 和跨 rank 输出均逐位一致。gfx938 的
AITER 内联 FP8 量化以 FP32 归一化结果计算 scale，模型原路径使用舍入后的
BF16。该实验的 429 行 scale 都出现差异，最大相对误差约 0.605%。

两台节点使用同一份插件 wheel，SHA256 为
`4dbde81b3f6c25c43532d7b0cfbcd71d509c8879f735e4a94f85dea5867e2075`。
AITER 试跑的真实生成 trace 中，每张 DRAFT 图有两轮 MTP。每个 rank 的
每张图均执行两次 Gluon 归约、归一化与量化，以及两次 AITER 一阶段 Gemma
归约与归一化。BW47 捕获 12 张 DRAFT 图，每张 73 个 GPU kernel。nmz26
捕获 13 张，每张 77 个。两机每张 VERIFY 图均执行 127 次 Gluon 和一次
AITER Gemma。nmz26 的 eager DRAFT_EXTEND 在每个 rank 分别观察到 14 次
Gluon 和 14 次 AITER。

gfx936 另用实际 MTP `post_attention_layernorm.weight` 在 `M=1/4/16/122`
核对 Gluon INT8 的 eager 与两次改输入 Graph，共 12 个用例。每 rank 比较
2,196,480 个量化码，其中 2 个与分步实现相差一个相邻码。scale、residual
和跨 rank 输出逐位一致。

在 nmz26 的同一 11-token 输入、32-token 输出 trace 样本中，按终点 GPU
活动时间之和取中位数。target VERIFY 的 AITER 终点在 TP0/TP1 分别为
20.48/20.64 µs，包含 5.92/5.76 µs 的本地 D2D copy-in。上一轮 Gluon
终点为 9.92/9.28 µs。两个样本来自同卡、同模型的不同轮次。当前默认后端为
Gluon，AITER 通过上述选项显式试用。尚未完成锁频重复的吞吐对比。

两台服务以常规启动环境和默认 Gluon 验收。BW47 的 INT8 常规运行与 AITER
试跑生成相同的三个短回答及 32 个开放题 token ID。nmz26 按指定 FP8
31650 配方恢复时，第一次在 `M=122` readiness 预热遇到 HSA VMFault。
一份首错记录的 kernel 参数与 target GDN 双输出路径一致。没有 fault PC，
根因待查。同卡同参数第二次启动完成并通过健康检查及三条生成探针。

### BF16 终点归约与归一化的独立调优

两机以原有 `quantize=False` 配置为基线，对 `[M,5120]` BF16 TP2
AllReduce、residual add 和 Gemma RMSNorm 扫描 `M=1–256`。发现轮使用真实
target norm 权重，复测换用真实 `mtp.norm.weight` 和独立随机输入。固定频率
后在同卡交替执行基线和候选，每个 Graph 内连续执行同一算子，单次耗时为两 rank
GPU 事件时间的较大值除以 Graph 中的调用次数。两边分别保留原始样本和逐 M 汇总。

最终新增下列几何配置，仅用于实际 LightOp FP32 残差和模式下的 BF16 输出。

| 架构与模型格式 | M | 独立复测配置 |
|---|---:|---|
| gfx936 INT8 | 81–128 | `ceil(M/2)` CTA，每 CTA 8 waves |
| gfx936 INT8 | 161–192 | 128 CTA，每 CTA 8 waves |
| gfx938 FP8 | 81–98 | 每行 1 个 CTA，每 CTA 8 waves |

两种架构的 BF16 输出在 `M≤256` 将平方均值的常量除法换成乘倒数，并用
`rsqrt` 求归一化系数。以相同 grid/waves 分别编译两种算法，设备 ISA 从
除法、倒数和平方根序列变为一条 `v_rsq_f32`。独立测试同时覆盖 target 与
MTP 权重。新的配置按实际 kernel 二进制检查两卡的驻留容量，容量不足时尝试
原 launch。量化输出的 dispatch 表经逐整数比较。

冻结版在真实 `try_forward` 入口通过两机各 262 个 M 的 eager 和两次改输入
Graph 校验，覆盖 `1–256` 的每个整数，以及 `257/512/1024/2048/2049/8192`。
residual 和 rank 间结果逐位一致，归一化结果相比分步参考最大相差 1 BF16 ULP。
最终配对性能样本如下，比例取各 M 配对中位数的几何平均。

| 实测设备与频率 | M=1–256 新/旧延迟 | M=1 旧到新（µs） | M=4 旧到新（µs） | 新几何区间的组合收益 |
|---|---:|---:|---:|---|
| BW47 gfx936，核心 1499 MHz、HBM 1800 MHz | 0.97724 | 8.067 → 7.780 | 8.387 → 8.113 | M=81–128 下降 2.77%，M=161–192 下降 6.13% |
| nmz26 gfx938，核心 1200 MHz、HBM 875 MHz | 0.98094 | 9.353 → 9.100 | 9.820 → 9.533 | M=81–98 下降 6.40% |

计时在独立预留的物理双卡上执行，包含通信、归一化和 BF16 写回。gfx938
初次复测在 `M=227` 测到 0.193% 的回退，使用另一份真实 norm 权重与反向行序
重新配对后，新/旧为 0.99968，区间覆盖 1。gfx936 INT8 和 gfx938 FP8 的三种
输出模式分别通过 108 和 117 组回归。旧量化路径的 scale、两 rank 输出和
residual 逐位一致，量化值误差最大为一个相邻码。

### 全范围算子对照与评审范围

发布对照使用与本仓 `dcb6529` 六个算子文件逐字节一致的源码，以各卡两 rank
的较大 GPU 事件耗时计算每个 M 的中位数，再取逐点加速比的几何平均。原路径
为 AITER IPC 或 RCCL AllReduce，接 LightOp Gemma RMSNorm。量化组再执行
LightOp 逐 token 量化。AITER 融合组的输入工作区准入到 `M=6553`，量化组用
同一个 LightOp 接口处理 BF16 norm。原路径和 Gluon 均逐整数覆盖 `M=1–8192`。

| 架构与输出 | 相对 AITER | 相对原路径 |
|---|---:|---:|
| gfx936 BF16 | 1.295× | 1.376× |
| gfx936 INT8 / INT8+BF16 | 1.420× / 1.412× | 1.501× / 1.493× |
| gfx938 BF16 | 1.329× | 1.676× |
| gfx938 INT8 / INT8+BF16 | 1.490× / 1.473× | 1.837× / 1.817× |
| gfx938 FP8 / FP8+BF16 | 1.424× / 1.423× | 1.755× / 1.757× |

两边各抽检 27 个形状和两个 rank。Gluon 的 residual 逐位一致，scale 的最大
相对误差为 0，BF16 norm 最大相差 1 ULP，量化最多相差 1 个相邻码。独立
复测分别覆盖 37 和 90 个形状。gfx938 表中采用重新预留双卡后的复扫。
[逐点数据和复现方法](https://github.com/Zhuwenbopro/hcu_kernel/tree/ecb38c2ad913eb31d776a2023186ef8a230e3564/triton_allreduce_gemma_rmsnorm)

模型接线的真实请求和 trace 来自上文两轮安装包验证。`dcb6529` 的新增 BF16
选路已验证 eager 和变输入 Graph replay，待在完整模型中复测该版本及端到端吞吐。

提交评审时将这一组改动移到 `release/sglang_v0.5.22` 的 `5247451`。Qwen
注册保留 release 现有的 GDN LoRA 路由，启用 LoRA 的 runner 使用原路径。
FP8 激活由 release 现有的 compressed-tensors scheme 交给 `apply_fp8_linear`。
前述模型启动、算子实测及对应版本继续作为原实验记录。

## 2026-12-04 Qwen3.8-27B BF16 接入 TP2 Gluon 融合

在 PR #184 的 `6228bc66` 上将未量化的 `Qwen3.8-27B` 加入单机 TP2
白名单，支持 gfx936 和 gfx938。沿用默认开启的
`SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT` 和实际 Gemma 后端的数值规则。
现有 Gluon 内核完成 AllReduce、residual add 和 Gemma RMSNorm，输出仅包含
归一化 BF16 激活和更新后的 residual。

目标模型覆盖 GateUp、下一层 full attention 的 QKV 或 GDN 输入、LM head 前
的最终归一化。GDN 的两个投影共用普通 BF16 tensor，沿用原生投影调度。
同一 checkpoint 自带的 MTP 草稿模型覆盖 GateUp 和最终归一化。gfx936 复用
`_allreduce_gemma_int8` 与 `_allreduce_gemma_int8_atomic`，gfx938 复用
`_allreduce_gemma_quant_gfx938`，BF16 调用使用只输出归一化结果的特化。

在同一 SGLang 0.5.22、DTK 2610 镜像运行 19 项专项回归，均通过。
Ubuntu 24.04 的全量测试与 `6228bc66` 同为 271 项，失败与错误的测试 ID 完全一致。

服务验收按 Cookbook 的两套 BF16 配方选择 KV dtype，保持融合开关缺省。
Trace 使用单请求 4096 输入、32 输出和 NEXTN 3/1/4，逐 rank 核对 kernel 和原始文件摘要。

| 节点 | 真实生成 | 每次 VERIFY Graph 融合 | 每次 DRAFT Graph 融合 |
|---|---|---:|---:|
| bw47 / gfx936 | 三条确定性请求通过 | 128 | 4 |
| nmz26 / gfx938 | 三条确定性请求通过 | 128 | 4 |

nmz26 两个 rank 均建立 64 个 GateUp、63 个 attention 输入和 1 个末端边界。
bw47 首次在内置预热遇到 HSA VMFault，第二次通过内置预热后在首条文本请求出错。
保留故障记录后，用 `--skip-server-warmup` 和 8→4096 token 的分档文本预热取得
服务验收与 trace。
两机 trace 均观察到每 rank 148 次 eager 融合。本轮验证覆盖 SGLang 的实际
分派、生成和 Graph 重放。前一节保留原有量化模型实验的版本和证据。

## 2026-12-04 gfx936 TP2 Gluon 双卡握手修复

在 PR #184 的 `8a7f238` 上，去掉轮询上限的 Gluon CAS 循环在
`M > 2048` 的 gfx936 路径可稳定复现挂起。BF16 抽测覆盖 `M=2049、3072、4096、8192`，
INT8 量化输出在 `M=2049、8192` 复现，INT8 和 BF16 双输出在 `M=3072` 复现。
两卡已收到匹配轮次的对端信号，本地轮次停在上一轮。DTK 2610 生成的机器码改变了
CAS 结果经 LDS 发布及 CTA 屏障的控制流。

gfx936 由 CTA 的 lane 0 在汇编中等待对应轮次，再由整个 CTA 同步后更新本地轮次。
小 `M` 沿用 IPC 信号写入与 coherent load，大 `M` 保留系统范围的 release 原子交换
和 acquire CAS。两条路径都等待对端完成握手，失联时由服务 watchdog 或进程管理器处理。
gfx938 继续使用带轮询上限的共享实现。现有 GPU 回归的默认行数增加 `2048` 和 `2049`，
覆盖 gfx936 两条路径的切换点。

在 bw47 以正式补丁复验 BF16、只输出 INT8 及同时输出 INT8 和 BF16 的模式。
覆盖 `M=64、2048、2049、3072、4096、8192`，小、大 `M` 的单侧晚到 1 秒用例通过，
大 `M` INT8 各输出与原版逐位一致。真实 checkpoint 权重下，`M=2048、2049、3072`
的三个输出模式通过 eager 和两次变输入 Graph replay。与分步 oracle 比较，
量化码最大相差一个相邻码，BF16 归一化结果最大相差 1 ULP，scale 和 residual 逐位一致。

bw47 的 Qwen3.8-27B BF16 服务通过 Graph capture、内置预热、算术请求及原先挂起的
4096 token 请求。该请求命中 1024 个前缀缓存 token，实际 prefill 为 `M=3072`。
19 条固定生成的输出 token 与原版逐项一致。性能与 gfx936 对端失联的服务恢复时延未测。

## 2026-12-04 GLM PP NextN 与草稿词表并行

对照官方 SGLang v0.5.22 `baa9befa3815` 和原生提交 `c5c988a649`、`c783b42e4a`。PP Prefill 使用宿主的末段单层 NextN 和跨 stage 草稿元数据传递。末段按实际持有的参数加载词嵌入。DeepGEMM 按启动时的 PP 拓扑在本段统计可用显存。HCU 的 LayerSplit 在末段共享目标池的 scratch，并为只拥有草稿层的 CP rank 登记全局 KV 层号。

GLM DSA、DeepSeek V3/V3.2 在 PP 大于 1、同一 checkpoint 和 revision、EAGLE top-1 下支持 eager IFB。目标模型每轮采样一个 token，末段用相同 KV 槽更新草稿缓存。宿主显式打开 `SGLANG_ENABLE_PP_SPEC=1` 时沿用其多 token verify 及原有限制。PP 单层 NextN 在 presharded draft 或显式要求 graph 时会报错。

GLM-5.3 W4A8 Decode、Channel FP8 Decode 和 FP8 IFB DP8 配方默认设置 `SGLANG_HCU_DRAFT_VP_AITER_GATHER=1`。省略 VP 组大小时，插件在符合 EAGLE top-1、DP LM-head 及节点内分组条件的拓扑上优先选择 VP8，其次 VP4。显式组大小优先。初始化时用 Gloo 交换 IPC 信息，组内确认支持后预热 AITER 固定缓冲区。运行时由 AITER 收集隐藏状态、RCCL 汇总候选分数与 token ID。对照两种通信后端时固定 `--speculative-draft-lm-head-vp-size`，把环境变量设为 0 即可使用 RCCL。

本地检查覆盖启动脚本与 YAML 的参数传递、VP 分组选择、末段显存查询组以及 IFB 空闲 rank 的草稿批次。目标 HCU 上的逐 rank 调用、同址换输入的图重放、真实请求性能及端到端精度仍待验证。

## 2026-11-30 至 12-01 MoriDAS EP8 高吞吐 Prefill

DeepSeek-V4 Flash W8A8 INT8 的 Prefill 接入单节点 CP8/EP8 IntraNode，Decode 沿用双节点 EP16 低延迟 DeepGEMM。高吞吐默认使用 DeepGEMM，设置 `MORI_GEMM_BACKEND=fusemoe` 可选择 AITER MOE_C。启动参数、类名和逐层调用入口见 [MoriDAS 插件后端开发导读](moridas-plugin-v1-development.md)。

### 实现与适用范围

- **模式与容量。** `mori_das.py` 在初始化时按拓扑创建 dispatcher。Auto 根据 `get_is_extend_in_batch()` 为 extend 选高吞吐，为 decode 选低延迟；Combine 复用本轮选择。单节点 EP8 使用高吞吐，多节点使用低延迟。固定低延迟和 Auto 均放宽了多节点 EP 大小限制。双节点 EP16 有服务实测，四节点 EP32 的覆盖来自 dispatcher 单元测试。高吞吐容量随 Prefill 预算推导，也可用 `SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK` 覆盖。CP8 interleave 的 16K、32K 满 chunk 分别为 2,048、4,096 token/rank。
- **DeepGEMM。** Dispatch 输出 INT8 激活、FP32 scale、本地专家 ID 和计数。接收侧将 ID 转为 INT64，为 Scatter 按专家对齐到 256 行，随后复用 `deepep_int8.py` 的 contiguous GEMM 和 Gather。`MORI_EP_INTRANODE_EARLY_COUNTS=1` 可让 CPU 在 payload 搬运期间取得计数并确定工作区大小；默认关闭。
- **FuseMoE。** `compressed_moe_marlin.py` 在加载后准备单份执行权重。`mori_fusemoe.py` 按实际接收行数和模型 TopK 选取布局兼容的 MOE_C 配置，将 Dispatch 的原始路由和 `expert_map` 交给 AITER 做 CK sorting 和本地加权归约，再交给 Mori Combine。已移除 Plugin 的 packed 分支。当前核对的 AITER `f9c68a23` 支持在 `swiglu_limit=10` 下融合 GEMM1 后的 SwiGLU 与 INT8 量化；早期探针记录的分开执行对应当时的安装包。

### FakePrefill 性能记录

以下为单节点 CP8/EP8 的历史单轮对照，每组完成 16 条正式请求。表中均为端到端平均 TTFT，包含排队、Prefill 和返回时间。

| 对照目的 | 输入 token/rank | 平均 TTFT |
| --- | ---: | --- |
| 提前发布计数，DeepGEMM 路径 | 2,048 | DeepEP 5,033.78 ms；同一 Mori wheel 默认 4,960.32 ms，提前计数 4,923.85 ms |
| Auto 选择高吞吐，两组均关闭提前计数 | 2,048 | MoriDAS + DeepGEMM 4,966.85 ms，MoriDAS + FuseMoE 5,091.70 ms |
| FuseMoE 接收原始路由，对照旧 packed | 2,048 | 原始路由 5,171.13 ms，旧 packed 5,196.82 ms |
| 同一布局对照，chunk 增至 32,768 | 4,096 | 原始路由 4,914.42 ms，旧 packed 4,957.21 ms |

提前计数组使用 32K 输入、并发 4，关闭 CUDA Graph、Radix Cache 和 DSpark。默认与提前计数的 TTFT 相差 36.47 ms。各行来自不同批次，单算子耗时需另看 profiler。

### 正确性与验证边界

- EP8 DeepGEMM 和 FuseMoE 初始化共用的启动模式默认值为 `MANUAL`。显式设置的 `MORI_EP_LAUNCH_CONFIG_MODE=AUTO` 会保留，由 Mori 在创建通信算子时读取。
- EP8 FuseMoE 在权重准备阶段复用 TopK 的专家重映射判断。EPLB、非平凡初始布局或冗余专家会在权重重排和注册线性 `expert_map` 前触发配置错误。
- EP8 高吞吐 Dispatch 在输出构造成功后记录本批次的 token 数和源路由。DeepGEMM 或 FuseMoE 的 metadata 校验失败时，dispatcher 保留原状态，同一实例可接受下一次 Dispatch。
- EP8 单层 DeepGEMM 对拍覆盖 H4096、I2048、TopK 6 和 2,048 token/rank；Mori 与 DeepEP 输出的最大相对 L2 差异为 0.0049%。FuseMoE 两种布局各有 7 组 GPU 对拍通过，覆盖空输入、负 ID、无本地路由及大接收行数。旧 `InterNodeV1LLChunked` 已从 Plugin 低延迟入口下线。工厂和算子构造共用校验。536 上 `tests/test_mori_das.py` 的 41 项单测通过，覆盖拒绝旧值、默认选中 ChunkedSync，以及 ChunkedSync 与 Native 各自的 GEMM2 输出缓冲区。
- 2026-12-01 的 1P1D 精度测试关闭 DSpark，两组 MoriDAS 共用 EP16 低延迟 Decode。P 用 DeepGEMM 时，GSM8K、HumanEval、MATH-500 分别通过 196/200、142/164、197/200；P 换为 FuseMoE 后分别为 199/200、142/164、194/200。MATH-500 为五个难度各 40 题，输出上限 8,192 token。DeepEP 同题对照见[开发导读](moridas-plugin-v1-development.md)。
- 当前交付覆盖 INT8 的 PD 分离。低延迟 FP8 试验已撤回；EP8/EP16 混合 IFB、TBO/SBO 不在本次支持范围。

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

nmz26 gfx938、DTK 26.10 实测使用 20261205-2238 镜像，加载原始 checkpoint。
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
## 2026-12-07 Qwen3.5-122B-A10B 启动默认值
## 2026-12-07 Qwen3.5-35B 与 122B 启动默认值

BF16、Channel FP8 与 W8A8 INT8 通过现有 HCU 启动配方解析器，在运行时导入
前注入推测解码、融合 TopK、LightOp、causal conv1d 与 AITER 线性注意力的
默认开关。识别 Qwen、Hygon 的已知 ModelScope ID 和具备 Qwen3.5 MoE
配置的本地权重。临时调整由显式环境变量与 HCU_CONFIG 覆盖。

35B BF16 和 Channel FP8 的 AITER MoE、ModelScope 选择沿用 Qwen3.6-35B
的对应配方，W8A8 使用 ModelScope。122B 对三个权重启用 ModelScope，
AITER MoE 默认只用于 BF16。

回归覆盖模型 ID、本地配置、显式覆盖、非目标模型与早期环境注入。
122B 在 TP4 上以全量 HumanEval 做验收。35B 验收范围为启动配置回归。

## 2026-12-05 Qwen4 BF16 DP/EP 的 MoE-C 接入

标准 MoE dispatcher 向 AITER 保留全局 top-k 专家 ID。W16A16
MoE-C 使用本地专家数选型，加载时按 MoE-C 布局打包本地权重，执行时
传入全局专家数及 dispatcher 的专家映射。运行依赖 AITER 分支
`fix/qwen4-w16a16-dpep@0118697` 的 gfx936 EP2 和 EP4 配置。

基于 `86248fa`，在 bw46、DTK 26.10、镜像 `6d002051af81` 上使用
SGLang 0.5.22 和 adapter `566b35` 验证。DP2EP2 和 DP4EP4 通过
服务健康检查和 EAGLE CUDA Graph 捕获。所有 rank 记录到 MoE-C 和
FA prefill 选点。Triton MoE 的 DP2EP2 对照也记录到 FA prefill 选点。
两种 AITER 布局文本 smoke 均为 10/10。AITER 算子对拍 4 项，
插件专项测试 4 项，L0 通过。全量 unittest 的 MiniMax H3 USP
用例仍遇到镜像中的 `current_platform` 导入错误。

## 2026-12-07 Qwen4-35B-A3B BF16 TP2 通信与 HC 归一化融合

- 从 [hcu_kernel 源码快照](https://github.com/Zhuwenbopro/hcu_kernel/tree/9850cbfa65260c86e5dc9b93afa101fa3e6da0b8) 迁入 gfx936、gfx938 在每 rank 1–192 行所选实现及路由。保留内核计算与行选路，使用插件已有的 `tp2_gemma_quant` HIP IPC、占用率查询与 peer 同步原语。
- 在 Target ModelRunner 捕获 Graph 前准备两个 rank 的 IPC。Attention 路径在 ATTN_TP 求和前合并 gated HC 写回，直接把归一化输出交给 FFN mix。FFN 出口在仍欠 TP 求和且无需搬移行布局时合并写回和下一段归一化。下一段先做 PLE、使用 gate partial、已完成规约或缺少归一化消费者时沿用现有路径。
- 缺省只为来自 released `qwen4_moe` 的 40 层、256 专家 Qwen4-35B-A3B BF16 模型选择该路径，要求同机 TP2、DP1、PP1、CP1、EP1，且未启用权重量化、LoRA 或通信量化。只在 Target Decode 和 Verify 的 Graph 录制期间接线，随 Graph 回放；eager 预热、prefill、MTP draft 与 draft extend 沿用现有路径。设置 `SGLANG_HCU_QWEN4_BF16_TP2_AR_HC=0` 保留启用 adapter 后的现有路径。
- 基线为 `release/sglang_v0.5.22` 的 `60a48ea`。新增回归覆盖 BF16 模型准入、默认开关、实际 gated readout 的归一化传递、FFN 出口的状态清理、完成规约和 prefill 回退、两套行选路表。

- 代码与打包验收通过 L0、8 项有实际 SGLang 层边界参与的定向回归及 Linux wheel 内容检查。WSL 全量 335 项与基线失败集合一致，保留环境缺依赖的 16 项错误、换行导致的 3 项失败及 49 项跳过。
- gfx936 两卡在 1500/1800 MHz 下使用实际入包的 kernel，对 M=32、128、192 做 eager 与换输入后 Graph replay 对拍。AITER IPC 加原 HC 写回和 grouped Gemma RMSNorm 为基线，四路 BF16 残差逐位一致，norm 最大差 1 ULP。
- gfx938 两卡在 1350/875 MHz 下完成默认开启的 BS32 与 BS48 生成检查，两个 rank 的 Verify Graph 捕获分别命中 M=128 与 M=192 的 Attention、FFN 路径。首版在 eager 预热复用融合时 BS48 启动发生 VMFault；Graph-only 复测未复现，未将 fault 根因归结为单一因素。

- gfx936 两卡用最终的 Graph-only 实现通过 BS32 生成和 Verify M=128 双边界命中。相同 32 路随机输入和模拟接受长度下，关闭开关正常回退并两次生成逐 token 一致。开启与关闭的比较有 15/32 路逐 token 一致，最早从第 4 个输出 token 开始分叉；这组请求尚未达到整模逐 token 等价。未做整模准确率评估或吞吐回归验收。

### 2026-12-08 gfx936 gate8 的 TP2 回执与 Graph 回放

原版在单向 READY 缺失时，收到 READY 的一侧仍可推进到下一轮。仅对 gfx936 的
`gate8` 增加独立的双槽 ACK。每个 CTA 的 lane 0 看到对端同代 READY 后立即回送
ACK。所有 wave 先计算本地门控，随后统一检查握手结果，成功后才推进代次并消费
对端数据。READY 与 ACK 各最多轮询 1,048,576 次。没有参与当前形状的槽也按代次
交替更新，避免计数器回绕时误用旧回执。两端使用相同版本的 IPC 布局，升级时需
一起重建 TP2 会话及 Graph。其他路由和 gfx938 不变。

在两张空闲 gfx936 上，从仓库根目录运行以下回归。测试将计数器预置到回绕前，
跨 `72 → 72 → 80 → 128 → 72 → 129 → 80` 行回放，核对两卡的 READY、代次、
ACK 和两份 BF16 输出。129 行强制覆盖多行内核，生产选路保持原样。

```bash
PYTHONPATH=. torchrun --standalone --nproc-per-node=2 tests/runtime/qwen4_gate8_graph.py
```

诊断副本中，丢失一个 READY 时两端均在同一轮同一个 CTA 超时。丢失 ACK 时仍有
一端可能进入下一轮，失败后须终止整组并重建。ACK 只确认对端已观察到 READY。
此次未定位原服务停顿的来源，未复测整模准确率或端到端吞吐。

本次 L0、8 项 Qwen4 接线测试和上述双卡回归通过。WSL 全量 335 项与改动前
`5263297` 的失败集合一致（3 项失败、16 项错误、49 项跳过）。gfx936 两卡
1500/1800 MHz 下，M 为 72、80、88、96、104、112、128 时，变输入 Graph
的残差和归一化输出均与改动前的 gate8 逐位一致。每组计时取两卡较慢的 HIP
event，按 16 次回放、每次 79 个调用折算单次耗时。7 档中位数较串行 ACK
降低 5.38%–11.04%。M=72 时单次 14.51 µs，比仅延长轮询的版本增加 2.15%。

## DeepSeek V4.1 CP request window 的 sparse prefill

CP LayerSplit 的 eager sparse prefill 使用本 rank 的 Q 行和全局窗口的 KV 行号。显式索引保留 replay floor 和 padding 长度。

各 rank 复用已聚集的当前 K；持久环和 tag 仍由 owner 提交。只广播历史行覆盖的页；缺少复制条件时广播完整窗口。

全冷请求和可证明不读取历史的尾段直接按本轮行号建窗口。跨 chunk 或部分可见历史保留 tag 校验。对应回归见 tests/runtime/test_dsv41_request_window_cache.py。

真实 PD 的 HCU Mooncake overlap prefill 在 PP1、attention DP1、全 TP 组做 CP 时，利用等待上一个 batch 结果复制的时间推进已有传输的完成检查。scheduler 保留原 CP/TP 共识、错误处理、KV 释放与响应次序；结果已就绪、采样未提交和队列为空时回到原处理流程。

HCU CP LayerSplit 的真实 P 端在 eager extend 激活目标模型窗口后，提前按本地 owner layer 检查历史 tag，异步回传每层结果。在首次消费该层之前确认结果并按原有效行 mask 拷贝；重复读取、commit 后重读、切换 layout、reset 和 graph 路径沿用原校验或重新准备。D 端的入站传输不使用这份快照。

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

## 2026-12-07 MiniMax-M3 分批迁入：01-compat

保留实际调用参数和 HCU IDLE 返回；RMS/Gemma 同时覆盖 CUDA 语义入口；CP1 不进入 CP 分支。保留上游 Qwen norm 融合及已有 TopK padding 实现。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/submission-base-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 30 tests in 8.366s; FAILED (failures=1, errors=1, skipped=1)`。两项为纯上游同环境可复现的 PD capture 测试 group 夹具与 routing fused-gate 失败，原日志保留；未声明全绿。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


### 2026-12-08 首批 fork 分支整理与复验

本轮从上游 `60a48eaa07ad2221935c2444a63c7659bc8873bf` 重新整理 `01-compat`；
保留该基点新增的 Qwen 修改。本批运行时增量与原 `e98cb48be45a7a40defff04e851419e1f0c111d0`
一致；另外补入 routing CPU 测试的显式开关夹具和三个禁用分支断言，不改变运行时。
组合固定 adapter `e22e88fa2bf534e59dd8b48df66710da50e66e29`，
official `baa9befa381511cd4d56f83980951e5a45fffc6d`。

nmz26 既有 Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 环境，实际源码来源检查通过；
metadata 配置与已构建版本逐字节核对一致，仅在任务目录使用其 dist-info，未更换全局安装。
本次结果：

- L0 通过；official plugin loader 实际应用 818/818 个 Hook，跳过 0。
- 四个定向模块原样运行 30 项，29 项通过，1 项 PD capture 夹具错误。
  按本轮非 PD 范围显式排除 `test_pd_capture_layer_disagreement_uses_the_actual_cp_group`
  后，29 项全部通过；首次失败日志保留。
- 完整 unittest 运行 402 项，14 skipped、1 error。错误为
  `test_release_after_return_and_exception`，在 official 多模态平台模块导入
  `current_platform` 时失败。
- 对两个失败在上述干净上游 plugin 基点定向复验，均以相同原因失败：PD 测试用
  未初始化的通信组对象查询 backend；多模态测试在导入阶段失败。此结果只说明
  两项现象不由本批新增，未将其笼统归为上游缺陷，也未修改或静默跳过门禁。

本轮仅保存个人 fork 首批候选，没有创建上游 PR。完整 unittest 和 adapter 全量门禁
仍有失败；没有为此首批分支重跑 MiniMax-M3 整模、性能或精度，不复用后续批次组合的结果。

### 2026-12-09 首批迁入最新 release 基点

本轮基点为 plugin `e0847c1f15b09ddfd68981bb21044ee4a7657c7c`，测试源码提交为
`5770e54f117cb2e0aac8d6f9621577b477f6a16d`。组合 adapter 测试源码为
`9b6d1a72a706d03c07be58709c9cf644aca593d8`，其 release 基点为
`060260abc6b0cdc94615f394207050a753ec70dc`；official 仍固定为
`baa9befa381511cd4d56f83980951e5a45fffc6d`。这些是个人分支的验证坐标，
不代表前置能力已合入上游。

首批运行时代码和定向测试与 12 月 8 日分支逐字节一致。迁入冲突仅涉及
Hook 合同的排序；保留最新上游新增的三个目标，未修改其源码 SHA 或扩大本批能力。
nmz26 既有容器、Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 下，显式绑定
本轮源码和已核对 pyproject 的任务目录 dist-info，未改全局安装：

- L0 通过；实际 official plugin loader 应用 821/821 个 Hook，0 skipped。
- 四个定向模块原样运行 30 项，29 项通过、1 项 PD capture 夹具错误。
  按既定非 PD 范围显式排除该项后，29 项全部通过；原始失败日志保留。
- 完整 unittest 为 404 项，14 skipped、1 error，仍为
  `test_release_after_return_and_exception` 导入 official `current_platform` 失败。
- 两个错误在上述干净最新 plugin 基点同环境定向复现：多模态导入失败与
  未初始化通信组对象查询 backend。没有修改 PD 实现，也没有把排除后的通过
  写成完整门禁通过。

对应命令和日志为本轮 `checks.json`、`plugin-cpu.log`、`plugin-unit.log`、
`plugin-hooks.log`、`plugin-cpu-nonpd.log` 和 `plugin-baseline-failures.log`。
本轮仅准备并保存个人 fork 首批候选；未创建上游 PR，未验证首批整模生成、
精度或性能，adapter 全量检查单独记录，不外推为组合完整验收。

### 2026-12-09 PR #231 同步 release

将 `release/sglang_v0.5.22` 的 `4fecdc99a541e2bbc84835723641c626b89ab22a`
合入首批兼容分支。目标合同完整保留该上游的 889 条 Hook 目标及来源元数据，
移除本批对原有清单的纯排序差异；本批 5 个运行时文件和 4 个定向测试文件
与同步前 `c79f23776545cf2216f4f7e495b2a76712bf3176` 逐字节一致。
指定容器内 L0、6 项离线 Hook 清单回归及相对新上游的差异检查通过。
本次 GPU 被既有服务占用，未复跑完整 unittest、设备 Graph、整模精度或性能；
此前完整门禁中的失败记录保留，本次不作完整组合验收结论。

## 2026-12-08 Qwen4-35B 前向单流开关

面向 `release/sglang_v0.5.22`。Qwen4-35B-A3B 在 HCU 上默认开启前向单流。
服务启动前设置 `SGLANG_HCU_QWEN4_35B_SINGLE_STREAM=0` 可关闭，设为 `1` 或取消设置可恢复默认行为。
配置在插件注册时读取，切换后需重启服务并重新捕获 Graph。关闭时沿用原生流策略。

`hcu_sglang/models/qwen/qwen4_single_stream.py` 同时检查归一化架构、文本配置的
`source_model_type=qwen4_moe` 和 35B 结构。MTP 改写深度前还要验证原始 40 层配置。
Qwen3.8-Flash-Next 也使用 Qwen4Exp 类，因此类名、模型路径或服务别名均不足以放行。
可直接传入发布版模型目录。Plugin 对原始配置执行 `normalize_released_config` 后，
得到与早期兼容目录相同的配置，无需按路径识别模型。
KV 池分配完成后，Hook 仅清除命中实例上的注意力、GDN、MoE 和 KV 辅流引用。
PLE 仍在当前流预取，只有命中的层跳过消费前的跨流等待。未改动社区源码或 Adapter。

模型包装、KV 池或层布局无法识别时保留原策略并告警。
`tests/test_qwen4_single_stream.py` 覆盖开关默认值与显式覆盖、Hook 注册、主模型和 MTP、
同形缺来源、错误结构、未知布局和实例隔离。`tests/runtime/qwen4_ple_prefetch.py`
的两种等待策略都通过。改为默认开启前，Linux 全量单测基线 404 项、改后 409 项，均跳过 14 项，
均有 1 项 MiniMax USP 测试因无法导入 `current_platform` 报错。

在 gfx936 上使用独立进程分别取消设置和显式设为 `0`。加载完整 Plugin、SGLang ModelConfig
及本地 Qwen4-35B-A3B、Qwen3.8-Flash-Next 的真实配置，使用轻量层和 KV 池调用
已注册 Hook 的 `ModelRunner.alloc_memory_pool`。未设置时仅 35B 的主模型和 MTP 命中，
关闭时两个 Hook 均未注册。未加载 Flash-Next 的整模权重。

对照组 B 使用 SGLang 源码补丁实现单流。Plugin 整模验证沿用 B 的 Plugin 运行基线，
仅接入本次涉及的三个运行时文件的单流改动，避免同时引入其他融合优化。
Plugin 组中原先需要打补丁的四个 SGLang 文件均通过原版 SHA256 核对。
单独启用 FULL_PROFILE 后，BS11 两个 rank 各采集 8 轮，每轮 DRAFT、VERIFY、
DRAFT_EXTEND 分别有 230、2619、187 个 kernel。48 次 Graph 回放内部均只有一条流，
按时间顺序逐项核对的 kernel 名称、grid、block 与旧 B 相同。Graph 外仍有索引操作
在另一条流上运行。普通模式的采集存在漏记，未用于判断覆盖率。

压测在关闭 profiler 的独立进程中进行。两卡核心和 HBM 时钟分别为 1500、1800 MHz，
TP2、BF16、FP8 E5M2 KV、EAGLE 3/1/4，模拟接受长度 3。逐档使用相同的随机
token ID，输入 4096、输出 1024，每波清空缓存。该模拟条件下旧 B 重跑相同输入时
生成文本也会变化，结果仅用于性能比较，未验证输出逐 token 一致性。

下表比较同一对卡上的三组单流结果。显式开启组使用兼容目录，默认开启组直接加载
发布版模型和 tokenizer。主进程及两个 TP 进程均未设置单流变量，两个 rank 均记录了
主模型和 MTP 单流启用日志。BS11 各三波取均值，其他档位各一波。TPOT 和输出吞吐使用客户端指标。

| BS | B 吞吐 (tok/s) | 显式开启吞吐 (tok/s) | 默认开启吞吐 (tok/s) | 默认开启 TPOT (ms) |
| --- | --- | --- | --- | --- |
| 10 | 636.32 | 649.10 | 644.86 | 13.69 |
| 11 | 651.13 | 666.17 | 664.15 | 14.61 |
| 12 | 704.92 | 707.52 | 703.52 | 14.95 |
| 14 | 766.79 | 768.69 | 766.83 | 15.89 |

加入未知布局保护前的首次独立捕获，BS11 三波均值为 663.11 tok/s，TPOT 14.63 ms。
完整 trace 来自该版本。加入保护后重启，核对两卡命中层数一致，重新生成并复测上表。
默认开启组的 69 个请求均成功，2040 个满批稳态间隔中最大值为 53.34 ms。
两组 Plugin 吞吐差异均小于 0.7%，样本量不足以把小幅变化归因于 Hook。

## 2026-11-16 接入 DSV4.1-Flash CT W4A8 的 DeepEP EP/DP 路由

- 基线：SGLang `baa9befa`（v0.5.22）、plugin `81315b2`、adapter-das `766879b`。来源对照 `sglang-das` `6122bbbe`（分支 `feat/20260920_deepseek-v4.1`，工作树脏，脏改动不纳入本轮；逐文件 blob 见 W4A8 Decode 迁移分析）。
- 问题：`HCUW4A8Int8DeepEPMoEMethod` 在本仓已存在，但改动前全仓**只有类定义一处引用**，没有任何路由选中它，`DeepEPMoE.run_moe_core` 也不会进入 HIPC core。DeepSeek-V4.1-Flash-Channel-INT4-w4a8 是原生 compressed-tensors `pack-quantized` 检查点，上游 v0.5.22 把 INT4 通道权重 + 动态 per-token INT8 激活解析到 CUTLASS W4AFP8（HIP 无核）；且该检查点的 `config_groups` 使用 regex targets（无 `"Linear"` 键）、专家投影名为 `w1`/`w3`/`w2`（非 `gate_proj`/`up_proj`/`down_proj`），取 unfused 投影 scheme 先抛 ValueError。
- 范围：新增 历史 CT W4A8 路由 `compressed_w4a8_int8_moe.py`，以 AROUND 挂 `CompressedTensorsConfig.get_quant_method`。仅当 HCU + `moe_runner_backend=deep_gemm` + `moe_a2a_backend=deepep` + `pack-quantized`，且三投影共享 scheme 通过宿主 `_is_dynamic_token_w4a8` 加 INT4-channel / INT 激活 / 对称 / 无 actorder 判据时返回 `HCUW4A8Int8DeepEPMoEMethod`；其余一律委托 `original`。V4.1 别名仅在 stock 投影名查找失败且检查点同时满足 `ignore` 含 `engram`、regex target 含 `w[123]` 时启用。
- 官方已有能力一律调用不复制：`_is_dynamic_token_w4a8`、`_add_fused_moe_to_target_scheme_map`、`get_scheme_dict` 在固定官方 `baa9befa` 的 `compressed_tensors.py`（blob `9950075c4bc8`，由 `plans/sglang-das-execution.json` 的 `official_oid` 取出核对）中分别位于第 430 / 256 / 1131 行，其中 `_is_dynamic_token_w4a8` 与 DAS 版逐字节相同。本仓只实现官方没有的 V4.1 检查点识别与投影名别名回退。宿主谓词按 `QuantizationStrategy.<X>.value` 字符串形态比较，而来源内联门控比较裸枚举；本仓对宿主不读的 `type`/`strategy`/`actorder`/`input.symmetric` 按归一名判断，原生枚举形态下宿主谓词返回 False 则不接管、回落宿主解析。
- MegaMoE 与 TP-MoE 的 CT W4A8 不在本轮路由内（MegaMoE 自行解析权重且为 prefill-only），行为与改动前一致。
- `HCUW4A8Int8DeepEPMoEMethod.process_weights_after_loading` 在打包出 HIPC 布局后复用 [configure_hipc](../hcu_sglang/layers/moe/deepep_w4a8.py)，让 `run_moe_core` 的 `_hcu_slimquant_w4a8_hipc` / `_hcu_slimquant_w4a8_contiguous_hipc` 门控生效，并由其在既有 dispatcher 配置之上合并 masked/contiguous 键；mode/groupgemm/quant_type ABI/激活前置条件沿用该函数的既有校验。
- 同时修正 masked core 三处与来源不一致：auto 模式下改读 `w13_weight_low_latency` / `w2_weight_low_latency`（原先固定读 normal 布局权重）；GEMM2 前按 `w4a8_ll_padded_intermediate_size` 补 128 对齐 padding，宽于打包宽度时响亮报错；补齐 scale 形状、`masked_m` dtype/shape、device 一致与 contiguous 断言。contiguous core 按 `w4a8_padded_intermediate_size` 作同样的 padding 处理。
- 本地验证：新增 历史路由离线回归 `test_compressed_w4a8_routing.py` 19 项通过（不依赖 torch/sglang，覆盖 enum 与字符串两形态、W4A8/W4A16/W8A8/非对称/静态激活的拒绝、dsv41 检查点识别与否、别名回退与 stock 优先、投影不一致拒绝、ignored 层返回 None）。[runtime 回归](../tests/runtime/deepep_w4a8.py) 新增 low-latency 权重选择、padding、过宽拒绝与元数据校验四项。L0 门禁 611 Python 文件 + 8 Skill 零错误；Python AST、导览重建与 `--check` 通过。
- **未验证项**：本轮环境无 torch、无 sglang、无 HCU 设备，新增 runtime 回归与现有 `tests/runtime/*` 均**未执行**；未做真实检查点加载、权重 nibble/scale 对拍、两段 GEMM 数值对拍、Graph capture/replay、EP8/DP8 服务启动与生成、精度与性能。deepgemm W4A8 HIPC 内核在 [2026-11-10 两条记录](hcu-sglang-development.md#2026-11-10-接入-slimquant-w4a8-deepep-masked-hipc) 中于 `gfx936` 单卡仍报 `no kernel image is available` / `W4A8 WASP kernel launch failed`，该内核阻塞未因本轮解除。auto 模式下 `contiguous_hipc=0` 与 `masked_hipc=1` 混配时 normal dispatch 仍走 `apply_ep` Marlin 回退，未覆盖。

## 2026-11-18 DSV4.1 Flash EPD 首版实施

本条记录本轮 Encode/Prefill/Decode 分离迁移的实际改动、验证和未验证项；保留前文全部历史记录，追加在文件末尾。主要使用 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)，详细契约与验收边界见 EPD 迁移分析 §9。

### 固定来源与改动范围

- 官方 SGLang `baa9befa381511cd4d56f83980951e5a45fffc6d`（v0.5.22），DAS `b7a1eb6a751637249458ba697206a3c215baa1e9`，adapter-das `bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c`，plugin 基线 `5f285d04de871efae819dbe3cfb0bf2b3a698a21`。逐文件来源、哈希和有意差异见 [EPD 来源清单](../plans/dsv41-epd-source.json)。未修改官方 Python 文件，未运行时导入 DAS；adapter 工作树未修改。
- 在 [模型构造与执行](../hcu_sglang/models/deepseek/current_v4/execution/core.py) 及 [causal LM hooks](../hcu_sglang/models/deepseek/deepseek_v4/hooks/causal_lm.py) 区分 E/P/纯文本角色与权重加载：E 不构造 LM/head，不执行 LM 预热或 DSPARK；P 保留 VL、Engram 和 bias 语义。当前准入 E=TP1、E/P=PP1，非法组合提前拒绝。
- 新增 `hcu_sglang/multimodal/dsv41/{config,encoder,processor,epd}.py`，接入架构名与 processor，复用官方 patchify、完整 start/rows/newline/end span；P 重建 grid/offset，混合 batch 按官方请求索引 split/scatter，保留 scheduler hash IDs。[padding](../hcu_sglang/models/deepseek/current_v4/execution/mm_padding.py) 改用官方 item 的 `set_pad_value`/`pad_value`。
- 新增 [encoder pool](../hcu_sglang/disagg/encoder_pool.py)：lease 绑定 item 的非序列化属性，按流记录事件，最后 chunk 消费后 D2H，事件完成后归还池；覆盖 GC、重建容器、abort、重复释放及分配等待。新增 [错误链路](../hcu_sglang/disagg/encoder_errors.py) 和 [固定版本方法](../hcu_sglang/disagg/encoder_error_methods.py)，贯通 pipeline、DP worker、metadata、HTTP、receiver，并同步 FastAPI route endpoint/dependant。
- 新增 [CP 接缝](../hcu_sglang/multimodal/dsv41/cp.py)：shard 前构造全局 embedding 与模型 IDs，递归 gather hidden，复用已有 logits 收尾；多模态 V4.1 prefill 拒绝 Graph replay。[staging](../hcu_sglang/mem_cache/cp_cache_layer_split/staging.py) 修正越界与未映射页处理。
- 顶层注册及 [Hook 合同](../tests/contracts/hcu_source_alignment_targets.json) 新增 24 个目标（18 个 EPD/错误/receiver 目标、6 个既有模型方法），直接附加 helper 和实例 `prepare_cp_inputs` 单列。未引入固定官方没有的 `encoder_part_routes` 模式，未复制最新 packed ViT/Graph provider，未补齐前述 W4A8 decode 路由缺口。

### 2026-11-18 实际验证

以下是迁移实施时的验证结果，不作为后续文档整理时重新运行的证据。完整日志保存在 ignored `artifacts/dsv41-epd-implementation-20261118/`。

- [EPD CPU 回归](../tests/runtime/dsv41_epd_cpu.py) 19/19 通过：Windows/Python 3.12、Torch `2.15.0+cpu`、msgspec `0.22.0`、FastAPI `0.163.2`；使用固定官方容器、allocator、split/scatter、图像预处理与 HookRegistry，昂贵计算使用边界夹具。18 个 EPD 目标和 causal LM 14 个方法分别 apply 并调用宿主实例，尚不代表完整 entry point 在宿主环境加载通过。
- 修复前反例已复现：原 padding 访问不存在的 `padding_sequence`；原外层容器 GC 后过早复用仍由 item 持有的 slot；原 metadata publish 丢失 `error_code`。当前 CPU 用例覆盖对应修复。
- 运行时包结构、轻量启动与 spawn 回归 6/6 通过。全量 unittest 运行 132 项，5 failures、7 errors、13 skipped；只读导出的原 HEAD 复跑后失败/错误集合相同，涉及系统 Python 缺 torch、Windows 符号链接权限、JIT 审计、POSIX mode 和路径/台账工具，不能宣称全仓测试通过。
- L0 完成 655 个 Python 文件、8 个 Skill 的检查，仅报告前述历史记录中两个缺失文件链接：`compressed_w4a8_int8_moe.py`、`test_compressed_w4a8_routing.py`。保留历史原文，不为消除链接错误删除记录。
- 官方 25 份快照及 DAS 7 个来源文件 SHA-256 核验通过；导览 build/`--check`、`git diff --check` 及当时最终 232 处文档相对链接/锚点检查通过。浏览器访问主机不可用、原生窗口未取得可验收页面，实际截图、搜索/跳转交互与窄屏布局未验证。

### 两仓组合与未验证项

adapter 负责已有 V41→V4 模型别名、host pointer 和平台/算子兼容，plugin 负责模型角色、processor、pool、错误链路及 CP 策略。最低已审阅组合为上述官方、adapter 和 plugin 工作树；完整两仓加载顺序、配置与停用后的有效基线仍需单独验证。首轮设备配方为 E=TP1、P=language-only/CP1/eager、D=普通 decode，adapter 在宿主首次 import 前加载，随后启用 `SGLANG_PLUGINS=hcu`。

未验证完整宿主 import、真实 ViT/权重与 Engram、HCU/RDMA、E→P 字节、多流事件和 D2H、取消/断线/长期 pool、三角色服务和真实生成、精度与性能；CP8、PD hidden、DSPARK、bounded replay、packed ViT Graph 及 W4A8 组合均保持 pending。M1/M2 源码接入记 implemented，设备服务验收 pending；M3 仅完成 CP/staging 边界代码，M4 性能批次 pending。本轮未提交或推送，后续验收不以本条 CPU 结果代替设备证据。

## 2026-11-19 DSV4.1 Flash EPD 两仓启动脚本与使用指南

- 范围：新增 两仓启动指南 和 `examples/deepseek_v41_epd/` 的配置模板、E/P/D/Router 脚本、共享启动逻辑及预检；同步安装、文档导航与 `hcu-plugin-install` Skill。本轮未改运行时实现和 adapter；保留前文全部记录，仅在末尾追加本条，未提交或推送。
- 配方：完整官方 `baa9befa` + adapter + 当前 plugin 工作树；adapter 在首次 import 前加载，plugin 经 `SGLANG_PLUGINS=hcu` 启用，服务使用 `python -m hcu_sglang`。E=TP1/PP1，P/D=CP1/PP1/eager、无投机，P 显式指定 E URL；E→P 可配 ZMQ/Mooncake，P→D 固定 Mooncake；Router 单独运行并登记 P/D 的 HTTP 与 KV bootstrap。当前缺失 CT W4A8 路由时 P/D 预检拒绝启动。
- 实际检查：5 份 Bash 脚本语法、四角色 dry-run、含空格路径/JSON 参数、覆盖继承的 DAS 搜索路径、不同 bootstrap 端口、非法 backend 拒绝、Mooncake HCA 与尾部参数透传通过；shell shim 证明四角色先预检再启动且预检失败阻止服务执行。固定官方 Router 的真实 argparse/配置校验通过，模型脚本参数与固定官方字段逐项匹配；这些不是完整宿主 import 或模型运行。
- 实际门禁：全量 unittest 132 项，5 failures、7 errors、13 skipped，与已保存原 HEAD 基线的失败/错误集合相同；L0 检查 656 个 Python 文件和 8 个 Skill，仅报告前文两个既有缺失文件链接。安装 Skill validator 通过（PyYAML 安装在本轮 ignored 临时目录，不修改系统环境）。新增指南/安装/Skill/示例的 30 处相对链接与锚点检查、文档 fence、导览导航解析、build/`--check` 和差异检查通过。
- 未验证项：当前为 Windows 离线检查，无 HCU/DTK 模型服务，未执行实际预检的设备/宿主导入分支、完整 Hook 加载、真实 ViT/权重、ZMQ/Mooncake/RDMA、E→P embedding、P→D KV、图像生成或精度性能。浏览器访问主机仍报不可用，实际截图、交互与窄屏布局未验；不以链接或解析检查代替。脚本存在不等于部署已通过，CP8/DSPARK/Graph/W4A8 组合仍需独立验收。

本轮本地证据：ignored `artifacts/dsv41-epd-launch-20261119/`，含固定官方来源快照/哈希、dry-run、shell/CLI 检查、L0、unittest 与基线比较、Skill validator 和文档检查；不改写旧验证日志。

## 2026-11-19 EPD 语言角色与 TP8/DP8/EP8 启动条件复核

- 纠正前两条记录的判断：历史文件名 `compressed_w4a8_int8_moe.py` 不存在，不能推出 CT W4A8 路由功能缺失。当前 [compressed_w4a8.py](../hcu_sglang/layers/quantization/compressed_w4a8.py) 已由量化聚合入口注册初始化与 `get_quant_method` Hook，选择 `slimquant_w4a8_marlin.py` 的 `HCUW4A8Int8DeepEPMoEMethod`；当前回归入口为 `tests/runtime/compressed_w4a8.py` 和 `compressed_w4a8_loader.py`。本次只做源码核对，未执行这两份依赖完整宿主的 runtime 回归。
- 修改范围：EPD `preflight.py` 改查实际路由和权重方法模块，修复旧文件名检查对 W4A8 P/D 的误拦；启动指南 §3.1 补 attention DP8 / EP8 的 Decode 候选参数、HIPC 依赖和语言角色说明，同步迁移分析、安装、阅读指南、示例与安装 Skill。本轮未改 adapter 或模型/量化运行时代码，未提交或推送。
- 角色结论：P 用 `--language-only --disaggregation-mode prefill` 接收 E embedding，D 用 `--disaggregation-mode decode` 且构造模型时关闭视觉塔。两端均不加载 ViT；P 仍保留多模态 span/VL/Engram 处理，不能用 `--language-model-only` 替换。模板默认只有 TP8，TP8/attention-DP8/EP8 与 W4A8 EPD 的组合仍为待设备验收。
- 实际检查：修复前复现路由与权重方法均存在、预检条件仍为 false；修复后模块存在/缺失、encoder/其他量化旁路、5 份 Bash 语法与四角色 dry-run 共 13 项检查通过。117 处相对链接/锚点、文档 fence、安装 Skill validator 通过；导览重建、`--check` 与差异检查通过。
- 实际门禁：L0 检查 656 个 Python 文件与 8 个 Skill，仅报告历史原文中的两个失效链接；全量 unittest 132 项，5 failures、7 errors、13 skipped，失败/错误测试名称与上轮保存日志一致。保留前文所有字节，只在 EOF 追加本条；不为消除门禁错误改写他人历史记录。
- 未验证项：Windows 本机无 HCU 服务，未执行完整宿主加载、真实权重/内核、DeepEP INT8 ABI、Mooncake KV、EPD 图像生成与 TP8/DP8/EP8 精度性能；实际 `preflight.main` 未运行。浏览器访问主机报不可用，导览截图、交互与窄屏验收未完成。证据保存在 ignored `artifacts/dsv41-epd-readiness-20261119/`，本次检查不外推成设备服务已通过。

## 2026-11-19 EPD 启动脚本对齐 5f285d04 原配方

- 输入与范围：按用户指定提交 `5f285d04de871efae819dbe3cfb0bf2b3a698a21` 的 `examples/deepseek_v41_w4a8/{prefill,decode,env,router}.sh` 调整 EPD 示例；保留原目录不变。本次修改 EPD 角色脚本、公共 env/common、配置模板与使用指南，同步导航及安装 Skill，未修改 adapter 或模型运行时代码，未提交或推送。
- 默认配方：P 恢复 TP8/CP8/EP8、interleave、cache layer split、bounded replay、MegaMoE/normal、显存 0.85、并发 32 与 32768 prefill budget；D 恢复 TP8/DP8/EP8、DeepEP/DeepGEMM low_latency、single batch overlap、显存 0.86、并发/Graph max batch 64。两端 DSPARK block size 5、LightOp/Engram/HIPC/BLAS/SHCA 环境开关保留原值，不再默认使用此前的 CP1/eager/无投机模板。
- EPD 增量：新增 E=TP1/PP1 的显式 encoder-only 启动参数；P 添加 language-only、E URL/backend/bootstrap，D 保持原模型参数。复用原 `sglang serve` 与“端口 模型路径”位置参数、日志 tee；Router 恢复 API 30003、metrics 29003、timeout 120000、P/D HTTP 均 30000、KV bootstrap 8998。env 增加完整官方源码路径，公共配置保留 provider/Mooncake SDK/tuning/EPLB 输入，支持环境变量或 ignored .env、dry-run 和启动前预检。
- 实际验证：参考提交全部 P/D 模型参数逐 token 保持原顺序；环境 export 逐项一致（P no_proxy 仅增加 E 地址）。6 份 Bash 语法、四角色 dry-run、位置参数/含空格路径/JSON 尾部透传、无 .env 的 export 配置、非法 encoder backend 拒绝共 13 项检查通过；12 个 shell shim 用例覆盖四角色预检成功/失败、服务退出码传播。shim 仅在 ignored 副本中移除 LD_PRELOAD，未运行宿主 Python 或真实服务。原 W4A8 四脚本与指定提交内容一致；来源/目标 SHA256 保存在本轮证据。
- 文档与门禁：186 处相对链接/锚点、文档 fence、安装 Skill validator、导览 build/--check 与差异检查通过。全量 unittest 132 项，5 failures、7 errors、13 skipped，失败/错误测试名称与已保存基线运行一致；L0 检查 656 个 Python 文件与 8 个 Skill，仍仅报告历史原文中的两个失效链接。开发记录仅 EOF 追加，前文全部字节保留。
- 未验证项：新增 EPD + CP8/MegaMoE/DSPARK/W4A8 组合、真实权重、HCU kernel/provider、完整 Hook 加载、E embedding、KV/hidden 传输、图像生成与精度性能均未实测；原普通 PD 历史结果不外推为本次 EPD 验收。浏览器访问主机不可用，导览截图、交互与窄屏验收受阻。证据为 ignored `artifacts/dsv41-epd-script-alignment-20261119/`，不改写旧日志。

## 2026-11-19 EPD 直接 source 配置与路径查找

- 范围：按用户要求修改 [env.sh](../examples/deepseek_v41_epd/env.sh)，可在项目根目录直接 source；common 先加载默认配置，E/P/D 启动时才应用各自运行环境。用户指定 E/Router、P、D 分别为 `10.6.14.7`、`10.6.14.6`、`10.6.14.4`，Router 默认绑定 E 地址；已有显式变量优先。保留此前全部记录，本条仅 EOF 追加；未修改 adapter、模型实现或原 W4A8 四脚本，未提交或推送。
- 配置边界：source 不再要求预设 EPD_DRY_RUN/EPD_DEVICES，不修改当前 shell 选项、GPU 可见性、PYTHONPATH 或动态库变量；plugin 根据脚本定位，adapter 默认同级。模型、SDK、tuning、专家路径未知时不填写虚构位置，角色启动缺输入会明确报错；模型路径删除未经确认的默认值，可通过位置参数提供。已安装 provider 无需额外 PYTHONPATH，私有 provider site 仍需显式配置。旧 .env/EPD_CONFIG 的覆盖顺序在指南说明。
- 新增 [find_paths.py](../examples/deepseek_v41_epd/find_paths.py) 与 epd_find_paths 函数：通过 `python -S` 只读安装 metadata、完整官方 checkout 和限定目录深度的候选文件，不执行 sitecustomize、.pth 或推理包导入；官方 editable direct_url 对应完整 checkout 时可自动定位，其余结果只打印候选，不自动选择权重、SDK、tuning 或专家配置。查找不是 SHA、ABI、权重或服务验收。
- 本次实际验证：13 组离线检查通过，覆盖六份 Bash 语法、原脚本 source 失败反例、重复 source 和 shell/设备/库环境保持、显式覆盖、三节点四角色 dry-run、含空格路径、无额外 provider site、TP1/CP8/DP8/EP8 参数与 Router 地址、非法 backend/缺路径/缺模型阻断、限定扫描与不合规候选拒绝、editable metadata 定位、实际 `python -S` 子进程不执行 PYTHONPATH 上的 sitecustomize，以及原 W4A8 四脚本与指定提交一致。证据保存在 ignored `artifacts/dsv41-epd-source-env-20261119/`，不改写此前原始日志。
- 仓库检查：unittest 132 项，5 failures、7 errors、13 skipped，失败/错误测试名与此前脚本对齐轮保存结果相同；L0 检查 657 个 Python 文件、8 个 Skill，仍只有历史原文两个缺失文件链接。23 处相对链接/锚点与文档 fence、安装 Skill validator、差异检查通过；开发记录原字节前缀核验通过。导览随本次文档重建并检查快照。
- 未验证：当前为 Windows 离线环境，三台容器的路径查找、完整宿主/Hook 加载、provider ABI、真实模型/HCU、SHCA/RDMA 和 EPD 请求未执行。浏览器 inventory 再次返回 browser access host unavailable，实际导览截图、交互与窄屏验收受阻；不以解析检查替代设备或视觉验收。

## 2026-11-19 EPD 补入用户提供的 tuning 与专家文件目录

- 输入与范围：用户确认 tuning 目录与两份专家文件位于其工作目录，本次仅在 [env.sh](../examples/deepseek_v41_epd/env.sh) 补入 BLAS_TUNING_ROOT、PREFILL_EXPERT_LOCATION、DECODE_EXPERT_LOCATION 的默认值；专家文件名沿用来源脚本的 prefill_static_load.pt 与 decode_static_load.pt，既有显式变量仍优先。未改 adapter、模型实现或原 W4A8 配方，未提交或推送；开发记录仅在 EOF 追加并核验原字节前缀。
- 实际验证：六份 Bash 语法、直接 source 默认值、显式路径覆盖、四角色 dry-run、P/D 四项 tuning 环境与专家 CLI 参数检查通过。L0 检查 657 个 Python 文件与 8 个 Skill，仍仅报告前文两个既有失效链接。本次仅修改配置默认值，未重复全量 unittest；此前执行结果见上一条，不能计作本次验证。导览随本条记录重建并核对快照，差异检查通过。
- 未验证项：Windows 本机无法访问三台容器的实际文件，未核验 tuning 内部四项布局、专家文件名与内容、模型与 SDK 路径或 HCU/EPD 服务。实际导览截图、交互与窄屏未复验，上一轮浏览器访问主机不可用的限制仍保留。本轮证据位于 ignored artifacts/dsv41-epd-user-paths-20261119/，不改写既有日志。

## 2026-11-19 EPD 配置用户选定的 W4A8 模型目录

- 输入与范围：按用户提供的路径查找结果，在 [env.sh](../examples/deepseek_v41_epd/env.sh) 将 MODEL_PATH 默认值设为其选定的完整多模态 W4A8 模型目录；E/P/D 共用该默认值，既有显式环境变量和模型位置参数仍可覆盖。同步 两仓启动指南 的默认值说明，保留官方完整 checkout 与 Mooncake SDK 尚未定位的事实。未改 adapter、模型实现、其他配置默认值或原 W4A8 配方，未提交或推送。
- 实际验证：六份 Bash 语法、source 默认模型与显式覆盖、四角色 dry-run、E/P/D 默认模型 CLI 参数及模型位置参数覆盖检查通过。L0 检查 657 个 Python 文件与 8 个 Skill，仍仅报告历史原文中的两个失效链接。本次仅修改模型目录配置及说明，未重复全量 unittest；文档链接/锚点与 fence、开发记录原字节前缀、导览 build/--check 和差异检查单独核验。
- 未验证项：Windows 本机未访问服务器模型内容、补齐官方源码或 SDK 路径、启动 HCU 服务或执行图像请求。实际导览截图、交互与窄屏未复验，保留此前浏览器访问主机不可用的限制；不把 dry-run 或用户提供的候选目录记为设备验收。本轮证据位于 ignored artifacts/dsv41-epd-model-path-20261119/；本条仅 EOF 追加，不改写既有记录与日志。

## 2026-11-19 EPD 支持系统安装的 Mooncake 与 RDMA 库

- 输入与范围：用户提供 Mooncake engine.so 成功导入、ldd 无缺失、libibverbs 解析到系统库及真实 SHCA provider 位于系统目录的日志。此前路径查找只匹配私有 SDK 布局，不能据此判断系统未安装依赖。本轮按安装 Skill 修改 [env.sh](../examples/deepseek_v41_epd/env.sh)、[预检](../examples/deepseek_v41_epd/preflight.py)、路径查找提示和配置模板，同步指南、示例说明与 Skill；未改 adapter、模型实现、官方源码要求、原 W4A8 四脚本或 P/D 模型参数，未提交或推送。
- 行为：MOONCAKE_ROOT 空值使用当前 Python 中的 Mooncake 和现有动态库环境；设置时保留原私有 SDK preload/library/include，并加入其 Python site，预检核对实际扩展归属。私有库的文件检查改为非空，拒绝此前离线 fixture 的零字节占位文件。预检导入 TransferEngine、记录扩展路径和 distribution 版本，不隐藏导入异常，也不声称完成 SHCA 设备初始化或 ABI 验证。
- 本轮实际验证：七组离线检查通过，覆盖修复前空 root 失败反例、系统模式保留未设置/已有动态库环境、两模式四角色 dry-run、含空格私有路径与 Python site、私有零字节库拒绝及完整 fixture 布局、预检符号/归属/缺包异常边界、原 W4A8 四脚本与指定提交一致。fixture 与 fake 模块仅用于离线边界检查，不计作原生扩展或设备运行。
- 仓库检查：全量 unittest 132 项，5 failures、7 errors、13 skipped，失败/错误测试名称与此前保存日志一致；L0 检查 657 个 Python 文件和 8 个 Skill，仍只有历史原文两个失效链接。安装 Skill 元信息校验通过；文档链接/锚点、fence、开发记录原字节前缀、导览 build/--check 与差异检查单独核验。证据保存在 ignored artifacts/dsv41-epd-system-mooncake-20261119/；本条仅 EOF 追加，不改写原记录与旧日志。
- 未验证项：用户日志仅证明所示容器的扩展导入与文件解析，不证明 E/P/D 三端环境一致、系统 SHCA ABI 匹配或 RDMA/EPD 传输可用。Windows 本机无 HCU，未运行真实预检 main、官方/adapter/plugin 完整加载或模型服务；官方完整 checkout 路径仍未补齐。浏览器 inventory 本轮仍返回 browser access host unavailable，实际导览截图、交互与窄屏验收受阻；不以解析或 dry-run 代替。

## 2026-11-19 EPD 复用当前环境安装的 SGLang

- 输入与范围：用户要求去掉 EPD 的 OFFICIAL_ROOT，沿用提交 `5f285d04de871efae819dbe3cfb0bf2b3a698a21` 使用已安装 SGLang 的方式。核对原 W4A8 四脚本不含该变量；本轮修改 [env.sh](../examples/deepseek_v41_epd/env.sh)、[预检](../examples/deepseek_v41_epd/preflight.py)、[路径查找](../examples/deepseek_v41_epd/find_paths.py) 与配置模板，同步示例说明、部署指南和安装 Skill。未改 adapter、模型实现、E/P/D 模型参数或原 W4A8 四脚本，未提交或推送。
- 行为：删除官方 checkout 变量、自动定位及 PYTHONPATH 注入，不再要求官方 Git SHA 或源码树状态；SGLang 由当前 Python 环境解析，预检记录 distribution 版本和实际模块路径，保留 adapter/plugin 来源、启动、模型、设备与 Mooncake 检查。路径查找保留已安装包 metadata 和其他依赖候选，不再扫描官方源码目录或生成其 export。
- 本轮实际验证：九组离线检查通过，覆盖修改前缺变量失败反例、source 不调用 Python 且保留 shell/设备/库环境、未设置/空值/遗留变量三种状态下四角色 dry-run、系统与私有 Mooncake/provider 搜索路径、非 dry-run 路径检查无需官方源码、三个模型角色的离线预检版本/来源与两仓 Git 查询、metadata-only 路径查找、原 W4A8 四脚本与指定提交一致、当前 EPD 示例无该变量引用。fake 模块仅用于预检控制流，不计作真实依赖或设备验证。
- 仓库检查：全量 unittest 132 项，5 failures、7 errors、13 skipped，失败/错误测试名称与上一轮日志一致；L0 检查 657 个 Python 文件和 8 个 Skill，仍仅报告历史原文中的两个失效链接。安装 Skill 元信息校验通过；文档链接/锚点、fence、开发记录原字节前缀、导览 build/--check 与差异检查单独核验。本轮证据保存在 ignored artifacts/dsv41-epd-installed-sglang-20261119/；本条仅 EOF 追加，保留原记录与旧日志。
- 未验证项：Windows 本机无 HCU，实际容器中的 SGLang/adapter/plugin 完整加载、provider ABI、模型服务、SHCA/RDMA 与 EPD 请求未执行。当前已安装 SGLang 的真实版本与兼容性仍需在三端运行时核对。实际导览截图、交互与窄屏本轮未复验，保留上一轮 browser access host unavailable 的限制，不以解析检查代替视觉验收。

## 2026-11-19 EPD P 允许显式选择 DeepGEMM runtime

- 输入与范围：用户提供当前 Python 3.12 中 deepgemm 与 deepgemm.mega 的真实路径，并确认 pack_w4a8_moe_hipc_weight、get_symm_buffer_for_mega_moe、mega_moe_preprocess、fp8_mega_moe、tile256_gate_up 五个接口可调用；此前 standalone megamoe 缺包导致 P 在参数检查阶段退出。本轮仅调整 [EPD P 脚本](../examples/deepseek_v41_epd/prefill.sh) 保留调用方显式 runtime 选择，并打印实际值；同步配置模板、示例说明、部署指南 §3.2 和安装 Skill。默认仍为原提交的 megamoe，不自动选择其他 provider；未改 adapter、plugin 模型数学或原 W4A8 四脚本，未提交或推送。
- 行为与启动：显式设置 SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm 使用 plugin 已有的 DeepGEMM W4A8 路径，框架参数 --moe-a2a-backend megamoe 保持不变。P 原脚本已关闭 prefill Graph，文档命令再传 --cuda-graph-backend-decode disabled，满足当前 W4A8 loader 的两阶段 Graph 禁用条件；D 不受此命令影响。接口存在不证明 mode/quant_mode 的原生 ABI、模型布局或生成正确，DeepGEMM 路径的 H=5120、I=2304、本地专家不超过 64 和离线 EPLB 约束保留。
- 本轮实际验证：六组脚本检查通过，覆盖六份 Bash 语法、两种显式 runtime 的保留/export、两阶段 P Graph 与原 TP8/CP8/EP8/DSPARK 参数、空值/未设置回到 megamoe、修改前脚本覆盖选择的反例、默认服务 argv 不变、E/D/Router dry-run、原 W4A8 四脚本与 5f285d04 逐字一致。已有 provider 准入回归本轮重跑通过；CPU Torch 配合显式原生/collective 替身的八项路由、空 rank、权重/scale 布局及非法形状检查通过，不计作真实 HCU 数值或 ABI 证据。
- 仓库检查：全量 unittest 132 项，5 failures、7 errors、13 skipped，失败/错误名称与上一轮保存日志相同；L0 检查 657 个 Python 文件、8 个 Skill，仍仅历史记录中的两个失效链接。安装 Skill validator、24 处文档链接/锚点与 fence、开发记录原字节前缀、导览 build/--check 和差异检查单独核验。证据位于 ignored artifacts/dsv41-epd-deepgemm-runtime-20261119/；本条仅 EOF 追加，保留全部已有记录和原始日志。
- 未验证项：Windows 本机无 HCU，未操作远端容器，未运行真实 DeepGEMM kernel/ABI、完整三仓加载、模型请求、CP8/DSPARK、SHCA/RDMA 或 EPD 传输；用户接口输出不作上述通过结论。实际导览截图、交互与窄屏本轮未复验，保留此前 browser access host unavailable 的限制；不以结构检查代替视觉验收。

## 2026-11-22 EPD 迁移本地提交前核验

- 提交范围：将当前 proj/deepseek4.1 分支自 5f285d04 起积累的 EPD 运行时、角色启动脚本、来源与 Hook 合同、CPU 回归和文档整理为一次本地提交。E 运行视觉塔，P/D 使用 language-only；包括完整图像 span、embedding pool lease、错误状态传播、CP/staging 索引边界及多模态 prefill Graph 准入。启动脚本复用已安装 SGLang，支持系统 Mooncake 与显式 DeepGEMM runtime，原 W4A8 四脚本保持不变。
- 仓库边界：本次仅提交 sglang-plugin-das。adapter-das 的 FlashInfer top-p/top-k renorm 导出修复仍为另一仓的独立工作树改动，不包含在本提交中；用户日志显示 D 端仍加载 site-packages 中的旧 hcu_adapter，需同步并重新安装后重启验证。此结论不表示远端修复已经生效。
- 本次实际验证：Windows/Python 3.12.10 下，用既有隔离 CPU 测试环境和固定官方文件快照执行 tests/runtime/dsv41_epd_cpu.py，19 项通过。系统 Python 执行全量 unittest，132 项中 5 failures、7 errors、13 skipped，失败/错误集合与此前保留的原 HEAD 对照一致。L0 检查 657 个 Python 文件、8 个 Skill，仅报告历史原文两处既有缺失文件链接，不改写历史记录来消除报告。日志为 ignored artifacts/local-commit-epd-cpu.log 和 artifacts/local-commit-unittest.log；这两类检查不能宣称全仓门禁通过。
- 本次辅助检查：六份 EPD Bash 脚本语法通过，原 W4A8 四脚本与 HEAD 一致；两个修改的 Skill 使用系统 Python 的 quick_validate.py 校验通过。开发记录追加前的原字节前缀保持不变；导览已重建并通过快照检查。
- 未验证与风险：真实 HCU 数值、Graph、完整两仓加载、SHCA/RDMA、EPD 原请求和性能未在本机执行；保留远端日志中独立的 P 端 hipBLASLt OOM 与 D 端 Missing 导出问题，不能记作 EPD 服务验收完成。本次浏览器 inventory 报 Computer Use native pipe is unavailable（os error 2），实际截图、交互与窄屏验收受阻。开发记录仅在 EOF 追加，已有记录保留；提交只落本地，不推送远程。

## 2026-11-22 DSV4.1 Flash W4A8 decode 两仓迁移

- 需求与来源：将 DAS 已提交的 `ee0cfdbdd553f036c89a3492deddb831493e002e` 中 W4A8 decode 增量迁入 plugin 与 adapter。plugin 起点 `8770e00`，adapter 起点 `bcec3e046cb5835410d0c8ab5503acbfdf0a3e9c`；官方参照 `baa9befa381511cd4d56f83980951e5a45fffc6d`。来源只读 Git blobs，不消费脏 README 或未跟踪 ZIP，不 reset/clean 来源。22 份来源 blob、25 个目标文件哈希与边界见 [本轮清单](../plans/dsv41-w4a8-decode-source.json)。
- plugin 范围：W4A8 LL/normal 权重与 GEMM2 padding、正式 clamp EP API、INT8 WoA/Markov/head packed service、QNorm 与逆 RoPE→WoA→WoB 预量化载体、主/draft 接线、mHC sinkhorn/norm/量化、BF16 FlashMLA compact gather/dedup、可选 BF16 MegaGate/static remap、Engram gate 与 indexer prep/query pack。模型专用 mHC 状态留在 plugin，通用 INT8 native ABI 由 adapter 独立提供；TP-MoE Triton INT4、prefill MegaMoE unpack 和 CP inplace-cycle 不在本轮范围内。
- 真实消费者修正：固定官方 CT LinearMethod 不接受 input_quant_args，新增窄 AROUND Hook 补齐，不传扩展参数时保留有效 original 链。QNorm/mHC caller 显式接纳真实 HCU，不依赖 adapter 对外的 HIP facade；packed 量化按 Torch 的实际 HIP 选择 libdevice。修正 cold capture 的 indexer 能力探测缓存；WoA fused 输出限 BF16，检查 pitched INT8 pair。新增两个 Hook 与三个 TopK helper 同步当前目标合同。
- adapter 范围与版本：本地提交 `58c986d` 提供七个 `torch.ops.sgl_kernel.dsv41_int8_*` 接口、AOT 构建接入、随包 .cu 与离线 JIT loader。完整 ABI 复用、部分 ABI/cold capture 明确拒绝；没有新增 adapter 环境键或改官方 Python。原有四项 sampling/shadow-matrix 工作树修改原样保留且未混入此提交。新 plugin 必须搭配该 ABI，关闭 packed service 仍依赖 unpacked native 算子。
- CPU 实际检查：Windows/Python 3.12.10；既有 CPU 测试解释器执行 tests/runtime/dsv41_decode_cpu.py，14 项通过；固定官方局部快照执行 tests/runtime/dsv41_epd_cpu.py，19 项通过。adapter tests/kernels/test_dsv41_int8_native.py 四项 ABI 通过，HIP 数值/Graph 一项因无设备跳过。CPU 使用实际函数与模拟框架/provider 边界，不表示完整两仓加载。系统 Python 全量 unittest 132 项，5 failures、7 errors、13 skipped，与保存基线的失败/错误集合一致。
- 结构与产物检查：plugin L0 检查 661 个 Python 文件、8 个 Skill，仅有历史原文两处既有缺失文件链接；adapter L0 为 45 项既有 shell CRLF 失败、497 warnings，不能记全绿。453 个 plugin Python AST 和新增 adapter Python 文件解析通过；两份 decode 脚本 Bash 语法与 LF 检查通过；两份修改的 Skill 使用 Python UTF-8 模式完成元信息校验。adapter 普通 wheel 内容探针构建成功，loader 与 .cu 随包且字节一致；该包包含原有 dirty sampling，仅作包内容检查，不是发布包。系统 Python 首次构建因缺 setuptools.build_meta 失败，随后改用已有 CPU 工具解释器成功，没有安装或升级用户依赖。
- 文档与配置：更新 专项记录 §7、来源清单、导航、Skill、看板和交付记录；adapter 新增 docs/dsv41-int8-projection.md。保留 EPD 配方，两个 decode 脚本已有 SERVICE_OPT/FUSED_MHC_BOUNDARY/ENGRAM_GATE 默认 1 改为允许外部设 0，不引入 OFFICIAL_ROOT。导览已重建并完成快照检查。开发记录仅 EOF 追加，原始字节前缀保留。
- 未验证与风险：本机无 HCU/RDMA 和完整官方安装；HIP native 编译/数值、vendor ABI/算法编号、变输入 Graph、多流、TP8/DP8/EP8、DSPARK、EPD language-only 请求、精度与预热 A/B 均 pending。不得继承历史模型运行证据；旧 FlashMLA/DeepGEMM kernel-image 问题未据此解除。Computer Use 的浏览器访问 host 不可用，native Chrome 选择又因无法核验当前 URL 许可被停止，已停止 UI 操作；实际截图、交互、窄屏检查未完成。证据在 ignored artifacts/dsv41-w4a8-decode-20261122/；本轮只做本地提交，不推送。

## 2026-11-22 W4A8 decode BF16 gather 与 Torch FlashMLA 消费修复

- 输入与根因：用户新日志 SHA-256 为 `10c72e6717cbe61f63f84406a449f3a5c964ef9009a9bfcb754b42c035ace9e2`；plugin 基线 `f914592`。EPD D 在 Graph 初始化预热时走新 BF16 gather，而已有 `SGLANG_HACK_FLASHMLA_BACKEND=torch` 消费端仍强制按 FP8 packed 解包，将 `[96,128,1,512]` BF16 视为 `[96,128,1,1024]` 字节后断言失败。该错误已进入模型，与先前端口参数错误分开处理。
- 修改范围：仅 plugin 的 `hcu_sglang/layers/attention/debug_flash_mla_adapter.py` 增加 BF16 paged cache 分支，严格检查三维/四维单 KV-head 与 512 维布局，按原索引读取 NoPE/RoPE；FP8 packed 分支保持原实现。主/extra cache 可独立选择布局，保留 masking、sink 与 NaN 传播。启动脚本、环境默认值、BF16 gather 优化和 adapter 均未修改；adapter 原四项 sampling 工作树改动原样保留。不修改官方 SGLang。
- 反例与 CPU 验证：先执行真实 decode caller→Hook→Torch consumer 回归，修复前在 decode/verify/draft 三个子例复现与用户日志相同的 1024 字节 shape 断言；修复后 `tests/runtime/dsv41_decode_cpu.py -v` 共 18 项通过。新增 4 项覆盖 BF16/FP8/混合 cache、两种 FP8 dtype、448/512 维 value、独立 FP64 参考、跨页/跨 tile、masked/live NaN、sink 和非法 BF16 布局。CPU 执行真实 attention 实现，昂贵框架及 gather provider 使用夹具，不宣称完整两仓加载。固定官方局部快照上的 `tests/runtime/dsv41_epd_cpu.py -v` 共 19 项通过。
- GPU 回归与边界：`tests/runtime/flashmla_masked_kv_gpu.py` 增加 BF16 paged 模式，并在该测试中明确选择 Torch backend，保留真实公开 Hook、变 cache 内容的 Graph replay 检查。本机无 HCU，GPU 回归未执行；原 TP8/DP8/EP8、DSPARK、EPD 请求和性能均待容器复验。本项修复 Torch 消费兼容，不表示 vendor FlashMLA 加速、kernel-image 或 native ABI 已验收。
- 检查与证据：系统 Python 3.12.10 执行 L0，661 个 Python 文件、8 个 Skill，仅报告开发记录中两处既有缺失文件链接，门禁仍非全绿。Windows `python3` 命中 Microsoft Store 别名、退出 9009，随后使用实际 `python` 完成检查；没有安装或升级依赖。本次不重复运行全量工具 unittest。专项文档补充 §7.4，导览重建并核对快照；开发记录仅在 EOF 追加并核对原字节前缀。原失败、修复后、EPD 和 L0 日志保存于 ignored `artifacts/dsv41-bf16-flashmla-fix-20261122/`。本次 Computer Use inventory 仍报 `The browser access host is unavailable`，实际导览截图、交互与窄屏检查受阻，未以 DOM 检查替代。本次未提交或推送。

## 2026-11-22 EPD D Engram 图像历史参数修复

- 输入与观察：用户提供 D 日志 `running_dpsk-v41_EPD_D_DP8EP8_f14r1n04.log`，SHA-256 为 `8abec83b8b0e405de452bec6d8d507f2250bab7d093194c61ce12c163152f247`。14:37:34 完成全部 8 个 DP rank 预热并 ready，未再出现上一条 BF16 shape 断言；14:51:04 的最后一次 health 后出现非法地址访问，队列 read index 对应 `_engram_hash_kernel`。ready、health 和 Graph 捕获不计作图像生成验收。未修改用户原日志。
- 代码缺陷与边界：当前 D 未设 language_only，构造时自动将 vision_n_layers 置 0，随后 supports_mm 返回 false，导致 EngramHasher.from_config 的 image_token_id 丢失。固定 DAS 提交 `ee0cfdbdd553f036c89a3492deddb831493e002e` 的 kernel 会在有图像 sentinel 时归一化历史 hash pad ID，再索引词表映射；缺失 sentinel 的路径与 dump 中的 -1 及故障位置吻合。尚未取得远端 kernel 源码和 GPU history/slot 内存快照，不能排除其他越界原因；这是确认的配置缺陷与对应修复，实机故障消除待复验。
- 修改范围：仅 plugin 的 hcu_sglang/models/deepseek/current_v4/execution/core.py 改用多模态 deepseek_v41 配置选择 Engram 图像 token，关闭视觉塔仍保留图像历史语义；显式 language_model_only 和其他模型保持无 sentinel。没有向 D 脚本添加 language-only 或启用额外 encoder receiver，没有修改 adapter 或官方 SGLang，也没有截断 token、关闭 Engram 或改变已有 BF16 修复。原有两仓工作树改动保留。
- 反例与实际验证：扩展 tests/runtime/dsv41_epd_cpu.py 的真实 CausalLM 构造测试，并执行 Body 内实际 Engram 参数构造代码，昂贵 LM 和 Engram provider 使用替身；修复前 D 子例失败 None != 9，修复后 EPD 19 项通过，decode CPU 18 项通过。覆盖 E/P/D、关闭视觉塔、V4 和显式 language-model-only 排除。该测试确认参数选择，不执行真实 Engram kernel 或完整模型。
- 仓库检查与证据：系统 Python 执行 L0，661 个 Python 文件、8 个 Skill，仅报告历史原文两处既有失效链接，门禁仍非全绿。两份修改 Python AST 和差异空白检查通过；未修改工具，本轮不重跑全量工具 unittest。更新部署指南与 decode 专项 §7.5，导览重建及快照检查；开发记录通过二进制 EOF 追加并核对原字节前缀。证据在 ignored artifacts/dsv41-engram-image-history-20261122/，含原日志副本、SHA、反例与修复后日志。本轮未提交或推送。
- 未验证项：本机无 HCU/RDMA，未操作远端进程，真实 Engram GPU、动态 history/slot Graph、TP8/DP8/EP8、DSPARK、EPD 图像请求均待容器重启后复验。当前会话已观测 browser access host unavailable，本轮未重试 UI；实际导览截图、交互与窄屏检查未执行，不以链接或结构检查替代。

## 2026-11-22 DSV4.1 Flash decode 优化补齐

- 输入：plugin `f9145926f54c6d1945e0fe8cccaf5103ce362f27` 与原有 9 份脏文件；DAS `ee0cfdbdd553f036c89a3492deddb831493e002e` 已提交 blob；官方接口 `baa9befa381511cd4d56f83980951e5a45fffc6d`；adapter `58c986d81a5f0079fbb5c895b81c6a5b69806c81` 与原有脏文件。来源 README/ZIP 不作为实现输入，未修改来源、官方或 adapter，未清理原有工作。
- 步骤与提交范围：审计 decode 生产/消费和既有注册，补齐 DSPARK VP、Engram hash、Mega mHC、packed W4A8 Triton TP-MoE、channelwise FP8、BF16 WoA token-major、BF16 NN 缓存 7 类缺项。接入主模型/draft 与聚合注册，扩展环境和配置准入；EPD D 默认 kernel、VP8 与适用优化，FP8 保留 auto 检查点识别。来源、适配与回退见 decode §8 和 [本轮 manifest](../plans/dsv41-decode-optimizations-source.json)。没有提交或推送已有脏工作树。
- 接口审阅：DSPARK 保留 pinned native 的 noise/temperatures/step-logits/confidence_raw，未复制旧 DAS sampler ABI；VP 双 head 共享 scratch 但独立输出，eager 不等长 rank 协商，Graph 使用公共行数，派生 shard 存活时拒绝 refit；CT scheme 保持 layer 所有权及 packed unsigned nibble；FP8 和 INT8 Markov AROUND 按前序链回退。当前合同增至 697 个 Hook 目标，直接 helper 单列，不据此声称整体 apply。
- 本次验证：Windows/Python 3.12、Torch `2.15.0+cpu`，decode CPU 18/18、EPD CPU 19/19、新优化 CPU 13/13。新回归含两 rank Gloo VP 实际通信/数值、空/不等长行、缓冲别名、初始化与更新拒绝、sampler 数据流、Engram ABI 回退、W4A8 launch 参数、FP8 布局、Mega stats 消费、BF16 缓存/输出、注册组合及 Bash 默认/显式覆盖。provider 数学以夹具模拟，未冒充完整宿主执行。
- 门禁：L0 672 Python 文件、8 Skill 通过；compileall 通过。系统 Python 全量 unittest 132 项、CPU venv 135 项均为 5 failures / 7 errors / 13 skipped；涉及 Windows 符号链接权限、JIT/POSIX/路径/台账工具与缺少完整 torch/sglang，不记全仓通过。历史记录中两条已不存在文件的链接改为原文件名文本，保留原叙述与历史验证计数。
- 未验证：完整官方+adapter+plugin 加载、HCU provider/原生编译与量化精度、变输入/空 rank Graph、真实 TP8/DP8/EP8 DSPARK EPD 文本/图像生成、RDMA、预热 A/B 时延/吞吐/显存。环境没有 HCU/RDMA，默认开启不等于所有分支实际命中或性能验收。
- 文档检查：导览 build/`--check`、相对文件链接与 Skill 元信息门禁通过，差异空白检查通过。Computer Use 能列出窗口，但在激活浏览器并读取页面时被自动审查中止，原因是无法确认当前浏览器 URL 是否允许访问；未继续 UI 操作，实际截图、搜索/跳转与窄屏验收未完成，未以结构检查替代。

## 2026-11-22 decode 优化范围收敛为 W4A8

- 用户明确仅需要 W4A8。本轮撤回上一轮新增的 G5 channelwise FP8 投影，包括两个模块、环境键、聚合注册及主模型/draft 的 WoA、Markov/head、LM-head 和 VP 接入，decode 脚本删除 FP8 auto export。保留 W4A8 专家 INT4 权重/INT8 激活、现有 INT8 投影，以及适用的 BF16/通信/索引/mHC 优化；已有宿主通用 FP8 与 KV cache 存储路径保持有效。
- 回退与范围：DSPARK VP 保留浮点与 channelwise INT8 head，FP8 与不匹配 scale 在通信前拒绝，未启用 VP 时直接调用有效原路径。保留原有脏输入、Engram 图像历史与 BF16 FlashMLA 消费修复，不修改 DAS、adapter 或官方源码；未提交或推送。
- 本次验证：Torch CPU 下 decode 18/18、EPD 19/19、优化专项 13/13 通过，专项改为验证 INT8 scale、FP8 head 拒绝、原路径回退、W4A8 launch 与真实两 rank Gloo。L0 670 Python 文件、8 Skill 通过；compileall、Bash 语法及差异空白检查通过。本次未改工具，不重复全量工具 unittest；上一轮的失败与错误保持历史结论。
- 文档与证据：更新 decode 专项 §8、EPD 指南和示例说明；来源清单保留撤回前哈希/验证快照，G5 改为 excluded 并记录当前实现哈希。导览重新构建并检查快照，链接/锚点与元信息执行本次检查。证据脚本在 ignored `artifacts/dsv41-w4a8-scope-20261122/`。
- 未验证项：当前无 HCU/RDMA 或完整宿主安装，未执行设备数值、Graph、TP8/DP8/EP8 DSPARK EPD 生成及性能。沿用本会话先前的 Computer Use 自动审查中止：无法核验当前浏览器 URL 许可，未重试 UI；截图、交互及窄屏检查仍未完成。

## 2026-11-22 mHC packed 权重类型与加载生命周期修复

- 输入与根因：用户新日志 SHA-256 为 `9096826e8d16071962aa192b449c557c0332880d676f6be16fd79ba7f35d854b`，插件仍为 `f914592` 加已有脏工作树。G3 迁入的本地 HcSubLayer 包含 fn_packed，但模块末尾的官方别名将其覆盖，实际构造对象缺少该字段；加载刷新在开关判断前读取，优化关闭及非 HCU 也会失败。本次日志首个模型错误在权重后处理阶段，不能归为 FlashMLA kernel 或前一条 MegaMoE provider 缺失。
- 步骤与修改范围：仅 plugin 的 execution/mhc.py 将扩展类型命名为 HcuHcSubLayer，core.py 在 HCU 构造时明确选用；共享的原生 HcSubLayer、HcState、HcNormed 等身份保留。刷新与融合消费者允许原生记录不含 packed 字段，HCU 仍执行 prepare 与 _replace，重载复用已有 packed 缓冲并由平台方法失效旧边界。未关闭优化，未新增 FP8 优化，未修改脚本、DAS、adapter 或官方，原有工作树改动保留；本轮未提交或推送。
- 反例与 CPU 验证：新增 tests/runtime/dsv41_mhc_lifecycle_cpu.py，完整导入固定官方 mHC（SHA-256 `bf2d1eeacaf864f7df1f554bd897834b31b01a76641b0d33684517203d557734`）与插件 mHC，执行末尾别名；保留 decoder 实际构造、刷新、平台 super 与边界方法，昂贵 attention/MoE 构造及 provider 数学使用夹具。修复前 5 项测试共 8 个子例复现相同 AttributeError，修复后 5/5；验证关闭/确定性模式、原生类型身份、checkpoint 参数归属、packed 地址复用、边界重建、真实 run_attn_post 到 combine 的 stats 载体。原 decode 18/18、EPD 19/19、优化专项 13/13 通过，不能外推为完整宿主或 GPU 数学验证。
- 证据与检查：反例、修复后及三组回归日志存于 ignored artifacts/dsv41-mhc-lifecycle-fix-20261122/，保留输入副本及修改前文件。专项文档补充 §8.4，manifest 追加修复快照，保留初始迁入与 W4A8 收敛快照语义。L0、Python 编译、链接/锚点、导览重建与快照检查执行本次检查；未修改工具，不重复全量工具 unittest。
- 未验证项：本机没有 HCU/RDMA 或完整官方安装，未执行设备 provider 数值、真实权重加载、变输入 Graph、TP8/DP8/EP8、DSPARK、EPD 文本/图像请求和性能。沿用本会话先前 Computer Use 自动审查中止：无法核验当前浏览器 URL 许可，未重试 UI；导览实际截图、交互及窄屏仍未验收。

## 2026-11-23 Decode FlashMLA kernel-image 异常诊断

- 输入与首次失败：用户提供 2026-11-22 23:44 的 D 栈，SHA-256 为 `8445f5de997550dc416704768b11e21507d8a4739c722d6da5fae78ff31de394`。两个可见 rank 均经插件 attention 入口、FlashMLA kernel Python wrapper，进入厂商 sparse_decode_fwd 后在 gfx93/prefill/sparse/phase1_hip.cuh:1590 报 no kernel image；Graph runner 随后包装异常。日志证明 kernel 后端已生效，前一项 mHC 字段异常不再是本份栈首个失败，尚不能据此宣称模型 ready。
- 诊断范围：核对当前 decode.sh 默认 kernel、公共 env 保留显式选择、Hook 与实际调用方；未将源码 prefill 目录解释为模型 prefill。HIP 文档将该错误归为缺少兼容设备二进制，具体设备架构、wheel/扩展来源、DTK 和失败 shape 未在日志中，已向用户询问版本；不能直接断言整个架构或 BF16 变体不受支持。关闭 Graph、缩小显存或 batch 不会提供缺失 code object。没有修改运行时代码、启动默认值、DAS、adapter、官方或依赖，没有自动吞异常回退。
- 临时诊断与后续：专项文档 §8.5 给出显式 Torch attention 选择，说明 .env 可覆盖命令前缀；W4A8 与其他优化开关保留，不能将此降级记为 FlashMLA 加速成功。提供同环境的 GPU 架构、Torch/HIP、FlashMLA interface/extension/版本收集命令；取得实际产物与 dispatch 源码后核验架构、DTK/ABI 和内核特化，再复验原 kernel 配置。
- 本次本地检查：脚本默认 kernel/显式 Torch 单项回归通过。首次单独执行 BF16 消费测试时，sys.modules 夹具恢复移除了首次惰性导入的 Torch DTensor 模块，后两个子例因重复 TORCH_LIBRARY 注册失败；与用户的设备内核错误不同，保留失败日志。随后按既有完整 decode CPU 套件复验 18/18 通过。L0 检查 671 个 Python 文件、8 个 Skill 通过，223 个相对链接/锚点、导览重建与快照及差异空白检查通过。结果见 ignored artifacts/dsv41-flashmla-image-diagnosis-20261123/；框架/provider 采用既有 CPU 夹具，未启动服务。仅文档改动，不重复全量工具 unittest。保留既有脏工作树，未提交或推送。
- 未验证：无 HCU/远端 wheel/厂商 FlashMLA 源码，未核验 code object、编译与设备数值，未执行 Graph、TP8/DP8/EP8、DSPARK、EPD 请求及性能。沿用本会话前述 Computer Use 自动审查中止，无法核验浏览器 URL 许可，未重试 UI；导览实际截图、交互及窄屏仍未验收。

## 2026-11-23 FlashMLA gfx936 bundle 与失败参数诊断

- 新证据：用户补充 gfx936:sramecc+:xnack-、Torch 2.13.0/HIP 7.2.26365，FlashMLA `1.2.0+dtk2610.torch2130.2611201041.g5ef71a`。扩展 offload 列表 SHA-256 为 `907d949efb788f7d045c0f7ac0cfa8a348f82fecb1b123be0ddec7f4ea30fac0`，gfx928/gfx936/gfx938 各 41 个 bundle（.0 至 .40），工具位于 /opt/dtk/aillvm/bin/llvm-objdump。不能再将错误泛化为整个 wheel 没有 gfx936；具体特化、符号、feature 与加载兼容性尚未确定。厂商 Python wrapper 的 BF16/FP8 分支均调用 sparse_decode_fwd，不能仅凭入口判定是哪一变体；用户未提供有效 BF16 开关打印，后续失败栈不记作确认的 BF16-off A/B。
- 步骤与修改范围：在 plugin 的 debug_flash_mla_adapter.py 现有 native 入口捕获含 no kernel image 的 RuntimeError，仅输出 provider 文件及实际参数元数据后直接重新抛出。张量只取 shape/dtype/stride/device，单列 scheduler 两个缓冲；不读取张量内容或同步，不重试、不切后端。成功/其他异常/Torch 分派保持原行为，不修改 W4A8 路径、脚本默认值、DAS、adapter、官方或依赖；原有脏工作树保留，未提交或推送。
- 反例与实际验证：完整导入模块的新增回归，改动前因没有 ERROR 日志失败，改动后 Windows/Python 3.12、Torch 2.15.0+cpu 上 `tests/runtime/dsv41_decode_cpu.py -v` 20/20 通过。native provider 使用替身，核验原异常对象、调用一次、kwargs/返回对象身份、非连续 Q、空/可选输入、scheduler 缓冲及静默成功/无关异常；meta 张量和禁止 repr/item/tolist/cpu/synchronize/device-properties 证明诊断不读取设备内容。未冒充 native 数学、Graph 或完整宿主验证。
- 文档与检查：专项文档补充 §8.6；开发记录仅 EOF 追加，原字节前缀核验通过。L0 的 671 个 Python 文件、8 个 Skill 通过，225 个相对链接/锚点通过；导览重建与快照、差异空白检查通过。反例、修改后与检查结果保存于 ignored artifacts/dsv41-flashmla-failure-metadata-20261123/。本轮未改工具，不重复全量工具 unittest；未改变此前工具测试的历史失败结论。
- 未验证与交接：无 HCU/远端 wheel/厂商 dispatch 源码，未执行设备内核、Graph、TP8/DP8/EP8、DSPARK、EPD 生成与性能。同步插件后需按原 kernel 配置重启 D，保存 FlashMLA kernel-image failure metadata 与首个原异常，供核对所选特化和产物。弱引用退出清理的 qualname.split 异常仍为单独待查项。沿用本会话前述 Computer Use 自动审查中止：无法核验当前浏览器 URL 许可，未重试 UI；导览实际截图、交互与窄屏未验收。


## 2026-11-23 DSPARK 前向上下文显式导入修复

- 输入与首次失败：用户 13:37:47 的两个 rank 均在 draft Graph 初始化时，经 DSparkAttention.forward 的 wo_a INT8／wo_b 输出量化门控报 get_forward 未定义。日志 SHA-256 为 `2cedf629c4680d84679a48963a5e2f69130120ed2b5a36396aa54af4ad700f63`。这是 Python 名称绑定错误，本份栈不能证明所有 FlashMLA 特化、Graph 或服务已通过。
- 步骤与修改范围：在 plugin 的 [dspark.py](../hcu_sglang/models/deepseek/current_v4/dspark.py) 复制上游 globals 后，从 sglang.srt.runtime_context 显式导入 get_forward；不依赖官方 DSpark 模块的间接导出，也不让复制的同名别名覆盖该绑定。保留原有 sp_active 门控和 INT8 carrier 传递，未改 FlashMLA、启动配方、W4A8 开关、adapter、官方或依赖。输入为 `f914592` 加既有脏工作树，本次只增加该导入、专项回归与本记录，导览随共享内容重建；未提交或推送。
- 反例与实际验证：新增 [DSPARK 上下文 CPU 回归](../tests/runtime/dsv41_dspark_context_cpu.py)，完整执行插件模块的导入与 globals 复制，再运行真实 forward；官方模块、attention 基类、KV／RoPE／量化计算使用轻量夹具，未向被测模块注入 get_forward。修复前两个 BF16 融合子例复现相同 NameError，另一个子例证明同名上游别名可错误接管；修复后 3/3 通过，覆盖 BF16／FP32、融合开关、sp_active 开关的 8 个组合、规范上下文绑定、INT8QuantizedInput 到 wo_b 的对象身份、skip_all_reduce 与 idle 早退。原 decode 20/20、优化专项 13/13、EPD CPU 19/19 通过。EPD 首次因未设置 SGLANG_EPD_OFFICIAL_ROOT 在收集前失败，设置既有固定源码夹具后通过；不计作设备故障。测试使用 Windows／Python 3.12 与 CPU Torch，未验证完整宿主构造或 vendor 数学。
- 文档与检查：L0 的 672 个 Python 文件、8 个 Skill 通过；开发记录保留原字节前缀，运行时代码相对本轮输入仅增加一行导入。执行本次链接／锚点、导览重建／快照及差异空白检查，证据存于 ignored artifacts/dsv41-dspark-context-fix-20261123/。未修改工具，不重复全量工具 unittest，保留此前工具测试的历史结论。
- 未验证与交接：本机无 HCU／RDMA 和完整宿主安装，真实 DSPARK Graph capture／变输入 replay、TP8／DP8／EP8、EPD 生成与性能仍待验收。同步修复后保留当前私有 FlashMLA provider 与原 kernel 配方重启 D，保存首个异常或完整 ready／生成证据；ABI-marker probe 的 BF16 eager PASS 仅作为用户提供的单例证据。沿用本会话前述 Computer Use 自动审查中止，未重试 UI；导览实际截图、交互与窄屏仍未验收。

## 2026-11-23 DSPARK VP 集合通信参与补齐与 CP/prepack 缺口迁移

- 输入与基线：plugin `f9145926f54c6d1945e0fe8cccaf5103ce362f27` 加既有脏工作树；宿主官方 `0e6cc9636264c9dcea0659f42317a4593b426fc0`；DAS 来源 `ee0cfdbdd553f036c89a3492deddb831493e002e`（`D:\sglang-das`，分支 feat/20260920_deepseek-v4.1）。用户报告 DSPARK 接受长度与接受率偏低；本轮按来源逐点对照，未修改 DAS、adapter 或官方源码，未提交或推送。
- 根因对照（静态）：`DSparkLMHeadVocabParallel` 与来源 `srt/speculative/draft_lm_head_vp.py` 的投影数学逐行一致，缺的是 `dspark_draft.py` 的两处参与者接线。其一，来源 `run_idle_participation` 在未走折叠图时让空闲 DP rank 调用 `project_logits(local_hidden[:0])` 加入集合通信，官方同名方法只做空闲前向，本仓此前无对应 Hook；其二，来源 `_propose` 的非折叠分支复用 `draft_vp.full_logits[: bs*gamma]`，官方无条件再调 `compute_base_logits`，本仓 AROUND 会重复发起投影。VP8/TP8 下本仓复用 TP 组 pynccl communicator，参与者分叉会与模型自身 TP 集合通信错配，表现为数值悄悄出错而非报错。第二处在当前 `SGLANG_DSPARK_FOLDED_PROPOSAL=1` 配方下不激活，第一处在 DP8 空闲 rank 走 eager 时激活。
- VP 修改范围：新增 `hcu_sglang/speculative_vp/dspark_proposer.py`，对 `DraftBlockProposer._run_forward` 挂 AFTER 记录本次是否由折叠图完成投影，对 `run_idle_participation` 挂 AROUND 在未投影时补发空行投影；`speculative_vp/dspark.py` 的 `around_compute_base_logits` 增加复用分支并注册两个新 Hook。来源用 `draft_out.can_run_graph` 判别，本仓官方方法不返回该值，改为在 AROUND 内临时记录 runner 前向返回值后原样恢复实例属性，这是适配不是来源行为改写；折叠路径、捕获路径（`vp_padded_rows` 非空）与未启用 VP 的原路径保持不变。
- 脚本修正：`examples/deepseek_v41_epd/decode.sh` 恢复本轮被删除的三个开关为可覆盖形式——`SGLANG_OPT_SWIGLU_CLAMP_FUSION` 恢复显式 `false`（DAS 与官方默认均为 True，删除等于改变 decode 数值）、`SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT` 与 `SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM` 恢复 1；删除 `SGLANG_DSPARK_FAST_SAMPLING`（官方 `environ.py` 已列为 `_DeprecatedEnv`，设置只告警后忽略），改为显式 `SGLANG_DSPARK_USE_GREEDY_DRAFT=0` 对齐官方非贪婪 draft 语义。
- W4A8 缺口迁移：按来源补齐三项。G8 draft BF16 `main_proj` prepack 落 `speculative_dspark_worker.py`，沿用来源的 `disaggregation_mode == "prefill"` 门控与未量化/BF16/连续判据；G9 CP 输出 in-place 重排落 `hcu_backend/hcu_cp_utils.py`，含循环长度判据、`SGLANG_DSV4_CP_OUTPUT_INPLACE(_MAX_CYCLE)` 与 LightOp `interleave_cp_output_`，gather_index 紧凑选择保持原样；G10 CP 本地 compressor 投影落 `hcu_backend/dsv41_sparse.py` 的 `project_packed` 与 `hcu_backend/backend.py` 的 CP 分支，保留来源 4096 行与整分片判据。新增四个环境键，默认值与来源一致。
- 未迁移并说明原因：来源 `SGLANG_HCU_DSV41_TAIL_MOE_LOW_LATENCY` / `_CUDA_GRAPH` 的 tail MoE 不具备可落地前提——官方既无 `deepep_tail_max_tokens` 前向上下文字段，也无 `HcuDSV41TailGraphRunner`，且 `quant_method.get_deepep_mode()` 在官方没有任何调用方（只存在于 DAS `fused_moe_triton/layer.py`）。本轮曾写入该方法又撤回，避免留下死代码；环境键一并不登记。该项需要单独一轮，连同前向上下文字段、dispatcher 分支与 tail 图运行器一起迁移。`SGLANG_DSV41_PREFILL_TOPK_KV_WORKSPACE` 属 prefill，不在本轮 decode 范围。
- 作用域说明：G8/G9/G10 三项均为 prefill 或 CP>1 作用域，EPD 的 D 角色是 DP8/EP8、CP1，不经过这些路径；脚本接线因此落在 `prefill.sh`（`BF16_MAIN_PROJ_PREPACK` 改为可覆盖，新增两个 CP 键默认 0，待 LightOp `interleave_cp_output_` 符号在目标 wheel 核实后再开），`decode.sh` 不新增这三项。不能把它们记为 decode 路径收益。
- 本次实际检查：系统 Python 3.12 对改动的 7 个 Python 文件 `compileall` 通过；`decode.sh` 与 `prefill.sh` `bash -n` 通过；L0 门禁 673 个 Python 文件、8 个 Skill 通过。
- 未验证项：本会话未找到带 torch 的 CPU 解释器，`tests/runtime/*` 全部**未执行**，本轮也未新增回归（用户明确要求跳过测试）。没有 HCU/RDMA 与完整宿主安装，未执行真实 DSPARK 空闲 rank 集合通信、Graph capture/replay、TP8/DP8/EP8、EPD 生成、接受率 A/B 与性能。VP 两处修复是按来源与宿主原文做的静态对齐，"接受率偏低由此解释"仍是推断，需按 `HCU_PLUGIN_DRAFT_LM_HEAD_VP_SIZE=1 SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE=1` 的 A/B 证实。LightOp `interleave_cp_output_` 与来源 prepack 的实机数值均未核对。


## 2026-11-23 DSPARK main_proj 后处理方法漏绑与旧包核验

- 输入与首次失败：用户 16:21:41 的 D 启动栈在 draft model 的 load_weights 调用 `_maybe_prepack_bf16_main_proj` 时抛 AttributeError，随后 scheduler 子进程退出。调用发生在 prepack 开关和 prefill 角色门控之前；关闭开关不能补上类缺失的方法。该栈未进入本次 draft Graph 初始化，不构成 Graph 或完整服务通过证据。
- 来源核验与步骤：plugin `f914592` 加已有脏工作树；根目录用户现有 hcu_sglang.zip 中的 worker SHA-256 为 `174d6cc82ff6fac7b81cfc504078b8bce9d59585b15703128284a7b09a614e44`，包含调用和 helper 定义，但 register_hooks 的模型绑定列表漏了 helper；与日志一致。接手时 [当前 worker](../hcu_sglang/speculative_dspark_worker.py) 已包含该绑定，SHA-256 为 `29d2bb9303e71f83dadbfa088ff71fdf935fd53d900795d6139ecfaa1cc95e92`，本轮未再改运行时代码。三组本地定义／绑定分别为 13/13、7/7、30/30，无其他同类漏项。远端文件哈希尚未获取，旧压缩包是本地复现证据，不能冒充远端实际来源已核验。
- 本轮范围与交付：新增 [DSPARK 加载 CPU 回归](../tests/runtime/dsv41_dspark_loading_cpu.py)，记录修正的行为边界；保留用户已有源码、根目录压缩包和先前文档字节。本轮未改 adapter、官方、依赖、启动脚本、量化开关或 FlashMLA。ignored artifacts/dsv41-dspark-registration-fix-20261123/dspark-registration-update.zip 仅包含当前 worker 一个文件，解压后的字节／SHA-256 与工作区一致，manifest 单独记录来源；供同步到插件仓根目录后重启进程。未提交或推送。
- 反例与实际检查：相同加载回归通过 HCU_DSPARK_LOADING_SOURCE 指向旧压缩包的 worker 时，复现缺少同名方法；指向当前源码时 6/6 通过。夹具保留真实 register_hooks／_bind、方法描述符和 torch.nn.Module 的方法查找，执行实际模型构造／load_weights／后处理，昂贵 stage、官方配置与 native 计算依赖使用替身；不能记为完整官方模块导入或 vendor 数学验证。另执行上下文回归 3/3、decode CPU 20/20；环境为 Windows／Python 3.12.10、Torch 2.15.0+cpu。本次 L0、文档链接／锚点、导览重建／快照、差异空白与单文件更新包一致性检查见同目录记录。未修改工具，不重复全量工具 unittest。
- 未验证与交接：当前无 HCU／RDMA／完整宿主安装，远端实际类注册、权重加载、Graph capture／变输入 replay、TP8／DP8／EP8、EPD 生成和性能待原配方重启复验。沿用本会话先前 Computer Use 自动审查中止，未重试 UI；导览实际截图、交互和窄屏未验收。同步修正文件后需完整重启 D，已有 Python 进程不会因磁盘文件变化自动重新注册方法。

## 2026-11-24 纯文本批次绕开 V4.1 VL 路由

- 输入与现象：plugin `f9145926f54c6d1945e0fe8cccaf5103ce362f27` 加既有脏工作树。用户报告 `8770e008311cecf195b53d264c9e588ab8aa9104` 之后 EPD 分离部署下纯文本请求复读（"我叫你，你叫谁？"循环至 max_tokens），P 为 CP8；对照实验删除 `--enable-prefill-cp` 与 `--cp-strategy interleave`、`--attn-cp-size` 改 1 后输出正确。该对照同时关闭了整条 legacy prefill CP 路径，不是单独的 CP 大小变量，不能据此认定差异必来自 CP 切分本身。
- 静态对照：`8770e00` 把 MoE gate 的 `vl_correction_bias` 与 `late_layer_vl_routing` 从"有视觉塔且非 language_model_only"改为 [supports_mm](../hcu_sglang/multimodal/dsv41/config.py)，后者在 language-only 下即使 `vision_n_layers=0` 也为真（该分支是 EPD 接收远端 embedding 所需）。P 端 `--language-only` 因此让每个 gate 建出 `e_score_correction_bias_vl`，使 `use_vision_topk` 对纯文本批次也成立。`forward_normal` 原有 `N0._hip_moe.batch_has_images` 守卫只在 `_is_hip` 下生效，`forward_deepep` 与 MegaMoE 的 `_run_mega_routed` 没有同类守卫，纯文本 prefill 因而改道 `vision_topk`；该函数的 HCU lightop 快路径直接返回 StandardTopKOutput，不经 `_finish_vision_topk`，跳过 `_post_process_topk_ids` 的 EPLB 逻辑→物理专家映射与 MegaMoE home-rank shared slot 处理，而 P 配方启用 `--ep-size 8 --init-expert-location`。
- 修改范围：[vl_routing.py](../hcu_sglang/multimodal/dsv41/vl_routing.py) 新增 `batch_uses_vl_routing`，判据为"gate 持有 VL bias 且该批次是携带图像输入的非投机 extend"，`forward_batch is None`（空闲 DP padding）保持原 VL 分支；[moe.py](../hcu_sglang/models/deepseek/deepseek_v2/methods/moe.py) 的 `forward_normal`、`forward_deepep` 与 [mega_moe.py](../hcu_sglang/layers/moe/mega_moe.py) 的 `_run_mega_routed` 三处统一改用该判据，原 HIP 专用守卫随之去除。未改 `supports_mm`、embedding 接收链路、staging、CP 切分、启动脚本、adapter、官方或依赖。
- 数值等价性：`vision_topk` 按 `input_ids == image_token_id` 逐行选 bias，纯文本批次该掩码恒假，选出的恒为 `e_score_correction_bias`；改回标准 top-k 在 bias 选择上等价，差别只在是否经过已验证的 EPLB/shared-slot 后处理与 HCU 融合 gate。带图批次的 VL 路由完整保留。
- 本次实际检查：L0 门禁 674 个 Python 文件、8 个 Skill 通过。改动三文件 `py_compile` 通过。独立判据仿真覆盖五种组合（纯文本模型、language-only 文本 prefill、language-only 图像 prefill、decode、空闲 padding）全部符合预期。全量 `unittest discover -s tests` 61 项，2 failures、16 errors、13 skipped；与同一工作树移除本轮改动后的失败集合逐条比对**完全一致**，均为 Windows 缺 PyTorch、`tools` 模块路径与既有审计断言，非本轮引入。
- 未验证项：本机无 PyTorch，`tests/runtime/*`（含 EPD 19 项、decode 20 项）本轮**未执行**，本轮未新增运行时回归。无 HCU/RDMA 与完整宿主，未执行设备数值、Graph、TP8/CP8/EP8、DSPARK 与 EPD 生成。**根因未经实机确认**：上述链路不能解释为何 CP1 对照正常（按该链路 CP1 的 language-only 同样会走 `vision_topk`），差异可能另有来源或为多因叠加。本修复应按 CP8 原配方重启 P 复验纯文本输出，并单独验证带图请求的 VL 路由未退化；`artifacts/cp8-first-divergence/` 的首分叉采集可用于证实或证伪：落在 `layer_out[k]` 支持本判断，落在 `layer_input` 或 `attn_out[k]` 则需另查。


## 2026-11-25 DSPARK 真实采样入口有界诊断

- 本次范围：新增 `hcu_sglang/dspark_probe.py`，在插件 register 末尾聚合；两个 Hook 分别围绕官方 `_draft_step`、观察已有量化包装之后的 `DSparkV4MarkovHead.step_bias`。默认不注册，保留既有执行链；官方与 adapter 源码未改。工作树已有大量修改，未清理、未提交。
- 依据与边界：用户实机 Markov 独立投影四组测试均 15/15 Top-1 一致，BF16 最大绝对误差 0.125、FP32 0.0268774；这是外部输入，本次只解析，不能记作本轮实机运行或完整模型通过。接受率恢复尚未证实。
- 行为：默认跳过 8 次 proposal，采集随后 32 次（上限 128），每 step 最多两个请求行；输出真实 base/bias/sum、chosen、候选分数、权重行哈希和同量化 CPU 局部参考。同步会降低吞吐，捕获时明确拒绝，仅用于关闭 Graph 与 folded proposal 的诊断。配置、Skill 输入及交付边界见[排障入口](troubleshooting.md#5-dspark-低接受率的真实采样诊断)。
- 实际验证：Python 3.12 CPU Torch 环境，设置 `SGLANG_OFFICIAL_ROOT` 指定官方 0.5.22，执行 `tests/runtime/dspark_probe_cpu.py -v`，6 项通过。保留官方真实 draft block/step 和 HookRegistry，mock 昂贵投影/采样内核；验证多 step 消费、预导入别名传播、输出与输入不变、关闭路径、skip/limit、幂等、异常清理、参数拒绝；前序 AROUND 注入 bias 偏差 2 时诊断明确记录误差 2。仓库门禁结果见后续记录。
- 未验证项：无 HCU、模型及远程服务访问，未执行 DP8/EP8、真实量化 Hook 组合、分片 collective、Graph/服务请求或接受率恢复。本功能是定位工具，不能当成低接受率已修复。
- 仓库检查：`python ci/l0_gate.py` 通过（676 个 Python 文件、8 个 Skill）；`python tools/build_guide.py` 和 `--check` 通过，相关文件 `git diff --check` 通过。`python -m unittest discover -s tests -v` 共 132 项，5 failures、7 errors、13 skipped；错误涉及 Windows 符号链接权限、系统 Python 缺少 Torch，失败涉及审计/等价性/重建断言，未执行移除本轮改动的基线重跑，故不宣称全部为既有失败。该系统 Python 与上述 CPU Torch 专项使用的 venv 不同。本轮未修改导览 UI，只执行生成与快照检查，浏览器截图、交互及窄屏渲染尚未验收。

## 2026-11-26 DSPARK base 生成链有界诊断

- 输入与判断：解析用户提供的在线探针压缩包，SHA256 为 `ccdeaa5eb68c1e0c1808a5152b7a1079ce4238b49ad099aa2b9582f590c1bfd0`。两 rank 共 320 条记录的 greedy 选择均与 base+bias 一致，包含一次按最小 ID 处理的并列；候选 Markov bias 302 条逐位一致，其余最大绝对误差 0.0625；318 条 base Top1 为 36769。该外部实机输入只缩小排查范围，不记作本机执行或修复通过。
- 本次范围：扩展 `hcu_sglang/dspark_probe.py`，增加默认关闭的 `HCU_PLUGIN_DSPARK_PROBE_BASE=1`；沿实际 `_logits_from_x_post_hc` 临时观察最后 norm 的输入/输出，并计算实例配置对应的 CPU norm 和候选 LM head INT8 参考。保存每次最多 10 行张量、局部 LM head 权重/scale、形状与环境信息，以及 JSON 摘要。沿用 skip/limit，投影计数单独记录；未更改模型推理数学或采样结果。入口原有聚合不变，optional Hook 目标合同、配置与排障文档同步。官方与 adapter 源码未改，脏工作树未清理、未提交。
- 支持与撤销：只支持关闭全部 Graph/folded proposal 的 eager、draft VP=1、共享 LM head TP=1 和 ChannelwiseInt8Method；不支持形态明确报错。关闭新开关不增加 base Hook；取消整个探针目录及开关并重启 D 则恢复当前有效基线。临时 PyTorch norm 观察器在正常返回或异常时移除，额外同步与 CPU 参考仅用于诊断，会降低吞吐。
- 实际专项验证：Windows Python 3.12 CPU Torch venv，设置 `SGLANG_OFFICIAL_ROOT` 指向官方 0.5.22，运行 `tests/runtime/dspark_probe_cpu.py -v`，11 项通过。保留官方 HookRegistry、draft block/step、`_logits_from_x_post_hc`、`project_through_lm_head` 与 RMSNorm.forward_native 的实际函数；mock 设备投影内核。新增覆盖 CPU 张量保存与读回、输入不变、BF16 和零激活、norm 配置语义、skip/limit/10 行上限、VP 拒绝、异常清理；分别注入 norm 偏差 3 和投影偏差 2，局部指标成功区分。
- 未验证项：本机没有 HCU/完整 checkpoint/远程服务访问；未执行真实 K=5120 的设备对拍、DP8/EP8、量化与 VP Hook 的完整实机组合、Graph、正常请求生成或接受率恢复。CPU 参考覆盖候选位置，不是全词表验收，也不验证 checkpoint 加载。当前工具是下一步现场定位交付，不是低接受率修复。
- 仓库检查与交付：本轮 `python ci/l0_gate.py` 通过（676 个 Python 文件、8 个 Skill），导览重建与 `--check`、相关文件 `git diff --check` 通过。本轮未修改 tools，未重跑全仓 unittest；前一记录的全仓失败不能记作本轮通过。未修改导览交互，未执行浏览器截图、交互和窄屏渲染。交付压缩包仅包含更新后的 `hcu_sglang/dspark_probe.py`，要求前一版探针已通过 `__init__.py` 注册；附文件哈希清单。实机需在原有源码加载方式下更新并重启 D，再采集整个目录及日志。

## 2026-11-26 DSPARK FFN 单轮采集

- 目标与步骤：用户要求一次测试缩小 FFN 异常范围。在已有 stage 证据上增加默认关闭 `dspark_ffn_probe`，从现有 `_forward_impl` AROUND 入口观察实际 shared、router/topk、routed after combine、FFN 进入/返回；masked W4A8 core 在 dispatch/W13/激活/W2 边界调用临时实例观察器，不更换计算。有效专家行每专家最多 10 行，忽略未初始化 padding；本地空输入 rank 仍采集其远端专家计算。ARM_FILE 在 ready 后启用，避免预热耗尽窗口。保留当前有效 callable，正常和异常均恢复临时属性及 module hooks。
- 范围与交付：本仓六个诊断/接入文件、CPU 测试、配置/排障/Skill reference、开发记录和生成导览；官方和 adapter 不修改、不重装。默认关闭时不注册额外 root Hook；FFN 开启仍使用已有 optional `_forward_impl` target，无新增 target。新分析器读取目录/tar/ZIP，CPU weights_only 加载，报告分支分布、SiLU/BF16/INT8 反量化参考、两种 routed scale 合并与返回比较；缺 rank、必要边界或 stage 文件返回 2。操作脚本与打包入口见 `artifacts/dsv41-dspark-acceptance-triage-20261125/ffn-probe-usage.md`。保留脏工作区、不提交。
- 实际验证：Windows CPU Torch venv，official 0.5.22 源码。新 FFN 专项 8/8，stage 11/11、base/Markov 11/11、decode 合同 20/20。新测试执行实际插件 `forward_deepep` 和 masked W4A8 core，mock vendor 计算及 transport；包括 shared 原地相加前快照、W13/激活/W2/shared/transport 注入偏差、有效行筛选、空输入远端专家、arm/limit/关闭、异常恢复、非有限值、缺 rank/缺边界、ZIP CLI，以及与真实 stage 采集的合并 CLI 正反例。测试日志保留于本次 artifacts。
- 仓库检查：L0 通过（682 个 Python、8 个 Skill）。系统 Python 全仓 unittest 132 项，5 failures、7 errors、13 skipped；涉及 WinError 1314 符号链接权限、系统 Python 缺 Torch、审计字段、等价性/重建/ledger 断言。保留本次完整日志 `ffn-probe-unittest.txt`，未做移除本次更改的基线重跑，不能宣称这些均为既有失败。导览重建、`--check` 和本次文件差异空白检查通过；5 处 FFN 文档/Skill 链接和锚点检查通过。交付 ZIP 的 9 个成员读取、CRC 和 manifest SHA256 逐项核对通过。
- 未验证项：无 HCU、完整 checkpoint 或远程服务；未执行真实 DP8/EP8/跨流/DeepEP 采集。分布变化仅缩小边界；HIPC packed 权重、加载、GEMM 与跨 rank dispatch/combine 未做独立数学重放，采样窗口外及每专家第 11 行后不能排除。激活 CPU 参考的诊断预算不是准确率门槛；backend 决定应选择的 merge scale，transport 仅在无需重分布时可直接比较相等。rank/call 覆盖不证明 token 身份；未证明接受率恢复。无 Bash/HCU 环境，未端到端执行请求打包脚本。导览无浏览器截图/交互/窄屏验收，不以结构检查替代。

## 2026-11-26 DSPARK FFN 实机采集离线复算与覆盖修正

- 输入与范围：用户提供 FFN tar.gz，SHA256 为 `dce98a47ff8f2795c1dc4aed40d14c280ee47dd350bf7c0c3ba25dfc0600afdb`；64 个 FFN 文件覆盖 8 rank × 8 call，8 个非空 stage 文件，360 条专家路由，无专家有效行截断。原始压缩包与包内报告保持不变；plugin 工作树已有大量改动，未清理、未提交，官方及 adapter 未修改。
- 分析器修改：`hcu_sglang/dspark_ffn_analysis.py` 原按 call/mode 分组，误把同 call 中非空 TARGET_VERIFY 与空输入 IDLE 的合法参与判为缺 rank。改为按 call 检查 rank 覆盖、拒绝重复 rank/call、要求非空 rank 模式一致并允许空输入 IDLE。对原包重算后 `complete=true`、无缺边界/缺 rank/解析错误；只修正诊断判据，不改变推理数学。排障文档与操作说明同步。
- 实机证据的本地复算：根据保存的实际 top-k、dispatch 与专家 W2 输出重建，360 条路由的输入量化最大 INT8 差 1（舍入），scale 最大差 4.66e-10；24 组跨 rank combine 共 614,400 个 BF16 值全部精确一致。shared+routed×1.5 和 FFN 返回各 24 组精确一致。116 个非空专家批次激活无超既有诊断预算，无非有限值。该采样窗口的巨大负偏移在专家内部已经形成，不能归因于此次 combine 或返回；不外推为完整 transport 验收。
- 首个可疑投影边界：stage 0 专家 87 的 W13 仅三种值（1.3359375/2/2.671875），W2 仅 -1088/-816/-544；部分其他专家仍有上千种输出值。stage 2 专家 11 出现 W13 84/126/168、激活饱和为 100、W2 -32768/-24576/-16384。优先范围为 checkpoint 专家内容、加载、CT 编码转换、HIPC 打包和 GEMM 读取，未证明其中某一项为根因，不修改 XOR/scale 或关闭量化作为修复。接受率 8.86%、长度 1.4545 的计数自洽。
- 交付与实际验证：本次 ignored artifacts 保存完整分析、独立跨 rank 复算脚本/JSON、中文结果说明及 standalone `expert-checkpoint-probe.py`；后者以实际 INT8 输入读取原始 safetensors，分别对拍 W13 与使用现场激活的 W2，原 FP32 scale 和 BF16 存储舍入假设均报告。FFN CPU 专项 9/9 通过（官方 0.5.22，CPU Torch venv），包含合法混合 IDLE 参与和缺失/重复/不兼容模式反例；checkpoint 脚本 self-test、真实 CLI 合成 index/safetensors/tar 精确参考与独立 W13/W2 偏差检出通过。L0 通过（682 个 Python、8 个 Skill）。
- 仓库检查：本次系统 Python 全量 unittest 132 项，5 failures、7 errors、13 skipped；错误为三个 WinError 1314 符号链接权限、两个系统 Python 缺 Torch、两个审计字段 KeyError，失败涉及审计/等价性/重建/ledger 断言。日志保存为 `ffn-LevMKz5P-unittest.txt`，未做撤销本次修改的基线重跑，不宣称这些均为既有失败。导览重建、`--check` 与相关 diff 空白检查通过。
- 未验证项：无 HCU、原始模型 checkpoint 或远程服务访问，真实 checkpoint 对拍待用户运行；未读取 live packed 权重、验证 vendor HIPC pack/GEMM、证明接受率恢复。设备数据为外部输入，本机只执行 CPU 离线分析。详细结果与命令见 `artifacts/dsv41-dspark-acceptance-triage-20261125/ffn-LevMKz5P-findings.md`。导览未改交互，浏览器 host 不可用的限制沿用前次记录，实际截图/交互/窄屏布局未验收。

## 2026-11-26 DSPARK stage 边界采集与离线判定

- 输入：用户要求提供可判定脚本。前一份外部 base 探针压缩包 SHA256 为 `cabd29b00f73466a317f3e051d84103ffaed9c97aefcf94a2afb5a647f1ebec0`；已观察的 norm 输入全部为负、均值方向能量很高，局部 norm/LM head 对照未解释该偏移。历史实机输入不记作本次设备验证。
- 本次范围：新增 `dspark_stage_probe.py`、`dspark_stage_analysis.py`，扩展已有 `dspark_probe.register_hooks` 的可选 `_forward_impl` AROUND 目标，默认关闭。对当前 HCU `hc_pre_from_prev_sublayer` stage 路径有界记录 Attention、FFN、mHC post 与最终 combine 的现场边界，保留有效原调用链，临时包装和模块观察器均在 finally 清理；不改模型数学。分析器可读取目录、单文件或 tar 压缩包，不解压 tar，CPU weights_only 读取，独立报告负偏移启发式、非有限值和同输入 mHC 公式误差。配置、撤销、阈值及输出判读见 [排障入口](troubleshooting.md#草稿-stage-首个异常边界与-mhc-公式对照)。
- 归属与提交边界：本仓默认关闭诊断能力及测试、optional target 合同、配置/排障/开发文档和生成导览；官方及 adapter 源码未改。保留当前脏输入，不清理、不提交。交付包仅包含三个诊断模块、命令说明及哈希清单，要求已有 `__init__.py` 探针注册。
- 专项验证：Windows Python 3.12 CPU Torch venv，设置 `SGLANG_OFFICIAL_ROOT` 指向官方 0.5.22，stage 专项 11/11、已有 base/Markov 专项 11/11 通过。stage 专项执行真实插件模型 `_forward_impl`、NonCudaDSparkMixin 的 forward/hc_pre_from_prev/FFN 方法和官方 HookRegistry，mock Attention/MoE/设备 mHC；覆盖 FFN 首次负偏移、hc_post 偏差、非对称 comb 转置、最后 combine 偏差、前序 AROUND、BF16、NaN、异常清理、实例已有包装、关闭/空输入/skip/limit/行上限、重入与不支持路径、真实 CLI/tar 读取和缺采集拒绝。CPU 同量化参考不作为实机数学验收。
- 仓库检查：L0 通过（679 个 Python 文件、8 个 Skill）；导览重建及 `--check`、相关差异空白检查通过。系统 Python 全仓 unittest 执行 132 项，5 failures、7 errors、13 skipped；涉及 Windows 符号链接权限、缺少 Torch、审计字段及等价性/来源/ledger 断言。完整日志保存在本次 artifacts；未执行移除本次改动的基线重跑，不能宣称均为既有失败。文档新增标题锚点另行核对，未改 Skill 元信息。
- 未验证项：无 HCU、完整模型或远程服务访问；未在 DP8/EP8 的现场 Attention/DeepEP W4A8/mHC provider 组合上采集，不验证 KV、路由、专家权重、mHC coefficient 计算、checkpoint 对齐或接受率恢复。Graph 配置下不支持此探针，需回原 profile 单独验收。导览只更改内嵌文档；尝试浏览器验收时返回 `The browser access host is unavailable` 且 browser inventory 为空，未完成浏览器截图、交互与窄屏布局验收，不以 DOM 或快照检查替代。


## 2026-11-27 DSPARK KV 采集修正与传输核对

本节为历史记录。2026-11-30 根据保留的源码、验证 JSON 和测试日志重新整理被问号替换的中文；不宣称逐字恢复原文。以下数字属于当时验证，不记作本次重新执行。临时探针已于 2026-11-30 退役，见 [清理记录](#2026-11-30-dspark-临时诊断代码清理)。

- 输入与首次问题：用户要求比较 P 写入与 D 首次 proposal 前的 draft KV。旧诊断将 D 的 `self.model_runner` 当作 draft runner，但它实际指向 target，与 `target_worker.model_runner` 是同一对象；旧采集还将 SWA token 行号直接用于可能按页存储的缓冲，并对越界位置做 clamp。因此旧的 draft/target 相同、`oob` 或 `absmean=0` 不能直接证明 draft KV 正确或错误，也不能据此归因 DeepGEMM。
- 当时修改范围：新增 `hcu_sglang/dspark_kv_probe.py`，在 worker prefill 注入后和 decode proposal 前分别读取 `draft_model_runner` 与 target runner。按实际 KVLayout、page_size、request ring/window、state/tag 与 valid_from 读取数据及 scale；不再把 packed uint8 的均值当作 KV 数学含义。不支持的布局明确报告 unsupported，不通过 clamp 掩盖越界。worker 移除旧的 KV/hidden_abs 诊断，调用新入口，并处理 `_bind` 的运行时命名空间。
- 采集边界：当时以 `HCU_PLUGIN_DSPARK_PROBE_KV=1` 和独立输出目录开启，仅支持 eager；每进程最多采集 8 个请求，每个 phase/rid 最多两次，每次最多 8 个 token、3 个 layer。记录 bootstrap_room、prompt 摘要、位置、pool/layout/dtype、data/scale 哈希与状态，P/D 比较同一请求的 draft 数据，不以 draft 与 target 的数值相等作为判据。涉及 capture 的路径明确拒绝同步采集；未改变推理数学或配置默认值。
- 交付与证据：当时的运行时代码、测试、配置和排障说明保存在 ignored `artifacts/dspark-kv-probe-fix-20261127`。CPU 回归保留真实 KVLayout 与 packed token writer/reader 边界，覆盖 BF16/uniform-FP8、ring/floor、window tags、draft/target 隔离、请求及 token_indices、捕获拒绝和方法绑定。未修改官方或 adapter 源码，没有 reset/clean 来源仓库。
- 当时实际验证：Windows CPU Torch venv + 官方 0.5.22，KV 11/11、草稿加载 6/6、草稿上下文 3/3 通过。EPD 首次因未设置 `SGLANG_EPD_OFFICIAL_ROOT` 未能完成收集；补齐既有官方源码路径后 19/19 通过，见 `dsv41_epd_cpu-with-env.txt`。L0 通过（684 个 Python、8 个 Skill）。系统 Python 全仓 unittest 135 项为 5 failures、7 errors、13 skipped，日志见该证据目录的 `unittest.txt`；未执行移除改动后的基线重跑，不能宣称这些均为既有失败。
- 检查与限制：当时导览重建、`--check`、差异空白与相关结构检查通过。浏览器 inventory 为空且 host 不可用，截图、交互和窄屏布局未验收，不以 DOM 检查替代。无 HCU/远程服务/完整 checkpoint，未实际验证本轮 P/D KV 传输、Graph、草稿 logits、verify/accept 或接受率恢复；CPU 数据读取通过不证明 KV 的数学内容正确。

## 2026-11-27 DSPARK 专家权重与实际 GEMM 单轮隔离诊断

本节为历史记录。2026-11-30 根据保留的操作说明、验证 JSON 和测试日志重新整理损坏中文；以下结果属于原执行轮次。后续专家加载错位修复见 [加载修复记录](#2026-11-27-dspark-ct-专家加载绕过-target-重排)，临时诊断源码和测试现已退役归档。

- 输入与判断边界：此前同一业务 room 的 P/D draft KV 采样相符，但选定专家的 W13/W2 输出与 checkpoint CPU 参考差异明显。独立 native 回放出现 no-kernel-image，只能说明该回放配置没有成功执行，不能作为原低接受率的已确认根因。该轮改为在原 D 服务的一次请求中串联 checkpoint、加载、CT 转换、live HIPC 存储和 GEMM 输出证据。
- 当时实现：新增 `dspark_expert_probe.py` 与 `dspark_expert_analysis.py`；在 CT 后处理转换前后保存选定 draft 专家的权重/scale，在实际 masked FFN dispatch 首次使用时保存 low_latency packed 权重、scale、expected_m、provider/op 来源和相关环境。`dspark_ffn_probe` 与 masked core 临时观察器补传 expected_m；只采有效专家行，不更换 native GEMM、自动配置或推理数学。
- 作用域：探针以 `_skip_expert_location` 限定 draft，要求连续 EP 专家存储及 storage_rank 一致，默认四个 stage:expert，允许 1～4 个采样案例。加载快照在启动期保存，不受 arm 门控；live/FFN/stage 窗口在 ready 后 arm，避免被预热耗尽。每个专家最多保存 10 个有效行，不能据选定专家通过外推整个模型。
- 离线判定：分析器读取原始 checkpoint、loaded/converted/live CPU 快照，逐项核对 CT offset-8/nibble 转换、HIPC N32 反解、scale/16 和现场 INT8 输入的 W13/W2 INT32 参考。N32 反解限定已核验的 vendor pack 源码版本；未知布局、缺 live 或缺有效行返回错误，不伪装为完整通过。前序边界一致后仍有输出偏差，只能缩小到执行/布局/scale/ABI 等范围，不能仅凭 Python selector 断言 native 内部所选 kernel。
- 交付边界：该轮代码、安装/启动说明、一次请求脚本、分析输出与撤销方法保存在 ignored `artifacts/dspark-expert-isolation-20261127`，按 `hcu-plugin-triage` 定位、`hcu-plugin-dev` 实现。服务端原始 `.pt` 包含选定模型专家权重；请求脚本生成的回传包只含 JSON/日志/响应/状态，不含 `.pt`。官方和 adapter 源码未修改，不将诊断降级配置当作生产验收 profile。
- 当时实际验证：Windows CPU Torch venv，专家专项 8/8、FFN 9/9、stage 11/11、decode 20/20 通过；CPU 检查覆盖 loading/convert/pack/scale/GEMM 偏差区分、masked core 的 low_latency 和 expected_m、版本/layout 限制及 CLI 错误报告。反解与所提供 vendor pack 源函数做过 CPU 对照，但不构成真实 HCU pack/GEMM 验收。Git Bash `-n` 通过；注入请求和分析失败时仍保存报告并返回失败，回传归档排除 `.pt` 的检查通过，真实 HTTP/HCU 服务未执行。
- 仓库检查与限制：当时 L0 通过（687 个 Python、8 个 Skill），系统 Python 全仓 unittest 135 项为 5 failures、7 errors、13 skipped；未做撤销本轮改动的基线重跑，不能记作全仓通过或失败全为既有问题。导览重建及 `--check`、相关 AST/结构和差异检查通过。无 HCU、完整 checkpoint 或远程服务，未证明实际专家加载、native 内部执行、Graph 或接受率恢复。浏览器 host 不可用，截图/交互/窄屏布局未验收。


## 2026-12-02 EPD E 端多图打包、融合 ViT 与分桶 Graph 迁移

- 输入与前置提交：按用户要求先提交当前共享专家融合、LightOp product-rounding、DeepEP producer event/dispatcher 生命周期、D 启动配置与回归，提交为 `5ded6ac`，提交信息只写修改内容。本轮提交前实际执行 decode CPU 23/23、mHC 生命周期 5/5、L0 和导览快照检查；原 ZIP 留在工作树。随后以该提交为 plugin 基线迁移 E 端优化，不将前置验证当成本轮 E 验收。
- 固定来源：只读提取 DAS `6122bbbeb49f3efc931405a5bbc9c590d6028db1` 的 ViT、Graph runner、模型图像方法、VisionAttention 和环境字段；没有使用 DAS 的脏 attention/MoE 改动。宿主为既有 SGLang v0.5.22 源码快照，adapter 输入 HEAD `0d30a246e54002d0b2128794e3f8678cae816afc`。来源/宿主哈希、目标文件和有意适配见 [E 优化来源清单](../plans/dsv41-encoder-optimizations-source.json)，旧 EPD manifest 保持历史快照语义。
- 模型与打包：新增 [E 端 ViT/Aligner](../hcu_sglang/multimodal/dsv41/vit.py)，仅 encoder-only 构造选用；P/D 和本地非 E 视觉模型继续使用原实现。[图像入口](../hcu_sglang/multimodal/dsv41/encoder.py) 沿既有 `get_image_feature` Hook 接入 E 专用 packed 路径，按来源 65536 patch 上限分组，单张超大图单独执行；ViT 通过 varlen 边界隔离图像，Aligner 合并投影后按图切分，预分配完整 start/rows/newline/end span 输出并保持原有 Tensor 返回合同。保留来源 IPC borrow、显式 consumer count 与 finally 释放逻辑。
- 融合与宿主适配：迁入来源 mixed-dtype RMSNorm、residual-add RMSNorm Triton、FP32 RoPE、SiluAndMul 和 Aligner 拆分投影。固定官方 VisionAttention 接受额外 kwargs 但未消费 strided-QKV 准入参数，因此在 E 专用 Attention 子类按宿主 backend 白名单补设置 `pass_strided_qkv`/`pass_strided_v`，继续调用宿主实际构造与 forward，不全局替换其他模型的 VisionAttention。源注释与 docstring 保留，不新增生成标记、来源说明或 lint 抑制。
- Graph 生命周期：新增 [ViT 分桶 Graph runner](../hcu_sglang/multimodal/dsv41/vit_graph.py)，按图片数及 padded patch 数匹配，padding 独立成段，复用宿主 graph pool。仅权重加载后的启动预热捕获，服务路径只 replay 或 eager。当前 plugin 的 E `load_weights` 原来直接 return，会绕过模型 post-load；已补齐严格加载成功后调用 `post_load_weights`，加载失败不预热，NextN 不触发。新增 warmup key 的图像数/patch 数及 bucket 对齐检查。
- 参数与边界：[环境注册](../hcu_sglang/environ.py) 增加来源的融合开关、bucket/max patches/capacity/warmup packs，已有宿主 descriptor 保持不变。[E 启动脚本](../examples/deepseek_v41_epd/encoder.sh) 默认开启 `SGLANG_DSV41_VIT_FUSED_KERNELS=1` 与 `SGLANG_VIT_ENABLE_CUDA_GRAPH=1`，可显式设 0 回到原生算子或 eager；prefill/decode Graph backend 参数仍独立。E 准入继续 TP1/PP1；没有改 adapter、官方文件、P/D 配方、E→P hash 协议或 adaptive dispatch 行为。沿既有构造、图像入口和 post-load Hook 接入，没有新增 registry target。
- 本轮实际回归：[E CPU 专项](../tests/runtime/dsv41_encoder_cpu.py) 11/11 通过，使用 SHA 固定的官方环境 descriptor、VisionAttention 实际构造/forward 和 RMSNorm 实际方法，昂贵 linear/通信接口及 attention 内核使用 CPU 分段参考。覆盖逐图与 packed 对照、改第二图不影响第一图、奇数 grid padding、BF16 residual 舍入顺序、完整 span、IPC 异常释放、分组上限、同 bucket 变输入/边界和未捕获形状 eager 回退。提交前 `5ded6ac` 的真实图像入口在同一双图用例失败：期望一次 packed 调用，实际两次；迁移后通过。既有 [EPD CPU](../tests/runtime/dsv41_epd_cpu.py) 19/19 通过，并补充 E 构造、加载成功/失败及 NextN 的 warmup 时序断言。
- 设备与服务限制：新增 [设备回归入口](../tests/runtime/dsv41_encoder_gpu.py)，显式 `HCU_PLUGIN_RUN_GPU_TESTS=1` 后验证 residual norm、strided RoPE 和变输入/边界 Graph；本机无 HCU，此次 3 项全部 skip，不能记作 GPU 通过。未执行 Triton/HIP 设备编译、LightOp 数学、完整宿主加插件加载、真实 ViT 权重、E→P 传输、CP8/DSPARK 图像请求及性能。missing-embedding 异常的 adaptive dispatch 合同仍单独待处理，不能由本次 E 优化认定修复。
- 交付与证据：本轮新代码留在工作树，未提交、推送或部署；证据位于 ignored `artifacts/epd-encoder-optimization-20261202/`。只更新本开发记录与生成导览，不新增其他 Markdown 或修改 Skill。浏览器 inventory 本次再次返回 `The browser access host is unavailable`，实际截图、交互与窄屏验收受阻，不以 CPU/DOM 检查代替。最终 L0 通过（679 个 Python、8 个 Skill），运行时结构/轻量导入与 spawn 6/6 通过，9 处本条相对链接/锚点、文档 fence、E Bash 语法、导览重建/快照与差异空白检查通过。导览工具回归 6 项中 5 项通过，1 项因 Windows 缺少创建 symlink 权限报 WinError 1314，未记为全绿；没有修改权限或测试。未改工具，不扩大到全仓工具 unittest。检查结果在同目录验证报告保存。


## 2026-12-03 EPD ViT Graph 捕获流预热修复

- 输入与现场：用户提供 E 端 11:11:28 日志，打印 bucket=256/max_patches=8192/capacity=24 及 warmup packs 后出现 `operation not permitted when stream is capturing (900)`，位置为 hipBLASLt `hipblaslt.cpp:202`。当前 plugin HEAD 为 `5ded6ac`，E 优化在既有脏工作树中；没有完整 Python/native traceback、DTK/Torch wheel 哈希或可访问的远程进程。保留原有修改和 ZIP，不清理其他仓库或现场服务。
- 已确认的代码缺口与推断：旧 `vit_graph._capture` 在调用方当前流 eager 预热一次，随后未给 `torch.cuda.graph` 指定 stream。PyTorch 的 graph 上下文默认切入内部 side stream，当前流预热不保证捕获流的 BLAS handle/workspace 已初始化。真实机制与现场 hipBLASLt 捕获错误相符，但缺设备复现，不能认定已证明是唯一根因。参考 PyTorch 官方 [CUDA Graph 预热说明](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs) 及 [graph stream 参数](https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html)。此前新增的 Graph GPU 用例只有 RoPE/norm，没有 GEMM，未覆盖这类 BLAS 初始化边界。
- 修改范围：仅调整 [ViT Graph runner](../hcu_sglang/multimodal/dsv41/vit_graph.py) 的捕获准备，复用宿主 `get_or_create_global_graph_capture_stream`，捕获流先等待调用流，在同一捕获流上显式初始化 `current_blas_handle`、执行三次完整 eager forward，再于 capture 外同步；`torch.cuda.graph` 显式传同一 stream，完成后调用流等待捕获流，再 replay。保留 global capture error mode、原生 GEMM、融合算子、分桶和 padding 语义，不以 relaxed capture 或全局改 BLAS 后端绕过错误。
- 回归与证据：[CPU 专项](../tests/runtime/dsv41_encoder_cpu.py) 新增带独立调用流/隐式流/捕获流的 BLAS 懒初始化夹具，执行真实 `_capture`；修改前复现 `BLAS initialization not permitted when stream is capturing`，修改后验证三次预热、BLAS 初始化均在同一 capture stream 且位于 capture 外，双向 stream wait 与调用流恢复通过。E CPU 12/12、既有 EPD 19/19 通过。更新 [GPU 回归](../tests/runtime/dsv41_encoder_gpu.py)，让 bucket Graph 实际执行两次 BF16 Linear/GEMM，再改变输入、RoPE 和分段边界重放；本机没有 HCU，3 个 opt-in GPU 用例 skip，不能记作设备通过。
- 交付与未验证项：只更新开发记录及生成导览，不修改其他 Markdown、Skill、adapter、官方或启动默认值，不提交/推送/部署。原始待迁移来源清单不改写成全量当前性声明，新增本次有意差异与目标 hash。证据在 ignored `artifacts/vit-capture-stream-20261203/`。缺设备数值、真实 hipBLASLt/ViT Graph capture、完整权重与 E→P 服务验证；需要同步 runner 后完整重启 E，在相同配方下确认出现 captured/warmed-up 日志再做图像请求。诊断可显式设置 `SGLANG_VIT_ENABLE_CUDA_GRAPH=0`，保留 packed/fused E 功能，但它不是原 Graph 配方验收。浏览器访问主机在本会话前次 inventory 已不可用，本次未重新操作 UI，实际导览截图、交互与窄屏未验收。

- 本次最终检查：L0（679 Python、8 Skill）、导览 build/`--check`、差异空白检查和本条 3 处相对链接检查通过。未改工具，未重跑全仓工具 unittest；GPU opt-in 3 项仅收集并 skip。本次只修复已确认的流预热覆盖缺口，现场卡住是否解除仍需原设备复验。

## 2026-12-03 EPD 图像隔离与视觉专家路由修复

- 基线和范围。以 `9a1b08a`、plugin HEAD `5ded6ac` 及已有 ViT 优化工作树为对照，使用本机官方 SGLang 0.5.22 源码快照和 adapter HEAD `0d30a246e54002d0b2128794e3f8678cae816afc` 核对接口。改动涉及 E 端 ViT、P 端视觉 top-k 和共享的 expert ID 后处理，以及两组 CPU 回归。在已有 Hook 和启动配方上生效，未提交或部署。
- E 端隔离。官方 SDPA 通过显式掩码或 `cu_seqlens` 确定图像边界，插件传入的 `forward_metadata` 未被它消费。[ViT](../hcu_sglang/multimodal/dsv41/vit.py) 识别构造后实际选中的 attention backend，只为消费该分段元数据的 Triton、AITER、FA3、FA4 启用多图 attention 和分桶 Graph。SDPA 等其余 backend 由现有 attention 实现逐图 eager 编码，按原顺序拼接供 Aligner 使用。
- P 端路由。[LightOp 视觉 top-k](../hcu_sglang/multimodal/dsv41/vl_routing.py) 统一调用既有路由后处理。[MegaMoE 的 EPLB 映射](../hcu_sglang/layers/moe/topk_source.py) 将已附加的共享专家列暂时取出，让负载求解、映射和统计只接收路由专家 ID。映射完成后恢复共享列，由既有逻辑分配本 rank 的共享专家 slot，最后清空 padding 行。
- CPU 验证。修复前，真实官方 SDPA 在小型双图模型中产生与逐图结果不一致的特征。真实 MegaMoE 调用链在缩减的 CPU 夹具中将逻辑 ID 直接传给 dispatcher，接回后处理后又暴露共享占位 ID 256 超出长度为 256 的映射表。两处修复后，E CPU 13/13、decode CPU 24/24、EPD CPU 19/19 通过。路由用例替换了 LightOp 内核和最终派发，保留真实分支与后处理，覆盖非恒等 EP8 映射、带或不带共享专家、路由统计和 padding。EPD 的 Pillow、FastAPI、HTTPX 和 orjson 依赖安装在临时测试目录。
- 未验证项。本机为 CPU Torch，未执行 HCU 上的 ViT Graph、LightOp 数学、完整官方与 adapter 加载、EP8/RDMA、真实请求 logits 或 MMMU 重测。发布后按原配方重启 E、P，检查实际的 E attention backend、E→P span 和 P 首个命中 VL 分支的 MoE 层的物理专家 ID，再复测原样本。
- 仓库检查。L0 通过，导览已重建并执行快照检查。Chrome 检查了桌面搜索和文档跳转、390px 窄屏导航及本节渲染。GPU 专项 3 项均跳过。

## 2026-12-05 DSV4.1 EPD 与 W4A8 提交重放

- 基线使用 HYGON `upstream/proj/deepseek4.1` 的 `477f027`。将从共同祖先 `5f285d0` 派生的 `9a1b08a`、`5585cb2`、`1b49715`、`5ded6ac` 依次重放，先暂存工作区再解决冲突。
- EPD 合并到上游 P/D、CP 和权重 IPC 生命周期。Encoder-only 保留预编译短路，语言模型沿用上游权重准备。W4A8 保留 INT8 投影、低延迟专家权重布局及 compact KV gather，同时沿用上游 FP8 路径。DSPARK VP 与专家位置映射接入上游路由，Engram、mHC 和 BF16 转置权重复用上游入口。DeepEP 在一次 dispatch/combine 内保持同一 dispatcher。
- Windows CPU 回归使用本机固定 SGLang 0.5.22 源码。EPD 19 项、Decode 23 项、Decode 优化 13 项、DSPARK 上下文与加载 9 项、mHC 生命周期 5 项通过。仓库单测 136 项中 5 项失败、7 项报错、13 项跳过，HYGON 基线在同一主机复现相同结果，涉及 Windows 路径、文件权限与 SGLang 运行时依赖。
- HCU 实机、CUDA Graph 数值对齐、Mooncake 跨节点 EPD 和压测数据待验证。

## 2026-12-09 DeepSeek V4.1 Prefill 默认加载视觉塔

带视觉权重的 V4.1 checkpoint 在 HCU、PP1、DeepEP 的 Prefill 服务中默认加载本地视觉塔。支持 CP1 和交错 CP，图像 embedding 沿既有入口在 CP 切分前生成。

显式设置 `--language-model-only` 可保持纯文本部署。EPD 模式的 Encoder 负责视觉编码，`--language-only` Prefill 接收图像 embedding。Decode 保持纯文本权重配置。

容器内 SGLang 0.5.22 的 EPD CPU 专项通过 20 项及 13 个子用例，覆盖默认 Prefill 构造、CP 限制、Decode、纯文本覆盖和 EPD 角色。L0 与差异空白检查通过。完整 P/D 图像推理的验证单独记录。

## 2026-12-09 DeepSeek V4.1 视觉路由的静态专家映射

`e72e722` 在 DeepGEMM + DeepEP normal、EP8 和交错 CP8 的 PD 服务上完成 900 题 MMMU 验证集评测，答对 1 题。875 题触及 2,048 token 上限，897 题没有提取到最终答案，900 个请求均成功返回。

Prefill 从静态负载文件计算专家布局。按日志里的 EP8 和 `auto` EPLB 参数复算，40 层均重排，15,360 个物理槽位中有 15,315 个发生变化。含图 batch 的视觉 Top-K 原先仅在 MegaMoE 路径应用物理映射。DeepEP 调用遗漏了已有的 `ExpertLocationDispatchInfo`，并引用已安装 SGLang 的视觉函数，因此会拿逻辑 ID 去派发。

[MoE 调用点](../hcu_sglang/models/deepseek/deepseek_v2/methods/moe.py)将已有的 dispatch info 传给[视觉 Top-K](../hcu_sglang/multimodal/dsv41/vl_routing.py)。[共用后处理](../hcu_sglang/layers/moe/topk_source.py)完成专家映射和统计，已附加的共享专家列绕过路由专家映射表，padding 仍按后端要求标记。

[Decode CPU 回归](../tests/runtime/dsv41_decode_cpu.py)从 DeepEP `forward_deepep` 入口验证文字行、图像行和 padding 行。旧版本调用旧视觉函数，单独检查路由时两个有效行返回了错误专家 ID。修复后 25 项测试和 40 个子用例通过。

PD 实机验证确认 8 个 CP rank 均使用插件视觉 Top-K 和静态映射信息。相同红蓝图请求均返回正确颜色并正常结束。沿用原模型、MMMU 900 题、并发 8、seed 42 和 2,048 token 输出上限，正确数从 1 题提高到 421 题，准确率由 0.11% 提高到 46.78%。触及上限的题数由 875 降到 461，未提取到最终答案的题数由 897 降到 460。评测无请求错误，Prefill 日志无 VMFault。

从修复后触及 2,048 token 上限的题目中选取 12 道进行同题抽测。将上限升至 8,192 后，4 题给出正确答案，8 题仍触及上限。本次 8,192 token 结果覆盖该抽测子集。

## GLM-5.3-Flash Channel FP8 的 Prefill 单批次重叠

r23 的 E1/P8/D4 TCP 实验在宿主上额外挂载了两份 MoE 补丁。Plugin 已在 HCU 上为 MoE 初始化保留物理后端判定，避免触发 NVIDIA SM90 限制。本次在同一注册入口回移上游 main #81 的 DeepEP normal 二维保护。通过 0.5.22 的 dispatch format 识别宿主和插件的 normal 输出。二维 token 张量跳过 combine/down GEMM overlap 参数，非法 normal 维度报错，其他 dispatch 格式委托宿主。

CPU 回归覆盖 HCU Hook 注册、二维 normal、非法 normal 维度和 low-latency 委托。历史真实请求依赖宿主挂载补丁，当前组合的 P 端 warmup、各 rank 调用链和 Graph 仍待实机验证。

## GLM-5.3 Flash FP8 KPool 预填充与单图兼容

Plugin PR #138 在 `3b4d9b3` 上修复普通 `EXTEND` 的分发、legacy
GLM-5-Next processor 初始化和 TopK 源码行尾。宿主源码基线为
SGLang v0.5.22 `baa9befa`。

528 字节 FP8 KPool4 使用原有模型、量化和页布局门控。未启用 LightOp
decode gather 时，普通 EXTEND 的 `flashmla_auto` 在元数据构造前选定 RAGGED
`flashmla_sparse`，覆盖 KV/Q 比值低于 512 和达到或超过 512 的批次。
D 和 IFB CP1 继续沿用 LightOp gather。此路径调用 FlashMLA wrapper，以
`-1` 将 2051 列补到 2112 并使用 `topk_length=None`，保留历史选中项及
最多三个 live tail。HCU FlashMLA `master-aicc` 本地源码快照 `07ceff18`
中的 D512 H64 sparse 路径使用 64 列分块，其他 HCU sparse 头数使用
通用入口时要求 128 列对齐。wrapper 接受 `-1` 并将
可选长度和 sink 传给原生入口。

有 prefix 时，RAGGED ID 指向按本 rank 请求顺序展开的 KV，物理槽通过
`page_table_1_flattened` 交给宿主通用反量化。每 128 个 FP8 元素使用
一个 FP32 scale，输出 512 维 BF16。无 prefix 时使用汇聚后的新 K。
CP rank 跳过没有本地 Q 的请求时，按元数据选取该 rank 对应的新 K 行。
CPU 回归执行元数据、分发、padding 和 MTP seed 槽转换，并用替身记录
FlashMLA 和 LightOp 入参。

Transformers 5.12.1 和 5.19.0 均已用实装 CPU 依赖构建单图及图像加视频
processor。视频模块对可选文档常量做缺省处理，组合类允许缺省视频组件，
并继续校验非空组件类型。TopK 源码仅清理 PR 新增或替换行的八处 CRLF。

独立审查返工以 `638b421` 为起点。CP-v2 的 attention 元数据与长度 padding
使用同一门控，跟随 eager runner 的 `is_cp_active`。在阈值为 32 的 CP8
冷请求上，16 token 的各 rank 都保留因果长度 1 到 16。35 token 的批次
按实际 interleave 分片。GLM-5-Next 的 CP 分片由 eager runner
负责。关闭 CP-v2 时，普通 GLM 入口保留整批 Q，元数据与长度 padding
也保留整批。CPU 测试执行锁定宿主的 `_execute_extend`，由模型入口收到的
token 行数构造 Q，在 CP8 的八个模拟 rank 上逐行检查 16 个有效长度。
由模型自行分片的 legacy 路径仍使用原整除条件。
短请求和长请求的 KPool indexer 均向普通 sparse 消费者返回索引张量。
零行张量可以补成全 `-1`，`None` 用于无需生成索引的调用，未作为
普通 sparse 输入处理。

单图 processor 保存时跳过缺省的视频组件。两版 Transformers 都通过实际
`save_pretrained` 与本地重载，图像输出逐元素一致。配置视频组件时，保存和
重载均保留视频配置及类型校验。随包和内置组件可独立选择本地类或对应
Auto 加载器。两版均对单图及带视频配置验证了按组件覆盖 `do_resize`、
`resample`、`fps` 和 tokenizer 参数，也验证了注册 AutoProcessor 后的
源码导出及从保存目录加载。快速图像与视频类的直接缩放和 pad 前缩放均传入
`resample`，两版的 bicubic 输出与 torchvision 参考逐元素一致。外部
checkpoint 的图像兼容适配继续用于其原有入口。

旧式目录中的视频配置独立于图像配置查找。加载顺序为 `processor_config.json`
内嵌视频、`video_preprocessor_config.json`、明确声明视频组件的共享
`preprocessor_config.json`。两版实装测试覆盖本地目录和离线 Hub 快照中的
分文件及共享布局，并确认单图目录仍保留 `video_processor=None`。媒体参数
使用实际组件类和独立组件配置筛选。Qwen2VL 独立图像配置在关闭缩放、覆盖
`patch_size=28` 时，56×56 图像得到 `image_grid_thw=[[1,2,2]]` 和
`pixel_values.shape=(4,4704)`。在线 Hub 下载未在本机复验。

独立 processor、服务端和 Encoder 共用媒体加载器。Transformers Auto 类解析
checkpoint 的 `auto_map`、`trust_remote_code` 与模型类型，随包兼容类只处理无
对应 `auto_map` 的随包类名。随包类在首次构造前合入适用覆盖值，Auto 路径把
覆盖值交给组件原生加载流程。标准 tokenizer 覆盖与未消费的平铺参数仍传给
tokenizer，其中也保护实际 tokenizer 类声明的参数和模型特殊 token。两版
Transformers 均验证 tokenizer 配置中的 BERT 类和 encoder-decoder 的 encoder
映射能保留同名媒体覆盖下的 `tokenize_chinese_chars=False`，编码结果为
`中文 → [5]`。Tokenizer 配置声明本地 BERT 与远端映射时，关闭远端代码
信任的 Qwen2 配置仍以 BERT 保护覆盖参数，两版实测结果均为 `[5]`。
模型配置里的 `AutoTokenizer` 映射不参与此选类。覆盖参数保护使用
原生 `AutoConfig` 或其 `PreTrainedConfig` 回退解析出的实际配置，
两版的版本化配置和可信 `AutoConfig` 用例均保留 BERT 的 `中文 → [5]`。

配置解析前排除媒体独占的覆盖。获准的动态配置和 checkpoint 使用的自定义
注册配置分别从原生的 `from_pretrained` 和 `from_dict` 入口发现加载字段。
本地配置遵循宿主的模型类型重映射，并保留 `from_dict` 对已有配置属性的覆盖。
参数归属优先使用实际类与父类的加载签名。注册配置额外考虑
`from_dict` 收到的现有属性、配置文件键及 `attribute_map`。自定义
加载器的源码检查限于字面量键、简单字典副本、局部覆盖和允许缺参的
隔离断言。带字面量键的 `dict.update()` 与下标赋值都视为局部覆盖。
转发最多检查六层，只跟踪可静态定位的辅助函数、类方法和 `super()`。
显式通过 `__func__` 转发的类方法按实际接收类检查签名。更复杂的自定义
参数可用分域 kwargs 明确归属。

两版 Transformers 均以原生 tokenizer 对照直载和独立进程离线重载。
BERT 仍将 `中文` 编为 `[5]`，MarkupLM 对 `/div[123]` 的下标限制为 64。
媒体独占的 `fps`、`size` 和 `max_width` 在重新保存时保持与 tokenizer
配置隔离。离线重载核对导出的 Python 源码与 Git 提交逐字节一致。

每次发现新增共用字段并刷新配置后，按新配置重新选择 tokenizer。
先用无交互的本地候选完成可做的配置刷新，再决定是否需要动态 tokenizer
授权。动态 `AutoConfig` 与 `AutoTokenizer` 各自作信任决定，每次加载各至多
询问一次。两版直载及离线导出回归覆盖一次配置询问后得到 BERT
`中文 → [5]`，以及辅助函数同时读取两项覆盖后选中 MarkupLM，将
`/div[123]` 的下标限制为 64。双版也验证了本地注册配置读取宽度 64，以及
通过绑定的父加载器与简单映射副本保留预算 17。
5.12.1 保留向动态配置传递
`mistral_format` 的行为，5.19.0 使用原生强制 Mistral 入口。
Qwen3.5 GGUF 最小文件按原生元数据选类，5.19.0 实测 `a → [0]`。
GGUF 预查沿用原生缓存定位参数。离线对照覆盖 5.12.1 仅在指定
commit 缓存中的 GGUF，以及使用 dataset 代码仓和独立代码 revision
的动态 tokenizer。
5.19.0 的配置和词表使用
同一份已解析的 tokenizer revision。真实 encoder-decoder 配置只解包一层。
空子配置兼容回退要求 encoder 和 decoder 均为对象或 null。可用
`image_processor_kwargs`、`video_processor_kwargs`、
`tokenizer_kwargs` 指定参数归属，分域值优先于同名平铺值。旧 `backend=pil`
和 `backend=torchvision` 仍选择图像后端，`backend=tokenizers` 传给 tokenizer。
`image_backend` 与 `video_backend` 分别设置对应的媒体后端。分域子目录、
revision 和显式配置文件在媒体选类前生效。显式文件名（含标准名）优先于
内嵌配置，省略文件名时沿用内嵌优先。显式视频文件缺失时省略可选视频
组件，已有文件无效时报告文件名。服务端保留宿主
tokenizer、后端校验和 checkpoint 插值适配。两版均通过组件类名省略时的
Qwen2VL 像素输出及视频 `fps` 回归。专用视频文件存在但包含 `null`、其他非对象
值或无效 JSON 时，加载报错并给出文件名。Encoder hook 以宿主依赖替身和真实
媒体组件验证，尚未运行完整服务。

分目录部署中，非空旧式 GLM 内嵌图像和视频配置省略类名时，可选用随包默认类。
媒体目录显式声明其他模型类型时，继续由 Transformers 推断。配置文件读取在
服务端、Encoder 和独立加载间共用。两条 hook 和直接加载遇到已有但损坏的顶层
`processor_config.json` 会报告文件名，文件缺失的对照仍可从独立配置加载。
服务端在同一 checkpoint 使用 `subfolder` 探测模型类型，显式分离的模型目录
使用自身根目录。Encoder 宿主传入的目录已经定位到模型或 tokenizer。
GLM 服务端将分域选择的 tokenizer revision 同时传给宿主与 Hugging Face，
无需缓存 `main` 即可按 SHA 加载。宿主返回后应用显式清理空格设置，模板回退
使用 tokenizer 的同一快照和子目录。非 GLM 路径仍以原参数委派给
宿主。已用锁定宿主函数和真实 Qwen2VL 组件验证同目录的 `subfolder` 加载。

目标 GLM CP P/D 配置 hook 显式将 prefill graph 设为 `DISABLED`。
锁定宿主的 `bcg.py` 在 interleave 分支只接纳 `dsv4`，目标 DSA CP8
走 eager。将来若启用该 graph，pooled indexer 桥仍需核对按整批新增
token 数校验的 CP-local 行数，并验证同址换输入重放。容器实装
FlashMLA 与 LightOp ABI、八个 P rank 的完整 profile、性能和端到端精度
仍待设备验证。

## GLM-5.3-Flash FP8 的 TileLang mHC COv5 兼容

在 `3d402a64` 的 native mHC pre/post hook 上接入 Adapter `39719885`
之后新增的 TileLang 兼容桥。现有 AITER 开关启用后，兼容桥核对 residual
所在卡为 `gfx938`、已加载的 `libgalaxyhip.so.5.2.26365.2328-0599bcb4`
返回 HIP 版本 `70226365`，以及 TileLang 选择 HCU/AICC 源码编译路径。
命中时各 worker 首次记录 COv5 启用日志。`HCU_MHC_UNFUSE` 继续由 Adapter
原有逻辑处理。关闭现有 AITER 开关时，hook 继续调用下游原函数。

Pre 与 post 使用独立的 TileLang JIT 对象，split-K 工厂也有独立缓存。
`-mcode-object-version=5` 先合入 `tl.device_compile_flags`，随显式配置参与
磁盘键生成。其他入口共享的 AITER JIT 对象及其预热结果保持原有作用域。

验收范围为两仓 L0 与 PR 门禁，以及 DTK 26.10 单卡 `S=6/48/512` 的
native pre/post 调用、COv5 ELF ABI 3 和 PyTorch 输出对照。非 split-K
pre、共享内存 post、真实模型请求、全 rank profile、Graph 换输入重放、
性能及端到端精度另行验证。

## 2026-12-09 GLM-5.3 Flash FP8 同步 release/sglang_v0.5.22

在 `12b60ba` 上先提交空 attention 批次处理与 IFB initial seed 槽位局部化改动（`e244a32`，覆盖 [forward_batch.py](../hcu_sglang/forward_batch.py)、[current_dsa/backend.py](../hcu_sglang/layers/attention/current_dsa/backend.py)、[kda_backend.py](../hcu_sglang/layers/attention/linear/kda_backend.py)、[index_share.py](../hcu_sglang/models/deepseek/deepseek_nextn/methods/index_share.py) 与 [model.py](../hcu_sglang/models/deepseek/deepseek_nextn/methods/model.py)），再合并 `upstream/release/sglang_v0.5.22`（`4fecdc9`），保留共同祖先 `3d402a6`。

- 合并 [environ.py](../hcu_sglang/environ.py) 中上游新增开关与本地 GLM-5.3 / Flash FP8 环境变量并去除重复键；[batch_overlap.py](../hcu_sglang/batch_overlap.py) 保留上游按 `initialize_moe_config` 作用域的 HCU 判定、DeepSeek V4.1 overlap hooks 与量化/非 3D 保护，同时合并本地 DeepEP normal 二维校验与早退，保持单次 hook 注册并同步对应单测。
- [prefill.py](../hcu_sglang/disagg/prefill.py) 采用上游 `d859b4b` 的 `all_reduce_bootstrap_vote` 投票与重叠传输轮询，保留将本地前端入队标记折叠进同一次投票的合并逻辑、pause 边界与最多两个在途批次限制，避免叠加两套批合并等待；[forward_batch.py](../hcu_sglang/forward_batch.py) 采用上游 `agree_pd_hidden_capture_layers` 共识，同时保留多节点或显式 `SGLANG_PD_HIDDEN_POOL_TOKENS` 的 CP 一致性入口及非填充 token 数计算修复。
- [glm53_decode.py](../hcu_sglang/layers/glm53_decode.py) 与 [fp8_linear.py](../hcu_sglang/layers/quantization/fp8_linear.py) 保留 GLM skinny FP8 GEMM 优先、上游 `fallback` 参数及填充行裁剪；[topk_source.py](../hcu_sglang/layers/moe/topk_source.py) 统一为 LF 行尾并基于 `7d11ad2` 的融合重排路径合并本地 `SGLANG_HCU_DEEPEP_HIP_PAD_MASK` 门控。
- 合并并去重排序 [hcu_source_alignment_targets.json](../tests/contracts/hcu_source_alignment_targets.json)，补充本轮开发记录并基于上游基准重建 [architecture.html](../architecture.html)。

本轮本地验证覆盖 `ci/l0_gate.py`、`tools/build_migration_plan.py --check`、`tools/build_guide.py --check`、全量离线单元测试（macOS 无 HCU/SGLang 运行时环境的基线跳过/缺依赖项除外）以及同版本质量/合规/安全门禁。实机 GPU 推理、各 rank 调用链核对、CUDA Graph 同址换输入重放与端到端精度待在 HCU 节点复验。
## 2026-12-09 Qwen4-35B 线性 VERIFY attention 融合

以 `release/sglang_v0.5.22` 的 `4fecdc9` 为基线，在 [Qwen4 attention Hook](../hcu_sglang/models/qwen/qwen4_verify_attention.py) 接入此前 BW47 实测的三个阶段。目标仅为 Qwen4-35B-A3B BF16，在 gfx936 单流、TP2、非分离式部署、NHD FP8 E5M2 主 KV 与 BF16 QSA 缓存下运行 EAGLE topk=1 的线性 VERIFY Graph。当前接线支持每请求等长 4–16 行。配置或张量布局不匹配时，调用已注册的原 attention 实现。

1. 在 ModelRunner 分配 KV 池后，把每个符合条件的 attention 层已按 TP 加载的 QKVG 和复制的 QSA 索引 QK 权重打包成 BF16 `[5248, 2048]`。原 Parameter 保留各自的加载器，并通过切片与打包矩阵共享存储。VERIFY 用一次 GEMM 生成 `[M,5248]`。
2. [前处理融合](../hcu_sglang/kernels/attention/qwen4_attention_prep.py)从投影读入 split、RMSNorm 和 MRoPE 的输入，完成主 KV FP4 模拟量化、E5M2 直写，以及索引 Q、pending ring 和压缩索引 K 更新。
3. [QSA selector](../hcu_sglang/kernels/attention/qwen4_qsa_selector.py)对更新后的索引 K 做打分、确定性 TopK、展开与越界掩码。小 `M` 走按 K 页分块的 Triton 打分和后处理两个 kernel，同页的四个查询共享 K。大 `M` 走 Triton 单 kernel。稀疏 attention 沿用原后端消费已写好的 KV。

历史 BW47 算子测试固定投影输入。201 个约 4K 前缀小 `M` 形状共 27,054,741 个索引与确定性 FA 加掩码逐位一致。合并投影在已有 checkpoint 抽样中主 QKVG 逐位一致，索引 QK 有 580 / 2,232,320 个 BF16 元素变化。发布版 FA 默认的组顺序随运行可变。整模生成、接受率和服务性能需要与发布版及确定性 FA 分别对照。

本次 Windows L0 通过。CPU 专项覆盖模型范围、回退和缓存写入顺序。全量 unittest 与同机基线有相同的 2 项失败和 64 项错误。HCU 入口对照使用独立进程。

BW47 gfx936 在核心 1500 MHz、HBM 1800 MHz 的独立进程中验证了 B1×4 和 B32×4。入口对照检查了真实合并 GEMM、前处理及 selector 在 eager 与 Graph replay 下的输出，以及原地修改 hidden states 后再次 replay。原生算子链对照使用同一份投影，在两个形状下核对 Q、Gate、主 KV、QSA ring、压缩 K 和最终索引。待验证项为完整 TP2 服务的生成和端到端吞吐。

## Qwen4-35B VERIFY 主 KV 页表跨层复用

基于 `68b755b`。同一次目标 VERIFY forward 中，第一个命中融合的全注意力层把主 KV 页表生成并入现有 Triton QSA selector，后续全注意力层复用同一页表及 Graph 行号。候选沿用 `req_to_token[requests.long(), ::64] // 64` 的完整输出宽度和有符号向下整除。73,728 上下文的验收配方分别有 1,154 列主 KV 页表和 1,152 列 QSA 页表。候选继续传递原来的 1,152 列页表给 QSA 打分。首层在 Graph replay 中重写主 KV 页表，随后同流的稀疏 attention 读取。目标范围沿用已有的 Qwen4-35B-A3B BF16、gfx936、TP2、单流、NHD E5M2 与线性 VERIFY 限制。

[GPU 对拍与计时](../tests/runtime/qwen4_verify_pages_gpu.py)比较候选和原路径的全部页表元素、QSA 索引及原生 FP8 sparse attention 的 BF16 输出位型。用例覆盖重复请求、Graph 原地更新输入、长上下文和尾页、负槽位、全 padding 与全掩码。计时包含 10 层 selector 和页表读写，B32 对应的 128 行另测含稀疏 attention 的整段。

bw46 gfx936 单卡定频验证使用 1,500 MHz 核心和 1,800 MHz HBM，先预热再配对测量 13 组 Graph replay。4、32、96、128、192 行各通过四类 eager 与 Graph 对拍。128 行验证了包含原生 FP8 稀疏 attention 的十层 BF16 输出位型。128 行的 selector 加页表处理十层合计从 855.88 µs 降至 694.72 µs，13 组配对均缩短 160.40–162.46 µs。含真实 FP8 attention 的合成链也完成配对计时。完整模型服务的 VERIFY trace 和吞吐未在本轮重测。原始样本保留在 bw46 实验目录的 `outputs/formal.json`。测试结束后恢复测试卡自动调频并释放。

基于 `eda8448` 修复页表写入的越界处理。写主 KV 页表的单 kernel 和 grouped selector launch 均显式启用现有设备端断言。越界请求行跳过写入，合法负索引仍按原规则从表尾索引。主机侧验证了两条 selector 仅在生成主 KV 页表时显式启用断言。CPU 专项 15 项通过，1 项因本机缺少 PyTorch 跳过。[gfx936 回放回归](../tests/runtime/qwen4_qsa_selector.py)加入正负越界用例，先比对合法页表，再原地改写请求编号并回放同一张 Graph。该设备端回归待在 gfx936 执行。

## 2026-12-10 Qwen4-35B VERIFY MoE 路由五合一

本次能力开发使用 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)，基线为 `release/sglang_v0.5.22` 的 `4fecdc99`。运行时实现位于 `hcu_sglang/kernels/moe/qwen4_verify_routing.py` 和 `hcu_sglang/layers/moe/qwen4_verify.py`。Qwen4 FFN Hook 识别 TARGET_VERIFY，原 Qwen2 routed-expert 入口在计算 gate 后生成标准 TopK 输出。标准 dispatch、combine、shared expert 和 TP 归约仍由 SGLang 调用。W16A16 消费端复用 AITER 原有的两次 ASM GEMM、激活和专家聚合函数。

- 通过 [配置开关](configuration.md) `SGLANG_HCU_QWEN4_VERIFY_MOE_FUSION=1` 启用。范围为 gfx936、TP2、EP1、DP1、CP1、BF16、256 专家、TopK 8、每请求 4 token、BS1–64，排序 tile 为 16。要求已启用 Lightop Softmax TopK 和 AITER W16A16，使用经验证的 Lightop `g4ba1b6` 和 AITER `g1de16f` 构建。
- 按五段选择 kernel。BS1 的排序 CTA 独立计算元数据。BS2–19 使用形状桶位图。BS20–32 按 32 条路由分组计算位置。BS33–64 使用按实际形状编译的位图。归一化沿用 Lightop 的 FP32 树形求和和舍入，适用有限 BF16 logits。
- Full Graph 的 warmup 初始化独占计数器和位图，每张 Graph 实例持有其工作区，同一张图的不同流分别持有工作区。停用时调用既有 Hook 链。未匹配的形状、非 VERIFY、重映射、LoRA、非 ASM 或非支持的 Graph 路径进入原流程。
- BW47 gfx936，核心/HBM 1500/1800 MHz。以本次提交中的生产 Triton 入口运行 64 档 × 10 类输入 × eager/Graph，完成 1,280 项逐位对拍。代表 BS1/16/32/64 的 Graph 路由中位延迟分别为 5.79/8.21/10.22/13.29 µs。设备计数器和输出布局按实际加载的代码对象检查。仓库测试与集成结果见本次 PR 的验证记录。
- 集成校验使用第 26 层 TP rank 1 检查点权重与合成 hidden states。9 个代表 BS 通过标准 dispatcher、既有 unquantized Hook 和实际 ASM 专家消费，1,540,096 个 BF16 元素逐位一致。BS12 的两张独立 Full Graph 共回放 16 次，1,572,864 个 BF16 元素逐位一致。完整 Graph trace 显示 gate GEMM、单次路由、GEMM1、激活、GEMM2、专家聚合。该测试使用单层集成环境，整模型生成与吞吐待测。
- 本次增加的 5 项 CPU 回归和 L0 结构门禁通过。BW47 容器全量 unittest 对照基线，两侧有相同的 6 项错误。离线导览在临时输出上完成重建和检查，仓库快照由维护流程统一刷新。
## 2026-12-10 Qwen4-35B VERIFY QSA 输出后处理

以 `release/sglang_v0.5.22` 的 `4302913` 为接入基线。[Triton 后处理](../hcu_sglang/kernels/attention/qwen4_qsa_gate.py)默认开启，设 `SGLANG_HCU_QWEN4_VERIFY_QSA_GATE_FUSION=0` 可关闭。范围为已有 Qwen4-35B-A3B BF16 TP2 融合 VERIFY attention 的 gfx936 原生 paged 路径，每 rank 1–256 行，主 KV 为 NHD E5M2。原生稀疏 attention 生成 `[M,8,256]`，插件用同一份 `[M,2051]` INT32 索引做空行规约、NaN 填充与 BF16 门控，结果原地写回并送入输出投影。只有原生 paged 分支实际执行融合后，模型层才跳过独立门控。关闭开关或未命中时走当前后处理。

每 CTA 使用 4 个 wave。按行数使用 256、1024 或 2048 个输出元素的分块。大尺寸先检查首列与尾三列，找到有效索引时跳过完整规约。其余行遍历全部索引。唯一有效索引位于尾三列时，以 CPU 完整规约作为空行判定参考，保留有效输出。融合门控以 FP32 计算并舍入到 BF16。

在 BW47 的 SGLang 0.5.22 容器复验插件入口。341 次 eager 和 Graph 比较覆盖 46,352,384 个 BF16 输出，逐位差异为 0。扫过全部 2,051 列与四种行地址对齐，并检查全部 BF16 gate 编码。[原生 paged 路径回归](../tests/runtime/qwen4_qsa_native_decode.py)通过 8 项，覆盖真实 E5M2 FA、8/32/128 行、尾三列单独有效、空行与更新输入后的 Graph replay。L0 通过。同一容器全库 427 项测试与基线有相同的 3 项失败、1 项错误和 14 项跳过。

插件入口的 BW47 gfx936 算子微基准使用 1500/1800 MHz。128 行混合输入的 Graph P50 为原四步操作 14.09 µs、初版 Triton 4.18 µs、插件 3.79 µs。每行首列均有效时，插件为 3.19 µs。4、32、128、256 行的 profiler 均确认后处理合为一次 kernel。整模型生成、端到端吞吐及推测接受率待验证。

## 2026-12-10 GLM-5.3 Flash FP8 线性变基同步与 Prefill 超时日志修复

将 GLM-5.3-Flash Channel FP8 分支线性变基至最新 `release/sglang_v0.5.22`（`a76be7a`），保留上游 `#230`、`#231`、`#233`、`#234`、`#235` 的全部改动与当前仓库 `architecture.html` 基线快照约定。同步修复 [prefill.py](../hcu_sglang/disagg/prefill.py) 在途请求超 60 秒未清理告警日志中的 `self.ps.tp_rank` 属性误用，统一改用 `get_parallel().tp_rank`，与同文件其余告警日志读取方式一致。

实际验证覆盖 HCU 节点上 GLM-5.3-Flash Channel FP8 的 IFB 8 卡调用对齐、Decode Full CUDA Graph 捕获与重放、性能对比、GSM8K 全集与 GPQA 精度验收，以及 EPD 分离（含真图多模态）功能与性能对照；本次变基与日志修复在本地完成 `ci/l0_gate.py`、`tools/build_migration_plan.py --check`、`git diff --check` 及质量/合规/安全门禁复核，未在变基后重复启动远端 GPU 服务。

## 2026-12-10 GLM-5.3 W4A8 21 笔全链路优化与 PD/CP 修复同步

以 `release/sglang_v0.5.22` 的 `61e6930` 为基线（原迁移以 `a76be7a` 起步，已先后 rebase 保留 `#236` 的 `_process_deferred_reqs` 兼容修复与 `#138` 的 GLM-5.3-Flash Channel FP8 运行时支持），将上游优化分支的 21 笔 GLM-5.3 W4A8 优化与修复同步至 `hcu_sglang`（其中组 1 `5e7c914` 与组 2 `c783b42` 已在 `0.5.22` 对齐并跳过，`PR #75` 暂不合入）。全部实现保持零 `hcu_ops` 依赖（Decode / Verify / Draft Extend 融合走纯 LightOp），并通过 HCU 与 GLM-5.3 模型开关做 opt-in 作用域隔离。

- **W4A8 MoE 与重叠**：[DeepEP W4A8 缓存复用](../hcu_sglang/layers/moe/deepep_w4a8.py)按 `(device, stream, dtype)` 复用 `gateup` 与 `down_output` masked 工作区；[MegaMoE 运行时](../hcu_sglang/layers/moe/mega_moe.py)与 [DeepSeek MoE 方法](../hcu_sglang/models/deepseek/deepseek_v2/methods/moe.py)同步 `SGLANG_HCU_W4A8_SHARED_OVERLAP`、`SGLANG_HCU_SHARED_COMBINE_OVERLAP`、`SGLANG_HCU_COMBINE_OVERLAP_SMS` 及 `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK`。
- **PD 分离与共识可靠性**：[分离工具](../hcu_sglang/disagg/utils.py)、[Prefill 队列与调度](../hcu_sglang/disagg/prefill.py)、[Decode 调度](../hcu_sglang/disagg/decode.py)、[调度混入](../hcu_sglang/disagg/scheduler.py)、[PP 协作](../hcu_sglang/disagg/pp.py)、[Mooncake 连接与传输](../hcu_sglang/disagg/mooncake.py)及 [Mooncake 传输器](../hcu_sglang/disagg/transport_mooncake.py)同步 Gloo 队列对齐 `consensus_align_queue_items` / `all_reduce_cpu_flags`、两阶段 bootstrap 预留回滚提交、`kv_write_done_event` 与 `source_event` 流水线传递、NextN 草稿窄 D2H 拷贝、`SGLANG_DISAGG_CP0_ONLY_AUX`、`SGLANG_DISAGG_STREAM_DSA_INDEX_K` 与 `can_omit_final_dsa_state`。
- **LayerSplit 页表去重与直写**：[DSA 层切分缓存池](../hcu_sglang/mem_cache/dsa_cache_layer_split.py)与 [FP8 KV 生产者](../hcu_sglang/layers/attention/current_dsa/glm53_fp8_kv_producer.py)同步历史页优先的固定形状紧凑页表 `_compact_main_kv_pages` 与 `SGLANG_GLM_PREFILL_PACKED_KV_DIRECT_STORE`，并同步更新 [DSA 计划回归](../tests/runtime/dsa_plan_fix.py)对 `all_page_ids` 的紧凑顺序预期。
- **Ragged TopK v2 与纯 LightOp 融合**：[TopK v2 内核](../hcu_sglang/jit_overlay/csrc/deepseek_v4/topk_v2.cuh)、[TopK 实现头](../hcu_sglang/jit_overlay/include/sgl_kernel/deepseek_v4/topk_impl.cuh)、[DSA TopK 封装](../hcu_sglang/layers/attention/dsa_topk.py)与 [Indexer](../hcu_sglang/layers/attention/current_dsa/indexer.py)补齐 `topk_transform_ragged_hcu` 与 `D_out` 对齐；[路由后处理](../hcu_sglang/layers/moe/topk_source.py)、[GLM-5.3 Decode 融合](../hcu_sglang/layers/glm53_decode.py)、[RoPE 封装](../hcu_sglang/layers/rotary.py)、[INT8 量化方案](../hcu_sglang/layers/quantization/compressed_int8.py)、[W4A8 量化方案](../hcu_sglang/layers/quantization/slimquant_w4a8.py)、[DeepSeek MLP 方法](../hcu_sglang/models/deepseek/deepseek_v2/methods/mlp.py)、[DeepSeek Attention 方法](../hcu_sglang/models/deepseek/deepseek_v2/methods/attention.py)及[环境变量表](../hcu_sglang/environ.py)同步 `moe_fused_gate` 动态 `num_token_non_padded` 探测、`SGLANG_GLM_INT8_NORM_QUANT` / `SGLANG_GLM_INT8_SILU_QUANT`、`SGLANG_HCU_ROPE_MAX_THREADS` 与默认 `SGLANG_LIGHTOP_FUSION_PHASES="verify,draft_decode,draft_extend"`。
- **Prefill CP 瘦身与分段规划**：新增 [Prefill CP 瘦身](../hcu_sglang/glm53_prefill_cp.py)与 [草稿尾行规划](../hcu_sglang/draft_prefill_plan.py)并在 [插件入口](../hcu_sglang/__init__.py)注册；联动 [CP 运行时](../hcu_sglang/cp_runtime.py)、[Prefill 输出](../hcu_sglang/prefill_output.py)、[准入拆分](../hcu_sglang/prefill_admission.py)及 [NextN 模型方法](../hcu_sglang/models/deepseek/deepseek_nextn/methods/model.py)启用 `SGLANG_HCU_PREFILL_CP_SHARDED_EAGLE`、`SGLANG_PREFILL_SKIP_INTERMEDIATE_LM_HEAD`、`SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS` 与 `SGLANG_PREFILL_MIN_SPLIT_TOKENS` / `SGLANG_PREFILL_TAIL_ABSORB_SLACK`。

当前完成本机 Python 3.12 环境下的 `ci/l0_gate.py`、`ruff`、`py_compile`、`git diff --check`、共识契约测试、HCU 模拟 Hook 注册与 `GenerationBatchResult` dataclass 字段检验，以及对应 CPU 单元测试。HCU `0.5.22` 容器内的超节点 1P8/1D16 与 3P1D 端到端实机推理、CUDA Graph 重放及数据集精度门禁待上机验证。
## 2026-12-07 MiniMax-M3 分批迁入：02-fp8-ifb

MiniMax swiglu-oai 的 alpha/beta/clamp 与 channel-FP8 scale 成对接入 DeepEP；保留上游 GLM53、MORI 和 W4A8 分支。legacy 默认保留，modern 为显式 A/B。支持 FP8 sparse attention、标定 KV 存储及模型 scale 加载。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/01-compat-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

来源 AST 合同按原 Python 3.10/3.11 表示比较；Python 3.12+ 仅剔除新增的空 `type_params` 字段，非空泛型参数仍参与比较。原 source commit/blob/SHA256 与全部符号哈希保持不变。已确认 FP8 KV 两个符号在该归一化后与固定来源哈希一致。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 34 tests in 0.532s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：03-cp-prefill

query-sharded zigzag CP 打包 KV gather 和查询 metadata；page128 的 gfx938 FlashMLA 为显式启用，依赖外部兼容 wheel。沿用上游 varlen 公共入口，补独立 Q descale，不引入被提前返回覆盖的重复分支。draft window 元数据与此 backend 成套交付。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/02-fp8-ifb-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 17 tests in 0.033s; OK (skipped=1)`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：04-grouped-verify

gfx938、MiniMax、64/4 heads、topk1、FP8 KV、page64/128 且 DCP1 时准入 grouped split-KV；其他输入保留当前基线。预算参数独立配置，不扩大到其他模型。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/03-cp-prefill-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 7 tests in 0.012s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：05-eagle3

direct FP8 LM-head Top1、worker/Graph 输出字段和 multi-query scoring 成套注册；关闭时委托有效 original，VP wrapper 与 Top1 互斥。acceptance 诊断默认关闭，仅限 Graph-off 定位，不能用于正式性能或精度。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/04-grouped-verify-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 11 tests in 0.043s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：06-router-gemv

默认关闭的 gfx938 BF16 router GEMV，按形状和设备准入；不符合时保留模型 router。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/05-eagle3-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 3 tests in 0.003s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：07-qkv-fusion

主 QKV 与 index 投影融合并接通 MiniMax QK norm 路由；保留已拒绝的 rotary cache dtype 实验为未启用状态。默认开启仅作用于实现的窄合同。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/06-router-gemv-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 11 tests in 0.015s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：08-prefill-indexer

长 prefill indexer 显式开启，score 配置和 TopK provider 严格校验；Triton/AITER 与 compact score 由 typed env 管理。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/07-qkv-fusion-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 5 tests in 0.006s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 分批迁入：09-prefill-sync

调度行从 gather+broadcast 改为单次 all_gather；通信参与者和行布局保持原契约。作为共享调度变化独立评审，不能用 IFB 历史性能证明 PD 传输通过。

本批以 `release/sglang_v0.5.22` 为目标，基础 plugin SHA `1ac774818c7c9e5115ad6fbad24e27f6d1b72ece`；本地验证组合使用 official `baa9befa381511cd4d56f83980951e5a45fffc6d` 与同期 adapter。前置分支：`m3/08-prefill-indexer-20261207`。由 hcu-plugin-dev Skill 整理，关闭路径保留当前有效 original。

验证范围：本批 L0 与定向 CPU 合同；GPU/变输入 Graph、整模精度及三轮性能需单独记录。迁入前的历史性能不视为新基点验收。正式上游 PR 在前置批次 squash 合入后，基于实际合入 SHA 整理。

本批实际检查（nmz26，既有 `sglang_0.5.22_ycy_minimaxm3`，Python 3.12）：L0 通过；定向 CPU `Ran 7 tests in 9.765s; OK`。完整 unittest 在基础 release 与最终组合均为 332 项、5 errors、17 skips，错误名称一致，主要涉及隐藏 GPU/provider 导入。


## 2026-12-07 MiniMax-M3 非 PD 验证补齐

本批基于功能批次 09，独立保留此前分批提交。plugin 仅修改测试、测试入口与文档；
adapter 另将 native extend 的正常选择日志降为 INFO，计算逻辑不变。
不含 PD 批次 10。复现入口、固定版本
与验证边界见 [MiniMax-M3 非 PD 验证](minimax-m3-validation.md)。

移除 public FP8 测试对私有标记的过期假设，保留 scale/数值/变输入 Graph；
typed env 在导入和直接执行时均注册；Top1 在 capture 前显式预热。
BF16 official 参考用单阶段编译并恢复 autotuner 的配置列表与缓存，同时增加独立 dense
oracle 的变 Q Graph。routing CPU 测试显式设置 feature flags 并覆盖禁用分支。

测试入口核对实际 official、adapter、plugin 与 FlashMLA 来源，拒绝缺失 provider、
关闭必要 LightOp 条件和空选集。旧安装态 entry point 通过候选 wheel metadata
隔离，未改容器全局安装或伪造已退役接口。

本次 nmz26 / Python 3.12 实际结果：完整单元测试 400 项、14 skipped、无错误；
11 个设备模块合计 21 项通过，覆盖数值与变输入 Graph；routing CPU 7 项通过。
真实 official 插件加载器应用 852/852 Hook、错误 0。BF16 默认多阶段 Triton
参考仍有独立编译失败记录，不据此声明默认参考生产调度已修复。
整模服务及性能单独记录，短问答不代替正式模型准确率。此前批次的失败日志
与历史门禁结论原样保留，最终补证不能倒写成那些旧执行已通过。

当前组合 Channel FP8 IFB 使用 TP8 / attention DP8 / EP8、page64 FP8 KV、
full decode Graph，三组完整回答及正常 stop 检查通过。缓存 16K 的三轮
prefill（新增 4096、C1）为 2168.86–2171.33 token/s、TTFT 1886.03–1888.23 ms；
decode（输出 512、C4）为 102.88–103.16 token/s、TTFT 469.24–474.48 ms。
Graph forward 计数增加 30645，另有 15 次 decode_none，包含 seed/warmup。
服务前后源码摘要一致；服务停止后端口关闭、8 卡释放。完整 adapter 扩展门禁
仍失败，基点定向复现与独立 native Torch capture 限制见专项验证说明。

## 2026-12-10 MiniMax-M3 非 PD 组合上游候选

本轮按一次评审的方式，将原 02–09 批次迁到 plugin release
`0e6cbbfa6f23a9a974988ec1116707a3779787b2`，验证期间再同步到
`112419012d06cd39e954c79290c5e2cb3563df21`。范围包括 Channel-FP8 IFB、
query-sharded CP 与 FlashMLA prefill、page64/page128 grouped verify、EAGLE3
Top1/multi-query、router GEMV、QKV/index projection fusion、prefill indexer 与
调度行 all-gather；PD draft 批次仍不包含。共享 `__init__.py`、typed env、
Hook guard、Hook 目标合同和 DeepEP 路径保留最新上游的 GLM/Qwen/DSV 内容，
MiniMax 专用新增文件与此前验证组合逐字节一致。

验证组合使用 adapter release `8c161ec046c886d4a977d62e874a71141a7ea0a4`
上的非 PD 组合候选，official 固定
`baa9befa381511cd4d56f83980951e5a45fffc6d`，FlashMLA wheel SHA256 为
`75f3f07937a3b8a8329a2f59db209e2e52310d66425fc2c4a0cf83493a4137f8`。
nmz26 / gfx938 / Python 3.12 / Torch 2.13.0 / HIP 7.2.26365 实际结果：

- L0 通过；同步最新 release 后真实 official loader 应用 964/964 Hook，
  0 skipped、0 unapplied。
- 11 个 MiniMax GPU/Graph 模块共 21 项通过，无失败或跳过。
- prefill sync CPU 7 项通过；4 进程 Gloo 的 DP4、DP2/CP2、world reduction
  与非零全局 root subgroup 全部通过。
- 同步前完整 unittest 为 508 项、4 errors、14 skipped；同步最新 release 后为
  528 项、4 errors、16 skipped，错误集合不变。同一干净 plugin 基点定向复现
  相同四项错误：两个 GLM CP fixture 缺少 `get_parallel`、multimodal
  `current_platform` 导入失败、Mooncake 私有 helper 未定义。本组合未改这些路径。

本轮未重新运行完整模型生成、正式准确率或性能。2026-12-07 的 Channel-FP8
IFB 结果保留为历史组合证据，不作为本次最新基点的性能验收；组件通过也不
外推为 BF16/EAGLE3 整模或真实 PD 通过。

### Quality Gate 静态导入修正

组合 PR 的 Quality Gate 报告 `triton_hcu.py` 中动态注入名称为 F821。该模块
运行时会从 official `triton_backend` 复制公开 globals，因此设备回归已执行成功；
静态检查无法推断这些绑定。本次从同一 official 模块及其原依赖显式导入
`torch`、attention 类型、KV pool/write metadata 和 forward batch 类型，保持
grouped verify、AITER extend 和 official fallback 的运行逻辑不变。版权头扫描提示保留为来源
复核项：已有第三方声明继续保留，无声明的迁入文件按来源合同与验证记录审查，
不将第三方代码机械改记为 HYGON 原创。
## 2026-12-10 GLM-5.3 Flash FP8 0.5.18 对齐与评审缺陷修复

基于 `release/sglang_v0.5.22`（`61e6930`，承接 `#138`），对照 `0.5.18` 参考源码与 `#138` 评审意见完成以下收敛对齐与边界修复（零 `hcu_ops`、零新增运行时注释/`noqa`、不破坏官方非 HCU 宿主行为）：

1. **KDA TileLang Verify 与 Defer Commit 补全**
   - [kda_backend.py](../hcu_sglang/layers/attention/linear/kda_backend.py)：在 `_KdaMethods` 上补齐 `init_cuda_graph_state` 与 `_precompile_tilelang_verify` 并注册到 `KDAAttnBackend`，使用 `hcu_sglang` 自有 `kda_tilelang_verify.precompile`。
   - [kda_deferred.py](../hcu_sglang/layers/attention/linear/kda_deferred.py) 与 [mamba_pool.py](../hcu_sglang/mem_cache/mamba_pool.py)：`around_forward_raw` 刷新覆盖 `MIXED` 等非 `TARGET_VERIFY`/非 `IDLE` 前向；`initialize_pool` 与 `around_init` 校验 `use_hcu_kda_replayssm`、`SGLANG_KDA_USE_TILELANG_VERIFY`、`topk == 1` 与 `2 <= draft_tokens <= 8`。
   - [kda_hcu.py](../hcu_sglang/layers/attention/linear/kda_hcu.py)：独立开启 `SGLANG_KDA_USE_TILELANG_VERIFY=1`（未启用 Defer Commit）时同样优先走 `tilelang_target_verify_or_none(..., replayssm_pending=None)` 并在返回 `None` 时回退 Triton。
   - [server_args_hooks.py](../hcu_sglang/server_args_hooks.py)：启动解析校验 `SGLANG_KDA_REPLAYSSM_DEFER_COMMIT=1` 所需启动开关与参数约束。
2. **DSA KPool / Draft Extend / Disagg 缺陷修复**
   - [current_dsa/backend.py](../hcu_sglang/layers/attention/current_dsa/backend.py)：补记 `_hcu_kpool_fp8`，在 `null`/IFB `MIXED` 走 `flashmla_sparse` 时覆盖 64/128 列对齐填充与 `topk_length=None` 语义，禁止 `dsa_index_kpool > 1` 误开 `skip_reused_topk_sort`，并在 `init_forward_metadata` 的 eager `DRAFT_EXTEND_V2` 路径同步 64 对齐 `dsa_cache_seqlens_int32`。
   - [current_dsa/__init__.py](../hcu_sglang/layers/attention/current_dsa/__init__.py)：补充 `vp_size(args) == 1` 门控，防止提前初始化阶段漏判 VP 大小。
   - [current_dsa/indexer.py](../hcu_sglang/layers/attention/current_dsa/indexer.py)：补充 `_lightop_ragged_mqa_key` 处理 `LIGHTOP_MQA_LOGITS_BETA=1` 下的 `(T, 1, D)` key squeeze。
   - [disaggregation_glm5.py](../hcu_sglang/disaggregation_glm5.py)：补充 `dst_index` 与 `state_dim_per_tensor` / `dst_state_dim_per_tensor` 越界及 `None` 检查。
3. **多模态 `glm5next` P1 修复与策略清理**
   - [glm5_next_policy.py](../hcu_sglang/glm5_next_policy.py)：移除 `is_glm5_next_hcu` 内重复局部导入 `is_hcu`。
   - [image_processing_glm5next.py](../hcu_sglang/multimodal/glm5next/image_processing_glm5next.py)：Fast 处理器补 `patch_expand_factor = None`；慢速 `_preprocess`/`preprocess`/`get_number_of_image_patches` 补齐 `patch_expand_factor` 透传、逐图尺寸读取、`images_kwargs=None` 防护与局部 `min_image_tokens`/`max_image_tokens` 使用。
   - [video_processing_glm5next.py](../hcu_sglang/multimodal/glm5next/video_processing_glm5next.py)：修复 `sample_frames` 的 `fps<=0`/`total_frames<=0`/`target_fps`/`max_frames`/`temporal_patch_size`/空列表边界，修复时间补帧重复次数公式为 `temporal_patch_size - (patches.shape[1] % temporal_patch_size)`。
   - [processing_glm5next.py](../hcu_sglang/multimodal/glm5next/processing_glm5next.py)：补全 `Glm5nextImagesKwargs` 字段，防护 `video_metadata` / `timestamps` / `text=None` 与 `_get_num_multimodal_tokens` 共享默认字典就地修改及 `merge_size` 未初始化问题。
4. **明确暂缓项（不硬写进插件）**
   - `SGLANG_HCU_SPEC_ASYNC_SCHEDULING`（依赖 fork 内部 `FutureMap.resolve_seq_lens_cpu` 与 `Scheduler.run_batch` 帧中插桩，当前 `0.5.22` 保持 `needs_cpu_seq_lens=False`）；
   - `SGLANG_USE_HICACHE_OPTIMIZATION_KERNEL`（依赖 `adapter-das` `sgl_kernel.kvcacheio` 导出 `*_mla_lf_lf_*_hcu`）；
   - `SGLANG_DSA_KPOOL_LIGHTOP_TOPK` 独立 Hook 与 `SGLANG_ENCODER_GLM_VIDEO_DECODE_WORKERS` / `SGLANG_VLM_MAX_*_PER_VIT`（待对应官方 `0.5.22` 容器内宿主演进对齐后再核对签名启用）。

本次本地离线验证完成 `ci/l0_gate.py`、`git diff --check`、`py_compile` 与定向离线单测（含 `test_generated_source_comments.py`、`test_glm53_flash_fp8_kpool_prefill.py`、`test_glm5next_processor_compat.py` 等）；真实 HCU GPU 端到端推理与多模态视频处理待在 `0.5.22` 容器实机复验。
## 2026-12-10 Kimi-K3 W4A8 适配 SGLang 0.5.22

- **MoE 与 JIT**。DeepEP 的 masked 和 contiguous HIPC 路径分别调用 LightOp 的 SiTU 激活量化接口，传入检查点配置的 alpha 和截断值。SiLU 继续使用原有实现。HCU 编译 SiTU 时使用插件已提供的头文件。
- **权重加载**。当量化配置仅跳过融合 Q/K/V/G 投影中的 G 时，Q/K/V 按注意力 TP 分片加载 INT8 权重及逐通道尺度，G 保留浮点权重。前向按原投影顺序拼接结果。
- **KDA 与 DSPARK**。Kimi-K3 传入 beta logits。普通 prefill 中，满足 FlashKDA 条件时传原始 logits，回退到 chunk KDA 时传 sigmoid 后的 beta。Triton verify 按 token 维推进四维门控张量。HCU MLA 从投机解码运行时配置读取草稿 token 数。

服务验证使用 Kimi-K3-Channel-W4A8-INT4-W8A8-INT8、DSPARK、四节点共 16 张 HCU，以及 adapter `060260a` 和以 plugin `e0847c1` 为基线的工作树。关闭 thinking 后，开放式和限定两句话的中文公司介绍均返回完整正文，结束原因为 `stop`。四维门控和展平门控的 8-token verify 对照中，最大绝对误差由 0.15283203125 降为 0。变基后的整模型复测、HumanEval、GSM8K、MATH-500 及与 0.5.18 的精度对齐仍待验证。
## 2026-12-03：Flash SlimQuant INT4 独立增量

本候选基于 [FP8 公共基础 PR #138](https://github.com/HYGON-AI/sglang-plugin-das/pull/138) 的 `3d402a64ae16d865f1971e147cbd128747a9f69e`，从 shared 的 `db9e1c3` 提取 INT4 量化、KPool 与 NextN 接线。先以该公共基础分支为评审目标；待基础合入官方 `release/sglang_v0.5.22` 后再更新候选并调整目标。未重复引入 FP8 多模态、MHC、KDA、tokenizer 并发、Transformers 或导览工具修改；也未包含独立 MegaMoE 和 W4A8 eager prefill 优化。

运行时增量包括 SlimQuant 混合量化 metadata、权重转换及在线更新拒绝、Encode/NextN 转换前筛选、DeepEP HIPC 和 NextN W8A8 权重准备、gfx936 压缩 KPool INT8 读写与层归属，以及逻辑页、物理索引页和容量的一致计算。INT4 权重量化仍可使用 FP8 KV 缓存；共享 `deepep_fp8.py` 入口中的新增逻辑只负责识别 SlimQuant HIPC 方法，不改变 FP8 GEMM 路径。

新版 #138 的 FP8 RAGGED prefill 与 INT4 稀疏路由在同一 backend 中整合，保留既有 FP8 门控、metadata 和索引对齐；INT4 稀疏 guard 放行仅限匹配的 prefill/FlashMLA 路径，其余委托有效原实现。KPool writer/indexer 按实际池格式分派，普通池与分层池使用同一格式判定。

本轮 Python 3.12.15 的 18 项 CPU 回归通过：6 项权重筛选、5 项页策略、7 项路由和池格式选择，覆盖原有 FP8 路由及非 INT4 回退。实际源码中的 INT4 prefill guard 在 decode 和其他后端上仍会委托原 guard。L0（801 份 Python 文件、8 项 Skill）、差异空白和导览快照检查通过。FP8 metadata、top-k 与 prefill 选择、索引 padding 的四个实际方法相对 #138 保持 AST 一致。未修改工具，未重跑先前未通过的 Windows 全量测试套件。

本机缺少 Torch 等配套依赖，连接 bw47 的 SSH 被远端关闭，本轮未重跑需要真实 Torch/SGLang 的 SlimQuant metadata/review 与 FP8 Prefill 完整 CPU 用例。新分支 GPU、Graph、服务、精度和性能均待复验，历史 shared 启动结果不作为本候选验收。浏览器导览渲染、交互与窄屏布局也未验收；CLI 检查不能替代该项。


## 2026-12-10 GLM-5.3 Flash INT4 增量同步官方 FP8 基线

以已合入 #138、#237 的官方 `release/sglang_v0.5.22`（`d2f1eda`）为新基线，仅迁移原 INT4 独立提交 `4c8c1d0`。范围为 SlimQuant 混合量化 metadata 与权重转换、Encode/NextN 权重筛选、DeepEP HIPC 与 NextN W8A8 准备、gfx936 KPool INT8 读写和页容量策略。FP8 多模态、MHC、KDA 与 Transformers 文档常量兼容修复已由 #138 提供，本增量不重复提交；#237 的 LightOp、PD/CP/LayerSplit 和 TopK 等改动保留在基线，本增量不额外引入后续性能优化。

同步时保留官方 NUMA、DSPARK VP、draft prefill plan 与 GLM53 prefill CP 注册，增加 SlimQuant 注册完成标记；Hook 契约清单保留官方新增目标并补充 INT4 目标。导览快照沿用当前官方基线，候选文档的临时导览单独重建和检查。

本轮 Windows / Python 3.12.15 执行 GLM5Next 回归 78 项，其中 20 项通过、58 项因缺少真实 Transformers/torchvision 依赖跳过；通过项含 18 项 INT4 权重筛选、页策略、KPool 路由及非 INT4 回退回归，以及两项 Transformers 文档常量兼容用例。L0 结构门禁通过（1,039 份 Python 文件、8 项 Skill）。本地没有 Torch 与 HCU 运行环境，依赖真实 Torch/SGLang 的 SlimQuant metadata/review 和 FP8 prefill 用例、新基线 GPU/Graph/EPD/精度/性能未复验，历史测试不作为本次验收。

全库 unittest 在候选分支运行 440 项，有 5 项失败、45 项错误和 109 项跳过，新增 18 项 INT4 回归全部通过。官方基线对照跳过了先前长时间停滞的 `GenerationValidationTests.test_cli_preserves_raw_response_and_reports_its_hash` 工具用例，该用例在候选分支通过；其余失败与错误标识另行对照记录。新基线新增的 Mooncake `_has_external_kv_failure` 用例错误在原样官方源码中也能复现。本环境全库测试未通过。临时导览重建及快照检查通过，浏览器渲染、交互和窄屏布局未验收。

### PR #242：同步 #241、#240 后解决 KPool 对齐冲突

将 INT4 候选变基至官方 `f1f5c06`，保留 #241 的 KPool 64/128 对齐选择、FP8 prefill 门控、draft extend 对齐和 sorted-topk 限制，以及 #240 的 Kimi 改动。冲突位于 `current_dsa/backend.py` 的稀疏 FlashMLA 索引补齐段；删除 INT4 已被上游覆盖的补齐参数和调用参数，复用当前官方统一实现，保留 INT4 prefill 路由和缓存格式选择。`_forward_flashmla_sparse` 方法与此官方基线 AST 一致。重新运行 GLM5Next 回归 78 项，20 项通过、58 项因缺少真实依赖跳过；本次未重跑全库及 GPU/Graph/EPD 验证，前述全库数字仅对应上一轮基线。

### PR #242：修复 SlimQuant CPU 脚本依赖并补充独立执行证据

维护者指出 `slimquant_metadata_cpu.py` 抽取 `around_get_all_weights` 时遗漏同一全局命名空间中的 `_select_glm5next_weights`。`slimquant_review_cpu.py` 开头通过 `runpy` 执行 metadata 脚本，因此也在此前置步骤失败。本次在抽取 converter 前，将真实 helper 抽入同一 namespace，不使用空实现替代权重筛选；源码读取显式采用 UTF-8。

Windows / Python 3.12.15 / CPU Torch `2.6.0+cpu`，配合已有 SGLang 0.5.22 源码快照独立执行两脚本。旧版先复现 `_select_glm5next_weights` 的 `NameError`（退出码 1）；修复后 metadata 和 review 均退出 0。metadata 覆盖混合量化 metadata、名称 mapper、原生 INT8 构造、ignore 规则、MTP/HIPC 选择与加载转换；review 覆盖旧权重修复后输出从 4 变为 1、权重/scale 两种顺序、专家保留、缺失配对拒绝、实际源码 Hook 接线与在线更新修改前拒绝。这里使用真实 CPU Torch 运算，并从 SGLang 源码抽取方法、装配受控 stub；没有运行整套 SGLang 服务或 GPU 算子。

新增 `tests/test_slimquant_cpu_entrypoints.py`，使两个脚本的独立执行进入 unittest discovery；缺少 Torch 或 `SGLANG_SOURCE_ROOT` 时明确跳过。先前全库 440/422 统计未包含这两个 runtime 脚本；两项 Transformers 文档常量兼容用例是另外两项测试，不替代 SlimQuant 验证。复现命令如下，源码路径由执行环境指定：

```bash
export SGLANG_SOURCE_ROOT=/path/to/sglang-0.5.22
python tests/runtime/slimquant_metadata_cpu.py
python tests/runtime/slimquant_review_cpu.py
python -m unittest discover -s tests -p test_slimquant_cpu_entrypoints.py -v
```

本次未重新运行全库测试或 GPU/Graph/EPD/精度/性能验收，前述历史全库数字保持原有基线边界。

新增两个入口用例在上述真实 CPU Torch 环境均通过；无 Torch 的解释器中两项均明确跳过。GLM5Next 回归 78 项仍为 20 项通过、58 项跳过，L0 通过（1,042 份 Python 文件、8 项 Skill），差异空白检查通过。
## 2026-12-10 gfx938 64 CU Prefill MoE 局部 Graph

TP8/CP8/EP8、DeepEP Normal、DeepGEMM W4A8 HIPC 支持 384 或 448 个物理专家槽位的计算 Graph。gfx938 的捕获范围为两个 grouped GEMM 和中间 SwiGLU 量化，专家路由、派发、scatter/gather 和 combine 使用原有路径。录制时比对有效专家行与 eager 输出，首次比对不一致或后续输入超出该层捕获容量时使用 eager。

纯文本请求复用 MoE 的视觉路由判定。实际使用视觉路由或在线调整专家映射的请求保留 eager。

P 端沿用 `SGLANG_HCU_DSV41_UNIFIED_PREFILL=1` 和 DeepEP Normal 参数。整段 Prefill Graph 可以保持关闭。gfx936 继续使用原有完整 MoE Graph 和 NVL 接收块配置。

完整 MoE Graph 在 gfx938 上能捕获和回放，但 3 条 32K → 1 请求中有 2 条首 token 与 eager 不同。计算 Graph 版在 8 个 rank 的 40 个层上全部通过有效行的逐位验证。同样 3 条无缓存请求的首 token 与 logprob 均与 eager 相同。

TP4 三个 32768-token 稳态 step 记录到 120 次 `hipGraphLaunch`，240 个 W4A8 grouped GEMM 通过 correlation ID 与 Graph 回放关联。TP4 step 中位数在同一节点的此次采样中为 678.65 ms（eager）和 678.25 ms（计算 Graph）。这组 trace 用于验证捕获范围，未验证吞吐提升或数据集得分。

容器内 8 项专项回归及本机 L0 检查通过。启动日志、同输入输出对照、八个 rank 的 trace 和部署前源码备份保留在启动脚本旁的 `moe_compute_graph_gfx938_20261210/`。

## 2026-12-10 对照 BW1000 的 Prefill Normal MoE Graph

对照用户提供的 `Deepseek-V4.1_prefill_deepgemm.trace.json.gz`。两份 trace 都取 CP4/TP4/EP4 的单请求 EXTEND，每步处理 32,768 个新 token。BW1000 为 80 CU，NMZ2 为 64 CU。GPU 时间按同一步的关联事件计算所有 stream 的包络，空泡为该包络中无 GPU 活动的区间。

| TP4 指标 | BW1000 | NMZ2 计算 Graph |
| --- | ---: | ---: |
| CPU EXTEND step 中位数 | 399.26 ms | 678.25 ms |
| GPU 活动包络中位数 | 613.11 ms | 677.89 ms |
| GPU 空泡中位数 | 13.54 ms | 129.75 ms |
| 每步 Graph 回放 | 21 次完整 Normal MoE | 40 次 grouped GEMM 与 SwiGLU |
| 每步尾层路径 | 19 层 Low Latency | 19 层 Normal 加计算 Graph |

BW1000 的 Normal Graph 包含固定容量派发和合并，晚层的 Low Latency 由 CPU 提交。NMZ2 的计算 Graph 保留 Normal 派发的接收行数等待。在代表步，40 次 `intranode_dispatch` 的 CPU 区间合计 278.74 ms，其中约 3.86 ms 与 GPU 空泡直接重叠。长度至少 100 µs 的空泡共 100.01 ms，其中约 94.17 ms 发生于下一次 GPU 操作尚未提交时。统计 CPU 迟发时间使用下一条 GPU 事件关联的 HIP 提交时间。

gfx938 的优化针对前 21 层，使用 `dispatch_scatter` 固定接收容量。保留正常路径的专家 256 行对齐、默认 HIPC GEMM、加权 gather 和 Normal combine。首次录制将候选的全层输出与普通 eager 输出逐位对比，各 rank 一致才保留 Graph。其余情况下保留已验证的计算 Graph 路径。

## 2026-12-10 对齐 BW1000 的全层 MoE Graph

新参考 trace `1795610998.1745725-TP-4-EP-4.trace.json.gz` 采集 BW1000 的 rank 4，跨 5 个单请求 32,768-token EXTEND step。通过 GPU 事件的 correlation ID 关联 CPU HIP 提交点，确认每步 40 次 `hipGraphLaunch`。原始文件 SHA-256 为 `73dec5a3c9b4f5af79dd14d1d3348e1b0ddb4724a74dbd2c999e0c69841acab2`。

| 每步观察项 | BW1000 新参考 | NMZ2 计算 Graph 基线 |
| --- | ---: | ---: |
| 前 21 层的 Graph | 21 个 Normal MoE Graph | 21 个专家计算 Graph |
| 尾 19 层的 Graph | 19 个 Low Latency MoE Graph | 19 个专家计算 Graph |
| 图内前段 DeepEP dispatch / combine kernel | 21 / 63 | 0 / 0 |
| 图内尾段 DeepEP dispatch / combine kernel | 38 / 38 | 0 / 0 |
| 含 Attention 和 MoE 的尾 19 层 GPU 包络中位数 | 24.96 ms | 168.75 ms |
| 尾 19 层 GPU 空闲时间中位数 | 0.81 ms | 118.65 ms |
| CPU step 中位数 | 359.28 ms | 678.25 ms |
| GPU 活动包络中位数 | 446.74 ms | 677.89 ms |
| GPU 空闲时间中位数 | 2.02 ms | 129.75 ms |

前段的 63 个 combine kernel 由每层各一个 send、barrier 和 reduce 组成。尾段的每层 dispatch 和 combine 各有两个 kernel。BW1000 每步在切入尾段时单独提交一次 `clean_low_latency_buffer`，RCCL collective 同样由 CPU 单独提交。此前的 `Deepseek-V4.1_prefill_deepgemm.trace.json.gz` 每步仅有 21 次回放，属于另一份运行记录。

gfx938 的固定容量 Normal Graph 在通信流依赖事件之前重置索引。尾段接收上限为每 rank 128 行，设备端的专家计数转为 LightOp scatter 所需的 `int32`。请求边界满足 16 行 bounded replay 时，尾层先尝试 Low Latency MoE Graph，并将首次回放结果与普通 Normal eager 逐位对比。不一致的层尝试固定容量 Normal Graph，最终保留现有计算 Graph 回退。形状 `(M,K,N)=(4096,1280,32768)` 的 gfx938 `wq_b` 另接入 LightOp 通道缩放 GEMM，单算子中位耗时 2.139 ms 降至 0.978 ms，BF16 输出逐位相同。

NMZ2 启动期间有其他任务占用 GPU 0、1，模型构建因设备显存耗尽退出。本次实机验证移至空闲的 NMZ4，沿用 CP8、EP8、64 冗余专家、相同模型及 DeepEP 扩展。NMZ4 仍为 gfx938/64 CU。P 端通过 Prefill 单端入口接收无缓存的 32K → 1 请求，8 条固定 seed 请求的首 token ID 及对应 logprob 均与 NMZ2 基线逐项相同。容器专项测试 14 项通过，仓库 L0 通过。

八个 rank 的前 21 层和尾 19 层均通过固定容量 Normal Graph 首次对拍。尾段 Low Latency Graph 与同路径的 eager 逐位一致，但与现用 Normal eager 的 BF16 输出不同，全部尾层退回已通过对拍的 Normal Graph。逐一核对八个 rank 的 5 个稳态 step。每个 rank 共 200 次 `hipGraphLaunch`，关联到 200 个 Normal DeepEP dispatch、200 个 combine 和 400 个 W4A8 GEMM。原始 trace `NMZ4_BW_ALIGN_32K-1796889735.0358915-TP-4-EP-4-EXTEND.trace.json.gz` 的 SHA-256 为 `482af12e89c5bef53a905cd306a3fc586d445c4f2e4a8859c42bebb2c3e7011f`。

| rank 4 GPU 中位数 | BW1000 参考 | NMZ2 基线 | NMZ4 优化版 |
| --- | ---: | ---: | ---: |
| 全 step 活动包络 | 446.74 ms | 677.89 ms | 547.96 ms |
| 全 step 空闲 | 2.02 ms | 129.75 ms | 8.52 ms |
| 前 21 层活动包络 | 413.00 ms | 493.87 ms | 499.83 ms |
| 尾 19 层活动包络 | 24.96 ms | 168.75 ms | 34.86 ms |

前 21 层的设备时间仍比 BW1000 多约 86.83 ms。其中按 kernel 累计的 Normal dispatch 约 60.87 ms，对照 26.80 ms，W4A8 grouped GEMM 约 80.91 ms，对照 68.20 ms。这些累计值存在跨流重叠。NMZ4 和 NMZ2 数据来自不同节点。此次覆盖 CPU/GPU trace 和 8 条请求的输出对拍，PD 端到端性能与数据集得分仍待验证。

评审后补齐两处行为。尾层固定容量 Normal Graph 在分配工作区前检查 DeepEP 的设备计数接口和可用的 LightOp scatter 或设备索引构建接口。条件缺失时沿用计算 Graph 回退，避免录图进入包含 `.item()` 的动态索引构建。普通 eager 在上行 GEMM 后释放分组输入和 scale，在量化后释放 gate-up，再按需分配 down 输出。

在 NMZ4 同一容器的独立目录中，两条针对性回归在修复前分别复现了尾层错误准入和提前分配 down。修复后 16 项 Prefill Graph 专项测试全部通过。前述整模 trace 和 8 条请求对拍来自评审修复前的运行。

重放到 release `1124190` 时，Kimi K3 的 SiTU 量化与 DSV4.1 的 Graph 改动在连续 HIPC MoE 路径上重叠。合并后共用量化入口，保留 SiTU 的 alpha 和 clamp 参数、SiLU 的 Graph 回放条件以及 eager 的中间张量释放顺序。NMZ4 容器内 DSV4.1 的 16 项专项测试和 Kimi K3 的 SiLU/SiTU 分发测试通过。扩展测试中的 4 项 SlimQuant 权重加载错误在同环境的原 release 基线上也能复现。

同步 `sglang_v0.5.22_bug` 并沿用 DSPARK、Mooncake 和 CP LayerSplit 启动时，部分 CP rank 报 `DeepSeek-V4.1 DSpark PD requires target and draft SWA state`。release 的 LayerSplit 改动将 draft cache 注册限定到最后一个 CP rank，V4.1 DSPARK 的握手则要求各 CP rank 提供 target 和 draft SWA state。修复让该模型在受支持的 PP 阶段恢复各 CP rank 的 draft state 注册，保留其他模型的 LayerSplit 注册规则。

非末位 CP rank 的 DSV4.1 DSPARK 回归用例在修复前失败，修复后 3 项 CP transfer 测试通过。NMZ2 用原 DSPARK + Mooncake P 端脚本启动并返回 HTTP 200。无缓存 32K → 1 单端采集覆盖八个 rank 和五个稳态 step，均包含 CPU 调用栈。每 rank 每 step 有 40 次 Graph 回放，关联 40 个 DeepEP dispatch、40 个 combine 和 80 个 W4A8 GEMM。TP4 的 GPU 包络中位数为 548.174 ms，全流空闲时间中位数为 9.367 ms。

本版本的 8 条请求重复执行时，首 token ID 和 logprob 全部逐项一致。对比旧 release 的记录，6 条首 token ID 一致，8 条 logprob 存在差异。此次测试覆盖 P 端的启动、首 token 和设备回放，跨版本差异的原因及真实 P/D KV 传输仍待复验。

### 2026-12-10 Mooncake 状态传输与 GSM8K 验证

P/D 服务通过健康检查后，首条跨节点请求在 P 端的 `around_send_extra` 报 `unexpected keyword argument 'dsa_chunk'`。Mooncake worker 调用状态传输时会传入该参数，GLM CP 注册的 Hook 也会收到其他模型的调用。修复在透传路径转发关键字参数，同时保留 GLM CP 对非首 rank 的 DSA 转发限制。针对性用例在修改前复现报错。修复后四项 CP transfer 测试通过，包含非 GLM 透传、GLM 首 rank 和非首 rank 的 LayerSplit 分支测试。源文件已同步到评测 checkout。

NMZ2 Prefill、NMZ8 Decode 使用同一份 W4A8 模型和原服务参数，按 `/home/Deepseek_V4.1/test/jsm8k.sh` 完成 1000 题评测。全部请求返回 HTTP 200，EvalScope 退出码为 0。GSM8K 准确率为 96.8%（968/1000），同评测配置的历史成绩为 96.9%（969/1000）。该轮耗时 6 分 11 秒，Decode 日志包含 1049 条启用 CUDA Graph 的 batch 记录，接受率中位数为 0.65。报告位于测试脚本输出目录的 `20261210-1820/eval_1210182032/20261210_182058/reports/`。

### 2026-12-10 W4A8 Prefill MoE Graph 支持多请求合批

NMZ2 的 64K → 1、并发 32、前缀命中约 90% 的 TP4 trace 中，三个 Prefill step 的请求数为 5、6、6，均处理 32768 个新 token。每个 step 进入 40 次 `maybe_forward`，随后执行 40 次 eager W4A8 MoE，Graph launch 计数为 0。原准入只接受一条 32768-token 请求，导致合批占满 chunk 时也回退。

gfx938 路径按合批的 extend token 总数及实际 CP 本地行数准入。完整块复用 4096 行 Normal Graph，多请求 bounded-replay 尾部使用独立的 128 行容量，单请求仍可使用 16 行路径。Normal Graph 按容量缓存，重放时更新设备有效行计数。首次捕获和首次遇到新的实际行数或单请求／多请求模式时，都用同一份输入与 eager 逐位对拍。任一 rank 不一致时，该容量退回 eager 结果。gfx936 保持单请求准入。

NMZ2 沿用原 `p.sh` 和 `common.sh` 重启，Decode 和 Router 继续运行。16 项 Graph 专项测试通过。实机八个 rank 各捕获 21 层完整块和 19 层尾部，尾部从 80 行切到 96 行时，逐层同输入重放与 eager 均逐位一致。最终 trace 包含三个完整 32768-token step，每 rank 每 step 有 40 次 `hipGraphLaunch`，关联 40 个 DeepEP dispatch、40 个 combine 和 80 个 W4A8 GEMM。另有一个 6656-token 的前置 step 走原回退路径。

定向复验的三轮各完成 32 条 PD 请求。修复前后跨进程随机长输入对拍的首 token 有 30/32 一致，剩余两条差异尚未归因。

沿用相同权重、`humaneval.sh` 和评测参数，各完成 164 条请求。两轮 HumanEval Pass@1 分别为 95.73%（157/164）和 95.12%（156/164），历史对照为 96.95%（159/164）。两轮共同新增失败题为 `HumanEval/103` 和 `HumanEval/106`，第二轮另有 `HumanEval/113` 语法错误。两个评测窗口的 Prefill 单步最多处理 1077 和 679 个新 token，均低于 MoE Graph 的 32768-token 准入条件。

无 profiler 的整轮压测使用 `run/test/bench_prefill_out1.sh` 的负载矩阵，覆盖 4K、50K、64K、128K 输入，输出 1 token，并发 1、2、4、8、16、32。24 组共完成 2016 条请求，长度和缓存校验全部通过。脚本副本省去本容器不支持的 `--stream-interval 5`，汇总副本按每档并发的 8 倍请求量、90% 预热前缀和 256-token 缓存页校验。原始结果和汇总保存在 `run/test/results/prefill_out1_nmz2_graphfix_20261210_200257/`。

| 输入 | 并发 32 缓存命中 | 未缓存输入 tok/s | 平均 TTFT（s） | P99 TTFT（s） |
| --- | ---: | ---: | ---: | ---: |
| 4K | 0.00% | 51879 | 2.49 | 3.69 |
| 50K | 90.00% | 53151 | 2.97 | 4.22 |
| 64K | 89.84% | 53053 | 3.83 | 5.48 |
| 128K | 89.84% | 51523 | 7.78 | 9.14 |

### 2026-12-10 gfx936 W4A8 Prefill MoE Graph 支持多请求合批

在 `SGLANG_HCU_DSV41_UNIFIED_PREFILL=1`、gfx936/80 CU、CP8/EP8 下，合批总计 32768 个新 token 时，4096 行的 CP 本地块复用 Normal Graph。第 21–39 层的合批尾块使用每 rank 128 行的 Normal arena，沿用 `dispatch_scatter`、DeepGEMM 和 `combine_gather`。短于 128 行时使用批次的设备端有效行计数屏蔽补齐行。单请求尾层仍走 16 行 Low Latency Graph。

首次捕获和首次遇到新合批行数时，用同一输入在所有 rank 对比 Graph 与 eager。任一 rank 不一致时，当前执行返回 eager 输出，后续跳过该合批形状。单请求和其他已通过对拍的形状可继续回放。尾块预留额外占用约 138 MiB/rank，不含 Graph 捕获池。

本地以 CPU 替身执行两项回归，验证合批入口、尾块边界、补齐和计数更新、形状级回退，以及单请求和 gfx938 路由。两项均在修改前复现缺失行为，修改后通过。L0 和 diff 检查通过。Windows 全量测试受 Torch 缺失和沙箱权限等问题影响，未全部通过。gfx936 实机捕获与回放、整模精度和吞吐仍待验证。

### 2026-12-11 对齐 HCU DSA `page_size` 与 `index_kpool` 覆盖规则

`hcu_sglang/server_args_hooks.py` 中的 `after_deepseek_family_overrides` 原先仅对命中 `uses_glm5_flash_fp8_kpool` 或 `uses_glm5_flash_int4_kpool` 的窄白名单设置 `page_size=256`，其余 DSA 配置统一设为 `64`。未命中白名单的 `index_kpool > 1` 场景（如非 `gfx936` INT4、BF16/非 FP8 KV 或开启 `attn_cp_size > 1` 等）会拿到 `page_size=64`，并在 `current_dsa/backend.py` 中因 `physical_page_size = model_runner.page_size // dsa_index_kpool = 16 != 64` 触发断言失败。

本次将 `after_deepseek_family_overrides` 改为与 SGLang v0.5.22 上游一致的 `64 * get_dsa_index_kpool(text_config)`（同时支持嵌套 `text_config` 与平铺 `hf_config`），并回退原 PR 在 `current_dsa/backend.py`、`current_dsa/dsa_backend_mtp_precompute.py` 与 `current_dsa/dsa_metadata_manager.py` 中拆分 `pooled_page_size` 的错误改动，保持 `physical_page_size = 64` 语义。`kpool=1` 与非 DSA 模型保持原有逻辑不变。

在隔离检出目录使用 Python 3.12.16（`glm53-ci-venv-20261112`）验证：更新后的 `tests/test_glm5next_int4_page_policy.py` 5 项 CPU 桩测试全部通过（覆盖 `kpool=4` 跨量化/架构/非 GLM DSA、`text_config` 嵌套、`kpool=1` 与非 HCU/非 DSA 边界），`tests/test_glm5next_int4_kpool_routing.py` 与 `tests/test_glm5next_weight_selection.py` 共 13 项通过，`ci/l0_gate.py` 通过（1,086 份 Python 文件、8 项 Skill、0 错误），`py_compile` 与 `git diff --check` 通过。本机无 HCU GPU 与完整 SGLang 运行环境，未覆盖白名单外 `kpool=4` 组合的实机启动与端到端推理验证。
## SGLang 0.5.22 MiniMax-H3 gfx936 回移

SGLang 负责全局、组件和角色的 attention 后端选择。Adapter 按请求保留 FA 或 FA2 标识。单独 RoPE 使用 SGLang 通用路径，DiT QK Norm + RoPE、Q/K RMSNorm 和 AdaLN 按上游融合条件运行。

MiniMax-H3 INT8 的额外优化通过下列环境变量选择，默认关闭。

| 环境变量 | 改动 |
| --- | --- |
| `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM` | 选择 Lightop INT8 GEMM |
| `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_LIGHTOP_GEMM_WHOLE` | 为符合条件的投影返回整块输出 |
| `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_AFFINE_QUANT_FUSION` | 融合 AdaLN 与符合条件的 fc1 或 dense QKV 量化 |
| `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_SWIGLU_QUANT_FUSION` | 融合 SwiGLU 与 fc2 INT8 量化 |
| `SGLANG_ENABLE_DIFFUSION_MINIMAX_H3_DIT_QKNORM_ROPE_4HEADS` | 选择 gfx936 DiT 四头 QK Norm + RoPE 路径 |

视频请求可传递 `enable_spectrum` 和 `spectrum_params`。采样参数继续使用 SGLang 的默认值。

### 2026-12-11 组合验证

SGLang 源码基线为 `baa9befa381511cd4d56f83980951e5a45fffc6d`。测试镜像
`local/minimax-h3-int8-sglang0522:gfx936-backport`（`sha256:1dcf1c570f70040e51258fe2a333d9efb0cbf8857eb568624116b84acdd64975`）
使用 DTK 26.10、gfx936、Adapter 运行时 `aedb509` 和 Plugin 运行时
`09a511c`。Plugin 负责 INT8 模型路径和 Spectrum 请求扩展，Adapter
负责已有 SGLang 后端与算子在 HCU 上的适配。关闭可选融合时回到当前
SGLang/Adapter 路径。省略 Spectrum 字段时保持上游默认。

安装态检查通过真实 diffusion registry 注册与参数透传。专项基本测试 17 项通过，
4 项 gfx936 eager 算子测试通过，覆盖 Lightop、AdaLN 和 SwiGLU。标准
T2VA、FL2VA、REF2VA 在 normal / compressed 权重上各做 11 步预热和
49 步正式生成。Spectrum 关闭和开启各六用例，共 12 个输出通过音视频解码。
关闭时，服务端 E2E 相对 1130 为 −0.34% 至 +0.55%。开启时，相对同版本关闭
Spectrum 为 −46.1% 至 −47.6%，该变化反映本组请求使用上游预测路径。

成片的 T2VA 与对应基线逐像素一致。FL2VA、REF2VA 的条件生成存在像素和音频差异，
人工对比确认输入条件与主体动作一致。单次 T2VA 正式请求 VAE Decode 比
1130 慢 2.04–2.61 秒，归因待复验。组合结果适用于本镜像的单卡服务，
尚未覆盖多卡模型生成、完整 Graph 矩阵或更大生成规格。
## 2026-12-11 FLUX.2 packed FP8 加载迁入 Plugin

在官方 SGLang 0.5.22 的 `baa9befa38` 和 HCU adapter `9d3fcee` 上，
Plugin 以已安装镜像的源码版本 `8aa0453` 为基线，新增
`multimodal_gen/loader/flux2_weights.py`。量化配置解析通过
`resolve_transformer_quant_load_spec` 的 AROUND hook 接入。原有
`TransformerLoader.load_state_dict_model` hook 为识别到的 FLUX.2 packed
FP8 export 传入权重转换 iterator，普通加载和已有 TP/SP streaming 的
上下文生命周期沿用原入口。社区 SGLang 工作树相对该上游提交零差异。

导出格式规则集中在 Plugin 的模型专属文件中。模型 config 提供 hidden
size 和 MLP 宽度，checkpoint metadata 提供 FP8 格式与 activation scheme。
QKV 拆分、scale 分发和 AdaLN 分片顺序按对应导出约定转换。已提供外部
iterator 的调用保留其 iterator。量化 metadata 与显式量化参数冲突时，
沿用官方 resolver 的拒绝行为。

等 scale 的 FP8 权重后处理也迁入 Plugin，包装 Diffusion 模块导入的
`requantize_with_max_scale`。各逻辑分片的 scale 相等时直接保留 FP8 字节，
scale 不同时调用当前有效实现。注册目标同步记录在
`tests/contracts/hcu_source_alignment_targets.json`。

本次定向回归 96 passed、40 subtests passed。新增注册及缓存别名、metadata
传递、外部 iterator 保留、scale 分派测试与 streaming loader 回归合计
21 passed、12 subtests passed。官方完整 checkpoint 转换后的 521 个张量，
与此前框架内转换结果的名称、shape、dtype 和全部字节一致。

nmz15 的 BW1100/gfx938、PyTorch 2.13.0、HIP 7.2.26365 上，纯上游
SGLang 加 adapter 与 Plugin 完成 FLUX.2 Klein 9B FP8 的
1024×1024、4 步生成，JPEG 文件与迁移前字节一致。该请求关闭 FSDP。
同配置 FLUX.2 BF16 的 JPEG 也与迁移前字节一致。四卡 Wan2.2 T2V
使用原 streaming state-dict 路径，完成 1280×720、17 帧、8 步生成，
FFmpeg 完整解码全部 17 帧。模型结束后仍记录了既有的 worker 强制清理
与 semaphore 退出警告。L0、导览构建和快照检查通过。
量化多卡与 FSDP 的完整模型加载仍待单独验证。
