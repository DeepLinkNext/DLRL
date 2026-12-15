# DLRL Hopper 基线记录

[DLRL 首页](../../README.md) · [启动指南](../../scripts/README.md) · [文档索引](../../docs/README.md)

浦江项目目录使用 `/mnt/shared-storage-user/gpfs1-agent-rl/jitao/code/DLRL`。权重、评测和断点位于 `/mnt/shared-storage-user/gpfs1-agent-rl/jitao/ckpts/DLRL`。

## 2026-11-18 首批作业

| 任务 | 分区 | RJob ID | 结果目录（相对项目输出根） |
|---|---|---|---|
| Qwen3.5-4B 数学初评 | agentp | `dlrl-qwen35-4b-math-step0-triton-17490506` | `qwen35-4b/math/step0` |
| Qwen3.5-4B 数学 verl GRPO | arch | `dlrl-qwen35-4b-math-park-79080037` | `qwen35-4b/math/verl-grpo-120` |
| Qwen3.5-4B EvalPlus 初评生成 | agentp | `dlrl-qwen35-4b-evalplus-step0-19654399` | `qwen35-4b/code/step0` |
| Intern-S1-mini 数学初评 | arch | `dlrl-intern-s1-mini-math-step0-76082263` | `intern-s1-mini/math/step0` |
| GLM-4.7-Flash 数学初评 | arch | `dlrl-glm47-flash-math-step0-77618778` | `glm47-flash/math/step0` |
| gpt-oss-20b 数学初评 | arch | `dlrl-gptoss20b-math-step0-22203661` | `gpt-oss-20b/math/step0` |
| Qwen3.5-4B LiveCodeBench v6 尾段初评生成 | arch | `dlrl-qwen35-4b-lcb-step0-23536240` | `qwen35-4b/code/step0` |

Qwen3.5-4B 初评首次作业 `dlrl-qwen35-4b-math-step0-35851575` 未生成分数。引擎尝试 JIT 编译 FlashInfer GDN，镜像默认位置没有 nvcc。重试显式使用共享 CUDA 12.8 工具链与 Triton GDN。

## 数学固定输入

- Qwen3.5-4B 起始检查点使用官方修订 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。
- DAPO-Math-17K 来自修订 `65877096c24ffa7abc4e4fa5edb95cf3413a5674`。按规范化题面去重并移除 12 个答案冲突题目，留下 16,917 道训练题和 256 道内部开发题。已检查对正式评测的精确题面重叠。
- MATH-500 来自修订 `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`，AIME 2026 来自修订 `d61f486805306e6e6b5913504c07763a99e1b112`。
- 初评和最终评测每题采样 8 次，温度 0.7，top-p 0.95，生成上限 8,192 token。每题 8 个样本的平均正确率用于估计 pass@1，按 `avg_at_8` 保存。
- 首轮数学训练使用 4 卡单机、120 个优化步。每 20 步保存用于续训的模型、优化器和训练状态，保留最近一个完整断点。训练成功后导出 `final/`，复评写入 `final_eval/summary.json`。复评成功后清理该作业的 `resume/`。

## 代码评测

EvalPlus 使用 HumanEval+ v0.1.10 和 MBPP+ v0.2.0。生成作业仅写候选解，项目使用开发机上的离线 Docker 容器做隔离判题。LiveCodeBench 与 TACO-verified 尚需完整数据和判题链路验证。

## 已核实结果

Qwen3.5-4B 的 HumanEval+ 初评为 **145/164，pass@1 88.41%**。常规 HumanEval 测试为 152/164。H200 生成已结束，EvalPlus 的 CPU 判题在离线 Docker 容器内执行。分数文件为 `qwen35-4b/code/step0/humanevalplus.summary.json`。

18:17（上海时间）核对时，Qwen3.5-4B 数学初评在运行，数学 GRPO 和其余已提交的初评在排队。调度器记录数学 GRPO 暂不可调度。GRPO 执行的是已通过 Hydra 配置解析的 120 步方案，训练和最终权重导出仍待 GPU 验证。MBPP+ 的首次判题收到 SIGKILL，已用单判题进程和 8 GiB 容器上限重试。

## 18:40 迁移到 share

已确认 5 个原 arch 作业在排队，停止后提交以下两条单机 8 卡作业。

| 作业 | RJob ID | 结果 |
|---|---|---|
| Qwen3.5-4B 数学 verl GRPO | `dlrl-qwen35-4b-math-grpo-share8-25288978` | `qwen35-4b/math/verl-grpo-120-share8` |
| 合并初评 | `dlrl-step0-evals-share8-27349084` | Intern-S1-mini、GLM-4.7-Flash、gpt-oss-20b 数学及 Qwen3.5-4B LiveCodeBench。每项 TP2，沿用各自结果目录。 |

Qwen3.5-4B 的 1 卡数学初评继续使用原作业。8 卡 GRPO 仍使用 120 步、全局 batch 16 和原评测配置。

## CARM 对齐的 8 卡 GRPO

首个 share 训练作业 `dlrl-qwen35-4b-math-grpo-share8-25288978` 在 FSDP2 封装时失败。固定的 verl checkout 对 Transformers 返回的层名集合执行了列表索引，未发生策略更新。重试作业 `dlrl-qwen35-4b-grpo-carm-share8-95394050` 显式传入 Qwen3.5 封装层列表。

重试对齐 CARM 附录 D 的 128 prompts × 8 rollout、PPO mini-batch 8、120 步、学习率 3e-6、训练生成上限 16,384 token、clip low/high 0.20/0.28。使用既定的去重数据和 step-120 检查点。前后评测共用既定的 MATH-500、AIME 2026、每题 8 次采样和 8,192 token 上限。输出目录为 `qwen35-4b/math/verl-grpo-carm-share8`。

`dlrl-qwen35-4b-grpo-carm-share8-95394050` 完成首批 rollout 后，在奖励线程中触发 Math-Verify 的信号超时实现限制。没有完成参数更新。后继作业 `dlrl-qwen35-4b-grpo-carm-int-share8-42071966` 改用 DAPO 风格的整数终局奖励，输出目录 `qwen35-4b/math/verl-grpo-carm-int-share8`。正式评测沿用 Math-Verify。训练超参沿用上面的 CARM 对齐配置。

share 合并初评已得到 gpt-oss-20b MATH-500 74.53%（2,981/4,000）与 AIME 2026 60.42%（145/240），均为每题 8 次采样的平均正确率。Qwen3.5-4B 在 LiveCodeBench v6 固定窗口为 27.43% pass@1（48/175）。

### 已核实的初评汇总

| 基座 | MATH-500（8K、avg@8） | AIME 2026（8K、avg@8） |
|---|---:|---:|
| Qwen3.5-4B | 51.25%（2050/4000） | 2.92%（7/240） |
| Intern-S1-mini | 61.05%（2442/4000） | 8.33%（20/240） |
| GLM-4.7-Flash | 73.88%（2955/4000） | 42.08%（101/240） |
| gpt-oss-20b | 74.53%（2981/4000） | 60.42%（145/240） |

AIME 2026 的 8K 截断数依次为 240、230、160、84，分母均为 240。Qwen3.5-4B 在 16K、每题 16 次采样的追加初评中为 16.67%（80/480），其中 443 条触及长度上限，37 条未截断且判对。16K 任务 `dlrl-qwen35-4b-aime-step0-16k-99830961` 已结束，尚需用最终权重按同口径复评。代码初评分数为 HumanEval+ 88.41% 和 LiveCodeBench v6 2025-01-04 至 2025-04-06 固定窗口 27.43%。

19:20 确认 `42071966` 完成第一次参数更新。step 1 的 policy loss 0.02403、梯度范数 0.39531、平均整数奖励 0.49805。step 耗时 1,322.55 秒，其中 rollout 422.47 秒、old log-prob 169.43 秒、actor 更新 729.98 秒。平均响应 12,530 token，38.57% 触及 16K 上限。实际训练启动与第一个 checkpoint 写入是两个不同的验收点。

19:26 核对固定 verl checkout 的保存顺序。FSDP 在新一次保存前执行 ensure_checkpoint_capacity，keep=1 时可能先删除上一份 actor 分片，再写新分片，之后由 trainer 写 data.pt 和更新 latest tracker。连续运行时旧步目录可能仍留 data.pt，只有带全部 8 份 model、optimizer 和 extra 分片并与 tracker 对应的一步才算完整可续训。如果恰在轮换中被中断，需要先检查完整性。checkpoint manager 的保留列表是进程内状态，发生重启后还要实查磁盘上是否出现旧的完整 checkpoint。

初评明细复核显示，Qwen3.5-4B 的 8K MATH-500 有 1,278 条自然结束且判对、772 条触及上限仍被 Math-Verify 判对。8K AIME 的 7 条判对均触及上限且未出现推理结束标记。复评应同时保留相同判分口径的分数、截断率和自然结束且判对的比例。

训练参照 [CARM 附录 D 表 3](https://arxiv.org/html/2610.02039#A4.T3) 的 GRPO Null 设置，保留组内标准差归一化和非对称 clip，使用单个运行且固定取第 120 步。论文使用 Math-Verify 训练奖励、三组 seed 及周期评测选点。DLRL 这次改用整数奖励，训练后的配对评测沿用各自初评的采样预算和判分方式。

19:41 完成 step 2（第二步约 21 分 24 秒，policy loss 0.02570），19:43 调度器仍为 Running。进度条按前两步暂估剩余约 42 小时 37 分钟，不含导出和评测。第 20 步首份续训 checkpoint、第 40 步首次轮换和训练后评测尚待实际落盘。

20:02 再核对，20:01:56 已完成 step 3，policy loss 0.01853。训练与两项初评的调度状态分别为 Running、Succeeded、Succeeded。当前按前三步速度预计训练还需约 41 小时。第 20 步前尚无完整续训 checkpoint。

## 8 卡效率核查

训练栈为 Vision-OPD 的 verl checkout `c2e345f`、FSDP2 actor、同机 vLLM 0.18.0 rollout（TP1，Triton GDN prefill），训练端 PyTorch 2.10.0+cu128、Transformers 5.14.1、FLA 0.4.2。rollout 服务是异步接口，整步的采样、旧策略 log-prob 重算和更新依次计时。

| step | 整步 s | rollout s | old log-prob s | actor update s | 平均响应 token | actor MFU（verl 估算） |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1322.55 | 422.47 | 169.43 | 729.98 | 12530 | 7.05% |
| 2 | 1283.81 | 485.42 | 129.22 | 668.50 | 15113 | 9.53% |
| 3 | 1212.55 | 415.62 | 129.13 | 667.11 | 14430 | 9.05% |

前三步每步 1,024 条响应，平均约 1,436 万生成 token，按“生成 token ÷ 整步时间 ÷ 8 卡”合并为约 1,410 token/s/GPU。策略更新与旧 log-prob 重算合计 65.3% 的整步耗时。当前实际配置为 SDPA、无序列 packing、actor 和旧 log-prob 固定单序列 micro-batch、动态 batching 关闭。按当前批量计算，每个 rank 每步各做约 128 次 actor micro-batch 和旧 log-prob forward。训练 worker 的 fast-path 警告已复核到源码，缺的是 `causal_conv1d`，训练卷积走 PyTorch，环境中仍安装 FLA。单项因素的加速幅度需要控制变量测量。

CARM 提供算法和评测配方，但其公开正文及附录没有 DLRL 这个 8×H200 配置的吞吐或步耗时。可核查的近邻包括 [verl #6660](https://github.com/verl-project/verl/pull/6660) 的 8×H100、Qwen3.5-27B、8K GRPO（215.8 s/step），以及 [verl #7833](https://github.com/verl-project/verl/pull/7833) 的 8×B200、Qwen3.5-9B、GSM8K 批处理调优实测。另有[第三方同模型 H100 报告](https://github.com/IanYHWu/verl-may-2026-async/blob/main/docs/benchmark.md#1-h100-single-node--mode-4-vs-colocate-qwen35-4b-acemath-40k)，使用 Megatron、Acemath、32 prompts、40K 响应上限。上述步耗时的工作量不同。

DLRL 的同负载效率对照保留 8×H200、起始权重、DAPO 输入顺序、128×8、16K 和 PPO mini-batch 8。优先在隔离环境验证兼容的 causal-conv1d 和 fused PPO 输出头，后续再用含 [Qwen3.5 packed-boundary 修复](https://github.com/verl-project/verl/pull/6660) 的上游版本验证去 padding、按 token 打包。两臂固定 seed，先检查固定轨迹的 log-prob、loss 和 grad norm，再比较去掉预热后的分段耗时、生成 token 吞吐和显存峰值。全流程至少重复 3 个计时步。正式作业用独立的结果目录。

已定位官方 causal-conv1d 1.7.0 的 Linux x86_64、CPython 3.12、CUDA 12、Torch 2.10、CXX11 ABI wheel，并从 GitHub Release API 取得 SHA-256。开发机下载超时，本机访问 release asset 时 TLS 中断，尚未在隔离环境装载或测得加速。未改动正在训练的环境。

通过开发机现有 `ArchSpace/bin/proxy.sh` 的 `proxy_on` 重试后，断点续传拿到 196,558,813 字节的 v1.7.0 官方 wheel，SHA-256 校验通过（`8e81f8c76435ad31aa41edc6c0c9d26de971a293b190183d2816da71547614d7`）。集群文件位于 `code/DLRL/perf-deps/`。正式训练使用的共享环境保持原样。

第 4 步耗时 1199.66 秒，actor MFU 估算 8.66%。一条 16K 响应配 Qwen3.5-4B 的 248,320 词表，单份未融合的 BF16 logits 理论上约占 7.58 GiB，不含 prompt、FP32 临时张量、反向激活及模型状态。现有日志是 PyTorch allocator 历史峰值，尚未实测各阶段物理显存和 HBM 带宽，因此不能据此判定每卡可放两条完整 16K 序列。

wheel 已通过 `pip --no-index --no-deps --target` 解包至 `code/DLRL/perf-deps/causal-conv1d-1.7.0-cu12-torch2.10/`。用现有解释器做 CPU 导入，确认 Torch 2.10.0+cu128、CUDA 12.8、CXX11 ABI 已启用，`causal_conv1d_cuda` 扩展可加载。H200 上的 forward/backward 和性能增益待实测。

21:22 确认正式作业 `42071966` 已完成 7/120 步。第 7 步于 21:19:49 结束，耗时约 19 分钟。进度条估计还需约 37 小时（训练部分）。第 20 步断点尚未生成。

## 8 卡加速试验

21:25 提交 `dlrl-qwen35-4b-grpo-perf-conv-triton-share8-d1efd`，保持同一 Qwen3.5-4B 检查点、DAPO、8 张 H200、128×8、16K、PPO mini-batch 8 和每卡 micro-batch 1。此轮同时开启 causal-conv1d 和 Triton fused PPO 输出头，衡量组合效果。作业独立快照仅补齐 Triton 输出形状并让 `save_freq=-1` 在最后一步生效。Hydra 配置已解析。短跑先做算子前向和梯度数值检查，再训练 3 步，汇总第 2、3 步的吞吐和各阶段耗时。不做评测或保存 checkpoint。结果目录 `qwen35-4b/math/verl-grpo-perf-conv-triton-share8/`。

21:26 加速作业在 8 张 H200 上 Running，GPU 前置检查通过。卷积输出及两组梯度的相对 L2 误差为 0.13%–0.37%。Triton 输出头所选 log-prob 误差 0.0054%，entropy 误差 0.020%，hidden / weight 梯度误差分别为 0.92% / 0.29%。检查使用实际模型词表、128 个合成 token 和全投影 FP32 参考，整步吞吐待训练日志。

21:41 首次短跑完成首批采样及旧策略 log-prob，策略更新前失败。Vision-OPD actor 在 vanilla GRPO 下仍把默认的 `full_logit_distillation=true` 传给 student forward，与 fused head 检查互斥。21:43 在短跑显式设为 false 后重提 `dlrl-qwen35-4b-grpo-perf-conv-triton-share8-b9ac3`，新目录 `verl-grpo-perf-conv-triton-share8-r2/`，首轮日志保留。

22:12 已核实重试作业完成第一次参数更新。首步 1279.72 s（rollout 427.63 s，old log-prob 152.17 s，actor update 699.25 s）；原正式作业首步分别为 1322.55、422.47、169.43、729.98 s。首步整步耗时约降 3.24%，响应长度 12,470 对 12,530 token，allocator 的 max_memory_allocated 从 139.85 降到 78.22 GiB（约降 44%）。两种优化同时开启，首步包含预热，尚不能对单项收益、稳定吞吐或 micro-batch 2 下结论。正式作业 21:57:27 已完成第 9 步，断点仍待第 20 步。

22:49 确认加速作业 `b9ac3` Succeeded，3 步均完成参数更新并写入 `benchmark.summary.json`。比较两次作业的第 2、3 步均值：

| 指标 | 正式作业 | causal-conv1d + Triton fused head |
|---|---:|---:|
| 整步耗时 | 1248.18 s | 1133.82 s |
| 生成 | 450.52 s | 390.25 s |
| 旧策略 log-prob | 129.18 s | 110.87 s |
| 策略更新 | 667.81 s | 632.03 s |
| 平均生成长度 | 14,771.83 | 13,442.15 |
| 端到端生成 token/s/GPU | 1,514.84 | 1,517.52 |
| PyTorch 峰值已分配 | 139.85 GiB | 78.22 GiB |

整步耗时减少 9.16%，实际生成 token 减少 9.00%，端到端生成 token 吞吐仅增加 0.18%。PyTorch 峰值已分配减少 44.07%。两次 rollout 长度不同，本次只有两个预热后计时步，未拆分两项优化各自的贡献。短跑未留下模型或优化器断点。22:44 正式作业为 11/120，首个续训断点仍待第 20 步。

## 每卡 micro-batch 2 对照

22:57 提交 `dlrl-qwen35-4b-grpo-perf-mb2-share8-53199273`。与完成的短跑 `b9ac3` 共用启动脚本、权重、输入和融合算子，只将 actor 和旧策略 log-prob 的每卡 micro-batch 从 1 提到 2，其他训练参数保持原配置。Hydra 已验证两处均为 2。输出目录 `qwen35-4b/math/verl-grpo-perf-conv-triton-share8-mb2/`。继续用第 2、3 步的实际生成 token 数和完整训练耗时计算端到端吞吐，并报告 PyTorch 峰值已分配与已保留。正式作业保持原样，并在第 20 步核对完整续训断点和 tracker。

11-18 23:17 分配到 8 张 H200，算子检查通过。解析两个正式启动日志的运行配置，仅两处 micro-batch 和结果目录有差异。11-19 00:21 短跑状态 Succeeded，完成 3 步，以下为第 2、3 步的统计。

| 指标 | micro-batch 1 | micro-batch 2 | 变化 |
|---|---:|---:|---:|
| 平均整步耗时 | 1133.82 s | 1113.13 s | −1.82% |
| 平均 rollout 耗时 | 390.25 s | 399.07 s | +2.26% |
| 平均旧策略 log-prob | 110.87 s | 105.87 s | −4.51% |
| 平均策略更新 | 632.03 s | 607.43 s | −3.89% |
| 平均生成长度 | 13,442 | 13,699 | +1.91% |
| 端到端生成 token/s/GPU | 1517.52 | 1575.31 | +3.81% |
| PyTorch 峰值已分配 | 78.22 GiB | 86.33 GiB | +8.11 GiB |
| PyTorch 峰值已保留 | 80.48 GiB | 88.79 GiB | +8.30 GiB |

短跑结果写入 `verl-grpo-perf-conv-triton-share8-mb2/benchmark.summary.json`。两组实际 rollout 长度不同，仅含两个预热后计时步。00:21 正式作业仍运行，第 20 步续训断点待验收。

### 正式作业第 20 步续训断点

11-19 01:40:23（上海时间）正式作业 `42071966` 完成 20/120 步，01:41 仍为 Running。只读检查确认 `resume/latest_checkpointed_iteration.txt` 内容为 `20`，`resume/global_step_20/` 是唯一含完整状态的步目录。rank 0–7 的 model、optimizer、extra_state 分片各 8 个且均非空，24 份分片合计 54,480,867,080 字节，另有 7,316 字节的 `data.pt`。所有 25 份 PyTorch 文件的 ZIP 目录均可读且包含序列化元数据。本次为文件结构验收。短跑结果目录也核对过，没有训练 checkpoint。

## 每卡 micro-batch 4 对照与第 40 步轮换

11-19 02:50 提交 `dlrl-qwen35-4b-grpo-perf-mb4-share8-20889892`，沿用 micro-batch 1、2 的 8×H200、原始权重、DAPO、128×8、16K、PPO mini-batch 8、causal-conv1d 和 Triton PPO 输出头。以同一启动脚本只改变两项每卡 micro-batch 为 4，计时仍用第 2、3 步，单独输出到 `verl-grpo-perf-conv-triton-share8-mb4/`。02:49 正式作业已完成 23/120，tracker 仍指向唯一完整的第 20 步续训断点。正式作业只读核对。

02:52 micro-batch 4 作业 Running，H200 算子检查通过。实际运行配置与 micro-batch 2 的差异只有 actor 与旧 log-prob 每卡 micro-batch 2→4，以及单独的输出目录。03:18 已确认首步完成，整步 1215.18 s，峰值已分配 102.69 GiB、峰值已保留 105.68 GiB。首步包含预热，第 2、3 步用于正式对照。

03:53 短跑 `20889892` 已 Succeeded，3 次策略更新完成，`benchmark.summary.json` 已落盘，结果目录没有续训断点。与前两组对比，计时均取第 2、3 步。

| 指标 | micro-batch 1 | micro-batch 2 | micro-batch 4 |
|---|---:|---:|---:|
| 平均整步耗时 | 1133.82 s | 1113.13 s | 1087.33 s |
| 平均 rollout 耗时 | 390.25 s | 399.07 s | 386.07 s |
| 平均旧策略 log-prob | 110.87 s | 105.87 s | 104.26 s |
| 平均策略更新 | 632.03 s | 607.43 s | 596.35 s |
| 平均生成长度 | 13,442 | 13,699 | 13,427 |
| 端到端生成 token/s/GPU | 1517.52 | 1575.31 | 1580.66 |
| PyTorch 峰值已分配 | 78.22 GiB | 86.33 GiB | 102.69 GiB |
| PyTorch 峰值已保留 | 80.48 GiB | 88.79 GiB | 105.71 GiB |

micro-batch 4 对 2 的归一化吞吐提高 0.34%，峰值已分配增加 16.36 GiB。03:50 的正式作业已完成 26/120，仍只有第 20 步续训断点。第 40 步轮换待验收。

### 第 40 步续训断点轮换

11-19 08:19:09（上海时间）tracker 提交并指向 `40`。09:57 只读复核，正式作业 `42071966` 运行至 44/120，`global_step_40/` 是唯一完整续训断点。8 个 rank 的 model、optimizer、extra_state 各 8 份，合计 54,480,867,080 字节，另有 7,316 字节的 `data.pt`。全部 25 个 PyTorch 文件均非空且归档目录可读。旧 `global_step_20/` 仅余 7,316 字节的 `data.pt`，其 actor 目录及模型、优化器、运行状态分片已由 verl 轮换删除。未运行恢复作业。

## 11-19 效果复核和并行基线

10:55 原始 Qwen3.5-4B verl GRPO `42071966` 在 8×H200 上已完成 47/120。训练批次平均整数奖励从第 1 步 0.498 降到第 40 步 0.0322、第 47 步 0.0049。第 40 步 actor entropy 0.0039、响应截断率 94.14%。保留原作业，单独用 step-40 做同数据的留出评测。为避免第 60 步轮换影响评测，在独立目录保留了第 40 步模型分片硬链接和模型元数据，未复制优化器和续训状态。

| 任务 | 调度 ID / 分区 |
|---|---|
| Qwen3.5-4B verl GRPO，lr 1e-6 | `77424361` / agent 8 H200 |
| Qwen3.5-4B verl REINFORCE++，Baseline 变体 | `85244889` / agent 8 H200 |
| Intern-S1-mini verl GRPO | `52731137` / agent 8 H200，前两次在模型配置、tokenizer 兼容阶段失败 |
| Qwen step-40 8K 复评 | `23076791` / agent 8 H200，原 share 排队作业已停。7 片完成，shard 0 遇 vLLM 端口碰撞，单卡补跑 `55620630` |
| Qwen step-40 AIME 2026 16K | `63062412` / agent 8 H200 |
| GLM-4.7-Flash slime GRPO 三轮验证 | `91664312` / agent 8 H200，官方 Docker Hub 镜像被调度器拒绝，使用内部镜像载入官方 slime v0.3.2 源码。两次旧尝试分别卡在 NumPy、SciPy 版本兼容 |
| Qwen3.5-4B 离线 DPO 偏好对生成 | `1998923` / agentp 4 H200，使用去重 DAPO 训练集中的 1,024 道题，取自然结束、可验整数答案的一正一负样本 |

新 verl 对照用相同 128×8、16K、120 步预算，学习率 `1e-6` 和 PPO mini-batch 32，每 20 步跑一次内部开发集验证；新 Qwen 两臂仅 advantage estimator 不同。正式留出分数仍取固定 MATH-500 和 AIME 2026。11:16，step-40 的 8K 评测前 7 个分片合计 MATH-500 417/3496（约 11.93%，3420 条截断），AIME 2026 0/208（199 条截断）。

### 第 40 步留出评测完成

11:25（上海时间）8K 和 16K 均核对为 8/8 个分片，8K 单卡补跑成功，复评结束释放了 9 张 H200。评测汇总位于 `qwen35-4b/math/step40-efficacy/eval8k/summary.json` 和 `eval16k/summary.json`。

| 评测 | 同配置初评 | 原 GRPO 第 40 步 | 第 40 步触及上限 |
|---|---:|---:|---:|
| MATH-500，8K，每题 8 次 | 2050/4000（51.25%） | 449/4000（11.225%） | 3914/4000 |
| AIME 2026，8K，每题 8 次 | 7/240（2.92%） | 0/240（0%） | 229/240 |
| AIME 2026，16K，每题 16 次 | 80/480（16.67%） | 0/480（0%） | 446/480 |

留出集与训练批次奖励都显示当前原 GRPO 配置下退化。复评完成时原作业运行到 49/120，仅第 40 步有完整续训断点。第 20 步只剩数据加载器状态文件。最终结果需等训练完成并复评。

11:25 已分配 38 张 H200。32 张属于四条 verl 训练作业，4 张生成离线 DPO 偏好对，2 张运行 Intern-S2-Preview 的 SGLang 数学初评（`73844694`）。新 GRPO、REINFORCE++、Intern-S1-mini 已完成开发集 step-0 验证，正确率分别为 49.22%、46.09%、40.63%。三条作业各自进入首轮训练。slime 重试 `83449216` 在构建 rollout 时因内部镜像的 SGLang `ServerArgs` 与 v0.3.2 不兼容而退出。固定版 verl 的 DAPO recipe CPU 预检也触发 reward loop 导入错误，因此这两项没有可用的 RL 更新结果。Gemma 4 E2B IT 固定修订权重继续下载。

11:30，两条 Qwen 数学对照分别完成第 1 次参数更新。GRPO 步耗时 1261.87 秒、该批平均奖励 0.5010，REINFORCE++-Baseline 为 1290.17 秒、0.5137。首步奖励来自训练集 rollout，留出集效果待复评。第 40 步 MATH-500 的 449 条判对中，443 条触及长度上限，只有 6 条自然结束且判对，初评对应数量为 1,278。

11:33，DLRL 共占 44 张 H200。除已有 38 张，三条代码初评各获 2 张。首轮三条代码作业因容器 login shell 的 profile 报错退出。改为非登录 shell 后于 `agentp` 分区重启，核对全部 Running。分别为 Intern-S1-mini `53855179`、GLM-4.7-Flash `55100139`、gpt-oss-20b `56686994`。统一使用原 EvalPlus 和 LiveCodeBench v6 固定题目、8K 生成预算，分数待生成和隔离判题。

11:41，gpt-oss-20b 代码候选生成结束并释放 2 张卡。HumanEval+ 已完成隔离判题，pass@1 为 153/164（93.29%）。MBPP+ 和 LiveCodeBench 判题已启动。

11:42，Qwen3.5-4B 的 DAPO 使用独立 verl v0.9.1 V1 同步入口，单机 8 卡、动态按组过滤、非对称 clip、token-mean 损失和 4K 超长惩罚缓冲。该作业是 3 步功能短跑，无续训断点。首轮 `14294945` 缺 TransferQueue，单独安装与核实 0.1.12 后重启 `89450862`，已确认全部 16,917 道训练题加载到 trainer，尚待策略更新。11:42 共占 50 张 H200，其中 32 张给正式训练作业、8 张给 DAPO 功能短跑、6 张给初评、4 张给离线 DPO 偏好对生成。

11:44，Gemma 4 E2B IT 固定修订全部下载完成，提交单卡 SGLang 数学初评 `30411065`。Intern-S1-mini 代码候选生成已成功并释放 2 张卡。gpt-oss-20b 的 LiveCodeBench v6 固定窗口已判题，为 95/175（54.29% pass@1）。DAPO 重试已推进到 vLLM rollout 初始化。原作业仍继续训练，最新可完整续训的断点为第 40 步。

## GSM8K 数学训练数据对照

11-19 19:34（上海时间）提交 `dlrl-qwen35-4b-grpo-gsm8k-u1024-8step-87669014`，浦江 `share` 分区单节点 8×H200。检查到该分区有空闲整节点。起始权重为原始 Qwen3.5-4B，verl 版本固定在 `c2e345fcab10c806ba83e2ec6e1e246d73e7aba2`。以 `77424361` 的低学习率 GRPO 为对照，沿用 FSDP2/vLLM、`lr=1e-6`、128×8、PPO mini-batch 32、每卡 micro-batch 1、16K 训练响应上限、整数奖励、DAPO 开发集及原有 checkpoint 配置。本次限 8 步，验收和输出路径独立。

GSM8K `main` 固定修订 `2c868b8af0ba15693ce607396871eb07802efab1`。对全量 7,473 道 train 题做规范化文本核对，对 GSM8K test、MATH-500、AIME 2026 和 DAPO dev 的精确重叠为 0。固定种子 427，对合格训练题均匀无放回抽取 1,024 题，Parquet SHA-256 为 `7439d16b9ebbbcb6e630542ea4d1ee5c578511064bbe23adc0853355921143d1`。监督标签只取 `####` 后的整数，不给模型参考推导。

同一作业内依次完成初评、训练、最终权重导出和训后复评。GSM8K test 全部 1,319 题、MATH-500 和 AIME 2026 都用每题 8 次、8K、温度 0.7、top-p 0.95，AIME 另跑每题 16 次、16K 的匹配复评。8K 评测同时记截断、自然结束且判对和组内对错混合数。完成后比较写入 `qwen35-4b/math/verl-grpo-gsm8k-uniform1024-8steps/comparison.json`，只保留最终模型权重和评测产物。

19:35 获配单节点 8×H200。20:08 两套初评均确认 8/8 分片并完成汇总。

| 留出评测 | GSM8K 对照的训练前得分 | 触及响应长度上限 |
|---|---:|---:|
| GSM8K test，8K | 89.07%（9,399/10,552） | 2,070/10,552 |
| MATH-500，8K | 51.48%（2,059/4,000） | 2,364/4,000 |
| AIME 2026，8K | 2.08%（5/240） | 240/240 |
| AIME 2026，16K | 15.63%（75/480） | 442/480 |

GSM8K test 的 1,319 道题中，303 道在 8 次 rollout 里有对有错。训后比较使用本作业的初评数值。

20:07 训练配置已解析并载入 1,024 道 GSM8K 训练题，全数通过长度过滤，训练 dataloader 共 8 个 batch。20:31 确认完成第 1/8 次策略更新，整步 1,092 秒，actor 梯度范数 0.533，首批 GSM8K 平均训练奖励 0.8027，平均生成 4,548 token，10.94% 触及 16K 训练上限。首步训练奖励不是留出集分数。作业仍 Running，完成第 8 步后同作业自动进入训后复评。

## 其他框架的独立 Conda 环境

11-19 20:59（上海时间）已在浦江共享环境根目录创建 `dlrl-nemo-rl-v080`（Python 3.13.14）和 `dlrl-slime-v032-cu129`（Python 3.12.16）。CPU 准备过程未写入原 verl 环境或训练作业目录。

- NeMo RL 使用 v0.8.0 commit `5e012b45e8206bc293c4882abe5c205e5c6e2d09` 和原版 `uv.lock`，已拉取该 tag 对应的 Automodel、Gym 和 Megatron-Bridge 子模块。基于同一个 Conda Python 建立 driver 与分别锁定的 AutoModel、vLLM worker 环境，预热 Gemma 4 E2B IT 官方 DAPO 配方所需的 HF 数据集。通过项目专用 XDG 配置解决内部 uv 索引中 setuptools 版本过旧的问题。CPU 日志在项目 `frameworks/nemo-conda-build.log`。
- slime 使用 v0.3.2 的官方 `build_conda.sh` 安装和补丁顺序，改为向独立 Conda prefix 安装。SGLang `0b3bb0cbe31873994c9f989fddfe2f87ca839fdd`、Megatron-LM `1dcf0dafa884ad52ffb243625717a3471643e087`；已缓存 cu129 的 PyTorch 2.11 wheel，CUDA 12.9 组件正在安装。CPU 日志在 `frameworks/slime-conda-build.log`。
- GPU 初步验收组合为 Gemma 4 E2B IT + NeMo RL + DAPO 和 GLM-4.7-Flash + slime + GRPO，各 8 卡三步功能短跑。独立启动器已存放在项目目录，等待依赖构建和导入预检。

21:12，slime 独立环境的 CUDA 12.9.86 编译器通过 `sm_90` 源文件编译。Conda 安装编译器和头文件，CUDA 运行库按上游 wheel 版本安装，避免重复下载整套 toolkit。NeMo RL 的锁定依赖和 slime 的 SGLang 依赖安装在 CPU 端继续执行。两边尚未到框架导入预检，GPU 短跑未提交。

### 11-19 夜间环境预检和 GSM8K 复评

22:05 确认 GPFS2 环境目录写入返回磁盘配额错误。两套 Conda 基础环境按原显式包清单离线重建到 `code/DLRL/frameworks/envs/`（GPFS1），GPFS2 原 prefix 和既有训练作业均保留。两条短跑启动器已改为读取 GPFS1 prefix。

slime 的 SGLang Rust 扩展经独立 Cargo 镜像和缓存构建成功。GPFS1 已验证同版 PyTorch 2.11.0+cu129 安装完成；`sglang-kernel` 0.4.4+cu129 与 `sgl-deep-gemm` 0.1.4+cu129 两个 wheel 已按官方索引 SHA-256 核验并从本地续装。NeMo RL 的 GPFS1 构建已解析原锁文件，等待原 GPFS2 构建手里的下载锁；另外从锁文件 URL 按分片下载并核验尚缺的大 wheel。两套构建日志位于 `frameworks/slime-conda-gpfs1-build.log` 和 `frameworks/nemo-conda-gpfs1-build.log`。

22:32，GSM8K 对照 `87669014` 完成 8/8 步。step-8 tracker 和 `training.done` 落盘，最后权重已通过导出并进入复评。22:43 只读汇总已完成的 8 个分片，MATH-500 8K 2059/4000 → 2248/4000（+4.725 个百分点），自然结束且正确 1289 → 1567。AIME 2026 8K 仍 5/240，两次各 240 条触及上限；GSM8K test 和 AIME 16K 仍待复评完成。

22:57 全部复评完成。RJob 已确认 `Succeeded`，`comparison.json`、`complete.done` 和最终 `model.safetensors` 已落盘，续训目录已由作业自动清理。

| 留出评测 | 训练前 | 训练后 | 变化（百分点） |
|---|---:|---:|---:|
| GSM8K test，avg@8，8K | 89.07%（9,399/10,552） | 91.95%（9,703/10,552） | +2.88 |
| MATH-500，avg@8，8K | 51.48%（2,059/4,000） | 56.20%（2,248/4,000） | +4.73 |
| AIME 2026，avg@8，8K | 2.08%（5/240） | 2.08%（5/240） | 0.00 |
| AIME 2026，avg@16，16K | 15.63%（75/480） | 22.08%（106/480） | +6.46 |

GSM8K test 触及上限的生成由 2,070 增至 2,432，自然结束且判对的生成由 8,152 降至 7,763。AIME 16K 触及上限的生成由 442 降至 415，自然结束且判对的生成由 38 增至 65。

NeMo RL driver 已按原 `uv.lock` 安装，CPU 上离线验证了 Gemma 4 配置和 tokenizer。分别为 AutoModel policy 和同步 vLLM rollout 预装从锁文件提取并按 SHA-256 核验的 wheel。slime 已装入匹配的 CUDA 12.9 库、SGLang kernel、DeepGEMM、FlashAttention 2 和 FLA。重新安装 SGLang 要求的 tilelang 0.1.11 与 apache-tvm-ffi 0.1.11 后，给原生扩展编译器补入 NVIDIA wheel 所带的 CUDA 头文件路径。

23:11 原开发节点的 GPFS1 sshfs 返回 `Transport endpoint is not connected`。独立 CPU worker 能正常读取同一项目目录，23:15 从已下载的数据和依赖继续构建两套 Conda 环境。GPU 作业只做状态和产物核验。

23:48 slime CPU 预检通过，确认 SGLang `ServerArgs` 为 dataclass，Megatron Core、Transformer Engine、Apex 和 DeepEP 可导入。CUDA 12.9 Profiler API 取自 NVIDIA 发布归档，DeepEP 构建使用同容器镜像的 Mellanox RDMA 开发头。23:49 在 `share` 提交 8×H200、3 步的 GLM-4.7-Flash GRPO 作业 `dlrl-glm47-slime-grpo-conda-smoke-83307279`，输出目录为 `glm47-flash/math/slime-v032-conda-gpfs1-grpo-smoke`，等待训练日志确认优化器更新。

11-20 00:16，NeMo RL 离线 CPU 预检通过。官方锁文件的 AutoModel 与同步 vLLM worker 已就绪，FlashAttention 2.8.1 从锁定源包针对 Hopper 构建。Transformer Engine 和 DeepEP 的动态依赖检查仅剩 CPU 节点不提供的 `libcuda.so.1`，GPU 启动器会在训练前实际导入 AutoModel 和 Transformer Engine。00:17 在 `share` 提交 8×H200、3 步的 Gemma 4 E2B IT DAPO 作业 `dlrl-gemma4-e2b-nemo-dapo-conda-smoke-52966523`，输出目录为 `gemma4-e2b-it/math/nemo-rl-v080-conda-gpfs1-dapo-smoke`。

11-20 00:46，两条短跑均为 `Inqueue`，没有 GPU 分配和优化器更新记录。`share` 最多单节点空 4 卡，`agent` 最多单节点空 6 卡，其他已核对的分区也没有满足单节点 8 卡的资源。两条短跑留在队列中。

## GSM8K 全局 batch 64 与 32 对照

11-20 10:49 在浦江 `arch` 分区提交两条单节点 8×H200 短跑。两组都从原始 Qwen3.5-4B 权重开始，共用原均匀抽样 Parquet 的前 512 道题。新 Parquet 的 SHA-256 为 `3a39c92a38b26f2c8a83507007421fee78019ad54f6d88c12b3d288757097a0f`。每题采样 8 次，每组共 4,096 条训练 rollout。沿用 verl 提交 `c2e345fcab10c806ba83e2ec6e1e246d73e7aba2`、PPO mini-batch 32、每卡 micro-batch 1 和原奖励及长度设置。复用 `87669014` 的同基模初评，训练后执行相同的 GSM8K test、MATH-500 和 AIME 2026 评测。

| 全局题数/步 | 训练步数 | RJob ID | 初次核验 |
|---|---:|---|---|
| 64 | 8 | `dlrl-qwen35-4b-gsm8k-u512-bsz64-8step-77587683` | Inqueue |
| 32 | 16 | `dlrl-qwen35-4b-gsm8k-u512-bsz32-16step-78905170` | Inqueue |

11-20 13:27 核对，两条 RJob 均为 `Succeeded`，并输出最终评测对照。batch 64 在 11:10:09 完成第 1 步，actor 梯度范数 0.72736，随后完成 8/8 步。batch 32 在 11:06:19 完成第 1 步，actor 梯度范数 0.52115，随后完成 16/16 步。

| 全局 batch | 题数 / 步数 | 训练循环耗时 | H200 卡时 | GSM8K test 8K | MATH-500 8K | AIME 2026 8K | AIME 2026 16K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1,024 / 8 | 2:19:19 | 18.58 | 9,703/10,552 | 2,248/4,000 | 5/240 | 106/480 |
| 64 | 512 / 8 | 1:18:42 | 10.49 | 9,684/10,552 | 2,131/4,000 | 4/240 | 95/480 |
| 32 | 512 / 16 | 1:32:34 | 12.34 | 9,895/10,552 | 2,183/4,000 | 4/240 | 90/480 |

三组的初评正确数依次为 9,399、2,059、5 和 75。训练循环耗时取 verl 的最终进度日志，卡时为该耗时乘 8 张 H200，不含初评、训练前初始化、导出或训后复评。batch 64 和 32 是等训练样本预算对照，batch 128 的题数和 rollout 均为两倍。batch 64 较 batch 32 少用 15.0% 训练卡时，GSM8K test、MATH-500 和 AIME 16K 分别提升 2.70、1.80 和 4.17 个百分点。batch 32 的 GSM8K test 得分为三组最高，8K 下自然结束且判对的样本从 8,152 增至 9,120，触及上限的样本从 2,070 降至 1,144。AIME 8K 的所有生成都触及上限。

11-20 13:39 在 `arch` 提交 batch 32 的 8 步补跑 `dlrl-qwen35-4b-gsm8k-u256-bsz32-8step-86898313`，申请单节点 8×H200。沿用 16 步作业的原始 Qwen3.5-4B、verl 提交、512 题训练文件和采样配置，从头训练并限定为前 8 个训练批次，预算为 256 道题及 2,048 条 rollout。复用同基模初评，按相同口径评测 GSM8K test、MATH-500 和 AIME 2026。输出目录为 `qwen35-4b/math/verl-grpo-gsm8k-first256-bsz32-8steps`，首查状态为 `Inqueue`。

13:41 已分配单节点 8×H200，Hydra 确认全局 batch 32、总步数 8。13:56:08 完成首步参数更新，actor 梯度范数 0.57221。14:40 完成 8/8 步，训练循环耗时 51 分 25 秒，为 6.86 H200 卡时。14:40:25 日志记录最终权重导出，随后进入复评。14:54 浦江 aTrust 登出后只读连接断开，训后分数待重新连接核验。

11-24 复核，RJob 为 `Succeeded`，11-20 15:12:58 已输出全部训后分数。核对输出目录存在 `comparison.json`、`complete.done` 和 `final/model.safetensors`，续训目录已清理。

| 留出评测 | 训练前 | 训练后 | 变化（百分点） |
|---|---:|---:|---:|
| GSM8K test，avg@8，8K | 89.07%（9,399/10,552） | 87.07%（9,188/10,552） | −2.00 |
| MATH-500，avg@8，8K | 51.48%（2,059/4,000） | 50.93%（2,037/4,000） | −0.55 |
| AIME 2026，avg@8，8K | 2.08%（5/240） | 2.92%（7/240） | +0.83 |
| AIME 2026，avg@16，16K | 15.63%（75/480） | 17.08%（82/480） | +1.46 |

GSM8K test 的 8K 截断率从 19.62% 升至 40.78%，自然结束且判对的生成从 8,152 降至 6,040。AIME 8K 的 240 条生成在训练前后均触及上限。该配置较 batch 64、512 题、8 步节省 34.7% 的训练卡时，GSM8K test 和 MATH-500 均低于初评。当前同时在 GSM8K test、MATH-500 和 AIME 16K 观察到增益且训练卡时最低的配置是 batch 64、512 题、8 步。

## GSM8K 32 卡、全局 batch 64、2 步

11-24 15:57 在浦江 `share` 提交 `dlrl-qwen35-gsm8k-b64-s2-32h200-32893966`，四节点各申请 8 张 H200。共用 batch 64 对照的 512 行训练池，每步 64 道题、每题 8 次采样，2 步预算为 128 道题、1,024 条 rollout。沿用 Qwen3.5-4B 起始权重、verl 版本、GRPO 和评测初始分数。32 卡阶段负责训练和权重导出，配套复评及续训目录清理可用原 8 卡脚本按同一输出目录完成。输出目录为 `qwen35-4b/math/verl-grpo-gsm8k-bsz64-2steps-4x8`。

16:07 开发集评测结束，首个训练批次开始。16:12:45 完成第 1 步参数更新，整步 342.22 秒，rollout 125.64 秒，actor 更新 151.19 秒。检查时四个副本都在运行。

16:18:54 完成 2/2 步并写入 `training.done`。verl 进度条训练循环耗时 11 分 52 秒，折合 6.33 H200 卡时。第 2 步 rollout 135.13 秒，actor 更新 85.12 秒，`timing_s/step` 240.68 秒。最终权重开始合并，留出评测单独调度。

16:20 训练 RJob 为 `Succeeded`，最终权重 10,350,019,328 字节，续训目录只含 `global_step_2`。在 `share` 提交独立 8 卡复评 `dlrl-qwen35-gsm8k-b64-s2-32h200-eval-13332244`，按原 GSM8K test、MATH-500、AIME 2026 8K/16K 口径生成对照，成功后清理本次续训目录。16:20:24 仍排队。

23:03 全量复评仍未调度。另在 `archp` 提交 2 卡快速复评 `dlrl-qwen35-gsm8k-b64-s2-quick-eval-83823187`，用同一最终权重分别取 GSM8K test 和 MATH-500 前 32 题，沿用 8K、每题 8 次采样及同题初评。结果单独写入 `quick-eval-32-problems`，作为全量复评前的方向性检查。首查为 `Inqueue`。

23:09 复核 32 卡训练日志，verl 的 DAPO 内部开发集（256 题，`mean@1`）从 122/256（47.66%）到 120/256（46.88%），下降 0.78 个百分点。两个复评作业仍未获卡，补提 `agentp` 单卡 GSM8K test 前 16 题复评 `dlrl-qwen35-gsm8k-s2-gsm16-fast-87331544`，每题 8 次、8K，按题匹配既有初评，结果写入 `quick-eval-gsm8k-16`。

23:15:51 单卡复评完成并写入 `comparison.json`，随后复核 RJob 为 `Succeeded`。GSM8K test 前 16 题的 avg@8 从 99/128（77.34%）升至 103/128（80.47%），增加 3.125 个百分点。这是固定小样本的方向性结果，全量 GSM8K、MATH-500 和 AIME 2026 的增益仍待全量复评。

## 11-24 六基座、四算法数学基线复核

| 基座与算法 | 运行证据与新作业 |
|---|---|
| Qwen3.5-4B · verl GRPO | 已完成多组 GSM8K 留出集对照。32 卡两步作业见上节。 |
| Qwen3.5-4B · verl REINFORCE++ | Baseline 变体在 DAPO-Math 完成训练和复评，MATH-500 37.08%，AIME 2026 8K 1.25%。新增同 GSM8K 512 题、batch 64、8 步的算法对照 `8669158`。 |
| Qwen3.5-4B · NeMo RL DPO | 旧采样得到 12 对有效偏好。提交 4 卡离线功能验证 `47289306`，8 对训练、4 对验证，只用于检查训练链路。 |
| Gemma 4 E2B IT · NeMo RL DAPO | `52966523` 完成 3 步，逐步 loss 为 0.0812、0.0721、0.0735。旧功能短跑关闭 checkpoint。新增 8 卡、8 步、启用最终权重导出的 `32005645`。 |
| GLM-4.7-Flash · slime GRPO | `83307279` 在 PyArrow 26.0.1 加载时因 NumPy 1.26.4 失败。独立 NumPy 2.3.5 overlay 下通过 PyArrow、datasets、SciPy、PyTorch 和 SGLang 导入预检。复用已通过转换的参考权重提交 8 卡三步重试 `12028081`。 |
| Intern-S1-mini · verl GRPO | `52731137` 完成 120/120 步。最终权重导出时 checkpoint 的 AutoModel 映射误指向 FSDP 包装类。提交单卡恢复 `71983975`，在临时视图中恢复原模型映射后合并原第 120 步权重并复评。 |
| Intern-S2-Preview · slime GRPO | SGLang 数学初评已落盘，MATH-500 61.63%，AIME 2026 10.42%。原 checkpoint 的 693 个文本权重键和 Qwen3.5-35B-A3B 一致，只有 embedding 和 lm_head 的词表维度不同。slime v0.3.2 隔离副本复用文本转换映射并保留 Intern 原始 251,392 词表，提交 8 卡三步验证 `22983885`。仍需核验 Megatron 权重载入、权重同步和参数更新。 |
| gpt-oss-20b · verl GRPO | 初评已完成。第一次 BF16 转换 `17768523` 漏掉专家张量，产物已隔离。逐项校验权重键、形状和 dtype 的转换 `97321083` 产出 411 个张量、3 个分片、41,829,514,368 字节，独立核对了 24 层的专家投影。从这一转换产物提交 8 卡三步 GRPO `62226414`，使用 vLLM TP2，待 GPU 验证。 |

代码场景已有部分模型初评，未提交代码 RL 训练。这一批优先补数学训练覆盖。

## 11-25 固定子集短跑

GSM8K 从冻结的 512 道训练题中无放回抽 128 题，另取互斥的 32 题作训练期间验证。最终评测从 1,319 道 GSM8K test 无放回抽 64 题，训练前后按同题对照，每题采样 8 次、上限 8K。经过规范化题面检查，训练池与测试集无精确重叠。子集的源行号、种子和文件哈希已落盘到 `data/gsm8k-dlrl-short-v1/manifest.json`。在线训练的短跑目标为全局每步 32 题、4 步，DAPO 动态组筛选可从同一固定池额外抽样。DPO 从同一训练池生成可判分的一正一负偏好对。

用同一固定 64 题投影已有全量逐题结果，无需重新生成。

| 已完成的 Qwen3.5-4B 训练 | GSM8K test 全量 | 固定 64 题 | 固定子集变化（百分点） |
|---|---:|---:|---:|
| 32 卡 GRPO，128 题 / 2 步 | 9,399 → 9,477 / 10,552 | 457 → 466 / 512 | +1.76 |
| 8 卡 GRPO，512 题 / 8 步 | 9,399 → 9,684 / 10,552 | 457 → 472 / 512 | +2.93 |
| 8 卡 REINFORCE++（Baseline 变体），512 题 / 8 步 | 9,394 → 9,750 / 10,552 | 468 → 472 / 512 | +0.78 |

REINFORCE++ 的复算使用其原作业独立生成的初评。32 卡两步 GRPO 的全量复评 `13332244` 已成功，对应 GSM8K test 89.07% → 89.81%，增加 0.74 个百分点。

| 新提交的子集作业 | ID |
|---|---|
| Qwen3.5-4B · verl GRPO | `67278144` |
| Qwen3.5-4B · verl REINFORCE++（Baseline 变体） | `21665571` |
| Intern-S1-mini · verl GRPO | `22992589` |
| gpt-oss-20b · verl GRPO（eager attention） | `71299257`。首轮 `24389902` 因 FSDP 将层名称集合按列表访问而失败，重试为 actor 和 reference 显式设置 `GptOssDecoderLayer`。 |
| Gemma 4 E2B IT · NeMo RL DAPO | `70355097`。首轮 `25868615` 因 Hydra 数据路径未以新增字段传入而失败，已修复并重试。 |
| GLM-4.7-Flash · slime GRPO | `48770352` |
| Intern-S2-Preview · slime GRPO | `50827853` |
| Qwen3.5-4B · NeMo RL DPO 配对生成 | `27097428` |
| 对已有 8 步 Gemma 4 DAPO 权重的 64 题复评 | `29481877` |

slime 使用 NumPy 1.26.4、PyArrow 20.0.0、pandas 2.2.3 和 datasets 4.0.0 的隔离依赖组合，已在 CPU 预检实际加载全部 128 条训练记录。配对生成成功后才能提交新的 DPO 训练。新增训练作业优先导出最终权重，随后用一次独立的 64 题评测对比初始与最终权重。

## 11-26 短跑更新与复评

| 固定 128 题训练 | 实际更新 | 32 题训练开发集 | 固定 64 题复评 |
|---|---:|---:|---|
| Qwen3.5-4B · verl GRPO | 4/4，26:24 | 28/32 → 29/32 | 已提交 `38676752` |
| Qwen3.5-4B · verl REINFORCE++ Baseline | 4/4，26:02 | 25/32 → 28/32 | 已提交 `f321f` |
| Intern-S1-mini · verl GRPO | 4/4，35:59 | 32/32 → 31/32 | 已提交恢复导出和复评 `88097097`，在临时视图保留原断点的 `fsdp_config.json` |
| Gemma 4 E2B IT · NeMo RL DAPO | 0 次确认更新。运行中动态分组筛选未得到奖励有差异的组，未产出 checkpoint | — | 固定训练子集版待训练成功。旧训练权重的同 64 题复评 `29481877` 仍排队 |
| GLM-4.7-Flash · slime GRPO | `48770352` 为 `Stopped`。rollout 初始化日志报 Transformers 后端不支持 `mla_kv_a_proj` | — | 待权重 |
| Intern-S2-Preview · slime GRPO | rollout 编译缺 cuBLAS 头文件。已补现有头文件路径，复用已转换参考权重提交 `52289592` | — | 待权重 |
| gpt-oss-20b · verl GRPO | rollout 缺 Harmony 词表。词表 SHA-256 和离线加载已验证，重试 `50981444` | — | 待权重 |
| Qwen3.5-4B · NeMo RL DPO | 固定训练子集偏好对生成 `27097428` 尚未调度 | — | 待训练 |

32 题开发集为训练期间单次生成判分。各作业按自身 step 0 对照，留出 test 使用固定 64 题、每题 8 次的独立训前训后评测。

11-26 10:22 核验三条 64 题复评均为 `Succeeded`，各自产出 512 条训前和 512 条训后判分记录。训练卡时按 8 张 H200 乘训练循环耗时计算。

| 组合 | 训前 | 训后 | 增益（百分点） | H200 训练卡时 |
|---|---:|---:|---:|---:|
| Qwen3.5-4B · verl GRPO | 463/512（90.43%） | 466/512（91.02%） | +0.59 | 3.52 |
| Qwen3.5-4B · verl REINFORCE++ Baseline | 462/512（90.23%） | 471/512（91.99%） | +1.76 | 3.47 |
| Intern-S1-mini · verl GRPO | 479/512（93.55%） | 476/512（92.97%） | −0.59 | 4.80 |

GPT-OSS 重试 `50981444` 在 10:22 仍为 `Running`，00:15:39 后未见新进度，末尾出现 FlashInfer `SymmDeviceMemory` 清理异常。未见首步更新日志或训练断点。Intern-S2 重试 `52289592` 为 `Failed`，SGLang 启动阶段 FlashInfer 编译缺 `curand_kernel.h`，链接找不到 `-lcudart`，未进入参数更新。

10:30 新核验，固定训练子集的 DPO 候选生成 `27097428` 已成功，128 道候选仅产出 3 对合格偏好，低于当前训练脚本的 8 对下限。固定训练子集的 DPO 尚未启动。Gemma 4 旧 DAPO-Math 训练的 8 次更新和最终 checkpoint 均已验证。该 checkpoint 的固定 64 题复评 `29481877` 已完成，训前 468/512（91.41%），训后 466/512（91.02%），变化 −0.39 个百分点。

## H200 小样本覆盖矩阵

覆盖目标为 6 个模型 × 4 种算法，共 24 个组合。每个组合选一个可用框架，实际完成参数更新、导出最终权重，并在同一固定 64 道 GSM8K 留出题上完成训前训后复评，即完成该格。在线方法从固定 128 道训练题起跑，DPO 离线对照使用从同一训练池生成的偏好对。REINFORCE++ 的实验设置采用 Baseline 变体。

| 模型 | GRPO | REINFORCE++ | DAPO | DPO（离线） |
|---|---|---|---|---|
| Qwen3.5-4B | 完成 · verl，+0.59 pp | 完成 · verl，+1.76 pp | 待启动 | 配对完成 3 对，训练待启动 |
| Intern-S1-mini | 完成 · verl，−0.59 pp | 待启动 | 待启动 | 待启动 |
| Intern-S2-Preview | slime 初始化失败 | 待启动 | 待启动 | 待启动 |
| Gemma 4 E2B IT | 待启动 | 待启动 | NeMo RL 动态筛选未产生可用组 | 待启动 |
| GLM-4.7-Flash | slime 作业停止 | 待启动 | 待启动 | 待启动 |
| gpt-oss-20b | verl 重试待确认首步更新 | 待启动 | 待启动 | 待启动 |

当前已核验 3 格完成，5 格已有作业或数据准备但尚未完成，16 格待启动。

## H200 矩阵，2 步训练和 16 题配对评测（2026-11-26）

在浦江 `agentp` 为每个基模和算法提交一条作业。下表是 RJob 名称去掉共同前缀 `dlrl-h200-s2-` 后的部分。在线算法每条申请 8 张 H200，DPO 每条申请 4 张 H200。旧作业继续原计划。

| 基模 | GRPO | REINFORCE++ | DAPO | DPO（离线对照） |
| --- | --- | --- | --- | --- |
| Qwen3.5-4B | verl · `qwen-grpo-44454736` | verl · `qwen-rpp-46105798` | NeMo RL · `qwen35-4b-dapo-98808805` | NeMo RL · `qwen35-4b-dpo-23659772` |
| Intern-S1-mini | verl · `intern-s1-grpo-47509381` | verl · `intern-s1-rpp-49012881` | NeMo RL · `intern-s1-mini-dapo-659922` | NeMo RL · `intern-s1-mini-dpo-24966947` |
| Intern-S2-Preview | slime · `intern-s2-grpo-27232358` | slime · `intern-s2-rpp-28828097` | slime · `intern-s2-dapo-30789372` | NeMo RL · `intern-s2-preview-dpo-30588277` |
| Gemma 4 E2B IT | NeMo RL · `gemma4-e2b-it-grpo-95999246` | NeMo RL · `gemma4-e2b-it-rpp-97502430` | NeMo RL · `gemma4-e2b-it-dapo-94351517` | NeMo RL · `gemma4-e2b-it-dpo-26293252` |
| gpt-oss-20b | verl · `gpt-oss-grpo-r2-66042089` | verl · `gpt-oss-rpp-r2-67355567` | NeMo RL · `gpt-oss-20b-dapo-1882141` | NeMo RL · `gpt-oss-20b-dpo-27650785` |
| GLM-4.7-Flash | verl · `glm-grpo-r2-68999964` | verl · `glm-rpp-r2-70412544` | NeMo RL · `glm47-flash-dapo-3109612` | NeMo RL · `glm47-flash-dpo-29003257` |

- 在线训练共用固定 GSM8K train 128 题池，评测使用从 GSM8K test 均匀无放回抽样的 16 题（seed 428）。每个权重对同一题采样 8 次，最多生成 8,192 token。每侧分数的分母为 128 个回答。
- REINFORCE++ 使用按同一 prompt 的平均奖励做基线、在有效响应 token 上做全局归一化的 Baseline 变体。DPO 使用相同训练问题构造受控偏好对，chosen 为官方解题过程和正确数值，rejected 只把最后数值改为正确值加 1。DPO 每步 4 对。
- 日志保留框架原生的逐步 loss。每个优化步骤抽取首个训练前向中的一个 token，保存温度缩放和 softmax 前的词表 logits。slime 按 TP rank 保存分片。不同算法的 loss 不能直接按数值排名。
- 产物位于浦江共享的 `/mnt/shared-storage-user/gpfs1-agent-rl/jitao/ckpts/DLRL/<model>/math/` 下。每组合分别写入 `trainer.log`、`training-logits/`、`gsm8k-subset-v1/comparison.json`。训练配置至多维护一个续训 checkpoint，配对评测成功后移除优化器续训状态，保留最终权重。
- 以上为提交记录。更新进度、评测结果与卡时以作业日志和实际产物为准。

首批 gpt-oss-20b、GLM-4.7-Flash 的四条 verl 作业因启动脚本缺执行位在进入训练前失败。已用显式 Bash 入口重提，表格采用重提作业 ID。

10:47 复核当前 24 条有效 RJob，4 条 Running（Qwen3.5-4B 和 Intern-S1-mini 的 GRPO、REINFORCE++，共 32 张 H200），20 条 Inqueue。4 条运行作业已到首轮 rollout 准备阶段，尚无已确认的参数更新和配对评测分数。已复核 128/32/16 的固定数据文件哈希，逐步 logits 序列化通过 CPU 样例校验。

该矩阵的逐步 loss、logits、配对分数与实际卡时见 [H200-2STEP16.md](H200-2STEP16.md)。

### 2026-11-26 11:22 重试

七条 NeMo RL 在线作业在导入时错误地把 logits 插桩目录识别为工程根目录。已让插桩继续引用固定版工程的 `pyproject.toml` 和 `uv.lock`，保留首试日志后重提。三条 Intern-S2 的 Megatron worker 已隔离到 NumPy 1.26.4，SGLang 继续使用原 rollout 环境。重试沿用同样的分区、卡数、权重和超参数。

| 模型 | 算法 | 当前重试作业（共同前缀 `dlrl-h200-s2-`） |
| --- | --- | --- |
| Gemma 4 E2B IT | GRPO | `gemma4-e2b-it-grpo-r2-59515888` |
| Gemma 4 E2B IT | REINFORCE++ | `gemma4-e2b-it-rpp-r2-61652775` |
| Gemma 4 E2B IT | DAPO | `gemma4-e2b-it-dapo-r2-63369405` |
| Qwen3.5-4B | DAPO | `qwen35-4b-dapo-r2-65310361` |
| Intern-S1-mini | DAPO | `intern-s1-mini-dapo-r2-67435510` |
| gpt-oss-20b | DAPO | `gpt-oss-20b-dapo-r2-69085476` |
| GLM-4.7-Flash | DAPO | `glm47-flash-dapo-r2-71177440` |
| Intern-S2-Preview | GRPO | `intern-s2-grpo-r2-38260353` |
| Intern-S2-Preview | REINFORCE++ | `intern-s2-rpp-r2-40039423` |
| Intern-S2-Preview | DAPO | `intern-s2-dapo-r2-41522647` |

gpt-oss-20b 第二次启动已到 rollout 请求，Transformers 返回了带字典字段的模板结果，verl 将字段名传给 vLLM 的 token ID 校验。GPT-OSS 家族显式使用 `return_dict=false` 后重提。GRPO `dlrl-h200-s2-gpt-oss-grpo-r3-55402808` 接替 `66042089`，REINFORCE++ `dlrl-h200-s2-gpt-oss-rpp-r3-56874608` 接替 `67355567`。

11:44 Gemma 两个非 DAPO 组合的第二次启动通过工程导入，在 loss 初始化发现 DAPO 配方残留的 TIS 与已关闭的重要性采样冲突。两处 TIS 字段恢复 GRPO 默认空值并重提。GRPO 当前 `dlrl-h200-s2-gemma4-e2b-it-grpo-r3-86118500`，REINFORCE++ 当前 `dlrl-h200-s2-gemma4-e2b-it-rpp-r3-88373758`。Gemma DAPO 已进入 rollout 初始化，保留官方配方的 TIS。

11:46 Gemma DAPO 的 AutoModel 初始化暴露单恒定调度器列表缺少 `milestones` 字段。补空列表保持学习率恒定，并将 NeMo 训练进程的启动目录指向项目插桩，以便 Ray worker 正确加载 logits 记录代码。修复后重提 `dlrl-h200-s2-gemma4-e2b-it-dapo-r3-15253298`。

11:48 Intern-S1-mini 的 NeMo DAPO 在 vLLM 多模态处理器处失败，GSM8K 用纯文本加载重提 `dlrl-h200-s2-intern-s1-mini-dapo-r3-31693386`。11:50 Intern-S2 DAPO 的 reward 包装需读取评分字段，修复并重提 `dlrl-h200-s2-intern-s2-dapo-r3-42533029`。

Intern-S2 GRPO 和 REINFORCE++ 的两步训练、TP logits 分片和最终权重均已落盘。配对评测的 pyarrow 依赖需要 NumPy 2，单独修复评测环境后，复用已有权重从评测阶段恢复，分别为 `dlrl-h200-s2-intern-s2-grpo-eval-78062796` 和 `dlrl-h200-s2-intern-s2-rpp-eval-81149791`。训练作业保留一份续训 checkpoint，评测作业将在完整写出配对结果后清理。

11:53 Qwen DAPO 第二次作业已读入修复前的调度器配置，随后在同一 `milestones` 问题失败。以已修复的配置重提 `dlrl-h200-s2-qwen35-4b-dapo-r3-7809400`。

### 12:12–12:14 重试

- 经用户授权，GLM 的两条 verl 作业在 rollout 通信初始化长时间无进度后停止。确认旧副本退出并保留日志后，rollout 改 TP1，显存利用率上限调至 0.60。GRPO 重提 `dlrl-h200-s2-glm-grpo-r3-80496746`，REINFORCE++ 重提 `dlrl-h200-s2-glm-rpp-r3-81960069`。
- GPT-OSS 两条 verl 进入 rollout 后，eager attention 在长序列上单次申请 40.50 GiB 导致 OOM。两条仅缩短训练生成上限至 8,192 token，分别为 `dlrl-h200-s2-gpt-oss-grpo-r4-48257045` 与 `dlrl-h200-s2-gpt-oss-rpp-r4-49747347`。配对评测口径保持 8,192 token。
- GPT-OSS、GLM、Gemma 的 NeMo DAPO 在每个 epoch 都未凑齐 32 个混合奖励组，实际更新为零。重试保留动态采样，降低到每步 8 题、每题 8 次生成。GPT-OSS `dlrl-h200-s2-gpt-oss-20b-dapo-r3-56724714`，GLM `dlrl-h200-s2-glm47-flash-dapo-r3-83337400`，Gemma `dlrl-h200-s2-gemma4-e2b-it-dapo-r4-45500688`。
- Gemma 的 GRPO、REINFORCE++ 和 Intern-S1-mini 的 DAPO 均在 NeMo 产出两步 loss 和 step_2 完整断点，但 logits 挂钩在 Ray 包装类定义后才安装，未生效。按原训练配置改为在类定义前装入记录装饰器，另建输出目录保留前次权重，再重试 `dlrl-h200-s2-gemma4-e2b-it-grpo-r4-42344939`、`dlrl-h200-s2-gemma4-e2b-it-rpp-r4-43794427`、`dlrl-h200-s2-intern-s1-mini-dapo-r4-46738299`。

12:25 Intern-S2 的两条复评通过 NumPy/pyarrow 预检并加载权重，后续 FlashInfer 编译使用了镜像中不存在的默认 CUDA 编译器。用已经验证的 Conda CUDA 12.9 工具链重新提交仅评测任务：GRPO `dlrl-h200-s2-intern-s2-grpo-eval-r2-27924999`，REINFORCE++ `dlrl-h200-s2-intern-s2-rpp-eval-r2-29254929`。同一修复也用于随后 Intern-S2 DAPO 的复评入口。

用户随后确认 logits 可缺省。三条仅为补 logits 而排队的重试均改为复用原 step_2 合并权重做配对评测，作业 ID 和已有排队位置保留。对应 Gemma GRPO `42344939`、Gemma REINFORCE++ `43794427`、Intern-S1 DAPO `46738299`，分别沿用原两步 loss。已抽查的框架日志没有单列答案 token 交叉熵。

### 12:31 逐步 CE 和 logits

按最新要求补齐每步的原始 logits 和 token 交叉熵。CE 为温度 1.0、未做 top-p 筛选的策略分布对目标回答 token 的平均负对数概率。在线训练按有效 rollout 回答 token 加权，DPO 按 chosen 回答 token 加权。CE 独立测量，不参与反向传播。逐步产物为 `training-ce/step-1.json` 和 `training-ce/step-2.json`，包含 CE、NLL 总和和有效 token 数。每步 logits 仍保存一个训练 token 的完整原始词表分数。

verl、NeMo RL 和 slime 的隔离源码均已加上记录器。CPU 的掩码 CE 样例与 PyTorch `cross_entropy` 对齐。17 个未启动的组已启用该记录，包括原先改成仅评测的 Gemma GRPO、Gemma REINFORCE++ 和 Intern-S1 DAPO，恢复独立目录的两步训练。已完成更新的 7 个组合使用新目录重跑采集。此前结果保留，不能与重跑的 CE 拼接。

| 基模 | 算法 | CE 重跑作业 |
| --- | --- | --- |
| Qwen3.5-4B | GRPO | `dlrl-h200-s2-qwen-grpo-ce-938598` |
| Qwen3.5-4B | REINFORCE++ | `dlrl-h200-s2-qwen-rpp-ce-2395926` |
| Intern-S1-mini | GRPO | `dlrl-h200-s2-intern-s1-grpo-ce-3856193` |
| Intern-S1-mini | REINFORCE++ | `dlrl-h200-s2-intern-s1-rpp-ce-5279733` |
| Intern-S2-Preview | GRPO | `dlrl-h200-s2-intern-s2-grpo-ce-6807394` |
| Intern-S2-Preview | REINFORCE++ | `dlrl-h200-s2-intern-s2-rpp-ce-8053354` |
| Intern-S2-Preview | DAPO | `dlrl-h200-s2-intern-s2-dapo-ce-39460568` |

Intern-S2 原 DAPO 尝试已完成两步更新，原始 loss 为 0.18873381、0.21046345，两个步骤各有两个 logits 分片。CE 重跑保留该尝试及其评测。

12:34 原 Intern-S2 GRPO 的复评还需要与训练环境一致的 cuDNN 动态库路径。验证库文件后在评测入口补齐，并提 `dlrl-h200-s2-intern-s2-grpo-eval-r3-48156686`。该修复也供排队中的 Intern-S2 复评和 CE 训练收尾使用。

12:41 Qwen DAPO 第三次运行通过调度器和 AutoModel 初始化，旧权重同步路径在 vLLM 合并线性层报错。按框架配置改用 vLLM 原生 reload API，保持记录和训练口径，重提 `dlrl-h200-s2-qwen35-4b-dapo-r4-79991163`。

12:42 原 Intern-S2 DAPO 已完成配对评测，正确数 120/128 → 119/128（−0.78 pp）。端到端 43:45，耗费 5.83 H200 卡时。最终权重保留，续训目录已清理。CE 重跑独立。

12:45 GPT-OSS DAPO 在 8 题动态采样口径进入 AutoModel 前向，DeepEP dispatcher 未初始化专家字段。按该版本支持的 Torch dispatcher 配置重提 `dlrl-h200-s2-gpt-oss-20b-dapo-r4-35166118`，保留两步 CE、logits 和 16 题评测。

12:52–12:55，GLM verl 的 TP1 作业成功绕过通讯初始化问题，接着在 rollout 权重同步发现 Transformers 保存的是合并后的专家参数，vLLM 接口要求按专家拆分。依据两方的实际张量布局做惰性拆分，重提 GRPO `dlrl-h200-s2-glm-grpo-r4-66091422` 和 REINFORCE++ `dlrl-h200-s2-glm-rpp-r4-51982028`。GLM NeMo DAPO 遇到了与 GPT-OSS 相同的 DeepEP 初始化问题，改用 Torch dispatcher 重提 `dlrl-h200-s2-glm47-flash-dapo-r4-37466865`。

12:58，Gemma GRPO `42344939` 和 REINFORCE++ `43794427` 的 GPU 运行均写出逐步 CE 与两步 logits。GRPO 每步 CE 为 0.092514、0.083325 nat/token，REINFORCE++ 为 0.090438、0.079402 nat/token。各步有效 token 数与最终结果见 [H200-2STEP16.md](H200-2STEP16.md)。

13:01 复查 Intern-S2 原 GRPO、REINFORCE++ 均完成补评，正确数分别为 120/128 → 120/128（0.00 pp）和 120/128 → 118/128（−1.56 pp）。分别使用 37:25、38:46 的非排队运行时间，3.91、3.99 H200 卡时，包含 8 卡训练与成功的 2 卡补评。两条均保留最终权重并清除续训目录。

13:03，Gemma 两条 CE 训练已完成两步并通过 logits 与 CE 文件核验。训前评测写出，训练后合并模型缺少基座的 `processor_config.json`，vLLM 加载失败。评测入口补齐该非权重文件后，仅续跑训后评测：GRPO `dlrl-h200-s2-gemma4-e2b-it-grpo-ce-eval-27719505`、REINFORCE++ `dlrl-h200-s2-gemma4-e2b-it-rpp-ce-eval-29243912`，各 1 张 H200。

13:06，Gemma DAPO `45500688` 的两步 CE 为 0.088269、0.130321 nat/token，两步 RL loss 为 0.0486、−0.0830。Intern-S1-mini DAPO `46738299` 的两步 CE 为 0.327128、0.320899 nat/token，两步 RL loss 为 0.0883、0.1021。两条均写出两步 logits 和 step_2 checkpoint。

13:10 Intern-S1-mini DAPO 的 CE 跑次已完成，120/128 → 120/128（0.00 pp），两训练步日志合计 3:31，16 题配对评测 3:17，端到端 11:16，约 1.50 H200 卡时。在本批完整结果中首次满足 30 分钟。最终权重已验证，续训优化器已清理。Gemma DAPO 复评补齐 processor 和 tokenizer 文件后用 1 张 H200 续跑 Eval `dlrl-h200-s2-gemma4-e2b-it-dapo-ce-eval-95587770`。

## 11-26 910C 低卡两步里程碑

Mac mini 矩阵目录为 `~/DLRL/dlrl-results/910c-milestone/matrix-910c-261126-091508-680e`。
每组两次优化器步，固定 GSM8K test 16 题做训前训后评测，batch size 16，每题一次贪心解码，
输出上限 8192 token。在线每步 4 道题、每题 4 个 rollout，训练回答上限 4096 token。
DPO 每步 4 对离线偏好。REINFORCE++ 使用 Baseline 变体。执行计划、每组结果和日志由 Mac mini 收集。

| 组合 | 卡数 | Worker PID | 训前 | 训后 | 变化 | 训练及导出 | 两侧评测 | 端到端 | NPU 卡时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B + DPO | 1 | 1861790 | 12/16 | 14/16 | +12.50 pp | 2:49 | 15:56 | 19:00 | 0.317 |

DPO 两步 loss 为 0.693147、0.677517，chosen response CE 为 1.157685、1.091594 nats/token。
两步 MFU 为 1.36%、2.79%，口径为优化步 MFU，排除 reference 预计算。每步保存一个回应位置的
248320 个 FP32 logits。训练中保留一份续训断点。训测结束后核验最终权重存在、续训断点已清理。
训前有 3 题达到输出上限，训后有 7 题达到输出上限。

Qwen3.5-4B + GRPO 的单卡试跑在首次 Adam 更新初始化优化器状态时超显存。失败日志已保存。
两卡重试 `dlrl-910c-qwen35-4b-grpo-261126-092233-fb4e` 在第一步完成反向与优化器调用，写出续训断点。
第 1 步 Actor MFU 为 2.86%，rollout 253.3 秒，Actor 更新 70.2 秒。第一步组内优势和梯度范数均为 0。

第 2 步 Actor loss 为 0.030344，梯度范数为 1.161679，Actor MFU 为 2.98%。
两步 response CE 为 0.323069、0.264067，两个全词表 logits 文件均已写出。
完整续训断点只剩 step 2。step 1 目录只剩数据迭代状态。

## 11-29 910B2 Qwen3-4B + GRPO Actor MFU

`dlrl-910b2-qwen3-4b-grpo-mfu-r3` 在单节点 8 张昇腾 910B2 上完成 4 步 GRPO。第 1 步预热为 17.45%，第 2–4 步分别为 23.53%、24.34%、25.40%，预热后中位数为 **24.34%**。训练进度达到 4/4 后运行时退出清理卡住，保存指标后释放了全部 8 卡。配置、提交命令与逐步指标见 [910B2 Qwen3-4B GRPO 基准](../../ascend/benchmarks/qwen3-4b-grpo-910b2/README.md)。
