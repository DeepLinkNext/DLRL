# 华中一区 BW1000 Slurm

[DLRL 首页](../../README.md) · [启动指南](../../scripts/README.md) · [文档索引](../../docs/README.md)

`worker.sbatch` 调用 DLRL 的 BW1000 launcher。登录节点将镜像、依赖、代码、权重和数据准备到同一共享目录，默认 `~/dlrl-bw1000`。计算节点离线运行。

环境使用海光 `vllm:0.18.1-ubuntu22.04-dtk26.04-py3.10` 镜像，保留镜像中的 DAS PyTorch 和 vLLM 二进制包。`install-deps.sh` 在登录节点安装训练依赖到独立目录。源码固定为 verl-das `91de93a`、verl `8851219`、Megatron-LM `5be9626`，并应用厂商的 `hcu_verl/patch_init.py`。

## 双卡检查

使用 Qwen3-4B + GSM8K 两步 GRPO。它用于后端检查，V6.1 矩阵中的 Qwen 模型为 Qwen3.5-4B。

```bash
cd ~/dlrl-bw1000
mkdir -p logs
sbatch --job-name=bw-grpo-smoke --gres=dcu:Hygon:2 --cpus-per-task=24 \
  --time=00:50:00 --output=logs/%x-%j.log scnet/worker.sbatch \
  qwen3-4b "$PWD/data/gsm8k-smoke" 2 8 8 2048 2
```

检查两步 rollout 产物、训练日志中的 rollout 权重同步和梯度指标，以及导出后权重与起始权重的差异。

## V6.1 指标 2.1 适配矩阵

`submit-v61.sh` 默认打印六个 Slurm 数组命令。每个数组包含 GRPO、REINFORCE++ Baseline、DAPO、离线 DPO 四项。同一模型的四项顺序占用资源。六组数组各自调度。卡数是单节点预设，按实测显存与租用额度调整。

| V6.1 名称 | DLRL 配置 | 发布权重 |
| --- | --- | --- |
| Intern-S1-8B | intern-s1-mini | internlm/Intern-S1-mini，8B 文本模型加 0.3B 视觉编码器 |
| Intern-S2-Preview | intern-s2-preview | internlm/Intern-S2-Preview |
| GLM-4.7-Flash | glm47-flash | zai-org/GLM-4.7-Flash |
| Gemma4 E2B | gemma4-e2b-it | google/gemma-4-E2B-it，提交前确认 IT 版本 |
| Qwen3.5-4B | qwen35-4b | Qwen/Qwen3.5-4B |
| GPT-OSS 20B | gpt-oss-20b | openai/gpt-oss-20b，按 DLRL 要求准备 BF16 权重 |

在线算法读取冻结的 GSM8K `train.parquet` 和 `dev.parquet`。DPO 使用独立的 TRL 0.29.0 依赖目录（默认 `dpo-deps`），并读取按模型生成的 `pairs/<profile>.jsonl`。模型位于 `models/<profile>`。固定训练步数、采样数、长度和数据版本后，先用 `--dry-run` 核查，使用 `--submit` 才会提交。第 3.2.4 节的千卡数学与代码代表性任务使用自己的数据与提交配置。

单卡 PyTorch 结果和双卡 GRPO 结果不能替代其余算法、模型、主责单位版本认可或验收通过记录。

## 单卡串行队列

`submit-v61-single.sh` 使用浦江冻结的 `gsm8k-dlrl-short16-v1` 和 `dpo-controlled-pairs.jsonl`。每组两步，在线每步四题、每题四次 rollout，响应上限 4096 token，离线 DPO 每步四对。只提交已到齐的基模，单卡作业使用 Slurm `afterany` 串联。提交记录保存在 `inputs-v61/single-card.tsv`，重复调用会跳过已登记的组合。脚本中的大模型单卡配置仍待验证。

```bash
cd ~/dlrl-bw1000
bash scnet/submit-v61-single.sh --dry-run
DLRL_SCNET_NODE=a02r3n13 bash scnet/submit-v61-single.sh --submit qwen35-4b
```

2026-11-27 06:02（北京时间），12 个组合均已提交。Qwen3.5-4B 离线 DPO（`1246759`）完成两次更新和权重导出，用时 5:06，loss 为 0.693147 与 0.676811。首层 MLP `down_proj.weight` 有 1,049,728 / 23,592,960 个 BF16 元素变化。该作业完成训练和导出，配对测试尚未执行。

Qwen3.5-4B GRPO 原作业 `1246756` 和分块 log-prob 重试 `1248113` 都完成首轮 rollout，随后在 actor 阶段停滞并结束，没有已确认的更新。重试时作业主机内存接近 60.75 GiB 限额。另 10 个组合由串行队列执行，最后一项 Intern-S1-mini DPO 的作业为 `1249078`。原始 Intern-S2-Preview、GLM-4.7-Flash 和 BF16 gpt-oss-20b 权重文件合计大小分别为 68.20、58.16、38.96 GiB。这三者的现有在线配置使用 TP2，单卡全参数训练方案尚未验证。

扩容后，Gemma4-E2B-IT 单卡 DPO（`1246821`）完成两步并导出，作业用时 5:07。三条四卡 Qwen3.5-4B 和双卡 Intern-S1-mini GRPO 的首轮均遇到 vLLM 继承 Slurm 的 HIP 掩码与 rollout 副本的 CUDA 掩码冲突。部署 `verl-rocm-rollout-visibility.patch` 后分别重提 Qwen GRPO `1254450`、REINFORCE++ `1254452`、DAPO `1254453` 和 Intern-S1-mini GRPO `1254458`。Gemma 在线 GRPO 的纯文本 rollout 重试为 `1254403`。

四卡 Qwen3.5-4B 在线重试使用 64 CPU 核、rollout TP2、显存比例 0.24 和每副本并发上限 8。REINFORCE++（`1254817`）完成两步、32 题内置验证和最终权重导出，用时 36:13。比对同为 BF16 的基模和导出权重，首层 MLP 的 `down_proj.weight` 有 1,195,617 / 23,592,960 个元素变化。两步 rollout 分别为 233.35 和 237.34 秒，权重同步分别为 5.05 和 4.54 秒，actor MFU 分别为 5.58% 和 11.78%。GRPO 与 DAPO 的同配置作业分别为 `1254860` 和 `1255032`。

四卡 GRPO（`1254860`）完成两步并导出，用时 35:22，训后内置验证为 22/32。两步 rollout 分别为 225.24 和 231.30 秒，权重同步分别为 4.90 和 4.24 秒，actor MFU 分别为 5.21% 和 11.42%。四卡 DAPO（`1255032`）完成两步并导出，用时 52:56。两步 rollout 分别耗时 722.39 和 681.89 秒，有 9 和 7 个候选组被筛除。两步 actor MFU 分别为 7.10% 和 13.97%。训后内置验证为 25/32。

Qwen 的固定 GSM8K 16 题评测复用同一份基模贪心生成结果（14/16）。REINFORCE++（评测作业 `1255548`）和 GRPO（`1255817`）均为 14/16，DPO（`1255818`）为 15/16，DAPO（`1255819`）为 13/16。达到生成上限的题数在基模、REINFORCE++、GRPO、DPO 和 DAPO 中分别为 7、5、8、6、7。

Intern-S1-mini 双卡在线作业在文本训练的首次反向传播遇到 FSDP2 未初始化的视觉参数。将 `torch-fsdp2-unused-param.patch` 应用于镜像中同版本的 `_fsdp_param.py` 副本，并将 `DLRL_SCNET_FSDP_PARAM_FILE` 指向修补后的文件，可只在选定作业的容器中挂载修复。双卡重试从 GRPO `1255413` 开始，REINFORCE++ `1255414` 和 DAPO `1255415` 依次在前一作业成功后启动。 [PyTorch 变更](https://github.com/pytorch/pytorch/pull/194058)

Intern-S1-mini 四卡 DPO（`1255129`）完成两次更新并导出 FP32 权重，用时 10:44。首层 MLP 的 `down_proj.weight` 抽查了 262,144 个元素，将 BF16 基模权重精确升为 FP32 后，有 262,133 个元素变化。固定 GSM8K 16 题的贪心配对评测（`1255550`）从 14/16 到 15/16，达到长度上限的回答从 1 条降到 0 条。Qwen REINFORCE++ 的配对评测为 `1255548`。

双卡 GRPO（`1255413`）越过了未初始化参数的错误，在首次反向传播将累积梯度转为 FP32 时出现 HBM OOM。训练参数和梯度精度保持一致，改用四卡并申请 64 CPU 核。GRPO（`1255715`）与 REINFORCE++（`1255716`）并行运行。Qwen DAPO 释放四卡后提交 Intern DAPO（`1255953`），使用 `--dapo-inflight-batches 2` 提高候选组生成并发，训练批大小和筛选规则沿用原配置。

四卡 GRPO `1255715` 和 REINFORCE++ `1255716` 完成首次 actor 更新，在第二步反向传播的 FSDP 预取阶段报告 HBM OOM。重试 `1256035` 和 `1256063` 将 vLLM 的显存比例从 0.22 降到 0.17，每副本并发上限从 8 降到 4，并改为每步保存检查点。

两条重试均完整保存第 1 步，第二步仍触及显存上限。四卡 GRPO `1256605` 使用 `--fsdp-cpu-offload --resume-from` 从第 1 步恢复并进入第 2 步。REINFORCE++ 按相同方式提交 `1256672`。续训保留同一数据、基模和 actor world size。

CPU offload 将内存压力转移到了主机端。GRPO `1256605` 在约 243 GiB 的 Slurm 内存上限持续缺页且无进度，已停止。REINFORCE++ `1256672` 被 Slurm 标记为 `OUT_OF_MEMORY`。两者从各自第 1 步检查点重提为 `1256905` 和 `1257104`。DAPO `1255953` 完成第 1 次更新，在第 2 步因显存不足退出。重提 `1256878` 改用原生 CPU offload 和逐步保存。这三条作业均使用 4 个 actor rank，Slurm 申请 5 张卡和 80 CPU 核以获得约 304 GiB 主机内存。

GRPO `1256905` 完成第 2 步并得到 30/32 内置验证结果。第 1 步梯度范数为 0.310，第 2 步四个 prompt 组的 16 个回答全对，组内奖励一致，梯度为零。旧模型的 tied-weight 字段导致首次导出失败。修复导出时复制的模型代码后，通过 `DLRL_SCNET_EXPORT_DIR` 指定原输出目录，作业 `1257610` 只重跑导出。BF16 权重抽查 262,144 个元素，有 4,013 个变化。配对评测 `1257682` 为 14/16 到 15/16。

DAPO `1256878` 两步均有训练梯度并成功导出，用时 44:10，内置验证为 31/32。两步 rollout 分别为 592.12 和 650.77 秒，候选组分别筛除 15 和 24 个。固定 16 题评测为 `1257794`。

REINFORCE++ `1257104` 从第 1 步续训，结束后完成导出，用时 22:48，内置验证为 28/32。DAPO `1257794` 和 REINFORCE++ `1257920` 的独立固定 16 题评测均从 14/16 到 15/16。

Gemma 的纯文本 rollout 重试 `1254403` 在 vLLM profiling 中触发逐层嵌入反查。后续作业用 `vllm-gemma4-text-ple.patch` 在丢弃 token ID 前计算逐层嵌入，仅对 Gemma 4 纯文本配置生效。首个修补作业 `1255469` 在节点 `a02r3n11` 的共享文件锁等待，独立 `flock` 检查同样超时。换节点后 `1255547` 已越过逐层嵌入反查，暴露了当前通用 Transformers 后端的注意力输出维度不匹配。独立构建的海光 vLLM-DAS 0.21 镜像在单卡以原生 Gemma4 后端成功生成（`1255921`）。新镜像的单卡 GRPO 作业为 `1256011`，使用纯文本和 `TRITON_ATTN`。 [Transformers 问题记录](https://github.com/huggingface/transformers/issues/45874) [海光镜像清单](https://github.com/HYGON-AI/inference-cookbook-das/blob/main/docs/model-deployment/docker_images.md)

作业 `1256011` 的 Ray dashboard agent 提前退出。对独立的依赖目录应用 `ray-minimal-dashboard.patch`，设置 `APPTAINERENV_DLRL_SCNET_RAY_MINIMAL_DASHBOARD=1` 并将 Ray 对象存储上限设为 2 GiB 后，单卡重试 `1256115` 通过了 Ray 启动和 actor 初始化。

单卡 GRPO `1256115` 完成权重同步、初始验证和第 1 步 rollout，首次 actor 前向在 FSDP 参数聚合时显存不足，双卡重试为 `1256671`。另启动单卡 DAPO `1256426` 和双卡 REINFORCE++ `1256427`。

Slurm 历史分配显示，10:19:42 有 16 张卡被该账号占用，其中新增作业是单卡 Gemma DPO `1246821` 和双卡 Intern GRPO `1254315`。12:18:00 又达到 16 张，含单卡 DAPO `1256426` 和双卡 REINFORCE++ `1256427`。

Gemma 单卡 DAPO、双卡 GRPO 和双卡 REINFORCE++ 均完成首轮 rollout，在首次 actor 更新中遇到显存不足。四卡 CPU offload 重试分别为 DAPO `1257275`、GRPO `1257202` 和 REINFORCE++ `1256879`。冻结输入、训练批大小及 4096 token 上限保持一致。

四卡 REINFORCE++ `1256879` 仍在反向参数聚合时显存不足。三条四卡重试启用 `--gradient-checkpointing`，分别为 REINFORCE++ `1257492`、GRPO `1257493`、DAPO `1257494`。

Gemma DPO 导出时省略了 60 个冻结的共享 K/V 张量，导致独立 vLLM 装载失败（`1257857`）。恢复作业 `1258040` 用基模张量补齐独立的 `final-vllm` 目录，保留原 `final` 导出。原生 vLLM-DAS 0.21 成功读取补齐后的权重。固定 GSM8K 16 题评测中，基模和 DPO 各答对 15 题，均无长度截断。三条在线作业的独立评测 `1258165`、`1258166`、`1258167` 由各自训练成功退出触发，评测沿用同一基模得分。

REINFORCE++ `1257492` 完成两步并保存第 2 步检查点。两步梯度均为零。第 1 步有三组全对、一组全错，第 2 步四组全对。每道题的四个回答奖励均一致。四卡诊断作业 `1258271` 将数据种子从 427 改为 428，沿用同一冻结数据、采样数和响应上限。

`1257492` 的 FSDP 导出在拼接零维张量时失败。首次只修复零维张量的导出 `1258276` 仍将 35 个形状为 `[1]` 的 `layer_scalar` 拼为 `[4]`。应用 `patch -d src/verl-das/third_party/verl -p1 < scnet/verl-fsdp-merge-scalar.patch` 后，合并器核对各 rank 的 BF16 标量值，再保留原形状写出一份。`1258322` 使用原第 2 步检查点重跑导出，用时 1:56。导出的 2011 个张量名称和形状均与基模一致。两个较早的评测 `1258165`、`1258277` 已取消，最后一轮评测为 `1258323`。

REINFORCE++ 独立评测 `1258323` 用时 4:20，训前、训后均为 15/16。首层 MLP `down_proj.weight` 抽查 262,144 个 BF16 元素，与基模一致。两步 rollout 用时 176.99、211.11 秒，actor 用时 27.52、21.49 秒，检查点写入用时 69.10、63.96 秒。

GRPO `1257493` 两步训练和导出完成，用时 33:15。第 1 步梯度范数 6.803，第 2 步 16 条回答全对，梯度为零。首层 MLP `down_proj.weight` 抽查 262,144 个 BF16 元素，3,742 个值变化。两步 rollout 用时 199.23、207.25 秒，actor 用时 36.49、19.18 秒，检查点写入用时 63.04、62.31 秒。配对评测 `1258166` 为 15/16 到 15/16。

换种子诊断 `1258271` 在第 1 步 actor 更新阶段触及约 243 GiB 主机内存限制，Slurm 将其标为 `OUT_OF_MEMORY`。重试 `1258685` 保持四个 actor rank，以 Slurm 5 DCU / 80 CPU 获得约 304 GiB 主机内存。设为单步并使用 `--benchmark` 跳过内置验证，专门核对奖励梯度和导出权重是否发生变化。

`1258685` 用时 17:47，完成单步和导出。四组采样中有一组两对两错，梯度范数 3.753，首层 MLP `down_proj.weight` 抽查 262,144 个 BF16 元素有 3,408 个变化。Rollout 用时 301.71 秒，actor 更新用时 22.14 秒。导出的 2011 个张量名称和形状均与基模一致。独立评测 `1259124` 为 15/16 到 15/16。

DAPO `1257494` 两步训练、32 题内置验证和权重导出均完成，Slurm 用时 1:08:06。两步梯度范数为 3.399、4.702，内置验证 26/32。两步 rollout 用时 883.79、1665.29 秒，占各步训练耗时的 88.3%、94.7%。候选组分别筛除 17、35 个，actor 更新分别为 46.38、19.77 秒，权重同步为 6.42、6.56 秒。首层 MLP `down_proj.weight` 抽查 262,144 个 BF16 元素有 3,920 个变化。配对评测 `1258167` 用时 4:54，为 15/16 到 15/16。

2026-11-27 14:46（北京时间），Qwen3.5-4B、Intern-S1-mini、Gemma4-E2B-IT 的 12 个不同模型与算法组合均已导出并完成固定 GSM8K 16 题配对评测，Slurm 队列为空。剩余三个模型的权重仍待部署到华中一区。这批作业验证了短测链路和故障恢复，固定 16 题仅用于检查导出与评测可用性。

## 剩余三款基模部署与续跑

2026-11-27 晚间，华中一区控制台显示该团队的 500 GB 总额度由用户主目录 50 GB、`/public/share` 共享目录 50 GB、`/work1/share` 共享目录 400 GB 组成。主目录仍超额，两个共享目录通过写入测试。重启作业在 `/work1/share/acxrzzf4dy/dlrl-bw1000-restart` 保存日志和产物，从主目录只读加载基模、镜像及冻结数据。两步在线短测只在末步保存合并所需的模型分片，最终导出校验通过后删除中间分片。首批 GPT-OSS GRPO `1265003` 和 GLM DPO `1265004` 因只读挂载参数格式出错退出。修正后重提 `1265027` 和 `1265028`，已分别获配 6、8 张卡。GPT-OSS REINFORCE++ `1265008`、DAPO `1265009` 和 Intern-S2 DPO `1265010` 已按依赖提交，剩余 GLM 和 Intern-S2 的六组在线作业待扩容。

使用浦江固定版本的 Intern-S2-Preview `4f57cab5`、GLM-4.7-Flash `7dd20894` 和 GPT-OSS 20B `bbf09307`。在线短测沿用 `gsm8k-dlrl-short16-v1`，每步四题、每题四次生成、响应上限 4096 token，共两步。DPO 沿用 128 条 `dpo-controlled-pairs.jsonl`，每步四对。华中一区以 `inputs-v61/bw16-remaining.tsv` 记录提交与重试。

从 ModelScope 分片下载后与浦江固定版本的 SHA-256 清单逐项核对。GPT-OSS 先验证三片 MXFP4 原始权重，再用 `1259921` 在华中一区转换，三个 BF16 文件与浦江产物的 SHA-256 全部一致。15:03 已部署 `models/gpt-oss-20b`，GRPO `1260069` 和 DPO `1260070` 各申请 8 卡。在线作业使用 8 个 actor rank，DPO 使用 4 个 actor rank，以保持四对的全局批大小。

vLLM-DAS 0.21 的 GLM 和 GPT-OSS 原生类及 Intern-S2 的独立注册层已经过配置、模板与模型类导入检查。Intern-S2 注册层基于上游 `faa4b76a`，训练所用本地副本适配 Transformers 5.12 的 `create_causal_mask` 参数。原始权重按分片哈希保留。[Intern-S2 上游注册提交](https://github.com/vllm-project/vllm/commit/faa4b76afae3660efc8a5d48a8c7c2d37e0ffb05)

三款均已部署。首批 GPT-OSS 和 GLM DPO 初始化分别触发约 304 GiB 和 364.5 GiB 主机内存上限。FSDP2 改为 rank 0 加载、其余 rank 创建空模型，且为复制的持久缓冲区单独广播，兼容激活检查点包装生成的名称。GPT-OSS `1260353` 通过第 1 步（梯度范数 49.08）后在保存优化器状态时触发 PyTorch DCP `KeyError: 193`。两步诊断后续只导出最终策略权重。原 `checkpoint-1` 缺优化器状态和 `trainer_state.json`，按不完整断点保留。

GPT-OSS 和 GLM 基模评测经由无 AITER 的路径运行，原 AITER 分别因 GPT-OSS 专家偏置和 GLM `num_local_tokens` 参数不兼容失败。Intern-S2 修补 HCU RMSNorm 在关闭定制算子时的 `forward_native` 回退。完成的 GPT-OSS `1260354` 与 GLM `1260351` 固定贪心基模评测分别为 15/16、13/16，截断分别为 0、5 条。GLM 和 Intern-S2 在线配置改用 rollout TP4，保留八个 actor rank。三款的 REINFORCE++ 和 DAPO 依赖同款 GRPO 作业，避免在验证更新链路前重复触发兼容问题。

## 华中一区账号验证记录

2026-11-26，`sbatch --test-only` 显示当前账号累计限额为 **1 DCU / 16 CPU 核**。双卡短测至少需 2 DCU。上面的双卡示例申请 24 CPU 核，所以同时需要提高 CPU 额度，或在试跑时显式改为 16 核并重新测主机内存是否够用。矩阵默认单作业最多 8 DCU / 96 CPU 核。若多个数组并行运行，Slurm 还会按账号累计额度调度。

`runtime-check.sbatch` 用现有 1 DCU 校验镜像的 PyTorch、vLLM-DAS、verl-das 导入和 BF16 反向。它不会执行 GRPO。

作业 `1238507` 已完成离线依赖安装及联合预检。DAS PyTorch 2.10.0（HIP 6.3.26113）、vLLM-DAS 0.18.1 HCU 插件和 verl-das（verl 0.9.0）均在计算节点加载成功，单卡 BF16 矩阵乘法和反向传播通过。容器挂载计算节点的 HYHAL，避免镜像内同名运行库覆盖节点驱动。预检不包含生成、权重同步或 GRPO 参数更新。

## 单卡 GRPO 验证

2026-11-27，Qwen3-0.6B 在 1 张 BW1000 上跑完两步 GRPO（作业 `1240746`，`COMPLETED 0:0`，12 分 15 秒）。每步 4 题、每题 8 次采样，响应上限 1024 token。两步各落盘 32 条 BF16 rollout，权重同步分别为 1.78 和 1.81 秒，actor 梯度范数分别为 1.201 和 1.358。已导出最终 checkpoint，并比对同为 BF16 的权重，首层 MLP 的 `down_proj.weight` 有 52,657 / 3,145,728 个元素变化。16 道验证题训前和训后均为 8/16。日志在 `logs/bw-grpo-one-1240746.log`。作业结束时记录过 DataLoader 子进程被杀的提示，两步训练和最终权重导出均完成。

```bash
cd ~/dlrl-bw1000
sbatch --job-name=bw-grpo-one --gres=dcu:Hygon:1 --cpus-per-task=16 \
  --time=00:20:00 --output=logs/%x-%j.log scnet/worker.sbatch \
  qwen3-0.6b "$PWD/data/gsm8k-smoke" 2 4 8 1024 1
```

这个短测使用 BF16 rollout 和 actor 混合精度，actor 主权重仍用 FP32。当前海光镜像的 vLLM 路径关闭 CUDA 专用休眠分配器。重建厂商检出时，在应用厂商 bootstrap 后运行 `patch -d src/verl-das/third_party/verl -p1 < scnet/verl-rocm-expert-parallel.patch`，让 MoE 路由表修复仅在启用专家并行时执行。Qwen3-4B 单卡已经完成 BF16 验证生成及首次权重传输，默认配置在更新阶段达到 Slurm 主机内存上限。单卡短测的最终结果来自 0.6B。

## 单卡吞吐对照

使用同一份 Qwen3-0.6B 权重和冻结的 GSM8K 子集。固定数据采样种子、每步题数、每题采样数和响应上限。记录实际 token 数和响应截断率，因为拆批和执行顺序可能改变模型的生成结果。取第 2、3 步做稳态比较，第 1 步包含预热，第 4 步包含最终 checkpoint。保留生成、旧策略 log-prob、actor 更新和权重同步的分段耗时。

```bash
cd ~/dlrl-bw1000
sbatch --job-name=bw-perf-base --gres=dcu:Hygon:1 --cpus-per-task=16 \
  --time=00:25:00 --output=logs/%x-%j.log scnet/worker.sbatch \
  qwen3-0.6b "$PWD/data/gsm8k-smoke" 4 4 8 1024 1 --seed 427 --benchmark
sbatch --job-name=bw-perf-tuned --gres=dcu:Hygon:1 --cpus-per-task=16 \
  --time=00:25:00 --output=logs/%x-%j.log scnet/worker.sbatch \
  qwen3-0.6b "$PWD/data/gsm8k-smoke" 4 4 8 1024 1 --seed 427 --benchmark \
  --dynamic-token-budget 8192 --max-num-seqs 32
sbatch --job-name=bw-perf-combined --gres=dcu:Hygon:1 --cpus-per-task=16 \
  --time=00:25:00 --output=logs/%x-%j.log scnet/worker.sbatch \
  qwen3-0.6b "$PWD/data/gsm8k-smoke" 4 4 8 1024 1 --seed 427 --benchmark \
  --dynamic-token-budget 8192 --max-num-seqs 32 --graph
sbatch --output=logs/%x-%j.log scnet/benchmark-gemm.sbatch
```

`--benchmark` 同时把逐步指标写到训练目录的 `benchmark-metrics.jsonl`。`compare-perf.py BASE.jsonl TUNED.jsonl --config MODEL/config.json --peak-tflops 480` 输出两组吞吐与 actor MFU 估算，也接受含 `step:N -` 指标行的文本日志。480 TFLOP/s 是海光 verl-das FLOPS 表中的 BW1000 参考峰值。MFU 估算采用有效训练 token 和线性层前后向 FLOP，分母使用 actor 更新整段耗时。另行运行 `benchmark-gemm.sbatch` 获取本机 BF16 方阵吞吐。

2026-11-27，作业 `1241265` 跑完基线并导出 checkpoint。第 2、3 步处理 67,604 个训练 token，共耗时 190.41 秒，吞吐为 **355.1 token/s**。生成、旧策略 log-prob、actor 更新和同步中位耗时分别为 78.43、3.51、11.42、1.74 秒。响应截断率为 68.75%，actor 线性层 MFU 估算为 2.20%。逐步指标另存于集群的 `logs/bw-perf-base-1241265.metrics.log`。

作业 `1241266` 同时启用 32 路 rollout 和 8192 token 动态组批。第 2、3 步题目、参考答案及每步 32 条采样均与基线匹配。冻结数据和权重元数据的哈希也一致。

| 稳态指标 | 基线 | 32 路 rollout + 动态组批 |
| --- | ---: | ---: |
| 有效训练吞吐 | 355.1 token/s | 740.9 token/s（2.09×） |
| 每步中位耗时 | 95.20 s | 45.52 s |
| 生成 | 78.43 s | 35.20 s |
| 旧策略 log-prob | 3.51 s | 2.36 s |
| actor 更新 | 11.42 s | 6.12 s |
| 权重同步 | 1.74 s | 1.73 s |
| actor 线性层 MFU 估算 | 2.20% | 4.10% |
| actor 峰值分配显存的中位数 | 11.17 GiB | 24.83 GiB |
| 响应截断率 | 68.75% | 67.19% |

两组共处理 67,604 和 67,450 个训练 token。高截断率与两步的样本量限制了训练效果判断。32 路 rollout 与 8192 token 动态组批是单卡 0.6B 的显式配置。更大模型应按实测峰值显存和长序列压力重新选取 token 预算。

基线与优化组都跑完四步并导出权重，Slurm 用时分别为 14:44 和 11:02（含启动、首次预热、最终保存与导出）。与初始 BF16 权重对比，首层 `down_proj.weight` 分别有 68,215 和 65,386 个元素变化，两个导出张量均为有限值。

BF16 GEMM 作业 `1242188` 在相同节点 `a02r3n13` 测到 4096、8192 和 12288 方阵分别为 332.9、307.9、423.6 TFLOP/s。PyTorch 报告设备名 `BW`，架构 `gfx936`，80 个计算单元，63.98 GiB 显存。运行 `patch -d src/verl-das/third_party/verl -p1 < scnet/verl-bw1000-mfu.patch` 可让匹配该签名的 HIP 设备使用厂商表中的 `BW1000` 项。初次 GEMM 和图模式检查均在 `a02r3n12` 的 HIP 初始化阶段失败，重提到 `a02r3n13`。

作业 `1242189` 在基线上单独启用 `--graph`（vLLM PIECEWISE）。第 2、3 步吞吐为 **568.2 token/s（1.60× 基线）**，生成耗时 43.24 秒/步。该作业验证了原生 `perf/mfu/actor` 已能上报非零值。原生 MFU 公式含注意力运算及框架自身的计时边界，与上表的线性层估算口径不同。

组合配置作业 `1242610` 启用了 32 路 rollout、8192 token 动态组批及 PIECEWISE 图。第 2、3 步处理 67,183 个训练 token，稳态吞吐 **1181.5 token/s（3.33× 基线）**，中位耗时 28.43 秒/步。生成 18.11 秒，旧策略 log-prob 2.35 秒，actor 更新 6.11 秒，权重同步 1.76 秒。线性层 MFU 估算为 4.09%，原生 actor MFU 为 5.66%，actor 峰值显存分配中位数为 24.83 GiB，分配器保留中位数为 39.93 GiB，响应截断率为 67.19%。

四组稳态步的题目和每题采样数一致。组合配置在 9:52 内跑完四步并导出 checkpoint，首层 `down_proj.weight` 有 67,810 个 BF16 元素变化，所检查张量全部为有限值。相对基线的作业总用时减少约 33%，含初始化、最终保存与导出。
