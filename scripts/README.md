# DLRL 启动脚本

`Hopper/`、`910C/`、`910B2/` 和 `BW1000/` 各有 24 个入口，覆盖 Qwen3.5-4B、Intern-S1-mini、Intern-S2-Preview、Gemma 4 E2B IT、gpt-oss-20b 和 GLM-4.7-Flash。算法为 GRPO、REINFORCE++、DAPO 和 DPO。文件名里的 `REINFORCEpp` 对应 REINFORCE++ Baseline 变体，DPO 为离线对照。

## 单芯片批量启动

在 DLRL 根目录执行。传入芯片名即可选择该芯片的全部 24 组。可用 `--models` 和 `--algorithms` 选择子矩阵，或重复传入 `--pair 基模:算法` 选择具体组合。模型和算法名称同单组脚本文件名。

```bash
bash scripts/run_matrix.sh 910B2 --models Qwen3_5-4B Intern-S1-mini --algorithms GRPO DPO --plan
bash scripts/run_matrix.sh 910B2 --models Qwen3_5-4B Intern-S1-mini --algorithms GRPO DPO
bash scripts/run_matrix.sh Hopper --pair Qwen3_5-4B:GRPO --pair Gemma4-E2B-IT:DAPO --submit-only
bash scripts/run_matrix.sh Hopper --collect "$MATRIX_DIR"
```

默认逐组训练、评测并收回结果。Hopper 和 910B2 可加 `--submit-only` 逐组提交到队列，再用终端打印的批次目录运行 `--collect`。每组继续使用独立回执和结果目录，批次根目录 `matrix.json` 记录执行和收集状态。

910C 通过 `--visible-devices "$ALLOCATED_NPU_IDS"` 接收已分配的卡号。只跑 DPO 时默认传 4 张卡。混跑在线算法和 DPO 时默认传 8 张卡，DPO 复用其中前 4 张。批量启动时逐组复用这些卡。BW1000 在已分配的 DCU worker 上通过 `--config FILE` 运行，JSON 中的 `checkpoints` 用模型键（如 `qwen35-4b`）映射到模型路径，在线训练使用 `data`、`verl_das`，DPO 使用 `pairs`。

## 从 Mac mini 启动 H200

在 Mac mini 上打开包含本目录的 DLRL 工作副本，从 DLRL 根目录执行。启动端使用 Python 3.9+ 和现有的 PJLab SSH 别名。Mac mini 使用 `PJT`，配置了 `PJT-via-Fudan` 的机器优先使用该别名。可用 `--ssh-host` 或 `DLRL_SSH_HOST` 指定别名。

### 里程碑运行与归档

```bash
bash scripts/submit_hopper_milestone.sh --ssh-host PJT --check
bash scripts/submit_hopper_milestone.sh --ssh-host PJT
bash scripts/submit_hopper_milestone.sh --collect "$MATRIX_DIR"
bash scripts/submit_hopper_milestone.sh --archive "$MATRIX_DIR"
```

里程碑入口覆盖 24 组，每组两步更新。评测固定 16 题、batch 16、每题贪心生成 1 次，生成上限 8192。按 `x/16` 记分。每组写出自己的评测参数，避免混入旧版每题 8 次的结果。DPO 是离线对照，REINFORCE++ 使用 Baseline 变体。

Qwen3.5-4B 的 GRPO 和 REINFORCE++ 用 1 卡，Intern-S1-mini 的这两组用 2 卡。四组的短负载均为每步 8 题、每题采样 8 次、训练回复上限 4096。单卡 GRPO 已验证过一步，里程碑的两步及其他缩卡配置需实跑。其余 14 组在线实验沿用 8 卡，6 组 DPO 沿用 4 卡。需要使用原基线卡数和训练负载时，改用 `submit_hopper_matrix.sh`。

默认每组独立提交。加 `--pack-8 --partition share` 可把多组放进同一个 8 卡作业，组内串行执行，每组只看见自己的 GPU 数。组内成员共享集群作业 ID，各自有退出状态和产物目录。串行打包期间整个分配仍占 8 卡。能单组调度时优先独立提交。先加 `--plan` 可检查分配和每个成员卡数。

使用 `--partition agentp --serial-8-partition agent` 时，1、2、4 卡的组在 `agentp` 独立提交，所有 8 卡组复用 `agent` 的同一个 8 卡作业串行执行。各组仍归入同一个批次目录。

回执和 `results.tsv` 保存浦江 H 集群作业直达链接，根据实际 namespace 和 RJob ID 生成。已有回执如果包含这两项信息，可用 `--report` 补齐链接。其他控制台入口可通过 `DLRL_RJOB_URL_TEMPLATE` 覆盖，变量为 `{namespace}` 和 `{job_id}`。

`results.tsv` 汇总逐步训练 loss、回答 token CE、训练 MFU、logits 文件数、评测和耗时。MFU 保留框架来源。verl 取 `perf/mfu/actor`，slime 将每卡 actor TFLOPS 除以对应 H200 型号的 dense BF16 峰值，NeMo RL 使用其训练 MFU 日志。NeMo AutoModel 未输出该指标时保留空值。各框架的 MFU 均针对训练阶段，按其 FLOPs 估计口径解释。[NVIDIA H200 规格](https://www.nvidia.com/en-us/data-center/h200/)

压缩归档包含作业回执、训练与评测脚本、数据指纹、提交与运行日志、逐步 CE 和 logits、逐题评分及汇总。训练 logits 沿用各配方对真实训练位置的记录。H200 和国产卡的固定答案 CE、平均 logits 相对误差仍由独立探针计算。最终权重路径记录在回执中，权重留在共享盘。

### 一次提交 6 个基模 × 4 种算法

```bash
bash scripts/submit_hopper_matrix.sh --ssh-host PJT --check
bash scripts/submit_hopper_matrix.sh --ssh-host PJT
```

第一条检查 24 个配方及冻结数据，第二条通过 H 集群开发机的 `gpu_run` 提交全部 24 组并返回。默认 `agentp`，在线训练每组 8 卡。Intern-S2-Preview DPO 使用 8 卡，其余 DPO 每组 4 卡。选择其他分区时可用 `--partition`。例如 `--partition share --dpo-partition agentp` 将两类作业分别提交。加 `--plan` 可在本地查看分区、卡数、主机内存和结果路径。也可用 `--pair Qwen3_5-4B:GRPO` 或 `--models`、`--algorithms` 限定范围。

把提交时打印的批次目录赋给 `MATRIX_DIR`，之后可集中收集结果。

```bash
bash scripts/submit_hopper_matrix.sh --collect "$MATRIX_DIR"
bash scripts/submit_hopper_matrix.sh --report "$MATRIX_DIR"
```

`--collect` 等待各作业进入终态，下载已有记录并更新 `results.tsv`。表里保留作业状态、两步训练 CE、logits 文件数、训前训后正确数和增益。失败作业也保留已有产物。提交有中断时，先检查 `matrix.json` 和组内 `job.json` 回执，再用 `--pair` 提交需要重试的组合。`--report` 可离线从已下载的回执和结果重建汇总。

### 单组运行

```bash
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --check
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh
```

`--plan` 打印分区、卡数、主机内存和输出目录，`--check` 在开发机检查训练资产。直接执行会通过 `gpu_run` 提交到 `agentp`，等待作业结束并下载结果。GPU 节点上的 worker 会核对设备型号。可用 `--partition` 指定其他分区。

如果希望退出终端后再收集，提交时传入 `--submit-only`，之后使用终端打印的回执目录。

```bash
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --submit-only
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --collect "$RUN_DIR"
```

Hopper 复用浦江共享盘上的模型快照、框架环境和 `subset-two-v1` 配方。在线训练使用固定的 GSM8K 训练子集，DPO 使用冻结的偏好对。新作业训前、训后各用固定的 16 道 GSM8K test 做一次贪心解码，评测批大小为 16。历史的 8 次采样结果见 [H200 两步实验](../H200-2STEP16.md)。

这里的逐步 CE 和 logits 来自实际训练 batch。跨硬件的固定答案 CE 和平均全词表 logits 相对误差使用 [固定输入探针](../ascend/step_parity.py)。

结果默认下载到 `dlrl-results/<run>/`，可用 `--output-root` 修改。

| 文件 | 内容 |
| --- | --- |
| `job.json` | 作业 ID、状态、卡数和远端目录 |
| `inputs.sha256` | 冻结的 train/dev/test 数据指纹，以及该组使用的 slime JSONL 或 DPO 偏好对指纹 |
| `result.json` | 两步 CE、对应 logits 文件，以及 16 题配对评测结果 |
| `training-ce/step-{1,2}.json` | 训练批次中有效回答 token 的平均 NLL，单位 nat/token。DPO 取 chosen 回答 |
| `training-logits/step-*.pt` | 每步采集一个位置的全词表原始 logits。slime 每步保存两个 TP 分片 |
| `trainer.log`、`worker.log` | 框架训练 loss 和 worker 日志 |
| `gsm8k-subset-v1/` | 训前、训后的逐条生成与判题记录、分数及增益 |

最终权重保存在远端作业目录的 `final/`。产物和评测检查通过后，worker 清理该次作业的续训优化器和断点。

Hopper 上的 NeMo 配方先保存一个包含优化器状态的分布式续训断点。训练进程退出后，一个 CPU 进程合并并校验 HF 权重。合并或评测失败时保留续训断点。单组和矩阵提交均可用 `DLRL_HOPPER_CPU_PER_GPU` 和 `DLRL_HOPPER_MEM_PER_CPU` 覆盖 CPU 核数和每核主机 RAM（GiB）。串行作业的主机内存覆盖最高需求成员，实际申请值写进回执。

## 从 Mac mini 启动 910C / 910B2

在 Mac mini 的 `~/.config/dlrl/910C.json` 和 `~/.config/dlrl/910B2.json` 分别配置 SSH、环境、数据和模型路径。也可传入 `--config <文件>`。路径均以远端为准。配置样例使用已分配的单节点 worker。

```json
{
  "ssh_host": "PJT-D",
  "scheduler": "worker",
  "environment": "/remote/dlrl/activate.sh",
  "run_root": "/remote/dlrl/runs",
  "data": "/remote/data/gsm8k-dlrl-short16-v1",
  "pairs": "/remote/data/dpo-controlled-pairs.jsonl",
  "devices": 8,
  "dpo_devices": 4,
  "checkpoints": {"qwen35-4b": "/remote/models/Qwen3.5-4B"}
}
```

环境脚本负责激活目标芯片的 Python、CANN 和 ATB。在线运行需要 verl 0.9.1，DPO 需要 TRL 0.29.0，评测使用与芯片匹配的 vLLM-Ascend 和 math-verify。910B2 使用 A2 环境，910C 使用 A3。支持在项目配置中按模型设置 `online` 中的 `batch`、`response_tokens`、`rollout_tp`、`max_num_seqs`、`rollout_memory` 和 `offload`。

```bash
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh --check
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh --visible-devices "$ALLOCATED_NPU_IDS"

bash scripts/910B2/run_Qwen3_5-4B_GRPO.sh --check
bash scripts/910B2/run_Qwen3_5-4B_GRPO.sh
```

`worker` 在 SSH 目标上运行，需要传入已分配的卡号。可在长期保留的 worker 配置中写入 `visible_devices`。浦江 910B2 使用 `"scheduler": "volcano"`，在 `volcano` 中填写本机 kubeconfig 路径、namespace、queue、A2 镜像、NPU 资源、节点选择器、共享 PVC、离线 wheel 根目录和固定数据 ConfigMap。训练挂载 PVC 到 `/shared`，挂载数据到 `/frozen`。`--check` 使用 Kubernetes 服务端 dry-run。kubeconfig 放在本机配置目录。

910C 的全局评测锁默认位于执行节点的 `/tmp/dlrl-910c-eval-<UID>/.910c-eval.lock`。若配置了 `worker_lock_root`，请为同一节点上的作业指定相同的节点本地目录。评测产物仍写入原作业目录。

直接启动会上传当前 DLRL 运行代码，在远端执行两次优化器更新。训前、训后各用同一份固定 GSM8K test 16 题做一次贪心解码，评测批大小为 16，每侧共 16 个答案。和 Hopper 一样支持 `--submit-only`、`--collect DIR` 和 `--output-root`。结果下载到 `dlrl-results/<run>/`。其中 `result.json` 汇总两步训练 loss、有效回答 token CE、全词表 logits 文件和评测分数。在线记录 verl 的总 actor loss 和 policy-gradient loss，DPO 记录 TRL 的 DPO loss 和 chosen 回答 CE。logits 每步保存一个真实训练回答位置。训练及评测通过后，远端保留 `training/final/` 并清理该次续训断点。

### 910C 低卡里程碑

Mac mini 使用独立的 `~/.config/dlrl/910C-milestone.json`，其中 `devices_by_model` 和
`dpo_devices_by_model` 可按模型覆盖在线和 DPO 卡数。启动器逐组复用已分配的卡。
试验配置在线每步 4 道题、每题 4 条训练 rollout、回答上限 4096 token。
DPO 每步 4 对固定离线偏好。评测使用同一份固定的 16 题，每侧 batch 16、每题 1 个贪心答案。
两步短跑用于验证参数更新和端到端工作流，小样本分数每答对一题变化 6.25 个百分点。

```bash
bash scripts/run_matrix.sh 910C --config "$HOME/.config/dlrl/910C-milestone.json" \
  --visible-devices "$ALLOCATED_NPU_IDS" --plan
bash scripts/run_matrix.sh 910C --config "$HOME/.config/dlrl/910C-milestone.json" \
  --visible-devices "$ALLOCATED_NPU_IDS"
bash scripts/run_matrix.sh 910C --archive "$MATRIX_DIR"
```

若矩阵控制器已退出，可用 `bash scripts/run_matrix.sh 910C --resume "$MATRIX_DIR"` 接续已知作业和待启动组合。
收到 PID 的作业会继续收集结果。提交状态未知时先核对 worker。

`results.tsv` 和单次运行的 `result.json` 汇总两步 loss、CE、logits 文件及训测耗时。
在线 MFU 使用 verl 的 Actor 指标。DPO 用相同的 FLOP 估算器记录优化步 MFU，计时不含 reference
预计算。模型缺少匹配的估算器时写入原因，并保留 NPU 采样记录。NPU 卡时按已分配卡数乘以
worker 端到端耗时计算，含初始化与两侧评测。归档含 worker 启动命令、精确训练参数、日志、
输入及源文件校验和、逐题评测结果和诊断数据。SSH 直接启动的 receipt 记录 worker PID 和
`worker_uri`。通过有 Web 控制台的调度器提交时才能生成对应的任务详情链接。

## Ascend 和 BW1000 本地启动

在对应设备的 worker 上，以目标芯片的 Python 环境运行。非 Hopper 入口默认两步，复用原有原生启动器，需要传入模型和数据所在的本地路径。

```bash
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh plan \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
```

DPO 传 `--pairs "$PAIRS"`。BW1000 的在线训练还需传入 `--verl-das "$VERL_DAS"`。本地入口负责启动训练和导出，配对评测及固定输入探针使用设备指南中的独立命令。Ascend 本地入口也可显式传入 `--capture-training` 采集两步训练指标。

- [Ascend 环境、评测及数值对比](../ascend/README.md)
- [BW1000 环境、评测及数值对比](../BW1000.md)
