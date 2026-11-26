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

```bash
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --check
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh
```

`--plan` 打印分区、卡数和输出目录，`--check` 在开发机检查训练资产。直接执行会通过 `gpu_run` 提交到 `agentp`，等待作业结束并下载结果。在线算法默认 8 卡，DPO 默认 4 卡。GPU 节点上的 worker 会核对设备型号。可用 `--partition` 指定其他分区。

如果希望退出终端后再收集，提交时传入 `--submit-only`，之后使用终端打印的回执目录。

```bash
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --submit-only
bash scripts/Hopper/run_Qwen3_5-4B_DPO.sh --collect "$RUN_DIR"
```

Hopper 复用浦江共享盘上的模型快照、框架环境和 `subset-two-v1` 配方。在线训练使用固定的 GSM8K 训练子集，DPO 使用冻结的偏好对。训前、训后在相同的 16 道 GSM8K test 上各生成 8 次，每侧共 128 个答案。具体口径见 [H200 两步实验](../H200-2STEP16.md)。

结果默认下载到 `dlrl-results/<run>/`，可用 `--output-root` 修改。

| 文件 | 内容 |
| --- | --- |
| `job.json` | 作业 ID、状态、卡数和远端目录 |
| `result.json` | 两步 CE、对应 logits 文件，以及 16 题配对评测结果 |
| `training-ce/step-{1,2}.json` | 训练批次中有效回答 token 的平均 NLL，单位 nat/token。DPO 取 chosen 回答 |
| `training-logits/step-*.pt` | 每步采集一个位置的全词表原始 logits。slime 每步保存两个 TP 分片 |
| `trainer.log`、`worker.log` | 框架训练 loss 和 worker 日志 |
| `gsm8k-subset-v1/` | 训前、训后分数及增益 |

最终权重保存在远端作业目录的 `final/`。产物和评测检查通过后，worker 清理该次作业的续训优化器和断点。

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

直接启动会上传当前 DLRL 运行代码，在远端执行两次优化器更新，并使用同一份固定 16 道 GSM8K test 做训前训后采样评测。和 Hopper 一样支持 `--submit-only`、`--collect DIR` 和 `--output-root`。结果下载到 `dlrl-results/<run>/`。其中 `result.json` 汇总两步训练 loss、有效回答 token CE、全词表 logits 文件和评测分数。在线记录 verl 的总 actor loss 和 policy-gradient loss，DPO 记录 TRL 的 DPO loss 和 chosen 回答 CE。logits 每步保存一个真实训练回答位置。训练及评测通过后，远端保留 `training/final/` 并清理该次续训断点。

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
