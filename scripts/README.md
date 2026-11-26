# DLRL 启动脚本

`Hopper/`、`910C/`、`910B2/` 和 `BW1000/` 各有 24 个入口，覆盖 Qwen3.5-4B、Intern-S1-mini、Intern-S2-Preview、Gemma 4 E2B IT、gpt-oss-20b 和 GLM-4.7-Flash。算法为 GRPO、REINFORCE++、DAPO 和 DPO。文件名里的 `REINFORCEpp` 对应 REINFORCE++ Baseline 变体，DPO 为离线对照。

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

## 910C、910B2 和 BW1000

在对应设备的 worker 上，以目标芯片的 Python 环境运行。非 Hopper 入口默认两步，复用原有原生启动器，需要传入模型和数据所在的本地路径。

```bash
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh plan \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
```

DPO 传 `--pairs "$PAIRS"`。BW1000 的在线训练还需传入 `--verl-das "$VERL_DAS"`。在这些设备上，入口负责启动训练与导出，配对评测和固定输入的 CE/logits 探针使用设备指南中的独立命令。

- [Ascend 环境、评测及数值对比](../ascend/README.md)
- [BW1000 环境、评测及数值对比](../BW1000.md)
