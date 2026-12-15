# DLRL

DLRL 用于在不同算力平台上开展数学与代码任务的强化学习实验。通过统一的启动入口选择模型和算法，在各平台运行训练、导出权重，并用固定题集比较训前和训后的表现。

[快速开始](#快速开始) · [平台配置](#平台配置) · [项目联调](scripts/v61_milestone/README.md) · [实验记录](docs/experiments/) · [开发与文档索引](docs/README.md)

## 快速开始

在仓库根目录打开 Bash。查看实验组合只需要 Python 3.9+，无需安装训练框架、登录集群或分配加速卡。

```bash
# 查看昇腾 910B2 的全部 24 个组合
bash scripts/run_matrix.sh 910B2 --list

# 只查看一组
bash scripts/run_matrix.sh 910B2 --pair Qwen3_5-4B:GRPO --list
```

第二条命令输出 `scripts/910B2/run_Qwen3_5-4B_GRPO.sh`。要查看这组实验将使用的设备数、训练步数和评测设置，可用示例配置生成计划。

```bash
bash scripts/run_matrix.sh 910B2 --pair Qwen3_5-4B:GRPO \
  --config configs/examples/ascend.json --plan
```

示例使用占位路径。正式运行前，按下表配置目标平台，再按照[启动指南](scripts/README.md)检查环境、执行单组实验和收集结果。**省略模式参数会实际运行所选实验，省略模型与算法筛选会选择全部 24 组。**

## 平台配置

| 平台 | 命令参数 | 运行方式 | 指南 |
| --- | --- | --- | --- |
| NVIDIA Hopper | `Hopper` | 通过 SSH 提交 H200 基线作业 | [调度与归档](docs/platforms/hopper.md) |
| 昇腾 910B2 | `910B2` | 已分配的计算节点或 Volcano 作业 | [远程启动](docs/platforms/ascend.md) · [环境与精度对齐](ascend/README.md) |
| 昇腾 910C | `910C` | 在已分配的 NPU 上依次运行 | [设备分配与续跑](docs/platforms/ascend.md) |
| 海光 BW1000 | `BW1000` | 在 DCU 节点运行，或使用 Slurm | [DTK 与 verl-das](docs/platforms/BW1000.md) · [Slurm](scripts/scnet/README.md) |

## 实验范围

每个平台提供 6 款模型 × 4 种算法的启动脚本。下列名称可以直接传给 `--models` 和 `--algorithms`。

| 类别 | 参数值 |
| --- | --- |
| 模型 | `Qwen3_5-4B`、`Intern-S1-mini`、`Intern-S2-Preview`、`Gemma4-E2B-IT`、`gpt-oss-20b`、`GLM-4_7-Flash` |
| 在线训练 | `GRPO`、`REINFORCEpp`（REINFORCE++ Baseline）、`DAPO` |
| 离线偏好对照 | `DPO` |

96 个入口表示可选择的配置。各组合的完成状态和成绩见[实验记录](docs/experiments/)。比较结果前请核对题集、解码方式、采样次数和权重版本。

## 按任务查找

- **复核 GSM8K 结果** — 查看[训练与评测产物](docs/results.md)，区分配对正确率、逐步 CE 和全词表 logits 误差。
- **开发训练算法** — 查看[原生算法与模型适配](native/README.md)以及[昇腾算子和基准测试](ascend/benchmarks/)。
- **运行代码任务** — 查阅 [TACO 与代码评测脚本](docs/README.md#代码任务)。
- **联调 Intern-S2-Preview 35B** — 按 [V6.1 指南](scripts/v61_milestone/README.md)选择 DLTrain 奖励回放或 veRL 在线 GRPO 流程。
