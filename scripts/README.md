# 实验启动指南

[DLRL 首页](../README.md) · [平台与脚本索引](../docs/README.md) · [结果核验](../docs/results.md)

以下命令都从仓库根目录执行。主入口是 [run_matrix.sh](run_matrix.sh)，由 [run_matrix.py](run_matrix.py) 解析组合并调用各平台的单组脚本。

## 1. 选择组合

```bash
bash scripts/run_matrix.sh 910B2 --models Qwen3_5-4B Intern-S1-mini --algorithms GRPO DPO --list
bash scripts/run_matrix.sh Hopper --pair Qwen3_5-4B:GRPO --pair Gemma4-E2B-IT:DAPO --list
```

第一条展开为四组，第二条只选两组。`--pair` 可以重复使用，不能与 `--models` 或 `--algorithms` 混用。名称见[实验范围](../README.md#实验范围)。

| 模式 | 行为 |
| --- | --- |
| `--list` | 在本地查找并打印脚本路径，无需配置 |
| `--plan` | 读取相应配置并生成计划，不提交训练 |
| `--check` | 按平台检查远端环境，需要访问权限。BW1000 不支持此矩阵选项 |
| 省略模式 | 执行选中的实验，默认逐组运行 |
| `--submit-only` | 提交后返回。Hopper 和 910B2 可批量提交，910C 限单组 |
| `--collect DIR` | 根据原批次目录收集结果。BW1000 的结果直接写在计算节点上 |

## 2. 准备环境

- [Hopper](../docs/platforms/hopper.md) 需要 SSH 别名、远端共享目录、调度权限和预置环境。
- [910B2 与 910C](../docs/platforms/ascend.md) 使用 [ascend.json](../configs/examples/ascend.json)。默认读取 `~/.config/dlrl/<芯片名>.json`。910C 通过 `--visible-devices` 指定已分配的卡号，数量须满足所选作业中的最大需求。
- [BW1000](../docs/platforms/BW1000.md) 需要在已分配的 DCU 节点传入 [bw1000.json](../configs/examples/bw1000.json)。在线算法使用 `data` 和 `verl_das`，DPO 使用 `pairs`。

示例仅配置 Qwen3.5-4B。增加模型时，在 `checkpoints` 中使用 [MODELS 映射](launch.py)右侧的模型键。将个人配置保存到 Git 忽略的 `configs/local/`，已有文件请保留。

```bash
mkdir -p configs/local
cp -n configs/examples/ascend.json configs/local/910B2.json
```

## 3. 先运行一组

编辑个人配置，填写 SSH 别名、设备数、环境脚本以及数据和权重的远端绝对路径。以下示例使用 Bash 数组复用参数。

```bash
job=(910B2 --config configs/local/910B2.json --pair Qwen3_5-4B:GRPO)
bash scripts/run_matrix.sh "${job[@]}" --plan
bash scripts/run_matrix.sh "${job[@]}" --check
```

检查通过并确认资源后，执行训练。

```bash
bash scripts/run_matrix.sh "${job[@]}"
```

也可以在目标 worker 上直接使用单组脚本。本地模式的 `plan` 是位置参数。请先设置 `MODEL`、`SPLIT` 和 `RUN`。

```bash
bash scripts/910C/run_Qwen3_5-4B_GRPO.sh plan \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
```

去掉 `plan` 会训练并导出权重。DPO 使用 `--pairs "$PAIRS"`，BW1000 在线训练还需 `--verl-das "$VERL_DAS"`。昇腾可用 `--capture-training` 采集逐步指标。本地配对评测和固定输入探针见[设备指南](../ascend/README.md)。

## 4. 批量提交与收集

Hopper 示例会实际提交两组。先确认分区、配额和远端环境。

```bash
bash scripts/run_matrix.sh Hopper --pair Qwen3_5-4B:GRPO --pair Gemma4-E2B-IT:DAPO --submit-only
```

将 `MATRIX_DIR` 设为提交时打印的批次目录，再执行收集。该目录含 `matrix.json`，每个组合保留独立的作业回执和结果。

```bash
bash scripts/run_matrix.sh Hopper --collect "$MATRIX_DIR"
```

[Hopper 调度与打包](../docs/platforms/hopper.md) · [910C 低卡配置与续跑](../docs/platforms/ascend.md) · [输出字段与核验](../docs/results.md)
