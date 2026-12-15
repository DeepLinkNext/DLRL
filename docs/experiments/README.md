# 实验记录

[DLRL 首页](../../README.md) · [结果核验](../results.md) · [文档索引](../README.md)

| 记录 | 内容 | 使用时注意 |
| --- | --- | --- |
| [Hopper 运行台账](RUNS.md) | 模型版本、作业编号、配置变更、重试与评测 | 以对应日期的配置和完成状态为准 |
| [H200 两步训练与配对评测](H200-2STEP16.md) | 逐组 loss、CE、logits、分数与卡时 | 16 题 × 每题 8 次，分母为 128 |
| [910B2 Qwen3-4B GRPO](../../ascend/benchmarks/qwen3-4b-grpo-910b2/README.md) | 训练指标与 Volcano 配置 | 按该作业的模型和测量窗口解读 |
| [BW1000 Slurm 记录](../../scripts/scnet/README.md) | 环境检查、单卡更新和吞吐对照 | 区分单卡试验与批量矩阵 |

历史记录保留当时的命令和文件路径。新作业请从[启动指南](../../scripts/README.md)开始。
