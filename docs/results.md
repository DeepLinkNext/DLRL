# 核验训练和评测结果

[DLRL 首页](../README.md) · [启动指南](../scripts/README.md) · [实验记录](experiments/README.md)

## 找到实验产物

先从提交时打印的批次目录打开 `matrix.json`，查找目标模型和算法的目录。默认输出根目录为 `dlrl-results/`，可通过 `--output-root` 修改。具体产物因平台和启动模式而异。

| 要核查的问题 | 优先查看 |
| --- | --- |
| 提交到哪里、用了多少卡 | `job.json` 中的作业标识、设备数和远端路径 |
| 是否发生参数更新 | `trainer.log`、`worker.log` 中的优化步、loss 和权重导出记录 |
| 数据是否一致 | `inputs.sha256` 及题目顺序、解码设置、评测脚本版本 |
| 哪些题的结果发生变化 | `result.json` 与 `gsm8k-subset-v1/` 中的逐题输出 |
| 每步训练信号 | `training-ce/step-*.json` 和 `training-logits/step-*.pt` |
| 批次耗时和利用率 | 支持汇总的平台查看 `results.tsv`，并回查框架日志和计时范围 |

## 三种比较方法

1. **配对正确率**。固定题目、顺序和判分方式。一次贪心解码的 16 题结果按 `x/16` 表示，一题对应 6.25 个百分点。[旧版 H200 记录](experiments/H200-2STEP16.md)按 `x/128` 统计，不能直接相减。
2. **训练 CE 和 logits**。CE 取有效回答 token 的平均负对数似然，DPO 取 chosen 回答。训练批次采集的位置可能不同，跨平台复核应使用相同权重、分词和固定续写。
3. **数值对齐**。用[固定输入探针](../ascend/step_parity.py)比较全词表 logits。检查全局与最差 token 的相对 L2、最大绝对误差、RMSE 和 top-1 一致率。最差 token 相对 L2 阈值 `0.05` 对应 5%，更严格的阈值可用 `0.01`。训练与 rollout 的逐 token 对数概率另见[对齐指南](../ascend/README.md)。

## 性能指标

复算 [Actor MFU](../scripts/compare_ascend_actor_work.py) 时记录预热步数、设备数、单设备同精度稠密峰值、每 token FLOPs 和 Actor 更新耗时。整步耗时还包含采样等阶段。比较不同平台时要对齐统计窗口，并保留每次运行的原始记录。
