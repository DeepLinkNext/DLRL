# 开发与文档索引

[DLRL 首页](../README.md) · [启动指南](../scripts/README.md) · [实验记录](experiments/README.md)

## 从命令到训练

| 层次 | 入口 | 负责内容 |
| --- | --- | --- |
| 组合选择 | [run_matrix.py](../scripts/run_matrix.py) | 筛选模型和算法，生成批次、执行及收集结果 |
| 平台分发 | [launch.py](../scripts/launch.py) | 解析模型键与算法，选择调度方式 |
| 远程执行 | [Hopper worker](../scripts/hopper_worker.sh) · [昇腾 SSH](../scripts/ascend_remote.py) · [Volcano](../scripts/ascend_volcano.py) | 提交、环境检查和产物回收 |
| 芯片适配 | [设备启动器](../ascend/launch.py) · [模型配置](../ascend/profiles.py) · [原生算法](../native/algorithms.py) | 生成训练参数、适配模型与算子 |
| 结果复核 | [结果说明](results.md) · [基线台账](experiments/RUNS.md) | 核查评测协议、训练指标与历史作业 |

## 平台指南

- **NVIDIA Hopper** — [H200 调度、批量提交与归档](platforms/hopper.md)
- **昇腾 910B2 / 910C** — [远程配置](platforms/ascend.md) · [本地环境](../ascend/README.md) · [原生框架](../native/README.md) · [910B2 基准](../ascend/benchmarks/qwen3-4b-grpo-910b2/README.md)
- **海光 BW1000** — [DTK 与 verl-das](platforms/BW1000.md) · [Slurm 脚本与补丁](../scripts/scnet/README.md)

## 数学任务

| 工作 | 脚本 |
| --- | --- |
| 准备 GSM8K | [全量数据](../prepare_gsm8k.py) · [固定子集](../prepare_gsm8k_subset.py) · [DPO 偏好对](../prepare_gsm8k_dpo_pairs.py) |
| 训练与奖励 | [GRPO](../run_math_grpo.sh) · [整数答案奖励](../math_integer_reward.py) · [数学奖励](../math_reward.py) |
| 评测 | [配对评测](../run_gsm8k_subset_pair.sh) · [结果比较](../compare_gsm8k_subset.py) · [数学评测](../eval_math.py) · [SGLang](../eval_math_sglang.py) |

## 代码任务

| 工作 | 脚本 |
| --- | --- |
| TACO | [贪心评测](../scripts/eval_taco_greedy.py) · [用例判定](../scripts/taco_judge.py) · [奖励](../scripts/taco_reward.py) |
| 代码生成与评分 | [生成](../generate_code.py) · [EvalPlus](../grade_evalplus.py) · [LiveCodeBench](../grade_livecodebench.py) |
| V6.1 联调 | [操作指南](../scripts/v61_milestone/README.md) · [DLTrain 回放](../scripts/dltrain_pandas_grpo.py) · [在线流程](../scripts/v61_milestone/run_online.py) · [Astropy 评测](../scripts/eval_astropy_deeplink.py) |

代码评测会执行模型生成的程序，请使用隔离的评测环境。历史脚本中有特定集群路径和环境变量，迁移前请核对。

## 修改与测试

根目录的脚本包含历史实验配方和远端作业需要的文件。[昇腾上传逻辑](../scripts/ascend_remote.py)按文件名打包，移动文件时需同步更新调用和打包路径。个人配置放在 `configs/local/`，本机结果分别写入 `dlrl-results/` 和 `v61-runs/`。

```bash
# 标准库测试，无需集群
python3 -m unittest discover -s tests

# 原生算法测试，需要 PyTorch
python3 -m unittest native.test_algorithms
```
