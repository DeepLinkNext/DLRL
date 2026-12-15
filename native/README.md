# DLRL 昇腾训练框架

[DLRL 首页](../README.md) · [启动指南](../scripts/README.md) · [文档索引](../docs/README.md)

目标是在 910B2 和 910C 上实现自己的 RL 训练循环、批处理、权重同步和指标记录。基础层复用 PyTorch、torch_npu、HCCL 和 vLLM-Ascend。verl、slime、NeMo RL 和 TRL 的现有配方提供数值与性能对照。

## 训练接口

| 层 | 职责 |
| --- | --- |
| 模型适配 | 原始 tokenizer 和 chat template、训练前向、昇腾算子选择、HF 权重导出 |
| 在线采样 | vLLM-Ascend 生成，记录请求 ID、策略版本、完整 token ID 和采样 log-prob，校验权重切换后再收批 |
| 批处理 | 按 prompt 成组完成后打分，对 DAPO 进行动态筛选和补采；按序列长度分桶，再分发给训练进程 |
| Actor | FSDP2 + HCCL，按有效 token 或有效序列跨卡归一化；每次更新记录训练 loss、梯度范数、CE 和 logits |
| 离线训练 | DPO 使用固定 chosen/rejected，缓存冻结参考策略 log-prob，复用 Actor 后端 |
| 评测 | 固定 GSM8K 16 题，单次贪心解码，保留评分、生成长度与截断数 |

`algorithms.py` 已实现四种目标的 PyTorch 计算。GRPO 用组内样本标准差，REINFORCE++ 采用 Baseline 变体，DAPO 保留组筛选与 token 归一化，DPO 采用完整回答 log-prob 的 sigmoid 损失。采样、分布式更新、checkpoint 和部署复用接口仍待接入。

## 模型与芯片验证

模型范围为 Qwen3.5-4B、Intern-S1-mini、Intern-S2-Preview、Gemma 4 E2B IT、gpt-oss-20b 和 GLM-4.7-Flash。各自在 910B2 和 910C 上逐项验证 GRPO、REINFORCE++、DAPO 和 DPO。模型适配按实际需要实现 GDN、MoE/MLA、Gemma 的共享 KV 和 gpt-oss 的 Harmony/BF16 权重。

先在 Qwen3.5-4B 上分层核对：

1. 同输入比较算子前向和反向，再用原始权重比较整模型响应 token log-prob 和梯度。
2. 用冻结的 rollout 或偏好对验证两个更新，核对 loss、CE、梯度范数和更新后的权重。训练和采样使用的策略版本必须一致。
3. 用相同的 prompt、样本数、长度上限和卡数做两步端到端对照。分别记录 Actor MFU、AICore 占用、各阶段 token/s、峰值显存和卡时，再测固定 16 题训前训后分数。

GDN 的隔离验证使用 [gdn.py](../ascend/benchmarks/gdn.py)。优先测已移植的前反向，再评估按长度分桶、释放不需要的 FP32 logits、减少 offload 和训练与采样重叠。每项优化先做固定 token 对照。

## 910C 首轮实测

使用 A3、PyTorch 2.10.0、torch_npu 2.10.0.post4、Transformers 5.5.4。基准用 Qwen3.5-4B 的 32 个 value heads 和 128 维 head，BF16 输入、每批一条序列。计时排除首次编译和预热。

| 序列长度 | FLA 0.6.0 GDN 前反向加速 | 分块求逆 GDN 前反向加速 |
| ---: | ---: | ---: |
| 512 | 5.77× | 2.73× |
| 2,048 | 11.71× | 2.04× |
| 4,096 | 12.50× | 1.56× |
| 8,192 | 18.91× | — |
| 16,384 | 33.39× | — |

FLA 0.6.0 单算子的前向和输入梯度相对 L2 最大约 0.69%。分块求逆在 512、2,048、4,096 的误差均低于 0.003%。FLA 0.5.2 在当前运行栈出现非有限值。

[qwen_actor.py](../ascend/benchmarks/qwen_actor.py) 在一张 910C 上加载原始 4B 权重，从已保存的 rollout 文本选取固定 token 前缀，对末尾 64 个目标 token 求 CE 并做整模型前反向。保持 BF16 Q/K 归一化且 GDN 内部输入改用 FP32 的 FLA 方案，整模型探针加速 4.79–5.71×，首个 GDN 层 QKV 参数梯度相对 L2 为 40.1–63.3%。分块求逆的整模型探针加速 1.82–3.21×，同一梯度误差为 23.6–88.0%。PyTorch 原路径重复运行的梯度相对差为 1.1–1.5%，响应 log-prob 一致。这些候选保留在独立验证入口中，尚未用于正式训练。完整 RL MFU 需要含采样、跨卡更新和权重同步的两步对照。

在装有 Transformers 和 torch_npu 的隔离 Ascend 环境运行：

```bash
# Triton 候选需要隔离安装 fla-core==0.6.0，保留已经匹配的 torch_npu 和 Triton-Ascend。
python -m ascend.benchmarks.gdn --config "$MODEL/config.json" --lengths 512 2048 4096 8192 16384
python -m ascend.benchmarks.qwen_actor --checkpoint "$MODEL" --rollout "$ROLLOUT" --backend triton_fp32
DLRL_TEST_DEVICE=npu python -m unittest native.test_algorithms
```
