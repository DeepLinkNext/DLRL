# 昇腾 910B2 与 910C · 远程作业

[DLRL 首页](../../README.md) · [启动指南](../../scripts/README.md) · [文档索引](../../docs/README.md)

[本地环境与精度对齐](../../ascend/README.md) · [矩阵启动](../../scripts/README.md)

从仓库根目录执行。以下示例使用已分配的 worker，模型和数据填写远端绝对路径。

## 连接配置

在启动端的 `~/.config/dlrl/910C.json` 和 `~/.config/dlrl/910B2.json` 分别配置 SSH、环境、数据和模型路径。也可传入 `--config <文件>`。路径均以远端为准。配置样例使用已分配的单节点 worker。

配置文件见 [ascend.json](../../configs/examples/ascend.json)。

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

## 910C 低卡里程碑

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
