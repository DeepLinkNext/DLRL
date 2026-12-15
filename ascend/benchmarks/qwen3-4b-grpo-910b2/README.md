# Qwen3-4B + GRPO 在 910B2 上的 Actor MFU

[DLRL 首页](../../../README.md) · [启动指南](../../../scripts/README.md) · [文档索引](../../../docs/README.md)

2026-11-29 在 `vc-ams-deepseek` 的 `llm-test` 命名空间运行作业 `dlrl-910b2-qwen3-4b-grpo-mfu-r3`。单节点 8 张昇腾 910B2 完成 4 次策略更新。第 1 步作为预热，第 2–4 步的 Actor MFU 中位数为 **24.34%**，最低 **23.53%**。

## 运行配置

| 项目 | 实际配置 |
| --- | --- |
| 调度 | Volcano `default` 队列，单 Pod × 8 NPU，申请 24 CPU、160 GiB 内存，Pod 运行上限 2 小时 |
| 镜像 | `registry2.d.pjlab.org.cn/ccr-huawei-infer/vllm-ascend:v0.30.0rc1-a2`，使用平台的 `registry-pjlab` 拉取凭证 |
| 运行时 | Python 3.12，离线 wheel 覆盖为 verl 0.9.1、vLLM 0.23.0、vLLM-Ascend 0.23.0、Transformers 5.5.4、TransferQueue 0.1.11 |
| 基模 | `Qwen/Qwen3-4B`，修订 `1cfa9a7208912126459214e8b04321603b3df60c`。实测通过镜像下载到 Pod 的 `/work/Qwen3-4B` |
| 数据和奖励 | 固定 GSM8K train 128 题、dev 32 题。奖励使用训练源码包里的 `math_integer_reward.py::compute_score`，数据种子 427 |
| GRPO | verl V1 同步模式，4 步，每步 32 prompts × 4 responses，PPO mini-batch 32 prompts，LR `1e-6`，clip low/high `0.20/0.28`，开启 thinking |
| Actor | FSDP2、SDPA、去 padding、动态批处理、梯度检查点，动态 token 上限 6144/卡。关闭参数与优化器 CPU offload、Torch compile 和 KL loss |
| Rollout | vLLM-Ascend，BF16、TP1、eager、温度 0.7、top-p 0.95，prompt/response 各上限 2048 tokens。开启 chunked prefill、prefix cache、旧策略 log-prob 动态批处理 |
| 基准输出 | 控制台日志和 Pod 内 `/work/qwen3-4b-grpo-mfu/benchmark-metrics.jsonl`。关闭验证和 checkpoint 保存 |

## 启动与收集

[Volcano 作业清单](volcano-job.json) 是 r3 实际提交的配置，包含安装、模型下载、NPU 预检和完整的 `python -m verl.trainer.main_ppo` 参数。从 DLRL 根目录执行，使用已连通、可在 `llm-test` 创建 Volcano Job 的 `KUBECONFIG`。

```bash
recipe=ascend/benchmarks/qwen3-4b-grpo-910b2/volcano-job.json
job="dlrl-910b2-qwen3-4b-grpo-mfu-$(date +%y%m%d%H%M%S)"
manifest="$(mktemp)"
python3 - "$recipe" "$job" > "$manifest" <<'PYTHON'
import json
import sys
from pathlib import Path

job = json.loads(Path(sys.argv[1]).read_text())
job["metadata"]["name"] = sys.argv[2]
job["spec"]["tasks"][0]["template"]["metadata"]["labels"]["app"] = sys.argv[2]
json.dump(job, sys.stdout)
PYTHON

kubectl -n llm-test create --dry-run=server -f "$manifest"
kubectl -n llm-test create -f "$manifest"
kubectl -n llm-test get vcjob "$job"
kubectl -n llm-test get pods -l "app=$job"

# 容器启动后收集控制台日志
kubectl -n llm-test logs -f "${job}-train-0" | tee "$job.log"

# 查看完整容器启动脚本
python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["spec"]["tasks"][0]["template"]["spec"]["containers"][0]["command"][2])' "$recipe"
```

清单依赖 `a3-weight-share` PVC、`dlrl-910b2-source-1126` 和 `dlrl-910b2-gsm8k-2step16-v1` 两个 ConfigMap。PVC 以只读方式挂载到 `/shared`，wheel 目录为 `/shared/jitao-dlrl-910b2-20261126/wheels`。若复用 `/shared/Qwen3-4B`，先确认权重修订与上表一致。当次镜像使用 tag，未留档 digest。

下列 SHA-256 来自对现存集群 ConfigMap 的复核。ConfigMap 可更新，复跑前可据此比对。

| 输入 | SHA-256 |
| --- | --- |
| `/source/dlrl.tar.gz` | `41fa9df78444b2cd826103f4160f7a8c23f88b6f340fc2f1ba00d7f1983f9dbf` |
| 源码包内 `math_integer_reward.py` | `29184436f218bc22697083220fe53383fd2f2cc1aaf55f4232b4df2e638c82c1` |
| `/frozen/train.parquet` | `236223998e728e7372058f4f4fab8eac3e9ef73c3d723bbc415bcd80a7efd534` |
| `/frozen/dev.parquet` | `d217dde207fd23d94b12586fbc5a6e19fd5908898ecca786e954b83fe4cb9c19` |

## 逐步结果

MFU 取 verl 的 `perf/mfu/actor`，使用框架对 Actor 更新阶段的 FLOP 估算及计时。910B2 峰值按当次运行时报告的每卡 354 TFLOP/s。此口径排除 rollout 和旧策略 log-prob 计算。[metrics.json](metrics.json) 保留全精度数值，其中 MFU 使用 0–1 小数。

| 步 | Actor MFU | Actor PG loss | 梯度范数 | 有效 token（prompt + response） | Actor 更新（s） | Rollout（s） | 整步（s） |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1（预热） | 17.45% | 0.015964 | 0.161587 | 200,356 | 12.027 | 279.669 | 326.611 |
| 2 | 23.53% | 0.033831 | 0.254560 | 222,587 | 9.940 | 256.864 | 276.529 |
| 3 | 24.34% | 0.018180 | 0.226173 | 215,825 | 9.334 | 256.880 | 276.976 |
| 4 | 25.40% | 0.025849 | 0.207960 | 212,703 | 9.294 | 257.002 | 275.951 |

r3 的训练进度达到 `4/4`，随后运行时在退出清理阶段报告 `corrupted size vs. prev_size` 和 `SIGTRAP`，进程未自行退出。逐步日志已先收集，随后将该作业缩至零副本并确认 Pod 删除、8 卡释放。该吞吐短跑未导出最终权重，也未做训后质量评测。
