# V6.1 书生 35B 联调命令

[DLRL 首页](../../README.md) · [启动指南](../../scripts/README.md) · [文档索引](../../docs/README.md)

本目录对应第 3.5.4 节的 Harbor 原题预检、DLTrain/DLEnv/DLEngine 工程联调、证据核查。正式五方验收由课题五发运行卡，从课题五入口提交和下载报告。拿到运行卡后，把其运行编号、Harbor 题包校验值、DLTrain 调用与权重加载证据、DLEnv 评分和 DLEngine 请求记录一起核对。

## 1. 在 Linux x86-64 验收机上预检 Harbor 原题

脚本使用 Python 3.11 或以上版本。在验收机安装 Harbor，确保 Docker 已启动、能拉取题包的镜像。下面用同一次下载的题包先跑原始代码，再跑参考补丁。运行目录须为新目录。运行卡指定题包版本时，用 `--task swe-bench/astropy__astropy-12907@版本`。

```bash
uv tool install harbor
python3 scripts/v61_milestone/run.py harbor --directory ./v61-harbor
```

预检应为 `before=0`、`reference=1`。查看 `v61-harbor/jobs/reference/` 下的 `verifier/test-stdout.txt`，确认参考补丁通过全部 15 项测试。交验文件是 `v61-harbor/astropy-12907-harbor-report.tar.gz`。两轮日志、评分、Harbor 版本和题包 SHA-256 都在包内。Harbor 的参考补丁留在验收端。

## 2. 用真实奖励轨迹启动 910B2 DLTrain

先取得课题三的训练登记及真实采样适配器。适配器须从实际 Intern-S2 推理返回 token ID、logprob、loss mask 和参数版本。DLEnv 开展单题训练采样时，使用更新后的 pandas 51605 评分 revision。在输出目录保存每条 `[EpisodeResult, generations]`，每组 4 条。可直接使用已有符合约定的两组 JSONL，也可用 `collect` 调用课题三训练包的 `collect_one.py` 收集每组：

```bash
python3 scripts/v61_milestone/run.py collect \
  --kit /path/to/uenv-kit/examples/framework/pandas \
  --run /path/to/registered-pandas-run.json \
  --sampler /path/to/intern_s2_sampler.py \
  --training-id "$TRAINING_ID" --training-attempt-id "$TRAINING_ATTEMPT_ID" \
  --output ./pandas-group-1.jsonl
```

第二组用不同输出文件。两组使用同一真实采样策略和同一初始权重版本。采样器模块需提供课题三文档约定的 `generate` 回调和实际的 `tokenizer_identity`。`prepare` 校验同一题、分词器、策略版本、轨迹身份、有效 token 和组内奖励差异。历史 veRL 补丁的重新分词记录不适用。正式方案首轮用 4 条，奖励无差异或有效样本不足才追加一组；下列工程入口沿用已验证的 16 卡拓扑，一次更新消费 2 组共 8 条。它通过 DLRL 的 DLTrain replay 适配器做一次参数更新。

在能访问 PJLab Kubernetes API 的机器上执行。默认命名空间为 `llm-test`。训练和部署先做服务端 dry-run，加 `--submit` 后才创建作业。训练结果默认写到 `/shared/<运行编号>-train`，完整权重导出需要约 70 GB，作业会检查至少 80 GiB 可用空间。另有获准挂载且空间足够的 PVC 时，给 `train` 和训后 `serve` 都加 `--claim <PVC名>`，两边会使用同一 `/output` 路径。

```bash
R=scripts/v61_milestone/run.py
RUN=v61-s2-$(date +%m%d%H%M)
OUT="$PWD/v61-runs/$RUN"
mkdir -p "$OUT"
K=(--kubeconfig "$KUBECONFIG" --directory "$OUT" --run-id "$RUN")

python3 "$R" prepare --group ./pandas-group-1.jsonl ./pandas-group-2.jsonl \
  --parameter-version "$PARAMETER_VERSION" --pad-token-id "$PAD_TOKEN_ID" \
  --output "$OUT/pandas-replay.json"
python3 "$R" train "${K[@]}" --replay "$OUT/pandas-replay.json" --submit
kubectl --kubeconfig "$KUBECONFIG" -n llm-test get vcjob "${RUN}-train"
kubectl --kubeconfig "$KUBECONFIG" -n llm-test logs -f "${RUN}-train-head-0"
```

保留训练输出目录里的 `update.json` 和训练日志。待更新记录出现且 `final-ready` 写入后，再启动训后部署。默认工程训练入口使用 Adam 系列的已有验收配置。

## 3. 双卡部署并回收两版 Astropy 评分

初始模型可在训练前启动。完成一版评测后，可释放临时服务再启动下一版。正式方案要求两版共用推理设备，需按运行卡指定的物理双卡部署并记录设备标识。这里的 Volcano 启动器各自申请一对 910B2，由调度器分配。

```bash
python3 "$R" serve "${K[@]}" --phase initial --submit
# 训练完成、checkpoint 已导出后执行
python3 "$R" serve "${K[@]}" --phase trained --submit
```

每版服务就绪后，在 DLEnv 客户端所在机器的另一个终端将服务转发到本机。例如先转发初始权重，再把 pod 名和端口换成训后版。登录 UEnv 并设置课题三提供的 `UENV_CA_CERT`。评测程序需要已验证的 UEnv bridge 0.2.13 / SDK 0.1.6 兼容环境。

```bash
kubectl --kubeconfig "$KUBECONFIG" -n llm-test port-forward "${RUN}-initial-replica-0" 18080:8000
# 训后使用 ${RUN}-trained-replica-0 和 18081:8000
```

```bash
python3 "$R" eval --phase initial --run-id "$RUN" --directory "$OUT" \
  --client-config "$UENV_CLIENT_CONFIG" --endpoint http://127.0.0.1:18080/v1 \
  --model-path /shared/Intern-S2-Preview
python3 "$R" eval --phase trained --run-id "$RUN" --directory "$OUT" \
  --client-config "$UENV_CLIENT_CONFIG" --endpoint http://127.0.0.1:18081/v1 \
  --model-path "/shared/${RUN}-train/final"
```

用备用 PVC 时，把训后 `--model-path` 改为 `/output/${RUN}-train/final`。两版共用 DLEnv 留出题 revision、贪心解码及关闭思考设置。脚本核对 `/v1/models` 所报路径，保存实际请求、轨迹和评分。正式验收另核对 DLEnv 所用题包与 Harbor 预检校验一致，以及推理服务实载权重的校验值。

## 4. 核查结果

把 DLTrain 输出的 `update.json` 放在本地 `$OUT` 后汇总。如果已完成的训练只保留了 Pod 日志，也可从 rank 0 所在的 Pod 日志里提取 `DLTRAIN_GRPO_REPLAY_UPDATE` 后的 JSON。

```bash
python3 "$R" review --directory "$OUT" --update "$OUT/update.json"
```

生成 `comparison.json`，内含 DLTrain 更新和奖励证据、两版评分、逐项对照。课题五报告仍从运行卡指定入口下载。命令行核查不会给课题五登记正式验收状态。

## 复跑已实测的 64 卡在线流程

在 macOS 的仓库根目录执行。此入口沿用之前的 veRL 一步 GRPO 配置，自己采集 pandas 51605 的 64 条轨迹并调用 DLEnv 评分。它自动部署双卡训前服务，采样、参数更新、权重校验和交接完成后再用独立的双卡服务跑训后评测。流程还会创建一个 CPU 控制 Pod，承载 DLEnv 客户端和评分桥接。训练与权重接收同时运行时需要 8 台 910B2 整机及另一对推理卡。

```bash
# 指定当前可用的 kubeconfig 和离线资源目录，kubectl 需位于 PATH 中
: "${KUBECONFIG:?请指定单个 kubeconfig 文件}" "${UENV_ASSETS:?请指定 UEnv 资源目录}"
RUN=online-s2-$(date +%m%d%H%M%S)
ARGS=(--kubeconfig "$KUBECONFIG" --uenv-assets "$UENV_ASSETS" --run-id "$RUN")

python3 scripts/v61_milestone/run_online.py "${ARGS[@]}"
caffeinate -i python3 scripts/v61_milestone/run_online.py "${ARGS[@]}" --submit
```

第一条 Python 命令只做服务端 dry-run。第二条会提示输入现有 UEnv API token，输入不回显。已经保存了个人令牌文件时，可以加 `--uenv-token-file /path/to/uenv-token`。脚本用本机之前下载的 UEnv 离线包和 CA。其路径变动时，用 `--uenv-assets` 指向同时包含 `arm64-wheelhouse/`、`astropy-32c-client/` 和 `ca.crt` 的目录。PJLab 临时 kubeconfig 或本机转发失效时，先恢复这条连接。

运行时保持 MacBook 的终端在线。如果单纯因为连接断开中止，用同一个 `RUN` 重新执行提交命令以接续健康的 Pod 和已完成的阶段。作业或评测本身失败时，先看日志定位原因，新一轮使用新编号。进度和本地报告分别是 `v61-runs/$RUN/status.jsonl` 和 `v61-runs/$RUN/report.json`，集群报告与原始日志在 `/shared/jitao-dlrl-910b2-$RUN/e2e/`。权重通过节点临时盘交接，完成后的日志和评分长期留在共享卷。

这是前次 64 卡工程复跑的入口。正式五方验收仍需课题五运行卡、平台入口和 DLRL 实际调用 DLTrain 的记录。
