# DLRL on Ascend 910B2 and 910C

[DLRL 首页](../README.md) · [启动指南](../scripts/README.md) · [文档索引](../docs/README.md)

DLRL reuses its frozen GSM8K inputs and reward function on Ascend. The online path targets **verl 0.9.1, FSDP2, synchronous V1 rollout, and vLLM-Ascend**. The offline path targets **TRL 0.29.0, torchrun, and FSDP2**. Use Python 3.12 and the target machine's matched CANN, torch, torch_npu, vLLM and vLLM-Ascend environment. The launcher checks the visible devices and selected vLLM platform. Local configuration checks do not verify kernel, memory, distributed, or checkpoint support on an NPU.

| Model key | Starting checkpoint | Main validation item |
|---|---|---|
| `qwen3-4b` | Qwen3-4B | Text-only 910C smoke test |
| `qwen35-4b` | Qwen3.5-4B | Gated DeltaNet, BF16 rollout and weight refresh |
| `intern-s1-mini` | Intern-S1-mini | Original tokenizer and model classes survive checkpoint export |
| `intern-s2-preview` | Intern-S2-Preview | Original 251,392-token vocabulary, MoE weight refresh and rollout architecture registration |
| `glm47-flash` | GLM-4.7-Flash | MoE/MLA kernels and TP2 |
| `gemma4-e2b-it` | Gemma 4 E2B IT | Exact E2B checkpoint, text-only execution and DAPO behavior |
| `gpt-oss-20b` | gpt-oss-20b, verified BF16 conversion | Expert tensors, attention sinks and Harmony tokenization |

Model entries are integration settings. Verify the exact model on each chip. Intern checkpoints use their local custom Python modules. GPT-OSS uses an unquantized training checkpoint; reuse the validated H200 BF16 artifact or run `python prepare_gpt_oss_bf16.py SOURCE OUTPUT --device cpu`.

## PJT-D environment

The Qwen3-4B smoke uses two `Ascend910_9392` devices, identified as A3 by vLLM-Ascend. Use CANN 9.2.0, Python 3.12, PyTorch 2.10.0, torch-npu 2.10.0.post4, transformers 5.5.4, verl 0.9.1, TransferQueue 0.1.11, vLLM 0.23.0 built with `VLLM_TARGET_DEVICE=empty`, and the [A3 wheel variant](https://mirrors.huaweicloud.com/ascend/repos/pypi/variant/vllm-ascend/) of vLLM-Ascend 0.23.0. PyPI's default wheel for this version targets A2. Source the CANN and ATB environment scripts and include the Ascend driver `lib64/common` and `lib64/driver` directories in `LD_LIBRARY_PATH`.

Use only Triton-Ascend 3.2.2 in the isolated environment. The regular `triton` wheel can overwrite files in the same Python module. After removing it, reinstall `triton-ascend`. This stack resolves the dependency conflict between Triton-Ascend's NumPy 1.26.4 and verl's NumPy 2 requirement with a runtime override to NumPy 1.26.4. The launcher checks the actual SoC/wheel match and whether vLLM recognizes an active Triton driver.

## Launch

Run from the repository root. Set `MODEL` to the exact local HF checkpoint, `SPLIT` to the frozen data directory, and `RUN` to a dedicated output directory. Copy the existing `gsm8k-dlrl-short-v1` files and manifest from H200 to reuse the same bytes.

```bash
python ascend/launch.py plan \
  --chip 910B2 --model qwen35-4b --algorithm grpo \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"

python ascend/launch.py train \
  --chip 910B2 --model qwen35-4b --algorithm grpo \
  --checkpoint "$MODEL" --data "$SPLIT" --out "$RUN"
```

The default short run is four updates, 32 prompts per update, eight responses per prompt, BF16 rollout, and a 2K prompt cap. The Gemma response cap follows its 2K recipe; the other profiles start at 16K. Set `--response-tokens` when the recorded baseline uses another limit. The internal development set is read from `dev.parquet`. Run `plan` locally to print the resolved command without loading models or accessing devices.

Use `--algorithm 'reinforce++'` for the H200 Baseline variant. Use `--algorithm dapo` for length-shaped rewards, asymmetric clipping, token-mean loss, and dynamic group filtering. The DAPO refill cap is 10 generation batches per update. The verl DAPO implementation differs from the H200 NeMo RL Gemma recipe in its update/refill and importance-sampling behavior. A same-data comparison can measure the difference.

DPO is an offline control. Pass verified `--pairs train.jsonl` from the same training pool and use an appropriate global pair batch, such as `--devices 4 --batch 4`. Each JSONL row contains `prompt` as chat messages and `chosen`/`rejected` as one assistant message each. This route uses the shared prompt IDs, preserves the continuation token boundary, and caches frozen-reference log probabilities before updates. It refuses to truncate a preference pair. The beta is 0.05, as in the H200 NeMo RL recipe.

`--chip 910B2` initializes smaller rollout concurrency and enables policy/optimizer offload. `--chip 910C` starts with a larger rollout cache and disables offload for the smaller profiles. The MoE profiles start with TP2 and offload. The defaults are starting points for measurement. `--max-num-seqs`, `--rollout-memory`, `--rollout-tp` and `--offload` adjust resource use. After verifying log-prob parity, `--graph` enables piecewise graphs and `--dynamic-token-budget 24576` enables token-based microbatching. The online launcher supports multi-node execution with an existing Ray cluster and explicit `--nodes`/ `--ray-address`; the driver runs on a worker with the configured local NPU count.

A successful training run writes `run-config.json`, `training.done`, and `final/`. Online checkpoints keep one actor resume checkpoint. Run `export` with the original run arguments if the export needs to be retried from the verified final step. Keep the resume state until final weights and evaluation have both been verified. The offline route saves one resume checkpoint and exports the consolidated final policy.

## Evaluation and parity

The paired evaluator uses the same fixed 64 GSM8K test questions and original tokenizer before and after training, with eight samples per question, 8K generation limit, seed 427, temperature 0.7, and top-p 0.95.

```bash
DLRL_SUBSET_DATA="$SPLIT" bash run_gsm8k_subset_pair.sh \
  "$MODEL" "$RUN/final" "$RUN/gsm8k64" qwen ascend 1
```

Use `qwen`, `intern`, `glm`, `gemma`, or `gpt-oss` for the evaluator's family argument. Use the same tokenization, scoring, generated length reporting, and starting weight revision when comparing with H200. The frozen 64-question historical Qwen results are in [RUNS.md](../docs/experiments/RUNS.md#11-25-固定子集短跑). The earlier two-step H200 GRPO run used global batch 64 and a different training-pool selection protocol. To reproduce that exact run, recover its original training and dev files, data order, checkpoint revision and runtime configuration. Use the four-step profile for a new matched cross-device comparison.

For a token-level check, create a JSON probe containing `messages` and one fixed `response`. Run the two captures in separate processes to avoid holding both models in device memory together.

```bash
python ascend/parity.py capture --model qwen35-4b --checkpoint "$MODEL" \
  --probe probe.json --backend policy --output policy.json
python ascend/parity.py capture --model qwen35-4b --checkpoint "$MODEL" \
  --probe probe.json --backend rollout --output rollout.json
python ascend/parity.py compare --left policy.json --right rollout.json \
  --mean-limit 0.05 --max-limit 0.25
```

The comparison checks prompt and response token IDs and reports mean, p95, and maximum absolute raw log-prob error. The thresholds shown are examples for initial debugging. Use the same verified checkpoint bytes for each capture. `--device cuda` supports the corresponding H200 capture. For heavy checkpoints, the reference policy capture requires one device large enough to hold the BF16 model; the vLLM capture supports TP. Repeat after loading an updated policy. During live training verify finite gradient norms, successful weight refresh, and actual parameter changes separately from this fixed-checkpoint test.

For performance, compare rollout tokens/s, actor update time, peak device memory and end-to-end wall time at the same question, token and update budgets. Measure graph warmup separately.

- [verl Ascend quick start](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/quick_start.html)
- [verl Ascend backend features](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/feature_support/ascend_backend_features.html)
- [vLLM-Ascend model support](https://docs.vllm.ai/projects/ascend/en/main/user_guide/support_matrix/supported_models.html)
- [TRL 0.29 DPO trainer](https://huggingface.co/docs/trl/v0.29.0/en/dpo_trainer)

### Full policy logits against H200

Pass `--full-logits --backend policy` to `capture` and save an `.npz` file. Use `--device cuda` on H200 and `--device npu` on Ascend. Capture identical checkpoint weights and the same teacher-forced continuation. `python ascend/parity.py compare-logits --reference h200.npz --candidate ascend.npz --limit 0.05` gates the largest per-token relative L2 error across the whole vocabulary. `--limit 0.01` applies the tighter target. Rollout token log-prob comparison remains available through `compare`.

### Two-step GSM8K parity

Use the same starting checkpoint revision, ordered training batches, and frozen 16-question holdout on both platforms. Preserve the actor weights after updates 1 and 2. For each saved policy, run the same teacher-forced probe on all 16 questions using the original tokenizer. The probe scores the tokens of the canonical boxed answer and measures raw logits over the full vocabulary at those positions.

```bash
python ascend/step_parity.py capture --model qwen35-4b --device npu --step 1 \
  --checkpoint "$STEP1_POLICY" --tokenizer "$ORIGINAL_MODEL" \
  --test "$SPLIT/test.parquet" --manifest "$SPLIT/manifest.json" --output "$CANDIDATE/step-1.npz"
python ascend/step_parity.py compare --reference "$H200" --candidate "$CANDIDATE" --limit 0.05
```

Capture steps 1 and 2 on H200 with `--device cuda` and on Ascend with `--device npu`. Both steps must pass the relative error limit for mean answer-token cross-entropy and the mean per-token relative L2 across full-vocabulary logits. The report also includes P95 and maximum per-token error. Use `--logits-reduction max` to gate on the maximum. The comparison verifies ordered token IDs and the frozen test file digest. Answer-token cross-entropy is a teacher-forced measurement. The GRPO policy loss and generated GSM8K accuracy are separate metrics.

Use `--ce-only` for the fallback acceptance criterion. The report still records the logits error and whether it meets the same threshold.
