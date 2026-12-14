#!/usr/bin/env bash
set -euo pipefail
run=$1
checkpoint=$2
data=$3
devices=$4
shift 4
code="$run/source"
out="$run/training"
steps=${DLRL_ASCEND_SCENARIO_STEPS:?}
export PYTHONPATH="$data:$code/scripts:${PYTHONPATH:-}"
export DLRL_TACO_JUDGE="${DLRL_TACO_EXCHANGE:-$data/judge}"

case "$DLRL_ASCEND_SCENARIO" in
    math) test -s "$data/aime2026.parquet" ;;
    code)
        "$DLRL_PYTHON" "$code/scripts/taco_judge.py" serve --code "$data" \
            --done "$run/judge.done" --exchange "$DLRL_TACO_JUDGE" --until-done --workers 12 \
            --bubblewrap "${DLRL_TACO_BUBBLEWRAP:?}" \
            > "$run/taco-judge.log" 2>&1 &
        judge=$!
        trap 'touch "$run/judge.done"; wait "$judge" || true' EXIT
        for ((attempt=0; attempt<120; attempt++)); do
            if [[ -f "$DLRL_TACO_JUDGE/ready" ]]; then break; fi
            kill -0 "$judge"
            sleep 1
        done
        test -f "$DLRL_TACO_JUDGE/ready" ;;
    *) exit 2 ;;
esac
date -Iseconds > "$run/training-started.txt"
"$DLRL_PYTHON" "$code/ascend/launch.py" train --benchmark --chip 910C --model intern-s2-preview \
    --algorithm grpo --devices "$devices" --steps "$steps" --checkpoint "$checkpoint" \
    --out "$out" --data "$data" --reward-function "$code/scripts/ascend_scenario_reward.py" \
    --batch 32 --mini-batch 32 --rollouts 8 --response-tokens 8192 --rollout-top-p 1 \
    --clip-ratio-high 0.2 --seed 42 "$@" 2>&1 | tee "$run/trainer.log"
date -Iseconds > "$run/training-ended.txt"
test -f "$out/training.done"

date -Iseconds > "$run/eval-started.txt"
for phase in initial trained; do
    if [[ "$phase" == initial && -n "${DLRL_ASCEND_INITIAL_RESULTS:-}" ]]; then
        test -s "$DLRL_ASCEND_INITIAL_RESULTS/summary.json"
        ln -s -- "$DLRL_ASCEND_INITIAL_RESULTS" "$run/initial"
        continue
    fi
    weights=$checkpoint
    if [[ "$phase" == trained ]]; then weights="$out/final"; fi
    case "$DLRL_ASCEND_SCENARIO" in
        math)
            "$DLRL_PYTHON" "$code/eval_math.py" --model "$weights" --tokenizer "$checkpoint" \
                --family intern --device npu --tensor-parallel-size "$devices" --memory-fraction 0.68 \
                --data "$data" --benchmark AIME-2026 --n-samples 1 --greedy --batch-size 16 \
                --max-tokens 8192 --enforce-eager --out "$run/$phase" ;;
        code)
            "$DLRL_PYTHON" "$code/scripts/eval_taco_greedy.py" "$weights" "$checkpoint" \
                "$data/test-100.jsonl" "$run/$phase" --device npu --tp "$devices" ;;
    esac
done
"$DLRL_PYTHON" - "$run" "$DLRL_ASCEND_SCENARIO" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
scenario = sys.argv[2]
result = {}
for phase in ("initial", "trained"):
    summary = json.loads((root / phase / "summary.json").read_text())
    if scenario == "math":
        score = summary["results"]["AIME-2026"]
        assert summary["n_samples"] == 1 and summary["temperature"] == 0
        assert score["problems"] == score["completions"] == 30
        result[phase] = score["correct_completions"]
    else:
        assert summary["count"] == 100 and summary["n"] == 1 and summary["temperature"] == 0
        result[phase] = summary["correct"]
result["questions"] = 30 if scenario == "math" else 100
result["delta_pp"] = (result["trained"] - result["initial"]) / result["questions"] * 100
pending = root / "comparison.tmp"
pending.write_text(json.dumps(result, indent=2) + "\n")
pending.replace(root / "comparison.json")
PY
date -Iseconds > "$run/eval-ended.txt"
