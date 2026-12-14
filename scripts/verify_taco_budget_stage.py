"""Verify the updates and score for a fixed-budget TACO training stage."""

import argparse
import json
import math
from pathlib import Path
import re

from compare_ascend_actor_work import slime_updates
from verify_slime_taco_updates import read_index, sampled_tensor_digest


def verify_updates(run, initial, final):
    plan = json.loads((run / "actor-budget-plan.json").read_text())
    ledger = json.loads((run / "actor-budget-ledger.json").read_text())
    rows = list(slime_updates(run / "trainer.log"))
    if [row["step"] for row in rows] != list(range(plan["updates"])):
        raise ValueError("Training did not finish the reserved updates")
    if [row["tokens"] for row in rows] != [row["input_tokens"] for row in ledger["updates"]]:
        raise ValueError("Actor token measurements disagree with the admission ledger")
    if any(not math.isfinite(row["grad_norm"]) or row["grad_norm"] <= 0 for row in rows):
        raise ValueError("A completed update lacks a finite, positive gradient norm")

    first, last = read_index(initial), read_index(final)
    keys = sorted(key for key in first.keys() & last.keys()
                  if re.match(r"model\.language_model\.layers\.(0|1|20|39)\.", key))
    headers = {}
    changed = []
    for key in keys:
        before = sampled_tensor_digest(initial, first, key, headers)
        after = sampled_tensor_digest(final, last, key, headers)
        if before[:2] != after[:2]:
            raise ValueError(f"Tensor layout differs for {key}")
        if before[2] != after[2]:
            changed.append(key)
    if not changed:
        raise ValueError("No sampled parameter changed across the stage")

    judge_log = (run / "training-judge-evidence.log").read_text()
    calls = re.findall(r"^TACO train/.* passed=(True|False|None) error=(True|False)$", judge_log, re.M)
    if not any(passed == "True" for passed, _ in calls) or any(error == "True" for _, error in calls):
        raise ValueError("Training judge did not return working rewards")
    result = {"steps": rows, "changed_tensors": changed, "sampled_tensors": len(keys),
              "actor_budget": ledger, "checkpoint": str(final), "judge_calls": len(calls),
              "judge_passes": sum(passed == "True" for passed, _ in calls)}
    (run / "updates.json").write_text(json.dumps(result, indent=2) + "\n")


def combine_evaluation(run, fixture, shard_count, target):
    expected = [json.loads(line)["row_index"] for line in fixture.read_text().splitlines()]
    if len(expected) != 100 or len(set(expected)) != 100:
        raise ValueError("Expected the frozen 100-question fixture")
    answers = []
    model = None
    for index in range(shard_count):
        folder = run / "evaluation-shards" / str(index)
        shard = json.loads((folder / "summary.json").read_text())
        if (shard["n"], shard["temperature"], shard["backend"]) != (1, 0, "sglang"):
            raise ValueError(f"Wrong evaluation protocol in shard {index}")
        if model is not None and shard["model"] != model:
            raise ValueError("Evaluation shards loaded different checkpoints")
        model = shard["model"]
        answers.extend(json.loads(line) for line in (folder / "answers.jsonl").read_text().splitlines())
    if [answer["row_index"] for answer in answers] != expected:
        raise ValueError("Evaluation answers do not match the frozen question order")
    correct = sum(answer["passed"] for answer in answers)
    output = run / "trained"
    output.mkdir(exist_ok=True)
    (output / "answers.jsonl").write_text("".join(json.dumps(answer) + "\n" for answer in answers))
    result = {"model": model, "count": len(answers), "correct": correct, "n": 1, "temperature": 0,
              "backend": "sglang", "pass_at_1": correct / len(answers), "target_correct": target,
              "target_reached": correct >= target}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    for name in ("run", "initial", "final"):
        verify.add_argument(name, type=Path)
    combine = commands.add_parser("combine")
    combine.add_argument("run", type=Path)
    combine.add_argument("fixture", type=Path)
    combine.add_argument("shards", type=int)
    combine.add_argument("target", type=int)
    args = parser.parse_args()
    if args.command == "verify":
        verify_updates(args.run, args.initial, args.final)
    else:
        combine_evaluation(args.run, args.fixture, args.shards, args.target)
