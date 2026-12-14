"""Run and evaluate successive Intern-S2 continuations under an Actor FLOPs cap."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import zipfile


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def verify_checkpoint(checkpoint, step, devices):
    if (checkpoint.name != f"global_step_{step}"
            or int((checkpoint.parent / "latest_checkpointed_iteration.txt").read_text()) != step
            or read_json(checkpoint / "actor/fsdp_config.json")["world_size"] != devices):
        raise ValueError(f"Checkpoint step or device count does not match: {checkpoint}")
    with zipfile.ZipFile(checkpoint / "data.pt"):
        pass
    for rank in range(devices):
        for kind in ("model", "optim", "extra_state"):
            with zipfile.ZipFile(checkpoint / f"actor/{kind}_world_size_{devices}_rank_{rank}.pt"):
                pass


def actor_steps(training, start, stop, token_bound, flops_per_token):
    steps = []
    with (training / "benchmark-metrics.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            metrics = record.get("data", record)
            if "timing_s/update_actor" not in metrics:
                continue
            tokens = int(metrics["perf/total_num_tokens"])
            grad_norm = float(metrics["actor/grad_norm"])
            if not 0 < tokens <= token_bound or not math.isfinite(grad_norm) or grad_norm < 0:
                raise ValueError(f"Invalid actor metrics: {tokens} tokens, gradient norm {grad_norm}")
            steps.append({"step": int(metrics["training/global_step"]), "tokens": tokens,
                          "actor_flops": tokens * flops_per_token, "grad_norm": grad_norm,
                          "actor_seconds": float(metrics["timing_s/update_actor"])})
    if [entry["step"] for entry in steps] != list(range(start + 1, stop + 1)):
        raise ValueError(f"Actor metrics do not cover exactly the completed steps {start + 1}–{stop}")
    return steps


def compare(stage, scenario, questions):
    file, key, correct = (("AIME-2026.jsonl", "problem", "correct") if scenario == "math"
                          else ("answers.jsonl", "row_index", "passed"))
    comparison = read_json(stage / "comparison.json")
    if comparison["questions"] != questions:
        raise ValueError("Evaluation question count changed")
    order = []
    for phase in ("initial", "trained"):
        answers = [json.loads(line) for line in (stage / phase / file).read_text().splitlines()]
        if len(answers) != questions or sum(row[correct] for row in answers) != comparison[phase]:
            raise ValueError(f"Evaluation results do not reconcile for {phase}")
        order.append([row[key] for row in answers])
    if order[0] != order[1]:
        raise ValueError("The ordered evaluation questions changed")
    return comparison


def publish(stage, archive):
    archive.mkdir(exist_ok=True)
    for name in ("entry.sh", "trainer.log", "worker.log", "inputs.sha256", "source.sha256",
                 "training/run-config.json", "training/benchmark-metrics.jsonl", "comparison.json",
                 "taco-judge.log", "eval-started.txt", "eval-ended.txt"):
        source = stage / name
        if source.is_file():
            destination = archive / name
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, destination)
    for phase in ("initial", "trained"):
        if (stage / phase / "summary.json").is_file():
            shutil.copytree(stage / phase, archive / phase, dirs_exist_ok=True)


def continuation(root, config):
    archive = Path(config["archive"])
    archive.mkdir(parents=True, exist_ok=True)
    ledger_path = archive / "ledger.json"
    if ledger_path.exists():
        raise FileExistsError(f"Continuation already has a ledger: {ledger_path}")

    start = config["start_step"]
    devices = int(config["worker_args"][4])
    stop_score = config["h200_trained_correct"]
    budget = config["h200_actor_flops"] * 7 // 10
    charged = config["previous_actor_flops_charged"]
    lineage = config["previous_lineage_actor_flops"]
    checkpoint = Path(config["resume_checkpoint"])
    verify_checkpoint(checkpoint, start, devices)
    source_config = read_json(checkpoint.parent.parent / "run-config.json")
    overrides = dict(arg.split("=", 1) for arg in source_config["command"] if "=" in arg)
    token_bound = (int(overrides["data.train_batch_size"]) * int(overrides["actor_rollout_ref.rollout.n"])
                   * (int(overrides["data.max_prompt_length"]) + int(overrides["data.max_response_length"])))
    flops_per_token = config["actor_flops_per_token"]
    step_bound = token_bound * flops_per_token
    ledger = {"scenario": config["scenario"], "target_correct": stop_score,
              "questions": config["questions"], "status": "initializing", "cap_actor_flops": budget,
              "step_upper_bound_actor_flops": step_bound, "previous_charged_actor_flops": charged,
              "charged_actor_flops": charged, "lineage_actor_flops": lineage, "steps": []}
    write_json(archive / "config.json", config)
    write_json(ledger_path, ledger)

    while True:
        max_updates = config["first_stage_updates"] if not ledger["steps"] else config["stage_updates"]
        updates = min(max_updates, (budget - charged) // step_bound)
        if updates <= 0:
            ledger["status"] = "budget_limit"
            break
        end = start + updates
        stage = root / f"step-{end:03d}"
        stage.mkdir()
        (stage / "state").write_text("Inqueue\n")
        (stage / "source").symlink_to(root / "source", target_is_directory=True)
        command = ["bash", str(stage / "source/scripts/ascend_worker.sh"), str(stage),
                   *config["worker_args"], "--resume-from", str(checkpoint)]
        env = dict(config["env"], DLRL_ASCEND_SCENARIO_STEPS=str(end),
                   DLRL_ASCEND_INITIAL_RESULTS=config["initial_results"],
                   DLRL_TACO_EXCHANGE=str(stage / "judge"))
        entry = "#!/usr/bin/env bash\n" + "".join(f"export {key}={shlex.quote(value)}\n" for key, value in env.items())
        (stage / "entry.sh").write_text(entry + f"exec {shlex.join(command)}\n")
        stage_result = {"start_step": start, "end_step": end, "path": str(stage),
                        "status": "running", "reserved_actor_flops": updates * step_bound}
        ledger["steps"].append(stage_result)
        ledger.update(status="running", charged_actor_flops=charged + stage_result["reserved_actor_flops"])
        # Persist the full reservation before launching. A crash cannot make a later retry forget it.
        write_json(ledger_path, ledger)
        try:
            with Path(config["stage_lock"]).open("a") as gate, (stage / "scheduler.log").open("w") as log:
                fcntl.flock(gate, fcntl.LOCK_EX)
                subprocess.run(["bash", "entry.sh"], cwd=stage, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            training = stage / "training"
            checkpoint = training / f"resume/global_step_{end}"
            verify_checkpoint(checkpoint, end, devices)
            if not (training / "training.done").exists() or not (stage / "experiment.complete").exists():
                raise ValueError("Stage did not complete training, export and evaluation")
            measured = actor_steps(training, start, end, token_bound, flops_per_token)
            score = compare(stage, config["scenario"], config["questions"])
            publish(stage, archive / stage.name)
        except Exception as error:
            stage_result.update(status="failed", error=str(error))
            ledger["status"] = "failed"
            write_json(ledger_path, ledger)
            raise

        cost = sum(row["actor_flops"] for row in measured)
        charged += cost
        lineage += cost
        stage_result.update(status="succeeded", updates=measured, comparison=score, checkpoint=str(checkpoint),
                            actor_flops=cost, cumulative_charged_actor_flops=charged)
        ledger.update(charged_actor_flops=charged, lineage_actor_flops=lineage)
        if score["trained"] >= stop_score:
            ledger["status"] = "target_reached"
            break
        write_json(ledger_path, ledger)
        start = end
    write_json(ledger_path, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    root = args.config.resolve().parent
    with (root / "continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        continuation(root, read_json(args.config))


if __name__ == "__main__":
    main()
