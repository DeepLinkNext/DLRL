#!/usr/bin/env python3
"""Launch one DLRL model/algorithm pair on the selected accelerator."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
MODELS = {
    "Qwen3_5-4B": "qwen35-4b",
    "Intern-S1-mini": "intern-s1-mini",
    "Intern-S2-Preview": "intern-s2-preview",
    "Gemma4-E2B-IT": "gemma4-e2b-it",
    "gpt-oss-20b": "gpt-oss-20b",
    "GLM-4_7-Flash": "glm47-flash",
}
ALGORITHMS = {"GRPO": "grpo", "REINFORCEpp": "reinforce++", "DAPO": "dapo", "DPO": "dpo"}
STAGE = "/mnt/shared-storage-user/gpfs1-agent-rl/jitao/code/DLRL/subset-two-v1"
CHECKPOINTS = "/mnt/shared-storage-user/gpfs1-agent-rl/jitao/ckpts/DLRL"
GPU_RUN = "/mnt/shared-storage-user/shared-storage-ailab-llmfudan/ArchSpace/bin/gpu_run"
PARTITIONS = ("agentp", "archp", "agent", "arch", "share")
READY = {"Succeeded", "Failed", "Stopped", "Cancelled", "Canceled"}
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10", "-oServerAliveInterval=10",
       "-oServerAliveCountMax=2"]
CLUSTER_ENV = """source /etc/profile.d/ssh-init.sh
source "${1%/*}/helper.sh"
resolve_namespace_config "$2" gpu
"""


def default_host():
    if os.environ.get("DLRL_SSH_HOST"):
        return os.environ["DLRL_SSH_HOST"]
    config = subprocess.run(["ssh", "-G", "PJT-via-Fudan"], capture_output=True, text=True)
    if re.search(r"^hostname (?!pjt-via-fudan$)\S+$", config.stdout, re.M):
        return "PJT-via-Fudan"
    return "PJT"


def remote(host, script, *args):
    argv = SSH + ["--", host, shlex.join(["bash", "-s", "--", *map(str, args)])]
    return subprocess.run(argv, input=script, capture_output=True, text=True)


def checked(result):
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).strip() or "remote command failed")
    return result.stdout


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def fetch(host, run, directory, training_subdir="", transport=None):
    script = """set -e
if [[ ! -d "$1" ]]; then
    tar -cf - -T /dev/null
    exit 0
fi
cd -- "$1"
shopt -s nullglob
files=()
prefix=""
if [[ -n "$2" ]]; then prefix="$2/"; fi
for file in trainer.log worker.log scheduler.log started-at.txt experiment.complete \
    "${prefix}"training-ce/step-*.json "${prefix}"training-loss/step-*.json "${prefix}"training-logits/step-*.pt \
    "${prefix}"run-config.json "${prefix}"gsm8k-subset-v1/comparison.json \
    "${prefix}"gsm8k-subset-v1/{initial,trained}/summary.json; do
    if [[ -f "$file" && ! -L "$file" ]]; then files+=("$file"); fi
done
if (( ${#files[@]} )); then
    tar -cf - -- "${files[@]}"
else
    tar -cf - -T /dev/null
fi
"""
    with tempfile.TemporaryFile() as archive:
        if transport:
            transport(script.encode(), run, training_subdir, archive)
        else:
            argv = SSH + ["--", host, shlex.join(["bash", "-s", "--", run, training_subdir])]
            subprocess.run(argv, input=script.encode(), stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as bundle:
            for member in bundle:
                path = Path(member.name)
                if not member.isfile() or path.is_absolute() or ".." in path.parts:
                    raise RuntimeError(f"Unexpected archive member: {member.name}")
                if training_subdir and path.parts[0] == training_subdir:
                    path = path.relative_to(training_subdir)
                target = directory / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("wb") as dest:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        dest.write(chunk)


def hopper_status(job):
    status_script = """set -eo pipefail
""" + CLUSTER_ENV + """if [[ -n "$3" ]]; then
    rjob get "$3" --namespace "$NAMESPACE"
else
    rjob list --name "$4" --namespace "$NAMESPACE"
fi
"""
    output = checked(remote(job["host"], status_script, GPU_RUN, job["partition"],
                            job.get("id", ""), job["name"]))
    found = re.findall(r"\brjob (\S+) \(showname=([^)]*)\): (\w+)", output)
    matches = [(job_id, state) for job_id, name, state in found if name == job["name"]
               and job.get("id", job_id) == job_id]
    if len(matches) != 1:
        raise RuntimeError(f"Could not identify exactly one job for {job['name']}")
    return matches[0]


def collect(directory, get_status=hopper_status, transport=None):
    receipt = directory / "job.json"
    job = json.loads(receipt.read_text())
    last = None
    while True:
        job_id, state = get_status(job)
        if state != last:
            print(f"{job_id}: {state}", flush=True)
            job.update(id=job_id, status=state)
            write_json(receipt, job)
            last = state
        if state in READY:
            break
        time.sleep(20)

    ascend = job.get("chip") in {"910B2", "910C"}
    fetch(job.get("host"), job["remote_output"], directory, "training" if ascend else "", transport)
    steps = []
    for step in (1, 2):
        ce = directory / "training-ce" / f"step-{step}.json"
        logits_dir = directory / "training-logits"
        logits = sorted(logits_dir.glob(f"step-{step}-tp*.pt"))
        single = logits_dir / f"step-{step}.pt"
        if single.is_file():
            logits.append(single)
        entry = {"step": step, "ce": json.loads(ce.read_text()) if ce.is_file() else None,
                 "logits": [str(path.relative_to(directory)) for path in logits]}
        if ascend:
            loss = directory / "training-loss" / f"step-{step}.json"
            entry["loss"] = json.loads(loss.read_text()) if loss.is_file() else None
        steps.append(entry)
    comparison = directory / "gsm8k-subset-v1" / "comparison.json"
    evaluation = json.loads(comparison.read_text()) if comparison.is_file() else None
    write_json(directory / "result.json", {"job": job_id, "steps": steps, "evaluation": evaluation})
    print(f"Artifacts: {directory}", flush=True)
    return int(state != "Succeeded" or evaluation is None or (ascend and evaluation["problems"] != 16) or any(
        entry["ce"] is None or not entry["logits"] or (ascend and entry["loss"] is None) for entry in steps
    ))


def hopper(model, algorithm, argv):
    parser = argparse.ArgumentParser(description=f"H200 GSM8K: {model} + {algorithm}, two optimizer updates.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="print the launch settings without contacting PJLab")
    mode.add_argument("--check", action="store_true", help="check remote dependencies without submitting")
    mode.add_argument("--submit-only", action="store_true", help="submit without waiting or downloading")
    mode.add_argument("--collect", metavar="DIR", type=Path, help="wait for and download artifacts from a prior launch")
    parser.add_argument("--ssh-host", help="SSH alias from ~/.ssh/config")
    parser.add_argument("--partition", choices=PARTITIONS, default="agentp")
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "dlrl-results")
    args = parser.parse_args(argv)
    if args.collect:
        return collect(args.collect.resolve())
    gpus = 4 if algorithm == "DPO" else 8
    if args.partition == "share" and gpus != 8:
        parser.error("share requires 8 GPUs for this single-node launcher")
    host = args.ssh_host or default_host()
    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    name = f"dlrl-h200-{model}-{algorithm.lower()}-{stamp}-{secrets.token_hex(2)}"
    run = f"{CHECKPOINTS}/{model}/math/{name}"
    settings = {"host": host, "partition": args.partition, "gpus": gpus, "name": name,
                "model": model, "algorithm": algorithm, "steps": 2, "evaluation_questions": 16,
                "remote_output": run}

    if args.plan:
        print(json.dumps(settings, indent=2))
        return 0

    worker = (SCRIPTS / "hopper_worker.sh").read_text()
    if args.check:
        print(checked(remote(host, worker, "check", STAGE, model, algorithm, run)).strip())
        return 0

    directory = args.output_root.resolve() / name
    directory.mkdir(parents=True, exist_ok=False)
    receipt = directory / "job.json"
    write_json(receipt, settings)
    submit = """set -eo pipefail
source /etc/profile.d/ssh-init.sh
gpu_run=$1
partition=$2
gpus=$3
name=$4
out=$5
stage=$6
model=$7
algorithm=$8
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
cat > "$out/worker.sh" <<'DLRL_WORKER_SCRIPT'
""" + worker + """DLRL_WORKER_SCRIPT
bash "$out/worker.sh" check "$stage" "$model" "$algorithm" "$out"
"$gpu_run" "$partition" 1 "$gpus" "$name" bash "$out/worker.sh" run "$stage" "$model" "$algorithm" "$out"
"""
    output = checked(remote(host, submit, GPU_RUN, args.partition, gpus, name, run, STAGE, model, algorithm))
    print(output.strip(), flush=True)
    match = re.search(r"created rjob_name:\s*(\S+)", output)
    if not match:
        raise RuntimeError(f"Missing RJob ID in submission output. Receipt: {receipt}")
    settings["id"] = match[1]
    write_json(receipt, settings)
    print(f"Receipt: {receipt}", flush=True)
    return 0 if args.submit_only else collect(directory)


def accelerator(chip, model, algorithm, argv):
    # The existing native launcher owns the device preflight and training configuration.
    flags = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}
    fixed = flags & {"--chip", "--algorithm", "--model"}
    if fixed:
        raise ValueError(f"The wrapper already selects {', '.join(sorted(fixed))}")
    action = "train"
    if argv and argv[0] in {"plan", "train", "export"}:
        action, argv = argv[0], argv[1:]
    elif argv and argv[0] == "--plan":
        action, argv = "plan", argv[1:]
    defaults = [] if "--steps" in flags else ["--steps", "2"]
    if algorithm == "DPO" and "--batch" not in flags:
        defaults.extend(["--batch", "4"])
    if algorithm == "DPO" and "--devices" not in flags:
        defaults.extend(["--devices", "2" if chip == "BW1000" else "4"])
    if algorithm != "DPO" and chip == "BW1000":
        for k, value in (("--devices", "2"), ("--batch", "8"), ("--mini-batch", "8"),
                         ("--response-tokens", "1024"), ("--max-num-seqs", "16")):
            if k not in flags:
                defaults.extend([k, value])
    command = [sys.executable, str(ROOT / "ascend" / "launch.py"), action, "--chip", chip,
               "--model", model, "--algorithm", ALGORITHMS[algorithm], *defaults, *argv]
    return subprocess.run(command).returncode


def main():
    chip, script, *argv = sys.argv[1:]
    match = re.fullmatch(r"run_(.+)_(GRPO|REINFORCEpp|DAPO|DPO)\.sh", script)
    if match is None or match[1] not in MODELS:
        raise ValueError(f"Unknown launcher: {script}")
    model = MODELS[match[1]]
    algorithm = match[2]
    if chip == "Hopper":
        return hopper(model, algorithm, argv)
    if chip in {"910C", "910B2"}:
        native = argv and (argv[0] in {"plan", "train", "export"} or any(
            arg.split("=", 1)[0] == "--checkpoint" for arg in argv
        ))
        if not native:
            from ascend_remote import run

            return run(chip, model, algorithm, argv)
    if chip in {"910C", "910B2", "BW1000"}:
        return accelerator(chip, model, algorithm, argv)
    raise ValueError(f"Unknown accelerator: {chip}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"DLRL: {error}", file=sys.stderr)
        sys.exit(1)
