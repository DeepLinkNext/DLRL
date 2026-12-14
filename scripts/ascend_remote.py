"""Stage and submit DLRL Ascend runs over SSH."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shlex
import subprocess
import tarfile
import tempfile
import time

from launch import ROOT, SSH, checked, collect, remote, write_json


def absolute_path(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError(f"Expected an absolute remote path: {value}")
    return str(path)


def devices_for(config, model, algorithm):
    device_key = "dpo_devices" if algorithm == "DPO" else "devices"
    devices = int(config.get(f"{device_key}_by_model", {}).get(
        model, config.get(device_key, 4 if algorithm == "DPO" else 8),
    ))
    if devices <= 0:
        raise ValueError("device count must be positive")
    return devices


def profile(path, model, algorithm):
    config = json.loads(path.read_text())
    scheduler = config["scheduler"]
    if scheduler not in {"worker", "volcano"}:
        raise ValueError(f"Unknown scheduler: {scheduler}")
    keys = ("run_root", "data") if scheduler == "volcano" else ("run_root", "environment", "data")
    for key in keys:
        config[key] = absolute_path(config[key])
    checkpoint = absolute_path(config["checkpoints"][model])
    pairs = absolute_path(config["pairs"]) if algorithm == "DPO" else ""
    return config, checkpoint, pairs


CHECK = """set -eu
run_root=$1
environment=$2
checkpoint=$3
data=$4
pairs=$5
for file in "$environment" "$checkpoint/config.json" "$data/manifest.json" "$data/test.parquet"; do
    if [[ ! -s "$file" ]]; then echo "Missing $file" >&2; exit 1; fi
done
if [[ -n "$pairs" ]]; then
    test -s "$pairs"
else
    test -s "$data/train.parquet"
    test -s "$data/dev.parquet"
fi
check_path=$run_root
while [[ ! -d "$check_path" ]]; do check_path=$(dirname "$check_path"); done
test -w "$check_path"
set +u
source "$environment"
npu-smi info >/dev/null
echo "NPU worker reachable with its configured environment"
"""


def source_bundle(archive):
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for subdir in ("ascend", "scripts"):
            for path in sorted((ROOT / subdir).glob("*")):
                if path.is_file() and path.suffix in {".py", ".sh"}:
                    bundle.add(path, arcname=str(path.relative_to(ROOT)))
        for name in ("run_gsm8k_subset_pair.sh", "eval_math.py", "compare_gsm8k_subset.py",
                     "math_integer_reward.py", "install_training_ce.py"):
            bundle.add(ROOT / name, arcname=name)


def stage(host, run):
    setup = 'set -eu; mkdir -p "$(dirname "$1")"; mkdir -- "$1"; mkdir -- "$1/source"; tar -xzf - -C "$1/source"'
    command = shlex.join(["bash", "-c", setup, "dlrl-stage", run])
    with tempfile.TemporaryFile() as archive:
        source_bundle(archive)
        archive.seek(0)
        subprocess.run(SSH + ["--", host, command], stdin=archive, check=True)


SUBMIT = """set -eu
run=$1
queue_port=$2
lock_root=$3
shift 3
entry="$run/entry.sh"
umask 077
{
    printf '#!/usr/bin/env bash\\n'
    if [[ -n "$queue_port" ]]; then printf 'export DLRL_ASCEND_QUEUE_PORT=%q\\n' "$queue_port"; fi
    if [[ -n "$lock_root" ]]; then printf 'export DLRL_ASCEND_LOCK_ROOT=%q\\n' "$lock_root"; fi
    printf 'exec'
    printf ' %q' bash "$run/source/scripts/ascend_worker.sh" "$run" "$@"
    printf '\\n'
} > "$entry"
chmod u+x "$entry"
printf 'Inqueue\\n' > "$run/state"
nohup "$entry" </dev/null >"$run/scheduler.log" 2>&1 &
printf '%s\\n' "$!"
"""

STATUS = """set -eu
run=$1
job_id=$2
state=$(cat "$run/state")
if [[ "$state" == Succeeded || "$state" == Failed ]] || kill -0 "$job_id" 2>/dev/null; then
    printf '%s\\n' "$state"
else
    printf 'Failed\\n'
fi
"""


def read_worker(host, script, *args):
    for attempt in range(3):
        response = remote(host, script, *args)
        if response.returncode != 255 or attempt == 2:
            return checked(response)
        time.sleep(5)


def status(job):
    result = read_worker(job["host"], STATUS, job["remote_output"], job["id"]).strip()
    if result not in {"Inqueue", "Running", "Succeeded", "Failed", "Stopped", "Cancelled", "Canceled"}:
        raise ValueError(f"Unrecognized job state for {job['id']}: {result}")
    return job["id"], result


def run(chip, model, algorithm, argv):
    parser = argparse.ArgumentParser(description=f"{chip}: two updates and fixed 16-question GSM8K evaluation")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--submit-only", action="store_true")
    modes.add_argument("--collect", type=Path, metavar="DIR")
    parser.add_argument("--config", type=Path, default=Path.home() / ".config" / "dlrl" / f"{chip}.json")
    parser.add_argument("--ssh-host", help="override the profile's SSH alias")
    parser.add_argument("--transfer-queue-port", type=int, help="isolated local Ray and TransferQueue ports on 910C")
    parser.add_argument("--visible-devices", help="comma-separated IDs for an already allocated worker")
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "dlrl-results")
    args = parser.parse_args(argv)
    if args.collect:
        directory = args.collect.resolve()
        job = json.loads((directory / "job.json").read_text())
        if job.get("scheduler") == "volcano":
            return collect_volcano(directory, job)
        job.setdefault("framework", "trl" if job["algorithm"] == "DPO" else "verl")
        job.setdefault("worker_uri", f"ssh://{job['host']}{job['remote_output']}")
        write_json(directory / "job.json", job)
        return collect(directory, status)

    config, checkpoint, pairs = profile(args.config, model, algorithm)
    host = args.ssh_host or config.get("ssh_host", "PJT-D")
    devices = devices_for(config, model, algorithm)
    scheduler = config["scheduler"]
    if args.transfer_queue_port is not None and (
        chip != "910C" or scheduler != "worker" or algorithm == "DPO" or not 1024 <= args.transfer_queue_port < 65535
    ):
        parser.error("--transfer-queue-port requires an online 910C worker run and two consecutive valid ports")
    if scheduler == "volcano" and chip != "910B2":
        raise ValueError("The configured Volcano runtime targets 910B2")
    visible = args.visible_devices or config.get("visible_devices", "")
    if visible and (scheduler != "worker" or not re.fullmatch(r"\d+(,\d+)*", visible)
                    or len(set(visible.split(","))) != devices):
        raise ValueError("visible-devices requires one distinct ID per requested device on a reserved worker")
    if scheduler == "worker" and not visible and not (args.plan or args.check):
        raise ValueError("Set --visible-devices to the NPU IDs allocated to this run")
    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    tag = "rpp" if algorithm == "REINFORCEpp" else algorithm.lower()
    name = f"dlrl-{chip.lower()}-{model}-{tag}-{stamp}-{secrets.token_hex(2)}"
    output = str(PurePosixPath(config["run_root"]) / name)
    job = {"host": host, "scheduler": scheduler, "chip": chip, "name": name, "model": model,
           "algorithm": algorithm, "devices": devices, "remote_output": output,
           "steps": 2, "evaluation_questions": 16, "evaluation_batch_size": 16, "evaluation_rollouts": 1,
           "evaluation_temperature": 0.0, "checkpoint": checkpoint, "data": config["data"]}
    job["framework"] = "trl" if algorithm == "DPO" else "verl"
    if scheduler == "worker":
        job["worker_uri"] = f"ssh://{host}{output}"
    if visible:
        job["visible_devices"] = visible
    tuning = config.get("online", {}).get(model, {}) if algorithm != "DPO" else {}
    flags = {
        "batch": "--batch", "response_tokens": "--response-tokens", "rollout_tp": "--rollout-tp",
        "rollouts": "--rollouts", "save_every": "--save-every",
        "max_num_seqs": "--max-num-seqs", "rollout_memory": "--rollout-memory",
    }
    online_args = []
    for key, value in tuning.items():
        if key == "fsdp_cpu_offload" and isinstance(value, bool):
            if value:
                online_args.append("--fsdp-cpu-offload")
        elif key == "offload" and isinstance(value, bool):
            online_args.append("--offload" if value else "--no-offload")
        else:
            online_args.extend([flags[key], str(value)])
        if key == "batch":
            online_args.extend(["--mini-batch", str(value)])
    if tuning:
        job["online"] = tuning
    if args.transfer_queue_port:
        job["transfer_queue_port"] = args.transfer_queue_port
    if scheduler == "volcano":
        job["volcano"] = config["volcano"]
        job.pop("host")
    if args.plan:
        print(json.dumps(job, indent=2))
        return 0
    worker_args = [chip, model, {"DPO": "dpo", "REINFORCEpp": "reinforce++"}.get(algorithm, algorithm.lower()),
                   devices, checkpoint, config["data"], pairs, visible, *online_args]
    if scheduler == "volcano":
        return submit_volcano(args, job, worker_args)
    lock_root = absolute_path(config["worker_lock_root"]) if config.get("worker_lock_root") else ""
    print(read_worker(host, CHECK, config["run_root"], config["environment"],
                      checkpoint, config["data"], pairs).strip(), flush=True)
    if args.check:
        return 0

    directory = args.output_root.resolve() / name
    directory.mkdir(parents=True)
    receipt = directory / "job.json"
    write_json(receipt, job)
    print(f"Receipt: {receipt}", flush=True)
    stage(host, output)
    response = checked(remote(host, SUBMIT, output, args.transfer_queue_port or "", lock_root, config["environment"], *worker_args))
    job_id = response.strip()
    if not job_id.isdigit():
        raise ValueError(f"Submission did not return a job ID. Receipt: {receipt}")
    job["id"] = job_id
    write_json(receipt, job)
    print(f"{job_id}: Submitted", flush=True)
    return 0 if args.submit_only else collect(directory, status)


def collect_volcano(directory, job):
    from ascend_volcano import status as job_status, transport

    return collect(directory, job_status, lambda *args: transport(job, *args))


def submit_volcano(args, job, worker_args):
    from ascend_volcano import archive_source, create, invoke, manifest

    config = job["volcano"]
    source, document = manifest(job, list(map(str, worker_args)), archive_source(source_bundle))
    for kind, name in (("pvc", config["pvc"]), ("configmap", config["data_configmap"])):
        print(invoke(config, "get", kind, name, "-o", "name").strip(), flush=True)
    if args.check:
        for resource in (source, document):
            print(create(config, resource, dry_run=True).strip(), flush=True)
        return 0
    job["id"] = job["name"]
    directory = args.output_root.resolve() / job["name"]
    directory.mkdir(parents=True)
    receipt = directory / "job.json"
    write_json(receipt, job)
    print(f"Receipt: {receipt}", flush=True)
    print(create(config, source).strip(), flush=True)
    print(create(config, document).strip(), flush=True)
    return 0 if args.submit_only else collect_volcano(directory, job)
