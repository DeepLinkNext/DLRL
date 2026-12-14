#!/usr/bin/env python3
"""Launch one DLRL model/algorithm pair on the selected accelerator."""

import argparse
from datetime import datetime, timezone
import json
import math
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
from urllib.parse import quote

from hopper_metrics import read_metrics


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
RJOB_URL_TEMPLATE = "https://h.pjlab.org.cn/kubebrain/{namespace}/job/detail/{job_id}?lang=zh_CN"
PARTITIONS = ("agentp", "archp", "agent", "arch", "share", "code")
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
for file in trainer.log worker.log scheduler.log started-at.txt experiment.complete inputs.sha256 \
    training-started.txt training-ended.txt export-started.txt export-ended.txt eval-started.txt eval-ended.txt \
    npu-start.txt npu.csv entry.sh source.sha256 \
    eval-retry*.sh eval-*.log eval-retry-started.txt eval-retry-exit-code.txt stop-reason.txt \
    entry.before-*.sh scheduler.log.before-* worker.log.before-* \
    worker-exit-code.txt recovery-source.txt recovery-training-info.json recovery-export.log recovery-verification.log \
    source-training-recipe.txt export.log ray-cleanup.log gpu.csv recipe.txt recipe.yaml recipe.sha256 trainer-source.sh \
    worker.sh restore_gemma_shared_kv.py eval/*.py eval/*.sh eval/ascend/*.py final/config.json \
    "${prefix}"training-ce/step-*.json "${prefix}"training-loss/step-*.json "${prefix}"training-logits/step-*.pt \
    "${prefix}"run-config.json "${prefix}"final/config.json "${prefix}"gsm8k-subset-v1/comparison.json \
    "${prefix}"gsm8k-subset-v1/{initial,trained}-{started,ended}.txt \
    "${prefix}"gsm8k-subset-v1/{initial,trained}/{summary.json,GSM8K-test.jsonl} \
    "${prefix}"gsm8k-subset-v1/{initial,trained}/shard-*/GSM8K-test.jsonl; do
    if [[ -f "$file" && ! -L "$file" ]]; then files+=("$file"); fi
done
if (( ${#files[@]} )); then
    tar --hard-dereference -cf - -- "${files[@]}"
else
    tar -cf - -T /dev/null
fi
"""
    with tempfile.TemporaryFile() as archive:
        if transport:
            transport(script.encode(), run, training_subdir, archive)
        else:
            argv = SSH + ["--", host, shlex.join(["bash", "-s", "--", run, training_subdir])]
            for attempt in range(3):
                result = subprocess.run(argv, input=script.encode(), stdout=archive)
                if result.returncode != 255 or attempt == 2:
                    result.check_returncode()
                    break
                archive.seek(0)
                archive.truncate()
                time.sleep(5)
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
    name = job.get("allocation_name", job["name"])
    output = checked(remote(job["host"], status_script, GPU_RUN, job["partition"],
                            job.get("id", ""), name))
    found = re.findall(r"\brjob (\S+) \(showname=([^)]*)\): (\w+)", output)
    matches = [(job_id, state) for job_id, show_name, state in found if show_name == name
               and job.get("id", job_id) == job_id]
    if len(matches) != 1:
        raise RuntimeError(f"Could not identify exactly one job for {job['name']}")
    return matches[0]


def hopper_job_url(job):
    if job.get("job_url"):
        return job["job_url"]
    if not job.get("namespace") or not job.get("id"):
        return None
    template = os.environ.get("DLRL_RJOB_URL_TEMPLATE") or RJOB_URL_TEMPLATE
    return template.replace("{namespace}", quote(job["namespace"], safe="")).replace(
        "{job_id}", quote(job["id"], safe=""))


def collect(directory, get_status=hopper_status, transport=None):
    receipt = directory / "job.json"
    job = json.loads(receipt.read_text())
    if job.get("chip") == "Hopper" and job.get("moved_to"):
        print(f"Moved to {job.get('moved_to_url') or job['moved_to']}", flush=True)
        return 0
    last = None
    while True:
        job_id, state = get_status(job)
        if state != last:
            print(f"{job_id}: {state}", flush=True)
            job.update(id=job_id, status=state)
            if job.get("chip") == "Hopper" and (url := hopper_job_url(job)):
                job["job_url"] = url
            write_json(receipt, job)
            last = state
        if state in READY:
            break
        time.sleep(20)

    ascend = job.get("chip") in {"910B2", "910C"}
    fetch(job.get("host"), job["remote_output"], directory, "training" if ascend else "", transport)
    is_hopper = job.get("chip") == "Hopper"
    metrics = read_metrics(directory / "trainer.log", job.get("framework"), directory / "gpu.csv") if is_hopper else {}
    if is_hopper:
        marker = directory / "worker-exit-code.txt"
        if marker.is_file():
            worker_succeeded = marker.read_text().strip() == "0"
            eval_recovery = directory / "eval-retry-exit-code.txt"
            eval_recovered = eval_recovery.is_file() and eval_recovery.read_text().strip() == "0"
            job.update(allocation_status=state, worker_status="Succeeded" if worker_succeeded else "Failed",
                       status="Succeeded" if worker_succeeded or eval_recovered else "Failed")
            if not (directory / "experiment.complete").is_file() and job["status"] == "Succeeded":
                job["status"] = "Incomplete"
            write_json(receipt, job)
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
        loss = directory / "training-loss" / f"step-{step}.json"
        if is_hopper:
            entry.update(metrics.get(step, {}))
        if ascend or loss.is_file():
            payload = json.loads(loss.read_text()) if loss.is_file() else {}
            entry.update(loss=payload.get("loss"), grad_norm=payload.get("gradient_norm"),
                         mfu=payload.get("actor_mfu"), loss_details=payload or None)
            if entry["mfu"] is not None:
                entry["mfu_source"] = payload.get("mfu_source", "verl perf/mfu/actor")
        if is_hopper:
            entry["missing_metrics"] = [
                name for name in ("loss", "mfu", "ce", "logits")
                if entry.get(name) is None or (name == "logits" and not entry[name])
            ]
        steps.append(entry)
    comparison = directory / "gsm8k-subset-v1" / "comparison.json"
    evaluation = json.loads(comparison.read_text()) if comparison.is_file() else None
    elapsed = {}
    if is_hopper and job.get("nemo_step2_source"):
        if all(item.get("step_seconds") is not None for item in steps):
            elapsed["train_seconds"] = sum(item["step_seconds"] for item in steps)
        eval_dir = directory / "gsm8k-subset-v1"
        start, end = (eval_dir / "initial-started.txt", eval_dir / "trained-ended.txt")
        if start.is_file() and end.is_file():
            elapsed["eval_seconds"] = (
                datetime.fromisoformat(end.read_text().strip()) - datetime.fromisoformat(start.read_text().strip())
            ).total_seconds()
    elif is_hopper:
        eval_start = "export-ended.txt" if (directory / "export-ended.txt").is_file() else "training-ended.txt"
        for key, start, end in (
            ("train_seconds", "started-at.txt", "training-ended.txt"),
            ("export_seconds", "export-started.txt", "export-ended.txt"),
            ("eval_seconds", eval_start, "experiment.complete"),
        ):
            paths = (directory / start, directory / end)
            if all(path.is_file() for path in paths):
                start_time, end_time = [datetime.fromisoformat(path.read_text().strip()) for path in paths]
                elapsed[key] = (end_time - start_time).total_seconds()
    if ascend:
        for phase, start, end in (
            ("train", "training-started.txt", "training-ended.txt"),
            ("eval", "eval-started.txt", "eval-ended.txt"),
            ("total", "started-at.txt", "experiment.complete"),
            ("initial_eval", "gsm8k-subset-v1/initial-started.txt", "gsm8k-subset-v1/initial-ended.txt"),
            ("trained_eval", "gsm8k-subset-v1/trained-started.txt", "gsm8k-subset-v1/trained-ended.txt"),
        ):
            paths = [directory / item for item in (start, end)]
            if all(path.is_file() for path in paths):
                start_time, end_time = [datetime.fromisoformat(path.read_text().strip()) for path in paths]
                elapsed[f"{phase}_seconds"] = (end_time - start_time).total_seconds()
        if "total_seconds" in elapsed:
            elapsed["npu_hours"] = elapsed["total_seconds"] * job["devices"] / 3600
    write_json(directory / "result.json", {"job": job_id, "steps": steps, "evaluation": evaluation, "elapsed": elapsed})
    print(f"Artifacts: {directory}", flush=True)
    return int(job.get("status", state) != "Succeeded" or evaluation is None or evaluation["problems"] != 16 or any(
        entry["ce"] is None or not entry["logits"] or (ascend and entry["loss"] is None) for entry in steps
    ))


def hopper_gpus(model, algorithm, small=False):
    if algorithm == "DPO":
        return 8 if model == "intern-s2-preview" else 4
    if small and algorithm in {"GRPO", "REINFORCEpp"}:
        if model == "qwen35-4b":
            return 1
        if model == "intern-s1-mini":
            return 2
    return 8


def hopper_spec(model, algorithm, partition, host, output_root, small=False):
    gpus = hopper_gpus(model, algorithm, small)
    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    name = f"dlrl-h200-{model}-{algorithm.lower()}-{stamp}-{secrets.token_hex(2)}"
    run = f"{CHECKPOINTS}/{model}/math/{name}"
    framework = ("nemo" if algorithm == "DPO" else "slime" if model == "intern-s2-preview"
                 else "nemo" if algorithm == "DAPO" or model == "gemma4-e2b-it" else "verl")
    settings = {"chip": "Hopper", "host": host, "partition": partition, "gpus": gpus, "name": name,
                "model": model, "algorithm": algorithm, "framework": framework, "steps": 2,
                "evaluation_questions": 16, "evaluation_batch_size": 16, "evaluation_n": 1,
                "evaluation_temperature": 0, "remote_output": run, "final_weights": f"{run}/final"}
    cpus_per_gpu, memory_per_cpu = 8, 8
    if algorithm == "DPO":
        if model == "glm47-flash":
            cpus_per_gpu, memory_per_cpu = 6, 37
        elif model == "intern-s2-preview":
            memory_per_cpu = 16
        elif model == "gpt-oss-20b":
            memory_per_cpu = 20
    elif algorithm == "DAPO" and model in {"glm47-flash", "gpt-oss-20b"}:
        memory_per_cpu = 16
    settings["cpu_per_gpu"] = int(os.environ.get("DLRL_HOPPER_CPU_PER_GPU", cpus_per_gpu))
    settings["memory_per_cpu_gib"] = int(os.environ.get("DLRL_HOPPER_MEM_PER_CPU", memory_per_cpu))
    if min(settings["cpu_per_gpu"], settings["memory_per_cpu_gib"]) < 1:
        raise ValueError("Hopper CPU and memory settings must be positive integers")
    if gpus < 4:
        settings.update(train_batch=8, train_rollout_n=8, train_response_tokens=4096)
    return settings, output_root / name


def hopper_allocation_resources(jobs, gpus):
    # Members execute serially. Reserve enough host RAM for the largest member.
    cpu_per_gpu = max(job.get("cpu_per_gpu", 8) for job in jobs)
    cpus = cpu_per_gpu * gpus
    minimum = min(job.get("memory_per_cpu_gib", 8) for job in jobs)
    largest = max(job["gpus"] * job.get("cpu_per_gpu", 8) * job.get("memory_per_cpu_gib", 8)
                  for job in jobs)
    memory_per_cpu = max(minimum, math.ceil(largest / cpus))
    return {"allocation_cpus": cpus, "allocation_host_memory_gib": cpus * memory_per_cpu,
            "allocation_cpu_per_gpu": cpu_per_gpu, "allocation_memory_per_cpu_gib": memory_per_cpu}


def hopper_stage(job):
    directory = shlex.quote(job["remote_output"])
    preamble = f'out={directory}\nmkdir -p -- "$(dirname "$out")"\nmkdir -- "$out" "$out/eval"\n'
    files = {
        "worker.sh": SCRIPTS / "hopper_worker.sh",
        "eval/run_gsm8k_subset_pair.sh": ROOT / "run_gsm8k_subset_pair.sh",
        "eval/run_math_eval.sh": ROOT / "run_math_eval.sh",
        "eval/eval_math.py": ROOT / "eval_math.py",
        "eval/eval_math_sglang.py": ROOT / "eval_math_sglang.py",
        "eval/compare_gsm8k_subset.py": ROOT / "compare_gsm8k_subset.py",
    }
    if job["model"] == "gemma4-e2b-it":
        files["restore_gemma_shared_kv.py"] = SCRIPTS / "restore_gemma_shared_kv.py"
    if job["model"] == "glm47-flash" and job["framework"] == "verl":
        files["eval/prepare_glm_verl_overlay.py"] = SCRIPTS / "prepare_glm_verl_overlay.py"
        files["eval/prepare_glm_eval_checkpoint.py"] = SCRIPTS / "prepare_glm_eval_checkpoint.py"
        files["eval/glm_rollout_weights.py"] = ROOT / "glm_rollout_weights.py"
    if job["framework"] == "nemo":
        files["eval/consolidate_nemo_policy.sh"] = SCRIPTS / "consolidate_nemo_policy.sh"
        files["eval/verify_recovered_weights.py"] = SCRIPTS / "verify_recovered_weights.py"
    if job["algorithm"] == "DPO":
        files["eval/run_nemo_math_dpo_smoke.sh"] = ROOT / "run_nemo_math_dpo_smoke.sh"
        if job["model"] == "intern-s2-preview":
            files["eval/prepare_intern_s2_dpo_overlay.py"] = SCRIPTS / "prepare_intern_s2_dpo_overlay.py"
        if job["model"] == "glm47-flash":
            files["eval/prepare_glm_dpo_overlay.py"] = SCRIPTS / "prepare_glm_dpo_overlay.py"
    if job.get("gemma_dpo_eval_source"):
        source = shlex.quote(job["gemma_dpo_eval_source"])
        preamble += f'printf "%s\\n" {source} > "$out/recovery-source.txt"\n'
    if job.get("dpo_cpu_offload"):
        preamble += 'touch -- "$out/dpo-cpu-offload"\n'
    if job.get("nemo_step2_source"):
        for filename in ("recover_nemo_step2.sh", "verify_recovered_weights.py"):
            files[f"eval/{filename}"] = SCRIPTS / filename
        source = shlex.quote(job["nemo_step2_source"])
        preamble += f'printf "%s\\n" {source} > "$out/recovery-source.txt"\n'
    if job.get("qwen_dapo_verl"):
        preamble += 'mkdir -- "$out/eval/ascend"\n'
        files["eval/run_hopper_qwen_dapo.sh"] = SCRIPTS / "run_hopper_qwen_dapo.sh"
        for filename in ("run_math_dapo_smoke.sh", "math_integer_reward.py", "install_training_ce.py"):
            files[f"eval/{filename}"] = ROOT / filename
        for filename in ("instrument_verl.py", "training_metrics.py"):
            files[f"eval/ascend/{filename}"] = ROOT / "ascend" / filename
    if job["gpus"] < 4:
        for filename in ("run_math_variant_share8.sh", "math_integer_reward.py", "recover_intern_s1_grpo_final.sh"):
            files[f"eval/{filename}"] = ROOT / filename
    for filename, source in files.items():
        marker = "DLRL_FILE_" + secrets.token_hex(8)
        preamble += f'cat > "$out/{filename}" <<\'{marker}\'\n{source.read_text().rstrip()}\n{marker}\n'
    preamble += 'ln -s -- "$stage/perf-deps" "$stage/frameworks" "$out/eval/"\n'
    if job["gpus"] < 4:
        preamble += 'ln -s -- "$stage/data" "$out/eval/data"\n'
    if job.get("recover_from"):
        old = shlex.quote(job["recover_from"])
        preamble += f"""previous={old}
test -s "$previous/worker-exit-code.txt"
test "$(cat "$previous/worker-exit-code.txt")" != 0
test -f "$previous/training.done"
test "$(cat "$previous/resume/latest_checkpointed_iteration.txt")" = 2
ln -s -- "$previous/resume" "$out/resume"
cp -a -- "$previous/training.done" "$previous/trainer.log" "$previous/training-ce" "$previous/training-logits" "$out/"
printf '%s\\n' "$previous" > "$out/recovery-source.txt"
"""
    arguments = shlex.join([STAGE, job["model"], job["algorithm"], job["remote_output"], str(job["gpus"])])
    return preamble + f'bash "$out/worker.sh" check {arguments}\n'


def submit_hopper(specs, allocation_gpus, packed=False):
    first = specs[0][0]
    host, partition = first["host"], first["partition"]
    name = first["name"] if not packed else f"dlrl-h200-pack-{secrets.token_hex(5)}"
    allocation = first["remote_output"]
    resources = hopper_allocation_resources([job for job, _ in specs], allocation_gpus)
    for job, directory in specs:
        job.update(allocation_name=name, allocation_gpus=allocation_gpus, **resources)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "job.json", job)

    shell = "set -eo pipefail\n" + CLUSTER_ENV + "stage=$3\n"
    shell += 'printf "DLRL_NAMESPACE=%s\\n" "$NAMESPACE"\n'
    shell += "".join(hopper_stage(job) for job, _ in specs)
    body = """#!/usr/bin/env bash
set -u
devices=${CUDA_VISIBLE_DEVICES:-}
if [[ -z "$devices" ]]; then
    devices=$(nvidia-smi --query-gpu=index --format=csv,noheader)
    devices=${devices//$'\\n'/,}
fi
IFS=, read -r -a allocated <<< "$devices"
failed=0
run_member() {
    local count=$1 out=$2
    shift 2
    local status=0
    if (( ${#allocated[@]} < count )); then
        status=2
    else
        CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${allocated[*]:0:count}")" bash "$@" || status=$?
    fi
    printf '%s\\n' "$status" > "$out/worker-exit-code.txt.tmp"
    mv -f "$out/worker-exit-code.txt.tmp" "$out/worker-exit-code.txt"
    if (( status != 0 )); then failed=1; fi
    if (( packed )); then
        # Members own this pod sequentially. Stop Ray daemons before the next trainer.
        timeout 90 "${ray_bin}" stop --force > "$out/ray-cleanup.log" 2>&1 || true
    fi
}
"""
    body += f"packed={int(packed)}\n"
    body += "ray_bin=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu/bin/ray\n"
    for job, _ in specs:
        out = job["remote_output"]
        body += shlex.join(["run_member", str(job["gpus"]), out, f"{out}/worker.sh", "run",
                            STAGE, job["model"], job["algorithm"], out, str(job["gpus"])]) + "\n"
    body += "exit \"$failed\"\n"
    marker = "DLRL_ALLOCATION_" + secrets.token_hex(8)
    shell += f'cat > {shlex.quote(allocation + "/allocation.sh")} <<\'{marker}\'\n{body}{marker}\n'
    shell += (f'CPU_PER_GPU={resources["allocation_cpu_per_gpu"]} '
              f'MEM_PER_CPU={resources["allocation_memory_per_cpu_gib"]} ')
    shell += shlex.join([GPU_RUN, partition, "1", str(allocation_gpus), name, "bash",
                         allocation + "/allocation.sh"]) + "\n"
    for job, directory in specs:
        (directory / "allocation.sh").write_text(body)
        (directory / "submission.sh").write_text(shell)
    result = remote(host, shell, GPU_RUN, partition, STAGE)
    for _, directory in specs:
        (directory / "scheduler.log").write_text(result.stdout + result.stderr)
    output = result.stdout + result.stderr
    match = re.search(r"created rjob_name:\s*(\S+)", output)
    namespace = re.search(r"^DLRL_NAMESPACE=(\S+)", output, re.M)
    if not match or not namespace:
        checked(result)
        raise RuntimeError(f"Missing RJob ID or namespace. Receipt: {specs[0][1] / 'job.json'}")
    job_id, namespace = match[1], namespace[1]
    for job, directory in specs:
        job.update(id=job_id, namespace=namespace,
                   rjob_command=shlex.join(["rjob", "get", job_id, "--namespace", namespace]))
        job["job_url"] = hopper_job_url(job)
        write_json(directory / "job.json", job)
    print(f"{namespace}/{job_id}", flush=True)


def hopper(model, algorithm, argv):
    parser = argparse.ArgumentParser(description=f"H200 GSM8K: {model} + {algorithm}, two optimizer updates.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="print the launch settings without contacting PJLab")
    mode.add_argument("--check", action="store_true", help="check remote dependencies without submitting")
    mode.add_argument("--submit-only", action="store_true", help="submit without waiting or downloading")
    mode.add_argument("--collect", metavar="DIR", type=Path, help="wait for and download artifacts from a prior launch")
    parser.add_argument("--ssh-host", help="SSH alias from ~/.ssh/config")
    parser.add_argument("--partition", choices=PARTITIONS, default="agentp")
    parser.add_argument("--small-gpu", action="store_true", help="use reduced workloads for supported models")
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "dlrl-results")
    args = parser.parse_args(argv)
    if args.collect:
        return collect(args.collect.resolve())
    host = args.ssh_host or default_host()
    job, directory = hopper_spec(model, algorithm, args.partition, host, args.output_root.resolve(), args.small_gpu)
    if args.partition == "share" and job["gpus"] != 8:
        parser.error("share requires an eight-GPU allocation. Use the matrix --pack-8 option.")
    if args.plan:
        print(json.dumps(job | hopper_allocation_resources([job], job["gpus"]), indent=2))
        return 0
    if args.check:
        print(checked(remote(host, (SCRIPTS / "hopper_worker.sh").read_text(), "check",
                             STAGE, model, algorithm, job["remote_output"], job["gpus"])).strip())
        return 0
    submit_hopper([(job, directory)], job["gpus"])
    print(f"Receipt: {directory / 'job.json'}", flush=True)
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
