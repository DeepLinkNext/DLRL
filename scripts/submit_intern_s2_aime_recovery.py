"""Submit frozen AIME 2026 evaluation using previously trained weights."""
import base64
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import sys

import launch

framework = sys.argv[1]
previous_name = {
    "nemo": "dlrl-s2-nemo-math-formal-1127-234101",
    "verl": "dlrl-s2-verl-math-formal-1128-001145",
}[framework]
name = f"dlrl-s2-{framework}-aime-recovery-{datetime.now(timezone.utc):%m%d-%H%M%S}"
partition = "agent"
stage = launch.STAGE
code = f"{stage}/jobs/{name}"
assets = f"{stage}/jobs/{previous_name}"
previous = f"{launch.CHECKPOINTS}/intern-s2-preview/math/{previous_name}"
if len(sys.argv) == 3:
    previous = sys.argv[2]
out = f"{launch.CHECKPOINTS}/intern-s2-preview/math/{name}"
root = Path(__file__).resolve().parents[1]
receipt = root / "dlrl-results" / "intern-s2-grpo-5h" / name
receipt.mkdir()
body = "set -eo pipefail\n" + launch.CLUSTER_ENV
body += '\nmkdir -- "$3" "$4"\n'
for file in ("recover_intern_s2_aime.sh", "consolidate_nemo_policy.sh", "verify_recovered_weights.py"):
    payload = base64.encodebytes((root / "scripts" / file).read_bytes()).decode()
    body += f'base64 -d > "$3/{file}" <<\'DLRLFILE\'\n{payload}DLRLFILE\n'
body += 'printf "DLRL_NAMESPACE=%s\\n" "$NAMESPACE"\n'
command = [launch.GPU_RUN, partition, "1", "8", name, "bash", f"{code}/recover_intern_s2_aime.sh",
           framework, stage, previous, assets, out]
body += "CPU_PER_GPU=8 MEM_PER_CPU=16 " + shlex.join(command) + "\n"
(receipt / "submission.sh").write_text(body)
job = {"name": name, "framework": framework, "scenario": "math", "phase": "eval-recovery",
       "partition": partition, "nodes": 1, "gpus": 8, "stage": code, "remote_output": out,
       "host": "PJT-via-Fudan", "source": previous}
launch.write_json(receipt / "job.json", job)
result = launch.remote(job["host"], body, launch.GPU_RUN, partition, code, out)
log = result.stdout + result.stderr
(receipt / "scheduler.log").write_text(log)
job_id = re.search(r"created rjob_name:\s*(\S+)", log)
namespace = re.search(r"^DLRL_NAMESPACE=(\S+)", log, re.M)
if not job_id or not namespace:
    raise SystemExit(log[-3500:])
job.update(id=job_id[1], namespace=namespace[1])
job["job_url"] = launch.hopper_job_url(job)
launch.write_json(receipt / "job.json", job)
print(job["job_url"])
