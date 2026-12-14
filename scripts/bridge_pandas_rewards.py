"""Relay a single training pod's patch requests to an x86 Docker scorer."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from pandas_patch_reward import CASE


READ = """
import json
from pathlib import Path
import re
import sys
root = Path(sys.argv[1])
requests = {
    p.stem: json.loads(p.read_text())
    for p in sorted(root.glob("*.request"))
    if re.fullmatch("[0-9a-f]{32}", p.stem) and not p.with_suffix(".result").exists()
}
print(json.dumps(requests))
"""
WRITE = """
import json
from pathlib import Path
import re
import sys
root, key = Path(sys.argv[1]), sys.argv[2]
assert re.fullmatch("[0-9a-f]{32}", key)
assert (root / (key + ".request")).is_file()
destination = root / (key + ".result")
temporary = root / (key + ".posting")
temporary.write_text(json.dumps(json.load(sys.stdin)))
temporary.replace(destination)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kubectl", default="kubectl")
    parser.add_argument("--kubeconfig", type=Path, required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--pod", required=True)
    parser.add_argument("--exchange", required=True)
    parser.add_argument("--judge-host", default="PJT-via-Fudan")
    parser.add_argument("--judge", required=True, help="absolute scorer script path on the judge host")
    parser.add_argument("--grader", required=True, help="absolute grader JSON path on the judge host")
    parser.add_argument("--image", required=True, help="pinned x86 image reference on the judge host")
    args = parser.parse_args()
    command = [args.kubectl, "--kubeconfig", str(args.kubeconfig), "-n", args.namespace]
    remote = shlex.join(["python3", args.judge, "--grader", args.grader, "--image", args.image])

    def shell(action, *parameters, payload=None):
        request = command + ["exec"]
        if payload is not None:
            request.append("-i")
        request += [args.pod, "--", "python3", "-c", action, args.exchange, *parameters]
        return subprocess.check_output(request, input=payload, text=True, timeout=20)

    def judge(payload):
        if set(payload) != {"case", "patch"} or payload["case"] != CASE:
            raise ValueError("unexpected case in the reward exchange")
        process = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", args.judge_host, remote],
            input=json.dumps(payload), capture_output=True, text=True, timeout=230,
        )
        if not process.stdout.strip():
            raise RuntimeError(process.stderr[-1000:] or "judge returned no result")
        result = json.loads(process.stdout)
        if process.returncode and "error" not in result:
            raise RuntimeError(process.stderr[-1000:] or "judge exited without an error record")
        return result

    with ThreadPoolExecutor(max_workers=4) as workers:
        while True:
            phase = subprocess.check_output(
                command + ["get", "pod", args.pod, "-o", "jsonpath={.status.phase}"],
                text=True, timeout=20,
            ).strip()
            if phase == "Succeeded":
                return
            if phase == "Failed":
                raise RuntimeError(f"training pod {args.pod} failed")
            if phase == "Running":
                requests = json.loads(shell(READ))
                for key, result in zip(requests, workers.map(judge, requests.values()), strict=True):
                    if not re.fullmatch("[0-9a-f]{32}", key):
                        raise ValueError("invalid reward request ID")
                    shell(WRITE, key, payload=json.dumps(result))
                    print(json.dumps({"id": key, **result}), flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
