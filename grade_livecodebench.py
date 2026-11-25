"""Evaluate the pinned LiveCodeBench v6 tail using its official test runner."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pickle
import re
import subprocess
import sys
import zlib


def grade_worker():
    from testing_util import run_test
    case = json.load(sys.stdin)
    results, _ = run_test({"input_output": json.dumps(case["tests"])}, test=case["solution"], timeout=6)
    print("DLRL_CASE " + json.dumps(bool(results) and all(r in (True,) for r in results)))


def score(case):
    try:
        result = subprocess.run(
            [sys.executable, __file__, "--case"], input=json.dumps(case), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=45, check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0 and "DLRL_CASE true" in result.stdout.splitlines()[-1:]


def cases():
    fixture = Path("/fixture.jsonl")
    generated = Path("/generated.jsonl")
    with generated.open() as file:
        candidates = {item["task_id"]: item["completion"] for item in map(json.loads, file)}
    count = 0
    with fixture.open() as file:
        for item in map(json.loads, file):
            task_id = item["question_id"]
            response = candidates.pop(task_id).rsplit("</think>", 1)[-1]
            chunks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", response, flags=re.S | re.I)
            solution = chunks[-1] if chunks else ""
            private = item["private_test_cases"]
            try:
                tests = json.loads(private)
            except json.JSONDecodeError:
                # The pinned publisher artifact stores compressed, pickled JSON strings.
                tests = json.loads(pickle.loads(zlib.decompress(base64.b64decode(private))))
            tests = json.loads(item["public_test_cases"]) + tests
            count += 1
            yield {
                "tests": {"inputs": [x["input"] for x in tests], "outputs": [x["output"] for x in tests],
                          "fn_name": json.loads(item["metadata"]).get("func_name")},
                "solution": solution,
            }
    if count != 175 or candidates:
        raise ValueError("Candidate IDs and benchmark do not match")


if __name__ == "__main__":
    if "--case" in sys.argv:
        grade_worker()
    else:
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(score, cases()))
        print("DLRL_LCB_RESULT " + json.dumps({"pass_at_1": sum(results) / len(results),
                                               "passed": sum(results), "tasks": len(results)}), flush=True)
