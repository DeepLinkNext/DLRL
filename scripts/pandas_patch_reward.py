"""veRL reward callback for isolated pandas 51605 patch tests."""

import json
import os
from pathlib import Path
import re
import time
import uuid


CASE = "pandas-dev__pandas-51605"
COMMIT = "b070d87f118709f7493dfd065a17ed506c93b59a"
SOURCE = "pandas/core/indexes/multi.py"
MAX_PATCH_BYTES = 64 * 1024


def extract_patch(solution):
    final = solution.rsplit("</think>", 1)[-1].strip()
    blocks = re.findall(r"```(?:diff|patch)[ \t]*\n(.*?)```", final, re.DOTALL | re.IGNORECASE)
    patch = blocks[-1].strip() if blocks else final
    if not patch.startswith(("diff --git ", "--- a/")) or len(patch.encode("utf-8")) > MAX_PATCH_BYTES:
        return None
    return patch + "\n"


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != CASE or ground_truth != CASE:
        raise ValueError("unexpected case for the pandas 51605 reward")
    patch = extract_patch(solution_str)
    if patch is None:
        return 0.0
    exchange = Path(os.environ["DLRL_PANDAS_REWARD_DIR"])
    name = exchange / uuid.uuid4().hex
    temporary = name.with_suffix(".pending")
    request = name.with_suffix(".request")
    result = name.with_suffix(".result")
    temporary.write_text(json.dumps({"case": CASE, "patch": patch}))
    temporary.replace(request)
    deadline = time.monotonic() + 900
    while not result.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no pandas judge result for request {name.name}")
        time.sleep(0.5)
    record = json.loads(result.read_text())
    if "error" in record:
        raise RuntimeError(f"pandas judge failed for request {name.name}: {record['error']}")
    if type(record.get("score")) is not int or record["score"] not in (0, 1):
        raise ValueError(f"invalid pandas judge score for request {name.name}")
    return float(record["score"])
