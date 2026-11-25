"""Run the frozen EvalPlus grader inside the DLRL code sandbox."""
import gzip
import json
from pathlib import Path
import re
import shutil
import sys

from evalplus.evaluate import evaluate
from evalplus.sanitize import sanitize


def grade(name, fixture, candidate_name, expected):
    cache = Path("/tmp/.cache/evalplus")
    cache.mkdir(parents=True, exist_ok=True)
    with gzip.open(Path("/fixtures") / (fixture + ".jsonl.gz"), "rb") as source:
        with (cache / (fixture + ".jsonl")).open("wb") as destination:
            shutil.copyfileobj(source, destination)
    tasks = {row["task_id"]: row for row in map(json.loads, (cache / (fixture + ".jsonl")).read_text().splitlines())}
    inputs = Path("/candidates") / (candidate_name + ".jsonl")
    candidates = [json.loads(line) for line in inputs.read_text().splitlines()]
    if len(tasks) != expected or len(candidates) != expected or {row["task_id"] for row in candidates} != set(tasks):
        raise ValueError(f"{name}: candidate IDs do not match the frozen benchmark")
    solutions = Path("/tmp") / (name + ".jsonl")
    with solutions.open("w") as stream:
        for item in candidates:
            text = item["completion"].rsplit("</think>", 1)[-1]
            blocks = re.findall(r'```(?:python|py)?[ \t]*\n(.*?)```', text, flags=re.S | re.I)
            code = sanitize(blocks[-1] if blocks else text, entrypoint=tasks[item["task_id"]]["entry_point"])
            stream.write(json.dumps({"task_id": item["task_id"], "solution": code}) + "\n")
    evaluate(dataset=name, samples=str(solutions), parallel=1 if name == "mbpp" else 4)
    results = json.loads(solutions.with_suffix(".eval_results.json").read_text())["eval"]
    assert set(results) == set(tasks) and all(len(records) == 1 for records in results.values())
    graded = [records[0] for records in results.values()]
    base = sum(entry["base_status"] == "pass" for entry in graded)
    plus = sum(entry["base_status"] == entry["plus_status"] == "pass" for entry in graded)
    return {"tasks": expected, "base_correct": base, "plus_correct": plus, "pass_at_1": plus / expected}


if __name__ == "__main__":
    suites = {
        "humanevalplus": ("HumanEval+", ("humaneval", "HumanEvalPlus-v0.1.10", "humanevalplus", 164)),
        "mbppplus": ("MBPP+", ("mbpp", "MbppPlus-v0.2.0", "mbppplus", 378)),
    }
    selected = [sys.argv[1]] if len(sys.argv) > 1 else list(suites)
    score = {}
    for name in selected:
        label, arguments = suites[name]
        score[label] = grade(*arguments)
    print("DLRL_EVALPLUS_RESULT " + json.dumps(score), flush=True)
