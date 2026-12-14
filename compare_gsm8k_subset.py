"""Summarize paired GSM8K results for the frozen subset."""
import argparse
import collections
import json
from pathlib import Path

import pyarrow.parquet as pq


def counts(directory, questions, n_samples):
    direct = directory / "GSM8K-test.jsonl"
    paths = [direct] if direct.is_file() else sorted(directory.glob("shard-*/GSM8K-test.jsonl"))
    groups = collections.defaultdict(list)
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["problem"] in questions:
                    groups[row["problem"]].append(row)
    assert groups.keys() == questions
    assert all(len(rows) == n_samples for rows in groups.values())
    correct = sum(row["correct"] for rows in groups.values() for row in rows)
    length_capped = sum(row["finish_reason"] == "length" for rows in groups.values() for row in rows)
    return {"correct": correct, "completions": n_samples * len(questions), "length_capped": length_capped}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", type=Path)
    parser.add_argument("initial", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n-samples", type=int, choices=(1, 8), default=8)
    args = parser.parse_args()
    questions = set(pq.read_table(args.subset, columns=["problem"])["problem"].to_pylist())
    assert len(questions) in (16, 64)
    initial = counts(args.initial, questions, args.n_samples)
    trained = counts(args.trained, questions, args.n_samples)
    result = dict(problems=len(questions), initial=initial, trained=trained,
                  delta_pp=100 * (trained["correct"] - initial["correct"]) / trained["completions"])
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
