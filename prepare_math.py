"""Freeze a deterministic, exact-deduped DAPO train/dev split for verl."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def question_text(text):
    return re.split(r"\n\s*The last line of your response should", text, maxsplit=1)[0].strip()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    root = args.data
    heldout = {
        normalized(row["problem"])
        for row in [*(json.loads(line) for line in (root / "math500.jsonl").read_text().splitlines()),
                    *pq.read_table(root / "aime2026.parquet").to_pylist()]
    }
    source = pq.ParquetFile(root / "dapo-raw.parquet")
    prompts = {}
    conflicting = set()
    noninteger = excluded = 0
    for batch in source.iter_batches(columns=["prompt", "reward_model"], batch_size=32768):
        for row in batch.to_pylist():
            text = question_text(row["prompt"][0]["content"])
            key = normalized(text)
            if key in heldout:
                excluded += 1
                continue
            answer = str(row["reward_model"]["ground_truth"]).strip()
            if not re.fullmatch(r"[+-]?\d+", answer):
                noninteger += 1
                continue
            if key in prompts and prompts[key]["reward_model"]["ground_truth"] != str(int(answer)):
                conflicting.add(key)
            prompts[key] = {
                "prompt": [{"role": "user", "content":
                    f"{text}\n\nPut your final answer in a LaTeX boxed expression."}],
                "reward_model": {"ground_truth": str(int(answer)), "style": "rule"},
                "data_source": "math_dapo",
                "extra_info": {"id": digest(key)},
            }
    rows = [row for key, row in prompts.items() if key not in conflicting]
    rows.sort(key=lambda row: row["extra_info"]["id"])
    assert len(rows) > 1000, len(rows)
    for name, subset in [("math-dev", rows[:256]), ("math-train", rows[256:])]:
        temporary = root / (name + ".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(subset), temporary)
        temporary.replace(root / (name + ".parquet"))
    manifest = {"source_rows": source.metadata.num_rows, "train": len(rows) - 256, "dev": 256,
                "exact_eval_overlap_rows": excluded, "non_integer_rows": noninteger,
                "conflicting_questions": len(conflicting)}
    print(json.dumps(manifest), flush=True)
    (root / "math-data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
