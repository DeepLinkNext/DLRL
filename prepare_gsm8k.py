"""Uniformly sample GSM8K train for a DLRL data-only comparison."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_math import normalized

REVISION = "2c868b8af0ba15693ce607396871eb07802efab1"
SEED = 427
SAMPLE_SIZE = 1024


def read_split(path, n):
    rows = pq.read_table(path).to_pylist()
    assert len(rows) == n
    return rows


def answer(row):
    work, separator, label = row["answer"].rpartition("####")
    value = label.strip().replace(",", "")
    if not work.strip() or not separator or not re.fullmatch(r"[+-]?[0-9]+", value):
        raise ValueError(f"Non-integer GSM8K label: {label!r}")
    return str(int(value))


def write_table(path, rows, schema=None):
    temp = path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    root = args.data
    train = read_split(root / "train.raw.parquet", 7473)
    test = read_split(root / "test.raw.parquet", 1319)
    sets = [test, pq.read_table(root.parent / "aime2026.parquet").to_pylist(),
            [json.loads(line) for line in (root.parent / "math500.jsonl").read_text().splitlines()],
            pq.read_table(root.parent / "math-dev.parquet").to_pylist()]
    suffix = "\n\nPut your final answer in a LaTeX boxed expression."
    seen_eval = {normalized(row["question"]) for row in sets[0]}
    seen_eval.update(normalized(row["problem"]) for rows in sets[1:3] for row in rows)
    seen_eval.update(normalized(row["prompt"][0]["content"].removesuffix(suffix)) for row in sets[3])
    unique = {}
    conflicts = set()
    dropped = 0
    for row in train:
        key = normalized(row["question"])
        if key in seen_eval:
            dropped += 1
            continue
        label = answer(row)
        if key in unique and label != unique[key][1]:
            conflicts.add(key)
        unique[key] = (row["question"].strip(), label)
    pool = sorted(unique.keys() - conflicts)
    sample = random.Random(SEED).sample(pool, SAMPLE_SIZE)
    selected = [
        {"prompt": [{"role": "user", "content": unique[key][0] + suffix}],
         "reward_model": {"ground_truth": unique[key][1], "style": "rule"},
         "data_source": "openai/gsm8k",
         "extra_info": {"id": hashlib.sha256(key.encode()).hexdigest()}}
        for key in sample
    ]
    schema = pq.read_schema(root.parent / "math-train.parquet")
    write_table(root / "train.parquet", selected, schema)
    write_table(root / "test.parquet", [{"problem": row["question"], "answer": answer(row)} for row in test])
    manifest = dict(revision=REVISION, seed=SEED, source_train=len(train), eligible_train=len(pool),
                    sampled_train=len(sample), eval_exact_overlap=dropped, conflicting_questions=len(conflicts),
                    test=len(test), train_sha256=hashlib.file_digest((root / "train.parquet").open("rb"), "sha256").hexdigest())
    temp = root / "manifest.json.tmp"
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(root / "manifest.json")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
