"""Freeze the common DLRL GSM8K short-run splits."""
import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_math import normalized


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test-size", type=int, choices=[16, 64], default=64)
    args = parser.parse_args()
    assert not args.output.exists(), args.output
    train = pq.read_table(args.data / "gsm8k-uniform-512/train.parquet")
    test = pq.read_table(args.data / "gsm8k-uniform-1024/test.parquet")
    train_rows, test_rows = train.to_pylist(), test.to_pylist()
    train_keys = [normalized(row["prompt"][0]["content"].split("\n\nPut your final answer", 1)[0]) for row in train_rows]
    test_keys = [normalized(row["problem"]) for row in test_rows]
    assert len(set(train_keys)) == len(train_rows) == 512
    assert len(set(test_keys)) == len(test_rows) == 1319
    assert not (set(train_keys) & set(test_keys))
    train_ids = sorted(random.Random(427).sample(range(len(train_rows)), 128))
    pool = sorted(set(range(len(train_rows))) - set(train_ids))
    dev_ids = sorted(random.Random(429).sample(pool, 32))
    test_ids = sorted(random.Random(428).sample(range(len(test_rows)), args.test_size))
    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}.", dir=args.output.parent))
    pq.write_table(train.take(pa.array(train_ids)), stage / "train.parquet")
    pq.write_table(train.take(pa.array(dev_ids)), stage / "dev.parquet")
    pq.write_table(test.take(pa.array(test_ids)), stage / "test.parquet")
    write_jsonl(stage / "train.slime.jsonl", [
        {"prompt": train_rows[i]["prompt"], "label": train_rows[i]["reward_model"]["ground_truth"]}
        for i in train_ids
    ])
    manifest = {"train_seed": 427, "dev_seed": 429, "test_seed": 428,
                "train_source_indices": train_ids, "dev_source_indices": dev_ids,
                "test_source_indices": test_ids,
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(stage.iterdir())}}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(args.output)


if __name__ == "__main__":
    main()
