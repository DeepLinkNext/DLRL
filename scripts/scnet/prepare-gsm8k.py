"""Prepare a deterministic GSM8K smoke split from the pinned source Parquets."""
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

raw, out = map(Path, sys.argv[1:])
randomizer = random.Random(427)
out.mkdir(parents=True, exist_ok=True)
schema = pa.schema([
    ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ("reward_model", pa.struct([("ground_truth", pa.string()), ("style", pa.string())])),
    ("data_source", pa.string()),
    ("extra_info", pa.struct([("id", pa.string())])),
])

def normalized(question):
    return " ".join(question.casefold().split())

test = pq.read_table(raw / "test.parquet").to_pylist()
test_questions = {normalized(row["question"]) for row in test}
train = pq.read_table(raw / "train.parquet").to_pylist()
eligible = {}
for row in train:
    key = normalized(row["question"])
    if key not in test_questions:
        eligible.setdefault(key, row)
hashes = {}
for name, source, size in (("train", list(eligible.values()), 128), ("dev", test, 16)):
    rows = []
    for row in randomizer.sample(source, size):
        question = row["question"].strip()
        answer = row["answer"].rpartition("####")[2].strip().replace(",", "")
        if not re.fullmatch(r"[+-]?[0-9]+", answer):
            raise ValueError(f"Expected an integer GSM8K answer, got {answer!r}")
        rows.append({
            "prompt": [{"role": "user", "content": question + "\n\nPut your final answer in a LaTeX boxed expression."}],
            "reward_model": {"ground_truth": str(int(answer)), "style": "rule"},
            "data_source": "openai/gsm8k",
            "extra_info": {"id": hashlib.sha256(normalized(question).encode()).hexdigest()},
        })
    path = out / f"{name}.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps({"source": "openai/gsm8k",
    "revision": "2c868b8af0ba15693ce607396871eb07802efab1", "seed": 427, "sha256": hashes}, indent=2) + "\n")
