"""Pair each official GSM8K rationale with a controlled wrong final answer."""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from prepare_gsm8k import answer
from prepare_math import normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = pq.read_table(args.raw).to_pylist()
    references = {normalized(row["question"]): row for row in raw}
    rows = pq.read_table(args.train).to_pylist()
    assert len(rows) == 128
    tmp = args.output.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            problem = row["prompt"][0]["content"].rsplit("\n\nPut your final answer", 1)[0]
            source = references[normalized(problem)]
            label = answer(source)
            assert label == row["reward_model"]["ground_truth"]
            rationale = source["answer"].rpartition("####")[0].strip()
            pair = {
                "id": row["extra_info"]["id"],
                "prompt": row["prompt"],
                "chosen": [{"role": "assistant", "content": rationale + "\n\\boxed{" + label + "}"}],
                "rejected": [{"role": "assistant", "content": rationale + "\n\\boxed{" + str(int(label) + 1) + "}"}],
            }
            stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
    tmp.replace(args.output)
    print(f"Wrote {len(rows)} controlled preference pairs", flush=True)


if __name__ == "__main__":
    main()
