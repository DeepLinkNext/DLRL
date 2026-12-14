"""Package saved DLRL pandas rollout groups for DLTrain's first-step replay."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw = args.rollouts.read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    fixture = pq.read_table(args.dataset).to_pylist()
    assert fixture and all(row["prompt"] == fixture[0]["prompt"] for row in fixture)
    assert all(row["data_source"] == "pandas-dev__pandas-51605" for row in fixture)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
    prompt = tokenizer.apply_chat_template(fixture[0]["prompt"], tokenize=True, add_generation_prompt=True,
                                           enable_thinking=True, return_dict=False)
    rendered = tokenizer.decode(prompt, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    groups = defaultdict(dict)
    for row in rows:
        assert row["step"] == 1 and row["gts"] == "pandas-dev__pandas-51605"
        assert row["input"] == rendered and row["score"] in (0, 1)
        group, sample, turn = row["uid"].rsplit("_", 2)
        assert turn == "0" and sample not in groups[group]
        groups[group][sample] = row
    assert len(groups) == len(fixture)
    replays = []
    for index, group in enumerate(groups.values()):
        assert set(group) == {"0", "1", "2", "3"}
        members = [group[str(i)] for i in range(4)]
        scores = [row["score"] for row in members]
        mean, deviation = statistics.mean(scores), statistics.stdev(scores)
        for row in members:
            # The legacy dump stores text, not rollout token IDs.
            response = tokenizer.encode(row["output"], add_special_tokens=False)
            assert response and tokenizer.decode(response, clean_up_tokenization_spaces=False) == row["output"]
            replays.append({"uid": row["uid"], "group": index, "reward": row["score"],
                            "advantage": (row["score"] - mean) / (deviation + 1e-6), "response_ids": response})
    assert any(row["advantage"] > 0 for row in replays) and any(row["advantage"] < 0 for row in replays)
    seq_length = max(len(prompt) + len(row["response_ids"]) - 1 for row in replays)
    seq_length = 2 * ((seq_length + 1) // 2)
    assert seq_length <= 4096 and tokenizer.pad_token_id is not None
    args.output.write_text(json.dumps({"case": fixture[0]["data_source"],
                                      "provenance": "retokenized text from completed DLRL rollout",
                                      "rollouts_sha256": hashlib.sha256(raw).hexdigest(),
                                      "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                                      "prompt_ids": prompt, "pad_token_id": tokenizer.pad_token_id,
                                      "seq_length": seq_length, "samples": replays}, indent=2) + "\n")


if __name__ == "__main__":
    main()
