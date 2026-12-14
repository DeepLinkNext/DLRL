"""Convert two UEnv training result groups into a 16-rank DLTrain smoke batch."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile


CASE = "pandas-dev__pandas-51605"


def prepare(paths, sample_id, model_id, parameter_version, pad_token_id, max_length):
    samples, episode_ids, generation_ids, digests = [], set(), set(), []
    prompt = tokenizer = dataset = None
    for group, path in enumerate(paths):
        raw = path.read_bytes()
        digests.append(hashlib.sha256(raw).hexdigest())
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != 4:
            raise ValueError(f"{path} must contain four [result, generations] records")
        members = []
        for result, generations in rows:
            score = result.get("score") or {}
            reward = score.get("reward")
            episode_id = result.get("episode_id")
            if (result.get("execution_status") != "completed" or score.get("status") != "ok"
                    or type(reward) not in (float, int) or not math.isfinite(reward)
                    or not isinstance(episode_id, str) or not episode_id or episode_id in episode_ids):
                raise ValueError(f"Unusable or duplicate UEnv episode {episode_id!r}")
            if result.get("sample_id") != sample_id or not result.get("dataset") or not result.get("run_id"):
                raise ValueError(f"Unexpected UEnv sample or dataset for episode {episode_id}")
            if len(generations) != 1:
                raise ValueError(f"Episode {episode_id} requires exactly one generation")
            generation, = generations
            generation_id = generation.get("generation_id")
            input_ids = generation.get("input_token_ids")
            response_ids = generation.get("output_token_ids")
            logprobs = generation.get("output_logprobs")
            loss_mask = generation.get("loss_mask")
            if (generation.get("source") != "real" or generation.get("model_id") != model_id
                    or generation.get("parameter_version") != parameter_version
                    or "parameter_version_range" in generation or not generation.get("tokenizer")
                    or generation.get("finish_reason") not in {"stop", "length", "completed"}
                    or generation.get("tool_calls")
                    or not isinstance(generation_id, str) or not generation_id or generation_id in generation_ids):
                raise ValueError(f"Incompatible generation in episode {episode_id}")
            if (not isinstance(input_ids, list) or not input_ids
                    or not isinstance(response_ids, list) or not response_ids
                    or any(type(token) is not int or token < 0 for token in input_ids + response_ids)
                    or not isinstance(logprobs, list)
                    or any(type(lp) not in (float, int) or not math.isfinite(lp) for lp in logprobs)
                    or not isinstance(loss_mask, list)
                    or any(type(value) is not int or value not in (0, 1) for value in loss_mask)
                    or not any(loss_mask)
                    or not len(response_ids) == len(logprobs) == len(loss_mask) == generation.get("output_token_count")):
                raise ValueError(f"Invalid token trace in episode {episode_id}")
            identity = (input_ids, generation["tokenizer"], result["dataset"])
            if prompt is None:
                prompt, tokenizer, dataset = identity
            elif identity != (prompt, tokenizer, dataset):
                raise ValueError("The two groups must use the same prompt, tokenizer and dataset version")
            episode_ids.add(episode_id)
            generation_ids.add(generation_id)
            members.append({"uid": episode_id, "group": group, "reward": reward,
                            "response_ids": response_ids, "loss_mask": loss_mask,
                            "generation_id": generation_id, "run_id": result.get("run_id")})
        rewards = [row["reward"] for row in members]
        mean, deviation = statistics.mean(rewards), statistics.stdev(rewards)
        for row in members:
            row["advantage"] = (row["reward"] - mean) / (deviation + 1e-6)
        samples.extend(members)

    if not any(row["advantage"] > 0 for row in samples) or not any(row["advantage"] < 0 for row in samples):
        raise ValueError("UEnv rewards did not produce a nonzero group-relative signal")
    seq_length = max(len(prompt) + len(row["response_ids"]) - 1 for row in samples)
    seq_length = 2 * ((seq_length + 1) // 2)
    if seq_length > max_length:
        raise ValueError(f"Sequence length {seq_length} exceeds the smoke batch limit {max_length}")
    return {"case": CASE, "provenance": "UEnv validated single-generation training results",
            "uenv_group_sha256": digests, "dataset": dataset, "sample_id": sample_id, "tokenizer": tokenizer,
            "model_id": model_id, "parameter_version": parameter_version,
            "prompt_ids": prompt, "pad_token_id": pad_token_id, "seq_length": seq_length, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, nargs=2, required=True,
                        help="two JSONL files of [result, generations] pairs from iter_training_batch")
    parser.add_argument("--sample-id", default=CASE, help="published UEnv sample ID for pandas 51605")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--parameter-version", type=int, required=True)
    parser.add_argument("--pad-token-id", type=int, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.parameter_version, args.pad_token_id) < 0 or args.max_length < 2:
        parser.error("parameter version and pad ID must be nonnegative and max length must be at least 2")
    replay = prepare(args.group, args.sample_id, args.model_id, args.parameter_version,
                     args.pad_token_id, args.max_length)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as tmp:
        json.dump(replay, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(args.output)


if __name__ == "__main__":
    main()
