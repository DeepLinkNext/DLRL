"""Build offline DPO pairs from verified samples of the frozen DLRL math training split."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from vllm import LLM, SamplingParams

from math_integer_reward import BOX, INTEGER, compute_score


def generate(args):
    rows = pq.read_table(args.data).to_pylist()[:1024]
    rows = rows[args.shard_index::args.shards]
    model = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=18432,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        generation_config="vllm",
        limit_mm_per_prompt={"image": 0, "video": 0},
        additional_config={"gdn_prefill_backend": "triton"},
    )
    tokenizer = model.get_tokenizer()
    rows = [row for row in rows if len(tokenizer.apply_chat_template(
        row["prompt"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True
    )) <= 2048]
    sampling = SamplingParams(n=8, max_tokens=16384, temperature=0.7, top_p=0.95, seed=427)
    outputs = model.chat(
        [row["prompt"] for row in rows],
        sampling_params=sampling,
        chat_template_kwargs={"enable_thinking": True},
    )
    temporary = args.out.with_suffix(".tmp")
    pairs = 0
    with temporary.open("w") as stream:
        for row, prediction in zip(rows, outputs, strict=True):
            positive, negative = [], []
            ground_truth = row["reward_model"]["ground_truth"]
            for sample in prediction.outputs:
                if sample.finish_reason != "stop" or "</think>" not in sample.text:
                    continue
                answer = sample.text.rsplit("</think>", 1)[-1]
                boxed = BOX.findall(answer)
                if not boxed or not INTEGER.fullmatch(boxed[-1].strip()):
                    continue
                passed = compute_score(row["data_source"], sample.text, ground_truth)
                (positive if passed else negative).append(sample.text)
            if positive and negative:
                pair = {
                    "id": row["extra_info"]["id"],
                    "prompt": row["prompt"],
                    "chosen": [{"role": "assistant", "content": positive[0]}],
                    "rejected": [{"role": "assistant", "content": negative[0]}],
                }
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
                pairs += 1
    temporary.replace(args.out)
    print(json.dumps({"problems": len(rows), "pairs": pairs, "path": str(args.out)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()
    assert 0 <= args.shard_index < args.shards
    generate(args)
