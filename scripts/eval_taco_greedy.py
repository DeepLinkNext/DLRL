"""Evaluate exactly the frozen TACO test subset with one greedy response."""

import argparse
import asyncio
import json
from pathlib import Path

from transformers import AutoTokenizer

from taco_reward import check_answer


def prompt(row):
    if row["starter_code"]:
        return (row["question"] + "\n\nComplete the provided Python interface. Return your code in one Python code block.\n\n"
                + row["starter_code"])
    return (row["question"] + "\n\nWrite a complete Python program that reads standard input and writes standard output."
            " Return one Python code block.")


async def judge(rows, outputs):
    return await asyncio.gather(*(check_answer("test", row["row_index"], output["text"])
                                  for row, output in zip(rows, outputs, strict=True)))


def generate(model, tokenizer_path, inputs, device, tp, backend):
    if backend == "vllm":
        from vllm import LLM, SamplingParams

        engine = LLM(model=model, tokenizer=tokenizer_path, tensor_parallel_size=tp,
                     dtype="bfloat16", max_model_len=16384, max_num_seqs=16,
                     gpu_memory_utilization=0.68, enforce_eager=True, trust_remote_code=True,
                     limit_mm_per_prompt={"image": 0, "video": 0}, generation_config="vllm")
        params = SamplingParams(n=1, temperature=0, top_p=1, max_tokens=8192, seed=427)
        outputs = engine.generate([{"prompt_token_ids": ids} for ids in inputs], params)
        return [{"text": answer.outputs[0].text} for answer in outputs]

    import sglang as sgl

    npu_options = {"device": "npu", "attention_backend": "ascend", "disable_cuda_graph": True,
                   "enable_multimodal": False, "mamba_ssm_dtype": "bfloat16"} if device == "npu" else {}
    engine = sgl.Engine(model_path=model, tokenizer_path=tokenizer_path, trust_remote_code=True,
                        tp_size=tp, dtype="bfloat16", context_length=16384, max_running_requests=16,
                        mem_fraction_static=0.78, random_seed=427, **npu_options)
    try:
        return engine.generate(input_ids=inputs, sampling_params={
            "n": 1, "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 8192,
        })
    finally:
        engine.shutdown()


def evaluate(model, tokenizer_path, fixture, output, device="cuda", tp=2, backend=None,
             shard_index=0, shards=1):
    backend = backend or ("vllm" if device == "npu" else "sglang")
    rows = [json.loads(line) for line in fixture.open()]
    assert len({row["row_index"] for row in rows}) == len(rows) == 100
    if not 0 <= shard_index < shards <= len(rows):
        raise ValueError("Invalid slice of the frozen evaluation fixture")
    rows = rows[shard_index * len(rows) // shards : (shard_index + 1) * len(rows) // shards]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    inputs = [tokenizer.apply_chat_template([{"role": "user", "content": prompt(row)}],
                                            tokenize=True, return_dict=False, add_generation_prompt=True,
                                            enable_thinking=True) for row in rows]
    assert all(tokens and isinstance(tokens[0], int) and len(tokens) <= 8192 for tokens in inputs)
    answers = generate(model, tokenizer_path, inputs, device, tp, backend)
    passed = asyncio.run(judge(rows, answers))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "answers.jsonl").open("w") as stream:
        for row, answer, correct in zip(rows, answers, passed, strict=True):
            stream.write(json.dumps({"row_index": row["row_index"], "text": answer["text"],
                                     "passed": correct}) + "\n")
    (output / "summary.json").write_text(json.dumps({"model": model, "count": len(passed),
        "correct": sum(passed), "n": 1, "temperature": 0, "backend": backend,
        "pass_at_1": sum(passed) / len(passed)}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("tokenizer")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--backend", choices=("vllm", "sglang"))
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    evaluate(args.model, args.tokenizer, args.fixture, args.output, args.device, args.tp, args.backend,
             args.shard_index, args.shards)
