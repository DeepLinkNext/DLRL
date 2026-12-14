"""Evaluate one DLRL checkpoint on frozen math benchmarks."""
import argparse
import json
import os
from pathlib import Path

from math_verify import LatexExtractionConfig, ExprExtractionConfig, parse, verify
import pyarrow.parquet as pq
from vllm import LLM, SamplingParams

MAX_TOKENS = 8192
N_SAMPLES = 8
EXTRACTION = [LatexExtractionConfig(), ExprExtractionConfig()]


def benchmarks(root, selected=None):
    result = {}
    if selected in (None, "MATH-500"):
        math500 = [json.loads(line) for line in (root / "math500.jsonl").read_text().splitlines()]
        assert len(math500) == 500, len(math500)
        result["MATH-500"] = math500
    if selected in (None, "AIME-2026"):
        aime = pq.read_table(root / "aime2026.parquet").to_pylist()
        assert len(aime) == 30, len(aime)
        result["AIME-2026"] = aime
    return result


def score(answer, response, family):
    if family == "gpt-oss":
        marker = "<|channel|>final<|message|>"
        if marker not in response:
            return False
        final = response.rsplit(marker, 1)[-1].partition("<|")[0]
    elif family == "gemma":
        thought, end, final = response.partition("<channel|>")
        if not end:
            final = "" if "<|channel>thought" in thought else response
        final = final.partition("<turn|>")[0]
    else:
        final = response.rsplit("</think>", 1)[-1]
    return bool(verify(parse(str(answer), extraction_config=EXTRACTION),
                       parse(final, extraction_config=EXTRACTION)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--family", choices=["qwen", "intern", "glm", "gpt-oss", "gemma"], default="qwen")
    parser.add_argument("--device", choices=["cuda", "npu", "dcu"], default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gsm8k-test", type=Path)
    parser.add_argument("--gsm8k-subset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Only for a smoke run")
    parser.add_argument("--benchmark", choices=["MATH-500", "AIME-2026", "GSM8K-test"])
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding with one answer per question")
    parser.add_argument("--batch-size", type=int, help="Limit concurrent evaluation sequences")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--attention-backend", help="override the vLLM attention backend")
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.shards and args.n_samples > 0 and args.max_tokens > 0):
        parser.error("Invalid sampling or shard configuration")
    if args.greedy and args.n_samples != 1:
        parser.error("--greedy requires --n-samples 1")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    import torch
    if args.device == "npu":
        import torch_npu

        if not torch.npu.is_available() or torch.npu.device_count() < args.tensor_parallel_size:
            raise RuntimeError("Insufficient visible Ascend devices for the requested tensor parallel size")
        device_name = torch.npu.get_device_name(0)
        engine_kwargs = {}
    elif args.device == "dcu":
        from vllm.platforms import current_platform

        if (torch.version.hip is None or not current_platform.is_rocm()
                or torch.cuda.device_count() < args.tensor_parallel_size):
            raise RuntimeError("BW1000 evaluation requires enough visible DCUs and the vLLM-DAS platform")
        device_name = torch.cuda.get_device_name()
        engine_kwargs = {}
    elif not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("This baseline requires an NVIDIA Hopper GPU")
    else:
        device_name = torch.cuda.get_device_name()
        engine_kwargs = {"additional_config": {"gdn_prefill_backend": "triton"}}
    if args.gsm8k_subset:
        rows = pq.read_table(args.gsm8k_subset).to_pylist()
        assert len(rows) in (16, 64)
        datasets = {"GSM8K-test": rows}
    else:
        datasets = benchmarks(args.data, args.benchmark)
    if args.gsm8k_test and not args.gsm8k_subset:
        datasets["GSM8K-test"] = pq.read_table(args.gsm8k_test).to_pylist()
        assert len(datasets["GSM8K-test"]) == 1319
    if args.benchmark == "GSM8K-test" and not (args.gsm8k_test or args.gsm8k_subset):
        parser.error("--benchmark GSM8K-test requires --gsm8k-test or --gsm8k-subset")
    if args.benchmark:
        datasets = {args.benchmark: datasets[args.benchmark]}
    if args.batch_size is not None:
        engine_kwargs["max_num_seqs"] = args.batch_size
    if args.attention_backend:
        engine_kwargs["attention_backend"] = args.attention_backend
    modality_limits = {"image": 0, "video": 0}
    if args.family == "gemma":
        modality_limits["audio"] = 0
    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16",
              max_model_len=args.max_tokens + 2048, gpu_memory_utilization=args.memory_fraction,
              enforce_eager=args.enforce_eager,
              tensor_parallel_size=args.tensor_parallel_size,
              trust_remote_code=args.family == "intern",
              limit_mm_per_prompt=modality_limits, generation_config="vllm",
              **engine_kwargs)
    temperature, top_p = (0.0, 1.0) if args.greedy else (0.7, 0.95)
    sampling = SamplingParams(n=args.n_samples, max_tokens=args.max_tokens, temperature=temperature,
                              top_p=top_p, seed=427, skip_special_tokens=args.family not in {"gpt-oss", "gemma"})
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, data in datasets.items():
        if args.limit is not None:
            data = data[:args.limit]
        data = data[args.shard_index::args.shards]
        conversations = [[{"role": "user", "content":
            f"{row['problem']}\n\nPut your final answer in a LaTeX boxed expression."}] for row in data]
        template = {"reasoning_effort": "medium"} if args.family == "gpt-oss" else {"enable_thinking": True}
        output = llm.chat(conversations, sampling_params=sampling, chat_template_kwargs=template)
        correct = total = clipped = generated_tokens = 0
        details = args.out / (name + ".jsonl.tmp")
        with details.open("w") as stream:
            for row, prediction in zip(data, output, strict=True):
                for result in prediction.outputs:
                    passed = score(row["answer"], result.text, args.family)
                    correct += passed
                    total += 1
                    clipped += result.finish_reason == "length"
                    generated_tokens += len(result.token_ids)
                    stream.write(json.dumps({"problem": row["problem"], "answer": row["answer"],
                                             "text": result.text, "correct": passed,
                                             "finish_reason": result.finish_reason}) + "\n")
        details.replace(args.out / (name + ".jsonl"))
        results[name] = {f"avg_at_{args.n_samples}": correct / total, "correct_completions": correct,
                         "completions": total, "length_capped": clipped,
                         "generated_tokens": generated_tokens, "problems": len(data)}
    summary = {"model": args.model, "tokenizer": args.tokenizer, "smoke": args.limit is not None,
               "family": args.family, "tensor_parallel_size": args.tensor_parallel_size,
               "max_new_tokens": args.max_tokens, "n_samples": args.n_samples, "temperature": temperature, "top_p": top_p,
               "batch_size": args.batch_size, "attention_backend": args.attention_backend,
               "gpu": device_name, "results": results}
    temp = args.out / "summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temp, args.out / "summary.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
