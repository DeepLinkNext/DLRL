"""DLRL math initial evaluation for models served by the approved SGLang image."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import sglang as sgl
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
from transformers import AutoTokenizer


def evaluate(args):
    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
    engine = sgl.Engine(
        model_path=args.model,
        tokenizer_path=tokenizer_name,
        trust_remote_code=True,
        tp_size=args.tp,
        dtype="bfloat16",
        context_length=10240,
        mem_fraction_static=0.78,
        max_running_requests=128,
        random_seed=427,
        sampling_defaults="openai",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if args.gsm8k_subset:
        rows = pq.read_table(args.gsm8k_subset).to_pylist()
        assert len(rows) in (16, 64)
        datasets = {"GSM8K-test": rows}
    else:
        datasets = {
            "MATH-500": [json.loads(line) for line in (args.data / "math500.jsonl").read_text().splitlines()],
            "AIME-2026": pq.read_table(args.data / "aime2026.parquet").to_pylist(),
        }
    results = {}
    try:
        for name, rows in datasets.items():
            ids = []
            for row in rows:
                dialog = [{"role": "user", "content": row["problem"] +
                           "\n\nPut your final answer in a LaTeX boxed expression."}]
                tokens = tokenizer.apply_chat_template(
                    dialog, tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True
                )
                assert all(isinstance(token, int) for token in tokens) and len(tokens) <= 2048
                ids.extend([tokens] * 8)
            parameters = {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 8192}
            if args.family == "gemma":
                parameters["skip_special_tokens"] = False
            outputs = engine.generate(input_ids=ids, sampling_params=parameters)
            assert len(outputs) == len(ids)
            correct = capped = generated = 0
            temporary = args.out / (name + ".jsonl.tmp")
            extraction = [LatexExtractionConfig(), ExprExtractionConfig()]
            with temporary.open("w") as stream:
                for i, row in enumerate(rows):
                    gold = parse(str(row["answer"]), extraction_config=extraction)
                    for result in outputs[i * 8:(i + 1) * 8]:
                        text = result["text"]
                        reason = result["meta_info"]["finish_reason"]["type"]
                        if args.family == "gemma":
                            thought, end, final = text.partition("<channel|>")
                            if not end:
                                final = "" if "<|channel>thought" in thought else text
                            final = final.partition("<turn|>")[0]
                        else:
                            final = text.rsplit("</think>", 1)[-1]
                        passed = bool(verify(gold, parse(final, extraction_config=extraction)))
                        correct += passed
                        capped += reason == "length"
                        generated += result["meta_info"]["completion_tokens"]
                        stream.write(json.dumps({"problem": row["problem"], "text": text,
                                                 "correct": passed, "finish_reason": reason}) + "\n")
            temporary.replace(args.out / (name + ".jsonl"))
            results[name] = {"problems": len(rows), "completions": len(ids), "correct_completions": correct,
                             "length_capped": capped, "generated_tokens": generated, "avg_at_8": correct / len(ids)}
            print(name, results[name], flush=True)
    finally:
        engine.shutdown()
    tmp = args.out / "summary.json.tmp"
    tmp.write_text(json.dumps({"model": args.model, "engine": "sglang", "max_new_tokens": 8192,
                               "n_samples": 8, "results": results}, indent=2) + "\n")
    tmp.replace(args.out / "summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--gsm8k-subset", type=Path)
    parser.add_argument("--tokenizer")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--family", choices=["intern", "gemma", "glm"], default="intern")
    evaluate(parser.parse_args())
