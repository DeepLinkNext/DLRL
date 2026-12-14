"""Generate one Astropy patch through a running DeepLinkEngine server."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--served-model", default="intern-s2-preview")
    parser.add_argument("--phase", choices=("initial", "trained"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    prompt_bytes = args.prompt.read_bytes()
    fixture = json.loads(args.prompt_tokens.read_text())
    prompt_hash = hashlib.sha256(prompt_bytes).hexdigest()
    if fixture["prompt_sha256"] != prompt_hash:
        raise ValueError("Prompt token fixture belongs to a different prompt")
    tokens = fixture["tokens"]
    if not tokens or len(tokens) > 4096 or not all(type(token) is int and token >= 0 for token in tokens):
        raise ValueError("Invalid frozen Astropy prompt tokens")

    settings = {"temperature": 0, "top_p": 1, "max_tokens": 2048, "seed": 427, "n": 1}
    payload = {"model": args.served_model, "prompt": tokens, **settings}
    request = Request(args.base_url.rstrip("/") + "/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    started = time.monotonic()
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    choice, = result["choices"]
    usage = result["usage"]
    if usage["prompt_tokens"] != len(tokens) or usage["completion_tokens"] < 1:
        raise RuntimeError("DeepLinkEngine reported incorrect prompt length or no output tokens")

    record = {
        "phase": args.phase,
        "model_path": args.model_path,
        "engine": "DeepLinkEngine",
        "request_id": result["id"],
        "settings": {**settings, "thinking": False, "tp": 2, "dtype": "bfloat16"},
        "prompt_sha256": prompt_hash,
        "prompt_ids_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "prompt_tokens": len(tokens),
        "answer": choice["text"],
        "generated_tokens": usage["completion_tokens"],
        "finish_reason": choice["finish_reason"],
        "generation_seconds": time.monotonic() - started,
    }
    temporary = args.output.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"DeepLinkEngine {args.phase}: {record['generated_tokens']} generated tokens", flush=True)


if __name__ == "__main__":
    main()
