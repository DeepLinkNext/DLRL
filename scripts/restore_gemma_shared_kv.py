"""Restore only the frozen shared-KV tensors omitted by Gemma's NeMo export."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


INDEX = "model.safetensors.index.json"
SUPPLEMENT = "model-dlrl-shared-kv.safetensors"


def weight_index(root):
    index = root / INDEX
    if index.is_file():
        return json.loads(index.read_text())
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
        return {"weight_map": dict.fromkeys(weights.keys(), "model.safetensors")}


def restore(base, trained):
    if base.resolve() == trained.resolve():
        raise ValueError("The base and trained directories must differ")
    original = weight_index(base)["weight_map"]
    index = weight_index(trained)
    exported = index["weight_map"]
    missing = original.keys() - exported.keys()
    if not missing:
        return

    base_config = json.loads((base / "config.json").read_text())
    trained_config = json.loads((trained / "config.json").read_text())
    if base_config["model_type"] != "gemma4" or trained_config["model_type"] != "gemma4":
        raise ValueError("Expected Gemma 4 checkpoints")
    text = base_config["text_config"]
    fields = ("num_hidden_layers", "num_kv_shared_layers")
    if any(trained_config["text_config"][field] != text[field] for field in fields):
        raise ValueError("Gemma 4 shared-KV layouts differ")
    end = text["num_hidden_layers"]
    start = end - text["num_kv_shared_layers"]
    allowed = {
        f"model.language_model.layers.{layer}.self_attn.{weight}.weight"
        for layer in range(start, end)
        for weight in ("k_proj", "v_proj", "k_norm")
    }
    if missing - allowed:
        raise ValueError(f"Unexpected missing Gemma 4 tensors: {sorted(missing - allowed)}")
    if SUPPLEMENT in exported.values():
        raise ValueError("Existing supplement has an incomplete index")

    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(base / name, framework="pt", device="cpu"))
            for name in {original[key] for key in missing}
        }
        tensors = {key: shards[original[key]].get_tensor(key) for key in sorted(missing)}
        tmp_shard = trained / (SUPPLEMENT + ".tmp")
        save_file(tensors, tmp_shard, metadata={"format": "pt"})
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        tmp_shard.replace(trained / SUPPLEMENT)

    exported.update(dict.fromkeys(sorted(missing), SUPPLEMENT))
    metadata = index.get("metadata", {})
    if "total_size" in metadata:
        metadata["total_size"] += size
    tmp_index = trained / (INDEX + ".tmp")
    tmp_index.write_text(json.dumps(index, indent=2) + "\n")
    tmp_index.replace(trained / INDEX)
    print(f"Restored {len(missing)} shared-KV tensors from the fixed Gemma 4 base")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("trained", type=Path)
    args = parser.parse_args()
    restore(args.base, args.trained)


if __name__ == "__main__":
    main()
