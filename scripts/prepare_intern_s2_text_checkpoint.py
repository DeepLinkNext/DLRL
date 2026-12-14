"""Expose the unchanged Intern-S2 text-generation weights to Qwen-compatible loaders."""
import json
from pathlib import Path
import shutil
import struct
import sys


def project_shard(source: Path, target: Path, names: dict[str, str]) -> int:
    with source.open("rb") as reader:
        header_size = struct.unpack("<Q", reader.read(8))[0]
        header = json.loads(reader.read(header_size))
        metadata = header.pop("__metadata__", {})
        if set(header) == names.keys() and all(old == new for old, new in names.items()):
            target.symlink_to(source.resolve(strict=True))
            return source.stat().st_size - 8 - header_size
        tensors = sorted(names, key=lambda key: header[key]["data_offsets"])
        projected = {"__metadata__": metadata}
        total = 0
        for key in tensors:
            start, end = header[key]["data_offsets"]
            projected[names[key]] = header[key] | {"data_offsets": [total, total + end - start]}
            total += end - start
        encoded = json.dumps(projected, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with target.open("wb") as writer:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for key in tensors:
                start, end = header[key]["data_offsets"]
                reader.seek(8 + header_size + start)
                remaining = end - start
                while remaining:
                    block = reader.read(min(remaining, 16 << 20))
                    if not block:
                        raise EOFError(f"Truncated tensor {key} in {source}")
                    writer.write(block)
                    remaining -= len(block)
        return total


def prepare(original: Path, model: Path) -> None:
    model.mkdir()
    config = json.loads((original / "config.json").read_text())
    assert config["model_type"] == "intern_s2_preview" and config["text_config"]["vocab_size"] == 251392
    config["model_type"] = "qwen3_5_moe"
    config["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    config["language_model_only"] = True
    config["text_config"]["mtp_num_hidden_layers"] = 0
    config["text_config"]["num_nextn_predict_layers"] = 0
    del config["auto_map"], config["ts_config"]

    index_name = "model.safetensors.index.json"
    index = json.loads((original / index_name).read_text())
    weight_map = {}
    shards = {}
    for key, shard in index["weight_map"].items():
        if key.startswith("model.language_model.time_series."):
            continue
        if not key.startswith(("model.language_model.", "model.visual.")) and key != "lm_head.weight":
            continue
        name = key
        if key.startswith("model.language_model.visual."):
            name = "model.visual." + key.removeprefix("model.language_model.visual.")
        if name in weight_map:
            raise ValueError(f"Duplicate projected tensor {name}")
        weight_map[name] = shard
        shards.setdefault(shard, {})[key] = name
    assert len(weight_map) == 1026
    total_size = sum(project_shard(original / shard, model / shard, names) for shard, names in shards.items())
    index["weight_map"] = weight_map
    index["metadata"]["total_size"] = total_size
    for path in original.iterdir():
        if path.is_file() and path.name not in {"config.json", index_name} and path.suffix != ".safetensors":
            if path.suffix == ".py":
                shutil.copyfile(path, model / path.name)
            else:
                (model / path.name).symlink_to(path.resolve(strict=True))
    (model / "config.json").write_text(json.dumps(config))
    (model / index_name).write_text(json.dumps(index))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
