"""Validate the NeMo step-2 source or its consolidated Hugging Face export."""

import json
from pathlib import Path
import struct
import sys


def read_json(path):
    return json.loads(path.read_text())


def shard_tensors(path):
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size < 100_000_000:
            raise ValueError(f"Invalid safetensors header size in {path}")
        tensors = json.loads(stream.read(size))
    tensors.pop("__metadata__", None)
    if not tensors:
        raise ValueError(f"No tensors in {path}")
    end = max(tensor["data_offsets"][1] for tensor in tensors.values())
    if path.stat().st_size != 8 + size + end:
        raise ValueError(f"Incomplete safetensors payload in {path}")
    return tensors


def validate_source(step):
    if read_json(step / "training_info.json")["current_step"] != 2:
        raise ValueError("Recovery requires a step-2 checkpoint")
    weights = step / "policy/weights/model"
    expected = read_json(weights / ".hf_metadata/fqn_to_file_index_mapping.json")
    shards = sorted(weights.glob("shard-*.safetensors"))
    if len(shards) != 8:
        raise ValueError(f"Expected eight training shards, found {len(shards)}")
    for shard in shards:
        if shard_tensors(shard).keys() != expected.keys():
            raise ValueError(f"Tensor keys differ from NeMo metadata in {shard}")
    print(f"Validated {len(shards)} NeMo training shards ({len(expected)} tensor keys)")


def indexed_tensors(directory):
    index = read_json(directory / "model.safetensors.index.json")["weight_map"]
    tensors = {}
    for filename in sorted(set(index.values())):
        actual = shard_tensors(directory / filename)
        expected = {key for key, value in index.items() if value == filename}
        if actual.keys() != expected:
            raise ValueError(f"Index does not cover the tensors in {filename}")
        tensors.update({key: meta["shape"] for key, meta in actual.items()})
    return tensors


if __name__ == "__main__":
    mode, directory, *args = sys.argv[1:]
    if mode == "source":
        validate_source(Path(directory))
    elif mode == "consolidated":
        path, shards = Path(directory), Path(args[0])
        metadata = shards / ".hf_metadata"
        config = read_json(path / "config.json")
        if config["model_type"] != read_json(metadata / "config.json")["model_type"]:
            raise ValueError("Exported model type differs from the checkpoint metadata")
        expected = read_json(metadata / "fqn_to_file_index_mapping.json")
        tensors = indexed_tensors(path)
        if not tensors or tensors.keys() != expected.keys():
            raise ValueError("Exported tensor names differ from the checkpoint metadata")
        print(f"Validated the exported weight index and {len(tensors)} tensor payloads")
    elif mode == "export":
        path, base = Path(directory), Path(args[0])
        if read_json(path / "config.json")["model_type"] != read_json(base / "config.json")["model_type"]:
            raise ValueError("Exported model type differs from the evaluation baseline")
        tensors = indexed_tensors(path)
        if tensors != indexed_tensors(base):
            raise ValueError("Exported tensor names or shapes differ from the baseline")
        print(f"Validated the exported weight index and all {len(tensors)} tensor shapes")
    else:
        raise ValueError(f"Unknown validation mode {mode}")
