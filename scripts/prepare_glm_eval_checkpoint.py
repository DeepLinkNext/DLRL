"""Convert a GLM verl export to the base model's checkpoint layout."""

from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from glm_rollout_weights import split_glm_expert_weights


def prepare(source, reference, temporary):
    with ExitStack() as stack:
        shards = [
            stack.enter_context(safe_open(shard, framework="pt", device="cpu"))
            for shard in sorted(source.glob("*.safetensors"))
        ]
        packed = (".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")
        if not any(name.endswith(packed) for shard in shards for name in shard.keys()):
            return source

        expected = {}
        for path in sorted(reference.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as shard:
                expected.update((name, tuple(shard.get_slice(name).get_shape())) for name in shard.keys())
        layers = json.loads((source / "config.json").read_text())["num_hidden_layers"]
        # The extra draft layer in the base checkpoint is outside the trained policy.
        expected = {name: shape for name, shape in expected.items()
                    if not name.startswith(f"model.layers.{layers}.")}

        # Keep each output shard bounded and let safetensors mmap the input.
        tensors = {}
        weight_map = {}
        total_bytes = shard_bytes = 0
        num_shards = 0

        def write_shard():
            nonlocal shard_bytes, num_shards
            num_shards += 1
            filename = f"model-{num_shards:05d}.safetensors"
            save_file(tensors, temporary / filename, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(tensors, filename))
            tensors.clear()
            shard_bytes = 0

        weights = ((name, shard.get_tensor(name)) for shard in shards for name in shard.keys())
        for name, tensor in split_glm_expert_weights(weights):
            if name in weight_map or name in tensors:
                raise ValueError(f"Duplicate GLM tensor: {name}")
            shape = expected[name]
            if tuple(tensor.shape) != shape and name.endswith(".mlp.gate.e_score_correction_bias"):
                # The legacy FSDP merger concatenates each rank's replicated router buffer.
                copies = tensor.reshape(-1, *shape)
                if not torch.equal(copies, copies[0].expand_as(copies)):
                    raise ValueError(f"GLM router buffer replicas differ: {name}")
                tensor = copies[0]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"GLM tensor {name} has shape {tuple(tensor.shape)}, expected {shape}")
            size = tensor.nbytes
            if tensors and shard_bytes + size > 1024**3:
                write_shard()
            tensors[name] = tensor.contiguous()
            shard_bytes += size
            total_bytes += size
        if tensors:
            write_shard()
        if weight_map.keys() != expected.keys():
            raise ValueError(f"GLM export is missing {len(expected.keys() - weight_map.keys())} base tensors")
    for asset in source.iterdir():
        if asset.is_file() and not asset.name.endswith((".safetensors", ".safetensors.index.json")):
            shutil.copyfile(asset, temporary / asset.name)
    index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (temporary / "model.safetensors.index.json").write_text(json.dumps(index))
    print(f"Prepared {len(weight_map)} tensors in {num_shards} shards from {source}", file=sys.stderr)
    return temporary


if __name__ == "__main__":
    print(prepare(*map(Path, sys.argv[1:])))
