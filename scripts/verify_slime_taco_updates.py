"""Check that both updates changed Intern-S2 tensors and that judging returned rewards."""

import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys


def sampled_tensor_digest(root, shards, key, headers):
    shard = root / shards[key]
    with shard.open("rb") as handle:
        if shard not in headers:
            length = struct.unpack("<Q", handle.read(8))[0]
            headers[shard] = (8 + length, json.loads(handle.read(length)))
        offset, header = headers[shard]
        tensor = header[key]
        start, end = tensor["data_offsets"]
        size = min(end - start, 1 << 20)
        digest = hashlib.sha256()
        for position in (start, (start + end - size) // 2, end - size):
            handle.seek(offset + position)
            data = handle.read(size)
            if len(data) != size:
                raise EOFError(f"Truncated tensor {key}")
            digest.update(data)
        return tensor["dtype"], tensor["shape"], digest.hexdigest()


def read_index(root):
    return json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]


def verify(trainer, judge, checkpoints):
    values = {}
    for line in trainer.read_text(errors="replace").splitlines():
        step = re.search(r"\bstep (\d+):", line)
        norm = re.search(r"['\"]train/grad_norm['\"]\s*:\s*([\deE.+-]+)", line)
        if step and norm:
            values[int(step[1])] = float(norm[1])
    if sorted(values) != [0, 1] or any(not math.isfinite(v) or v <= 0 for v in values.values()):
        raise ValueError(f"Expected two finite nonzero gradient norms, found {values}")

    results = re.findall(r"^TACO train/.* passed=(True|False|None) error=(True|False)$",
                         judge.read_text(), re.M)
    if not results or any(error == "True" for _, error in results) or not any(p == "True" for p, _ in results):
        raise ValueError("Training judge did not return a valid positive reward without infrastructure errors")

    indexes = [read_index(path) for path in checkpoints]
    shared = set.intersection(*(set(index) for index in indexes))
    keys = sorted(key for key in shared if re.match(r"model\.language_model\.layers\.(0|1|20|39)\.", key)
                  and (".linear_attn." in key or ".self_attn." in key or ".mlp.gate." in key
                       or ".mlp.experts." in key))
    if not keys:
        raise ValueError("No common policy tensors found in the exports")
    headers = {}
    snapshots = [{key: sampled_tensor_digest(path, index, key, headers) for key in keys}
                 for path, index in zip(checkpoints, indexes, strict=True)]
    updates = []
    for step, (before, after) in enumerate(zip(snapshots, snapshots[1:]), 1):
        if any(before[key][:2] != after[key][:2] for key in keys):
            raise ValueError(f"Tensor layout changed at update {step}")
        changed = [key for key in keys if before[key][2] != after[key][2]]
        if not changed:
            raise ValueError(f"No sampled parameter bytes changed at update {step}")
        updates.append({"update": step, "grad_norm": values[step - 1], "sampled_tensors": len(keys),
                        "changed_tensors": changed})
    return {"updates": updates, "training_judge_calls": len(results),
            "training_judge_passes": sum(p == "True" for p, _ in results), "training_judge_errors": 0}


if __name__ == "__main__":
    trainer, judge, initial, first, second, output = map(Path, sys.argv[1:])
    report = verify(trainer, judge, (initial, first, second))
    output.write_text(json.dumps(report, indent=2) + "\n")
