"""Find changed same-dtype tensors between the base and exported checkpoint."""
import json
from pathlib import Path
import sys

from safetensors import safe_open
import torch


def index(directory):
    file = directory / "model.safetensors.index.json"
    if file.is_file():
        return json.loads(file.read_text())["weight_map"]
    file = directory / "model.safetensors"
    with safe_open(file, framework="pt") as shard:
        return dict.fromkeys(shard.keys(), file.name)


base, trained = map(Path, sys.argv[1:])
before, after = index(base), index(trained)
for name in sorted(before.keys() & after.keys()):
    if not name.endswith(".weight") or "norm" in name or "embed" in name:
        continue
    with safe_open(base / before[name], framework="pt") as shard:
        initial = shard.get_tensor(name)
    with safe_open(trained / after[name], framework="pt") as shard:
        final = shard.get_tensor(name)
    if initial.shape != final.shape or initial.dtype != final.dtype:
        continue
    if not torch.isfinite(final).all():
        raise SystemExit(f"Nonfinite exported weights in {name}")
    differences = torch.count_nonzero(initial != final).item()
    if differences:
        print(f"{name}: {differences}/{initial.numel()} values changed ({initial.dtype})")
        break
else:
    raise SystemExit("No changed same-dtype weight tensor found")
