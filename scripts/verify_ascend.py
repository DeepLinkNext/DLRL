"""Verify frozen inputs and allocated Ascend devices before starting an experiment."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ascend"))
from launch import MODELS, digest, require, validate_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=("910B2", "910C"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("algorithm")
    parser.add_argument("devices", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("pairs")
    args = parser.parse_args()
    import pyarrow.parquet as pq
    import torch_npu
    import torch
    from vllm_ascend.utils import check_ascend_device_type, get_ascend_device_type

    expected = {"910B2": "A2", "910C": "A3"}[args.chip]
    require(torch.npu.device_count() >= args.devices, f"need {args.devices} allocated NPU devices")
    check_ascend_device_type()
    require(get_ascend_device_type().name == expected, f"{args.chip} needs an {expected} worker")
    package, version = ("trl", "0.29.0") if args.algorithm == "dpo" else ("verl", "0.9.1")
    require(importlib.metadata.version(package).split("+")[0] == version, f"expected {package} {version}")
    validate_checkpoint(args.checkpoint, MODELS[args.model])
    manifest = json.loads((args.data / "manifest.json").read_text())
    test = args.data / "test.parquet"
    require(digest(test) == manifest["sha256"][test.name] and pq.ParquetFile(test).metadata.num_rows == 16,
            "evaluation requires the frozen 16-question split")
    if args.algorithm == "dpo":
        require(Path(args.pairs).is_file(), "DPO preference pairs are missing")


if __name__ == "__main__":
    main()
