"""Materialize the BF16 policy checkpoint required by the verl FSDP recipe."""

import argparse
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.integrations.mxfp4 import convert_moe_packed_tensors


def main(source: Path, output: Path, device: str = "cuda") -> None:
    if device == "npu":
        import torch_npu

    assert not output.exists(), output
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    assert config.quantization_config["quant_method"] == "mxfp4"
    del config.quantization_config
    config.use_cache = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    expected = {name: tensor.shape for name, tensor in model.state_dict().items()}

    stage = Path(tempfile.mkdtemp(prefix=f"{output.name}.", dir=output.parent))
    source_index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    source_shards = sorted(set(source_index.values()))
    output_index = {}
    total_size = 0
    with ExitStack() as stack:
        files = {f: stack.enter_context(safe_open(source / f, framework="pt", device="cpu")) for f in source_shards}
        for i, (shard, reader) in enumerate(files.items(), start=1):
            weights = {}
            name = f"model-{i:05d}-of-{len(files):05d}.safetensors"
            for key in reader.keys():
                if key.endswith(("_proj_scales", "_proj_blocks")):
                    continue
                weights[key] = reader.get_tensor(key)
            for key in reader.keys():
                if not key.endswith("_proj_blocks"):
                    continue
                parameter = key.removesuffix("_blocks")
                scales_key = parameter + "_scales"
                scales = files[source_index[scales_key]].get_tensor(scales_key)
                blocks = reader.get_tensor(key)
                weights[parameter] = convert_moe_packed_tensors(
                    blocks.to(device), scales.to(device), rows_per_chunk=16384
                ).cpu().contiguous()
            for key, tensor in weights.items():
                assert key not in output_index and tensor.shape == expected[key], (shard, key, tensor.shape)
                assert tensor.dtype == torch.bfloat16, (key, tensor.dtype)
                output_index[key] = name
                total_size += tensor.numel() * tensor.element_size()
            save_file(weights, stage / name, metadata={"format": "pt"})
            print(f"Saved {name} with {len(weights)} tensors", flush=True)

    assert output_index.keys() == expected.keys(), sorted(expected.keys() - output_index.keys())
    config.save_pretrained(stage)
    for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = source / name
        if path.is_file():
            shutil.copyfile(path, stage / name)
    (stage / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": output_index}, indent=2) + "\n"
    )
    stage.rename(output)
    print(f"Saved BF16 checkpoint with {len(output_index)} tensors and {total_size} bytes to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "npu"), default="cuda")
    args = parser.parse_args()
    main(args.source, args.output, args.device)
