"""Restore the original Intern HF auto_map in a temporary FSDP merge view."""

import json
from shutil import copy2


def copy_intern_code(checkpoint, destination):
    legacy_ties = '_tied_weights_keys = ["lm_head.weight"]'
    supported_ties = '_tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}'
    for source in checkpoint.glob("*.py"):
        target = destination / source.name
        if source.name == "modeling_interns1.py":
            target.write_text(source.read_text().replace(legacy_ties, supported_ties, 1))
        else:
            copy2(source, target)


def clean_config_view(actor, checkpoint, view):
    metadata = view / "huggingface"
    metadata.mkdir(parents=True)
    copy2(actor / "fsdp_config.json", view)
    for path in actor.glob("model_world_size_*_rank_*.pt"):
        (view / path.name).symlink_to(path.resolve())
    for path in (actor / "huggingface").iterdir():
        if path.is_file() and path.suffix != ".py":
            copy2(path, metadata)
    copy_intern_code(checkpoint, metadata)
    config_path = metadata / "config.json"
    trained = json.loads(config_path.read_text())
    original = json.loads((checkpoint / "config.json").read_text())
    if trained["architectures"] != original["architectures"]:
        raise ValueError("The FSDP checkpoint does not match the starting Intern architecture")
    trained["auto_map"] = original["auto_map"]
    config_path.write_text(json.dumps(trained, indent=2) + "\n")
    return view
