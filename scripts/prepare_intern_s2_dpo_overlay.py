"""Use the multimodal checkpoint's native module hierarchy for text-only DPO."""

from pathlib import Path
import shutil
import sys


if __name__ == "__main__":
    source, output, checkpoint, model = map(Path, sys.argv[1:5])
    gpus = int(sys.argv[5])
    mapping = Path("nemo_rl/models/automodel/utils.py")
    anchor = '    "internvl": NeMoAutoModelForImageTextToText,\n'
    original = (source / mapping).read_text()
    if original.count(anchor) != 1 or '"intern_s2_preview":' in original:
        raise ValueError("Unexpected NeMo AutoModel factory; verify the pinned overlay")
    patched = original.replace(
        anchor, anchor + '    "intern_s2_preview": NeMoAutoModelForImageTextToText,\n'
    )
    compile(patched, str(mapping), "exec")
    shutil.copytree(source, output, ignore=shutil.ignore_patterns("__pycache__"))
    (output / mapping).write_text(patched)

    if gpus == 8:
        # Each rank needs both sequences of a preference pair. Keep the original
        # sampler and duplicate each complete batch for the additional ranks.
        path = output / "nemo_rl/algorithms/dpo.py"
        code = path.read_text()
        replacements = (
            (
                "            batch = next(dataloader_iter)\n",
                "            batch = next(dataloader_iter)\n"
                "            if policy.sharding_annotations.get_axis_size('data_parallel') != 8 or batch.size != 8:\n"
                "                raise ValueError('Intern-S2 eight-GPU DPO requires four complete preference pairs')\n"
                "            batch = batch.select_indices(list(range(batch.size)) * 2)\n",
            ),
            (
                'gbs=master_config.policy["train_global_batch_size"] * 2,',
                "gbs=batch.size,",
            ),
        )
        for before, after in replacements:
            if code.count(before) != 1:
                raise ValueError("Unexpected NeMo DPO implementation; verify the pinned overlay")
            code = code.replace(before, after)
        compile(code, str(path), "exec")
        path.write_text(code)

    # Transformers 5.12 derives causal cache positions from the cache itself.
    # Preserve cache_position for the linear-attention mask in the checkpoint code.
    name = "modeling_interns2_preview.py"
    original = (checkpoint / name).read_text()
    call = '            cache_position=cache_position,\n            past_key_values=past_key_values,\n            position_ids=text_position_ids,'
    if original.count(call) != 1:
        raise ValueError("Expected the pinned Intern-S2 causal-mask call")
    patched = original.replace(call, call.split("\n", 1)[1])
    compile(patched, name, "exec")
    model.mkdir()
    for asset in checkpoint.iterdir():
        if asset.is_file() and asset.name != name:
            if asset.suffix == ".py":
                shutil.copyfile(asset, model / asset.name)
            else:
                (model / asset.name).symlink_to(asset.resolve())
    (model / name).write_text(patched)
