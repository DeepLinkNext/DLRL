"""Adapt GLM expert weights and text prompts for the pinned verl/vLLM build."""

from pathlib import Path
import shutil
import sys


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    path = Path("verl/workers/rollout/vllm_rollout/vllm_rollout.py")
    original = (source / path).read_text()
    anchor = (
        '                if type(model).__name__ == "Glm4MoeLiteForCausalLM":\n'
        "                    from glm_rollout_weights import split_glm_expert_weights\n\n"
        "                    weights = split_glm_expert_weights(weights)\n"
        "                model.load_weights(weights)"
    )
    if original.count(anchor) != 1:
        raise ValueError("Expected the pinned GLM rollout weight loader")
    patched = original.replace(
        anchor,
        "                from glm_rollout_weights import split_glm_expert_weights\n\n"
        "                model.load_weights(split_glm_expert_weights(weights))",
    )
    compile(patched, str(path), "exec")
    shutil.copytree(source, output, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(Path(__file__).with_name("glm_rollout_weights.py"), output / "glm_rollout_weights.py")
    (output / path).write_text(patched)

    path = output / "verl/experimental/agent_loop/agent_loop.py"
    original = path.read_text()
    anchor = (
        "        else:\n"
        "            prompt_ids = await self.loop.run_in_executor(\n"
        "                None,\n"
        "                lambda: self.tokenizer.apply_chat_template(\n"
    )
    if original.count(anchor) != 1:
        raise ValueError("Expected the pinned GLM text tokenizer path")
    patched = original.replace(
        anchor,
        anchor.replace("        else:\n", '        else:\n            apply_kwargs["return_dict"] = False\n'),
    )
    compile(patched, str(path), "exec")
    path.write_text(patched)
