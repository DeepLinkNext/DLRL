"""Preserve GLM layer dispatch when distributed wrappers replace the module type."""

from pathlib import Path
import shutil
import sys


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    path = Path("components/models/glm4_moe_lite/model.py")
    code = (source / path).read_text()
    patches = (
        ("        if is_moe_layer:\n", "        self.is_moe_layer = is_moe_layer\n        if is_moe_layer:\n"),
        (
            "        if isinstance(self.mlp, MLP):\n"
            "            return self.mlp(x)\n"
            "        else:\n"
            "            assert isinstance(self.mlp, MoE)\n"
            "            return self.mlp(x, padding_mask)\n",
            "        if self.is_moe_layer:\n"
            "            return self.mlp(x, padding_mask)\n"
            "        return self.mlp(x)\n",
        ),
    )
    for before, after in patches:
        if code.count(before) != 1:
            raise ValueError("Unexpected GLM layer implementation; verify the pinned AutoModel version")
        code = code.replace(before, after)
    compile(code, str(path), "exec")
    package = output / "nemo_automodel"
    shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__"))
    (package / path).write_text(code)
