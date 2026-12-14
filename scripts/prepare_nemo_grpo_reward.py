"""Adapt the pinned math environment to the frozen DLRL reward providers."""
from pathlib import Path
import shutil
import sys

source, target = map(Path, sys.argv[1:3])
task = sys.argv[3]
if task not in ("code", "math"):
    raise ValueError(task)
shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
path = target / "nemo_rl/environments/math_environment.py"
text = path.read_text()
anchor = '        ground_truths = [g["ground_truth"] for g in metadata]\n'
start = text.index(anchor, text.index("class MathEnvironment(BaseMathEnvironment):")) + len(anchor)
stop = text.index("        observations = [", start)
if "worker_results = ray.get(futures)" not in text[start:stop]:
    raise ValueError("Unexpected NeMo reward environment")
if task == "code":
    body = """
        import asyncio
        from taco_reward import check_answer

        async def score_batch():
            return await asyncio.gather(*(check_answer("train", truth, answer)
                for truth, answer in zip(ground_truths, assistant_response_batch, strict=True)))

        results = [float(result) for result in asyncio.run(score_batch())]
        print(f"DLRL TACO rewards: {sum(results):.0f}/{len(results)} passed", flush=True)
"""
else:
    body = """
        from math_reference.deepscaler import get_deepscaler_rule_based_reward

        results = [float(get_deepscaler_rule_based_reward(answer, truth))
            for answer, truth in zip(assistant_response_batch, ground_truths, strict=True)]
"""
patched = text[:start] + body + "        extracted_answers = None\n\n" + text[stop:]
compile(patched, str(path), "exec")
path.write_text(patched)
