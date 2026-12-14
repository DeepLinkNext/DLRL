"""Submit generated Python to the run's isolated TACO judge."""

import asyncio
import json
import os
from pathlib import Path
import re
import time
import uuid


def code_block(text):
    text = text.rsplit("</think>", 1)[-1]
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S | re.I)
    return blocks[-1].strip() if blocks else ""


async def check_answer(split, ident, answer):
    solution = code_block(answer)
    if not solution:
        return False
    exchange = Path(os.environ["DLRL_TACO_JUDGE"])
    name = exchange / uuid.uuid4().hex
    request = name.with_suffix(".request")
    response = name.with_suffix(".result")
    temporary = name.with_suffix(".pending")
    temporary.write_text(json.dumps({"split": split, "id": str(ident), "solution": solution}))
    temporary.replace(request)
    deadline = time.monotonic() + (1800 if split == "train" else 2700)
    while not response.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"TACO judge unavailable after deadline for {split}/{ident}")
        await asyncio.sleep(0.5)
    record = json.loads(response.read_text())
    response.unlink()
    if "error" in record:
        raise RuntimeError(f"TACO infrastructure failed for {split}/{ident}: {record['error']}")
    return record["passed"]


async def reward(args, sample, **kwargs):
    return float(await check_answer("train", sample.label, sample.response))
