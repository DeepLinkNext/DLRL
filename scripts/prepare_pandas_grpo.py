"""Prepare the two prompt groups for the pandas 51605 GRPO smoke run."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from pandas_patch_reward import CASE, COMMIT, SOURCE


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="agent-only case JSONL")
    parser.add_argument("source", type=Path, help="fixed pandas source tarball")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    case, = [json.loads(line) for line in args.case.read_text().splitlines() if line.strip()]
    expected = {"instance_id", "repo", "base_commit", "problem_statement"}
    if (case.keys() != expected or case["instance_id"] != CASE
            or case["repo"] != "pandas-dev/pandas" or case["base_commit"] != COMMIT):
        parser.error("use the agent-only pandas 51605 record at the documented commit")
    if args.output.exists():
        parser.error("output already exists")
    with tarfile.open(args.source) as archive:
        with archive.extractfile(f"pandas-{COMMIT}/{SOURCE}") as stream:
            source = stream.read().decode("utf-8")
    module = ast.parse(source)
    index, = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "MultiIndex"]
    isin, = [node for node in index.body if isinstance(node, ast.FunctionDef) and node.name == "isin"]
    context = "\n".join(source.splitlines()[isin.lineno - 3:isin.end_lineno + 2])
    prompt = (
        f"{case['problem_statement']}\n\n"
        f"Fixed repository revision: {COMMIT}\n"
        f"Context from {SOURCE}, starting at line {isin.lineno - 2}:\n"
        f"```python\n{context}\n```\n\n"
        f"Return one git-compatible unified diff in a diff code block. "
        f"Modify only {SOURCE}. Preserve existing behavior outside this regression."
    )
    rows = [
        {
            "data_source": CASE,
            "prompt": [{"role": "user", "content": prompt}],
            "reward_model": {"style": "rule", "ground_truth": CASE},
            "extra_info": {"index": group, "instance_id": CASE},
        }
        for group in range(2)
    ]
    table = pa.Table.from_pylist(rows)
    stage = Path(tempfile.mkdtemp(prefix=f"{args.output.name}.", dir=args.output.parent))
    pq.write_table(table, stage / "train.parquet")
    # The launcher requires a dev file. Use --benchmark for this smoke run and
    # keep the actual Astropy evaluation outside the trainer.
    pq.write_table(table.slice(0, 1), stage / "dev.parquet")
    manifest = {
        "case": CASE,
        "base_commit": COMMIT,
        "groups": len(rows),
        "source_sha256": sha256(args.source),
        "case_sha256": sha256(args.case),
        "sha256": {file.name: sha256(file) for file in sorted(stage.glob("*.parquet"))},
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stage.rename(args.output)


if __name__ == "__main__":
    main()
