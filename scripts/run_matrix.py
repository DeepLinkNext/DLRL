"""Run several DLRL model and algorithm combinations on one chip."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import subprocess
import sys

from launch import ALGORITHMS, MODELS, PARTITIONS, SCRIPTS, write_json

CHIPS = ("Hopper", "910B2", "910C", "BW1000")


def combinations(args, parser):
    if args.pair:
        if args.models or args.algorithms:
            parser.error("--pair cannot be combined with --models or --algorithms")
        selected = [tuple(pair.split(":")) for pair in args.pair]
    else:
        selected = [(m, a) for m in (args.models or MODELS) for a in (args.algorithms or ALGORITHMS)]
    return list(dict.fromkeys(selected))


def visible_devices(args, pairs, parser):
    config = args.config or Path.home() / ".config" / "dlrl" / "910C.json"
    settings = json.loads(config.read_text())
    ids = (args.visible_devices or settings.get("visible_devices", "")).split(",")
    if ids == [""] and (args.plan or args.check):
        return {}
    if any(not device.isdecimal() for device in ids) or len(set(ids)) != len(ids):
        parser.error("Provide distinct, comma-separated 910C NPU IDs from your allocation")
    counts = {algo: int(settings.get("dpo_devices", 4) if algo == "DPO" else settings.get("devices", 8))
              for _, algo in pairs}
    if max(counts.values()) != len(ids) or min(counts.values()) <= 0:
        parser.error("Pass the same number of allocated 910C IDs as the largest selected job")
    return {algo: ",".join(ids[:count]) for algo, count in counts.items()}


def bw_options(settings, pair, out, plan):
    model, algo = pair
    checkpoint = settings["checkpoints"][MODELS[model]]
    argv = ["plan"] if plan else []
    argv += ["--checkpoint", checkpoint, "--out", str(out)]
    if algo == "DPO":
        return argv + ["--pairs", settings["pairs"]]
    return argv + ["--data", settings["data"], "--verl-das", settings["verl_das"]]


def collect_group(args):
    group = args.collect.resolve()
    manifest = json.loads((group / "matrix.json").read_text())
    if manifest["chip"] != args.chip:
        raise ValueError(f"This batch uses {manifest['chip']}")
    if args.chip == "BW1000":
        raise ValueError("BW1000 writes its results directly on the worker")
    failed = False
    for entry in manifest["runs"]:
        model, algo = entry["model"], entry["algorithm"]
        receipts = list((group / entry["directory"]).glob("*/job.json"))
        if len(receipts) != 1:
            print(f"{model} + {algo}: expected one job receipt, found {len(receipts)}", file=sys.stderr)
            entry["collection_exit_code"] = 1
        else:
            script = SCRIPTS / args.chip / f"run_{model}_{algo}.sh"
            entry["collection_exit_code"] = subprocess.run(
                ["bash", str(script), "--collect", str(receipts[0].parent)]
            ).returncode
        failed |= entry["collection_exit_code"] != 0
        write_json(group / "matrix.json", manifest)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS)
    parser.add_argument("--pair", action="append", choices=[f"{m}:{a}" for m in MODELS for a in ALGORITHMS])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit-only", action="store_true")
    mode.add_argument("--collect", type=Path, metavar="MATRIX_DIR")
    parser.add_argument("--config", type=Path, help="Ascend profile or BW1000 worker profile")
    parser.add_argument("--partition", choices=PARTITIONS, help="Hopper partition override")
    parser.add_argument("--visible-devices", help="910C already allocated IDs, comma-separated")
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "dlrl-results")
    args = parser.parse_args()

    if args.collect:
        if any((args.models, args.algorithms, args.pair, args.visible_devices, args.config, args.partition)):
            parser.error("--collect reads selections and destinations from the run receipts")
        return collect_group(args)
    pairs = combinations(args, parser)
    if args.partition and args.chip != "Hopper":
        parser.error("--partition applies to Hopper")
    if args.partition == "share" and any(algo == "DPO" for _, algo in pairs):
        parser.error("Hopper share requires 8 GPUs, while DPO uses 4")
    if args.visible_devices and args.chip != "910C":
        parser.error("--visible-devices applies to 910C")
    if args.config and args.chip == "Hopper":
        parser.error("--config applies to Ascend and BW1000")
    if args.submit_only and args.chip == "910C" and len(pairs) > 1:
        parser.error("Run multiple 910C combinations sequentially when reusing an allocation")
    if args.chip == "BW1000" and (args.check or args.submit_only or not args.config):
        parser.error("On the BW1000 worker, pass --config and use --plan or run sequentially")

    ids = visible_devices(args, pairs, parser) if args.chip == "910C" else {}
    bw = json.loads(args.config.read_text()) if args.chip == "BW1000" else None
    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    group = args.output_root.resolve() / f"matrix-{args.chip.lower()}-{stamp}-{secrets.token_hex(2)}"
    manifest = {"chip": args.chip, "runs": []}
    commands = []
    for model, algo in pairs:
        script = SCRIPTS / args.chip / f"run_{model}_{algo}.sh"
        if not script.is_file():
            raise ValueError(f"Launcher missing: {script}")
        subdir = f"{model}_{algo}"
        if bw is not None:
            options = bw_options(bw, (model, algo), group / subdir, args.plan)
        else:
            options = ["--output-root", str(group / subdir)]
            if args.plan:
                options += ["--plan"]
            elif args.check:
                options += ["--check"]
            elif args.submit_only:
                options += ["--submit-only"]
            if args.config:
                options += ["--config", str(args.config)]
            if args.partition:
                options += ["--partition", args.partition]
            if algo in ids:
                options += ["--visible-devices", ids[algo]]
        commands.append(["bash", str(script), *options])
        manifest["runs"].append({"model": model, "algorithm": algo, "directory": subdir})

    launch = not (args.plan or args.check)
    if launch:
        group.mkdir(parents=True)
        write_json(group / "matrix.json", manifest)
        print(f"Matrix directory: {group}", flush=True)
    failed = 0
    for index, (command, entry) in enumerate(zip(commands, manifest["runs"]), 1):
        print(f"[{index}/{len(commands)}] {entry['model']} + {entry['algorithm']}", flush=True)
        result = subprocess.run(command)
        entry["exit_code"] = result.returncode
        if launch:
            write_json(group / "matrix.json", manifest)
        if result.returncode:
            failed += 1
            # A disconnected worker may still be using this allocation.
            if args.chip in {"910C", "BW1000"} and launch:
                break
    print(f"{index}/{len(commands)} processed, {failed} failed", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"DLRL matrix: {error}", file=sys.stderr)
        sys.exit(1)
