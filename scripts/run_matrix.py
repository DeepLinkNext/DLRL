"""Run several DLRL model and algorithm combinations on one chip."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tarfile

from launch import (ALGORITHMS, MODELS, PARTITIONS, SCRIPTS, default_host, hopper_allocation_resources,
                    hopper_gpus, hopper_job_url, hopper_spec, submit_hopper, write_json)

from ascend_remote import devices_for, profile

CHIPS = ("Hopper", "910B2", "910C", "BW1000")


def combinations(args, parser):
    if args.pair:
        if args.models or args.algorithms:
            parser.error("--pair cannot be combined with --models or --algorithms")
        selected = [tuple(pair.split(":")) for pair in args.pair]
    else:
        selected = [(m, a) for m in (args.models or MODELS) for a in (args.algorithms or ALGORITHMS)]
    return list(dict.fromkeys(selected))


def launcher(chip, model, algo):
    script = SCRIPTS / chip / f"run_{model}_{algo}.sh"
    if not script.is_file():
        raise ValueError(f"Launcher missing: {script}")
    return script


def visible_devices(args, pairs, parser):
    config = args.config or Path.home() / ".config" / "dlrl" / "910C.json"
    settings = json.loads(config.read_text())
    ids = (args.visible_devices or settings.get("visible_devices", "")).split(",")
    if ids == [""] and (args.plan or args.check):
        return {}
    if any(not device.isdecimal() for device in ids) or len(set(ids)) != len(ids):
        parser.error("Provide distinct, comma-separated 910C NPU IDs from your allocation")
    counts = {pair: devices_for(settings, MODELS[pair[0]], pair[1]) for pair in pairs}
    if max(counts.values()) != len(ids):
        parser.error("Pass the same number of allocated 910C IDs as the largest selected job")
    return {pair: ",".join(ids[:count]) for pair, count in counts.items()}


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
        if args.chip in {"Hopper", "910C"}:
            write_report(group, manifest)
    return int(failed)


def write_report(group, manifest):
    ascend = manifest["chip"] == "910C"
    columns = ("model", "algorithm", "framework", "training_gpus", "allocation_gpus",
               "job_id", "job_url", "rjob_command", "status", "loss_step_1", "loss_step_2",
               "grad_norm_step_1", "grad_norm_step_2", "ce_step_1", "ce_step_2",
               "mfu_step_1_pct", "mfu_step_2_pct", "mfu_source", "logits_step_1", "logits_step_2",
               "initial", "trained", "delta_pp", "train_seconds", "eval_seconds")
    if ascend:
        columns = tuple({"training_gpus": "training_npus", "allocation_gpus": "allocation_npus",
                         "rjob_command": "worker_uri"}.get(column, column) for column in columns)
        columns += ("total_seconds", "npu_hours", "artifact_directory")
    output = group / "results.tsv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(columns)
        for entry in manifest["runs"]:
            receipts = list((group / entry["directory"]).glob("*/job.json"))
            if ascend:
                retries = sorted((group / "retries" / entry["directory"]).glob("*/job.json"))
                if retries:
                    receipts = retries[-1:]
            job_id, status = "", "submission_failed" if entry.get("exit_code") else "pending_submission"
            steps, evaluation, job, elapsed = {}, {}, {}, {}
            if len(receipts) == 1:
                receipt = receipts[0]
                job = json.loads(receipt.read_text())
                if not ascend and not job.get("job_url") and (url := hopper_job_url(job)):
                    job["job_url"] = url
                    write_json(receipt, job)
                job_id = job.get("id", "")
                status = job.get("status", "submitted" if job_id else "submission_unconfirmed")
                result = receipt.with_name("result.json")
                if result.is_file():
                    data = json.loads(result.read_text())
                    steps = {item["step"]: item for item in data["steps"]}
                    evaluation = data.get("evaluation") or {}
                    elapsed = data.get("elapsed") or {}
            elif len(receipts) > 1:
                status = "ambiguous_receipts"
            ce = [(steps.get(i, {}).get("ce") or {}).get("ce_nats_per_token") for i in (1, 2)]
            logits = [len(steps[i]["logits"]) if i in steps else None for i in (1, 2)]
            losses = [steps.get(i, {}).get("loss") for i in (1, 2)]
            grad_norms = [steps.get(i, {}).get("grad_norm") for i in (1, 2)]
            mfu = [steps.get(i, {}).get("mfu") for i in (1, 2)]
            mfu_source = next((s["mfu_source"] for s in steps.values() if "mfu_source" in s), "")
            scores = []
            for side in ("initial", "trained"):
                score = evaluation.get(side)
                scores.append(f"{score['correct']}/{score['completions']}" if score else "")
            device_count = job.get("devices")
            row = [
                entry["model"], entry["algorithm"], job.get("framework"),
                device_count if ascend else job.get("training_gpus", job.get("gpus")),
                device_count if ascend else job.get("allocation_gpus"),
                job_id, job.get("job_url"), job.get("worker_uri" if ascend else "rjob_command"),
                status, *losses, *grad_norms, *ce,
                *(value * 100 if value is not None else "" for value in mfu),
                mfu_source, *logits, *scores, evaluation.get("delta_pp"),
                elapsed.get("train_seconds"), elapsed.get("eval_seconds"),
            ]
            if ascend:
                artifact = str(receipts[0].parent.relative_to(group)) if len(receipts) == 1 else ""
                row.extend((elapsed.get("total_seconds"), elapsed.get("npu_hours"), artifact))
            writer.writerow(row)
    temporary.replace(output)


def hopper_packs(specs):
    packs = []
    for spec in sorted(specs, key=lambda s: s[0]["gpus"], reverse=True):
        for group in packs:
            if sum(s[0]["gpus"] for s in group) + spec[0]["gpus"] <= 8:
                group.append(spec)
                break
        else:
            packs.append([spec])
    return packs


def pack_hopper(args, group, manifest, parser):
    if not (args.plan or args.submit_only) or args.dpo_partition:
        parser.error("Hopper allocation grouping requires --plan or --submit-only, without --dpo-partition")
    host = args.ssh_host or default_host()
    specs = []
    for entry in manifest["runs"]:
        model, algorithm = MODELS[entry["model"]], entry["algorithm"]
        gpus = hopper_gpus(model, algorithm, args.small_gpu)
        partition = (args.serial_8_partition if gpus == 8 else None) or args.partition or "agentp"
        if args.serial_8_partition and gpus < 8 and partition == "share":
            parser.error("Single 1-, 2- and 4-GPU jobs require a partition other than share")
        specs.append(hopper_spec(model, algorithm, partition, host, group / entry["directory"], args.small_gpu))
    entries = {e["directory"]: e for e in manifest["runs"]}
    if args.serial_8_partition:
        serial = [spec for spec in specs if spec[0]["gpus"] == 8]
        allocations = [(serial, 8, True)] if serial else []
        allocations.extend(([spec], spec[0]["gpus"], False) for spec in specs if spec[0]["gpus"] < 8)
    else:
        allocations = [(pack, 8, True) for pack in hopper_packs(specs)]
    if args.plan:
        print(json.dumps([{"partition": pack[0][0]["partition"], "allocation_gpus": gpus,
                           "execution": "serial" if packed else "single", "members": [s[0] for s in pack],
                           **hopper_allocation_resources([s[0] for s in pack], gpus)}
                          for pack, gpus, packed in allocations], indent=2))
        return 0
    group.mkdir(parents=True)
    write_json(group / "matrix.json", manifest)
    print(f"Matrix directory: {group}", flush=True)
    failed = False
    for pack, gpus, packed in allocations:
        try:
            submit_hopper(pack, gpus, packed=packed)
            code = 0
        except (RuntimeError, OSError) as error:
            print(error, file=sys.stderr)
            code = 1
            failed = True
        for _, directory in pack:
            entries[directory.parent.name]["exit_code"] = code
        write_json(group / "matrix.json", manifest)
        write_report(group, manifest)
    return int(failed)


def execute_matrix(args, group, manifest, commands, launch, resume=False):
    failed = 0
    index = 0
    for index, (command, entry) in enumerate(zip(commands, manifest["runs"]), 1):
        if resume:
            receipts = list((group / entry["directory"]).glob("*/job.json"))
            if len(receipts) > 1:
                raise ValueError(f"Ambiguous receipts for {entry['directory']}")
            if receipts:
                receipt = receipts[0]
                if receipt.with_name("result.json").is_file():
                    failed += bool(entry.get("exit_code"))
                    continue
                if not json.loads(receipt.read_text()).get("id"):
                    raise ValueError(f"Submission unconfirmed. Check worker state before retry: {receipt}")
                command = [*command[:2], "--collect", str(receipt.parent)]
        print(f"[{index}/{len(commands)}] {entry['model']} + {entry['algorithm']}", flush=True)
        result = subprocess.run(command)
        entry["exit_code"] = result.returncode
        if launch:
            write_json(group / "matrix.json", manifest)
            if args.chip in {"Hopper", "910C"}:
                write_report(group, manifest)
        if result.returncode:
            failed += 1
            # A disconnected worker may still be using this allocation.
            if args.chip == "910C" and launch:
                receipts = list((group / entry["directory"]).glob("*/job.json"))
                if len(receipts) != 1 or not receipts[0].with_name("result.json").is_file():
                    break
            if args.chip == "BW1000" and launch:
                break
    print(f"{index}/{len(commands)} processed, {failed} failed", flush=True)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS)
    parser.add_argument("--pair", action="append", choices=[f"{m}:{a}" for m in MODELS for a in ALGORITHMS])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true",
                      help="list selected launcher paths offline without reading a profile or submitting jobs")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit-only", action="store_true")
    mode.add_argument("--collect", type=Path, metavar="MATRIX_DIR")
    mode.add_argument("--resume", type=Path, metavar="MATRIX_DIR", help="continue a stopped 910C matrix")
    mode.add_argument("--report", type=Path, metavar="MATRIX_DIR", help="rebuild Hopper or 910C results.tsv offline")
    mode.add_argument("--archive", type=Path, metavar="MATRIX_DIR", help="archive a collected Hopper or 910C matrix")
    parser.add_argument("--config", type=Path, help="Ascend profile or BW1000 worker profile")
    parser.add_argument("--partition", choices=PARTITIONS, help="Hopper partition override")
    parser.add_argument("--dpo-partition", choices=[p for p in PARTITIONS if p != "share"],
                        help="partition for the Hopper DPO runs")
    parser.add_argument("--ssh-host", help="Hopper SSH alias from ~/.ssh/config")
    parser.add_argument("--small-gpu", action="store_true", help="use reduced Hopper workloads for supported runs")
    parser.add_argument("--pack-8", action="store_true", help="submit serial members in eight-GPU allocations")
    parser.add_argument("--serial-8-partition", choices=PARTITIONS,
                        help="run all 8-GPU Hopper combinations sequentially in one allocation on this partition")
    parser.add_argument("--reuse-run", type=Path, action="append", default=[],
                        help="collect an existing matching 910C run into the matrix")
    parser.add_argument("--visible-devices", help="910C already allocated IDs, comma-separated")
    parser.add_argument("--output-root", type=Path, default=Path.cwd() / "dlrl-results")
    args = parser.parse_args()

    if args.collect or args.report or args.archive or args.resume:
        if any((args.models, args.algorithms, args.pair, args.visible_devices, args.config, args.partition,
                args.dpo_partition, args.ssh_host, args.pack_8, args.serial_8_partition, args.small_gpu, args.reuse_run)):
            parser.error("--collect reads selections and destinations from the run receipts")
        if args.resume:
            group = args.resume.resolve()
            manifest = json.loads((group / "matrix.json").read_text())
            if args.chip != "910C" or manifest["chip"] != "910C":
                parser.error("--resume requires a 910C matrix directory")
            commands = [entry["command"] for entry in manifest["runs"]]
            return execute_matrix(args, group, manifest, commands, True, resume=True)
        if args.report or args.archive:
            group = (args.report or args.archive).resolve()
            manifest = json.loads((group / "matrix.json").read_text())
            if args.chip not in {"Hopper", "910C"} or manifest["chip"] != args.chip:
                parser.error("Provide a matching Hopper or 910C matrix directory")
            write_report(group, manifest)
            print(f"Results: {group / 'results.tsv'}")
            if args.archive:
                archive = group.with_name(group.name + ".tar.gz")
                tmp = archive.with_suffix(".tmp")
                with tarfile.open(tmp, "w:gz") as bundle:
                    bundle.add(group, arcname=group.name)
                tmp.replace(archive)
                print(f"Archive: {archive}")
            return 0
        return collect_group(args)
    pairs = combinations(args, parser)
    if args.list:
        for model, algo in pairs:
            print(launcher(args.chip, model, algo).relative_to(SCRIPTS.parent))
        return 0
    if any((args.partition, args.dpo_partition, args.ssh_host)) and args.chip != "Hopper":
        parser.error("--partition, --dpo-partition and --ssh-host apply to Hopper")
    if (args.small_gpu or args.pack_8 or args.serial_8_partition) and args.chip != "Hopper":
        parser.error("--small-gpu, --pack-8 and --serial-8-partition apply to Hopper")
    if args.pack_8 and args.serial_8_partition:
        parser.error("Choose either --pack-8 or --serial-8-partition")
    if not args.pack_8 and args.partition == "share":
        for model, algo in pairs:
            if algo == "DPO" and args.dpo_partition:
                continue
            if hopper_gpus(MODELS[model], algo, args.small_gpu) != 8:
                parser.error("share requires eight GPUs. Use --pack-8 or a different partition.")
    if args.visible_devices and args.chip != "910C":
        parser.error("--visible-devices applies to 910C")
    if args.config and args.chip == "Hopper":
        parser.error("--config applies to Ascend and BW1000")
    if args.submit_only and args.chip == "910C" and len(pairs) > 1:
        parser.error("Run multiple 910C combinations sequentially when reusing an allocation")
    if args.chip == "BW1000" and (args.check or args.submit_only or not args.config):
        parser.error("On the BW1000 worker, pass --config and use --plan or run sequentially")

    existing = {}
    if args.reuse_run:
        if args.chip != "910C" or args.plan or args.check or args.submit_only:
            parser.error("--reuse-run requires a 910C matrix execution")
        config_path = args.config or Path.home() / ".config" / "dlrl" / "910C.json"
        for directory in args.reuse_run:
            directory = directory.resolve()
            job = json.loads((directory / "job.json").read_text())
            model = next((label for label, key in MODELS.items() if key == job["model"]), None)
            pair = (model, job["algorithm"])
            if pair not in pairs or pair in existing:
                parser.error(f"Run does not match a unique selected pair: {directory}")
            config, checkpoint, _ = profile(config_path, job["model"], job["algorithm"])
            expected = {"chip": "910C", "scheduler": "worker", "steps": 2, "evaluation_questions": 16,
                        "evaluation_batch_size": 16, "evaluation_rollouts": 1, "checkpoint": checkpoint,
                        "data": config["data"], "devices": devices_for(config, job["model"], job["algorithm"])}
            if job["algorithm"] != "DPO":
                expected["online"] = config.get("online", {}).get(job["model"], {})
            if any(job.get(key) != value for key, value in expected.items()) or not job.get("id"):
                parser.error(f"Run does not match the matrix profile: {directory}")
            existing[pair] = directory

    ids = visible_devices(args, pairs, parser) if args.chip == "910C" else {}
    bw = json.loads(args.config.read_text()) if args.chip == "BW1000" else None
    stamp = datetime.now(timezone.utc).strftime("%y%m%d-%H%M%S")
    group = args.output_root.resolve() / f"matrix-{args.chip.lower()}-{stamp}-{secrets.token_hex(2)}"
    manifest = {"chip": args.chip, "runs": []}
    commands = []
    for model, algo in pairs:
        script = launcher(args.chip, model, algo)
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
            partition = (args.dpo_partition or args.partition) if algo == "DPO" else args.partition
            if partition:
                options += ["--partition", partition]
            if args.ssh_host:
                options += ["--ssh-host", args.ssh_host]
            if args.small_gpu:
                options += ["--small-gpu"]
            if (model, algo) in ids:
                options += ["--visible-devices", ids[model, algo]]
        commands.append(["bash", str(script), *options])
        manifest["runs"].append({"model": model, "algorithm": algo, "directory": subdir,
                                 **({"command": commands[-1]} if args.chip == "910C" else {})})

    if args.pack_8 or args.serial_8_partition:
        return pack_hopper(args, group, manifest, parser)
    launch = not (args.plan or args.check)
    if launch:
        group.mkdir(parents=True)
        write_json(group / "matrix.json", manifest)
        if args.chip == "910C":
            for command, entry in zip(commands, manifest["runs"]):
                prior = existing.get((entry["model"], entry["algorithm"]))
                if prior:
                    target = group / entry["directory"] / prior.name
                    shutil.copytree(prior, target)
                    entry["reused_from"] = str(prior)
                    command[:] = [*command[:2], "--collect", str(target)]
                    entry["command"] = command
            write_json(group / "matrix.json", manifest)
            write_report(group, manifest)
        print(f"Matrix directory: {group}", flush=True)
    return execute_matrix(args, group, manifest, commands, launch)

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"DLRL matrix: {error}", file=sys.stderr)
        sys.exit(1)
