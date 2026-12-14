"""Read per-update loss and MFU from the pinned Hopper trainer logs."""

import ast
import re


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def read_metrics(path, framework, gpu_csv=None):
    rows = {step: {} for step in (1, 2)}
    if not path.is_file():
        return rows
    peak = None
    if gpu_csv and gpu_csv.is_file():
        names = gpu_csv.read_text().splitlines()[1:]
        if names and all("H200" in x for x in names):
            # NVIDIA lists the sparse BF16 peak as 1979 (SXM) or 1671 (NVL).
            peak = 835.5 if all("NVL" in x for x in names) else 989.5
    step = None
    for line in re.split(r"[\r\n]+", path.read_text(errors="replace")):
        if framework == "verl":
            match = re.search(r"\bstep:([12]) -", line)
            if match:
                row = rows[int(match[1])]
                for label, key in (("actor/pg_loss", "loss"), ("actor/grad_norm", "grad_norm"),
                                   ("perf/mfu/actor", "mfu"), ("timing_s/update_actor", "update_seconds"),
                                   ("timing_s/step", "step_seconds")):
                    value = re.search(rf"(?:^|\s){label}:(?:np\.float(?:32|64)\()?({NUMBER})", line)
                    if value:
                        row[key] = float(value[1])
                if "mfu" in row:
                    row["mfu_source"] = "verl perf/mfu/actor"
        elif framework == "nemo":
            match = re.search(r"\bStep\s+([12])\s*/\s*2\s*=", line)
            if match:
                step = int(match[1])
            if step is None:
                continue
            for label, key, scale in (("Loss", "loss", 1), ("Grad(?:ient)?[ _]Norm", "grad_norm", 1),
                                      ("Total step time", "step_seconds", 1),
                                      ("Training Model Floating Point Utilization", "mfu", 100)):
                value = re.search(rf"•\s*{label}:\s*({NUMBER})", line, re.I)
                if value:
                    rows[step][key] = float(value[1]) / scale
            if "mfu" in rows[step]:
                rows[step]["mfu_source"] = "NeMo Training Model Floating Point Utilization"
        elif framework == "slime":
            match = re.search(r"\b(step|perf) ([01]): (\{.*\})", line)
            if not match:
                continue
            try:
                metrics = ast.literal_eval(match[3])
            except (SyntaxError, ValueError):
                continue
            row = rows[int(match[2]) + 1]
            if match[1] == "step" and "train/loss" in metrics:
                row.update(loss=metrics["train/loss"], grad_norm=metrics.get("train/grad_norm"))
            elif match[1] == "perf" and "perf/actor_train_tflops" in metrics:
                row.update(actor_tflops_per_gpu=metrics["perf/actor_train_tflops"],
                           update_seconds=metrics.get("perf/actor_train_time"),
                           step_seconds=metrics.get("perf/step_time"))
                if peak:
                    row.update(mfu=row["actor_tflops_per_gpu"] / peak, peak_bf16_tflops_per_gpu=peak,
                               mfu_source="slime actor_train_tflops / dense BF16 GPU peak")
    return rows
