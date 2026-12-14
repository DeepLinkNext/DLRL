"""Stop the pinned slime loop at a completed update near the training budget."""

import os
from pathlib import Path
import sys


def train_with_walltime(source):
    text = source.read_text()
    anchor = "    # train loop.\n"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected pinned slime training loop")
    text = text.replace(anchor, """    import shutil
    from time import monotonic

    budget = int(os.environ["DLRL_TRAIN_SECONDS"])
    started_at = monotonic()
    total_rollouts = args.num_rollout
    step_durations = []

""")
    text = "import os\nfrom pathlib import Path\n" + text
    anchor = "        if args.eval_interval is not None and rollout_id == 0"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected pinned slime rollout start")
    text = text.replace(anchor, "        step_started = monotonic()\n" + anchor)
    anchor = "        if release_train or should_run_periodic_action(\n"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected pinned slime checkpoint hook")
    text = text.replace(anchor, """        step_durations.append(monotonic() - step_started)
        predicted_step = sum(step_durations[-3:]) / len(step_durations[-3:])
        if len(step_durations) >= 3 and monotonic() - started_at + predicted_step >= budget:
            args.num_rollout = rollout_id + 1
        last_step = rollout_id == args.num_rollout - 1
        if release_train or should_run_periodic_action(
""")
    text = text.replace("            force_sync = release_train or rollout_id == args.num_rollout - 1",
                        "            force_sync = True")
    anchor = "        offload_train(actor_trains)\n"
    if text.count(anchor) != 1:
        raise RuntimeError("Unexpected pinned slime post-update hook")
    text = text.replace(anchor, """            root = Path(args.save)
            tracker = root / "latest_checkpointed_iteration.txt"
            current = root / f"iter_{int(tracker.read_text()):07d}"
            if not current.is_dir():
                raise RuntimeError(f"Checkpoint tracker points to absent directory: {current}")
            for snapshot in root.glob("iter_*"):
                if snapshot != current and snapshot.is_dir() and snapshot.name[5:].isdigit():
                    shutil.rmtree(snapshot)
        if last_step:
            print(f"DLRL finished {rollout_id + 1}/{total_rollouts} updates in "
                  f"{monotonic() - started_at:.1f} seconds", flush=True)
            break

""" + anchor)
    exec(compile(text, str(source), "exec"), {"__name__": "__main__", "__file__": str(source)})


if __name__ == "__main__":
    train_with_walltime(Path(os.environ["DLRL_SLIME_SOURCE"]) / "train.py")
