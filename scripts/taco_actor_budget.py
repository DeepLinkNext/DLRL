"""Reserve and account for Actor compute before Slime consumes a rollout."""

from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path

from slime.rollout.base_types import iter_samples


def check_plan(path, steps, prompts, samples_per_prompt, prompt_limit, response_limit):
    plan = json.loads(Path(path).read_text())
    step_bound = prompts * samples_per_prompt * (prompt_limit + response_limit)
    remaining = plan["cap_actor_flops"] - plan["previously_charged_actor_flops"]
    if steps != plan["updates"] or step_bound != plan["max_step_input_tokens"]:
        raise ValueError("Training configuration differs from the budget reservation")
    if steps * step_bound * plan["actor_flops_per_token"] > remaining:
        raise ValueError("Training reservation exceeds remaining Actor FLOPs")


def charge_rollout(path, rollout_id, samples):
    plan_path = Path(path)
    plan = json.loads(plan_path.read_text())
    ledger_path = plan_path.with_name("actor-budget-ledger.json")
    samples = list(iter_samples(samples))
    tokens = sum(len(sample.tokens) for sample in samples)
    if not 0 < tokens <= plan["max_step_input_tokens"]:
        raise ValueError(f"Rollout {rollout_id} input tokens {tokens} exceed the reservation")

    admission = {"rollout": rollout_id, "input_tokens": tokens,
                 "actor_flops": tokens * plan["actor_flops_per_token"]}
    if plan.get("mixed_reward_groups_only"):
        groups = defaultdict(list)
        for sample in samples:
            groups[sample.group_index].append(sample.reward)
        if len(groups) != 32 or any(len(scores) != 8 or set(scores) != {0.0, 1.0}
                                    for scores in groups.values()):
            raise ValueError("Expected 32 GRPO groups of eight with both TACO rewards")
        admission["mixed_reward_groups"] = len(groups)

    with ledger_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {
            "cap_actor_flops": plan["cap_actor_flops"],
            "charged_actor_flops": plan["previously_charged_actor_flops"],
            "updates": [],
        }
        if rollout_id != len(ledger["updates"]) or rollout_id >= plan["updates"]:
            raise ValueError(f"Unexpected or already charged rollout {rollout_id}")
        charge = admission["actor_flops"]
        if ledger["charged_actor_flops"] + charge > ledger["cap_actor_flops"]:
            raise ValueError("Actor FLOPs cap reached before the next update")
        ledger["charged_actor_flops"] += charge
        ledger["updates"].append(admission)
        temporary = ledger_path.with_suffix(".tmp")
        with temporary.open("w") as output:
            json.dump(ledger, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(ledger_path)
