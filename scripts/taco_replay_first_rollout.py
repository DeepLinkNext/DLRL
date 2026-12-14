"""Replay a recorded first TACO rollout, then resume live generation."""

import logging
import os
from pathlib import Path

from slime.observability.rollout_data_utils import save_debug_rollout_data
from slime.rollout.base_types import iter_samples
from slime.rollout.forge_load import generate_rollout as load_recorded_rollout
from slime.rollout.sglang_rollout import generate_rollout as generate_live_rollout

logger = logging.getLogger(__name__)


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    if evaluation:
        return generate_live_rollout(args, rollout_id, data_source, evaluation=evaluation)

    if rollout_id == 0 and (path := os.environ.get("DLRL_TACO_FIRST_ROLLOUT")):
        args.load_forge_rollout_data = path
        output = load_recorded_rollout(args, rollout_id, data_source)
        groups = data_source.get_samples(args.rollout_batch_size)
        expected = [(s.index, s.group_index, s.prompt, s.label) for group in groups for s in group]
        recorded = [(s.index, s.group_index, s.prompt, s.label) for s in output.samples]
        if sorted(recorded, key=lambda row: row[0]) != expected:
            raise ValueError("Recorded first rollout differs from the frozen training prompt order")
        logger.info("Replaying %d judged TACO responses from %s", len(recorded), path)
    else:
        output = generate_live_rollout(args, rollout_id, data_source)

    folder = Path(os.environ["DLRL_TACO_ROLLOUT_DIR"])
    temporary = folder / "rollout-{rollout_id}.incoming.pt"
    save_debug_rollout_data(str(temporary), list(iter_samples(output.samples)),
                            rollout_id=rollout_id, evaluation=False, args=args)
    Path(str(temporary).format(rollout_id=rollout_id)).replace(folder / f"rollout-{rollout_id}.pt")
    if plan := os.environ.get("DLRL_TACO_BUDGET_PLAN"):
        from taco_actor_budget import charge_rollout

        charge_rollout(plan, rollout_id, output.samples)
    return output
