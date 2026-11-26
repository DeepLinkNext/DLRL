"""Prepare a run-local overlay for the exact pinned verl V1 actor path."""

from importlib.util import find_spec
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from install_training_ce import edit, replace_once


def instrument(root):
    trainer = root / "trainer/ppo/v1/trainer_base.py"
    engine = root / "workers/engine/fsdp/transformer_impl.py"
    worker = root / "workers/engine_workers.py"

    def trainer_source(source):
        source = replace_once(
            source,
            '        output: TensorDict = self.actor_rollout_wg.update_actor(batch)',
            '        batch.extra_info["dlrl_step"] = self.global_steps\n'
            '        output: TensorDict = self.actor_rollout_wg.update_actor(batch)',
        )
        return replace_once(
            source,
            '            self.logger.log(data=metrics, step=self.global_steps)',
            '            from training_metrics import record_verl_loss\n\n'
            '            record_verl_loss(os.environ["DLRL_ASCEND_METRICS"], self.global_steps, metrics)\n'
            '            self.logger.log(data=metrics, step=self.global_steps)',
        )

    edit(trainer, trainer_source)
    edit(worker, lambda source: replace_once(
        source,
        "        output = self.actor.train_mini_batch(data=data)",
        '        from training_metrics import update_verl\n\n'
        '        output = update_verl(self.actor, data, tu.get(data, key="dlrl_step"), '
        'os.environ["DLRL_ASCEND_METRICS"])',
    ))
    edit(engine, lambda source: replace_once(
        source,
        "            model_output = self.prepare_model_outputs(\n                output=raw_output,",
        "            if not forward_only:\n"
        "                from training_metrics import record_verl_logits\n\n"
        "                record_verl_logits(raw_output.logits, micro_batch)\n\n"
        "            model_output = self.prepare_model_outputs(\n                output=raw_output,",
    ))


def create_overlay(destination):
    spec = find_spec("verl")
    if not spec or not spec.origin:
        raise RuntimeError("Install verl 0.9.1 in the Ascend environment")
    destination.mkdir()
    target = destination / "verl"
    shutil.copytree(Path(spec.origin).parent, target, ignore=shutil.ignore_patterns("__pycache__"))
    instrument(target)
