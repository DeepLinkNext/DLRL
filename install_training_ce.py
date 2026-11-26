"""Instrument an isolated copy of the pinned DLRL framework sources."""

import argparse
from pathlib import Path


def edit(path, transform):
    source = transform(path.read_text())
    compile(source, str(path), "exec")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(source)
    temporary.replace(path)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return source.replace(old, new)


def install_verl(root):
    actor = root / "verl/workers/actor/dp_actor.py"
    old = """                    logits = output.logits

                    logits.div_(temperature)"""
    new = """                    logits = output.logits
                    from record_training_ce import add_token_ce, recording_ce

                    if recording_ce() and model is self.actor_module and "response_mask" in micro_batch:
                        response_logits = self._select_response_positions(
                            logits, response_length=response_length, response_start_idx=response_start_idx,
                        )
                        add_token_ce(response_logits, micro_batch["responses"], micro_batch["response_mask"])

                    logits.div_(temperature)"""
    edit(actor, lambda text: replace_once(text, old, new))


def install_nemo(root):
    worker = root / "nemo_rl/models/policy/workers/automodel_policy_worker.py"
    edit(worker, lambda text: replace_once(
        text, "from record_nemo_logits import record_nemo_update",
        "from record_training_logits import record_nemo_update",
    ))
    postprocessor = root / "nemo_rl/models/automodel/train.py"
    old = """        # Under CP, ``logits`` is this rank's local shard"""
    new = """        from record_training_ce import add_token_ce, recording_ce

        if recording_ce():
            if cp_sharder is not None or self.enable_seq_packing:
                raise ValueError("The DLRL CE recorder expects unsharded, unpacked sequences")
            ids = data_dict["input_ids"]
            mask = data_dict["token_mask"][:, 1:]
            if "sample_mask" in data_dict:
                mask = mask * data_dict["sample_mask"].reshape(-1, 1)
            scores = logits[:, :-1, :]
            labels = ids[:, 1:]
            if hasattr(self.loss_fn, "split_output_tensor"):
                scores = self.loss_fn.split_output_tensor(scores, data_dict)[0]
                labels = self.loss_fn.split_output_tensor(labels, data_dict)[0]
                mask = self.loss_fn.split_output_tensor(mask, data_dict)[0]
            add_token_ce(scores, labels, mask)

        # Under CP, ``logits`` is this rank's local shard"""
    edit(postprocessor, lambda text: replace_once(text, old, new))


def install_slime(root):
    base = root / "slime/backends/megatron_utils"

    def instrument_step(text):
        anchor = "    # Forward pass.\n    forward_backward_func = get_forward_backward_func()"
        text = replace_once(text, anchor, """    from record_training_ce import begin_step, finish_step

    ce_token = begin_step()
""" + anchor)
        anchor = "    # release grad\n    for model_chunk in model:"
        return replace_once(text, anchor, """    write_ce = valid_step and mpu.is_pipeline_last_stage(ignore_virtual=True)
    finish_step(
        ce_token, rollout_id + 1, mpu.get_data_parallel_group(),
        writer=mpu.get_tensor_model_parallel_rank() == 0 and mpu.get_data_parallel_rank() == 0,
        aggregate=write_ce,
    )

""" + anchor)

    edit(base / "model.py", instrument_step)
    old = '    log_probs = log_probs_and_entropy["log_probs"]\n    # Snapshot'
    new = '''    from record_training_ce import add_nll, recording_ce

    if recording_ce():
        from copy import copy

        if mpu.get_context_parallel_world_size() != 1:
            raise ValueError("The DLRL slime CE recorder expects context parallel size one")
        ce_args = copy(args)
        ce_args.rollout_temperature = 1.0
        with torch.no_grad():
            _, raw = get_log_probs_and_entropy(
                logits.detach(),
                args=ce_args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
            )
            for token_logprobs, response_mask in zip(raw["log_probs"], batch["loss_masks"], strict=True):
                add_nll(-token_logprobs, response_mask)

    log_probs = log_probs_and_entropy["log_probs"]
    # Snapshot'''
    edit(base / "loss.py", lambda text: replace_once(text, old, new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("verl", "nemo", "slime"))
    parser.add_argument("root", type=Path)
    arguments = parser.parse_args()
    {"verl": install_verl, "nemo": install_nemo, "slime": install_slime}[arguments.framework](arguments.root)
