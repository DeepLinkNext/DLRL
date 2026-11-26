"""Offline DLRL DPO on Ascend via torchrun, TRL and FSDP2."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from hf import prompt_ids
from profiles import MODELS


def read_pairs(path, tokenizer, profile, max_length):
    records = []
    prompts = set()
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        row = json.loads(line)
        prompt = prompt_ids(tokenizer, row["prompt"], profile)
        completions = {}
        prompt_key = tuple(prompt)
        if prompt_key in prompts:
            raise ValueError(f"duplicate rendered prompt in preference row {i}")
        prompts.add(prompt_key)
        for key in ("chosen", "rejected"):
            messages = row[key]
            if len(messages) != 1 or messages[0]["role"] != "assistant":
                raise ValueError(f"{key} in preference row {i} must be one assistant turn")
            content = messages[0]["content"]
            if not content.strip():
                raise ValueError(f"empty {key} in preference row {i}")
            ids = tokenizer(content, add_special_tokens=False)["input_ids"]
            if not ids or ids[-1] != tokenizer.eos_token_id:
                ids.append(tokenizer.eos_token_id)
            completions[key + "_ids"] = ids
            if len(prompt) + len(ids) > max_length:
                raise ValueError(f"preference row {i} exceeds --max-length without truncation")
        if completions["chosen_ids"] == completions["rejected_ids"]:
            raise ValueError(f"identical completions in preference row {i}")
        records.append({"prompt_ids": prompt, **completions})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    for name in ("checkpoint", "pairs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("steps", "accumulation", "max-length", "save-every", "seed"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--device", choices=("npu", "cuda"), default="npu")
    parser.add_argument("--capture-training", action="store_true")
    args = parser.parse_args()

    import torch
    if args.device == "npu":
        import torch_npu
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import DPOConfig, DPOTrainer
    from hf import load_policy
    from launch import validate_checkpoint

    if importlib.metadata.version("trl").split("+")[0] != "0.29.0":
        raise RuntimeError("This DLRL offline recipe targets TRL 0.29.0")
    profile = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, trust_remote_code=profile.trust_code, local_files_only=True,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("DPO requires a tokenizer EOS")
    records = read_pairs(args.pairs, tokenizer, profile, args.max_length)
    work = args.out / "resume"
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    config = DPOConfig(
        output_dir=str(work), learning_rate=args.lr, lr_scheduler_type="constant",
        max_steps=args.steps, per_device_train_batch_size=1, gradient_accumulation_steps=args.accumulation,
        max_length=None, beta=0.05, loss_type=["sigmoid"], disable_dropout=True,
        precompute_ref_log_probs=True, precompute_ref_batch_size=1, padding_free=False,
        bf16=True, tf32=False, optim="adamw_torch", gradient_checkpointing=False,
        report_to="none", save_strategy="steps", save_steps=args.save_every, save_total_limit=1,
        seed=args.seed, data_seed=args.seed, logging_steps=1, dataloader_drop_last=True,
        fsdp="full_shard auto_wrap" if distributed else None,
        fsdp_config={
            "version": 2, "transformer_layer_cls_to_wrap": list(profile.layers),
            "activation_checkpointing": True, "reshard_after_forward": True,
        } if distributed else None,
    )
    global_batch = config.world_size * args.accumulation
    required_pairs = global_batch * args.steps if args.capture_training else global_batch
    if len(records) < required_pairs:
        raise ValueError(f"Need {required_pairs} preference pairs, found {len(records)}")
    policy = load_policy(args.checkpoint, profile, dtype=torch.bfloat16)
    reference = load_policy(args.checkpoint, profile, dtype=torch.bfloat16)
    policy.config.use_cache = False
    reference.config.use_cache = False
    from training_metrics import StepCapture

    class TokenizedDPOTrainer(DPOTrainer):
        capture = None

        def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
            # The DLRL prompt and generated continuation are separate token sequences.
            # TRL's default string concatenation can change their BPE boundary.
            return dataset

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not args.capture_training or not model.training:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
            chosen = inputs["input_ids"].shape[0] // 2
            if self.capture is None:
                self.capture = StepCapture(loss.device)
            for row, ids, mask in zip(outputs.logits[:chosen], inputs["input_ids"][:chosen],
                                      inputs["completion_mask"][:chosen], strict=True):
                self.capture.add(row[:-1], ids[1:], mask[1:])
            self.capture.add_loss(loss)
            return (loss, outputs) if return_outputs else loss

    trainer = TokenizedDPOTrainer(
        model=policy, ref_model=reference, args=config, processing_class=tokenizer,
        train_dataset=Dataset.from_list(records),
    )
    if args.capture_training:
        class RecordUpdate(TrainerCallback):
            def on_step_end(self, args_config, state, control, **kwargs):
                if trainer.accelerator.optimizer_step_was_skipped or trainer.capture is None:
                    raise RuntimeError(f"No completed DPO optimizer update at step {state.global_step}")
                trainer.capture.finish(args.out, state.global_step, "chosen_response")
                trainer.capture = None

        trainer.add_callback(RecordUpdate())
    resume = get_last_checkpoint(str(work)) if work.is_dir() else None
    trainer.train(resume_from_checkpoint=resume)
    if trainer.state.global_step != args.steps:
        raise RuntimeError(f"DPO stopped at step {trainer.state.global_step}, expected {args.steps}")
    plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
    if plugin is not None:
        plugin.set_state_dict_type("FULL_STATE_DICT")
    # The temporary path only needs to be shared for the duration of this save.
    # Every rank must enter the FSDP state-dict collective.
    stage = Path(os.environ["DLRL_DPO_EXPORT_DIR"])
    trainer.save_model(str(stage))
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(stage)
        validate_checkpoint(stage, profile)
        stage.rename(args.out / "final")
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
