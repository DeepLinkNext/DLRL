"""Offline DLRL DPO on Ascend via torchrun, TRL and FSDP2."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from time import perf_counter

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
    parser.add_argument("--cpu-offload", action="store_true")
    args = parser.parse_args()

    import torch
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if args.cpu_offload and not distributed:
        parser.error("--cpu-offload requires distributed training")
    if args.device == "npu":
        import torch_npu

    if args.cpu_offload:
        getattr(torch, args.device).set_device(int(os.environ["LOCAL_RANK"]))
        accelerator_backend = "npu:hccl" if args.device == "npu" else "cuda:nccl"
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend=f"cpu:gloo,{accelerator_backend}")
    efficient_loading = args.device == "cuda" and args.cpu_offload
    final_only = efficient_loading and args.steps == 2
    if efficient_loading:
        os.environ["ACCELERATE_USE_FSDP"] = "true"
        os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "true"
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
    fsdp = "full_shard auto_wrap offload" if args.cpu_offload else "full_shard auto_wrap"
    precompute_ref = not args.cpu_offload or args.model in {"glm47-flash", "intern-s2-preview"}
    if args.cpu_offload:
        from accelerate.utils.fsdp_utils import fsdp2_prepare_model
        from trl.trainer import dpo_trainer

        def prepare_reference(model, accelerator):
            if os.environ.get("DLRL_ASCEND_PAGEABLE_OFFLOAD") == "1":
                from torch.distributed.fsdp import CPUOffloadPolicy

                accelerator.state.fsdp_plugin.cpu_offload = CPUOffloadPolicy(pin_memory=False)
            model.requires_grad_(False)
            return fsdp2_prepare_model(accelerator, model).eval()

        dpo_trainer.prepare_fsdp = prepare_reference
    if distributed and precompute_ref:
        from trl.trainer import dpo_trainer

        # Scope cached log-probs to this run. TRL's default hash calls NumPy
        # on DTensor parameters, and the launcher pins checkpoint metadata on resume.
        reference_cache_key = hashlib.sha256(os.fsencode(args.out.resolve())).hexdigest()
        dpo_trainer.hash_module = lambda _: reference_cache_key

    config = DPOConfig(
        output_dir=str(work), learning_rate=args.lr, lr_scheduler_type="constant",
        max_steps=args.steps, per_device_train_batch_size=1, gradient_accumulation_steps=args.accumulation,
        max_length=None, beta=0.05, loss_type=["sigmoid"], disable_dropout=True,
        precompute_ref_log_probs=precompute_ref, precompute_ref_batch_size=1, padding_free=False,
        bf16=True, tf32=False, optim="adamw_torch", gradient_checkpointing=False,
        report_to="none", save_strategy="no" if final_only else "steps",
        save_steps=args.save_every, save_total_limit=1,
        seed=args.seed, data_seed=args.seed, logging_steps=1, dataloader_drop_last=True,
        fsdp=fsdp if distributed else None,
        fsdp_config={
            "version": 2, "transformer_layer_cls_to_wrap": list(profile.layers),
            "activation_checkpointing": True, "reshard_after_forward": True,
            **({"cpu_ram_efficient_loading": True, "state_dict_type": "SHARDED_STATE_DICT"}
               if efficient_loading else {}),
        } if distributed else None,
    )
    global_batch = config.world_size * args.accumulation
    required_pairs = global_batch * args.steps if args.capture_training else global_batch
    if len(records) < required_pairs:
        raise ValueError(f"Need {required_pairs} preference pairs, found {len(records)}")
    attention = "eager" if args.model == "intern-s2-preview" else profile.attention
    empty = efficient_loading and torch.distributed.get_rank() != 0
    policy = load_policy(args.checkpoint, profile, attention=attention, dtype=torch.bfloat16, empty=empty)
    reference = load_policy(args.checkpoint, profile, attention=attention, dtype=torch.bfloat16, empty=empty)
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
            if args.device == "npu":
                self.sequence_lengths.append(inputs["attention_mask"].sum(dim=-1))
            return (loss, outputs) if return_outputs else loss

    trainer = TokenizedDPOTrainer(
        model=policy, ref_model=reference, args=config, processing_class=tokenizer,
        train_dataset=Dataset.from_list(records),
    )
    if efficient_loading and precompute_ref:
        required = {"ref_chosen_logps", "ref_rejected_logps"}
        if not required.issubset(trainer.train_dataset.column_names):
            raise RuntimeError("DPO reference scores were not precomputed")
        trainer.ref_model = None
        del reference
        gc.collect()
    if args.capture_training:
        if args.device == "npu":
            from verl.utils.flops_counter import ESTIMATE_FUNC, FlopsCounter

            flop_config = policy.config
            if flop_config.model_type not in ESTIMATE_FUNC:
                flop_config = flop_config.get_text_config()

        class RecordUpdate(TrainerCallback):
            def on_step_begin(self, args_config, state, control, **kwargs):
                trainer.sequence_lengths = []
                if args.device == "npu":
                    torch.npu.synchronize()
                    self.started = perf_counter()

            def step_metrics(self):
                if args.device != "npu":
                    return {}
                torch.npu.synchronize()
                elapsed = torch.tensor([perf_counter() - self.started], device=trainer.accelerator.device)
                seconds = float(trainer.accelerator.gather(elapsed).max())
                lengths = trainer.accelerator.gather(torch.cat(trainer.sequence_lengths)).tolist()
                source = ("verl FlopsCounter; policy FLOPs over optimizer step including frozen reference forward"
                          if not precompute_ref else
                          "verl FlopsCounter; DPO optimizer step, excluding reference precompute")
                metrics = {"step_seconds": seconds, "training_tokens": sum(lengths), "mfu_source": source}
                if flop_config.model_type not in ESTIMATE_FUNC:
                    return {**metrics, "actor_mfu": None,
                            "mfu_unavailable_reason": f"Unsupported FLOP estimator: {flop_config.model_type}"}
                achieved, peak = FlopsCounter(flop_config).estimate_flops(lengths, seconds)
                if not math.isfinite(peak) or peak <= 0:
                    return {**metrics, "actor_mfu": None, "mfu_unavailable_reason": "Device peak FLOPs unavailable"}
                return {**metrics, "actor_mfu": achieved / peak / trainer.accelerator.num_processes,
                        "peak_tflops_per_device": peak}

            def on_step_end(self, args_config, state, control, **kwargs):
                if trainer.accelerator.optimizer_step_was_skipped or trainer.capture is None:
                    raise RuntimeError(f"No completed DPO optimizer update at step {state.global_step}")
                trainer.capture.finish(
                    args.out, state.global_step, "chosen_response", loss_metadata=self.step_metrics(),
                )
                trainer.capture = None

        trainer.add_callback(RecordUpdate())
    if args.model == "intern-s1-mini" and policy._tied_weights_keys == ["lm_head.weight"]:
        policy.get_parameter("model.language_model.embed_tokens.weight")
        policy._tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    resume = get_last_checkpoint(str(work)) if work.is_dir() else None
    if os.environ.get("DLRL_ASCEND_NO_BACKWARD_PREFETCH") == "1":
        from unittest.mock import patch
        from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

        # Retain the current layer's all-gather. Avoid overlapping it with the next layer.
        with (
            patch.object(FSDPParamGroup, "_backward_prefetch", lambda self: None),
            torch.autograd.graph.save_on_cpu(pin_memory=False, device_type="npu"),
        ):
            trainer.train(resume_from_checkpoint=resume)
    else:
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
