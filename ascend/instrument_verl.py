"""Prepare a run-local overlay for the exact pinned verl V1 actor path."""

from importlib.util import find_spec
from pathlib import Path
import os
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

    def worker_source(source):
        source = replace_once(
            source,
            "            self.flops_counter = FlopsCounter(self.model_config.hf_config)",
            "            from verl.utils.flops_counter import ESTIMATE_FUNC\n"
            "            flop_config = self.model_config.hf_config\n"
            "            if flop_config.model_type not in ESTIMATE_FUNC:\n"
            "                flop_config = flop_config.get_text_config()\n"
            "            self.flops_counter = FlopsCounter(flop_config)",
        )
        return replace_once(
            source,
            "        output = self.actor.train_mini_batch(data=data)",
            '        from training_metrics import update_verl\n\n'
            '        output = update_verl(self.actor, data, tu.get(data, key="dlrl_step"), '
            'os.environ["DLRL_ASCEND_METRICS"])',
        )

    edit(trainer, trainer_source)
    edit(worker, worker_source)
    edit(engine, lambda source: replace_once(
        source,
        "            model_output = self.prepare_model_outputs(\n                output=raw_output,",
        "            if not forward_only:\n"
        "                from training_metrics import record_verl_logits\n\n"
        "                record_verl_logits(raw_output.logits, micro_batch)\n\n"
        "            model_output = self.prepare_model_outputs(\n                output=raw_output,",
    ))


def instrument_runtime(root):
    engine = root / "workers/engine/fsdp/transformer_impl.py"
    if os.environ.get("DLRL_ASCEND_PAGEABLE_OFFLOAD") == "1":
        edit(engine, lambda source: replace_once(
            source,
            "offload_policy = CPUOffloadPolicy(pin_memory=True)",
            "offload_policy = CPUOffloadPolicy(pin_memory=False)",
        ))
        edit(root / "utils/fsdp_utils.py", lambda source: replace_once(
            source,
            'state[key] = value.to("cpu", non_blocking=True)',
            'state[key] = value.to("cpu", non_blocking=False)',
        ))
    if os.environ.get("DLRL_ASCEND_SHM_WEIGHTS") == "1":
        # Both the weight sender and receiver cleanup consult this capability.
        edit(root / "utils/device.py", lambda source: replace_once(
            source, "    return get_platform().is_ipc_supported()", "    return False",
        ))


def instrument_packed_attention(root):
    engine = root / "workers/engine/fsdp/transformer_impl.py"

    def source_with_packed_attention(source):
        source = replace_once(
            source,
            "from verl.utils.torch_functional import logprobs_from_logits",
            "from verl.utils.torch_functional import logprobs_from_logits\n"
            "from npu_packed_attention import register\n\n"
            "register()",
        )
        return replace_once(
            source,
            "            if packed_cu_seqlens is not None and pass_packed_cu_seqlens:",
            "            if multi_modal_inputs or self.use_ulysses_sp or output_args[\"pad_size\"]:\n"
            '                raise ValueError("DLRL TND attention expects text-only packing without SP or static padding")\n'
            '            model_inputs["dlrl_packed_ends"] = tuple(packed_cu_seqlens[1:].cpu().tolist())\n'
            "            if packed_cu_seqlens is not None and pass_packed_cu_seqlens:",
        )

    edit(engine, source_with_packed_attention)


def instrument_retained_weights(root):
    engine = root / "workers/engine/fsdp/transformer_impl.py"
    edit(engine, lambda source: replace_once(
        source,
        '            with ctx, sync_ctx, torch.profiler.record_function(f"micro_batch{micro_batch_idx}"):',
        "            from fsdp_accumulation import retain_fsdp_weights\n\n"
        "            weight_ctx = nullcontext() if forward_only else retain_fsdp_weights(\n"
        "                self.module, last_microbatch=micro_batch_idx == len(micro_batches) - 1\n"
        "            )\n"
        '            with ctx, weight_ctx, sync_ctx, torch.profiler.record_function(f"micro_batch{micro_batch_idx}"):',
    ))


def instrument_vectorized_padding(root):
    edit(root / "workers/utils/padding.py", lambda source: replace_once(
        source,
        "    response_list = []\n    # Skip padding dimensions after sequence dimensions, if any.",
        '    if values.device.type == "npu":\n'
        "        from npu_ppo_padding import gather_rows\n\n"
        "        starts = sequence_offsets - response_lens - 1\n"
        "        return gather_rows(values, starts, response_lens, max_response_len)\n\n"
        "    response_list = []\n    # Skip padding dimensions after sequence dimensions, if any.",
    ))
    edit(root / "workers/utils/losses.py", lambda source: replace_once(
        source,
        "    data = data.select(*fields).to_padded_tensor()",
        '    if log_prob.device.type == "npu":\n'
        "        from npu_ppo_padding import padded_loss_fields\n\n"
        "        data = padded_loss_fields(data, fields, log_prob.shape[1])\n"
        "    else:\n"
        "        data = data.select(*fields).to_padded_tensor()",
    ))


def create_overlay(destination, *, capture_training=True, packed_attention=False,
                   retain_weights=False, vectorized_padding=False):
    spec = find_spec("verl")
    if not spec or not spec.origin:
        raise RuntimeError("Install verl 0.9.1 in the Ascend environment")
    destination.mkdir()
    target = destination / "verl"
    shutil.copytree(Path(spec.origin).parent, target, ignore=shutil.ignore_patterns("__pycache__"))
    if capture_training:
        instrument(target)
    if packed_attention:
        instrument_packed_attention(target)
    if retain_weights:
        instrument_retained_weights(target)
    if vectorized_padding:
        instrument_vectorized_padding(target)
    instrument_runtime(target)
