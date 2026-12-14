"""Run a single DLRL reward-weighted policy update with DLTrain's Intern-S2 provider.

The reference and policy are equal at the sole optimizer step. The derivative
of the clipped GRPO objective there is the advantage-weighted token NLL used here.
The input fixture is a text-retokenized replay from legacy rollout dumps.
"""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
from time import perf_counter

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from safetensors import safe_open


FROZEN_PREFIXES = ("mtp.", "model.time_series.", "model.visual.")


def text_update_flops(config, lengths):
    """Estimate forward/backward model FLOPs for the active text policy."""
    kinds = config["layer_types"]
    full_layers = kinds.count("full_attention")
    gdn_layers = kinds.count("linear_attention")
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    query = head_dim * config["num_attention_heads"]
    key_value = head_dim * config["num_key_value_heads"]
    full_attention = hidden * (3 * query + 2 * key_value) * full_layers
    gdn_key = config["linear_key_head_dim"] * config["linear_num_key_heads"]
    gdn_heads = config["linear_num_value_heads"]
    gdn_value = config["linear_value_head_dim"] * gdn_heads
    gdn_projection = hidden * (2 * gdn_key + 3 * gdn_value + 2 * gdn_heads)
    gdn_convolution = config["linear_conv_kernel_dim"] * (2 * gdn_key + gdn_value)
    gdn_attention = (gdn_projection + gdn_convolution) * gdn_layers
    experts = hidden * (
        config["num_experts"] + 1
        + 3 * (config["num_experts_per_tok"] * config["moe_intermediate_size"]
               + config["shared_expert_intermediate_size"])
    ) * len(kinds)
    head = hidden * config["vocab_size"]
    tokens = sum(lengths)
    linear = 6 * (full_attention + gdn_attention + experts + head) * tokens
    attention = 6 * query * full_layers * sum(length * length for length in lengths)
    recurrence = 15 * config["linear_key_head_dim"] * gdn_value * gdn_layers * tokens
    return linear + attention + recurrence


def validate_gdn(reference, candidate, text_config, seq_length, device, *, compare=True):
    """Check the replacement against Megatron's dense GDN forward and backward."""
    generator = torch.Generator(device="cpu").manual_seed(427)
    heads = text_config["linear_num_value_heads"] // 2
    key_dim = text_config["linear_key_head_dim"]
    value_dim = text_config["linear_value_head_dim"]
    shape = (1, seq_length, heads)
    q, k = [torch.nn.functional.normalize(
        torch.randn((*shape, key_dim), generator=generator), dim=-1,
    ).to(device, torch.bfloat16) for _ in range(2)]
    v = torch.randn((*shape, value_dim), generator=generator).to(device, torch.bfloat16)
    g = -torch.nn.functional.softplus(torch.randn(shape, generator=generator) - 2).to(device)
    beta = torch.randn(shape, generator=generator).sigmoid().to(device, torch.bfloat16)
    gradient = torch.randn((*shape, value_dim), generator=generator).to(device, torch.bfloat16)

    def evaluate(kernel):
        inputs = tuple(t.detach().requires_grad_() for t in (q, k, v, g, beta))
        out, _ = kernel(*inputs[:3], g=inputs[3], beta=inputs[4])
        grads = torch.autograd.grad(out, inputs, gradient)
        return [out.detach(), *grads]

    actual = evaluate(candidate)
    if not compare:
        torch.npu.synchronize()
        return
    expected = evaluate(reference)
    errors = {}
    for name, a, b in zip(("output", "dq", "dk", "dv", "dg", "dbeta"), expected, actual, strict=True):
        a, b = a.float(), b.float()
        errors[name] = ((a - b).norm() / a.norm().clamp_min(1e-12)).item()
    print("DLTRAIN_GDN_PARITY", json.dumps(errors), flush=True)
    if any(not math.isfinite(error) or error > 0.01 for error in errors.values()):
        raise RuntimeError("GDN candidate exceeds 1% relative L2 error")


def configure_hybrid_decoder(provider, text_config, gdn_kernel=None):
    from megatron.bridge.models.qwen_vl import qwen35_vl_provider
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_transformer_block_with_experimental_attention_variant_spec,
    )
    from megatron.core.ssm import gated_delta_net

    kinds = text_config["layer_types"]
    if len(kinds) != provider.num_layers or set(kinds) != {"linear_attention", "full_attention"}:
        raise RuntimeError(f"Unsupported Intern-S2 attention layout: {kinds}")
    provider.linear_attention_freq = [int(kind == "linear_attention") for kind in kinds]

    # The public Intern-S2 check uses the generic decoder factory, which
    # constructs standard attention at every layer even with GDN configured.
    if not gated_delta_net.HAVE_FLA or gdn_kernel is not None:
        from megatron_adaptor.patches.megatron.gdn_packed_seq import (
            _npu_causal_conv1d,
            _npu_chunk_gated_delta_rule,
            _npu_l2norm,
        )

        gated_delta_net.causal_conv1d = _npu_causal_conv1d
        gated_delta_net.chunk_gated_delta_rule = gdn_kernel or _npu_chunk_gated_delta_rule
        gated_delta_net.l2norm = _npu_l2norm
        gated_delta_net.HAVE_FLA = True

    original_factory = qwen35_vl_provider.get_gpt_decoder_block_spec

    def hybrid_factory(config, *args, **kwargs):
        if config is not provider:
            return original_factory(config, *args, **kwargs)
        return get_transformer_block_with_experimental_attention_variant_spec(
            config, vp_stage=kwargs.get("vp_stage")
        )

    qwen35_vl_provider.get_gpt_decoder_block_spec = hybrid_factory
    return kinds


def policy_conversion_tasks(bridge, models, expected, kinds):
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet
    from megatron.core.utils import unwrap_model

    policy = unwrap_model(models[0]).language_model
    actual = [
        "linear_attention" if isinstance(layer.self_attention, GatedDeltaNet) else "full_attention"
        for layer in policy.decoder.layers
    ]
    if actual != kinds:
        raise RuntimeError(f"Intern-S2 attention layout differs from source: {actual}")

    tasks = bridge._model_bridge.build_conversion_tasks(bridge.hf_pretrained, models)
    selected, mapped, params = [], set(), set()
    for task in tasks:
        if task is None or not task.global_param_name.startswith("language_model."):
            continue
        keys = task.mapping.hf_param
        keys = {keys} if isinstance(keys, str) else set(keys.values())
        if task.param_weight is None or not keys <= expected:
            raise RuntimeError(f"Invalid Intern-S2 policy mapping: {task.param_name} to {sorted(keys)}")
        selected.append(task)
        mapped.update(keys)
        params.add(id(task.param_weight))
    missing_keys = expected - mapped
    missing_params = {name for name, param in policy.named_parameters() if id(param) not in params}
    if missing_keys or missing_params:
        raise RuntimeError(
            f"Unmapped Intern-S2 policy tensors. HF: {sorted(missing_keys)[:12]}. "
            f"DLTrain: {sorted(missing_params)[:12]}"
        )
    return selected


def export_checkpoint(bridge, models, initial, target, rank, expected, tasks):
    from megatron.bridge.models.conversion.model_bridge import HFWeightTuple

    frozen = {key for key in expected if key.startswith(FROZEN_PREFIXES)}
    policy = set(expected) - frozen
    source_dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}

    def complete():
        with ExitStack() as context:
            sources = {
                shard: context.enter_context(safe_open(initial / shard, framework="pt", device="cpu"))
                for shard in set(expected.values())
            } if rank == 0 else {}
            seen = set()
            for item in bridge.export_hf_weights(models, cpu=True, show_progress=False, conversion_tasks=tasks):
                if rank != 0:
                    continue
                name, weight = item.param_name, item.weight
                if name not in policy or name in seen:
                    raise RuntimeError(f"Unexpected or repeated DLTrain policy weight: {name}")
                source = sources[expected[name]].get_slice(name)
                if tuple(source.get_shape()) != tuple(weight.shape):
                    raise RuntimeError(f"DLTrain exported an incompatible shape: {name} {tuple(weight.shape)}")
                seen.add(name)
                yield item._replace(weight=weight.to(source_dtypes[source.get_dtype()]).contiguous())
            if rank == 0:
                missing = policy - seen
                if missing:
                    raise RuntimeError(f"DLTrain did not export {len(missing)} policy tensors: {sorted(missing)[:8]}")
                for name in sorted(frozen):
                    yield HFWeightTuple(name, sources[expected[name]].get_tensor(name), "")

    bridge.hf_pretrained.state.source.save_generator(complete(), target, strict=True)
    if rank != 0:
        return

    files = {}
    for key, shard in expected.items():
        files.setdefault(shard, set()).add(key)
    for shard, keys in files.items():
        with safe_open(target / shard, framework="pt", device="cpu") as saved, safe_open(
            initial / shard, framework="pt", device="cpu"
        ) as source:
            if set(saved.keys()) != keys:
                raise RuntimeError(f"Incomplete weight shard: {shard}")
            for key in keys:
                a, b = saved.get_slice(key), source.get_slice(key)
                if a.get_shape() != b.get_shape() or a.get_dtype() != b.get_dtype():
                    raise RuntimeError(f"Weight shape or dtype changed: {key}")
    for source in initial.iterdir():
        if source.is_file() and source.suffix in {".json", ".py", ".jinja", ".txt", ".model", ".tiktoken"}:
            shutil.copy2(source, target / source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dltrain", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--optimizer", choices=("adam", "muon"), default="adam")
    parser.add_argument("--measure-910b2", action="store_true",
                        help="record Actor update MFU and skip HF checkpoint export")
    gdn_options = parser.add_mutually_exclusive_group()
    gdn_options.add_argument("--blocked-gdn", action="store_true",
                             help="test dense blocked GDN after checking its forward and gradients")
    gdn_options.add_argument("--fla-gdn", action="store_true",
                             help="test FLA on Triton-Ascend after checking its forward and gradients")
    parser.add_argument("--fused-moe-permute", action="store_true")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--recompute-activations", action="store_true")
    parser.add_argument("--length-buckets", action="store_true",
                        help="sort fixed rollouts by length and pad each global microbatch separately")
    args = parser.parse_args()

    source, initial = args.dltrain.resolve(), args.model.resolve()
    os.environ.update(WORKDIR=str(source), MODEL_PATH=str(initial))
    sys.path.insert(0, str(source / "tools/validation"))
    from adamw_dist_update_probe import capture_update_points, verify_update_points

    raw = args.replay.read_bytes()
    fixture = json.loads(raw)
    samples = fixture["samples"]
    assert fixture["case"] == "pandas-dev__pandas-51605" and samples
    assert len({row["uid"] for row in samples}) == len(samples)
    assert len(samples) == 4 * len({row["group"] for row in samples})
    assert all(math.isfinite(row["advantage"]) for row in samples)
    assert any(row["advantage"] > 0 for row in samples) and any(row["advantage"] < 0 for row in samples)
    assert math.isfinite(args.lr) and args.lr > 0
    if args.micro_batch_size < 1:
        parser.error("--micro-batch-size must be positive")
    use_muon = args.optimizer == "muon"
    if use_muon and not args.measure_910b2:
        parser.error("Muon is supported only for the 910B2 replay benchmark")
    seq_length = fixture["seq_length"]
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(minutes=25))
    rank = dist.get_rank()
    assert dist.get_world_size() == 16, "Published DLTrain Intern-S2 topology requires 16 ranks"
    try:
        native = runpy.run_path(str(source / "tools/validation/check_interns2_provider.py"))
        provider, bridge = native["provider"], native["bridge"]
        text_config = json.loads((initial / "config.json").read_text())["text_config"]
        gdn_kernel = None
        if args.blocked_gdn or args.fla_gdn:
            from megatron.core.ssm.gated_delta_net import torch_chunk_gated_delta_rule
            if args.blocked_gdn:
                from native.qwen_gdn import chunk_gated_delta_rule

                def dense_gdn(*values, cu_seqlens=None, **kwargs):
                    if cu_seqlens is not None:
                        raise ValueError("This replay uses the dense GDN path")
                    return chunk_gated_delta_rule(*values, blocked_inverse=True, **kwargs)

                gdn_kernel = dense_gdn
            else:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule
                from fla.utils import IS_NPU

                if not IS_NPU:
                    raise RuntimeError("FLA has no active Ascend backend")

                def fla_gdn(q, k, v, *, g, beta, **kwargs):
                    out, state = chunk_gated_delta_rule(
                        q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(), **kwargs,
                    )
                    return out.to(q.dtype), state

                gdn_kernel = fla_gdn

            if rank == 0 or args.fla_gdn:
                validate_gdn(torch_chunk_gated_delta_rule, gdn_kernel, text_config,
                             seq_length, device, compare=rank == 0)
            dist.barrier()
        kinds = configure_hybrid_decoder(provider, text_config, gdn_kernel)
        provider.seq_length = provider.language_max_sequence_length = seq_length
        provider.calculate_per_token_loss = True
        provider.deallocate_pipeline_outputs = False
        if args.fused_moe_permute:
            provider.moe_permute_fusion = True
        if args.recompute_activations:
            provider.recompute_granularity = "full"
            provider.recompute_method = "uniform"
            provider.recompute_num_layers = 1
        for flag in ("bias_activation_fusion", "bias_dropout_fusion", "masked_softmax_fusion",
                     "cross_entropy_loss_fusion", "apply_rope_fusion"):
            setattr(provider, flag, False)
        provider.initialize_model_parallel(seed=42)

        from megatron.core import parallel_state as mpu
        from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
        from megatron.core.distributed.finalize_model_grads import finalize_model_grads
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
        from megatron.core.utils import get_model_config

        ddp = DistributedDataParallelConfig(grad_reduce_in_fp32=True, use_distributed_optimizer=not use_muon,
                                            overlap_grad_reduce=False, overlap_param_gather=False,
                                            check_for_nan_in_grad=True)
        models = provider.provide_distributed_model(ddp_config=ddp, wrap_with_ddp=True,
                                                    data_parallel_random_init=False)
        model, = models
        expected = json.loads((initial / "model.safetensors.index.json").read_text())["weight_map"]
        policy = {key for key in expected if not key.startswith(FROZEN_PREFIXES)}
        tasks = policy_conversion_tasks(bridge, models, policy, kinds)
        print(
            f"DLTRAIN_POLICY_MAPPING_OK rank={rank} policy_tensors={len(policy)} "
            f"linear_attention={kinds.count('linear_attention')} full_attention={kinds.count('full_attention')}",
            flush=True,
        )
        model.train()
        dp = mpu.get_data_parallel_world_size()
        if len(samples) % (dp * args.micro_batch_size):
            raise ValueError("Rollout count must divide into equal microbatches across data-parallel ranks")
        prompt = fixture["prompt_ids"]
        ordered = sorted(samples, key=lambda row: len(row["response_ids"])) if args.length_buckets else samples
        global_micro_batch = dp * args.micro_batch_size
        dp_rank = mpu.get_data_parallel_rank()
        microbatches = []
        padded_tokens = 0
        for start in range(0, len(ordered), global_micro_batch):
            group = ordered[start:start + global_micro_batch]
            rows = group[dp_rank::dp]
            padded_length = seq_length
            if args.length_buckets:
                longest = max(len(prompt) + len(row["response_ids"]) - 1 for row in group)
                tp = mpu.get_tensor_model_parallel_world_size()
                padded_length = tp * ((longest + tp - 1) // tp)
            padded_tokens += global_micro_batch * padded_length
            sequences = []
            for row in rows:
                sequence = prompt + row["response_ids"]
                assert len(sequence) - 1 <= padded_length <= seq_length
                sequences.append(sequence + [fixture["pad_token_id"]] * (padded_length + 1 - len(sequence)))
            tokens = torch.tensor([seq[:-1] for seq in sequences], dtype=torch.long, device=device)
            labels = torch.tensor([seq[1:] for seq in sequences], dtype=torch.long, device=device)
            mask = torch.zeros_like(labels, dtype=torch.float32)
            for i, row in enumerate(rows):
                target = mask[i, len(prompt) - 1:len(prompt) - 1 + len(row["response_ids"])]
                if "loss_mask" in row:
                    if len(row["loss_mask"]) != target.numel():
                        raise ValueError("Rollout loss mask must match the response length")
                    target.copy_(torch.as_tensor(row["loss_mask"], dtype=target.dtype, device=device))
                else:
                    target.fill_(1)
            advantage = torch.tensor([row["advantage"] for row in rows], dtype=torch.float32, device=device)
            microbatches.append((tokens, labels, mask, advantage[:, None]))

        opt_config = OptimizerConfig(optimizer=args.optimizer, lr=args.lr, min_lr=args.lr, weight_decay=0.01,
                                     decoupled_weight_decay=True, bf16=True, params_dtype=torch.bfloat16,
                                     use_distributed_optimizer=not use_muon, clip_grad=1.0,
                                     use_layer_wise_distributed_optimizer=use_muon,
                                     muon_split_qkv=False)
        optimizer = get_megatron_optimizer(opt_config, models, use_gloo_process_groups=False)
        config = get_model_config(model)
        config.grad_scale_func = optimizer.scale_loss
        config.finalize_model_grads_func = finalize_model_grads
        config.no_sync_func = model.no_sync

        def forward(data_iterator, module):
            inputs, targets, loss_mask, advantage = next(data_iterator)
            nll = module(input_ids=inputs, labels=targets, attention_mask=None, loss_mask=loss_mask, extra_block_kwargs={})

            def loss(output):
                total = (output.float() * loss_mask * advantage).sum()
                return total, loss_mask.sum().to(torch.int32), {"grpo_replay_loss": total.detach()}

            return nll, loss

        if args.measure_910b2:
            device_name = torch.npu.get_device_name(device)
            if "910B2" not in device_name:
                raise RuntimeError(f"Expected Ascend910B2, got {device_name}")
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter()
        model.zero_grad_buffer()
        optimizer.zero_grad()
        schedule = get_forward_backward_func()
        schedule(forward_step_func=forward,
                 data_iterator=iter(microbatches), model=models, num_microbatches=len(microbatches),
                 seq_length=seq_length, micro_batch_size=args.micro_batch_size, forward_only=False)
        if args.measure_910b2:
            torch.npu.synchronize()
            backward_seconds = perf_counter() - start
        if use_muon:
            from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

            muon_wrappers = [
                wrapper for wrapper in optimizer.chained_optimizers
                if isinstance(wrapper.optimizer, TensorParallelMuon)
            ]
            muon_params = [
                param for wrapper in muon_wrappers for group in wrapper.float16_groups for param in group
            ]
            assert muon_params, "No BF16 model parameters assigned to Muon"
            stride = max(len(muon_params) // 16, 1)
            muon_points = [
                param.detach().flatten()[::max(param.numel() // 4096, 1)][:4096]
                for param in muon_params[::stride][:16]
            ]
            muon_before = [point.float() for point in muon_points]
        else:
            named = dict(model.named_parameters())
            small = sorted(
                ((name, param) for name, param in named.items()
                 if param.requires_grad and "language_model" in name and 0 < param.numel() <= 8192),
                key=lambda item: ("decoder.final_layernorm" not in item[0], item[0]),
            )[:128]
            points, lrs = capture_update_points(named, optimizer, small)
        if args.measure_910b2:
            dist.barrier()
            torch.npu.synchronize()
            start = perf_counter()
        ok, norm, _ = optimizer.step()
        torch.npu.synchronize()
        if args.measure_910b2:
            timers = torch.tensor([backward_seconds, perf_counter() - start], device=device)
            dist.all_reduce(timers, op=dist.ReduceOp.MAX)
            forward_backward, optimizer_seconds = timers.cpu().tolist()
        assert ok and math.isfinite(float(norm)) and float(norm) > 0
        if use_muon:
            delta = torch.stack([
                (point.float() - old).abs().max() for point, old in zip(muon_points, muon_before)
            ]).max().item()
            assert math.isfinite(delta), "Non-finite Muon parameter update"
            audit = {"model_delta_max": delta, "sampled_muon_matrices": len(muon_points)}
        else:
            audit = verify_update_points(points, norm, opt_config.clip_grad, rank, lrs)
        changes = torch.tensor(float(audit["model_delta_max"] > 0), device=device)
        dist.all_reduce(changes)
        assert changes.item() > 0, "No BF16 parameter changes were detected"
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            evidence = {"dltrain_mode": "single first-step GRPO replay",
                        "dltrain_revision": (source / "source-commit.txt").read_text().strip(),
                        "step": 1, "gradient_norm": float(norm),
                        "ranks_with_bf16_changes": int(changes.item()), "sequence_length": seq_length,
                        "rollout_count": len(samples), "reward": [row["reward"] for row in samples],
                        "replay_sha256": hashlib.sha256(raw).hexdigest(), "rank0_update": audit}
            if args.measure_910b2:
                evidence["optimizer"] = {
                    "name": args.optimizer,
                    "lr": args.lr,
                    "layer_wise": use_muon,
                }
                if use_muon:
                    evidence["optimizer"].update(
                        tp_mode=opt_config.muon_tp_mode,
                        split_qkv=opt_config.muon_split_qkv,
                        newton_schulz_steps=opt_config.muon_num_ns_steps,
                    )
                lengths = [len(prompt) + len(row["response_ids"]) - 1 for row in samples]
                flops = text_update_flops(text_config, lengths)
                seconds = forward_backward + optimizer_seconds
                evidence["actor_performance"] = {
                    "device": device_name,
                    "devices": dist.get_world_size(),
                    "peak_tflops_per_device": 354.0,
                    "forward_backward_and_grad_reduction_s": forward_backward,
                    "optimizer_and_weight_sync_s": optimizer_seconds,
                    "actor_update_s": seconds,
                    "micro_batch_size": args.micro_batch_size,
                    "microbatches_per_rank": len(microbatches),
                    "blocked_gdn": args.blocked_gdn,
                    "fla_gdn": args.fla_gdn,
                    "fused_moe_permute": args.fused_moe_permute,
                    "recompute_activations": args.recompute_activations,
                    "length_buckets": args.length_buckets,
                    "valid_tokens": sum(lengths),
                    "padded_tokens": padded_tokens,
                    "estimated_model_flops": flops,
                    "actor_mfu": flops / (seconds * dist.get_world_size() * 354e12),
                }
            (args.out / "update.json").write_text(json.dumps(evidence, indent=2) + "\n")
            print("DLTRAIN_GRPO_REPLAY_UPDATE", json.dumps(evidence), flush=True)
        if args.measure_910b2:
            dist.barrier()
            return
        export_checkpoint(bridge, models, initial, args.out / "final", rank, expected, tasks)
        dist.barrier()
        if rank == 0:
            marker = args.out / ".final-ready.tmp"
            marker.write_text(hashlib.sha256(raw).hexdigest() + "\n")
            marker.replace(args.out / "final-ready")
            print("DLTRAIN_GRPO_REPLAY_EXPORT_OK", args.out / "final", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
