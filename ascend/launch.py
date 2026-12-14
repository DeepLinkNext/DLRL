"""Build and run DLRL text-RL recipes on prepared Ascend and Hygon hosts."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from profiles import ALGORITHMS, HARDWARE, MODELS

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "train", "export"))
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    p.add_argument("--chip", choices=HARDWARE, required=True)
    p.add_argument("--verl-das", type=Path, help="prepared Hygon verl-das checkout for online BW1000 training")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", type=Path, help="directory with train.parquet, dev.parquet and optionally manifest.json")
    p.add_argument("--reward-function", type=Path, default=ROOT / "math_integer_reward.py",
                   help="veRL compute_score module for online training")
    p.add_argument("--pairs", type=Path, help="verified JSONL with prompt/chosen/rejected")
    p.add_argument("--devices", type=positive, default=8)
    p.add_argument("--nodes", type=positive, default=1)
    p.add_argument("--ray-address", help="existing Ray cluster address for multi-node launch")
    p.add_argument("--rollout-tp", type=positive)
    p.add_argument("--steps", type=positive, default=4)
    p.add_argument("--batch", type=positive, default=32, help="global prompts per online update; pairs for DPO")
    p.add_argument("--mini-batch", type=positive, default=32)
    p.add_argument("--response-tokens", type=positive)
    p.add_argument("--rollouts", type=positive, default=8, help="training responses per prompt")
    p.add_argument("--benchmark", action="store_true", help="omit validation during a training throughput benchmark")
    p.add_argument("--benchmark-no-save", action="store_true",
                   help="measure online update throughput without writing or exporting a checkpoint")
    p.add_argument("--dynamic-token-budget", type=positive)
    p.add_argument("--remove-padding", action="store_true", help="use packed actor and log-prob inputs")
    p.add_argument("--npu-packed-attention", action="store_true",
                   help="use fused causal TND attention for the packed Intern-S1-mini text actor on 910C")
    p.add_argument("--npu-vectorized-padding", action="store_true",
                   help="gather packed PPO responses without per-row slicing or CPU padding fallback")
    p.add_argument("--fused-logprobs", choices=("torch", "triton"),
                   help="compute PPO log probabilities and entropy without materializing full logits")
    p.add_argument("--max-num-seqs", type=positive)
    p.add_argument("--rollout-memory", type=float)
    p.add_argument("--dapo-inflight-batches", type=positive,
                   help="bound concurrent prompt batches for synchronous DAPO generation")
    p.add_argument("--save-every", type=positive, default=20)
    p.add_argument("--resume-from", type=Path, help="resume an online run from a saved DLRL global step")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=427)
    p.add_argument("--clip-ratio-high", type=float, default=0.28)
    p.add_argument("--rollout-top-p", type=float, default=0.95)
    p.add_argument("--fsdp-cpu-offload", action="store_true")
    p.add_argument("--actor-optimizer", choices=("lion",),
                   help="use Lion for the online FSDP2 actor")
    p.add_argument("--fsdp-forward-prefetch", action="store_true",
                   help="prefetch the next FSDP2 module's parameters during the actor forward")
    p.add_argument("--fsdp-retain-weights", action="store_true",
                   help="retain materialized FSDP2 weights between Ascend actor microbatches")
    p.add_argument("--fsdp-defer-grad-sync-bf16", action="store_true",
                   help="reduce BF16 actor gradients after the last microbatch on Ascend")
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--graph", action="store_true", help="enable rollout graphs after checking parity")
    p.add_argument("--rollout-text-only", action="store_true",
                   help="disable multimodal inputs for text-only vLLM workloads")
    p.add_argument("--rollout-attention-backend", help="override the vLLM attention backend")
    p.add_argument("--capture-training", action="store_true", help="record two Ascend optimizer steps")
    return p.parse_args()


def online_command(a):
    m, h = MODELS[a.model], HARDWARE[a.chip]
    tp = a.rollout_tp or m.tp
    length = a.response_tokens or m.response_tokens
    memory = h.rollout_memory if a.rollout_memory is None else a.rollout_memory
    offload = (h.offload or m.tp > 1) if a.offload is None else a.offload
    world = a.devices * a.nodes
    require(a.data is not None, "--data is required for online training")
    require(a.devices % tp == 0, "rollout TP must divide devices per node")
    require(a.rollouts >= 2, "online algorithms require at least two responses per prompt")
    require(a.batch % a.mini_batch == 0 and a.mini_batch * a.rollouts % world == 0,
            "mini-batch must divide global batch; its completions must divide the actor world size")
    require(0 < memory < 1, "rollout memory fraction must be in (0, 1)")
    require(a.dynamic_token_budget is None or a.dynamic_token_budget >= length + 2048,
            "dynamic token budget must fit a full sequence")
    require(a.nodes == 1 or a.ray_address, "multi-node training needs an existing Ray address")
    overrides = {
        "trainer.device": h.device, "trainer.use_v1": True, "trainer.v1.trainer_mode": "sync",
        "trainer.nnodes": a.nodes, "trainer.n_gpus_per_node": a.devices, "trainer.logger": ["console"],
        "trainer.project_name": "DLRL", "trainer.experiment_name": a.out.name,
        "trainer.total_training_steps": a.steps, "trainer.default_local_dir": str(a.out / "resume"),
        "trainer.resume_mode": "auto", "trainer.save_freq": min(a.save_every, a.steps),
        "trainer.max_actor_ckpt_to_keep": 1, "trainer.val_before_train": True, "trainer.test_freq": a.steps,
        "trainer.rollout_data_dir": str(a.out / "rollout"),
        "data.train_files": str(a.data / "train.parquet"), "data.val_files": str(a.data / "dev.parquet"),
        "data.seed": a.seed, "data.train_batch_size": a.batch, "data.max_prompt_length": 2048,
        "data.max_response_length": length, "data.filter_overlong_prompts": True, "data.truncation": "error",
        "data.trust_remote_code": m.trust_code, "++data.apply_chat_template_kwargs": m.template_kwargs,
        "algorithm.adv_estimator": ALGORITHMS[a.algorithm], "algorithm.use_kl_in_reward": False,
        "algorithm.rollout_correction.bypass_mode": False,
        "reward.custom_reward_function.path": str(a.reward_function.resolve()),
        "reward.custom_reward_function.name": "compute_score",
    }
    if a.benchmark:
        overrides.update({
            "trainer.val_before_train": False, "trainer.test_freq": -1, "trainer.logger": ["console", "file"],
        })
    if a.benchmark_no_save:
        overrides["trainer.save_freq"] = -1
        overrides["trainer.rollout_data_dir"] = None
    if a.resume_from:
        overrides.update({
            "trainer.resume_mode": "resume_path", "trainer.resume_from_path": str(a.resume_from),
            "trainer.val_before_train": False,
        })
    actor = "actor_rollout_ref.actor."
    model = "actor_rollout_ref.model."
    rollout = "actor_rollout_ref.rollout."
    ref = "actor_rollout_ref.ref."
    overrides.update({
        model + "path": str(a.checkpoint), model + "trust_remote_code": m.trust_code,
        model + "use_remove_padding": a.remove_padding,
        model + "enable_gradient_checkpointing": (
            m.family != "gemma" if a.gradient_checkpointing is None else a.gradient_checkpointing
        ),
        "++" + model + "override_config.attn_implementation": m.attention,
        actor + "strategy": "fsdp2", actor + "ppo_mini_batch_size": a.mini_batch,
        actor + "ppo_micro_batch_size_per_gpu": 1, actor + "optim.lr": a.lr,
        actor + "clip_ratio_low": 0.2, actor + "clip_ratio_high": a.clip_ratio_high,
        actor + "use_kl_loss": m.family == "gpt-oss",
        actor + "use_torch_compile": False, actor + "fsdp_config.use_torch_compile": False,
        actor + "fsdp_config.param_offload": offload, actor + "fsdp_config.optimizer_offload": offload,
        "++" + actor + "fsdp_config.wrap_policy.transformer_layer_cls_to_wrap": m.layers,
        actor + "checkpoint.save_contents": ["model", "optimizer", "extra"],
        rollout + "name": "vllm", rollout + "tensor_model_parallel_size": tp,
        rollout + "dtype": "bfloat16", rollout + "enforce_eager": not a.graph,
        rollout + "gpu_memory_utilization": memory, rollout + "n": a.rollouts,
        rollout + "temperature": 0.7, rollout + "top_p": a.rollout_top_p,
        rollout + "max_num_seqs": a.max_num_seqs or h.max_num_seqs,
        rollout + "max_num_batched_tokens": max(8192, length + 2048),
        rollout + "max_model_len": length + 2048,
        rollout + "enable_chunked_prefill": True, rollout + "enable_prefix_caching": True,
        rollout + "calculate_log_probs": True, rollout + "log_prob_micro_batch_size_per_gpu": 1,
        rollout + "logprobs_mode": "processed_logprobs",
        "++" + rollout + "engine_kwargs.vllm.generation_config": "vllm",
    })
    if a.chip == "BW1000":
        # The HCU vLLM build does not implement CUDA's CuMem sleep allocator.
        overrides["++" + rollout + "enable_sleep_mode"] = False
        overrides[rollout + "free_cache_engine"] = False
    if a.fused_logprobs:
        overrides[model + "use_fused_kernels"] = True
        overrides[model + "fused_kernel_options.impl_backend"] = a.fused_logprobs
    if a.npu_packed_attention:
        require(a.chip == "910C" and a.model == "intern-s1-mini" and a.remove_padding
                and a.rollout_text_only, "--npu-packed-attention needs packed Intern-S1-mini text training on 910C")
        overrides["++" + model + "override_config.attn_implementation"] = "dlrl_npu_tnd"
    if a.chip == "BW1000" and world == 1:
        overrides["ray_kwargs.ray_init.num_cpus"] = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
        overrides["reward.num_workers"] = 2
        overrides[rollout + "agent.num_workers"] = 2
    if a.fsdp_cpu_offload:
        overrides[actor + "fsdp_config.offload_policy"] = True
    if a.actor_optimizer == "lion":
        overrides[actor + "optim.optimizer"] = "Lion"
        overrides[actor + "optim.optimizer_impl"] = "lion_optimizer"
    if a.fsdp_forward_prefetch:
        overrides[actor + "fsdp_config.forward_prefetch"] = True
    if a.fsdp_defer_grad_sync_bf16:
        overrides[actor + "fsdp_config.use_no_sync_for_gradient_accumulation"] = True
        overrides["++" + actor + "fsdp_config.mixed_precision"] = {
            "param_dtype": "bf16", "reduce_dtype": "bf16", "buffer_dtype": "fp32",
        }
    if os.environ.get("DLRL_ASCEND_SHM_WEIGHTS") == "1":
        overrides[rollout + "checkpoint_engine.update_weights_bucket_megabytes"] = 4096
    if a.capture_training:
        overrides.update({
            "trainer.val_before_train": False, "trainer.test_freq": -1,
            "trainer.rollout_data_dir": None, actor + "ppo_epochs": 1,
            model + "use_fused_kernels": False,
            "++ray_kwargs.ray_init.runtime_env.env_vars.DLRL_ASCEND_METRICS": str(a.out),
        })
    if a.ray_address:
        overrides["++ray_kwargs.ray_init.address"] = a.ray_address
    queue_port = int(os.environ.get("DLRL_ASCEND_QUEUE_PORT", "0"))
    if queue_port:
        require(a.chip == "910C" and not a.ray_address and 1024 <= queue_port < 65535,
                "An isolated queue port requires local Ray on 910C and two valid consecutive ports")
        overrides.update({
            "++ray_kwargs.ray_init.address": "local",
            "++ray_kwargs.ray_init.include_dashboard": False,
            "++ray_kwargs.ray_init._temp_dir": f"/tmp/dlrl-ray-{queue_port}",
            "++ray_kwargs.ray_init.num_cpus": 24,
            "transfer_queue.backend.MooncakeStore.metadata_server": f"localhost:{queue_port}",
            "transfer_queue.backend.MooncakeStore.master_server_address": f"localhost:{queue_port + 1}",
        })
    if m.family in {"qwen", "intern", "gemma"} and "Qwen3ForCausalLM" not in m.architectures:
        overrides["++" + rollout + "engine_kwargs.vllm.limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if a.graph:
        overrides["++" + rollout + "engine_kwargs.vllm.compilation_config.cudagraph_mode"] = "PIECEWISE"
    if a.rollout_text_only:
        overrides["++" + rollout + "engine_kwargs.vllm.language_model_only"] = True
    if a.rollout_attention_backend:
        overrides["++" + rollout + "engine_kwargs.vllm.attention_backend"] = a.rollout_attention_backend
    if a.model == "intern-s1-mini":
        overrides["++" + model + "override_config.tie_word_embeddings"] = False
    if a.model == "intern-s1-mini" or (a.chip == "BW1000" and m.family in {"intern", "gpt-oss"}):
        overrides["++data.apply_chat_template_kwargs"] = {**m.template_kwargs, "return_dict": False}
    if m.family == "gpt-oss":
        overrides.update({
            actor + "kl_loss_coef": 0.001, actor + "kl_loss_type": "low_var_kl",
            ref + "strategy": "fsdp2", ref + "log_prob_micro_batch_size_per_gpu": 1,
            ref + "fsdp_config.param_offload": True, ref + "use_torch_compile": False,
            ref + "fsdp_config.use_torch_compile": False,
            "++" + ref + "fsdp_config.wrap_policy.transformer_layer_cls_to_wrap": m.layers,
        })
    if a.dynamic_token_budget:
        overrides.update({
            actor + "use_dynamic_bsz": True,
            actor + "ppo_max_token_len_per_gpu": a.dynamic_token_budget,
            rollout + "log_prob_use_dynamic_bsz": True,
            rollout + "log_prob_max_token_len_per_gpu": a.dynamic_token_budget,
        })
        if m.family == "gpt-oss":
            overrides[ref + "log_prob_use_dynamic_bsz"] = True
            overrides[ref + "log_prob_max_token_len_per_gpu"] = a.dynamic_token_budget
    if a.algorithm == "dapo":
        overrides.update({
            "algorithm.filter_groups.enable": True, "algorithm.filter_groups.metric": "acc",
            "algorithm.filter_groups.max_num_gen_batches": 10,
            "data.gen_batch_size": 1, "reward.reward_manager.name": "dapo",
            "++reward.reward_kwargs.max_resp_len": length,
            "++reward.reward_kwargs.overlong_buffer_cfg": {
                "enable": True, "len": min(384 if m.family == "gemma" else 4096, length // 2),
                "penalty_factor": 1.0, "log": True,
            },
            actor + "loss_agg_mode": "token-mean",
        })
        if a.dapo_inflight_batches is not None:
            overrides["algorithm.filter_groups.max_inflight_gen_batches"] = a.dapo_inflight_batches
    def encode(value):
        if isinstance(value, dict):
            return "{" + ",".join(f"{key}:{encode(val)}" for key, val in value.items()) + "}"
        return json.dumps(value, separators=(",", ":"))
    return [sys.executable, "-m", "verl.trainer.main_ppo",
            *(f"{key}={encode(value)}" for key, value in overrides.items())]


def dpo_command(a):
    require(a.pairs is not None, "--pairs is required for DPO")
    require(a.nodes == 1, "this DPO launcher accepts a single node")
    require(a.batch % a.devices == 0, "DPO global batch must divide evenly over devices")
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(a.devices),
        str(ROOT / "ascend/dpo.py"), "--device", HARDWARE[a.chip].device, "--model", a.model, "--checkpoint", str(a.checkpoint),
        "--pairs", str(a.pairs), "--out", str(a.out), "--steps", str(a.steps),
        "--accumulation", str(a.batch // a.devices), "--save-every", str(min(a.steps, a.save_every)),
        "--max-length", str((a.response_tokens or MODELS[a.model].response_tokens) + 2048),
        "--seed", str(a.seed), "--lr", str(a.lr),
        *(["--capture-training"] if a.capture_training else []),
        *(["--cpu-offload"] if a.devices > 1 and
          (a.chip == "910C" or (a.chip == "BW1000" and a.fsdp_cpu_offload)) else []),
    ]


def validate_checkpoint(checkpoint, model):
    config = json.loads((checkpoint / "config.json").read_text())
    require(set(model.architectures) & set(config.get("architectures", [])),
            f"unexpected checkpoint architecture for {model.hub_id}: {config.get('architectures')}")
    require(not config.get("quantization_config"), "use the corresponding unquantized BF16 training checkpoint")
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        require(shards and all((checkpoint / f).is_file() and (checkpoint / f).stat().st_size for f in shards),
                "checkpoint shards are missing or empty")
    else:
        weight = checkpoint / "model.safetensors"
        require(weight.is_file() and weight.stat().st_size, "checkpoint weights are missing or empty")
    return config


def validate_online_data(a):
    import pyarrow.parquet as pq

    if (a.data / "manifest.json").is_file():
        manifest = json.loads((a.data / "manifest.json").read_text())
        for name in ("train.parquet", "dev.parquet"):
            require(manifest["sha256"][name] == digest(a.data / name), f"{name} differs from the frozen split")
    train = pq.ParquetFile(a.data / "train.parquet")
    require(train.metadata.num_rows >= a.batch, "training split is smaller than a full batch")
    require(pq.ParquetFile(a.data / "dev.parquet").metadata.num_rows > 0, "empty development split")


def runtime_preflight(a):
    import torch

    device = HARDWARE[a.chip].device
    if device == "npu":
        import torch_npu  # Registers the NPU backend.

        accelerator = torch.npu
        print(f"torch_npu {torch_npu.__version__}", flush=True)
    else:
        require(torch.version.hip is not None, "BW1000 needs Hygon PyTorch with HIP support")
        accelerator = torch.cuda
        print(f"PyTorch HIP {torch.version.hip}", flush=True)
    require(accelerator.is_available() and accelerator.device_count() >= a.devices,
            f"need at least {a.devices} visible devices on the driver node")
    print(f"devices: {[accelerator.get_device_name(i) for i in range(a.devices)]}", flush=True)
    if a.algorithm == "dpo":
        return

    from vllm.platforms import current_platform

    require(importlib.util.find_spec("transfer_queue") is not None,
            "verl V1 requires Ascend TransferQueue; install it in the training environment")
    if device == "npu":
        from vllm.triton_utils import HAS_TRITON
        from vllm_ascend.utils import check_ascend_device_type, get_ascend_device_type

        require(importlib.metadata.version("verl").split("+")[0] == "0.9.1", "this recipe targets verl 0.9.1")
        require(current_platform.device_type == "npu", "vLLM did not select the Ascend plugin")
        check_ascend_device_type()
        require(HAS_TRITON, "vLLM-Ascend needs an active Triton-Ascend driver; check for a conflicting Triton wheel")
        expected = {"910B2": "A2", "910C": "A3"}[a.chip]
        require(get_ascend_device_type().name == expected,
                f"{a.chip} needs the {expected} vLLM-Ascend build")
    else:
        require(current_platform.is_rocm(), "BW1000 needs the vLLM-DAS ROCm platform")
        subprocess.run([sys.executable, "-c", "import verl; from hcu_verl import verl_adaptor; "
                        "assert verl.__version__ == '0.9.0'; print('verl-das', verl.__file__)"],
                       check=True)
    validate_online_data(a)


def configure_hygon(a):
    if a.chip != "BW1000" or a.algorithm == "dpo":
        return
    if a.model in {"glm47-flash", "gpt-oss-20b", "intern-s2-preview"}:
        os.environ.setdefault("VLLM_ROCM_USE_AITER", "0")
        os.environ.setdefault("VLLM_ROCM_USE_AITER_MOE", "0")
    require(a.verl_das is not None, "online BW1000 training requires --verl-das")
    das = a.verl_das.resolve()
    vendor_verl = das / "third_party/verl"
    patch = das / "hcu_verl/patch_init.py"
    init = vendor_verl / "verl/__init__.py"
    require(patch.is_file() and init.is_file() and patch.read_bytes() == init.read_bytes(),
            "prepare the verl-das checkout with its official hcu_verl/patch_init.py")
    paths = [str(das), str(vendor_verl), os.environ.get("PYTHONPATH", "")]
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, paths))


def export_online(a):
    require(a.algorithm != "dpo", "DPO exports its own final checkpoint")
    final = a.out / "final"
    if final.exists():
        validate_checkpoint(final, MODELS[a.model])
        return
    resume = a.out / "resume"
    latest = int((resume / "latest_checkpointed_iteration.txt").read_text().strip())
    require(latest == a.steps, f"checkpoint is at step {latest}, expected {a.steps}")
    actor = resume / f"global_step_{latest}" / "actor"
    model = MODELS[a.model]
    with tempfile.TemporaryDirectory(prefix=".export-", dir=a.out) as work:
        work = Path(work)
        if model.trust_code:
            from intern_export import clean_config_view

            actor = clean_config_view(actor, a.checkpoint, work / "actor")
        target = work / "final"
        command = [sys.executable, "-m", "verl.model_merger", "merge", "--backend", "fsdp",
                   "--local_dir", str(actor), "--target_dir", str(target)]
        if model.trust_code:
            command.append("--trust-remote-code")
        subprocess.run(command, check=True)
        if model.trust_code:
            from intern_export import copy_intern_code

            copy_intern_code(a.checkpoint, target)
        if a.chip == "BW1000" and model.family == "gemma":
            subprocess.run([sys.executable, str(ROOT / "scripts/restore_gemma_shared_kv.py"),
                            str(a.checkpoint), str(target)], check=True)
        validate_checkpoint(target, model)
        target.rename(final)


def main():
    a = parse_args()
    require(not a.actor_optimizer or a.algorithm != "dpo",
            "--actor-optimizer is for online training")
    require(not a.npu_packed_attention or a.algorithm != "dpo",
            "--npu-packed-attention is for online training")
    require(not a.npu_vectorized_padding or a.npu_packed_attention,
            "--npu-vectorized-padding requires packed NPU attention")
    require(not a.fsdp_forward_prefetch or a.algorithm != "dpo",
            "--fsdp-forward-prefetch is for online training")
    require(not a.fsdp_retain_weights or (a.npu_packed_attention and a.fsdp_cpu_offload),
            "--fsdp-retain-weights requires packed NPU attention and FSDP CPU offload")
    require(not a.fsdp_defer_grad_sync_bf16 or (a.npu_packed_attention and a.fsdp_cpu_offload),
            "--fsdp-defer-grad-sync-bf16 requires packed NPU attention and FSDP CPU offload")
    require(a.dapo_inflight_batches is None or a.algorithm == "dapo",
            "--dapo-inflight-batches requires the DAPO algorithm")
    require(a.resume_from is None or a.algorithm != "dpo",
            "--resume-from is for online checkpoints")
    require(not a.benchmark_no_save or (a.benchmark and a.algorithm != "dpo" and not a.capture_training
                                        and not a.resume_from and a.action != "export"),
            "--benchmark-no-save requires an online benchmark without resume or checkpoint capture")
    for name in ("checkpoint", "out", "data", "pairs", "resume_from"):
        path = getattr(a, name)
        if path is not None:
            setattr(a, name, path.resolve())
    require(a.lr > 0, "learning rate must be positive")
    require(a.clip_ratio_high > 0 and 0 < a.rollout_top_p <= 1,
            "clip bound must be positive and rollout top-p must be in (0, 1]")
    if a.capture_training:
        require(a.chip in {"910B2", "910C"} and a.steps == 2 and a.nodes == 1 and not a.ray_address,
                "two-step capture requires one Ascend node with a local Ray instance")
        require(a.algorithm == "dpo" or a.batch == a.mini_batch,
                "two-step capture requires one online mini-batch per rollout batch")
    command = dpo_command(a) if a.algorithm == "dpo" else online_command(a)
    if a.action == "plan":
        print(shlex.join(command))
        return
    validate_checkpoint(a.checkpoint, MODELS[a.model])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_USE_MODELSCOPE", "false")
    if HARDWARE[a.chip].device == "npu":
        os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "1500")
        os.environ.setdefault("RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1")
    configure_hygon(a)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = {
            "chip": a.chip, "model": a.model, "algorithm": a.algorithm, "steps": a.steps,
            "verl_das": str(a.verl_das.resolve()) if a.verl_das else None,
            "checkpoint_metadata_sha256": {
                name: digest(a.checkpoint / name)
                for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                             "tokenizer.json", "chat_template.jinja", "generation_config.json")
                if (a.checkpoint / name).is_file()
            },
            "inputs": {str(f): digest(f) for f in
                       ([a.pairs] if a.algorithm == "dpo" else [a.data / "train.parquet", a.data / "dev.parquet"])},
            "command": command[1:], "python": command[0],
        }
        if a.algorithm != "dpo" and a.reward_function.resolve() != ROOT / "math_integer_reward.py":
            reward_function = a.reward_function.resolve()
            signature["inputs"][str(reward_function)] = digest(reward_function)
        if a.fsdp_retain_weights:
            signature["fsdp_retain_weights"] = True
        if a.npu_vectorized_padding:
            signature["npu_vectorized_padding"] = True
        if a.resume_from:
            name = a.resume_from.name
            step = name.removeprefix("global_step_")
            require(name.startswith("global_step_") and step.isdecimal() and 0 < int(step) < a.steps,
                    "--resume-from needs a saved global step before the requested final step")
            original = json.loads((a.resume_from.parent.parent / "run-config.json").read_text())
            for key in ("chip", "model", "algorithm", "inputs", "checkpoint_metadata_sha256"):
                require(original[key] == signature[key], f"resume checkpoint differs in {key}")
            actor_checkpoint = a.resume_from / "actor"
            fsdp = json.loads((actor_checkpoint / "fsdp_config.json").read_text())
            world = a.devices * a.nodes
            require(fsdp["world_size"] == world and (a.resume_from / "data.pt").is_file(),
                    "resume checkpoint needs the original actor world size and dataloader state")
        metadata = a.out / "run-config.json"
        require(a.action != "export" or metadata.is_file(), "export needs the training run-config.json")
        if metadata.is_file():
            previous = json.loads(metadata.read_text())
            require(previous["command"] == signature["command"] and previous["inputs"] == signature["inputs"]
                    and previous["checkpoint_metadata_sha256"] == signature["checkpoint_metadata_sha256"]
                    and previous["chip"] == a.chip and previous.get("verl_das") == signature["verl_das"]
                    and previous.get("fsdp_retain_weights", False) == a.fsdp_retain_weights
                    and previous.get("npu_vectorized_padding", False) == a.npu_vectorized_padding,
                    "run configuration changed; use a new output directory")
        else:
            require(all(path.name == "run.lock" for path in a.out.iterdir()),
                    "output directory contains an existing run without DLRL metadata")
            tmp = metadata.with_suffix(".tmp")
            tmp.write_text(json.dumps(signature, indent=2) + "\n")
            tmp.replace(metadata)
        engine_done = a.out / "training.engine.done"
        if a.action == "train" and not ((a.out / "final").exists() or engine_done.is_file()):
            runtime_preflight(a)
            print(shlex.join(command), flush=True)
            with tempfile.TemporaryDirectory(prefix=".trainer-source-", dir=a.out) as stage:
                overlay = Path(stage) / "overlay"
                env = dict(os.environ)
                if a.benchmark and a.algorithm != "dpo":
                    env["VERL_FILE_LOGGER_PATH"] = str(a.out / "benchmark-metrics.jsonl")
                if a.algorithm != "dpo" and (a.capture_training or a.npu_packed_attention):
                    from instrument_verl import create_overlay

                    create_overlay(overlay, capture_training=a.capture_training,
                                   packed_attention=a.npu_packed_attention, retain_weights=a.fsdp_retain_weights,
                                   vectorized_padding=a.npu_vectorized_padding)
                if a.chip in {"910B2", "910C"} and MODELS[a.model].family == "gemma":
                    from instrument_verl import replace_once

                    package = Path(importlib.util.find_spec("transformers").origin).parent
                    staged = overlay / "transformers"
                    shutil.copytree(package, staged, ignore=shutil.ignore_patterns("__pycache__"))
                    model_file = staged / "models/gemma4/modeling_gemma4.py"
                    source = replace_once(model_file.read_text(), "from collections.abc import Callable",
                                          "from collections import UserDict\nfrom collections.abc import Callable")
                    model_file.write_text(replace_once(source, "        shared_kv_states = {}",
                                                       "        shared_kv_states = UserDict()"))
                if overlay.is_dir() or a.actor_optimizer:
                    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                        str(overlay) if overlay.is_dir() else None,
                        str(ROOT / "ascend"), env.get("PYTHONPATH"),
                    )))
                if a.algorithm == "dpo":
                    env["DLRL_DPO_EXPORT_DIR"] = stage + "/weights"
                subprocess.run(command, check=True, env=env)
            if a.algorithm != "dpo":
                engine_done.touch()
        if a.algorithm != "dpo":
            if a.benchmark_no_save:
                (a.out / "benchmark.done").touch()
                return
            export_online(a)
        validate_checkpoint(a.out / "final", MODELS[a.model])
        (a.out / "training.done").touch()


if __name__ == "__main__":
    main()
