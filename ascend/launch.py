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
import subprocess
import sys
import tempfile

from profiles import ALGORITHMS, HARDWARE, MODELS

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
    p.add_argument("--pairs", type=Path, help="verified JSONL with prompt/chosen/rejected")
    p.add_argument("--devices", type=positive, default=8)
    p.add_argument("--nodes", type=positive, default=1)
    p.add_argument("--ray-address", help="existing Ray cluster address for multi-node launch")
    p.add_argument("--rollout-tp", type=positive)
    p.add_argument("--steps", type=positive, default=4)
    p.add_argument("--batch", type=positive, default=32, help="global prompts per online update; pairs for DPO")
    p.add_argument("--mini-batch", type=positive, default=32)
    p.add_argument("--response-tokens", type=positive)
    p.add_argument("--dynamic-token-budget", type=positive)
    p.add_argument("--max-num-seqs", type=positive)
    p.add_argument("--rollout-memory", type=float)
    p.add_argument("--save-every", type=positive, default=20)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=427)
    p.add_argument("--offload", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--graph", action="store_true", help="enable rollout graphs after checking parity")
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
    require(a.batch % a.mini_batch == 0 and a.mini_batch * 8 % world == 0,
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
        "reward.custom_reward_function.path": str(ROOT / "math_integer_reward.py"),
        "reward.custom_reward_function.name": "compute_score",
    }
    actor = "actor_rollout_ref.actor."
    model = "actor_rollout_ref.model."
    rollout = "actor_rollout_ref.rollout."
    ref = "actor_rollout_ref.ref."
    overrides.update({
        model + "path": str(a.checkpoint), model + "trust_remote_code": m.trust_code,
        model + "use_remove_padding": False, model + "enable_gradient_checkpointing": True,
        "++" + model + "override_config.attn_implementation": m.attention,
        actor + "strategy": "fsdp2", actor + "ppo_mini_batch_size": a.mini_batch,
        actor + "ppo_micro_batch_size_per_gpu": 1, actor + "optim.lr": a.lr,
        actor + "clip_ratio_low": 0.2, actor + "clip_ratio_high": 0.28,
        actor + "use_kl_loss": m.family == "gpt-oss",
        actor + "use_torch_compile": False, actor + "fsdp_config.use_torch_compile": False,
        actor + "fsdp_config.param_offload": offload, actor + "fsdp_config.optimizer_offload": offload,
        "++" + actor + "fsdp_config.wrap_policy.transformer_layer_cls_to_wrap": m.layers,
        actor + "checkpoint.save_contents": ["model", "optimizer", "extra"],
        rollout + "name": "vllm", rollout + "tensor_model_parallel_size": tp,
        rollout + "dtype": "bfloat16", rollout + "enforce_eager": not a.graph,
        rollout + "gpu_memory_utilization": memory, rollout + "n": 8,
        rollout + "temperature": 0.7, rollout + "top_p": 0.95,
        rollout + "max_num_seqs": a.max_num_seqs or h.max_num_seqs,
        rollout + "max_num_batched_tokens": max(8192, length + 2048),
        rollout + "max_model_len": length + 2048,
        rollout + "enable_chunked_prefill": True, rollout + "enable_prefix_caching": True,
        rollout + "calculate_log_probs": True, rollout + "log_prob_micro_batch_size_per_gpu": 1,
        rollout + "logprobs_mode": "processed_logprobs",
        "++" + rollout + "engine_kwargs.vllm.generation_config": "vllm",
    })
    if a.capture_training:
        overrides.update({
            "trainer.val_before_train": False, "trainer.test_freq": -1,
            "trainer.rollout_data_dir": None, actor + "ppo_epochs": 1,
            model + "use_fused_kernels": False,
            "++ray_kwargs.ray_init.runtime_env.env_vars.DLRL_ASCEND_METRICS": str(a.out),
        })
    if a.ray_address:
        overrides["++ray_kwargs.ray_init.address"] = a.ray_address
    if m.family in {"qwen", "intern", "gemma"} and a.model != "qwen3-4b":
        overrides["++" + rollout + "engine_kwargs.vllm.limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if a.graph:
        overrides["++" + rollout + "engine_kwargs.vllm.compilation_config.cudagraph_mode"] = "PIECEWISE"
    if a.model == "intern-s1-mini":
        overrides["++" + model + "override_config.tie_word_embeddings"] = False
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
            from shutil import copy2

            for path in a.checkpoint.glob("*.py"):
                copy2(path, target)
        validate_checkpoint(target, model)
        target.rename(final)


def main():
    a = parse_args()
    for name in ("checkpoint", "out", "data", "pairs"):
        path = getattr(a, name)
        if path is not None:
            setattr(a, name, path.resolve())
    require(a.lr > 0, "learning rate must be positive")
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
        metadata = a.out / "run-config.json"
        require(a.action != "export" or metadata.is_file(), "export needs the training run-config.json")
        if metadata.is_file():
            previous = json.loads(metadata.read_text())
            require(previous["command"] == signature["command"] and previous["inputs"] == signature["inputs"]
                    and previous["checkpoint_metadata_sha256"] == signature["checkpoint_metadata_sha256"]
                    and previous["chip"] == a.chip and previous.get("verl_das") == signature["verl_das"], "run configuration changed; use a new output directory")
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
            if a.algorithm == "dpo":
                with tempfile.TemporaryDirectory(prefix=".dpo-export-", dir=a.out) as stage:
                    subprocess.run(command, check=True, env={**os.environ, "DLRL_DPO_EXPORT_DIR": stage + "/weights"})
            else:
                if a.capture_training:
                    from instrument_verl import create_overlay

                    with tempfile.TemporaryDirectory(prefix=".verl-source-", dir=a.out) as stage:
                        overlay = Path(stage) / "overlay"
                        create_overlay(overlay)
                        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
                            str(overlay), str(ROOT / "ascend"), os.environ.get("PYTHONPATH"),
                        )))}
                        subprocess.run(command, check=True, env=env)
                else:
                    subprocess.run(command, check=True)
                engine_done.touch()
        if a.algorithm != "dpo":
            export_online(a)
        validate_checkpoint(a.out / "final", MODELS[a.model])
        (a.out / "training.done").touch()


if __name__ == "__main__":
    main()
