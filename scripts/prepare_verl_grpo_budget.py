"""Enable the step-boundary wall-clock stop in the pinned verl trainer."""

from pathlib import Path
import shutil
import sys


def prepare(source: Path, output: Path, formal: bool) -> None:
    shutil.copytree(source, output, symlinks=False, ignore=shutil.ignore_patterns("__pycache__"))
    utils = output / "verl" / "workers" / "rollout" / "utils.py"
    old = """            server.should_exit = True
            await server.serve()
            server_task = asyncio.create_task(server.main_loop())"""
    new = """            server_task = asyncio.create_task(server.serve(sockets=[sock]))
            for _ in range(300):
                if server.started:
                    break
                if server_task.done():
                    await server_task
                    raise OSError("HTTP server exited during startup")
                await asyncio.sleep(0.1)
            else:
                server_task.cancel()
                await asyncio.gather(server_task, return_exceptions=True)
                raise OSError("HTTP server did not finish startup within 30 seconds")"""
    contents = utils.read_text()
    if contents.count(old) != 1:
        raise ValueError("Unexpected pinned verl HTTP startup")
    utils.write_text(contents.replace(old, new))

    server = output / "verl" / "workers" / "rollout" / "vllm_rollout" / "vllm_async_server.py"
    contents = server.read_text()
    begin = "        app = build_app(args)"
    end = "        self.engine = engine_client"
    if contents.count(begin) != 1 or contents.count(end) != 1:
        raise ValueError("Unexpected pinned verl vLLM application")
    start = contents.index(begin)
    stop = contents.index(end, start)
    # These fixed single-turn rollouts call the Ray token API directly.
    contents = contents[:start] + """        from fastapi import FastAPI

        app = FastAPI()

        @app.get("/health")
        async def health():
            await engine_client.check_health()
            return {}

        print(f"DLRL rollout replica {self.replica_rank}: binding vLLM HTTP", flush=True)
""" + contents[stop:]
    for anchor, label in (
        ("        engine_client = AsyncLLM.from_vllm_config", "creating engine"),
        ("        await engine_client.reset_mm_cache()", "resetting cache"),
        ("        self._server_port, self._server_task = await run_unvicorn", "binding"),
    ):
        if contents.count(anchor) != 1:
            raise ValueError(f"Unexpected pinned verl vLLM stage: {label}")
        end_of_line = contents.index("\n", contents.index(anchor))
        contents = contents[:end_of_line] + (
            f'\n        print(f"DLRL rollout replica {{self.replica_rank}} finished {label}", flush=True)'
        ) + contents[end_of_line:]
    compile(contents, str(server), "exec")
    server.write_text(contents)
    flops_path = output / "verl" / "utils" / "flops_counter.py"
    contents = flops_path.read_text()
    original_estimator = '"qwen3_5_moe": _estimate_qwen2_moe_flops,'
    if contents.count(original_estimator) != 1:
        raise ValueError("Unexpected Qwen3.5 MoE FLOPs dispatch")
    estimator = """def _estimate_qwen3_5_moe_text_flops(config, tokens_sum, batch_seqlens, delta_time):
    # Text-only approximate model FLOPs. Ignore elementwise operations and
    # activation recomputation, as in the other actor estimators.
    text = config.get_text_config()
    hidden = text.hidden_size
    full_layers = text.layer_types.count("full_attention")
    linear_layers = text.layer_types.count("linear_attention")
    q = text.num_attention_heads * text.head_dim
    kv = text.num_key_value_heads * text.head_dim
    linear_k = text.linear_num_key_heads * text.linear_key_head_dim
    linear_v = text.linear_num_value_heads * text.linear_value_head_dim
    mlp = hidden * (
        text.num_experts + text.shared_expert_intermediate_size * 3 + 1
        + text.num_experts_per_tok * text.moe_intermediate_size * 3
    )
    matmul = hidden * text.vocab_size + (full_layers + linear_layers) * mlp
    matmul += full_layers * hidden * (3 * q + 2 * kv)
    matmul += linear_layers * (
        hidden * (2 * linear_k + 3 * linear_v + 2 * text.linear_num_value_heads)
        + (2 * linear_k + linear_v) * text.linear_conv_kernel_dim
    )
    # Gated delta state update and read. Count only the major contractions.
    delta_forward = 8 * text.linear_num_value_heads * text.linear_key_head_dim * text.linear_value_head_dim
    flops = tokens_sum * (6 * matmul + 3 * linear_layers * delta_forward)
    flops += 6 * full_layers * q * sum(length * length for length in batch_seqlens)
    return flops / delta_time / 1e12


"""
    anchor = "def _estimate_qwen2_moe_flops("
    if contents.count(anchor) != 1:
        raise ValueError("Unexpected verl MoE estimator layout")
    contents = contents.replace(anchor, estimator + anchor).replace(
        original_estimator, '"qwen3_5_moe": _estimate_qwen3_5_moe_text_flops,'
    )
    compile(contents, str(flops_path), "exec")
    flops_path.write_text(contents)
    if not formal:
        return
    trainer = output / "verl" / "trainer" / "ppo" / "ray_trainer.py"
    code = trainer.read_text()
    start = "        self.max_steps_duration = 0\n"
    boundary = "                # Check if the conditions for saving a checkpoint are met.\n"
    if code.count(start) != 1 or code.count(boundary) != 1:
        raise ValueError("Unexpected pinned verl training loop")
    code = code.replace(start, start + """        from time import monotonic

        budget_started = monotonic()
        budget_last_step = budget_started
        budget_durations = []
""")
    code = code.replace(boundary, """                now = monotonic()
                budget_durations.append(now - budget_last_step)
                budget_last_step = now
                recent = budget_durations[-3:]
                elapsed = now - budget_started
                if len(recent) == 3 and elapsed + sum(recent) / len(recent) >= 18000:
                    is_last_step = True
                    print(f"DLRL finished step {self.global_steps} in {elapsed:.1f} seconds", flush=True)

""" + boundary)
    compile(code, str(trainer), "exec")
    trainer.write_text(code)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "formal")
