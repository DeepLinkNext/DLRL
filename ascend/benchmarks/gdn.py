"""Compare PyTorch and Triton-Ascend Qwen3.5 GDN math on one NPU."""

import argparse
from functools import partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch_npu
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule


def inputs(batch, length, heads, key_dim, value_dim):
    generator = torch.Generator().manual_seed(427)
    kshape = (batch, length, heads, key_dim)
    state_shape = (batch, length, heads)
    return tuple(x.npu() for x in (
        torch.randn(kshape, generator=generator).bfloat16(),
        torch.randn(kshape, generator=generator).bfloat16(),
        torch.randn((batch, length, heads, value_dim), generator=generator).bfloat16(),
        -torch.rand(state_shape, generator=generator) * 0.2,
        torch.rand(state_shape, generator=generator).bfloat16(),
    ))


def measure(kernel, values, grad, repetitions):
    t_forward, t_backward = [], []
    for index in range(repetitions + 1):
        q, k, v, g, beta = tuple(x.detach().requires_grad_(True) for x in values)
        torch.npu.synchronize()
        start = perf_counter()
        output, _ = kernel(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        torch.npu.synchronize()
        middle = perf_counter()
        grads = torch.autograd.grad(output, (q, k, v, g, beta), grad)
        torch.npu.synchronize()
        if index:
            t_forward.append(middle - start)
            t_backward.append(perf_counter() - middle)
    times = {"forward_ms": 1000 * median(t_forward), "backward_ms": 1000 * median(t_backward),
             "total_ms": 1000 * median([f + b for f, b in zip(t_forward, t_backward, strict=True)])}
    return times, (output.detach(), *grads)


def errors(reference, candidate):
    rel_l2 = {}
    for name, ref, actual in zip(("output", "q", "k", "v", "g", "beta"), reference, candidate, strict=True):
        ref, actual = ref.float().cpu(), actual.float().cpu()
        if not torch.isfinite(ref).all():
            raise ValueError(f"Nonfinite PyTorch GDN {name}")
        if not torch.isfinite(actual).all():
            raise ValueError(f"Nonfinite candidate GDN {name}")
        rel_l2[name] = float((ref - actual).norm() / ref.norm().clamp_min(1e-12))
    return rel_l2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 2048, 4096])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--backend", choices=("triton_ascend", "triangular_solve", "blocked_inverse"),
                        default="triton_ascend")
    args = parser.parse_args()
    if min(args.batch, args.repetitions, *args.lengths) < 1:
        parser.error("Batch, repetitions and lengths must be positive")
    if not torch.npu.is_available():
        raise RuntimeError("Expected an Ascend NPU")
    if args.backend == "triton_ascend":
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.utils import IS_NPU

        if not IS_NPU:
            raise RuntimeError("Expected the FLA Triton-Ascend backend")
    else:
        from native.qwen_gdn import chunk_gated_delta_rule

        chunk_gated_delta_rule = partial(chunk_gated_delta_rule, blocked_inverse=args.backend == "blocked_inverse")
    config = json.loads(args.config.read_text())["text_config"]
    heads, key_dim, value_dim = (config[k] for k in
                                ("linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    print(json.dumps({"device": torch.npu.get_device_name(), "value_heads": heads,
                      "key_head_dim": key_dim, "value_head_dim": value_dim}), flush=True)
    for length in args.lengths:
        values = inputs(args.batch, length, heads, key_dim, value_dim)
        grad = torch.randn(values[2].shape, generator=torch.Generator().manual_seed(428)).bfloat16().npu()
        baseline, reference = measure(torch_chunk_gated_delta_rule, values, grad, args.repetitions)
        timings, candidate = measure(chunk_gated_delta_rule, values, grad, args.repetitions)
        print(json.dumps({"length": length, "pytorch_ms": baseline["total_ms"],
                          "backend": args.backend, "candidate_ms": timings["total_ms"]}), flush=True)
        print(json.dumps({"batch": args.batch, "length": length, "pytorch": baseline,
                          args.backend: timings, "relative_l2": errors(reference, candidate),
                          "speedup": baseline["total_ms"] / timings["total_ms"]}), flush=True)


if __name__ == "__main__":
    main()
