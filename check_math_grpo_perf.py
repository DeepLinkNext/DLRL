"""Validate the two accelerated training kernels before starting the timed run."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy


def compare(name, actual, expected):
    actual, expected = actual.float(), expected.float()
    relative_error = (actual - expected).norm() / expected.norm().clamp_min(1e-8)
    assert torch.isfinite(actual).all() and relative_error < 0.02, (name, relative_error.item())
    print(f"{name} relative L2 error={relative_error.item():.6g}", flush=True)


def check_convolution():
    from causal_conv1d import causal_conv1d_fn
    from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

    assert is_fast_path_available, "Transformers did not enable the optimized Gated DeltaNet path"
    x = torch.randn(1, 32, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(32, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    actual = causal_conv1d_fn(x, w, activation="silu")
    expected = F.silu(F.conv1d(x, w.unsqueeze(1), padding=3, groups=32)[..., : x.size(-1)])
    compare("convolution output", actual, expected)
    actual_grads = torch.autograd.grad(actual.float().square().mean(), (x, w))
    expected_grads = torch.autograd.grad(expected.float().square().mean(), (x, w))
    for name, actual_grad, expected_grad in zip(("input", "weight"), actual_grads, expected_grads):
        compare(f"convolution {name} gradient", actual_grad, expected_grad)


def check_output_head(config):
    generator = torch.Generator(device="cuda").manual_seed(427)
    hidden = torch.randn(
        1, 128, config["hidden_size"], device="cuda", dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    weight = (
        torch.randn(
            config["vocab_size"], config["hidden_size"], device="cuda",
            dtype=torch.bfloat16, generator=generator
        ) * 0.02
    ).requires_grad_()
    labels = torch.randint(config["vocab_size"], (1, 128), device="cuda", generator=generator)
    temperature = 0.7
    token_weights = torch.linspace(0.25, 1, 128, device="cuda").reshape_as(labels)
    log_probs, entropy = linear_cross_entropy(hidden, weight, labels, temperature, "none")
    log_probs, entropy = log_probs.view_as(labels), entropy.view_as(labels)
    actual_grads = torch.autograd.grad(
        ((log_probs.float() + 0.05 * entropy.float()) * token_weights).sum(), (hidden, weight)
    )
    logits = (hidden.float() @ weight.float().T) / temperature
    full_log_probs = logits.log_softmax(dim=-1)
    expected_log_probs = full_log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    expected_entropy = -(full_log_probs.exp() * full_log_probs).sum(dim=-1)
    expected_grads = torch.autograd.grad(
        ((expected_log_probs + 0.05 * expected_entropy) * token_weights).sum(), (hidden, weight)
    )
    compare("selected log-probs", log_probs, expected_log_probs)
    compare("entropy", entropy, expected_entropy)
    for name, actual_grad, expected_grad in zip(("hidden", "weight"), actual_grads, expected_grads):
        compare(f"PPO head {name} gradient", actual_grad, expected_grad)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 8
    assert all("H200" in torch.cuda.get_device_name(i) for i in range(8))
    torch.manual_seed(427)
    config = json.loads((Path(sys.argv[1]) / "config.json").read_text())["text_config"]
    check_convolution()
    check_output_head(config)
    print("H200 kernel checks passed", flush=True)
