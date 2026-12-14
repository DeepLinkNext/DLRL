"""Select the Gated DeltaNet training kernel for a Qwen3.5 text policy."""

from functools import partial
from importlib.metadata import version
from typing import Literal

from torch.nn import Module

GDNBackend = Literal["pytorch", "triton_ascend", "triton_fp32", "blocked_inverse"]


def set_gdn_backend(model: Module, backend: GDNBackend) -> int:
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        l2norm,
        torch_chunk_gated_delta_rule,
    )

    if backend == "pytorch":
        kernel = torch_chunk_gated_delta_rule
    elif backend == "blocked_inverse":
        from native.qwen_gdn import chunk_gated_delta_rule

        kernel = partial(chunk_gated_delta_rule, blocked_inverse=True)
    elif backend in ("triton_ascend", "triton_fp32"):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.utils import IS_NPU

        if not IS_NPU or version("fla-core") != "0.6.0":
            raise RuntimeError("The optimized Qwen3.5 path requires fla-core 0.6.0 on Triton-Ascend")
        if next(model.parameters()).device.type != "npu":
            raise ValueError("Select the Ascend backend after placing the policy on NPU")

        def kernel(q, k, v, *, use_qk_l2norm_in_kernel=False, **kwargs):
            # Keep the policy's BF16 normalization and its autograd semantics.
            if use_qk_l2norm_in_kernel:
                q, k = l2norm(q), l2norm(k)
            if backend == "triton_fp32":
                kwargs["g"], kwargs["beta"] = kwargs["g"].float(), kwargs["beta"].float()
                out, state = chunk_gated_delta_rule(q.float(), k.float(), v.float(),
                                                   use_qk_l2norm_in_kernel=False, **kwargs)
                return out.to(q.dtype), state
            return chunk_gated_delta_rule(q, k, v, use_qk_l2norm_in_kernel=False, **kwargs)
    else:
        raise ValueError(f"Unknown Qwen3.5 GDN backend: {backend}")

    layers = [module for module in model.modules() if isinstance(module, Qwen3_5GatedDeltaNet)]
    if not layers:
        raise ValueError("This policy has no Qwen3.5 GDN layers")
    for layer in layers:
        layer.chunk_gated_delta_rule = kernel
    return len(layers)
