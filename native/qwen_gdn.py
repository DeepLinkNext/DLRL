"""Dense PyTorch Gated DeltaNet with a batched triangular solve."""

import torch
from torch import Tensor
from torch.nn import functional as F


def invert_unit_lower(lower: Tensor) -> Tensor:
    """Invert I - lower by doubling diagonal block sizes in parallel."""
    chunk = lower.shape[-1]
    if chunk & (chunk - 1):
        raise ValueError("Chunk size must be a power of two")
    prefix = lower.shape[:-2]
    inverse = lower.new_ones((*prefix, chunk, 1, 1))
    for block in (1 << level for level in range(chunk.bit_length() - 1)):
        wide = 2 * block
        count = chunk // wide
        diagonal = lower.reshape(*prefix, count, wide, count, wide).diagonal(dim1=-4, dim2=-2)
        coupling = diagonal.movedim(-1, -3)[..., block:, :block]
        left, right = inverse[..., ::2, :, :], inverse[..., 1::2, :, :]
        off_diagonal = right @ coupling @ left
        upper = torch.cat((left, torch.zeros_like(left)), dim=-1)
        bottom = torch.cat((off_diagonal, right), dim=-1)
        inverse = torch.cat((upper, bottom), dim=-2)
    return inverse.squeeze(-3)


def chunk_gated_delta_rule(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, *,
    chunk_size: int = 64, initial_state: Tensor | None = None, output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False, blocked_inverse: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Implement the chunked recurrence over dense batch-first Qwen3.5 tensors."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    pad = (-length) % chunk_size
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)

    def blocks(x):
        x = F.pad(x.transpose(1, 2).float(), (0, 0, 0, pad))
        return x.reshape(batch, heads, -1, chunk_size, x.shape[-1])

    output_dtype = q.dtype
    q, k, v = blocks(q), blocks(k), blocks(v)
    q = q * key_dim ** -0.5
    g = blocks(g.unsqueeze(-1)).squeeze(-1).cumsum(dim=-1)
    beta = blocks(beta.unsqueeze(-1))
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().tril()
    decay_col = g.exp().unsqueeze(-1)
    weighted_k = beta * k

    # Solve (I - L)X = [V_beta, K_beta * decay] for the strict lower-triangular L.
    lower = -(weighted_k @ k.mT * decay).tril(-1)
    rhs = torch.cat((beta * v, weighted_k * decay_col), dim=-1)
    if blocked_inverse:
        transformed = invert_unit_lower(lower) @ rhs
    else:
        eye = torch.eye(chunk_size, dtype=q.dtype, device=q.device)
        transformed = torch.linalg.solve_triangular(eye - lower, rhs, upper=False, unitriangular=True)
    u, w = transformed.split((value_dim, key_dim), dim=-1)

    local_scores = (q @ k.mT) * decay
    decayed_queries = q * decay_col
    terminal_decay = g[..., -1:]
    terminal_keys = k * (terminal_decay - g).exp().unsqueeze(-1)
    state = q.new_zeros((batch, heads, key_dim, value_dim)) if initial_state is None else initial_state.float()
    outputs = []
    for i in range(q.shape[2]):
        residual = u[:, :, i] - w[:, :, i] @ state
        outputs.append(decayed_queries[:, :, i] @ state + local_scores[:, :, i] @ residual)
        state = state * terminal_decay[:, :, i].exp().unsqueeze(-1) + terminal_keys[:, :, i].mT @ residual
    output = torch.cat(outputs, dim=2)[:, :, :length].transpose(1, 2).contiguous().to(output_dtype)
    return output, state if output_final_state else None
