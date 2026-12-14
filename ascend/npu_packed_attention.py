"""Causal packed attention for the Intern-S1-mini text actor on Ascend."""

from functools import lru_cache

import torch
import torch_npu
from transformers import AttentionInterface

BACKEND = "dlrl_npu_tnd"


@lru_cache
def causal_mask(device):
    return torch.ones((2048, 2048), dtype=torch.bool, device=device).triu_(1)


def packed_attention(module, query, key, value, attention_mask, *, dropout=0.0,
                     scaling=None, sliding_window=None, dlrl_packed_ends=None, **kwargs):
    if (query.shape[0] != 1 or query.shape[-2] != key.shape[-2] or attention_mask is not None
            or sliding_window is not None or not dlrl_packed_ends
            or dlrl_packed_ends[-1] != query.shape[-2]):
        raise ValueError("DLRL TND attention expects packed causal self-attention without KV cache")
    q, k, v = (x.squeeze(0).transpose(0, 1).contiguous() for x in (query, key, value))
    output = torch_npu.npu_fusion_attention(
        q, k, v, q.shape[1], "TND", keep_prob=1.0 - dropout,
        scale=query.shape[-1] ** -0.5 if scaling is None else scaling,
        atten_mask=causal_mask(q.device), sparse_mode=3,
        actual_seq_qlen=dlrl_packed_ends, actual_seq_kvlen=dlrl_packed_ends,
    )[0]
    return output.unsqueeze(0), None


def register():
    AttentionInterface.register(BACKEND, packed_attention)
