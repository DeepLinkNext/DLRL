"""Translate Transformers GLM4-MoE-Lite expert tensors to vLLM load names."""


def split_glm_expert_weights(weights):
    for name, tensor in weights:
        root, sep, projection = name.rpartition(".mlp.experts.")
        if not sep or projection not in {"gate_up_proj", "down_proj"}:
            yield name, tensor
            continue
        if tensor.ndim != 3:
            raise ValueError(f"Expected an expert-major tensor for {name}: {tensor.shape}")
        for expert_id, weight in enumerate(tensor):
            base = f"{root}.mlp.experts.{expert_id}"
            if projection == "gate_up_proj":
                gate, up = weight.chunk(2, dim=0)
                yield f"{base}.gate_proj.weight", gate
                yield f"{base}.up_proj.weight", up
            else:
                yield f"{base}.down_proj.weight", weight
