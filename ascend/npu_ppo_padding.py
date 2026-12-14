"""Vectorized response padding for packed text-only PPO batches."""

import torch


def gather_rows(values, starts, lengths, width):
    """Gather contiguous variable-length rows into a right-zero-padded tensor."""
    output_shape = (starts.numel(), width, *values.shape[1:])
    if not values.shape[0]:
        output = values.new_zeros(output_shape)
        return output + values.sum() if values.requires_grad else output
    positions = torch.arange(width, device=values.device)
    valid = positions < lengths.unsqueeze(1)
    indices = (starts.unsqueeze(1) + positions).masked_fill(~valid, 0)
    selected = values.index_select(0, indices.flatten()).reshape(output_shape)
    valid = valid.reshape(valid.shape + (1,) * (values.ndim - 1))
    return selected.masked_fill(~valid, 0)


def padded_loss_fields(data, fields, width):
    result = {}
    for key in fields:
        tensor = data[key]
        if tensor.is_nested:
            offsets = tensor.offsets()
            tensor = gather_rows(tensor.values(), offsets[:-1], offsets.diff(), width)
        result[key] = tensor
    return result
