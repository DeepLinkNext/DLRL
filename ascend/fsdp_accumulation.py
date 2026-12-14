"""Keep FSDP2 parameters materialized across actor microbatches."""

from contextlib import contextmanager


@contextmanager
def retain_fsdp_weights(module, *, last_microbatch):
    if last_microbatch:
        yield
        return

    module.set_reshard_after_forward(False)
    module.set_reshard_after_backward(False)
    try:
        yield
    finally:
        # Restore the normal FSDP policy for the final microbatch and optimizer.
        # Changing the policy here leaves the already materialized tensors intact.
        module.set_reshard_after_forward(True)
        module.set_reshard_after_backward(True)
