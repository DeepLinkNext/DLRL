"""Measure dense BF16 square GEMM throughput on the assigned DCU."""
import json
import statistics

import torch


def benchmark(size):
    a = torch.randn((size, size), device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    out = torch.empty_like(a)
    for _ in range(10):
        torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(24)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for start, stop in zip(starts, stops):
        start.record()
        torch.mm(a, b, out=out)
        stop.record()
    torch.cuda.synchronize()
    assert torch.isfinite(out).all().item()
    seconds = statistics.median(start.elapsed_time(stop) for start, stop in zip(starts, stops)) / 1000
    return {"size": size, "median_ms": seconds * 1000, "dense_bf16_tflops": 2 * size**3 / seconds / 1e12}


if __name__ == "__main__":
    assert torch.version.hip and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    print(json.dumps({"device": props.name,
                      "architecture": getattr(props, "gcnArchName", None),
                      "compute_units": props.multi_processor_count,
                      "memory_gib": props.total_memory / 2**30,
                      "torch": torch.__version__, "hip": torch.version.hip,
                      "gemm": [benchmark(size) for size in (4096, 8192, 12288)]}, indent=2))
