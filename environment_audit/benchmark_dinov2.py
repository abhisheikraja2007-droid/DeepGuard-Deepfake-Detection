import json
import statistics
import time
import traceback
from pathlib import Path

import torch


def run_benchmark(model, x, use_fp16: bool, warmup: int = 10, iters: int = 50):
    latencies_ms = []
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        for _ in range(warmup):
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
        torch.cuda.synchronize()

        for _ in range(iters):
            t0 = time.perf_counter()
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _ = model(x)
            else:
                _ = model(x)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    latencies_ms.sort()
    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    p95_idx = min(int(0.95 * len(latencies_ms)), len(latencies_ms) - 1)
    p95_ms = latencies_ms[p95_idx]
    throughput = 1000.0 / mean_ms
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    allocated_gb = torch.cuda.memory_allocated() / (1024**3)
    reserved_gb = torch.cuda.memory_reserved() / (1024**3)

    return {
        "mean_latency_ms": round(mean_ms, 3),
        "median_latency_ms": round(median_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "throughput_images_per_second": round(throughput, 2),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "allocated_vram_gb": round(allocated_gb, 4),
        "reserved_vram_gb": round(reserved_gb, 4),
    }


def main():
    report = {
        "model": "dinov2_vitb14",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else None,
        "pytorch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "input_resolution": "224x224",
        "precision": "FP16",
        "mean_latency_ms": None,
        "median_latency_ms": None,
        "p95_latency_ms": None,
        "throughput_images_per_second": None,
        "peak_vram_gb": None,
        "fp32_benchmark": None,
        "fp16_benchmark": None,
        "cuda_execution_success": False,
        "error": None,
    }

    try:
        device = torch.device("cuda:0")
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", skip_validation=True)
        model = model.to(device)
        model.eval()

        x = torch.randn(1, 3, 224, 224, device=device)

        fp32_res = run_benchmark(model, x, use_fp16=False)
        fp16_res = run_benchmark(model, x, use_fp16=True)

        report["fp32_benchmark"] = fp32_res
        report["fp16_benchmark"] = fp16_res
        report["mean_latency_ms"] = fp16_res["mean_latency_ms"]
        report["median_latency_ms"] = fp16_res["median_latency_ms"]
        report["p95_latency_ms"] = fp16_res["p95_latency_ms"]
        report["throughput_images_per_second"] = fp16_res["throughput_images_per_second"]
        report["peak_vram_gb"] = fp16_res["peak_vram_gb"]
        report["cuda_execution_success"] = True

        del x, model
        torch.cuda.empty_cache()
    except Exception:
        report["error"] = traceback.format_exc()

    out_path = Path("environment_audit/dinov2_benchmark.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
