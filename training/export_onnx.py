import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from models.dinov2_lora import DINOv2DeepfakeDetector


def main() -> None:
    ckpt_path = Path("models/weights/dinov2_vitb14_sbi_best.pt")
    onnx_path = Path("models/weights/dinov2_sbi_fp16.onnx")
    bench_path = Path("reports/phase2_onnx_benchmark.txt")
    bench_path.parent.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt_path}")

    device = torch.device("cuda:0")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    model = DINOv2DeepfakeDetector(pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval().to(device)

    test_in = torch.randn(1, 3, 224, 224, device=device)
    with torch.inference_mode():
        pre_merge_logits = model(test_in).detach().cpu().numpy()

    model.merge_for_export()
    with torch.inference_mode():
        post_merge_logits = model(test_in).detach().cpu().numpy()

    merge_diff = float(np.max(np.abs(pre_merge_logits - post_merge_logits)))
    print(f"LoRA merge max abs diff: {merge_diff:.6f}")

    model = model.half()
    dummy_input = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float16)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["face_rgb"],
        output_names=["logits"],
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"ONNX checker passed: {onnx_path} ({onnx_path.stat().st_size / 1024**2:.2f} MB)")

    print("ONNX Runtime:", ort.__version__)
    print("Available providers:", ort.get_available_providers())

    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider"])
    active_providers = sess.get_providers()
    print("Session providers:", active_providers)
    assert "CUDAExecutionProvider" in active_providers, "CUDAExecutionProvider not active!"

    with torch.inference_mode():
        pt_logits = model(dummy_input).detach().cpu().numpy()
    ort_logits = sess.run(["logits"], {"face_rgb": dummy_input.detach().cpu().numpy()})[0]

    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    print(f"PyTorch FP16 logits: {pt_logits}")
    print(f"ONNX FP16 logits:    {ort_logits}")
    print(f"Max abs diff:  {max_diff:.6f}")
    print(f"Mean abs diff: {mean_diff:.6f}")

    np_in = dummy_input.detach().cpu().numpy()
    for _ in range(20):
        _ = sess.run(["logits"], {"face_rgb": np_in})

    latencies_ms = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = sess.run(["logits"], {"face_rgb": np_in})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    latencies_ms.sort()
    mean_ms = statistics.mean(latencies_ms)
    median_ms = statistics.median(latencies_ms)
    p95_ms = latencies_ms[min(int(0.95 * len(latencies_ms)), len(latencies_ms) - 1)]
    min_ms = latencies_ms[0]
    max_ms = latencies_ms[-1]

    report_text = (
        f"ONNX Runtime Version: {ort.__version__}\n"
        f"Active Providers: {active_providers}\n"
        f"ONNX File: {onnx_path} ({onnx_path.stat().st_size / 1024**2:.2f} MB)\n"
        f"LoRA Merge Max Diff: {merge_diff:.6f}\n"
        f"PyTorch vs ONNX Max Diff: {max_diff:.6f}\n"
        f"PyTorch vs ONNX Mean Diff: {mean_diff:.6f}\n"
        f"Mean Latency: {mean_ms:.3f} ms\n"
        f"Median Latency: {median_ms:.3f} ms\n"
        f"P95 Latency: {p95_ms:.3f} ms\n"
        f"Min Latency: {min_ms:.3f} ms\n"
        f"Max Latency: {max_ms:.3f} ms\n"
    )
    bench_path.write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
