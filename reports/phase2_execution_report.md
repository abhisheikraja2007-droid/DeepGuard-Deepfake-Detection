# DeepGuard Phase 2 — Execution Report

## 1. Environment & Hardware
- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (`CC: (12, 0)`, `sm_120`, 8 GB VRAM)
- **PyTorch:** `2.11.0+cu128` (BF16 supported and verified)
- **ONNX Runtime:** `1.20.2` (`CUDAExecutionProvider` verified)
- **Git Branch:** `feat/dinov2-rppg-extension`

## 2. Model Architecture (`models/dinov2_lora.py`)
- **Backbone:** `facebookresearch/dinov2:dinov2_vitb14`
- **LoRA Config:** `r=8`, `lora_alpha=16`, `lora_dropout=0.1`, `target_modules=["qkv", "proj"]`, `bias="none"` (25 matched LoRA modules)
- **Parameter Summary:**
  - Total: `87,430,497`
  - Trainable: `888,417` (LoRA: `453,216`, LayerNorm: `38,400`, Head: `396,801`)
  - Frozen: `86,542,080`
- **Forward:** CLS `(B, 768)` + mean-pooled patch tokens `(B, 768)` → `1536` → MLP head → `(B,)` logits.

## 3. Dataset & DataLoader
- **Train:** `12,905` samples (`826` unique `subject_id`s)
- **Val:** `2,268` samples (`146` unique `subject_id`s)
- **Identity Overlap:** `0`
- **DataLoader:** `batch_size=32`, `num_workers=6`, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=4`

## 4. Training Results (12 Epochs, BF16)
- **Best Epoch:** `11`
- **Best Validation AUC:** `0.99662` (target `> 0.95`)
- **Epoch 12 Validation Accuracy:** `0.98721` | **F1:** `0.98726`
- **Peak VRAM:** `2.7877 GB` (target `< 4.5 GB`)
- **Total Training Duration:** `2562.22 s` (~42.7 min)
- **Metrics CSV:** [phase2_training_metrics.csv](file:///D:/projects/Deepfake%20detection/reports/phase2_training_metrics.csv)
- **Best Checkpoint:** [dinov2_vitb14_sbi_best.pt](file:///D:/projects/Deepfake%20detection/models/weights/dinov2_vitb14_sbi_best.pt)

## 5. LoRA Merge & FP16 ONNX Export (`training/export_onnx.py`)
- **LoRA Merge Max Abs Diff:** `0.000002`
- **ONNX File:** [dinov2_sbi_fp16.onnx](file:///D:/projects/Deepfake%20detection/models/weights/dinov2_sbi_fp16.onnx) (`167.99 MB`, static `(1, 3, 224, 224)` → `(1,)`, `onnx.checker.check_model` passed)
- **PyTorch vs ONNX FP16 Parity:** Max abs diff `0.002197`, Mean abs diff `0.002197`
- **ONNX Runtime Providers:** `['CUDAExecutionProvider', 'CPUExecutionProvider']`
- **Latency (100 iters, 20 warmup):** Mean `6.021 ms`, Median `5.720 ms`, P95 `8.340 ms` (target `< 12 ms`)
- **Benchmark Report:** [phase2_onnx_benchmark.txt](file:///D:/projects/Deepfake%20detection/reports/phase2_onnx_benchmark.txt)

## 6. Acceptance Criteria
| Check | Status | Evidence |
|---|---|---|
| Git branch | PASS | `feat/dinov2-rppg-extension` |
| Phase 1 manifests & identity leakage | PASS | `12,905` train / `2,268` val, `0` overlap |
| Model & LoRA integration | PASS | `25` LoRA modules, `888,417` trainable params |
| Mixed precision (BF16) | PASS | `torch.bfloat16` autocast verified |
| 12-epoch training & checkpoints | PASS | Best AUC `0.99662` (Epoch 11), `2.7877 GB` peak VRAM |
| LoRA merge & ONNX export | PASS | `0.000002` merge diff, `167.99 MB` static FP16 ONNX |
| Numerical parity & CUDA latency | PASS | `0.002197` max diff, `6.021 ms` mean / `8.340 ms` P95 |
