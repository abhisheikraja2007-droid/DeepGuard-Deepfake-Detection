# DeepGuard Phase 0 — Environment & Dependency Audit Report

## A. Hardware Identification
- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU
- **GPU VRAM:** 8,151 MiB (~8 GB)
- **Compute Capability:** 12.0 (`sm_120`, Blackwell)
- **NVIDIA Driver:** 621.40 (KMD 621.40, CUDA UMD 13.5)
- **OS:** Windows 11

## B. Software Environment
- **Python Version:** 3.11.9
- **Python Executable:** `C:\Users\Admin\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe`
- **PyTorch:** `2.11.0+cu128` (upgraded from `2.5.1+cu121` which lacked `sm_120`)
- **torchvision:** `0.26.0+cu128`
- **torchaudio:** `2.11.0+cu128`
- **CUDA Runtime (PyTorch):** 12.8
- **cuDNN Version:** 91900
- **Full Package Inventory:** See [dependency_report.txt](file:///D:/projects/Deepfake%20detection/environment_audit/dependency_report.txt)

## C. CUDA Verification
- **CUDA Available:** `True` (1 device)
- **Supported Architectures:** `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`
- **`sm_120` Support:** Verified
- **FP32 Execution:** Passed (`2048x2048` matmul)
- **FP16 Execution:** Passed (`2048x2048` matmul)
- **Memory Allocation & Cleanup:** 64.12 MB allocated during test; 8.12 MB after `torch.cuda.empty_cache()`

## D. DINOv2 ViT-B/14 Benchmark (`224x224`, Batch Size 1)
- **Model:** `facebookresearch/dinov2:dinov2_vitb14` (loaded with `skip_validation=True` to bypass GitHub API rate limit)
- **FP32:** Mean `13.002 ms`, Median `12.863 ms`, P95 `14.057 ms`, Throughput `76.91 img/s`, Peak VRAM `0.3404 GB`
- **FP16 (autocast):** Mean `8.152 ms`, Median `8.160 ms`, P95 `9.770 ms`, Throughput `122.67 img/s`, Peak VRAM `0.3412 GB`
- **Benchmark JSON:** [dinov2_benchmark.json](file:///D:/projects/Deepfake%20detection/environment_audit/dinov2_benchmark.json)

## E. Dependency Compatibility
- `timm`: `1.0.31` (PASS)
- `peft`: `0.22.0` (PASS)
- `albumentations`: `2.0.8` (PASS)
- `scipy`: `1.17.1` (PASS)
- `numpy`: `2.4.6` (PASS)
- `pandas`: `2.3.3` (PASS)
- `scikit-learn`: `1.9.1` (PASS)
- `opencv-python` / `opencv-contrib-python`: `5.1.0` / `5.0.0.93` (PASS; `albumentations` also installed `opencv-python-headless==5.1.0.95`)
- `transformers`: `5.17.0` (PASS)
- **MediaPipe (`1.2.0`):** `mp.solutions.face_mesh` is not available; **Face Landmarker Tasks API** (`mp.tasks.vision.FaceLandmarker`) is available (requires `face_landmarker.task` model asset).
- **ONNX Runtime GPU (`1.32.0`):** `CUDAExecutionProvider` is listed, but **runtime initialization failed** (`FAIL`): `onnxruntime_providers_cuda.dll` could not load `cublasLt64_13.dll` (Error 126). `onnxruntime-gpu==1.32.0` targets CUDA 13.x, whereas the environment uses PyTorch CUDA 12.8.

## F. Git Modifications
- **Original Branch:** `main`
- **Active Branch:** `feat/dinov2-rppg-extension`
- **Legacy Archival:**
  - `models/fast_cnn.py` → `models/legacy/fast_cnn.py`
  - `models/xception.py` → `models/legacy/xception.py`
- **Import Updates:** Updated `models/__init__.py`, `inference/engine.py`, and `scripts/cli.py` to import from `models.legacy.*`. Verified `FastCNN` and `XceptionDetector` import cleanly.

## G. Outstanding Issues
1. **ONNX Runtime GPU (`CUDAExecutionProvider`):** `onnxruntime-gpu==1.32.0` requires CUDA 13.x (`cublasLt64_13.dll`). Fix: either install CUDA 13.x + cuDNN 9.x system-wide, or pin `onnxruntime-gpu` to a CUDA 12.x-compatible release (e.g. `1.23.x`).
2. **Pre-existing `pip check` warnings:** Unrelated `label-studio` and `hermes-agent` dependency warnings exist in the shared venv.
