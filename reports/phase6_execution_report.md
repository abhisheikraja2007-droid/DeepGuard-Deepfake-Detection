# DeepGuard Phase 6 — Execution Report

## 1. Execution Summary
- **Date:** 2026-12-02
- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, 8 GB VRAM)
- **PyTorch / ONNX Runtime:** `2.11.0+cu128` / `1.20.2` (`CUDAExecutionProvider`)
- **Git Branch:** `feat/dinov2-rppg-extension`

## 2. Backend Verification
- `GET /health`: `200 OK`, `active_provider: "CUDAExecutionProvider"`, `onnx_model_loaded: true`, `landmarker_asset_available: true`.
- `python -m scripts.test_ws_stream --video Ai.mp4`: `sent=60`, `elapsed=7.21s`, `visual=1`, `rppg_verified=15`.

## 3. Browser Verification
| Scenario | Status | Evidence | Notes |
|---|---|---|---|
| Real talking-head Reel | BLOCKED | Not executed | Requires interactive Brave/Chrome + Instagram login |
| AI-generated Reel | BLOCKED | Not executed | Requires interactive Brave/Chrome + Instagram login |
| Static feed photo | BLOCKED | Not executed | Requires interactive Brave/Chrome + Instagram login |
| 10+ Reel scrolling | BLOCKED | Not executed | Requires interactive Brave/Chrome + Instagram login |
| Protected/MSE stream | NOT TESTED | Not executed | Requires interactive Brave/Chrome + Instagram login |

## 4. CLI Alignment
- Updated [cli.py](file:///D:/projects/Deepfake%20detection/scripts/cli.py) to use `dinov2_sbi_fp16.onnx`, `RPPGExtractor`, and `fuse_stage1_and_rppg`.
- Verified `python -m scripts.cli --help` and `python -m scripts.cli Ai.mp4`.

## 5. README.md
- Replaced legacy CNN documentation with DeepGuard v2.0 Two-Stage Hybrid architecture, verified benchmarks, Quick Start, Extension setup, API reference, and limitations.
