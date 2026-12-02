# 🛡️ DeepGuard v2.0 — Real-Time Two-Stage Hybrid Deepfake & AI Media Detector

DeepGuard v2.0 is a two-stage hybrid deepfake and AI-generated media detection system combining **DINOv2 ViT-B/14 + LoRA** spatial visual forensics (Stage 1), **MediaPipe FaceLandmarker + POS rPPG** physiological signal analysis (Stage 2), and an **asymmetric risk-aware experimental fusion** rule, served via a **FastAPI** backend, **React** dashboard, **CLI**, and **Manifest V3** browser extension.

## 1. Two-Stage Hybrid Architecture

| Stage | Model / Signal | Role |
|---|---|---|
| Stage 1 | DINOv2 ViT-B/14 + merged LoRA (`dinov2_sbi_fp16.onnx`) | Spatial visual forensics (`224×224` RGB, FP16) |
| Stage 2 | MediaPipe FaceLandmarker (478 pts) + POS rPPG | Temporal physiological analysis (45-frame rolling window @ 15 FPS) |
| Fusion | Asymmetric risk-aware experimental rule | Combines visual and physiological evidence |

## 2. SBI Training Methodology & Benchmarks

Trained on **Self-Blended Images (SBI)** generated dynamically from **1,000** real FaceForensics++ C23 videos (`15,173` aligned `384×384` face crops; `12,905` train / `2,268` val; `0` subject overlap).

Measured on **NVIDIA RTX 5050 Laptop GPU** (Blackwell `sm_120`, Windows 11, PyTorch `2.11.0+cu128`, ONNX Runtime `1.20.2`):
- **Validation ROC-AUC:** `0.99662` (Epoch 11) | **Accuracy:** `0.98721` | **F1:** `0.98726`
- **Peak BF16 Training VRAM:** `2.7877 GB`
- **Static FP16 ONNX Size:** `167.99 MB`
- **ONNX Runtime CUDA Latency:** `6.021 ms` mean, `8.340 ms` P95

> **Note:** SBI validation AUC measures generalization on synthetic self-blended faces and does not guarantee equivalent accuracy on all unseen real-world generators.

## 3. Quick Start

```powershell
# Start FastAPI Two-Stage Hybrid Server
python -m scripts.server

# Health Check
curl.exe http://localhost:8000/health

# CLI Analysis (Image or Video)
python -m scripts.cli --help
python -m scripts.cli Ai.mp4

# Local rPPG Diagnostics
python -m inference.test_rppg

# WebSocket Stream Simulator
python -m scripts.test_ws_stream --video Ai.mp4
```

## 4. Browser Extension Setup (Brave / Chrome)

1. Start `python -m scripts.server`.
2. Open `brave://extensions` or `chrome://extensions` and enable **Developer mode**.
3. Click **Load unpacked** and select `extension/`.
4. Refresh Instagram. The extension streams resized frames (`max 480px`, JPEG `0.92`, ~15 FPS) to `ws://localhost:8000/ws/stream` using the `[36B UUID][1B is_video][JPEG]` binary protocol.

## 5. API & WebSocket Reference

- `GET /health` — Server, ONNX provider, and asset status.
- `WS /ws/stream` — Real-time binary frame streaming.
- `POST /api/upload` — Upload video for analysis.
- `POST /api/analyze/{job_id}` — Start background two-stage analysis.
- `GET /api/status/{job_id}` — Poll job status.
- `GET /api/results/{job_id}` — Retrieve verdict, Stage 1/2 metrics, and fusion rule.

## 6. Limitations & Responsible Use

- rPPG coherence is sensitive to lighting, motion, video compression, frame rate, and skin visibility.
- Protected/MSE streams may trigger `SecurityError` and display `Media Access Restricted`.
- Probabilistic scores are experimental and should not be treated as definitive forensic or legal proof.
