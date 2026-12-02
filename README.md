# 🛡️ DeepGuard v2.0 — Real-Time Two-Stage Hybrid Deepfake & AI Media Detector

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime FP16](https://img.shields.io/badge/ONNX_Runtime-FP16_CUDA-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Manifest V3 Extension](https://img.shields.io/badge/Browser_Extension-Manifest_V3-4285F4?logo=googlechrome&logoColor=white)](#2-install--use-the-custom-browser-extension-brave--chrome)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**DeepGuard v2.0** is a real-time, 100% local forensic AI detection platform powered by a **Two-Stage Hybrid ML Pipeline**—combining a **DINOv2 ViT-B/14 + LoRA Vision Transformer** trained on **Self-Blended Images (SBI)** with **physiological subsurface blood-flow verification (`MediaPipe FaceLandmarker + POS rPPG`)**—shipped with a custom **Manifest V3 Browser Extension** that flags AI-generated Instagram Reels and Feed posts live as you scroll.

---

## 🎯 Problem Statement

Modern generative media has broken traditional deepfake detectors in three critical ways:

1. **Generator Overfitting:** Legacy CNN classifiers (`Xception`, `EfficientNet`) trained on specific GAN datasets memorize generator-specific upsampling footprints and fail on unseen diffusion generators (**Sora**, **Kling**, **Runway**, **Flux**).
2. **Social-Media Compression Destruction:** Platforms like Instagram aggressively transcode Reels and photos with **H.264/VP9** and **JPEG** compression, wiping out high-frequency pixel artifacts that spatial CNNs depend on.
3. **Full-Frame Diffusion Without Blending Seams:** Modern text-to-video and image-to-video models synthesize entire frames from latent noise rather than pasting a swapped face onto a target video—leaving zero face-swap boundary seams for single-frame visual models to catch.
4. **Workflow Friction:** Existing detectors require downloading a video and uploading it to a third-party website—introducing privacy risks and making real-time feed verification impossible.

**DeepGuard v2.0 solves all four** by pairing compression-resilient **Vision Transformer representations (`DINOv2-LoRA`)** with **biological cardiac pulse verification (`POS rPPG`)**, exposed directly inside your browser via a **custom Manifest V3 extension** backed by your local GPU.

---

## 🧠 How It Works: Full ML & Physiological Pipeline

DeepGuard splits inference into two complementary stages over a persistent low-latency WebSocket stream (`ws://localhost:8000/ws/stream`):

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                 CUSTOM MANIFEST V3 EXTENSION (extension/)                    │
│  • declarativeNetRequest (rules.json) bypasses CDN canvas CORS tainting      │
│  • IntersectionObserver locks onto active Reel / Feed post in viewport       │
│  • Streams 480px JPEG (0.92) @ 15 FPS via 37-byte binary header WebSocket    │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │  [36B post_id][1B is_video][JPEG bytes]
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                    FASTAPI INFERENCE ENGINE (scripts/server.py)              │
│                                                                              │
│  1. MediaPipe FaceLandmarker (Tasks API, 478 3D Facial Landmarks)            │
│     ├── Extracts aligned 224×224 face crop ──────────┐                       │
│     └── Extracts Forehead + Left/Right Cheek ROIs ───┼───┐                   │
│                                                      ▼   ▼                   │
│  ┌────────────────────────────────────┐   ┌─────────────────────────────────┐│
│  │ STAGE 1: Instant Spatial Forensics │   │ STAGE 2: Temporal rPPG Verifier ││
│  │ • DINOv2 ViT-B/14 + Merged LoRA    │   │ • 45-frame sliding buffer (3s)  ││
│  │   (r=8, alpha=16, unfrozen LN)     │   │ • Plane-Orthogonal-to-Skin (POS)││
│  │ • Trained via Self-Blended Images  │   │ • Butterworth Bandpass 0.8–3Hz  ││
│  │ • FP16 ONNX Runtime (CUDA)         │   │ • Cross-ROI Pearson Coherence   ││
│  │ • Latency: 6.02 ms (Frame 1)       │   │ • FFT Cardiac Spectral SNR      ││
│  └─────────────────┬──────────────────┘   └────────────────┬────────────────┘│
│                    │                                       │                 │
│                    └──────────────┬────────────────────────┘                 │
│                                   ▼                                          │
│               ┌───────────────────────────────────────┐                      │
│               │ GATE-CALIBRATED ASYMMETRIC RISK FUSION│                      │
│               └───────────────────┬───────────────────┘                      │
└───────────────────────────────────┼──────────────────────────────────────────┘
                                    │  JSON Verdict: { label, confidence, stage }
                                    ▼
       Floating Glassmorphism Pill Badge on Reel / Post (✅ Real / ⚠️ AI)
```

### Stage 1 — Instant Spatial Forensics (`DINOv2 ViT-B/14 + LoRA + SBI`)
- **Self-Blended Images (`preprocessing/sbi_dataset.py`):** Synthesizes pseudo-fakes on-the-fly from real human faces using 478-point landmark convex masks, affine & elastic warps, HSV/RGB photometric shifts, alpha/Poisson seamless blending, and multi-pass JPEG/downscale degradations.
- **Parameter-Efficient Adaptation (`models/dinov2_lora.py`):** Freezes the 86.5M-parameter `dinov2_vitb14` backbone and trains LoRA adapters (`r=8, alpha=16`) on `qkv` and `proj` attention layers alongside unfrozen `LayerNorm` modules (`888,417` trainable parameters). Fuses `[CLS]` and mean-pooled patch tokens (`1536-d`).
- **Zero-Overhead FP16 ONNX (`training/export_onnx.py`):** Folds LoRA matrices into base weights (`merge_and_unload()`) and exports a static FP16 ONNX graph running on `CUDAExecutionProvider` in **6.02 ms** per frame.

### Stage 2 — Physiological Blood-Flow Verification (`POS rPPG`)
- **Biological Grounding (`inference/rppg_extractor.py`):** Tracks three vascular-rich skin polygons (Forehead, Left Cheek, Right Cheek) across a rolling 45-frame buffer (`3.0s @ 15 FPS`), projects temporally normalized RGB traces onto Plane-Orthogonal-to-Skin (POS) chrominance axes, applies a 2nd-order Butterworth bandpass filter (`0.8–3.0 Hz`), and computes cross-region Pearson coherence plus FFT cardiac peak SNR.

---

## 🧩 Custom Manifest V3 Browser Extension (`extension/`)
- **CDN CORS Bypass (`extension/rules.json`):** Uses `declarativeNetRequest` to inject `Access-Control-Allow-Origin: *` headers onto `*.cdninstagram.com` and `*.fbcdn.net` media responses.
- **Viewport-Aware DOM Tracking (`extension/content.js`):** Combines `MutationObserver` and `IntersectionObserver` (`threshold: [0.3, 0.65]`) to capture only the active Reel or image in the viewport.
- **Binary WebSocket Streaming (`15 FPS @ 480px`):** Encodes frames at `480px` max width (JPEG `0.92`) with a 37-byte binary header (`[36B post_id][1B is_video][JPEG]`) and streams directly to `ws://localhost:8000/ws/stream`.
- **Live Glassmorphism Pill Badge:** Updates progressively from `• Visual` to `• Pulse XX%`.

---

## 📊 Verified Benchmarks (NVIDIA RTX 5050 Laptop GPU)

| Metric | Result | Target |
|---|---|---|
| Training Dataset | 15,173 identity-disjoint crops (12,905 train / 2,268 val, 0 subject overlap) | Leak-free SBI |
| Validation ROC-AUC (Epoch 11) | **0.9966** (98.72% Val Accuracy, 0.9873 F1) | > 0.95 |
| Peak Training VRAM (BF16) | **2.79 GB** (`batch_size=32`, `dinov2_vitb14` + LoRA) | < 4.5 GB |
| Stage 1 ONNX FP16 Latency | **6.02 ms** mean / **5.72 ms** median / **8.34 ms** P95 (`CUDAExecutionProvider`) | < 12 ms |
| End-to-End WebSocket Stream | **15 FPS** sustained (60 frames in 5.53s, 1 visual + 16 rPPG updates) | Real-time |

---

## 🚀 How to Use

### 0. Clone & Pull Pretrained Inference Weights (New Machine)
```powershell
git lfs install
git clone https://github.com/abhisheikraja2007-droid/DeepGuard-Deepfake-Detection.git
cd DeepGuard-Deepfake-Detection
git lfs pull
```

### 1. Start the Local Inference Server
```powershell
python -m scripts.server
```
Verify GPU acceleration at `http://localhost:8000/health` (`"active_provider": "CUDAExecutionProvider"`).

### 2. Install & Use the Custom Browser Extension (Brave / Chrome)
1. Open `brave://extensions` or `chrome://extensions`.
2. Toggle **Developer mode** ON.
3. Click **Load unpacked** and select `extension/`.
4. Navigate to Instagram Reels or Feed and press `Ctrl+Shift+R`.

### 3. Command-Line Forensic Analysis (`scripts/cli.py`)
```powershell
python -m scripts.cli Ai.mp4
```

### 4. Standalone React Web UI (`ui/`)
```powershell
cd ui
npm install
npm run dev
```
Open `http://localhost:5173` while `python -m scripts.server` is running.

---

## 📁 Project Structure

```text
Deepfake detection/
├── extension/              # Custom Manifest V3 Chrome/Brave Extension
│   ├── manifest.json       # MV3 permissions, host_permissions & DNR registration
│   ├── rules.json          # CDN CORS bypass rules (cdninstagram.com, fbcdn.net)
│   └── content.js          # Viewport observer, 15 FPS binary WS streamer & pill badge UI
├── models/
│   ├── dinov2_lora.py      # DINOv2 ViT-B/14 + LoRA (r=8) + LayerNorm fusion architecture
│   ├── weights/            # dinov2_sbi_fp16.onnx & face_landmarker.task
│   └── legacy/             # Archived v1 CNN baselines (fast_cnn.py, xception.py)
├── preprocessing/          # MediaPipe face cropper & Self-Blended Images (SBI) pipeline
├── training/               # BF16 LoRA training & FP16 ONNX exporter/benchmarker
├── inference/              # Multi-ROI MediaPipe + POS rPPG physiological verifier
├── scripts/                # FastAPI server, aligned CLI, and WS stream simulator
└── ui/                     # React + Tailwind standalone dashboard
```

---

## ⚠️ Known Limitations & Privacy
- **100% Local & Private:** All video frames, facial landmarks, and neural network inferences execute strictly on your local GPU (`localhost:8000`).
- **rPPG Boundary Conditions:** Physiological pulse verification requires an unobstructed view of facial skin for 2.0–3.0 seconds (30–45 frames at 15 FPS).