# DeepGuard v2.0 — Final Release Report

## Release Information
- **Project:** DeepGuard v2.0
- **Feature Branch:** `feat/dinov2-rppg-extension` (`e9f3904`)
- **Target Branch:** `main`
- **Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, 8 GB VRAM)
- **Runtime:** PyTorch `2.11.0+cu128`, ONNX Runtime `1.20.2` (`CUDAExecutionProvider`)

## Backend Verification
- **Health Endpoint (`GET /health`):** `200 OK`, `active_provider: "CUDAExecutionProvider"`, `onnx_model_loaded: true`, `landmarker_asset_available: true`
- **WebSocket (`python -m scripts.test_ws_stream --video Ai.mp4`):** `sent=60`, `elapsed=5.53s`, `visual=1`, `rppg_verified=16`
- **CLI (`python -m scripts.cli Ai.mp4`):** `ONNX Provider: CUDAExecutionProvider`, `Stage 1: 0.1175`, `Stage 2 Coherence: 0.0472`, `rPPG AI Prob: 0.7487`, `Fusion: low_coherence_rppg_escalation`, `Final Verdict: AI`

## Browser Verification
| Scenario | Status | Actual Result |
|---|---|---|
| Talking-head Reel | BLOCKED | Not executed in headless CLI; requires interactive Brave + Instagram |
| AI-generated Reel | BLOCKED | Not executed in headless CLI; requires interactive Brave + Instagram |
| Static photo | BLOCKED | Not executed in headless CLI; requires interactive Brave + Instagram |
| 10+ Reel stress test | BLOCKED | Not executed in headless CLI; requires interactive Brave + Instagram |
| Protected stream | NOT TESTED | Not executed in headless CLI |
