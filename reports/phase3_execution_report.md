# DeepGuard Phase 3 — Execution Report

## 1. Implementation Summary
- [rppg_extractor.py](file:///D:/projects/Deepfake%20detection/inference/rppg_extractor.py): `RPPGExtractor` using MediaPipe Tasks `FaceLandmarker` (`RunningMode.VIDEO`), 3-ROI convex hull RGB extraction (`FOREHEAD_IDX`, `LEFT_CHEEK_IDX`, `RIGHT_CHEEK_IDX`), 45-frame rolling buffer, temporal normalization, POS chrominance projection, 2nd-order Butterworth `[0.8, 3.0]` Hz bandpass (`filtfilt`), cross-region Pearson coherence, and Hann-windowed FFT spectral concentration SNR.
- [test_rppg.py](file:///D:/projects/Deepfake%20detection/inference/test_rppg.py): CLI diagnostic runner for Stage 1 ONNX (`dinov2_sbi_fp16.onnx`) + Stage 2 rPPG + experimental fusion (`0.45 * P_visual + 0.55 * P_rppg`).

## 2. Dependency & Asset Verification
- OpenCV `5.1.0`, NumPy `2.4.6`, MediaPipe `1.2.0`, SciPy `1.17.1`, ONNX Runtime `1.20.2` (`CUDAExecutionProvider`)
- `models/weights/face_landmarker.task` & `models/weights/dinov2_sbi_fp16.onnx` verified.

## 3. Stage 1 ONNX Contract
- **Providers:** `['CUDAExecutionProvider', 'CPUExecutionProvider']`
- **Input:** `face_rgb`, shape `[1, 3, 224, 224]`, `tensor(float16)`
- **Output:** `logits`, shape `[1]`, `tensor(float16)` (raw logits → `sigmoid(logit)` = AI probability)

## 4. Diagnostic Test Results
| Metric | `Ai.mp4` | `datasets/raw_real_videos/000.mp4` |
|---|---|---|
| Dimensions / Source FPS | `720×1280` @ `25.0` fps | `640×480` @ `25.0` fps |
| Effective Sampling FPS | `12.5` fps | `12.5` fps |
| Sampled / Valid Faces / Valid Windows | `60` / `60` (`100%`) / `31` | `60` / `60` (`100%`) / `31` |
| Stage 1 `VISUAL_MODEL_RESULT` (16 preds) | `0.1175` | `0.0594` |
| Stage 2 Coherence / SNR | `0.0472` / `0.5009` | `0.0966` / `0.3136` |
| Stage 2 Estimated BPM / Pulse Score | `96.68` BPM / `0.2513` | `143.55` BPM / `0.1942` |
| Experimental `rppg_ai_prob` | `0.7487` | `0.8058` |
| `EXPERIMENTAL_FUSION_RESULT` | `0.4646` | `0.4699` |
| Mean Frame Processing Time | `71.54 ms` | `16.66 ms` |

## 5. Artifacts Generated
- [phase3_roi_overlay.png](file:///D:/projects/Deepfake%20detection/reports/phase3_roi_overlay.png)
- [phase3_Ai_metrics.json](file:///D:/projects/Deepfake%20detection/reports/phase3_Ai_metrics.json)
- [phase3_real_metrics.json](file:///D:/projects/Deepfake%20detection/reports/phase3_real_metrics.json)
- [phase3_Ai_pulse_trace.png](file:///D:/projects/Deepfake%20detection/reports/phase3_Ai_pulse_trace.png)
- [phase3_real_pulse_trace.png](file:///D:/projects/Deepfake%20detection/reports/phase3_real_pulse_trace.png)

## 6. Known Limitations & Phase 4 Readiness
- `rppg_ai_prob` and `EXPERIMENTAL_FUSION_RESULT` are experimental heuristics, not calibrated probabilities.
- Compressed MP4s (e.g. `000.mp4` C23) attenuate subtle rPPG skin color variations, lowering coherence/SNR.
- Phase 3 modules are self-contained and ready for Phase 4 (`scripts/server.py`) integration upon authorization.
