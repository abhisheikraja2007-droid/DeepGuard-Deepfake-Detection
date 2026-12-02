# DeepGuard Phase 1 — Production Dataset Acquisition & Verification Report

## 1. Dataset Source & Download
- **Repository:** `bitmind/FaceForensicsC23` (`repo_type="dataset"`)
- **Method:** HTTP byte-range stream extraction via `remotezip` from `FaceForensics++_C23.zip` (`FaceForensics++_C23/real/*.mp4` only)
- **Monolithic ZIP Excluded:** Yes (`FaceForensics++_C23.zip` was never downloaded to disk)
- **Downloaded Videos:** `1,000` `.mp4` files (`1.804 GB` total, `0` zero-byte files)

## 2. Face & Landmark Extraction (`extract_real_faces.py`)
- **Videos Discovered / Processed:** `1,000` / `1,000`
- **Frames Sampled / Decoded:** `16,000` / `16,000`
- **Faces Detected:** `15,173` (`827` rejected due to no face / <478 landmarks)
- **Crops Saved (`384×384` PNG):** `15,173`
- **Landmarks Saved (`478×2` float32 `.npy`):** `15,173`

## 3. Identity-Disjoint Manifests (Gate A)
- **Train Manifest:** `12,905` samples, `826` unique `subject_id`s ([train_manifest.csv](file:///D:/projects/Deepfake%20detection/datasets/splits/train_manifest.csv))
- **Validation Manifest:** `2,268` samples, `146` unique `subject_id`s ([val_manifest.csv](file:///D:/projects/Deepfake%20detection/datasets/splits/val_manifest.csv))
- **Subject Overlap:** `0` (**PASS**)

## 4. SBI Visual & DataLoader Verification (Gates B & C)
- **Preview Grid:** [sbi_preview_grid.png](file:///D:/projects/Deepfake%20detection/datasets/splits/sbi_preview_grid.png) (**PASS**)
- **DataLoader (`batch_size=32, num_workers=4`):**
  - First batch (worker spawn): `20,842.57 ms`
  - Steady-state mean: `219.93 ms/batch` (`145.5 samples/s`) — **WARNING** (exceeds `< 40 ms` target due to CPU-bound PNG decoding and on-the-fly SBI synthesis)
- **Quality Report:** [dataset_quality_report.json](file:///D:/projects/Deepfake%20detection/datasets/splits/dataset_quality_report.json)

## 5. Phase 2 Readiness
- Production manifests and extracted faces are ready.
- **Note:** `models/dinov2_lora.py`, `training/train_dinov2_sbi.py`, and `training/export_onnx.py` are not yet implemented (Phase 2).
