import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.model_selection import GroupShuffleSplit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def infer_subject_id(video_path: Path, raw_root: Path) -> str:
    rel = video_path.relative_to(raw_root)
    if len(rel.parts) > 1:
        return rel.parts[0]
    stem = video_path.stem
    if "_" in stem:
        return stem.split("_")[0]
    return stem


def extract_real_faces(
    raw_videos_dir: Path = Path("datasets/raw_real_videos"),
    crops_dir: Path = Path("datasets/extracted_faces/crops"),
    landmarks_dir: Path = Path("datasets/extracted_faces/landmarks"),
    splits_dir: Path = Path("datasets/splits"),
    model_path: Path = Path("models/weights/face_landmarker.task"),
    crop_size: int = 384,
    frames_per_video: int = 16,
    detection_confidence: float = 0.6,
    face_margin: float = 1.35,
    val_fraction: float = 0.15,
    split_seed: int = 42,
) -> Dict[str, int]:
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"FaceLandmarker model not found or empty: {model_path}")

    raw_videos_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    landmarks_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in raw_videos_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    stats = {
        "videos_discovered": len(videos),
        "videos_processed": 0,
        "frames_sampled": 0,
        "frames_decoded": 0,
        "faces_detected": 0,
        "faces_rejected": 0,
        "crops_saved": 0,
        "landmarks_saved": 0,
    }

    if not videos:
        logger.warning("No videos found in %s", raw_videos_dir)
        return stats

    logger.warning(
        "Using conservative subject_id grouping (parent directory or filename prefix). "
        "Verify identity metadata if multiple videos share a subject."
    )

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=detection_confidence,
        min_face_presence_confidence=detection_confidence,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )

    records: List[Dict[str, str]] = []
    seen_ids = set()

    landmarker = vision.FaceLandmarker.create_from_options(options)
    try:
        for video_path in videos:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                logger.warning("Failed to open video: %s", video_path)
                continue

            try:
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames <= 0:
                    logger.warning("Empty or unreadable video: %s", video_path)
                    continue

                num_to_sample = min(frames_per_video, total_frames)
                indices = np.linspace(0, total_frames - 1, num_to_sample, dtype=int)
                subject_id = infer_subject_id(video_path, raw_videos_dir)
                stats["videos_processed"] += 1

                for frame_idx in indices:
                    stats["frames_sampled"] += 1
                    sample_id = f"{video_path.stem}_f{int(frame_idx):04d}"
                    if sample_id in seen_ids:
                        continue

                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
                    ret, frame_bgr = cap.read()
                    if not ret or frame_bgr is None:
                        continue
                    stats["frames_decoded"] += 1

                    h, w = frame_bgr.shape[:2]
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                    result = landmarker.detect(mp_image)

                    if not result.face_landmarks:
                        stats["faces_rejected"] += 1
                        continue

                    landmarks = result.face_landmarks[0]
                    if len(landmarks) != 478:
                        stats["faces_rejected"] += 1
                        continue

                    stats["faces_detected"] += 1
                    pts = np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)

                    min_x, min_y = pts.min(axis=0)
                    max_x, max_y = pts.max(axis=0)
                    cx = (min_x + max_x) * 0.5
                    cy = (min_y + max_y) * 0.5
                    half_size = max(max_x - min_x, max_y - min_y) * 0.5 * face_margin

                    x1 = max(0, int(np.floor(cx - half_size)))
                    y1 = max(0, int(np.floor(cy - half_size)))
                    x2 = min(w, int(np.ceil(cx + half_size)))
                    y2 = min(h, int(np.ceil(cy + half_size)))

                    if x2 <= x1 or y2 <= y1:
                        stats["faces_rejected"] += 1
                        continue

                    crop_bgr = frame_bgr[y1:y2, x1:x2]
                    crop_resized = cv2.resize(crop_bgr, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

                    scale_x = crop_size / float(x2 - x1)
                    scale_y = crop_size / float(y2 - y1)
                    crop_pts = np.empty_like(pts, dtype=np.float32)
                    crop_pts[:, 0] = (pts[:, 0] - x1) * scale_x
                    crop_pts[:, 1] = (pts[:, 1] - y1) * scale_y

                    crop_path = crops_dir / f"{sample_id}.png"
                    lm_path = landmarks_dir / f"{sample_id}.npy"

                    if not crop_path.exists():
                        if not cv2.imwrite(str(crop_path), crop_resized):
                            continue
                    if not lm_path.exists():
                        np.save(str(lm_path), crop_pts)

                    if crop_path.exists() and lm_path.exists():
                        stats["crops_saved"] += 1
                        stats["landmarks_saved"] += 1
                        seen_ids.add(sample_id)
                        records.append({
                            "sample_id": sample_id,
                            "subject_id": subject_id,
                            "image_path": crop_path.as_posix(),
                            "landmark_path": lm_path.as_posix(),
                        })
            finally:
                cap.release()
    finally:
        landmarker.close()

    if not records:
        logger.warning("No valid face crops extracted.")
        return stats

    groups = [r["subject_id"] for r in records]
    unique_groups = set(groups)
    if len(unique_groups) < 2:
        logger.warning("Fewer than 2 unique identities (%d); assigning all to train.", len(unique_groups))
        train_records = records
        val_records = []
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=split_seed)
        train_idx, val_idx = next(gss.split(records, groups=groups))
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

    fieldnames = ["sample_id", "subject_id", "image_path", "landmark_path"]
    for name, subset in [("train_manifest.csv", train_records), ("val_manifest.csv", val_records)]:
        with open(splits_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(subset)

    logger.info("Extraction complete: %s", json.dumps(stats))
    return stats


if __name__ == "__main__":
    extract_real_faces()
