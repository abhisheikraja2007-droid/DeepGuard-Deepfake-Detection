import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import vision

from inference.rppg_extractor import RPPGExtractor
from scripts.server import (
    LANDMARKER_PATH,
    MEAN,
    ONNX_MODEL_PATH,
    STD,
    fuse_stage1_and_rppg,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _predict_onnx(sess: ort.InferenceSession, in_name: str, out_name: str, crop_rgb: np.ndarray) -> float:
    if crop_rgb.shape[:2] != (224, 224):
        crop_rgb = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    img = (crop_rgb.astype(np.float32) / 255.0 - MEAN) / STD
    inp = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float16)
    logit = float(sess.run([out_name], {in_name: inp})[0][0])
    return float(1.0 / (1.0 + np.exp(-logit)))


def analyze_image(path: Path, sess: ort.InferenceSession, in_name: str, out_name: str) -> Dict[str, Any]:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise IOError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with RPPGExtractor(model_path=str(LANDMARKER_PATH), running_mode=vision.RunningMode.IMAGE) as ext:
        lm = ext.detect_landmarks(rgb)
        if lm is None:
            return {"input": str(path), "type": "image", "verdict": "NO_FACE", "ai_probability": None}
        crop = ext.get_face_crop(rgb, lm, crop_size=224, margin=1.35)
        if crop is None:
            return {"input": str(path), "type": "image", "verdict": "NO_FACE", "ai_probability": None}
        prob = _predict_onnx(sess, in_name, out_name, crop)
    return {
        "input": str(path),
        "type": "image",
        "stage1_ai_prob": round(prob, 4),
        "verdict": "AI" if prob >= 0.5 else "REAL",
    }


def analyze_video(
    path: Path, sess: ort.InferenceSession, in_name: str, out_name: str, max_frames: int = 60
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(src_fps / 15.0)))
    eff_fps = src_fps / stride
    stage1_probs: List[float] = []
    last_rppg: Dict[str, Any] = {"ready": False}

    with RPPGExtractor(
        model_path=str(LANDMARKER_PATH), fps=eff_fps, min_frames=30, window_size=45, running_mode=vision.RunningMode.VIDEO
    ) as ext:
        try:
            decoded, sampled = 0, 0
            while sampled < max_frames:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                decoded += 1
                if (decoded - 1) % stride != 0:
                    continue
                sampled += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ms = int(round((decoded - 1) * 1000.0 / src_fps))
                lm = ext.detect_landmarks(rgb, timestamp_ms=ts_ms)
                if lm is not None:
                    roi = ext.extract_multi_roi_sample(rgb, lm)
                    if roi is not None:
                        ext.update_buffer(roi)
                        res = ext.evaluate_buffer(fs=eff_fps)
                        if res.get("ready"):
                            last_rppg = {k: v for k, v in res.items() if k != "filtered_waveforms"}
                    if len(stage1_probs) < 16:
                        crop = ext.get_face_crop(rgb, lm, crop_size=224, margin=1.35)
                        if crop is not None:
                            stage1_probs.append(_predict_onnx(sess, in_name, out_name, crop))
        finally:
            cap.release()

    if not stage1_probs:
        return {"input": str(path), "type": "video", "verdict": "INCONCLUSIVE", "stage2_available": False}

    p_vis = float(np.mean(stage1_probs))
    if last_rppg.get("ready"):
        fused = fuse_stage1_and_rppg(p_vis, last_rppg)
        p_final = fused["fused_ai_probability"]
        rule = fused["fusion_rule"]
        s2 = True
    else:
        p_final = p_vis
        rule = "visual_only_fallback"
        s2 = False

    return {
        "input": str(path),
        "type": "video",
        "stage1_ai_prob": round(p_vis, 4),
        "stage2_available": s2,
        "rppg_coherence": last_rppg.get("coherence"),
        "rppg_ai_prob": last_rppg.get("rppg_ai_prob"),
        "fusion_rule": rule,
        "final_ai_prob": round(p_final, 4),
        "verdict": "AI" if p_final >= 0.5 else "REAL",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepGuard v2.0 Two-Stage Hybrid CLI")
    parser.add_argument("input", type=str, help="Path to image or video file")
    parser.add_argument("--max-frames", type=int, default=60, help="Max sampled video frames")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    target = Path(args.input)
    if not target.exists():
        raise FileNotFoundError(f"Input not found: {target}")
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found: {ONNX_MODEL_PATH}")
    if not LANDMARKER_PATH.exists():
        raise FileNotFoundError(f"FaceLandmarker asset not found: {LANDMARKER_PATH}")

    sess = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    active_ep = sess.get_providers()[0]

    ext = target.suffix.lower()
    if ext in IMAGE_EXTS:
        res = analyze_image(target, sess, in_name, out_name)
    elif ext in VIDEO_EXTS:
        res = analyze_video(target, sess, in_name, out_name, max_frames=args.max_frames)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    res["onnx_provider"] = active_ep

    if args.json:
        print(json.dumps(res, indent=2))
        return

    print("DeepGuard v2.0")
    print("-" * 30)
    print(f"Input: {res['input']}")
    print(f"ONNX Provider: {active_ep}")
    print(f"Stage 1: Visual Forensics -> AI Probability: {res.get('stage1_ai_prob')}")
    if res["type"] == "video":
        print(
            f"Stage 2: Physiological Verification -> Coherence: {res.get('rppg_coherence')} | "
            f"rPPG AI Prob: {res.get('rppg_ai_prob')}"
        )
        print(f"Fusion Strategy: {res.get('fusion_rule')}")
    print(f"Final Verdict: {res['verdict']}")


if __name__ == "__main__":
    main()
