import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import vision

from inference.rppg_extractor import RPPGExtractor, draw_roi_overlay

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_face_fp16(crop_rgb: np.ndarray) -> np.ndarray:
    img = crop_rgb.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    chw = np.transpose(img, (2, 0, 1))[None, ...]
    return chw.astype(np.float16)


def save_pulse_plot(waveforms: List[List[float]], fs: float, out_path: Path, title: str) -> None:
    t = np.arange(len(waveforms[0])) / max(1.0, fs)
    plt.figure(figsize=(8, 3.2))
    for label, wf in zip(["Forehead", "Left Cheek", "Right Cheek"], waveforms):
        plt.plot(t, wf, label=label, linewidth=1.3)
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Normalized Pulse")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_video(
    video_path: str | Path,
    ort_session: ort.InferenceSession,
    max_frames: int = 60,
    w_visual: float = 0.45,
    w_rppg: float = 0.55,
    overlay_path: Optional[Path] = None,
    pulse_plot_path: Optional[Path] = None,
) -> Dict[str, Any]:
    if abs((w_visual + w_rppg) - 1.0) > 1e-4:
        raise ValueError(f"Fusion weights must sum to 1.0, got {w_visual + w_rppg}")

    in_name = ort_session.get_inputs()[0].name
    out_name = ort_session.get_outputs()[0].name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or np.isnan(src_fps):
        src_fps = 30.0
    target_fps = 15.0
    stride = max(1, int(round(src_fps / target_fps)))
    eff_fps = src_fps / stride
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    decoded_frames = 0
    sampled_frames = 0
    valid_faces = 0
    valid_rois = 0
    valid_windows = 0
    stage1_probs: List[float] = []
    last_rppg: Dict[str, Any] = {"ready": False, "quality": "not_evaluated"}
    rppg_times_ms: List[float] = []
    overlay_saved = False

    with RPPGExtractor(fps=eff_fps, min_frames=30, window_size=45, running_mode=vision.RunningMode.VIDEO) as extractor:
        try:
            while sampled_frames < max_frames:
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break
                decoded_frames += 1
                if (decoded_frames - 1) % stride != 0:
                    continue

                sampled_frames += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ts_ms = int(round((decoded_frames - 1) * 1000.0 / src_fps))

                t0 = time.perf_counter()
                landmarks = extractor.detect_landmarks(frame_rgb, timestamp_ms=ts_ms)
                if landmarks is not None:
                    valid_faces += 1
                    if overlay_path is not None and not overlay_saved:
                        overlay_img = draw_roi_overlay(frame_rgb, landmarks)
                        overlay_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(overlay_path), overlay_img)
                        overlay_saved = True

                    roi_sample = extractor.extract_multi_roi_sample(frame_rgb, landmarks)
                    if roi_sample is not None:
                        valid_rois += 1
                        extractor.update_buffer(roi_sample)
                        res = extractor.evaluate_buffer(fs=eff_fps)
                        if res.get("ready"):
                            valid_windows += 1
                            last_rppg = res

                    if len(stage1_probs) < 16:
                        crop_rgb = extractor.get_face_crop(frame_rgb, landmarks, crop_size=224, margin=1.35)
                        if crop_rgb is not None:
                            inp = preprocess_face_fp16(crop_rgb)
                            logit = float(ort_session.run([out_name], {in_name: inp})[0][0])
                            prob = float(1.0 / (1.0 + np.exp(-logit)))
                            stage1_probs.append(prob)
                rppg_times_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            cap.release()

    if pulse_plot_path is not None and last_rppg.get("ready") and "filtered_waveforms" in last_rppg:
        save_pulse_plot(
            last_rppg["filtered_waveforms"],
            eff_fps,
            pulse_plot_path,
            f"rPPG Filtered Waveforms ({Path(video_path).name})",
        )

    rppg_clean = {k: v for k, v in last_rppg.items() if k != "filtered_waveforms"}
    p_visual = float(np.mean(stage1_probs)) if stage1_probs else None
    p_rppg = rppg_clean.get("rppg_ai_prob") if rppg_clean.get("ready") else None
    p_fused = float(w_visual * p_visual + w_rppg * p_rppg) if (p_visual is not None and p_rppg is not None) else None

    return {
        "video_path": str(video_path),
        "source_fps": round(src_fps, 2),
        "effective_sampling_fps": round(eff_fps, 2),
        "dimensions": [width, height],
        "decoded_frames": decoded_frames,
        "sampled_frames": sampled_frames,
        "valid_faces": valid_faces,
        "face_detection_rate": round(valid_faces / max(1, sampled_frames), 4),
        "valid_rois": valid_rois,
        "valid_windows": valid_windows,
        "VISUAL_MODEL_RESULT": {
            "predictions": len(stage1_probs),
            "mean_ai_prob": round(p_visual, 4) if p_visual is not None else None,
        },
        "RPPG_SIGNAL_QUALITY": rppg_clean,
        "EXPERIMENTAL_FUSION_RESULT": {
            "weights": {"visual": w_visual, "rppg": w_rppg},
            "fused_ai_score": round(p_fused, 4) if p_fused is not None else None,
        },
        "mean_frame_processing_ms": round(float(np.mean(rppg_times_ms)), 2) if rppg_times_ms else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="Ai.mp4")
    parser.add_argument("--real-video", type=str, default=None)
    parser.add_argument("--webcam", action="store_true")
    parser.add_argument("--max-frames", type=int, default=60)
    args = parser.parse_args()

    onnx_path = "models/weights/dinov2_sbi_fp16.onnx"
    sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("ONNX Providers:", sess.get_providers())
    print("ONNX Input:", sess.get_inputs()[0].name, sess.get_inputs()[0].shape, sess.get_inputs()[0].type)
    print("ONNX Output:", sess.get_outputs()[0].name, sess.get_outputs()[0].shape, sess.get_outputs()[0].type)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if Path(args.video).exists():
        ai_res = evaluate_video(
            args.video,
            sess,
            max_frames=args.max_frames,
            overlay_path=reports_dir / "phase3_roi_overlay.png",
            pulse_plot_path=reports_dir / "phase3_Ai_pulse_trace.png",
        )
        (reports_dir / "phase3_Ai_metrics.json").write_text(json.dumps(ai_res, indent=2), encoding="utf-8")
        print("Ai.mp4 Result:", json.dumps(ai_res, indent=2))

    real_path = Path(args.real_video) if args.real_video else next(Path("datasets/raw_real_videos").glob("*.mp4"), None)
    if real_path and real_path.exists():
        real_res = evaluate_video(
            real_path,
            sess,
            max_frames=args.max_frames,
            pulse_plot_path=reports_dir / "phase3_real_pulse_trace.png",
        )
        (reports_dir / "phase3_real_metrics.json").write_text(json.dumps(real_res, indent=2), encoding="utf-8")
        print("Real Video Result:", json.dumps(real_res, indent=2))
    else:
        print("No real video found for comparison.")


if __name__ == "__main__":
    main()
