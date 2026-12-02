from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.signal import butter, filtfilt

FOREHEAD_IDX = [10, 67, 109, 338, 297, 151, 9, 107, 336]
LEFT_CHEEK_IDX = [116, 117, 118, 100, 126, 209, 205, 50, 123]
RIGHT_CHEEK_IDX = [345, 346, 347, 329, 355, 429, 425, 280, 352]

EPS = 1e-6


def extract_roi_rgb(
    frame_rgb: np.ndarray,
    landmarks: Any,
    idx_list: List[int],
) -> Optional[np.ndarray]:
    """Compute mean RGB within the convex hull of the given landmark indices."""
    h, w = frame_rgb.shape[:2]
    pts = np.array(
        [
            [
                np.clip(landmarks[i].x * w, 0, w - 1),
                np.clip(landmarks[i].y * h, 0, h - 1),
            ]
            for i in idx_list
        ],
        dtype=np.int32,
    )
    if len(pts) < 3:
        return None
    hull = cv2.convexHull(pts)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    if cv2.countNonZero(mask) < 10:
        return None
    mean_val = cv2.mean(frame_rgb, mask=mask)[:3]
    rgb = np.array(mean_val, dtype=np.float32)
    if not np.all(np.isfinite(rgb)) or np.any(rgb < 1.0):
        return None
    return rgb


def draw_roi_overlay(frame_rgb: np.ndarray, landmarks: Any) -> np.ndarray:
    """Return a BGR image with Forehead, Left Cheek, and Right Cheek ROIs overlaid."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    overlay = bgr.copy()
    h, w = bgr.shape[:2]
    rois = [
        ("Forehead", FOREHEAD_IDX, (0, 255, 255)),
        ("L_Cheek", LEFT_CHEEK_IDX, (0, 255, 0)),
        ("R_Cheek", RIGHT_CHEEK_IDX, (255, 180, 0)),
    ]
    for name, idxs, color in rois:
        pts = np.array(
            [[np.clip(landmarks[i].x * w, 0, w - 1), np.clip(landmarks[i].y * h, 0, h - 1)] for i in idxs],
            dtype=np.int32,
        )
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(overlay, hull, color)
        cv2.polylines(bgr, [hull], True, color, 2)
        cx, cy = int(hull[:, 0, 0].mean()), int(hull[:, 0, 1].mean())
        cv2.putText(bgr, name, (cx - 25, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.35, bgr, 0.65, 0)


class RPPGExtractor:
    """MediaPipe FaceLandmarker + POS rPPG physiological signal extractor."""

    def __init__(
        self,
        model_path: str = "models/weights/face_landmarker.task",
        fps: float = 15.0,
        min_frames: int = 30,
        window_size: int = 45,
        running_mode: vision.RunningMode = vision.RunningMode.VIDEO,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"FaceLandmarker model not found: {model_path}")
        self.fps = float(fps)
        self.min_frames = int(min_frames)
        self.window_size = int(window_size)
        self.running_mode = running_mode
        self._last_ts_ms = -1
        self.buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def __enter__(self) -> "RPPGExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if hasattr(self, "landmarker") and self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    def detect_landmarks(self, frame_rgb: np.ndarray, timestamp_ms: Optional[int] = None) -> Optional[Any]:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        if self.running_mode == vision.RunningMode.VIDEO:
            if timestamp_ms is None:
                timestamp_ms = self._last_ts_ms + int(round(1000.0 / max(1.0, self.fps)))
            if timestamp_ms <= self._last_ts_ms:
                timestamp_ms = self._last_ts_ms + 1
            self._last_ts_ms = timestamp_ms
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self.landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        return result.face_landmarks[0]

    @staticmethod
    def get_face_crop(
        frame_rgb: np.ndarray, landmarks: Any, crop_size: int = 224, margin: float = 1.35
    ) -> Optional[np.ndarray]:
        h, w = frame_rgb.shape[:2]
        pts = np.array([[p.x * w, p.y * h] for p in landmarks], dtype=np.float32)
        min_x, min_y = pts.min(axis=0)
        max_x, max_y = pts.max(axis=0)
        cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
        half = max(max_x - min_x, max_y - min_y) * 0.5 * margin
        x1, y1 = max(0, int(np.floor(cx - half))), max(0, int(np.floor(cy - half)))
        x2, y2 = min(w, int(np.ceil(cx + half))), min(h, int(np.ceil(cy + half)))
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame_rgb[y1:y2, x1:x2]
        return cv2.resize(crop, (crop_size, crop_size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def extract_multi_roi_sample(frame_rgb: np.ndarray, landmarks: Any) -> Optional[np.ndarray]:
        fh = extract_roi_rgb(frame_rgb, landmarks, FOREHEAD_IDX)
        lc = extract_roi_rgb(frame_rgb, landmarks, LEFT_CHEEK_IDX)
        rc = extract_roi_rgb(frame_rgb, landmarks, RIGHT_CHEEK_IDX)
        if fh is None or lc is None or rc is None:
            return None
        return np.stack([fh, lc, rc], axis=0)

    def update_buffer(self, roi_sample: Optional[np.ndarray]) -> None:
        if roi_sample is not None and roi_sample.shape == (3, 3) and np.all(np.isfinite(roi_sample)):
            self.buffer.append(roi_sample)

    def evaluate_buffer(
        self, roi_traces: Optional[np.ndarray] = None, fs: Optional[float] = None
    ) -> Dict[str, Any]:
        sample_rate = float(fs if fs is not None else self.fps)
        if roi_traces is None:
            if len(self.buffer) < self.min_frames:
                return {"ready": False, "frames": len(self.buffer), "quality": "insufficient_frames"}
            traces = np.stack(list(self.buffer), axis=0)
        else:
            traces = np.asarray(roi_traces, dtype=np.float32)
            if traces.shape[0] < self.min_frames:
                return {"ready": False, "frames": int(traces.shape[0]), "quality": "insufficient_frames"}

        if sample_rate <= 6.0:
            return {"ready": False, "frames": int(traces.shape[0]), "quality": "invalid_sample_rate"}

        b, a = butter(2, [0.8, 3.0], btype="bandpass", fs=sample_rate, output="ba")
        filtered_rois: List[np.ndarray] = []

        for r_idx in range(3):
            rgb = traces[:, r_idx, :]
            mean_rgb = rgb.mean(axis=0, keepdims=True)
            if np.any(mean_rgb < 1.0) or not np.all(np.isfinite(mean_rgb)):
                return {"ready": False, "frames": int(traces.shape[0]), "quality": "invalid_roi_mean"}

            c_norm = (rgb / (mean_rgb + EPS)) - 1.0
            s1 = c_norm[:, 1] - c_norm[:, 2]
            s2 = -2.0 * c_norm[:, 0] + c_norm[:, 1] + c_norm[:, 2]
            std_s2 = float(np.std(s2))
            if std_s2 < EPS:
                return {"ready": False, "frames": int(traces.shape[0]), "quality": "zero_variance_signal"}

            alpha = float(np.std(s1)) / (std_s2 + EPS)
            pulse = s1 + alpha * s2
            if len(pulse) <= 9:
                return {"ready": False, "frames": int(traces.shape[0]), "quality": "trace_too_short_for_filter"}

            filt = filtfilt(b, a, pulse)
            if not np.all(np.isfinite(filt)) or np.std(filt) < EPS:
                return {"ready": False, "frames": int(traces.shape[0]), "quality": "invalid_filtered_signal"}
            filtered_rois.append((filt - np.mean(filt)) / (np.std(filt) + EPS))

        def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
            c = float(np.corrcoef(x, y)[0, 1])
            return 0.0 if np.isnan(c) else c

        c_fl = safe_corr(filtered_rois[0], filtered_rois[1])
        c_fr = safe_corr(filtered_rois[0], filtered_rois[2])
        c_lr = safe_corr(filtered_rois[1], filtered_rois[2])
        coherence = float(np.clip(np.mean([max(0.0, c_fl), max(0.0, c_fr), max(0.0, c_lr)]), 0.0, 1.0))

        mean_wave = np.mean(filtered_rois, axis=0)
        n_fft = max(256, int(2 ** np.ceil(np.log2(len(mean_wave) * 4))))
        win = np.hanning(len(mean_wave))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        psd = np.abs(np.fft.rfft(mean_wave * win, n=n_fft)) ** 2

        band_mask = (freqs >= 0.8) & (freqs <= 3.0)
        band_psd = psd[band_mask]
        band_freqs = freqs[band_mask]
        total_band_power = float(np.sum(band_psd))
        if total_band_power < EPS:
            return {"ready": False, "frames": int(traces.shape[0]), "quality": "negligible_cardiac_power"}

        peak_idx = int(np.argmax(band_psd))
        dom_freq = float(band_freqs[peak_idx])
        peak_mask = (band_freqs >= dom_freq - 0.15) & (band_freqs <= dom_freq + 0.15)
        peak_power = float(np.sum(band_psd[peak_mask]))
        snr = float(np.clip(peak_power / (total_band_power + EPS), 0.0, 1.0))

        pulse_score = float(np.clip(0.55 * coherence + 0.45 * snr, 0.0, 1.0))
        # Experimental heuristic score (not a calibrated probability)
        rppg_ai_prob = float(np.clip(1.0 - pulse_score, 0.0, 1.0))

        return {
            "ready": True,
            "frames": int(traces.shape[0]),
            "coherence": round(coherence, 4),
            "correlations": {
                "forehead_left": round(c_fl, 4),
                "forehead_right": round(c_fr, 4),
                "left_right": round(c_lr, 4),
            },
            "snr": round(snr, 4),
            "pulse_score": round(pulse_score, 4),
            "estimated_bpm": round(dom_freq * 60.0, 2),
            "rppg_ai_prob": round(rppg_ai_prob, 4),
            "quality": "valid",
            "filtered_waveforms": [w.tolist() for w in filtered_rois],
        }
