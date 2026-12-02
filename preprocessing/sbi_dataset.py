import csv
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_EYE_IDX = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173,
    157, 158, 159, 160, 161, 246,
]
RIGHT_EYE_IDX = [
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
]
MOUTH_IDX = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

MORPH_KERNELS = [3, 5, 9, 13]
BLUR_KERNELS = [11, 21, 31, 45]


class SBIDeepfakeDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str | Path = "datasets/splits/train_manifest.csv",
        input_size: int = 224,
        is_train: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.manifest_path = Path(manifest_csv)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.samples = list(csv.DictReader(f))

        if not self.samples:
            raise ValueError(f"Manifest is empty: {self.manifest_path}")

        self.input_size = input_size
        self.is_train = is_train
        self.base_seed = seed
        self.stats: Dict[str, int] = {
            "real_count": 0,
            "fake_count": 0,
            "alpha_count": 0,
            "poisson_count": 0,
            "poisson_failed": 0,
            "invalid_masks": 0,
        }

        if is_train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.OneOf([
                    A.ImageCompression(quality_range=(45, 85), p=1.0),
                    A.Downscale(scale_range=(0.55, 0.85), p=1.0),
                ], p=0.75),
                A.GaussNoise(std_range=(0.01, 0.04), p=0.35),
                A.Resize(input_size, input_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(input_size, input_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def _get_rng(self, idx: int) -> np.random.Generator:
        if self.base_seed is not None:
            return np.random.default_rng(self.base_seed + idx)
        return np.random.default_rng()

    def _build_facial_mask(
        self, h: int, w: int, landmarks: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        if landmarks.ndim != 2 or landmarks.shape[0] < 468 or landmarks.shape[1] != 2:
            raise ValueError(f"Invalid landmarks shape: {landmarks.shape}")

        mask = np.zeros((h, w), dtype=np.float32)
        mode = rng.choice(["full_face", "inner_face", "lower_face"])

        oval_pts = landmarks[FACE_OVAL_IDX].astype(np.float32)
        center = oval_pts.mean(axis=0)

        if mode == "inner_face":
            scale = rng.uniform(0.75, 0.90)
            oval_pts = center + (oval_pts - center) * scale
        elif mode == "lower_face":
            y_mid = center[1]
            oval_pts = oval_pts[oval_pts[:, 1] >= y_mid - 0.05 * h]
            if len(oval_pts) < 3:
                oval_pts = landmarks[FACE_OVAL_IDX].astype(np.float32)
        else:
            scale = rng.uniform(0.92, 1.02)
            oval_pts = center + (oval_pts - center) * scale

        hull = cv2.convexHull(np.round(oval_pts).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1.0)

        if mode != "lower_face" and rng.random() < 0.35:
            for eye_idx in (LEFT_EYE_IDX, RIGHT_EYE_IDX):
                eye_hull = cv2.convexHull(np.round(landmarks[eye_idx]).astype(np.int32))
                cv2.fillConvexPoly(mask, eye_hull, 0.0)

        if mode == "inner_face" and rng.random() < 0.25:
            mouth_hull = cv2.convexHull(np.round(landmarks[MOUTH_IDX]).astype(np.int32))
            cv2.fillConvexPoly(mask, mouth_hull, 0.0)

        k_morph = int(rng.choice(MORPH_KERNELS))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))
        if rng.random() < 0.5:
            mask = cv2.erode(mask, kernel, iterations=1)
        else:
            mask = cv2.dilate(mask, kernel, iterations=1)

        k_blur = int(rng.choice(BLUR_KERNELS))
        mask = cv2.GaussianBlur(mask, (k_blur, k_blur), 0)
        return np.clip(mask, 0.0, 1.0).astype(np.float32)

    def _photometric_shift(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = img_rgb.astype(np.float32)
        rgb_gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        rgb_bias = rng.uniform(-12.0, 12.0, size=(1, 1, 3)).astype(np.float32)
        out = np.clip(out * rgb_gain + rgb_bias, 0, 255).astype(np.uint8)

        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.uniform(-6.0, 6.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.82, 1.18), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.88, 1.12), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def _spatial_warp(self, img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        angle = rng.uniform(-4.5, 4.5)
        scale = rng.uniform(0.95, 1.05)
        tx = rng.uniform(-0.03, 0.03) * w
        ty = rng.uniform(-0.03, 0.03) * h

        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        warped = cv2.warpAffine(
            img_rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )

        if rng.random() < 0.5:
            dx = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (31, 31), 0) * 6.0
            dy = cv2.GaussianBlur(rng.uniform(-1.0, 1.0, (h, w)).astype(np.float32), (31, 31), 0) * 6.0
            grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            warped = cv2.remap(
                warped,
                grid_x + dx,
                grid_y + dy,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        return warped

    def _synthesize_sbi(
        self, img_rgb: np.ndarray, landmarks: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        h, w = img_rgb.shape[:2]
        mask = self._build_facial_mask(h, w, landmarks, rng)
        if mask.max() < 0.05:
            self.stats["invalid_masks"] += 1
            return img_rgb

        src = self._photometric_shift(img_rgb, rng)
        src = self._spatial_warp(src, rng)

        use_poisson = rng.random() < 0.20
        if use_poisson:
            bin_mask = (mask > 0.25).astype(np.uint8) * 255
            ys, xs = np.where(bin_mask > 0)
            if len(xs) > 16:
                cx = int((xs.min() + xs.max()) // 2)
                cy = int((ys.min() + ys.max()) // 2)
                try:
                    blended = cv2.seamlessClone(src, img_rgb, bin_mask, (cx, cy), cv2.NORMAL_CLONE)
                    self.stats["poisson_count"] += 1
                    return blended
                except cv2.error:
                    self.stats["poisson_failed"] += 1

        alpha = mask[..., None]
        blended = (alpha * src.astype(np.float32) + (1.0 - alpha) * img_rgb.astype(np.float32))
        self.stats["alpha_count"] += 1
        return np.clip(blended, 0, 255).astype(np.uint8)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.samples[idx]
        img_bgr = cv2.imread(row["image_path"])
        if img_bgr is None:
            raise IOError(f"Failed to read image: {row['image_path']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        landmarks = np.load(row["landmark_path"])
        rng = self._get_rng(idx)

        is_fake = bool(rng.random() < 0.5)
        if is_fake:
            img_out = self._synthesize_sbi(img_rgb, landmarks, rng)
            label = 1.0
            self.stats["fake_count"] += 1
        else:
            img_out = img_rgb
            label = 0.0
            self.stats["real_count"] += 1

        augmented = self.transform(image=img_out)
        tensor_img = augmented["image"]
        tensor_label = torch.tensor(label, dtype=torch.float32)
        return tensor_img, tensor_label
