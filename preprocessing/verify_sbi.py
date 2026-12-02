import json
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from preprocessing.sbi_dataset import SBIDeepfakeDataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def gate_a_identity_leakage(
    train_csv: Path = Path("datasets/splits/train_manifest.csv"),
    val_csv: Path = Path("datasets/splits/val_manifest.csv"),
) -> Dict[str, object]:
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv) if val_csv.exists() else pd.DataFrame(columns=["subject_id"])

    train_ids = set(train_df["subject_id"].astype(str))
    val_ids = set(val_df["subject_id"].astype(str))
    overlap = train_ids.intersection(val_ids)

    print(f"[GATE A] Train samples: {len(train_df)} | Unique IDs: {len(train_ids)}")
    print(f"[GATE A] Val samples:   {len(val_df)} | Unique IDs: {len(val_ids)}")
    print(f"[GATE A] Overlap count: {len(overlap)}")
    assert len(overlap) == 0, f"Identity leakage detected: {overlap}"

    return {
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "train_identities": len(train_ids),
        "val_identities": len(val_ids),
        "overlap_count": len(overlap),
        "status": "PASS",
    }


def denormalize_to_bgr(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = np.clip((img * STD + MEAN) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def gate_b_visual_grid(
    dataset: SBIDeepfakeDataset,
    out_path: Path = Path("datasets/splits/sbi_preview_grid.png"),
) -> Dict[str, object]:
    tiles = []
    for i in range(16):
        idx = i % len(dataset)
        img_t, label_t = dataset[idx]
        bgr = denormalize_to_bgr(img_t)
        is_fake = float(label_t.item()) >= 0.5
        text = "SBI FAKE" if is_fake else "REAL"
        color = (0, 60, 255) if is_fake else (0, 220, 80)
        cv2.rectangle(bgr, (0, 0), (130, 28), (0, 0, 0), -1)
        cv2.putText(bgr, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        tiles.append(bgr)

    rows = [np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(4)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"[GATE B] Saved 4x4 SBI preview grid to {out_path}")
    return {"preview_path": out_path.as_posix(), "exists": out_path.exists(), "status": "PASS"}


def gate_c_throughput(
    dataset: SBIDeepfakeDataset,
    batch_size: int = 32,
    num_workers: int = 4,
) -> Dict[str, object]:
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    batch_times_ms = []
    t_start = time.perf_counter()
    for step, (imgs, labels) in enumerate(loader):
        t_end = time.perf_counter()
        batch_times_ms.append((t_end - t_start) * 1000.0)
        t_start = time.perf_counter()
        if step >= 15:
            break

    first_ms = batch_times_ms[0] if batch_times_ms else None
    steady_ms = batch_times_ms[1:] if len(batch_times_ms) > 1 else batch_times_ms
    mean_steady_ms = float(np.mean(steady_ms)) if steady_ms else None
    effective_bs = min(batch_size, len(dataset))
    samples_per_sec = (effective_bs * 1000.0 / mean_steady_ms) if mean_steady_ms else None

    print(
        f"[GATE C] workers={num_workers} | first_batch={first_ms:.2f} ms | "
        f"steady_mean={mean_steady_ms:.2f} ms | throughput={samples_per_sec:.1f} samples/s"
    )
    return {
        "batch_size": effective_bs,
        "num_workers": num_workers,
        "first_batch_ms": round(first_ms, 2) if first_ms else None,
        "steady_mean_ms": round(mean_steady_ms, 2) if mean_steady_ms else None,
        "samples_per_second": round(samples_per_sec, 1) if samples_per_sec else None,
        "status": "PASS" if (mean_steady_ms is not None and mean_steady_ms < 40.0) else "WARNING",
    }


def main() -> None:
    gate_a = gate_a_identity_leakage()
    dataset = SBIDeepfakeDataset("datasets/splits/train_manifest.csv", input_size=224, is_train=True, seed=42)
    gate_b = gate_b_visual_grid(dataset)
    gate_c = gate_c_throughput(dataset, batch_size=32, num_workers=4)

    report = {
        "gate_a_identity_leakage": gate_a,
        "gate_b_visual_grid": gate_b,
        "gate_c_throughput": gate_c,
        "sbi_stats": dataset.stats,
    }
    Path("datasets/splits/dataset_quality_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("Verification complete. Report saved to datasets/splits/dataset_quality_report.json")


if __name__ == "__main__":
    main()
