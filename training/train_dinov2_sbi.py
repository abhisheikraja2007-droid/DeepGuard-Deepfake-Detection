import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from models.dinov2_lora import DINOv2DeepfakeDetector
from preprocessing.sbi_dataset import SBIDeepfakeDataset


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int = 0,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.inference_mode():
        for step, (imgs, targets) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            smooth_targets = targets * 0.90 + 0.05

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                loss = criterion(logits, smooth_targets)

            bs = imgs.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(targets.cpu().numpy())

            if max_batches > 0 and (step + 1) >= max_batches:
                break

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets).astype(int)
    y_pred = (y_prob >= 0.5).astype(int)

    val_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "val_loss": val_loss,
        "val_auc": auc,
        "val_acc": acc,
        "val_precision": float(prec),
        "val_recall": float(rec),
        "val_f1": float(f1),
        "confusion_matrix": cm,
    }


def train(smoke_test: bool = False) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda:0")

    epochs = 1 if smoke_test else 12
    batch_size = 32
    num_workers = 6
    lr = 1e-4
    weight_decay = 1e-2

    train_ds = SBIDeepfakeDataset("datasets/splits/train_manifest.csv", input_size=224, is_train=True)
    val_ds = SBIDeepfakeDataset("datasets/splits/val_manifest.csv", input_size=224, is_train=False, seed=42)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=False,
    )

    model = DINOv2DeepfakeDetector(pretrained=True).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.BCEWithLogitsLoss()

    weights_dir = Path("models/weights")
    reports_dir = Path("reports")
    weights_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    best_auc = -1.0
    best_epoch = 0
    history: List[Dict[str, object]] = []
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for step, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            smooth_targets = targets * 0.90 + 0.05

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
                loss = criterion(logits, smooth_targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            bs = imgs.size(0)
            running_loss += float(loss.item()) * bs
            seen_samples += bs

            if smoke_test and (step + 1) >= 3:
                break

        scheduler.step()
        train_loss = running_loss / max(1, seen_samples)
        val_metrics = evaluate(model, val_loader, criterion, device, max_batches=2 if smoke_test else 0)
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
        ep_sec = time.perf_counter() - t_ep0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["val_loss"], 5),
            "val_auc": round(val_metrics["val_auc"], 5) if not np.isnan(val_metrics["val_auc"]) else None,
            "val_acc": round(val_metrics["val_acc"], 5),
            "val_precision": round(val_metrics["val_precision"], 5),
            "val_recall": round(val_metrics["val_recall"], 5),
            "val_f1": round(val_metrics["val_f1"], 5),
            "lr": cur_lr,
            "peak_vram_gb": round(peak_vram_gb, 4),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{epochs:02d}\n"
            f"Train Loss: {row['train_loss']:.5f}\n"
            f"Validation Loss: {row['val_loss']:.5f}\n"
            f"Validation AUC: {row['val_auc']}\n"
            f"Validation Accuracy: {row['val_acc']:.5f}\n"
            f"Validation Precision: {row['val_precision']:.5f}\n"
            f"Validation Recall: {row['val_recall']:.5f}\n"
            f"Validation F1: {row['val_f1']:.5f}\n"
            f"Learning Rate: {cur_lr:.2e}\n"
            f"Peak VRAM: {row['peak_vram_gb']:.4f} GB\n"
            f"Epoch Duration: {row['epoch_sec']:.2f} s\n",
            flush=True,
        )

        if smoke_test:
            tmp_ckpt = weights_dir / "_smoke_test.pt"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict()}, tmp_ckpt)
            loaded = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
            assert "model_state_dict" in loaded
            tmp_ckpt.unlink()
            print("Smoke test passed and temporary checkpoint cleaned up.")
            return

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "val_auc": val_metrics["val_auc"],
            "val_acc": val_metrics["val_acc"],
            "val_loss": val_metrics["val_loss"],
            "precision_mode": "bfloat16",
            "seed": 42,
            "config": {"batch_size": batch_size, "lr": lr, "weight_decay": weight_decay, "epochs": epochs},
        }
        torch.save(ckpt, weights_dir / "dinov2_vitb14_sbi_last.pt")

        cur_auc = val_metrics["val_auc"] if not np.isnan(val_metrics["val_auc"]) else -1.0
        if cur_auc > best_auc:
            best_auc = cur_auc
            best_epoch = epoch
            torch.save(ckpt, weights_dir / "dinov2_vitb14_sbi_best.pt")

    total_sec = time.perf_counter() - train_start
    (weights_dir / "dinov2_sbi_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    with open(reports_dir / "phase2_training_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    summary = (
        f"Best Epoch: {best_epoch}\n"
        f"Best Validation AUC: {best_auc:.5f}\n"
        f"Total Training Duration: {total_sec:.2f} s\n"
    )
    (reports_dir / "phase2_training_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(smoke_test=args.smoke_test)
