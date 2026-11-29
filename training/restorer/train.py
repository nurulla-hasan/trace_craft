"""Train `SPANVectorRestorer` (Phase 2 Custom Vector-Clean 4x Restorer).

Supports:
  - Fresh training from `--data-dir` (`train/hr` with on-the-fly realistic JPEG degradation + `val/hr`,`val/lr`)
  - Fine-tuning from an existing checkpoint via `--init-from best.pt` (e.g. when adding new user SVGs/PNGs!)
  - Resuming interrupted runs via `--resume last.pt`
  - Auto-exporting verified ONNX weights via `--auto-export vector_restorer_x4.onnx`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from dataset_gen import degrade_hr_to_lr
from export_onnx import export_checkpoint_to_onnx
from losses import VectorCleanLoss
from model import build_model


def _load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() * (1.0 / 255.0)


def _seed_worker(worker_id: int) -> None:
    """Give each forked DataLoader worker a distinct Python/NumPy RNG seed."""
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is not None:
        seed = worker_info.seed % (2**32)
        if hasattr(worker_info.dataset, "rng"):
            worker_info.dataset.rng = random.Random(seed)
        np.random.seed(seed)


class VectorTrainDataset(Dataset):
    """On-the-fly random crop + geometric/channel augmentation + fresh JPEG degradation."""

    def __init__(self, hr_dir: str, patch_lr: int = 64, scale: int = 4, seed: int = 42) -> None:
        self.paths = sorted(
            str(p) for p in Path(hr_dir).glob("*.png")
        )
        if not self.paths:
            raise RuntimeError(f"No PNG training images found in {hr_dir}")
        self.patch_lr = int(patch_lr)
        self.scale = int(scale)
        self.patch_hr = self.patch_lr * self.scale
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hr = _load_rgb(self.paths[idx])
        H, W = hr.shape[:2]
        ps = self.patch_hr
        if H < ps or W < ps:
            hr = cv2.resize(hr, (max(W, ps), max(H, ps)), interpolation=cv2.INTER_NEAREST)
            H, W = hr.shape[:2]

        y0 = self.rng.randint(0, H - ps) if H > ps else 0
        x0 = self.rng.randint(0, W - ps) if W > ps else 0
        patch_hr = hr[y0:y0 + ps, x0:x0 + ps].copy()

        # Geometric augmentation (rot90 + flips)
        k_rot = self.rng.randrange(4)
        if k_rot:
            patch_hr = np.rot90(patch_hr, k=k_rot).copy()
        if self.rng.random() < 0.5:
            patch_hr = np.fliplr(patch_hr).copy()

        # Color channel permutation keeps vector edge statistics while multiplying palette diversity 6x
        if self.rng.random() < 0.5:
            perm = [0, 1, 2]
            self.rng.shuffle(perm)
            patch_hr = patch_hr[:, :, perm].copy()

        patch_lr = degrade_hr_to_lr(patch_hr, self.rng, scale=self.scale)
        return _to_tensor(patch_lr), _to_tensor(patch_hr)


class VectorValDataset(Dataset):
    """Deterministic validation pairs (`val/lr`, `val/hr`)."""

    def __init__(self, lr_dir: str, hr_dir: str) -> None:
        self.lr_paths = sorted(str(p) for p in Path(lr_dir).glob("*.png"))
        self.hr_dir = hr_dir
        if not self.lr_paths:
            raise RuntimeError(f"No validation images found in {lr_dir}")

    def __len__(self) -> int:
        return len(self.lr_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        lp = self.lr_paths[idx]
        hp = os.path.join(self.hr_dir, os.path.basename(lp))
        return _to_tensor(_load_rgb(lp)), _to_tensor(_load_rgb(hp))


@torch.no_grad()
def evaluate(model: torch.nn.Module, val_loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    psnrs: list[float] = []
    pastel_maes: list[float] = []
    edge_maes: list[float] = []

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0

    for lr, hr in val_loader:
        lr, hr = lr.to(device), hr.to(device)
        pred = model(lr)
        mse = ((pred - hr) ** 2).mean(dim=(1, 2, 3))
        for m in mse:
            psnrs.append(float(10.0 * math.log10(1.0 / max(float(m), 1e-10))))

        dist_w = (1.0 - hr).amax(dim=1, keepdim=True)
        pmask = (dist_w >= 10.0 / 255.0) & (dist_w <= 90.0 / 255.0)
        if pmask.any():
            p_err = (pred - hr).abs().mean(dim=1, keepdim=True)[pmask].mean()
            pastel_maes.append(float(p_err) * 255.0)

        gx_p = torch.nn.functional.conv2d(pred, kx, padding=1, groups=3)
        gx_t = torch.nn.functional.conv2d(hr, kx, padding=1, groups=3)
        edge_maes.append(float((gx_p - gx_t).abs().mean()) * 255.0)

    return {
        "val_psnr": round(float(np.mean(psnrs)), 3) if psnrs else 0.0,
        "val_pastel_mae": round(float(np.mean(pastel_maes)), 3) if pastel_maes else 0.0,
        "val_edge_mae": round(float(np.mean(edge_maes)), 3) if edge_maes else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train SPANVectorRestorer (Phase 2)")
    p.add_argument("--data-dir", required=True, help="Dataset directory containing train/hr and val/{lr,hr}")
    p.add_argument("--out-dir", required=True, help="Directory for checkpoints (`best.pt`, `last.pt`) and history")
    p.add_argument("--preset", default="base", choices=["tiny", "base", "large"])
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--patch-size", type=int, default=64, help="LR patch size (64 -> 256 HR crop)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA")
    p.add_argument("--init-from", help="Optional pretrained `.pt` checkpoint to fine-tune weights from")
    p.add_argument("--resume", help="Optional `last.pt` checkpoint to resume epoch + optimizer + scheduler")
    p.add_argument("--auto-export", help="Optional `.onnx` path to export best checkpoint automatically at end")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    train_ds = VectorTrainDataset(os.path.join(args.data_dir, "train", "hr"), patch_lr=args.patch_size, scale=args.scale)
    val_ds = VectorValDataset(os.path.join(args.data_dir, "val", "lr"), os.path.join(args.data_dir, "val", "hr"))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        worker_init_fn=_seed_worker if args.workers > 0 else None,
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(preset=args.preset, scale=args.scale).to(device)
    criterion = VectorCleanLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_psnr = -1.0
    history: list[dict] = []

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        print(f"Initialized weights from {args.init_from}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        hist_path = os.path.join(args.out_dir, "history.json")
        if os.path.isfile(hist_path):
            try:
                with open(hist_path, "r", encoding="utf-8") as hf:
                    loaded_hist = json.load(hf)
                if isinstance(loaded_hist, list):
                    history = [r for r in loaded_hist if int(r.get("epoch", 0)) < start_epoch]
            except Exception:
                pass
        print(f"Resumed training from epoch {start_epoch} (best_psnr={best_psnr:.3f})")

    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.out_dir, "best.pt")
    last_ckpt_path = os.path.join(args.out_dir, "last.pt")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        for lr_img, hr_img in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            lr_img, hr_img = lr_img.to(device), hr_img.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                pred = model(lr_img)
                loss, _ = criterion(pred, hr_img)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, steps)
        val_metrics = evaluate(model, val_loader, device)
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            **val_metrics,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "sec": round(dt, 2),
        }
        history.append(row)
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] loss={row['train_loss']:.5f} "
            f"val_psnr={row['val_psnr']:.3f}dB pastel_mae={row['val_pastel_mae']:.3f} "
            f"edge_mae={row['val_edge_mae']:.3f} ({dt:.1f}s)"
        )

        ckpt_data = {
            "epoch": epoch,
            "preset": args.preset,
            "scale": args.scale,
            "best_psnr": max(best_psnr, val_metrics["val_psnr"]),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        torch.save(ckpt_data, last_ckpt_path)

        if val_metrics["val_psnr"] >= best_psnr:
            best_psnr = val_metrics["val_psnr"]
            torch.save(
                {"epoch": epoch, "preset": args.preset, "scale": args.scale, "best_psnr": best_psnr, "model": model.state_dict()},
                best_ckpt_path,
            )

        with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    if args.auto_export:
        ckpt_to_export = best_ckpt_path if os.path.isfile(best_ckpt_path) else (
            last_ckpt_path if os.path.isfile(last_ckpt_path) else None
        )
        if ckpt_to_export is not None:
            exp = export_checkpoint_to_onnx(ckpt_to_export, args.auto_export, preset=args.preset, scale=args.scale)
            print(f"Auto-exported verified ONNX -> {exp}")
        else:
            print("Warning: --auto-export skipped because no checkpoint file was found.")


if __name__ == "__main__":
    main()
