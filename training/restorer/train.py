"""Train `SPANVectorRestorer` (Phase 2 v2 Custom Vector-Clean 4x Restorer).

Supports:
  - Fresh training from `--data-dir` (`train/hr` with on-the-fly realistic JPEG degradation + `val/hr`,`val/lr`)
  - Automatic Multi-GPU (`nn.DataParallel`) on multi-GPU hosts such as Kaggle `GPU T4 x2`
  - Optional Stage-2 PatchGAN sharpening (`--gan-start-epoch 70 --w-gan 0.008`) for razor-sharp 90° corners
  - Fine-tuning from an existing checkpoint via `--init-from best.pt`
  - Resuming interrupted runs via `--resume last.pt` (restoring generator, discriminator, optimizers, scheduler)
  - Auto-exporting verified FP32 (`--auto-export`) and DirectML-safe FP16 (`--auto-export-fp16`) ONNX weights
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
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
from losses import VectorCleanLoss, VectorPatchDiscriminator, lsgan_d_loss, lsgan_g_loss
from model import build_model


def _load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() * (1.0 / 255.0)


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    return module.module if isinstance(module, torch.nn.DataParallel) else module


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
        paths = sorted(str(p) for p in Path(hr_dir).glob("*.png"))
        if not paths:
            raise RuntimeError(f"No PNG training images found in {hr_dir}")
        self.paths = np.array(paths, dtype=np.bytes_)
        self.patch_lr = int(patch_lr)
        self.scale = int(scale)
        self.patch_hr = self.patch_lr * self.scale
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hr = _load_rgb(self.paths[idx].decode("utf-8"))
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
    raw_model = _unwrap(model)
    raw_model.eval()
    psnrs: list[float] = []
    pastel_maes: list[float] = []
    dark_maes: list[float] = []
    thin_dark_maes: list[float] = []
    flat_maes: list[float] = []
    edge_maes: list[float] = []
    corner_maes: list[float] = []

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 8.0
    klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1) / 4.0

    for lr, hr in val_loader:
        lr, hr = lr.to(device), hr.to(device)
        pred = raw_model(lr)
        mse = ((pred - hr) ** 2).mean(dim=(1, 2, 3))
        for m in mse:
            psnrs.append(float(10.0 * math.log10(1.0 / max(float(m), 1e-10))))

        dist_w = (1.0 - hr).amax(dim=1, keepdim=True)
        pmask = (dist_w >= 10.0 / 255.0) & (dist_w <= 90.0 / 255.0)
        if pmask.any():
            p_err = (pred - hr).abs().mean(dim=1, keepdim=True)[pmask].mean()
            pastel_maes.append(float(p_err) * 255.0)

        gt_luma = 0.299 * hr[:, 0:1] + 0.587 * hr[:, 1:2] + 0.114 * hr[:, 2:3]
        dmask = (gt_luma >= 4.0 / 255.0) & (gt_luma <= 48.0 / 255.0)
        if dmask.any():
            d_err = (pred - hr).abs().mean(dim=1, keepdim=True)[dmask].mean()
            dark_maes.append(float(d_err) * 255.0)

        local_max_y = torch.nn.functional.max_pool2d(gt_luma, kernel_size=9, stride=1, padding=4)
        td_mask = (gt_luma <= 52.0 / 255.0) & ((local_max_y - gt_luma) >= 90.0 / 255.0)
        if td_mask.any():
            td_err = (pred - hr).abs().mean(dim=1, keepdim=True)[td_mask].mean()
            thin_dark_maes.append(float(td_err) * 255.0)

        gx_p = torch.nn.functional.conv2d(pred, kx, padding=1, groups=3)
        gx_t = torch.nn.functional.conv2d(hr, kx, padding=1, groups=3)
        gy_t = torch.nn.functional.conv2d(hr, ky, padding=1, groups=3)
        edge_maes.append(float((gx_p - gx_t).abs().mean()) * 255.0)

        fmask = (gx_t.abs() + gy_t.abs()).amax(dim=1, keepdim=True) < 0.01
        flat4 = fmask[:, :, 4:, :] & fmask[:, :, :-4, :] & ((hr[:, :, 4:, :] - hr[:, :, :-4, :]).abs().amax(dim=1, keepdim=True) < 0.006)
        if flat4.any():
            f_err = (pred[:, :, 4:, :] - pred[:, :, :-4, :]).abs().mean(dim=1, keepdim=True)[flat4].mean()
            flat_maes.append(float(f_err) * 255.0)

        lap_p = torch.nn.functional.conv2d(pred, klap, padding=1, groups=3)
        lap_t = torch.nn.functional.conv2d(hr, klap, padding=1, groups=3)
        corner_maes.append(float((lap_p - lap_t).abs().mean()) * 255.0)

    return {
        "val_psnr": round(float(np.mean(psnrs)), 3) if psnrs else 0.0,
        "val_pastel_mae": round(float(np.mean(pastel_maes)), 3) if pastel_maes else 0.0,
        "val_dark_mae": round(float(np.mean(dark_maes)), 3) if dark_maes else 0.0,
        "val_thin_dark_mae": round(float(np.mean(thin_dark_maes)), 3) if thin_dark_maes else 0.0,
        "val_flat_mae": round(float(np.mean(flat_maes)), 3) if flat_maes else 0.0,
        "val_edge_mae": round(float(np.mean(edge_maes)), 3) if edge_maes else 0.0,
        "val_corner_mae": round(float(np.mean(corner_maes)), 3) if corner_maes else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train SPANVectorRestorer (Phase 2 v2)")
    p.add_argument("--data-dir", required=True, help="Dataset directory containing train/hr and val/{lr,hr}")
    p.add_argument("--out-dir", required=True, help="Directory for checkpoints (`best.pt`, `last.pt`) and history")
    p.add_argument("--preset", default="base", choices=["tiny", "base", "large"])
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patch-size", type=int, default=64, help="LR patch size (64 -> 256 HR crop)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA")
    p.add_argument("--no-multi-gpu", action="store_true", help="Disable automatic nn.DataParallel across multiple GPUs")
    p.add_argument("--gan-start-epoch", type=int, default=0, help="Epoch to start Stage-2 PatchGAN sharpening (0 = disabled)")
    p.add_argument("--w-gan", type=float, default=0.008, help="Generator LSGAN weight during Stage 2")
    p.add_argument("--gan-lr", type=float, default=1e-4, help="PatchGAN discriminator learning rate")
    p.add_argument("--w-dark-ink", type=float, default=1.6, help="Warm dark-ink anti-crush loss weight")
    p.add_argument("--w-multi-flat", type=float, default=0.45, help="Multi-scale flat-panel uniformity loss weight")
    p.add_argument("--w-thin-dark", type=float, default=2.0, help="Thin dark stroke anti-fade loss weight")
    p.add_argument("--w-pastel", type=float, default=2.0, help="Pastel & cream fidelity loss weight")
    p.add_argument("--w-filament", type=float, default=1.0, help="Thin filament contrast loss weight")
    p.add_argument("--w-corner", type=float, default=0.75, help="Sharp 90-deg corner loss weight")
    p.add_argument("--init-from", help="Optional pretrained `.pt` checkpoint to fine-tune weights from")
    p.add_argument("--resume", help="Optional `last.pt` checkpoint to resume epoch + optimizer + scheduler")
    p.add_argument("--auto-export", help="Optional FP32 `.onnx` path to export best checkpoint automatically at end")
    p.add_argument("--auto-export-fp16", help="Optional DirectML-safe FP16 `.onnx` path to export best checkpoint at end")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    use_dp = (n_gpus > 1) and (not args.no_multi_gpu)
    use_amp = bool(args.amp and device.type == "cuda")

    if use_dp:
        print(f"Multi-GPU enabled: using {n_gpus} CUDA devices via nn.DataParallel")

    train_ds = VectorTrainDataset(os.path.join(args.data_dir, "train", "hr"), patch_lr=args.patch_size, scale=args.scale)
    val_ds = VectorValDataset(os.path.join(args.data_dir, "val", "lr"), os.path.join(args.data_dir, "val", "hr"))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=False,
        persistent_workers=False,
        worker_init_fn=_seed_worker if args.workers > 0 else None,
        drop_last=(use_dp and len(train_ds) > args.batch_size),
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    base_model: torch.nn.Module = build_model(preset=args.preset, scale=args.scale).to(device)
    model: torch.nn.Module = torch.nn.DataParallel(base_model) if use_dp else base_model
    criterion = VectorCleanLoss(
        w_pastel=args.w_pastel,
        w_filament=args.w_filament,
        w_corner=args.w_corner,
        w_dark_ink=args.w_dark_ink,
        w_multi_flat=args.w_multi_flat,
        w_thin_dark=args.w_thin_dark,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    use_gan = args.gan_start_epoch > 0 and args.w_gan > 0.0
    disc: torch.nn.Module | None = None
    disc_opt: torch.optim.Optimizer | None = None
    scaler_d: torch.amp.GradScaler | None = None
    if use_gan:
        # Keep spectral_norm PatchGAN on primary CUDA device; avoid DataParallel replica hook leaks.
        disc = VectorPatchDiscriminator().to(device)
        disc_opt = torch.optim.AdamW(disc.parameters(), lr=args.gan_lr, betas=(0.5, 0.999), weight_decay=1e-4)
        scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
        print(f"Stage-2 PatchGAN sharpening scheduled from epoch {args.gan_start_epoch} (w_gan={args.w_gan})")

    start_epoch = 1
    best_psnr = -1.0
    stage1_best_psnr = -1.0
    best_sharp_score = float("inf")
    history: list[dict] = []

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=True)
        _unwrap(model).load_state_dict(ckpt["model"])
        print(f"Initialized weights from {args.init_from}")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        _unwrap(model).load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if use_gan and disc is not None and disc_opt is not None and "disc" in ckpt:
            _unwrap(disc).load_state_dict(ckpt["disc"])
            if "disc_opt" in ckpt:
                disc_opt.load_state_dict(ckpt["disc_opt"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        stage1_best_psnr = float(ckpt.get("stage1_best_psnr", best_psnr))
        best_sharp_score = float(ckpt.get("best_sharp_score", float("inf")))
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
    stage1_ckpt_path = os.path.join(args.out_dir, "stage1_best.pt")
    last_ckpt_path = os.path.join(args.out_dir, "last.pt")

    for epoch in range(start_epoch, args.epochs + 1):
        gan_active = use_gan and (epoch >= args.gan_start_epoch) and (disc is not None) and (disc_opt is not None) and (scaler_d is not None)
        if use_gan and epoch == args.gan_start_epoch:
            stage1_best_psnr = max(stage1_best_psnr, best_psnr)
            if os.path.isfile(best_ckpt_path) and not os.path.isfile(stage1_ckpt_path):
                shutil.copy2(best_ckpt_path, stage1_ckpt_path)
            print(f"=== Entering Stage 2 PatchGAN Sharpening (Stage-1 best_psnr={stage1_best_psnr:.3f}dB) ===")

        t0 = time.perf_counter()
        model.train()
        if gan_active and disc is not None:
            disc.train()

        running_loss = 0.0
        running_d_loss = 0.0
        steps = 0

        for lr_img, hr_img in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            # 1) Generator forward
            with torch.amp.autocast(device.type, enabled=use_amp):
                pred = model(lr_img)

            # 2) Optional Stage-2 Discriminator update (single concatenated pass keeps spectral_norm autograd-safe)
            if gan_active and disc is not None and disc_opt is not None and scaler_d is not None:
                disc.train()
                for param in disc.parameters():
                    param.requires_grad_(True)
                disc_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    d_all = disc(torch.cat([hr_img, pred.detach()], dim=0))
                    d_real, d_fake = d_all.chunk(2, dim=0)
                    loss_d = lsgan_d_loss(d_real, d_fake)
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(disc_opt)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=1.0)
                scaler_d.step(disc_opt)
                scaler_d.update()
                running_d_loss += float(loss_d.detach())

            # 3) Generator loss + update (freeze disc & disable spectral_norm buffer mutation)
            optimizer.zero_grad(set_to_none=True)
            if gan_active and disc is not None:
                disc.eval()
                for param in disc.parameters():
                    param.requires_grad_(False)
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss, _ = criterion(pred, hr_img)
                if gan_active and disc is not None:
                    g_adv = lsgan_g_loss(disc(pred))
                    loss = loss + args.w_gan * g_adv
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
            "stage": 2 if gan_active else 1,
            "train_loss": round(train_loss, 5),
            **val_metrics,
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "sec": round(dt, 2),
        }
        if gan_active:
            row["d_loss"] = round(running_d_loss / max(1, steps), 5)
        history.append(row)

        stage_tag = "S2-GAN" if gan_active else "S1"
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d} {stage_tag}] loss={row['train_loss']:.5f} "
            f"val_psnr={row['val_psnr']:.3f}dB pastel={row['val_pastel_mae']:.3f} "
            f"dark={row['val_dark_mae']:.3f} tdrk={row['val_thin_dark_mae']:.3f} flat={row['val_flat_mae']:.3f} "
            f"edge={row['val_edge_mae']:.3f} corner={row['val_corner_mae']:.3f} ({dt:.1f}s)"
        )

        # Save best checkpoint cleanly
        if not gan_active:
            if val_metrics["val_psnr"] >= best_psnr:
                best_psnr = val_metrics["val_psnr"]
                torch.save(
                    {
                        "epoch": epoch,
                        "preset": args.preset,
                        "scale": args.scale,
                        "best_psnr": best_psnr,
                        "model": _unwrap(model).state_dict(),
                    },
                    best_ckpt_path,
                )
        else:
            # Stage 2: accept sharper checkpoint while guarding PSNR within 0.8 dB of Stage-1 peak
            sharp_score = (
                val_metrics["val_edge_mae"]
                + 0.5 * val_metrics["val_corner_mae"]
                + 0.03 * val_metrics["val_pastel_mae"]
            )
            psnr_floor = max(0.0, stage1_best_psnr - 0.8)
            if val_metrics["val_psnr"] >= psnr_floor and sharp_score <= best_sharp_score:
                best_sharp_score = sharp_score
                best_psnr = max(best_psnr, val_metrics["val_psnr"])
                torch.save(
                    {
                        "epoch": epoch,
                        "preset": args.preset,
                        "scale": args.scale,
                        "best_psnr": val_metrics["val_psnr"],
                        "sharp_score": round(sharp_score, 4),
                        "model": _unwrap(model).state_dict(),
                    },
                    best_ckpt_path,
                )

        ckpt_data = {
            "epoch": epoch,
            "preset": args.preset,
            "scale": args.scale,
            "best_psnr": max(best_psnr, val_metrics["val_psnr"]),
            "stage1_best_psnr": stage1_best_psnr,
            "best_sharp_score": best_sharp_score,
            "model": _unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        if use_gan and disc is not None and disc_opt is not None:
            ckpt_data["disc"] = _unwrap(disc).state_dict()
            ckpt_data["disc_opt"] = disc_opt.state_dict()
        torch.save(ckpt_data, last_ckpt_path)

        with open(os.path.join(args.out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ckpt_to_export = best_ckpt_path if os.path.isfile(best_ckpt_path) else (
        last_ckpt_path if os.path.isfile(last_ckpt_path) else None
    )
    if args.auto_export:
        if ckpt_to_export is not None:
            exp = export_checkpoint_to_onnx(ckpt_to_export, args.auto_export, preset=args.preset, scale=args.scale, fp16=False)
            print(f"Auto-exported verified FP32 ONNX -> {exp}")
        else:
            print("Warning: --auto-export skipped because no checkpoint file was found.")

    if args.auto_export_fp16:
        if ckpt_to_export is not None:
            exp16 = export_checkpoint_to_onnx(ckpt_to_export, args.auto_export_fp16, preset=args.preset, scale=args.scale, fp16=True)
            print(f"Auto-exported verified DirectML-safe FP16 ONNX -> {exp16}")
        else:
            print("Warning: --auto-export-fp16 skipped because no checkpoint file was found.")


if __name__ == "__main__":
    main()
