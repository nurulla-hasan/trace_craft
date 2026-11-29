"""Vector-Clean composite loss + Stage-2 PatchGAN discriminator for 4x flat/outlined vector restoration (v2).

Specifically prevents the major upscaler failure modes:
1. Charbonnier pixel L1 (global color accuracy)
2. Pastel & near-white fidelity weighting (prevents pale pastel bleaching to white)
3. Sobel edge-gradient L1 (crisp stair-free contours)
4. Flat-interior TV smoothness strictly where GT is flat (zero marbled banding inside solids)
5. Thin-filament local-contrast weighted L1 (prevents 1px whiskers/antennae/spines vanishing)
6. Multi-scale Laplacian + diagonal-Sobel corner sharpness loss (prevents 90-degree corner rounding)
7. Optional lightweight Spectral-Norm PatchGAN (LSGAN) for Stage-2 razor-sharp edges & corners
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class VectorCleanLoss(nn.Module):
    """Multi-term FP32 AMP-safe loss tailored to sharp flat/cel-shaded/outlined vector targets."""

    def __init__(
        self,
        w_pix: float = 1.0,
        w_pastel: float = 1.5,
        w_edge: float = 0.5,
        w_flat_tv: float = 0.25,
        w_filament: float = 0.75,
        w_corner: float = 0.6,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.w_pix = float(w_pix)
        self.w_pastel = float(w_pastel)
        self.w_edge = float(w_edge)
        self.w_flat_tv = float(w_flat_tv)
        self.w_filament = float(w_filament)
        self.w_corner = float(w_corner)
        self.eps2 = float(eps * eps)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 8.0
        kd1 = torch.tensor([[-2.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 2.0]], dtype=torch.float32) / 8.0
        kd2 = torch.tensor([[0.0, -1.0, -2.0], [1.0, 0.0, -1.0], [2.0, 1.0, 0.0]], dtype=torch.float32) / 8.0
        klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32) / 4.0

        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_d1", kd1.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_d2", kd2.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("laplacian", klap.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

    def _charbonnier(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((a - b).pow(2) + self.eps2)

    def _gradients(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gx = F.conv2d(img, self.sobel_x, padding=1, groups=3)
        gy = F.conv2d(img, self.sobel_y, padding=1, groups=3)
        return gx, gy

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        # Force FP32 inside the composite loss to prevent FP16 AMP underflow/NaNs
        # when eps2 (1e-8) or mask denominators (+1e-6) underflow to 0.0 on white regions.
        pred = pred.float()
        gt = gt.float()
        with torch.amp.autocast(pred.device.type, enabled=False):
            charb = self._charbonnier(pred, gt)
            l_pix = charb.mean()

            # 2) Pastel / near-white region guard: distance from white in [10/255, 90/255]
            dist_white = (1.0 - gt).amax(dim=1, keepdim=True)
            pastel_mask = ((dist_white >= (10.0 / 255.0)) & (dist_white <= (90.0 / 255.0))).float()
            l_pastel = (charb * pastel_mask).sum() / (pastel_mask.sum() * 3.0 + 1e-6)

            # 3) Sobel edge-gradient L1
            px, py = self._gradients(pred)
            tx, ty = self._gradients(gt)
            l_edge = 0.5 * ((px - tx).abs().mean() + (py - ty).abs().mean())

            # 4) Flat-interior TV smoothness strictly where GT is genuinely flat
            gt_grad_mag = (tx.abs() + ty.abs()).amax(dim=1, keepdim=True)
            flat_mask = (gt_grad_mag < 0.01).float()
            pred_tv_h = (pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs() * flat_mask[:, :, 1:, :]
            pred_tv_w = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs() * flat_mask[:, :, :, 1:]
            l_flat_tv = 0.5 * (
                pred_tv_h.sum() / (flat_mask[:, :, 1:, :].sum() * 3.0 + 1e-6)
                + pred_tv_w.sum() / (flat_mask[:, :, :, 1:].sum() * 3.0 + 1e-6)
            )

            # 5) Thin-filament / narrow-stroke weight via local morphological span + contrast deviation
            gt_gray = gt.mean(dim=1, keepdim=True)
            local_max = F.max_pool2d(gt_gray, kernel_size=5, stride=1, padding=2)
            local_min = -F.max_pool2d(-gt_gray, kernel_size=5, stride=1, padding=2)
            local_mean = F.avg_pool2d(gt_gray, kernel_size=9, stride=1, padding=4)
            span = local_max - local_min
            thin_weight = torch.clamp(span * (gt_gray - local_mean).abs() * 6.0, 0.0, 1.0)
            l_filament = (charb * thin_weight).sum() / (thin_weight.sum() * 3.0 + 1e-6)

            # 6) Multi-scale Laplacian + diagonal-Sobel sharp-corner loss (4x boosted at 90-degree corners & tips)
            lap_pred = F.conv2d(pred, self.laplacian, padding=1, groups=3)
            lap_gt = F.conv2d(gt, self.laplacian, padding=1, groups=3)
            pd1 = F.conv2d(pred, self.sobel_d1, padding=1, groups=3)
            td1 = F.conv2d(gt, self.sobel_d1, padding=1, groups=3)
            pd2 = F.conv2d(pred, self.sobel_d2, padding=1, groups=3)
            td2 = F.conv2d(gt, self.sobel_d2, padding=1, groups=3)

            corner_weight = torch.clamp(
                (tx.abs() * ty.abs()).amax(dim=1, keepdim=True) * 25.0
                + lap_gt.abs().amax(dim=1, keepdim=True) * 4.0,
                0.0,
                1.0,
            )
            lap_err = (lap_pred - lap_gt).abs()
            diag_err = 0.5 * ((pd1 - td1).abs() + (pd2 - td2).abs())
            l_corner = ((lap_err + 0.5 * diag_err) * (1.0 + 3.0 * corner_weight)).mean()

            total = (
                self.w_pix * l_pix
                + self.w_pastel * l_pastel
                + self.w_edge * l_edge
                + self.w_flat_tv * l_flat_tv
                + self.w_filament * l_filament
                + self.w_corner * l_corner
            )
            metrics = {
                "loss": float(total.detach()),
                "l_pix": float(l_pix.detach()),
                "l_pastel": float(l_pastel.detach()),
                "l_edge": float(l_edge.detach()),
                "l_flat_tv": float(l_flat_tv.detach()),
                "l_filament": float(l_filament.detach()),
                "l_corner": float(l_corner.detach()),
            }
            return total, metrics


class VectorPatchDiscriminator(nn.Module):
    """Lightweight Spectral-Norm PatchGAN for Stage-2 razor-sharp vector edge/corner refinement."""

    def __init__(self, in_channels: int = 3, base_ch: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels, base_ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch, base_ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def lsgan_d_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    """Stable FP32 Least-Squares GAN discriminator loss."""
    r = real_logits.float()
    f = fake_logits.float()
    with torch.amp.autocast(r.device.type, enabled=False):
        return 0.5 * (((r - 1.0) ** 2).mean() + (f ** 2).mean())


def lsgan_g_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    """Stable FP32 Least-Squares GAN generator sharpening loss."""
    f = fake_logits.float()
    with torch.amp.autocast(f.device.type, enabled=False):
        return 0.5 * ((f - 1.0) ** 2).mean()
