"""Vector-Clean composite loss for 4x flat/outlined illustration restoration.

Specifically prevents the 4 major Real-ESRGAN anime failure modes identified in Phase 0/1:
1. Charbonnier pixel L1 (global color accuracy)
2. Pastel & near-white fidelity weighting (prevents pale pastel bleaching to white)
3. Sobel edge-gradient L1 (crisp stair-free contours & corner fidelity)
4. Flat-interior TV smoothness strictly where GT is flat (zero marbled banding inside solids)
5. Thin-filament local-contrast weighted L1 (prevents 1px whiskers/antennae/spines vanishing)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorCleanLoss(nn.Module):
    """Multi-term loss tailored to flat/cel-shaded/outlined vector targets."""

    def __init__(
        self,
        w_pix: float = 1.0,
        w_pastel: float = 1.5,
        w_edge: float = 0.5,
        w_flat_tv: float = 0.25,
        w_filament: float = 0.75,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.w_pix = float(w_pix)
        self.w_pastel = float(w_pastel)
        self.w_edge = float(w_edge)
        self.w_flat_tv = float(w_flat_tv)
        self.w_filament = float(w_filament)
        self.eps2 = float(eps * eps)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 8.0
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3).repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3).repeat(3, 1, 1, 1))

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

            total = (
                self.w_pix * l_pix
                + self.w_pastel * l_pastel
                + self.w_edge * l_edge
                + self.w_flat_tv * l_flat_tv
                + self.w_filament * l_filament
            )
            metrics = {
                "loss": float(total.detach()),
                "l_pix": float(l_pix.detach()),
                "l_pastel": float(l_pastel.detach()),
                "l_edge": float(l_edge.detach()),
                "l_flat_tv": float(l_flat_tv.detach()),
                "l_filament": float(l_filament.detach()),
            }
            return total, metrics
