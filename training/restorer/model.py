"""Compact SPAN-style Vector-Clean 4x Restorer (ONNX opset-17 native).

Architecture highlights for flat/outlined vector illustrations:
- Reparameterizable-free clean 3x3 SPAB residual attention blocks (`x + y3 * sigmoid(y3)`),
  using only standard ONNX ops (`Conv`, `SiLU/Sigmoid+Mul`, `Concat`, `DepthToSpace/PixelShuffle`, `Resize`).
- Multi-scale 1x1 feature fusion from input/mid/deep blocks preserves razor-sharp corners & 1px strokes.
- Global bilinear skip residual prevents color shift on flat pastel/brand fills.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {"channels": 32, "num_blocks": 4},
    "base": {"channels": 48, "num_blocks": 6},
    "large": {"channels": 64, "num_blocks": 8},
}


class SPAB(nn.Module):
    """Swift Parameter-free Attention Block tailored for sharp vector edges."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.c3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y1 = self.act(self.c1(x))
        y2 = self.act(self.c2(y1))
        y3 = self.c3(y2)
        att = torch.sigmoid(y3)
        out = x + y3 * att
        return out, y2


class SPANVectorRestorer(nn.Module):
    """Compact 4x Vector-Clean Super-Resolution & De-JPEG Restorer."""

    def __init__(self, scale: int = 4, channels: int = 48, num_blocks: int = 6) -> None:
        super().__init__()
        self.scale = int(scale)
        self.channels = int(channels)
        self.num_blocks = int(num_blocks)

        self.conv_in = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([SPAB(channels) for _ in range(num_blocks)])
        self.conv_cat = nn.Conv2d(channels * 3, channels, kernel_size=1, padding=0)
        self.act = nn.SiLU(inplace=False)

        self.up_conv = nn.Conv2d(channels, 3 * (scale * scale), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(scale)

        # Near-zero residual initialization for fast, artifact-free startup over bilinear base
        with torch.no_grad():
            self.up_conv.weight.mul_(0.05)
            if self.up_conv.bias is not None:
                self.up_conv.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_in = self.act(self.conv_in(x))
        f = f_in
        mid_idx = max(0, (self.num_blocks // 2) - 1)
        f_mid = f_in
        for idx, blk in enumerate(self.blocks):
            f, _ = blk(f)
            if idx == mid_idx:
                f_mid = f

        fused = self.act(self.conv_cat(torch.cat([f_in, f_mid, f], dim=1)))
        res = self.pixel_shuffle(self.up_conv(fused))
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return torch.clamp(base + res, 0.0, 1.0)


def build_model(preset: str = "base", scale: int = 4) -> SPANVectorRestorer:
    """Construct a `SPANVectorRestorer` from `MODEL_PRESETS` (`tiny`, `base`, `large`)."""
    if preset not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(MODEL_PRESETS)}")
    cfg = MODEL_PRESETS[preset]
    return SPANVectorRestorer(scale=scale, channels=cfg["channels"], num_blocks=cfg["num_blocks"])
