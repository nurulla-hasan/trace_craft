"""TraceCraft Vectorization Engine — v4 (Smart Path A: Sub-Pixel + Global MDL DP + G2 Fairing).

Preserves the exact TraceCraft API/CLI contract (`load_image`, `detect_mode`, `vectorize_image`) while
routing automatically between:
  - `binary` (0%-AI Monochrome / 2-Color): Asymptotic-Decider Marching Squares + Dual-Contouring Corner
    Sharpening + Global MDL DP (L/A/C) + G2 Curvature Polishing -> pure evenodd compound SVG.
  - `color` (Colored Flat / Cel-Shaded / Outlined): Local 4x custom ONNX Vector-Clean restoration (DirectML/CUDA/CPU, with raw-1x
    interior/exterior hallucination & 1px thin-filament guards; graceful cubic fallback when binary is
    unavailable) + Zero-Bias Sub-Pixel De-Staircasing + Global MDL DP + G2 Fairing + CIE Lab palette
    consolidation across 100% of canvas foreground (icons + typography).
"""

from __future__ import annotations

import cv2
import numpy as np

from . import build_planar as BP
from . import monochrome as MONO
from . import segment as SEG

SCALE = SEG.SCALE
MAX_IMAGE_PIXELS = 36_000_000  # 36 Megapixels safeguard against decompression bombs
MAX_COLOR_PIXELS = 8_000_000   # 8 MP cap before 4x upscale (~128 MP 4x) to bound container RAM


def load_image(path: str) -> np.ndarray:
    """Load an image as BGR uint8 (Unicode-safe, 16-bit/float normalized, 36 MP guard, alpha composited over white)."""
    data = np.fromfile(path, dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size > 0 else None
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {path}")

    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    elif np.issubdtype(raw.dtype, np.floating):
        raw = np.clip(raw * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    elif raw.dtype != np.uint8:
        raw = np.clip(raw, 0, 255).astype(np.uint8)

    h_raw, w_raw = raw.shape[:2]
    total_px = h_raw * w_raw
    if total_px > MAX_IMAGE_PIXELS:
        scale_down = (MAX_IMAGE_PIXELS / total_px) ** 0.5
        new_w, new_h = max(1, int(w_raw * scale_down)), max(1, int(h_raw * scale_down))
        raw = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32)
        comp = bgr * alpha + 255.0 * (1.0 - alpha)
        return np.clip(comp, 0, 255).astype(np.uint8)
    return raw[:, :, :3] if raw.shape[2] > 3 else raw


def detect_mode(img_bgr: np.ndarray) -> str:
    """Auto-detect whether an image is monochrome/line-art (`binary`) or multi-color (`color`)."""
    is_mono, _, _ = MONO.detect_monochrome(img_bgr)
    return "binary" if is_mono else "color"


def trace_binary_sheet(img_bgr: np.ndarray, include_bg: bool = True) -> str:
    """0%-AI sub-pixel Marching Squares + Global MDL DP + G2 fairing for monochrome line-art & text."""
    svg, _ = MONO.vectorize_monochrome(img_bgr, include_bg=include_bg)
    return svg


def vectorize_image(
    input_path: str,
    output_svg_path: str,
    mode: str = "auto",
    include_bg: bool = True,
) -> dict:
    """End-to-end vectorization entry point for any raster image (single icon, logo, text, or multi-icon sheet)."""
    img_bgr = load_image(input_path)

    mode_norm = (mode or "auto").lower()
    if mode_norm == "binary":
        auto_mono, force_mono = True, True
    elif mode_norm == "color":
        auto_mono, force_mono = False, False
    else:
        auto_mono, force_mono = True, False

    if not force_mono:
        is_m, _, _ = MONO.detect_monochrome(img_bgr) if auto_mono else (False, None, None)
        if not is_m:
            h_c, w_c = img_bgr.shape[:2]
            if h_c * w_c > MAX_COLOR_PIXELS:
                s_c = (MAX_COLOR_PIXELS / (h_c * w_c)) ** 0.5
                img_bgr = cv2.resize(
                    img_bgr, (max(1, int(w_c * s_c)), max(1, int(h_c * s_c))), interpolation=cv2.INTER_AREA
                )

    svg, stats = BP.vectorize_array(
        img_bgr,
        auto_mono=auto_mono,
        force_mono=force_mono,
        include_bg=include_bg,
        **BP.CLEAN,
    )

    with open(output_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    return stats
