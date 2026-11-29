"""TraceCraft Vectorization Engine package (v4 — Smart Path A: Sub-Pixel + Global MDL + G2)."""

from .pipeline import SCALE, detect_mode, load_image, trace_binary_sheet, vectorize_image

__all__ = ["vectorize_image", "trace_binary_sheet", "detect_mode", "load_image", "SCALE"]
