"""Export trained `SPANVectorRestorer` checkpoint -> ONNX opset 17 (FP32 or DirectML-safe FP16) & verify parity."""

from __future__ import annotations

import argparse
import copy
import inspect
import os
import sys
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import SPANVectorRestorer, build_model


class _FP16InferenceWrapper(nn.Module):
    """FP32 I/O + FP32 bilinear Resize skip with native FP16 SPAN conv backbone.

    Guarantees zero external converter dependencies, 100% DirectML / CUDA / CPU
    compatibility (never feeds FP16 tensors or scales into ONNX `Resize`), half
    the model size, and faster GPU inference with drop-in FP32 inputs/outputs.
    """

    def __init__(self, core: SPANVectorRestorer) -> None:
        super().__init__()
        self.core = copy.deepcopy(core).eval().half()
        self.scale = int(core.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_h = x.half()
        f_in = self.core.act(self.core.conv_in(x_h))
        f = f_in
        mid_idx = max(0, (self.core.num_blocks // 2) - 1)
        f_mid = f_in
        for idx, blk in enumerate(self.core.blocks):
            f, _ = blk(f)
            if idx == mid_idx:
                f_mid = f

        fused = self.core.act(self.core.conv_cat(torch.cat([f_in, f_mid, f], dim=1)))
        res = self.core.pixel_shuffle(self.core.up_conv(fused)).float()
        base = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return torch.clamp(base + res, 0.0, 1.0)


def _load_ckpt_safe(ckpt_path: str) -> dict[str, Any]:
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def export_checkpoint_to_onnx(
    ckpt_path: str | None,
    onnx_out: str,
    preset: str = "base",
    scale: int = 4,
    opset: int = 17,
    fp16: bool = False,
) -> dict[str, Any]:
    """Export `SPANVectorRestorer` (FP32 or DirectML-safe FP16) to ONNX and verify parity."""
    if ckpt_path is not None:
        ckpt = _load_ckpt_safe(ckpt_path)
        preset = ckpt.get("preset", preset)
        scale = int(ckpt.get("scale", scale))
        model = build_model(preset=preset, scale=scale)
        model.load_state_dict(ckpt["model"])
    else:
        model = build_model(preset=preset, scale=scale)

    model = model.cpu().eval()

    if fp16:
        export_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        export_model: nn.Module = _FP16InferenceWrapper(model).to(export_dev).eval()
        dummy = torch.rand(1, 3, 64, 64, dtype=torch.float32, device=export_dev)
    else:
        export_model = model
        dummy = torch.rand(1, 3, 64, 64, dtype=torch.float32)

    os.makedirs(os.path.dirname(os.path.abspath(onnx_out)), exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height_x4", 3: "width_x4"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(export_model, dummy, onnx_out, **export_kwargs)

    # Strict PyTorch FP32 reference vs ONNX Runtime parity check at two non-trivial spatial shapes
    avail_providers = ort.get_available_providers()
    check_providers = [
        p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail_providers
    ] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_out, providers=check_providers)

    max_diff = 0.0
    mean_diffs: list[float] = []
    for h, w in ((64, 64), (48, 80)):
        test_in = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            pt_out = model(test_in).numpy()
        ort_out = sess.run(["output"], {"input": test_in.numpy()})[0]
        abs_err = np.abs(pt_out - ort_out)
        max_diff = max(max_diff, float(np.max(abs_err)))
        mean_diffs.append(float(np.mean(abs_err)))

    tol = 5e-3 if fp16 else 1e-4
    if max_diff >= tol:
        raise AssertionError(
            f"ONNX ({'fp16' if fp16 else 'fp32'}) parity check failed: max_abs_diff={max_diff:.6e} >= {tol:.1e}"
        )

    return {
        "onnx_path": os.path.abspath(onnx_out),
        "preset": preset,
        "scale": scale,
        "precision": "fp16" if fp16 else "fp32",
        "size_mb": round(os.path.getsize(onnx_out) / (1024.0 * 1024.0), 3),
        "max_abs_diff": float(f"{max_diff:.2e}"),
        "mean_abs_diff": float(f"{float(np.mean(mean_diffs)):.2e}"),
    }


def benchmark_tiled_cpu(onnx_path: str, image_path: str, tile: int = 256, overlap: int = 16) -> dict[str, Any]:
    """Run real-world tiled inference benchmark using `engine/restorer_onnx.py` directly."""
    import importlib.util

    mod_path = os.path.join(_REPO_ROOT, "engine", "restorer_onnx.py")
    spec = importlib.util.spec_from_file_location("restorer_onnx_direct", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    onnx_upscale_sheet = mod.onnx_upscale_sheet

    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot decode benchmark image: {image_path}")
    stats: dict[str, Any] = {}
    t0 = time.perf_counter()
    up = onnx_upscale_sheet(img, model_path=onnx_path, scale=4, tile=tile, overlap=overlap, stats_out=stats)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if up is None:
        raise RuntimeError("onnx_upscale_sheet returned None")
    stats["wall_ms_including_load"] = round(dt_ms, 1)
    stats["out_shape"] = list(up.shape)
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Export SPANVectorRestorer to ONNX (FP32 or DirectML-safe FP16)")
    p.add_argument("--ckpt", default=None, help="Path to trained `.pt` checkpoint (optional for --preset dry bench)")
    p.add_argument("--out", required=True, help="Output `.onnx` path")
    p.add_argument("--preset", default="base", choices=["tiny", "base", "large"])
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--fp16", action="store_true", help="Export FP32-I/O + native FP16 backbone (DirectML-safe)")
    p.add_argument("--benchmark-image", help="Optional input raster sheet to benchmark tiled inference speed")
    args = p.parse_args()

    info = export_checkpoint_to_onnx(args.ckpt, args.out, preset=args.preset, scale=args.scale, fp16=args.fp16)
    if args.benchmark_image:
        info["benchmark"] = benchmark_tiled_cpu(args.out, args.benchmark_image)
    import json
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
