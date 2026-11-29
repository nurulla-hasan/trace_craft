"""Export trained `SPANVectorRestorer` checkpoint -> ONNX opset 17 & verify parity/latency."""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model import SPANVectorRestorer, build_model


def export_checkpoint_to_onnx(
    ckpt_path: str | None,
    onnx_out: str,
    preset: str = "base",
    scale: int = 4,
    opset: int = 17,
) -> dict[str, Any]:
    """Export `SPANVectorRestorer` (from checkpoint or freshly built preset) to ONNX."""
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        preset = ckpt.get("preset", preset)
        scale = int(ckpt.get("scale", scale))
        model = build_model(preset=preset, scale=scale)
        model.load_state_dict(ckpt["model"])
    else:
        model = build_model(preset=preset, scale=scale)

    model.eval()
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

    torch.onnx.export(model, dummy, onnx_out, **export_kwargs)

    # Strict PyTorch vs ONNX Runtime parity check at two non-trivial spatial shapes
    sess = ort.InferenceSession(onnx_out, providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for h, w in ((64, 64), (48, 80)):
        test_in = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.no_grad():
            pt_out = model(test_in).numpy()
        ort_out = sess.run(["output"], {"input": test_in.numpy()})[0]
        diff = float(np.max(np.abs(pt_out - ort_out)))
        max_diff = max(max_diff, diff)

    if max_diff >= 1e-4:
        raise AssertionError(f"ONNX parity check failed: max_abs_diff={max_diff:.6e} >= 1e-4")

    return {
        "onnx_path": os.path.abspath(onnx_out),
        "preset": preset,
        "scale": scale,
        "size_mb": round(os.path.getsize(onnx_out) / (1024.0 * 1024.0), 3),
        "max_abs_diff": float(f"{max_diff:.2e}"),
    }


def benchmark_tiled_cpu(onnx_path: str, image_path: str, tile: int = 256, overlap: int = 16) -> dict[str, Any]:
    """Run real-world tiled CPU inference benchmark using `engine/restorer_onnx.py` directly."""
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
    # Warm up session load first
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
    p = argparse.ArgumentParser(description="Export SPANVectorRestorer to ONNX and verify parity")
    p.add_argument("--ckpt", default=None, help="Path to trained `.pt` checkpoint (optional for --preset dry bench)")
    p.add_argument("--out", required=True, help="Output `.onnx` path")
    p.add_argument("--preset", default="base", choices=["tiny", "base", "large"])
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--benchmark-image", help="Optional input raster sheet to benchmark tiled CPU speed")
    args = p.parse_args()

    info = export_checkpoint_to_onnx(args.ckpt, args.out, preset=args.preset, scale=args.scale)
    if args.benchmark_image:
        info["benchmark"] = benchmark_tiled_cpu(args.out, args.benchmark_image)
    import json
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
