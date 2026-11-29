"""Drop-in ONNX Runtime 4x vector restorer backend (Phase 2).

Provides tiled, overlap-cropped, white-tile-skipping 4x inference using
`onnxruntime` / `onnxruntime-directml` for our custom `SPANVectorRestorer`
weights (`engine/models/vector_restorer_x4.onnx` or `TRACECRAFT_RESTORER_ONNX`).
Zero PyTorch dependency in production runtime.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SESSION_LOCK = threading.Lock()
_SESSION_CACHE: dict[tuple[str, float], tuple[Any, str, str]] = {}
_MAX_CACHED_SESSIONS = 4


def is_available() -> bool:
    """Return True if `onnxruntime` can be imported."""
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def find_onnx_restorer(model_path: str | None = None) -> str | None:
    """Resolve `.onnx` restorer weights in priority order, or return None."""
    if model_path and os.path.isfile(model_path):
        return os.path.abspath(model_path)

    env_path = os.environ.get("TRACECRAFT_RESTORER_ONNX", "").strip()
    if env_path and os.path.isfile(env_path):
        return os.path.abspath(env_path)

    engine_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(engine_dir)
    candidates = [
        os.path.join(engine_dir, "models", "vector_restorer_x4.onnx"),
        os.path.join(repo_root, "models", "vector_restorer_x4.onnx"),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _get_session(path: str) -> tuple[Any, str, str]:
    """Thread-safe cached ONNX Runtime InferenceSession keyed by `(abspath, mtime)`."""
    import onnxruntime as ort

    abs_p = os.path.abspath(path)
    mtime = os.path.getmtime(abs_p)
    key = (abs_p, mtime)

    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        avail = ort.get_available_providers()
        preferred = [
            p
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
            if p in avail
        ]
        if not preferred:
            preferred = avail

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
        opts.inter_op_num_threads = 1
        if "DmlExecutionProvider" in preferred:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        sess = ort.InferenceSession(abs_p, sess_options=opts, providers=preferred)
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name

        # Evict older mtime entries for the same file path & cap cache size
        for old_k in [k for k in _SESSION_CACHE if k[0] == abs_p and k != key]:
            _SESSION_CACHE.pop(old_k, None)
        while len(_SESSION_CACHE) >= _MAX_CACHED_SESSIONS:
            oldest_k = next(iter(_SESSION_CACHE))
            _SESSION_CACHE.pop(oldest_k, None)

        _SESSION_CACHE[key] = (sess, inp_name, out_name)
        return sess, inp_name, out_name


def onnx_upscale_sheet(
    img_bgr: np.ndarray,
    model_path: str | None = None,
    scale: int = 4,
    tile: int | None = None,
    overlap: int = 16,
    white_skip: bool = True,
    stats_out: dict[str, Any] | None = None,
) -> np.ndarray | None:
    """Upscale `(H, W, 3)` uint8 BGR image by `scale` using tiled ONNX inference.

    Returns `(H*scale, W*scale, 3)` uint8 BGR array, or `None` if `onnxruntime`,
    the `.onnx` model file, or inference fails (allowing clean fallback).
    """
    if scale <= 0 or overlap < 0 or (tile is not None and tile <= 0):
        return None
    if not is_available():
        return None
    resolved = find_onnx_restorer(model_path)
    if resolved is None:
        return None

    t0 = time.perf_counter()
    H, W = img_bgr.shape[:2]
    if H == 0 or W == 0:
        return None

    try:
        sess, inp_name, out_name = _get_session(resolved)
    except Exception as exc:
        logger.warning("Failed to load ONNX restorer %s: %s", resolved, exc)
        return None

    providers = sess.get_providers() if hasattr(sess, "get_providers") else []
    active_provider = providers[0] if providers else "unknown"
    is_gpu = active_provider in ("DmlExecutionProvider", "CUDAExecutionProvider")
    eff_tile = int(tile) if tile is not None else (512 if is_gpu else 256)
    if eff_tile <= 0:
        return None

    # DirectML compiles a new GPU shader graph per distinct input tensor shape; pad
    # edge tiles in multi-tile runs to one constant square so DirectML compiles only once.
    is_dml_pad = (active_provider == "DmlExecutionProvider") and (H > eff_tile or W > eff_tile)
    fixed_dim = eff_tile + 2 * overlap

    out_bgr = np.empty((H * scale, W * scale, 3), dtype=np.uint8)
    tiles_total = 0
    tiles_skipped = 0
    tiles_inferred = 0

    try:
        for y0 in range(0, H, eff_tile):
            y1 = min(H, y0 + eff_tile)
            py0 = max(0, y0 - overlap)
            py1 = min(H, y1 + overlap)
            oy0 = (y0 - py0) * scale
            oy1 = (y1 - py0) * scale

            for x0 in range(0, W, eff_tile):
                x1 = min(W, x0 + eff_tile)
                px0 = max(0, x0 - overlap)
                px1 = min(W, x1 + overlap)
                ox0 = (x0 - px0) * scale
                ox1 = (x1 - px0) * scale

                tiles_total += 1
                ctx_bgr = img_bgr[py0:py1, px0:px1]

                if white_skip and bool((ctx_bgr >= 254).all()):
                    out_bgr[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = 255
                    tiles_skipped += 1
                    continue

                if is_dml_pad:
                    ch, cw = ctx_bgr.shape[:2]
                    pad_b = fixed_dim - ch
                    pad_r = fixed_dim - cw
                    if pad_b > 0 or pad_r > 0:
                        ctx_in = np.pad(ctx_bgr, ((0, pad_b), (0, pad_r), (0, 0)), mode="edge")
                    else:
                        ctx_in = ctx_bgr
                else:
                    ctx_in = ctx_bgr

                # BGR uint8 -> RGB float32 [0, 1] NCHW
                ctx_rgb = ctx_in[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)
                inp = np.ascontiguousarray(ctx_rgb.transpose(2, 0, 1)[None, ...])

                pred = sess.run([out_name], {inp_name: inp})[0]
                if pred.ndim != 4 or pred.shape[1] != 3:
                    return None
                exp_h = ctx_in.shape[0] * scale
                exp_w = ctx_in.shape[1] * scale
                if pred.shape[2] != exp_h or pred.shape[3] != exp_w:
                    return None

                pred_rgb = np.clip(pred[0].transpose(1, 2, 0) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                pred_bgr = pred_rgb[:, :, ::-1]

                out_bgr[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = pred_bgr[oy0:oy1, ox0:ox1]
                tiles_inferred += 1
    except Exception as exc:
        logger.warning("ONNX restorer inference failed (%s); falling back: %s", resolved, exc)
        return None

    if stats_out is not None:
        stats_out.update(
            {
                "model_path": resolved,
                "provider": active_provider,
                "tile": eff_tile,
                "tiles_total": tiles_total,
                "tiles_skipped_white": tiles_skipped,
                "tiles_inferred": tiles_inferred,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        )

    return out_bgr
