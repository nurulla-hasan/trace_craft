"""FastAPI HTTP microservice for the TraceCraft Vectorization Engine."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from .segment import get_ai_upscaler_backend
from . import _jit_kernels as JK

logger = logging.getLogger(__name__)

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_PARENT_DIR = os.path.dirname(_ENGINE_DIR)
_ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_MAX_UPLOAD_BYTES = int(os.environ.get("TRACECRAFT_MAX_UPLOAD_MB", "25")) * 1024 * 1024
_MAX_EXPORT_BYTES = int(os.environ.get("TRACECRAFT_MAX_EXPORT_MB", "64")) * 1024 * 1024
_WORKER_TIMEOUT_SEC = int(os.environ.get("TRACECRAFT_WORKER_TIMEOUT", "180"))

_cors_env = os.environ.get("TRACECRAFT_CORS_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()] if _cors_env != "*" else ["*"]

app = FastAPI(title="TraceCraft Vectorization Engine", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _worker_python() -> str:
    """Resolve the engine virtualenv Python so spawned CLI workers run multi-core."""
    for rel in (os.path.join(".venv", "Scripts", "python.exe"), os.path.join(".venv", "bin", "python")):
        cand = os.path.join(_ENGINE_DIR, rel)
        if os.path.isfile(cand):
            return cand
    return sys.executable


def _run_vectorize_worker(
    in_path: str,
    out_path: str,
    stats_path: str,
    mode: str,
    include_bg: bool,
) -> dict:
    """Run vectorization in an isolated CLI process so ProcessPoolExecutor uses all CPU cores.

    Uses standard subprocess.run inside Starlette's threadpool so it works cleanly on
    Windows uvicorn --reload (SelectorEventLoop does not support asyncio.create_subprocess_exec).
    """
    cmd = [
        _worker_python(),
        "-m",
        "engine.cli",
        in_path,
        out_path,
        "--mode",
        mode,
        "--no-eval",
        "--json-stats",
        stats_path,
    ]
    if not include_bg:
        cmd.append("--no-bg")

    env = os.environ.copy()
    env.pop("RUN_MAIN", None)

    result = subprocess.run(
        cmd,
        cwd=_ENGINE_PARENT_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_WORKER_TIMEOUT_SEC,
        check=False,
    )

    if result.returncode != 0:
        err_msg = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(err_msg or f"Vectorization worker failed (exit {result.returncode})")

    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health() -> dict:
    backend = get_ai_upscaler_backend()
    return {
        "status": "ok",
        "engine": "tracecraft-v4-smart-a-subpixel-mdl",
        "aiUpscaler": backend != "none",
        "aiUpscalerBackend": backend,
        "nativeRustCore": bool(JK.HAS_RUST),
        "multiCoreWorker": True,
    }


@app.post("/vectorize")
async def vectorize_endpoint(
    file: UploadFile = File(...),
    mode: Literal["auto", "binary", "color"] = Form("auto"),
    include_bg: bool = Form(True),
) -> dict:
    raw = await file.read(_MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size ({_MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        )

    raw_ext = os.path.splitext(file.filename or "input.png")[1].lower()
    suffix = raw_ext if raw_ext in _ALLOWED_SUFFIXES else ".png"
    in_path = None
    out_path = None
    stats_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f_in:
            f_in.write(raw)
            in_path = f_in.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".svg") as f_out:
            out_path = f_out.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f_stats:
            stats_path = f_stats.name

        t0 = time.perf_counter()
        stats = await run_in_threadpool(
            _run_vectorize_worker, in_path, out_path, stats_path, mode, include_bg
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000)

        with open(out_path, "r", encoding="utf-8") as f:
            svg = f.read()

        return {
            "svg": svg,
            "stats": {**stats, "elapsedMs": elapsed_ms},
        }
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        logger.warning("Vectorization worker timed out after %ss", _WORKER_TIMEOUT_SEC)
        raise HTTPException(status_code=504, detail="Vectorization timed out") from exc
    except Exception as exc:
        logger.exception("Vectorization request failed")
        raise HTTPException(status_code=500, detail="Vectorization failed") from exc
    finally:
        for p in (in_path, out_path, stats_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def _svg_to_eps(svg: str) -> bytes:
    """Convert an SVG document into a true vector EPS (PostScript) document."""
    from reportlab.graphics import renderPS
    from svglib.svglib import svg2rlg

    drawing = svg2rlg(io.BytesIO(svg.encode("utf-8")))
    if drawing is None:
        raise ValueError("The SVG document could not be parsed")
    return renderPS.drawToString(drawing)


@app.post("/export/eps")
async def export_eps_endpoint(request: Request) -> Response:
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty SVG payload")
    if len(raw) > _MAX_EXPORT_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"SVG payload exceeds maximum allowed size ({_MAX_EXPORT_BYTES // (1024 * 1024)} MB)",
        )

    try:
        svg = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="SVG payload must be UTF-8") from exc

    if "<svg" not in svg:
        raise HTTPException(status_code=400, detail="Payload is not an SVG document")

    try:
        eps = await run_in_threadpool(_svg_to_eps, svg)
    except Exception as exc:
        logger.exception("EPS export failed")
        raise HTTPException(status_code=500, detail="EPS export failed") from exc

    return Response(
        content=eps,
        media_type="application/postscript",
        headers={"Content-Disposition": 'attachment; filename="artwork.eps"'},
    )
