"""FastAPI HTTP microservice for the TraceCraft Vectorization Engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .segment import get_ai_upscaler_backend

_ENGINE_DIR = os.path.dirname(os.path.abspath(__file__))
_ENGINE_PARENT_DIR = os.path.dirname(_ENGINE_DIR)

app = FastAPI(title="TraceCraft Vectorization Engine", version="4.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
        "multiCoreWorker": True,
    }


@app.post("/vectorize")
async def vectorize_endpoint(
    file: UploadFile = File(...),
    mode: Literal["auto", "binary", "color"] = Form("auto"),
    include_bg: bool = Form(True),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    suffix = os.path.splitext(file.filename or "input.png")[1] or ".png"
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
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        raise HTTPException(status_code=500, detail=detail) from exc
    finally:
        for p in (in_path, out_path, stats_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
