"""Automated 20x Worst-Spot SVG Quality Audit Tool (Phase 1A).

Compares original raster inputs against vectorized SVGs using resvg_py, ranks the top-K
distinct error hotspots via smoothed Non-Maximum Suppression (NMS), and stitches
20x ultra-zoom side-by-side comparison grids:
    [ Raw 1x (nearest) | Rendered SVG (20x) | Pixel Error Heatmap (20x) ]

Usage:
  Single pair:
    python tools/qa_20x_audit.py input.jpg output.svg --out-grid qa.png --out-json qa.json
  Benchmark suite:
    python tools/qa_20x_audit.py --suite tools/benchmark_suite.json --out-dir qa_out
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import resvg_py


_SVG_TAG_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_PATH_ELEM_RE = re.compile(r"<(?:path|circle|ellipse|rect)\b")


def _get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_rgb_image(path: str) -> np.ndarray:
    """Unicode-safe raster loader returning RGB uint8 (H, W, 3)."""
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def render_svg_rgb(svg_text: str, zoom: int = 1) -> np.ndarray:
    """Render an SVG string at `zoom` using resvg_py over solid white background -> RGB uint8."""
    png_bytes = resvg_py.svg_to_bytes(svg_text, zoom=zoom)
    rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    comp = Image.alpha_composite(bg, rgba).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def render_svg_crop_zoom(
    svg_text: str, x0: int, y0: int, x1: int, y1: int, zoom: int = 20
) -> np.ndarray:
    """Fast cropped SVG rendering: rewrites only the root <svg> viewBox/width/height
    and rasterizes cleanly at `zoom` in < 0.2s per panel."""
    cw = max(1, int(x1) - int(x0))
    ch = max(1, int(y1) - int(y0))
    new_tag = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{cw}" height="{ch}" viewBox="{int(x0)} {int(y0)} {cw} {ch}">'
    )
    cropped_svg, n_sub = _SVG_TAG_RE.subn(new_tag, svg_text, count=1)
    if n_sub == 0:
        raise ValueError("Input text does not contain a root <svg> tag")
    return render_svg_rgb(cropped_svg, zoom=zoom)


def _count_svg_paths(svg_text: str) -> int:
    total = len(_PATH_ELEM_RE.findall(svg_text))
    bg = 1 if 'id="background"' in svg_text or "id='background'" in svg_text else 0
    return max(0, total - bg)


def _find_hotspots_nms(
    err_l1: np.ndarray,
    err_max: np.ndarray,
    top_k: int = 8,
    win: int = 24,
    pad: int = 6,
) -> list[dict[str, Any]]:
    """Locate up to `top_k` spatially distinct worst-error windows via box-filtered NMS."""
    H, W = err_l1.shape
    side = min(max(win + 2 * pad, 8), H, W)
    eff_win = min(win, H, W)
    weighted = (err_l1 * np.where(err_l1 > 16.0, 1.5, 0.4)).astype(np.float32)
    score_map = cv2.boxFilter(weighted, -1, (eff_win, eff_win), normalize=True)
    suppress_r = max(win + 2 * pad, 40)

    yy, xx = np.ogrid[:H, :W]
    hotspots: list[dict[str, Any]] = []
    work = score_map.copy()

    for rank in range(1, top_k + 1):
        flat_idx = int(np.argmax(work))
        cy, cx = divmod(flat_idx, W)
        peak = float(work[cy, cx])
        if peak <= 1.0:
            break

        x0 = max(0, min(W - side, cx - side // 2))
        y0 = max(0, min(H - side, cy - side // 2))
        x1 = min(W, x0 + side)
        y1 = min(H, y0 + side)

        patch_l1 = err_l1[y0:y1, x0:x1]
        patch_max = err_max[y0:y1, x0:x1]
        hotspots.append(
            {
                "rank": rank,
                "x0": int(x0),
                "y0": int(y0),
                "x1": int(x1),
                "y1": int(y1),
                "score": round(peak, 3),
                "mae": round(float(patch_l1.mean()), 3),
                "max_err": round(float(patch_max.max()), 2),
            }
        )

        # Suppress neighborhood so every spot covers a distinct region/icon
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        work[dist2 <= suppress_r * suppress_r] = 0.0

    return hotspots


def _build_hotspot_strip(
    raw_rgb: np.ndarray,
    svg_text: str,
    err_l1: np.ndarray,
    spot: dict[str, Any],
    zoom: int = 20,
) -> Image.Image:
    """Create [Raw 1x (nearest) | Rendered SVG (zoom) | Error Heatmap (zoom)] strip."""
    x0, y0, x1, y1 = spot["x0"], spot["y0"], spot["x1"], spot["y1"]
    raw_crop = raw_rgb[y0:y1, x0:x1]
    cw, ch = raw_crop.shape[1], raw_crop.shape[0]
    pw, ph = cw * zoom, ch * zoom

    raw_up = cv2.resize(raw_crop, (pw, ph), interpolation=cv2.INTER_NEAREST)
    svg_up = render_svg_crop_zoom(svg_text, x0, y0, x1, y1, zoom=zoom)
    if svg_up.shape[:2] != (ph, pw):
        svg_up = cv2.resize(svg_up, (pw, ph), interpolation=cv2.INTER_NEAREST)

    err_crop = err_l1[y0:y1, x0:x1]
    # Fixed scale 0..90 L1 error -> 0..255 INFERNO so cross-sheet heatmaps are comparable
    err_norm = np.clip(np.round(err_crop * (255.0 / 90.0)), 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(err_norm, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    heat_up = cv2.resize(heat_rgb, (pw, ph), interpolation=cv2.INTER_NEAREST)

    gap = 6
    header_h = 34
    total_w = pw * 3 + gap * 2
    total_h = header_h + ph

    canvas = Image.new("RGB", (total_w, total_h), (28, 30, 36))
    canvas.paste(Image.fromarray(raw_up), (0, header_h))
    canvas.paste(Image.fromarray(svg_up), (pw + gap, header_h))
    canvas.paste(Image.fromarray(heat_up), (2 * (pw + gap), header_h))

    draw = ImageDraw.Draw(canvas)
    title = (
        f"#{spot['rank']} ({x0},{y0})-({x1},{y1}) | "
        f"MAE={spot['mae']:.2f} max={spot['max_err']:.0f} | "
        f"Raw {zoom}x / SVG {zoom}x / Err"
    )
    draw.text((10, 6), title, fill=(240, 244, 248), font=_get_font(18))
    return canvas


def _compose_audit_grid(
    name: str, metrics: dict[str, Any], strips: list[Image.Image], out_grid: str
) -> None:
    """Arrange hotspot strips in a 2-column grid with summary banner."""
    banner_h = 54
    outer_pad = 16
    col_gap = 16
    row_gap = 14

    if not strips:
        banner = Image.new("RGB", (1100, 80), (20, 22, 27))
        draw = ImageDraw.Draw(banner)
        draw.text(
            (14, 22),
            f"{name} | match={metrics['match']:.4f} | MAE={metrics['mae']:.3f} | "
            f"fg_MAE={metrics['fg_mae']:.3f} | p99={metrics['p99_err']:.1f} | "
            f"paths={metrics['paths']} | {metrics['bytes'] / 1024.0:.1f} KB (No hotspots > threshold)",
            fill=(160, 240, 180),
            font=_get_font(20),
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_grid)), exist_ok=True)
        banner.save(out_grid)
        return

    cols = 2 if len(strips) > 1 else 1
    strip_w = max(s.width for s in strips)
    strip_h = max(s.height for s in strips)
    rows = (len(strips) + cols - 1) // cols

    W = outer_pad * 2 + cols * strip_w + (cols - 1) * col_gap
    H = banner_h + outer_pad * 2 + rows * strip_h + (rows - 1) * row_gap

    grid = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(grid)
    draw.rectangle([0, 0, W, banner_h], fill=(24, 28, 36))
    summary = (
        f"{name}  |  match={metrics['match']:.4f}  |  MAE={metrics['mae']:.3f}  |  "
        f"fg_MAE={metrics['fg_mae']:.3f}  |  p99={metrics['p99_err']:.1f}  |  "
        f"paths={metrics['paths']}  |  {metrics['bytes'] / 1024.0:.1f} KB"
    )
    draw.text((outer_pad, 13), summary, fill=(255, 255, 255), font=_get_font(24))

    for idx, strip in enumerate(strips):
        r, c = divmod(idx, cols)
        x = outer_pad + c * (strip_w + col_gap)
        y = banner_h + outer_pad + r * (strip_h + row_gap)
        grid.paste(strip, (x, y))

    os.makedirs(os.path.dirname(os.path.abspath(out_grid)), exist_ok=True)
    grid.save(out_grid)


def audit_svg_pair(
    input_path: str,
    svg_path: str,
    out_grid: str | None = None,
    out_json: str | None = None,
    top_k: int = 8,
    zoom: int = 20,
    win: int = 24,
    pad: int = 6,
    name: str | None = None,
) -> dict[str, Any]:
    """Audit one `(input_image, vectorized_svg)` pair at `zoom`x and return metrics + hotspots."""
    t0 = time.perf_counter()
    raw_rgb = load_rgb_image(input_path)
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_text = f.read()

    svg_1x = render_svg_rgb(svg_text, zoom=1)
    if svg_1x.shape[:2] != raw_rgb.shape[:2]:
        svg_1x = cv2.resize(
            svg_1x, (raw_rgb.shape[1], raw_rgb.shape[0]), interpolation=cv2.INTER_AREA
        )

    diff_abs = np.abs(raw_rgb.astype(np.float32) - svg_1x.astype(np.float32))
    err_l1 = diff_abs.mean(axis=2)
    err_max = diff_abs.max(axis=2)

    fg = (np.abs(raw_rgb.astype(np.int16) - 255).max(axis=2) > 10) | (
        np.abs(svg_1x.astype(np.int16) - 255).max(axis=2) > 10
    )

    mae = float(err_l1.mean())
    fg_mae = float(err_l1[fg].mean()) if fg.any() else 0.0
    p99_err = float(np.percentile(err_l1[fg], 99)) if fg.any() else 0.0
    match = 1.0 - mae / 255.0
    svg_bytes = len(svg_text.encode("utf-8"))
    n_paths = _count_svg_paths(svg_text)

    hotspots = _find_hotspots_nms(err_l1, err_max, top_k=top_k, win=win, pad=pad)
    label = name or os.path.splitext(os.path.basename(svg_path))[0]

    report: dict[str, Any] = {
        "name": label,
        "input_path": input_path,
        "svg_path": svg_path,
        "width": int(raw_rgb.shape[1]),
        "height": int(raw_rgb.shape[0]),
        "match": round(match, 6),
        "mae": round(mae, 4),
        "fg_mae": round(fg_mae, 4),
        "p99_err": round(p99_err, 3),
        "paths": int(n_paths),
        "bytes": int(svg_bytes),
        "hotspots": hotspots,
    }

    if out_grid:
        strips = [
            _build_hotspot_strip(raw_rgb, svg_text, err_l1, sp, zoom=zoom)
            for sp in hotspots
        ]
        _compose_audit_grid(label, report, strips, out_grid)
        report["grid_path"] = out_grid

    report["audit_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def run_suite(
    suite_path: str,
    out_dir: str,
    top_k: int = 8,
    zoom: int = 20,
    win: int = 24,
    pad: int = 6,
) -> dict[str, Any]:
    """Run 20x audit across every entry in a JSON benchmark manifest."""
    with open(suite_path, "r", encoding="utf-8") as f:
        entries = json.load(f)

    os.makedirs(out_dir, exist_ok=True)
    results: list[dict[str, Any]] = []

    print(
        f"{'Name':<22} {'Match':>8} {'MAE':>7} {'fgMAE':>7} {'p99':>6} "
        f"{'Paths':>7} {'Size':>9} {'TopSpot':>16} {'Audit':>8}"
    )
    print("-" * 98)

    for item in entries:
        entry_name = item["name"]
        grid_path = os.path.join(out_dir, f"qa_20x_{entry_name}.png")
        res = audit_svg_pair(
            item["input"],
            item["svg"],
            out_grid=grid_path,
            top_k=item.get("top_k", top_k),
            zoom=item.get("zoom", zoom),
            win=item.get("win", win),
            pad=item.get("pad", pad),
            name=entry_name,
        )
        results.append(res)
        top_desc = (
            f"MAE={res['hotspots'][0]['mae']:.1f}"
            if res["hotspots"]
            else "none"
        )
        print(
            f"{entry_name:<22} {res['match']:>8.4f} {res['mae']:>7.3f} {res['fg_mae']:>7.3f} "
            f"{res['p99_err']:>6.1f} {res['paths']:>7d} {res['bytes']/1024.0:>7.1f}KB "
            f"{top_desc:>16} {res['audit_ms']:>6.0f}ms"
        )

    summary = {"suite": suite_path, "items": results}
    report_path = os.path.join(out_dir, "suite_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved suite report -> {report_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated 20x Worst-Spot SVG QA Audit Tool")
    parser.add_argument("input_img", nargs="?", help="Input raster image path")
    parser.add_argument("svg_path", nargs="?", help="Output SVG path")
    parser.add_argument("--suite", help="Path to benchmark suite JSON manifest")
    parser.add_argument("--out-dir", default="qa_out", help="Output directory for --suite mode")
    parser.add_argument("--out-grid", help="Output PNG path for single-pair 20x hotspot grid")
    parser.add_argument("--out-json", help="Output JSON report path for single-pair audit")
    parser.add_argument("--top-k", type=int, default=8, help="Max distinct hotspots to extract")
    parser.add_argument("--zoom", type=int, default=20, help="Zoom factor for side-by-side panels")
    parser.add_argument("--win", type=int, default=24, help="1x sliding window size for hotspot NMS")
    parser.add_argument("--pad", type=int, default=6, help="1x padding around hotspot window")
    args = parser.parse_args()

    if args.suite:
        run_suite(
            args.suite,
            args.out_dir,
            top_k=args.top_k,
            zoom=args.zoom,
            win=args.win,
            pad=args.pad,
        )
        return

    if not args.input_img or not args.svg_path:
        parser.error("Provide both <input_img> <svg_path>, or use --suite <manifest.json>")

    res = audit_svg_pair(
        args.input_img,
        args.svg_path,
        out_grid=args.out_grid,
        out_json=args.out_json,
        top_k=args.top_k,
        zoom=args.zoom,
        win=args.win,
        pad=args.pad,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
