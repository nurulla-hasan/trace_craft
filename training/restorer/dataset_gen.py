"""Synthetic Vector-Clean 4x Dataset Generator (Phase 2).

Generates `(1x JPEG-degraded LR, 4x crisp HR)` training & validation pairs from:
  1. Real `.svg` files (`--svg-dir`, rendered crisp via `resvg_py` over white background)
  2. Clean high-resolution PNG/JPG illustrations (`--hr-dir`, tiled into flat/crisp HR crops)
  3. Procedural hard-example SVGs (`--procedural N`) targeting the exact failure modes
     of anime upscalers: pale pastel V-clefts, two-tone dark+pastel fills, 1px whiskers/spines,
     dark-chocolate outlines next to dark-brown fills, geometric logos, and sharp typography.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import resvg_py

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw):  # type: ignore[no-redef]
        return it


CATEGORIES = (
    "pastel_cleft",
    "two_tone_pastel",
    "thin_filaments",
    "outlined_sticker",
    "geometric_logo",
    "sharp_typography",
)


def _rand_pastel(rng: random.Random) -> str:
    # Pale pastel with dist from white in 14..75
    r = rng.randint(185, 245)
    g = rng.randint(185, 245)
    b = rng.randint(185, 245)
    if max(255 - r, 255 - g, 255 - b) < 16:
        c = [r, g, b]
        c[rng.randrange(3)] -= rng.randint(18, 35)
        r, g, b = [max(175, v) for v in c]
    return f"#{r:02x}{g:02x}{b:02x}"


def _rand_vivid(rng: random.Random) -> str:
    palette = [
        (235, 95, 35), (38, 120, 155), (145, 70, 180), (65, 168, 82),
        (230, 175, 45), (210, 58, 72), (40, 155, 215), (189, 60, 29),
    ]
    base = list(rng.choice(palette))
    jitter = [max(10, min(245, v + rng.randint(-18, 18))) for v in base]
    return f"#{jitter[0]:02x}{jitter[1]:02x}{jitter[2]:02x}"


def _rand_dark_ink(rng: random.Random) -> str:
    # Includes jet-black AND warm dark-chocolate (#2b120d / #310b0d)
    r = rng.randint(8, 54)
    g = rng.randint(6, 32)
    b = rng.randint(6, 26)
    return f"#{r:02x}{g:02x}{b:02x}"


def _rand_dark_brown(rng: random.Random) -> str:
    return f"#{rng.randint(58, 92):02x}{rng.randint(32, 56):02x}{rng.randint(24, 46):02x}"


def generate_procedural_svg(
    rng: random.Random, category: str | None = None, size: int = 256
) -> str:
    """Create a procedural crisp SVG targeting known vector-upscaling edge cases."""
    cat = category or rng.choice(CATEGORIES)
    s = size
    cx, cy = s * 0.5, s * 0.5
    elems: list[str] = [f'<rect width="{s}" height="{s}" fill="#ffffff"/>']

    if cat == "pastel_cleft":
        c1, c2, c3 = _rand_pastel(rng), _rand_pastel(rng), _rand_pastel(rng)
        rx1, ry1 = rng.uniform(0.24, 0.34) * s, rng.uniform(0.18, 0.28) * s
        elems.append(f'<ellipse cx="{cx:.1f}" cy="{cy - 0.04*s:.1f}" rx="{rx1:.1f}" ry="{ry1:.1f}" fill="{c1}"/>')
        elems.append(f'<ellipse cx="{cx - 0.10*s:.1f}" cy="{cy + 0.08*s:.1f}" rx="{0.15*s:.1f}" ry="{0.10*s:.1f}" fill="{c2}"/>')
        elems.append(f'<ellipse cx="{cx + 0.16*s:.1f}" cy="{cy + 0.13*s:.1f}" rx="{0.12*s:.1f}" ry="{0.14*s:.1f}" transform="rotate({rng.randint(-30,30)} {cx + 0.16*s:.1f} {cy + 0.13*s:.1f})" fill="{c3}"/>')
        # Razor-sharp white V-cleft separating lobes
        vx = cx + rng.uniform(-0.04, 0.08) * s
        vy = cy + rng.uniform(-0.02, 0.08) * s
        vw = rng.uniform(0.05, 0.09) * s
        vh = rng.uniform(0.16, 0.24) * s
        elems.append(f'<polygon points="{vx - vw:.1f},{vy + vh:.1f} {vx:.1f},{vy:.1f} {vx + vw:.1f},{vy + vh:.1f}" fill="#ffffff"/>')
        elems.append(f'<circle cx="{cx - 0.14*s:.1f}" cy="{cy - 0.05*s:.1f}" r="{rng.uniform(3.5, 6.0):.1f}" fill="#141418"/>')

    elif cat == "two_tone_pastel":
        dark_top = _rand_vivid(rng)
        pale_bot = _rand_pastel(rng)
        r = rng.uniform(0.28, 0.37) * s
        y_split = cy + rng.uniform(-0.04, 0.08) * s
        # Clipped split circle/pill
        elems.append(
            f'<defs><clipPath id="cp"><ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r:.1f}" ry="{r*0.78:.1f}"/></clipPath></defs>'
        )
        elems.append(
            f'<g clip-path="url(#cp)">'
            f'<rect x="0" y="0" width="{s}" height="{s}" fill="{dark_top}"/>'
            f'<path d="M0,{y_split:.1f} Q{cx:.1f},{y_split - 0.10*s:.1f} {s},{y_split + 0.04*s:.1f} L{s},{s} L0,{s} Z" fill="{pale_bot}"/>'
            f'</g>'
        )
        # Triangular fin
        fx = cx + rng.uniform(0.02, 0.12) * s
        elems.append(f'<polygon points="{fx:.1f},{cy + 0.14*s:.1f} {fx + 0.18*s:.1f},{cy + 0.34*s:.1f} {fx - 0.06*s:.1f},{cy + 0.28*s:.1f}" fill="{dark_top}"/>')
        elems.append(f'<circle cx="{cx - 0.18*s:.1f}" cy="{cy - 0.06*s:.1f}" r="{rng.uniform(4.5, 7.5):.1f}" fill="#121215"/>')

    elif cat == "thin_filaments":
        body_c = _rand_vivid(rng)
        accent_c = _rand_pastel(rng) if rng.random() < 0.5 else _rand_vivid(rng)
        elems.append(f'<ellipse cx="{cx - 0.10*s:.1f}" cy="{cy + 0.05*s:.1f}" rx="{0.18*s:.1f}" ry="{0.13*s:.1f}" fill="{body_c}"/>')
        n_fil = rng.randint(4, 7)
        for i in range(n_fil):
            sw = rng.uniform(4.0, 7.5)  # 1.0 - 1.9 px at 1x!
            ang = rng.uniform(-0.8, 0.8)
            x0 = cx + rng.uniform(0.0, 0.06) * s
            y0 = cy + (i - n_fil * 0.5) * 0.05 * s
            x1 = x0 + math.cos(ang) * rng.uniform(0.24, 0.36) * s
            y1 = y0 + math.sin(ang) * rng.uniform(0.18, 0.30) * s
            mx = 0.5 * (x0 + x1)
            my = 0.5 * (y0 + y1) + rng.uniform(-0.08, 0.08) * s
            col = body_c if i % 2 == 0 else accent_c
            elems.append(
                f'<path d="M{x0:.1f},{y0:.1f} Q{mx:.1f},{my:.1f} {x1:.1f},{y1:.1f}" '
                f'fill="none" stroke="{col}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
            )

    elif cat == "outlined_sticker":
        ink = _rand_dark_ink(rng)
        fill1 = _rand_vivid(rng)
        fill2 = _rand_dark_brown(rng)
        sw = rng.uniform(10.0, 16.0)
        # Bold rounded shape + handle + dark-brown interior triangles
        w_box, h_box = rng.uniform(0.46, 0.62) * s, rng.uniform(0.40, 0.54) * s
        x0, y0 = cx - w_box * 0.5, cy - h_box * 0.5 + 0.04 * s
        elems.append(
            f'<path d="M{cx - 0.18*s:.1f},{y0:.1f} C{cx - 0.18*s:.1f},{y0 - 0.16*s:.1f} '
            f'{cx + 0.18*s:.1f},{y0 - 0.16*s:.1f} {cx + 0.18*s:.1f},{y0:.1f}" '
            f'fill="none" stroke="{ink}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
        )
        elems.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w_box:.1f}" height="{h_box:.1f}" rx="{0.12*s:.1f}" '
            f'fill="{fill1}" stroke="{ink}" stroke-width="{sw:.1f}"/>'
        )
        # Inner dark-brown nose & eye triangles
        elems.append(f'<polygon points="{cx:.1f},{cy - 0.02*s:.1f} {cx - 0.06*s:.1f},{cy + 0.09*s:.1f} {cx + 0.06*s:.1f},{cy + 0.09*s:.1f}" fill="{fill2}"/>')
        elems.append(f'<circle cx="{cx - 0.12*s:.1f}" cy="{cy - 0.08*s:.1f}" r="{0.04*s:.1f}" fill="{ink}"/>')
        elems.append(f'<circle cx="{cx + 0.12*s:.1f}" cy="{cy - 0.08*s:.1f}" r="{0.04*s:.1f}" fill="{ink}"/>')

    elif cat == "geometric_logo":
        c1, c2, c3 = _rand_vivid(rng), _rand_vivid(rng), _rand_pastel(rng)
        n_sides = rng.choice([3, 4, 5, 6, 8])
        r = rng.uniform(0.28, 0.38) * s
        rot = rng.uniform(0, math.pi)
        pts = [
            f"{cx + r * math.cos(rot + 2*math.pi*k/n_sides):.1f},{cy + r * math.sin(rot + 2*math.pi*k/n_sides):.1f}"
            for k in range(n_sides)
        ]
        elems.append(f'<polygon points="{" ".join(pts)}" fill="{c1}"/>')
        ir = r * rng.uniform(0.45, 0.62)
        elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ir:.1f}" fill="{c3}"/>')
        elems.append(
            f'<path d="M{cx - ir*0.7:.1f},{cy:.1f} L{cx + ir*0.7:.1f},{cy:.1f}" '
            f'stroke="{c2}" stroke-width="{rng.uniform(7.0, 13.0):.1f}" stroke-linecap="butt"/>'
        )

    else:  # sharp_typography
        bg_badge = _rand_pastel(rng) if rng.random() < 0.5 else _rand_vivid(rng)
        ink = _rand_dark_ink(rng) if bg_badge.startswith("#e") or bg_badge.startswith("#f") or bg_badge.startswith("#d") else "#ffffff"
        elems.append(
            f'<rect x="{0.12*s:.1f}" y="{0.26*s:.1f}" width="{0.76*s:.1f}" height="{0.48*s:.1f}" '
            f'rx="{0.08*s:.1f}" fill="{bg_badge}"/>'
        )
        word = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=rng.randint(2, 4)))
        fs = int(s * rng.uniform(0.22, 0.28))
        elems.append(
            f'<text x="{cx:.1f}" y="{cy + fs*0.35:.1f}" text-anchor="middle" '
            f'font-family="Arial, Helvetica, sans-serif" font-weight="bold" font-size="{fs}" '
            f'fill="{ink}">{word}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 {s} {s}">'
        + "".join(elems)
        + "</svg>"
    )


def render_svg_to_hr_rgb(svg_text: str, hr_size: int = 256) -> np.ndarray | None:
    """Render SVG text via `resvg_py` over solid white -> `(hr_size, hr_size, 3)` RGB uint8."""
    try:
        png_bytes = resvg_py.svg_to_bytes(svg_text, width=hr_size, height=hr_size)
        rgba = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        canvas = Image.new("RGBA", (hr_size, hr_size), (255, 255, 255, 255))
        if rgba.size != (hr_size, hr_size):
            rgba.thumbnail((hr_size, hr_size), Image.Resampling.LANCZOS)
        ox = (hr_size - rgba.width) // 2
        oy = (hr_size - rgba.height) // 2
        canvas.paste(rgba, (ox, oy), rgba)
        arr = np.asarray(canvas.convert("RGB"), dtype=np.uint8)
        # Skip empty / near-blank renders
        fg_frac = float((np.abs(arr.astype(np.int16) - 255).max(axis=2) > 10).mean())
        if fg_frac < 0.015:
            return None
        return arr
    except Exception:
        return None


def degrade_hr_to_lr(
    hr_rgb: np.ndarray, rng: random.Random, scale: int = 4
) -> np.ndarray:
    """Simulate real raster web/stock degradation: blur + downscale + 4:2:0 JPEG compression."""
    H, W = hr_rgb.shape[:2]
    lr_w, lr_h = max(8, W // scale), max(8, H // scale)

    work = hr_rgb
    if rng.random() < 0.45:
        sigma = rng.uniform(0.25, 0.85)
        work = cv2.GaussianBlur(work, (0, 0), sigmaX=sigma)

    interp = rng.choice((cv2.INTER_AREA, cv2.INTER_CUBIC, cv2.INTER_LINEAR))
    lr = cv2.resize(work, (lr_w, lr_h), interpolation=interp)

    # JPEG compression via Pillow (subsampling: 2 -> 4:2:0, 1 -> 4:2:2, 0 -> 4:4:4)
    q1 = rng.randint(55, 96)
    sub = rng.choices((2, 1, 0), weights=(0.70, 0.15, 0.15), k=1)[0]
    buf = io.BytesIO()
    Image.fromarray(lr).save(buf, format="JPEG", quality=q1, subsampling=sub)
    buf.seek(0)
    lr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    if rng.random() < 0.20:
        q2 = rng.randint(65, 95)
        buf2 = io.BytesIO()
        Image.fromarray(lr).save(buf2, format="JPEG", quality=q2, subsampling=2)
        buf2.seek(0)
        lr = np.asarray(Image.open(buf2).convert("RGB"), dtype=np.uint8)

    if rng.random() < 0.20:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(
            0.0, rng.uniform(0.6, 2.0), size=lr.shape
        )
        lr = np.clip(lr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    return lr


def _save_rgb(path: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")


def _extract_hr_crops_from_rasters(
    hr_dir: str, hr_size: int, max_crops_per_img: int = 16
) -> list[np.ndarray]:
    crops: list[np.ndarray] = []
    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    for root, _, files in os.walk(hr_dir):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in exts:
                continue
            p = os.path.join(root, fn)
            bgr = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or min(bgr.shape[:2]) < hr_size:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            H, W = rgb.shape[:2]
            taken = 0
            for y in range(0, H - hr_size + 1, hr_size):
                for x in range(0, W - hr_size + 1, hr_size):
                    tile = rgb[y:y + hr_size, x:x + hr_size]
                    fg_frac = float((np.abs(tile.astype(np.int16) - 255).max(axis=2) > 10).mean())
                    if 0.02 <= fg_frac <= 0.98:
                        crops.append(tile)
                        taken += 1
                        if taken >= max_crops_per_img:
                            break
                if taken >= max_crops_per_img:
                    break
    return crops


def build_dataset(
    out_dir: str,
    svg_dir: str | None = None,
    hr_dir: str | None = None,
    procedural: int = 0,
    hr_size: int = 256,
    scale: int = 4,
    val_ratio: float = 0.1,
    seed: int = 42,
    preview_path: str | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    samples: list[tuple[str, np.ndarray]] = []

    if svg_dir and os.path.isdir(svg_dir):
        svg_files = sorted(str(p) for p in Path(svg_dir).rglob("*.svg"))
        for idx, sp in enumerate(tqdm(svg_files, desc="Rendering SVGs")):
            try:
                with open(sp, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                hr = render_svg_to_hr_rgb(txt, hr_size=hr_size)
                if hr is not None:
                    samples.append((f"svg_{idx:06d}", hr))
            except Exception:
                continue

    if hr_dir and os.path.isdir(hr_dir):
        for idx, tile in enumerate(_extract_hr_crops_from_rasters(hr_dir, hr_size=hr_size)):
            samples.append((f"hr_{idx:06d}", tile))

    for i in tqdm(range(procedural), desc="Procedural SVGs"):
        cat = CATEGORIES[i % len(CATEGORIES)]
        svg_txt = generate_procedural_svg(rng, category=cat, size=hr_size)
        hr = render_svg_to_hr_rgb(svg_txt, hr_size=hr_size)
        if hr is not None:
            samples.append((f"proc_{cat}_{i:06d}", hr))

    rng.shuffle(samples)
    if not samples:
        raise RuntimeError("No training samples generated; specify --svg-dir, --hr-dir, or --procedural > 0")

    n_val = max(1, int(round(len(samples) * val_ratio))) if len(samples) >= 5 else 1
    val_samples = samples[:n_val]
    train_samples = samples[n_val:] if len(samples) > n_val else samples

    train_hr_dir = os.path.join(out_dir, "train", "hr")
    val_hr_dir = os.path.join(out_dir, "val", "hr")
    val_lr_dir = os.path.join(out_dir, "val", "lr")
    os.makedirs(train_hr_dir, exist_ok=True)
    os.makedirs(val_hr_dir, exist_ok=True)
    os.makedirs(val_lr_dir, exist_ok=True)

    for name, hr in train_samples:
        _save_rgb(os.path.join(train_hr_dir, f"{name}.png"), hr)

    preview_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for name, hr in val_samples:
        lr = degrade_hr_to_lr(hr, rng, scale=scale)
        _save_rgb(os.path.join(val_hr_dir, f"{name}.png"), hr)
        _save_rgb(os.path.join(val_lr_dir, f"{name}.png"), lr)
        if len(preview_pairs) < 8:
            preview_pairs.append((lr, hr))

    if preview_path and preview_pairs:
        _write_preview_sheet(preview_pairs, preview_path, scale=scale)

    meta = {
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "hr_size": hr_size,
        "scale": scale,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _write_preview_sheet(
    pairs: list[tuple[np.ndarray, np.ndarray]], out_path: str, scale: int = 4
) -> None:
    cols = 2
    pad = 10
    tw, th = pairs[0][1].shape[1], pairs[0][1].shape[0]
    strip_w = tw * 2 + 6
    strip_h = th + 24
    rows = (len(pairs) + cols - 1) // cols
    W = pad * 2 + cols * strip_w + (cols - 1) * pad
    H = pad * 2 + rows * strip_h + (rows - 1) * pad
    sheet = Image.new("RGB", (W, H), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)

    for idx, (lr, hr) in enumerate(pairs):
        r, c = divmod(idx, cols)
        x = pad + c * (strip_w + pad)
        y = pad + r * (strip_h + pad)
        lr_up = cv2.resize(lr, (tw, th), interpolation=cv2.INTER_NEAREST)
        sheet.paste(Image.fromarray(lr_up), (x, y + 20))
        sheet.paste(Image.fromarray(hr), (x + tw + 6, y + 20))
        draw.text((x + 4, y + 2), f"#{idx+1}  LR {scale}x JPEG  vs  HR 4x Crisp GT", fill=(230, 236, 245))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Build synthetic 4x vector restorer dataset")
    p.add_argument("--out-dir", required=True, help="Output dataset root (`train/hr`, `val/hr`, `val/lr`)")
    p.add_argument("--svg-dir", help="Optional folder of clean .svg files")
    p.add_argument("--hr-dir", help="Optional folder of clean high-res PNG/JPG files")
    p.add_argument("--procedural", type=int, default=0, help="Number of procedural hard-example SVGs to add")
    p.add_argument("--hr-size", type=int, default=256, help="HR square target resolution (divisible by scale)")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preview", help="Optional output PNG path showing [LR nearest | HR GT] preview pairs")
    args = p.parse_args()

    meta = build_dataset(
        out_dir=args.out_dir,
        svg_dir=args.svg_dir,
        hr_dir=args.hr_dir,
        procedural=args.procedural,
        hr_size=args.hr_size,
        scale=args.scale,
        val_ratio=args.val_ratio,
        seed=args.seed,
        preview_path=args.preview,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
