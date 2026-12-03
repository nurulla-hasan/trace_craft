"""Synthetic Vector-Clean 4x Dataset Generator (Phase 2 v2).

Generates `(1x JPEG-degraded LR, 4x crisp HR)` training & validation pairs from:
  1. Real `.svg` files (`--svg-dir`, rendered crisp via `resvg_py` over white background,
     with smart colorization for pure-black monochrome brand/icon packs)
  2. Clean high-resolution PNG/JPG illustrations (`--hr-dir`, tiled into flat/crisp HR crops)
  3. Procedural hard-example SVGs (`--procedural N`) across 9 categories targeting every
     known failure mode: pale pastel V-clefts, two-tone dark+pastel fills, 1px whiskers/spines,
     dark-chocolate outlines next to dark-brown fills, geometric logos, sharp typography,
     rotated razor-sharp 90-degree box/bar corners, acute stars/spikes, and dense stripes/checks.

Streaming multi-process design keeps peak RAM < 200 MB even for 35,000+ images.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
import random
import re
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
    "sharp_rect_corners",
    "sharp_star_spikes",
    "dense_stripes_checks",
    "collinear_tjunction",
    "tilted_parallel_ribs",
    "tight_outline_pinch",
    "ultra_thin_dark_ribs",
    "small_glossy_accents",
    "thin_eye_rings_and_pupils",
    "heavy_jpeg_purple_shading",
)


def _hex_to_rgb_t(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{max(0, min(255, int(rgb[0]))):02x}{max(0, min(255, int(rgb[1]))):02x}{max(0, min(255, int(rgb[2]))):02x}"

_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b")
_SVG_OPEN_TAG_RE = re.compile(r"<svg\b([^>]*)>", re.IGNORECASE)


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
        (25, 132, 225), (242, 158, 42), (32, 178, 154), (218, 72, 146),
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


def _is_monochrome_svg(svg_text: str) -> bool:
    """Return True if an SVG contains no saturated/colored hex or rgb() values."""
    low = svg_text.lower()
    if "rgb(" in low or "hsl(" in low or "lineargradient" in low or "radialgradient" in low:
        return False
    for m in _HEX_COLOR_RE.finditer(low):
        hx = m.group(1)
        if len(hx) == 3:
            r, g, b = int(hx[0] * 2, 16), int(hx[1] * 2, 16), int(hx[2] * 2, 16)
        else:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
        if max(r, g, b) - min(r, g, b) > 18:
            return False
    return True


def _maybe_colorize_mono_svg(svg_text: str, rng: random.Random) -> str:
    """Randomly recolor pure-black monochrome SVGs (brand logos / line icons) into rich vector colors."""
    if rng.random() > 0.65 or not _is_monochrome_svg(svg_text):
        return svg_text

    fg = _rand_vivid(rng) if rng.random() < 0.80 else _rand_dark_ink(rng)
    out = re.sub(r"currentColor", fg, svg_text, flags=re.IGNORECASE)
    out = re.sub(r'((?:fill|stroke)\s*=\s*["\'])(?:#000000|#000|black)(["\'])', rf"\g<1>{fg}\g<2>", out, flags=re.IGNORECASE)
    out = re.sub(r"((?:fill|stroke)\s*:\s*)(?:#000000|#000|black)\b", rf"\g<1>{fg}", out, flags=re.IGNORECASE)

    # For SVGs with implicit black fill (e.g., Simple Icons), set root fill on <svg>
    def _inject_fill(match: re.Match[str]) -> str:
        attrs = match.group(1)
        if re.search(r'\bfill\s*=', attrs, re.IGNORECASE):
            return match.group(0)
        return f'<svg{attrs} fill="{fg}">'

    out = _SVG_OPEN_TAG_RE.sub(_inject_fill, out, count=1)
    return out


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
        elems.append(
            f'<defs><clipPath id="cp"><ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{r:.1f}" ry="{r*0.78:.1f}"/></clipPath></defs>'
        )
        elems.append(
            f'<g clip-path="url(#cp)">'
            f'<rect x="0" y="0" width="{s}" height="{s}" fill="{dark_top}"/>'
            f'<path d="M0,{y_split:.1f} Q{cx:.1f},{y_split - 0.10*s:.1f} {s},{y_split + 0.04*s:.1f} L{s},{s} L0,{s} Z" fill="{pale_bot}"/>'
            f'</g>'
        )
        fx = cx + rng.uniform(0.02, 0.12) * s
        elems.append(f'<polygon points="{fx:.1f},{cy + 0.14*s:.1f} {fx + 0.18*s:.1f},{cy + 0.34*s:.1f} {fx - 0.06*s:.1f},{cy + 0.28*s:.1f}" fill="{dark_top}"/>')
        elems.append(f'<circle cx="{cx - 0.18*s:.1f}" cy="{cy - 0.06*s:.1f}" r="{rng.uniform(4.5, 7.5):.1f}" fill="#121215"/>')

    elif cat == "thin_filaments":
        body_c = _rand_vivid(rng)
        accent_c = _rand_pastel(rng) if rng.random() < 0.5 else _rand_vivid(rng)
        elems.append(f'<ellipse cx="{cx - 0.10*s:.1f}" cy="{cy + 0.05*s:.1f}" rx="{0.18*s:.1f}" ry="{0.13*s:.1f}" fill="{body_c}"/>')
        n_fil = rng.randint(4, 7)
        for i in range(n_fil):
            sw = rng.uniform(4.0, 7.5)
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

    elif cat == "sharp_rect_corners":
        # Directly targets rotated 90-degree squares/rectangles, sharp bars, and crisp cutouts
        c1 = _rand_vivid(rng)
        c2 = _rand_pastel(rng) if rng.random() < 0.6 else _rand_vivid(rng)
        c3 = _rand_vivid(rng) if rng.random() < 0.7 else _rand_dark_ink(rng)
        bw = rng.uniform(0.44, 0.62) * s
        bh = rng.uniform(0.42, 0.62) * s
        ang = rng.uniform(-35.0, 35.0)
        elems.append(
            f'<rect x="{cx - bw*0.5:.1f}" y="{cy - bh*0.5:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{c1}"/>'
        )
        style = rng.randrange(3)
        if style == 0:
            # Crisp inner circle + razor-sharp rectangular bar (no rounded caps!)
            ir = min(bw, bh) * rng.uniform(0.32, 0.42)
            bar_w = ir * rng.uniform(1.15, 1.50)
            bar_h = rng.uniform(10.0, 22.0)
            bar_ang = rng.choice([0.0, ang, 90.0])
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{ir:.1f}" fill="{c2}"/>')
            elems.append(
                f'<rect x="{cx - bar_w*0.5:.1f}" y="{cy - bar_h*0.5:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                f'transform="rotate({bar_ang:.1f} {cx:.1f} {cy:.1f})" fill="{c3}"/>'
            )
        elif style == 1:
            # Nested sharp 90-degree square frame + crisp inner diamond/plus
            iw, ih = bw * 0.58, bh * 0.58
            elems.append(
                f'<rect x="{cx - iw*0.5:.1f}" y="{cy - ih*0.5:.1f}" width="{iw:.1f}" height="{ih:.1f}" '
                f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{c2}"/>'
            )
            arm = min(iw, ih) * 0.36
            thk = rng.uniform(10.0, 18.0)
            elems.append(
                f'<g transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})">'
                f'<rect x="{cx - arm:.1f}" y="{cy - thk*0.5:.1f}" width="{2*arm:.1f}" height="{thk:.1f}" fill="{c3}"/>'
                f'<rect x="{cx - thk*0.5:.1f}" y="{cy - arm:.1f}" width="{thk:.1f}" height="{2*arm:.1f}" fill="{c3}"/>'
                f'</g>'
            )
        else:
            # Sharp chevron / right-angle L-brackets
            sz = min(bw, bh) * 0.34
            elems.append(
                f'<polygon points="{cx - sz:.1f},{cy - sz*0.7:.1f} {cx + sz:.1f},{cy - sz*0.7:.1f} '
                f'{cx + sz:.1f},{cy - sz*0.15:.1f} {cx - sz*0.25:.1f},{cy - sz*0.15:.1f} '
                f'{cx - sz*0.25:.1f},{cy + sz*0.85:.1f} {cx - sz:.1f},{cy + sz*0.85:.1f}" '
                f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{c2}"/>'
            )

    elif cat == "sharp_star_spikes":
        # Razor-sharp acute corners (stars, sunbursts, lightning bolts, crowns)
        c1 = _rand_vivid(rng)
        c2 = _rand_pastel(rng) if rng.random() < 0.5 else _rand_vivid(rng)
        ink = _rand_dark_ink(rng)
        n_pts = rng.choice([5, 6, 7, 8])
        r_out = rng.uniform(0.32, 0.42) * s
        r_in = r_out * rng.uniform(0.36, 0.52)
        rot = rng.uniform(0.0, math.pi)
        pts = []
        for k in range(2 * n_pts):
            rr = r_out if k % 2 == 0 else r_in
            a = rot + k * math.pi / n_pts
            pts.append(f"{cx + rr * math.cos(a):.1f},{cy + rr * math.sin(a):.1f}")
        stroke_attr = f' stroke="{ink}" stroke-width="{rng.uniform(5.0, 9.0):.1f}" stroke-linejoin="miter"' if rng.random() < 0.55 else ""
        elems.append(f'<polygon points="{" ".join(pts)}" fill="{c1}"{stroke_attr}/>')
        # Inner sharp triangle / diamond accent
        r_mid = r_in * rng.uniform(0.50, 0.72)
        tri = [
            f"{cx + r_mid * math.cos(rot + 2*math.pi*k/3):.1f},{cy + r_mid * math.sin(rot + 2*math.pi*k/3):.1f}"
            for k in range(3)
        ]
        elems.append(f'<polygon points="{" ".join(tri)}" fill="{c2}"/>')

    elif cat == "dense_stripes_checks":
        # Alternating crisp stripes, checkerboards, and sharp parallel ribs
        c1 = _rand_vivid(rng)
        c2 = _rand_pastel(rng) if rng.random() < 0.55 else _rand_vivid(rng)
        ink = _rand_dark_ink(rng)
        bw, bh = rng.uniform(0.52, 0.68) * s, rng.uniform(0.52, 0.68) * s
        x0, y0 = cx - bw * 0.5, cy - bh * 0.5
        ang = rng.uniform(-20.0, 20.0)
        elems.append(
            f'<defs><clipPath id="sc"><rect x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bh:.1f}"/></clipPath></defs>'
        )
        inner: list[str] = [f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{c2}"/>']
        if rng.random() < 0.55:
            # Crisp parallel stripes
            n_st = rng.randint(5, 8)
            step = bh / n_st
            for k in range(0, n_st, 2):
                inner.append(f'<rect x="{x0:.1f}" y="{y0 + k*step:.1f}" width="{bw:.1f}" height="{step*0.92:.1f}" fill="{c1}"/>')
        else:
            # Crisp checkerboard grid
            g = rng.choice([4, 5, 6])
            cw, ch = bw / g, bh / g
            for r_i in range(g):
                for c_i in range(g):
                    if (r_i + c_i) % 2 == 0:
                        inner.append(f'<rect x="{x0 + c_i*cw:.1f}" y="{y0 + r_i*ch:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="{c1}"/>')
        elems.append(f'<g transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})">')
        elems.append(f'<g clip-path="url(#sc)">' + "".join(inner) + "</g>")
        if rng.random() < 0.6:
            elems.append(
                f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'fill="none" stroke="{ink}" stroke-width="{rng.uniform(7.0, 12.0):.1f}" stroke-linejoin="miter"/>'
            )
        elems.append("</g>")

    elif cat == "collinear_tjunction":
        # Medium-tone flat fill + nested collinear dark-tone bars meeting a thick warm dark-ink diagonal divider
        ink_hx = _rand_dark_ink(rng)
        fill_hx = _rand_dark_brown(rng) if rng.random() < 0.45 else _rand_vivid(rng)
        i_rgb = _hex_to_rgb_t(ink_hx)
        f_rgb = _hex_to_rgb_t(fill_hx)
        # Blend fill somewhat brighter when dark brown so collinear midtone has clean separation
        if sum(f_rgb) < 240:
            f_rgb = tuple(min(235, int(v * 1.45 + 15)) for v in f_rgb)
            fill_hx = _rgb_to_hex(f_rgb)
        t_mid = rng.uniform(0.46, 0.70)
        leg_hx = _rgb_to_hex(tuple(int(round(i_rgb[k] + t_mid * (f_rgb[k] - i_rgb[k]))) for k in range(3)))
        bot_hx = rng.choice(["#c5c9ca", _rand_pastel(rng), _rand_vivid(rng)])

        bx, by = 0.14 * s, 0.08 * s
        bw, bh = 0.72 * s, 0.80 * s
        y_split_l = 0.46 * s + rng.uniform(-0.06, 0.06) * s
        y_split_r = 0.56 * s + rng.uniform(-0.06, 0.06) * s
        sw = rng.uniform(11.0, 16.0)
        rot_a = rng.uniform(-6.0, 6.0)

        elems.append(f'<g transform="rotate({rot_a:.1f} {cx:.1f} {cy:.1f})">')
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{fill_hx}"/>')
        # 2 or 3 crisp inner rectangular square frames whose legs hit the diagonal divider cleanly
        n_cols = rng.choice([2, 3])
        col_w = (bw - 0.10 * s) / n_cols
        bar_sw = rng.uniform(8.0, 12.0)
        for ci in range(n_cols):
            rx_c = bx + 0.06 * s + ci * col_w
            rw_c = col_w * 0.76
            elems.append(
                f'<rect x="{rx_c:.1f}" y="{by + 0.06*s:.1f}" width="{rw_c:.1f}" height="{0.56*s:.1f}" '
                f'rx="3" fill="none" stroke="{leg_hx}" stroke-width="{bar_sw:.1f}"/>'
            )
        # Diagonal wrapper polygon + thick warm dark-ink divider & outer border
        elems.append(
            f'<polygon points="{bx:.1f},{y_split_l:.1f} {bx+bw:.1f},{y_split_r:.1f} {bx+bw:.1f},{by+bh:.1f} {bx:.1f},{by+bh:.1f}" fill="{bot_hx}"/>'
        )
        elems.append(
            f'<line x1="{bx:.1f}" y1="{y_split_l:.1f}" x2="{bx+bw:.1f}" y2="{y_split_r:.1f}" stroke="{ink_hx}" stroke-width="{sw:.1f}" stroke-linecap="round"/>'
        )
        elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="none" stroke="{ink_hx}" stroke-width="{sw:.1f}" stroke-linejoin="round"/>'
        )
        elems.append("</g>")

    elif cat == "tilted_parallel_ribs":
        # Fluted cup/panel with 6-9 narrow tilted ribs of two close hues + scalloped dark rim
        ink_hx = _rand_dark_ink(rng)
        pal_pairs = [
            ("#d6863d", "#944a1e", "#aa5a2a"),
            ("#e9aa6b", "#b86d35", "#c97c3e"),
            ("#f5c238", "#c48418", "#db9e24"),
            ("#6bc4d9", "#34849c", "#47a3ba"),
        ]
        rib_light, rib_dark, cap_hx = rng.choice(pal_pairs)
        top_x0, top_x1 = 0.08 * s, 0.92 * s
        bot_x0, bot_x1 = 0.22 * s, 0.78 * s
        y_top, y_bot = 0.28 * s, 0.84 * s
        sw = rng.uniform(11.0, 15.0)
        cup_poly = f"{top_x0:.1f},{y_top:.1f} {top_x1:.1f},{y_top:.1f} {bot_x1:.1f},{y_bot:.1f} {bot_x0:.1f},{y_bot:.1f}"
        elems.append(f'<defs><clipPath id="cup_cp"><polygon points="{cup_poly}"/></clipPath></defs>')
        inner_r = [f'<rect x="0" y="0" width="{s}" height="{s}" fill="{rib_light}"/>']
        n_ribs = rng.randint(6, 9)
        for ri in range(n_ribs):
            t0 = (ri + 0.15) / n_ribs
            t1 = t0 + 0.42 / n_ribs
            xt0 = top_x0 + t0 * (top_x1 - top_x0)
            xt1 = top_x0 + t1 * (top_x1 - top_x0)
            xb0 = bot_x0 + t0 * (bot_x1 - bot_x0)
            xb1 = bot_x0 + t1 * (bot_x1 - bot_x0)
            inner_r.append(
                f'<polygon points="{xt0:.1f},{y_top:.1f} {xt1:.1f},{y_top:.1f} {xb1:.1f},{y_bot:.1f} {xb0:.1f},{y_bot:.1f}" fill="{rib_dark}"/>'
            )
        elems.append(f'<g clip-path="url(#cup_cp)">{"".join(inner_r)}</g>')
        elems.append(f'<polygon points="{cup_poly}" fill="none" stroke="{ink_hx}" stroke-width="{sw:.1f}" stroke-linejoin="round"/>')
        # Wavy/scalloped top cap over the ribs
        wave_pts = [f"{top_x0 - 4:.1f},{0.12*s:.1f}", f"{top_x1 + 4:.1f},{0.12*s:.1f}"]
        steps_w = 12
        for wi in range(steps_w, -1, -1):
            wx = (top_x0 - 4) + ((top_x1 - top_x0 + 8) * wi / steps_w)
            wy = y_top + 0.04 * s * (1 if wi % 2 == 0 else -1)
            wave_pts.append(f"{wx:.1f},{wy:.1f}")
        elems.append(f'<polygon points="{" ".join(wave_pts)}" fill="{cap_hx}" stroke="{ink_hx}" stroke-width="{sw:.1f}" stroke-linejoin="round"/>')

    elif cat == "tight_outline_pinch":
        # Tightly packed cel-shaded ovals (including dark brown next to vivid yellow/orange) with warm dark outlines & narrow white pinch gaps
        ink_hx = _rand_dark_ink(rng)
        colors = [_rand_dark_brown(rng), "#ffcc11", "#ff7a08", "#73c73d", "#e83131"]
        rng.shuffle(colors)
        sw = rng.uniform(11.0, 15.0)
        centers = [
            (0.32 * s, 0.30 * s),
            (0.68 * s, 0.32 * s),
            (0.30 * s, 0.68 * s),
            (0.68 * s, 0.68 * s),
            (0.50 * s, 0.49 * s),
        ]
        for (ox, oy), col in zip(centers, colors):
            rx_o = rng.uniform(0.16, 0.21) * s
            ry_o = rng.uniform(0.12, 0.16) * s
            ang_o = rng.uniform(-22.0, 22.0)
            elems.append(
                f'<ellipse cx="{ox:.1f}" cy="{oy:.1f}" rx="{rx_o:.1f}" ry="{ry_o:.1f}" '
                f'transform="rotate({ang_o:.1f} {ox:.1f} {oy:.1f})" fill="{col}" stroke="{ink_hx}" stroke-width="{sw:.1f}"/>'
            )
            # Soft glossy highlight oval inside each bean
            c_rgb = _hex_to_rgb_t(col)
            hi_hx = _rgb_to_hex(tuple(min(252, int(v + 0.38 * (255 - v))) for v in c_rgb))
            elems.append(
                f'<ellipse cx="{ox - 0.03*s:.1f}" cy="{oy - 0.03*s:.1f}" rx="{rx_o*0.42:.1f}" ry="{ry_o*0.26:.1f}" '
                f'transform="rotate({ang_o - 10:.1f} {ox:.1f} {oy:.1f})" fill="{hi_hx}"/>'
            )

    elif cat == "ultra_thin_dark_ribs":
        # 0.8-1.4px at 1x (stroke 3.2-5.6 at 256 HR) dark ink ribs separating bright cream & yellow fills
        ink_hx = rng.choice(["#120b0c", "#1f0b06", _rand_dark_ink(rng)])
        fill_hx = rng.choice(["#f9ecc5", "#fef5d4", "#f9c268", "#ffcd57", "#fdf5d1"])
        outer_sw = rng.uniform(10.0, 13.0)
        thin_sw = rng.uniform(3.2, 5.6)
        bx, by = 0.14 * s, 0.16 * s
        bw, bh = 0.72 * s, 0.68 * s
        elems.append(f'<defs><clipPath id="utdr_cp"><rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{0.18*s:.1f}"/></clipPath></defs>')
        inner_r = [f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{fill_hx}"/>']
        n_divs = rng.randint(4, 6)
        for di in range(1, n_divs):
            x_top = bx + (bw * di / n_divs) + rng.uniform(-0.04, 0.04) * s
            x_bot = x_top + rng.uniform(-0.10, 0.10) * s
            ctrl_x = 0.5 * (x_top + x_bot) + rng.uniform(-0.08, 0.08) * s
            inner_r.append(
                f'<path d="M {x_top:.1f} {by:.1f} Q {ctrl_x:.1f} {cy:.1f} {x_bot:.1f} {by+bh:.1f}" '
                f'fill="none" stroke="{ink_hx}" stroke-width="{thin_sw:.1f}" stroke-linecap="round"/>'
            )
        if rng.random() < 0.6:
            y_mid = cy + rng.uniform(-0.10, 0.10) * s
            inner_r.append(
                f'<path d="M {bx:.1f} {y_mid:.1f} Q {cx:.1f} {y_mid + rng.uniform(-0.08, 0.08)*s:.1f} {bx+bw:.1f} {y_mid:.1f}" '
                f'fill="none" stroke="{ink_hx}" stroke-width="{thin_sw:.1f}"/>'
            )
        elems.append(f'<g clip-path="url(#utdr_cp)">{"".join(inner_r)}</g>')
        elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{0.18*s:.1f}" '
            f'fill="none" stroke="{ink_hx}" stroke-width="{outer_sw:.1f}"/>'
        )

    elif cat == "small_glossy_accents":
        # Tight dark-outlined candy blobs with crisp small highlights (10-28px at HR) & vivid rims
        ink_hx = _rand_dark_ink(rng)
        pairs = [
            ("#6d2e8c", "#ff8a24"),
            ("#a3389c", "#ffd426"),
            ("#5c2473", "#fb6f92"),
            ("#4e8f3d", "#eaff7b"),
            ("#6e3622", "#ffcc33"),
        ]
        base_hx, acc_hx = rng.choice(pairs)
        sw = rng.uniform(10.0, 14.0)
        rx1, ry1 = rng.uniform(0.24, 0.30) * s, rng.uniform(0.20, 0.26) * s
        ang = rng.uniform(-25.0, 25.0)
        elems.append(
            f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx1:.1f}" ry="{ry1:.1f}" '
            f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{base_hx}" stroke="{ink_hx}" stroke-width="{sw:.1f}"/>'
        )
        # Sharp contrasting shade band
        b_rgb = _hex_to_rgb_t(base_hx)
        shade_hx = _rgb_to_hex(tuple(max(12, int(v * 0.68)) for v in b_rgb))
        elems.append(
            f'<ellipse cx="{cx + 0.04*s:.1f}" cy="{cy + 0.06*s:.1f}" rx="{rx1*0.68:.1f}" ry="{ry1*0.52:.1f}" '
            f'transform="rotate({ang:.1f} {cx:.1f} {cy:.1f})" fill="{shade_hx}"/>'
        )
        # Small crisp vivid accent highlights (10-28px HR)
        for hx_off, hy_off, arx, ary in [
            (-0.10 * s, -0.07 * s, rng.uniform(8.0, 14.0), rng.uniform(5.0, 8.5)),
            (0.06 * s, 0.04 * s, rng.uniform(6.0, 11.0), rng.uniform(5.0, 8.0)),
        ]:
            elems.append(
                f'<ellipse cx="{cx + hx_off:.1f}" cy="{cy + hy_off:.1f}" rx="{arx:.1f}" ry="{ary:.1f}" '
                f'transform="rotate({ang - 15:.1f} {cx + hx_off:.1f} {cy + hy_off:.1f})" fill="{acc_hx}"/>'
            )

    elif cat == "thin_eye_rings_and_pupils":
        # Dark face + pale cream bandage stripe + concentric thin yellow/cream eye ring (5-8px HR) + dark pupil + specular dot
        ink_hx = rng.choice(["#180d0e", "#130407", _rand_dark_ink(rng)])
        face_hx = rng.choice(["#45344b", "#523e50", "#3a2b3f"])
        band_hx = rng.choice(["#f9ecc5", "#fdf5d1", "#fbebc3"])
        ring_hx = rng.choice(["#f8dc5e", "#fac069", "#fbebc3"])
        sw = rng.uniform(9.0, 12.5)
        elems.append(f'<rect x="{0.08*s:.1f}" y="{0.08*s:.1f}" width="{0.84*s:.1f}" height="{0.84*s:.1f}" rx="{0.14*s:.1f}" fill="{face_hx}" stroke="{ink_hx}" stroke-width="{sw:.1f}"/>')
        # Diagonal bandage / bone band
        band_y = 0.24 * s
        elems.append(
            f'<polygon points="{0.08*s:.1f},{band_y:.1f} {0.92*s:.1f},{band_y + 0.06*s:.1f} '
            f'{0.92*s:.1f},{band_y + 0.22*s:.1f} {0.08*s:.1f},{band_y + 0.16*s:.1f}" '
            f'fill="{band_hx}" stroke="{ink_hx}" stroke-width="{sw*0.85:.1f}"/>'
        )
        # Concentric eye with thin 5-8px iris ring
        for ex in (0.35 * s, 0.66 * s):
            ey = 0.64 * s + rng.uniform(-0.03, 0.03) * s
            r_out = rng.uniform(0.11, 0.14) * s
            ring_w = rng.uniform(5.2, 8.2)
            r_pup = max(6.0, r_out - ring_w)
            elems.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{r_out:.1f}" fill="{ring_hx}" stroke="{ink_hx}" stroke-width="{sw*0.85:.1f}"/>')
            elems.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="{r_pup:.1f}" fill="{ink_hx}"/>')
            dot_r = rng.uniform(3.2, 5.5)
            elems.append(f'<circle cx="{ex - r_pup*0.30:.1f}" cy="{ey - r_pup*0.30:.1f}" r="{dot_r:.1f}" fill="#ffffff"/>')

    elif cat == "heavy_jpeg_purple_shading":
        # 2/3-tone cel-shaded purple/olive/brown panels with diagonal ink cuts & 6-8px HR narrow gaps next to outline
        ink_hx = "#180404" if rng.random() < 0.6 else _rand_dark_ink(rng)
        pal_sets = [
            ("#602e7a", "#894cb0", "#3d1b52"),
            ("#5e8a38", "#84b84c", "#426325"),
            ("#743823", "#9b4d31", "#522419"),
        ]
        mid_hx, light_hx, dark_hx = rng.choice(pal_sets)
        sw = rng.uniform(10.0, 14.0)
        bx, by = 0.12 * s, 0.12 * s
        bw, bh = 0.76 * s, 0.76 * s
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{mid_hx}"/>')
        # Inner dark bevel box placed 6-8px inside outer dark border (tests narrow ridge gap!)
        gap_px = rng.uniform(6.0, 8.2)
        inset = sw * 0.5 + gap_px
        elems.append(
            f'<rect x="{bx + inset:.1f}" y="{by + inset:.1f}" width="{bw - 2*inset:.1f}" height="{bh - 2*inset:.1f}" '
            f'rx="4" fill="none" stroke="{dark_hx}" stroke-width="{rng.uniform(7.0, 10.0):.1f}"/>'
        )
        # Diagonal light shade & ink cut
        elems.append(
            f'<polygon points="{bx:.1f},{0.58*s:.1f} {bx+bw:.1f},{0.42*s:.1f} {bx+bw:.1f},{by+bh:.1f} {bx:.1f},{by+bh:.1f}" fill="{light_hx}"/>'
        )
        elems.append(
            f'<line x1="{bx:.1f}" y1="{0.58*s:.1f}" x2="{bx+bw:.1f}" y2="{0.42*s:.1f}" stroke="{ink_hx}" stroke-width="{sw*0.9:.1f}"/>'
        )
        elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="none" stroke="{ink_hx}" stroke-width="{sw:.1f}"/>')

    else:  # sharp_typography
        bg_badge = _rand_pastel(rng) if rng.random() < 0.5 else _rand_vivid(rng)
        ink = _rand_dark_ink(rng) if bg_badge.startswith("#e") or bg_badge.startswith("#f") or bg_badge.startswith("#d") else "#ffffff"
        rx = 0.0 if rng.random() < 0.5 else 0.08 * s
        elems.append(
            f'<rect x="{0.12*s:.1f}" y="{0.26*s:.1f}" width="{0.76*s:.1f}" height="{0.48*s:.1f}" '
            f'rx="{rx:.1f}" fill="{bg_badge}"/>'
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

    # 28% chance of subtle low-frequency JPEG panel/block shading bias on foreground pixels
    if rng.random() < 0.28:
        bias_g = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, 2.2, size=(4, 4, 3)).astype(np.float32)
        bias_up = cv2.resize(bias_g, (lr_w, lr_h), interpolation=cv2.INTER_CUBIC)
        fg_lr = np.max(255 - lr, axis=2, keepdims=True) > 12
        lr = np.clip(lr.astype(np.float32) + np.where(fg_lr, bias_up, 0.0), 0.0, 255.0).astype(np.uint8)

    q1 = rng.randint(38, 65) if rng.random() < 0.35 else rng.randint(60, 95)
    sub = rng.choices((2, 1, 0), weights=(0.70, 0.15, 0.15), k=1)[0]
    buf = io.BytesIO()
    Image.fromarray(lr).save(buf, format="JPEG", quality=q1, subsampling=sub)
    buf.seek(0)
    lr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    if rng.random() < 0.25:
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


def _render_and_write_task(task: tuple) -> tuple[bool, bool, str]:
    """Worker-safe streaming render & PNG writer (keeps peak memory tiny)."""
    kind, name, payload, is_val, hr_size, scale, seed, train_hr_dir, val_hr_dir, val_lr_dir = task
    rng = random.Random(seed)
    hr: np.ndarray | None = None

    if kind == "svg":
        try:
            with open(payload, "r", encoding="utf-8", errors="ignore") as f:
                raw_txt = f.read()
            colored = _maybe_colorize_mono_svg(raw_txt, rng)
            hr = render_svg_to_hr_rgb(colored, hr_size=hr_size)
            if hr is None and colored is not raw_txt:
                hr = render_svg_to_hr_rgb(raw_txt, hr_size=hr_size)
        except Exception:
            return False, is_val, name
    elif kind == "proc":
        svg_txt = generate_procedural_svg(rng, category=payload, size=hr_size)
        hr = render_svg_to_hr_rgb(svg_txt, hr_size=hr_size)
    else:
        return False, is_val, name

    if hr is None:
        return False, is_val, name

    if is_val:
        lr = degrade_hr_to_lr(hr, rng, scale=scale)
        _save_rgb(os.path.join(val_hr_dir, f"{name}.png"), hr)
        _save_rgb(os.path.join(val_lr_dir, f"{name}.png"), lr)
    else:
        _save_rgb(os.path.join(train_hr_dir, f"{name}.png"), hr)
    return True, is_val, name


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
    workers: int = 0,
) -> dict[str, Any]:
    rng = random.Random(seed)
    train_hr_dir = os.path.join(out_dir, "train", "hr")
    val_hr_dir = os.path.join(out_dir, "val", "hr")
    val_lr_dir = os.path.join(out_dir, "val", "lr")
    os.makedirs(train_hr_dir, exist_ok=True)
    os.makedirs(val_hr_dir, exist_ok=True)
    os.makedirs(val_lr_dir, exist_ok=True)

    # Collect lightweight descriptors before rendering so peak RAM stays < 200 MB
    descriptors: list[tuple[str, str, Any]] = []
    if svg_dir and os.path.isdir(svg_dir):
        svg_files = sorted(str(p) for p in Path(svg_dir).rglob("*.svg"))
        for idx, sp in enumerate(svg_files):
            descriptors.append(("svg", f"svg_{idx:06d}", sp))

    for i in range(procedural):
        cat = CATEGORIES[i % len(CATEGORIES)]
        descriptors.append(("proc", f"proc_{cat}_{i:06d}", cat))

    hr_crops: list[tuple[str, np.ndarray]] = []
    if hr_dir and os.path.isdir(hr_dir):
        for idx, tile in enumerate(_extract_hr_crops_from_rasters(hr_dir, hr_size=hr_size)):
            hr_crops.append((f"hr_{idx:06d}", tile))

    total_candidates = len(descriptors) + len(hr_crops)
    if total_candidates == 0:
        raise RuntimeError("No training samples generated; specify --svg-dir, --hr-dir, or --procedural > 0")

    rng.shuffle(descriptors)
    n_val_desc = max(1, int(round(len(descriptors) * val_ratio))) if len(descriptors) >= 5 else (1 if descriptors else 0)
    tasks = []
    for pos, (kind, name, payload) in enumerate(descriptors):
        is_val = pos < n_val_desc
        tasks.append((kind, name, payload, is_val, hr_size, scale, rng.randint(0, 2**31 - 1), train_hr_dir, val_hr_dir, val_lr_dir))

    eff_workers = int(workers) if workers > 0 else min(4, os.cpu_count() or 1)
    train_count = 0
    val_count = 0

    if eff_workers > 1 and len(tasks) >= 32:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            for ok, is_val, _ in tqdm(
                ex.map(_render_and_write_task, tasks, chunksize=32),
                total=len(tasks),
                desc=f"Building dataset ({eff_workers} workers)",
            ):
                if ok:
                    if is_val:
                        val_count += 1
                    else:
                        train_count += 1
    else:
        for task in tqdm(tasks, desc="Building dataset"):
            ok, is_val, _ = _render_and_write_task(task)
            if ok:
                if is_val:
                    val_count += 1
                else:
                    train_count += 1

    # Write raster HR crops directly
    if hr_crops:
        rng.shuffle(hr_crops)
        n_val_hr = max(1, int(round(len(hr_crops) * val_ratio))) if len(hr_crops) >= 5 else (1 if val_count == 0 else 0)
        for idx, (name, tile) in enumerate(hr_crops):
            if idx < n_val_hr:
                lr = degrade_hr_to_lr(tile, rng, scale=scale)
                _save_rgb(os.path.join(val_hr_dir, f"{name}.png"), tile)
                _save_rgb(os.path.join(val_lr_dir, f"{name}.png"), lr)
                val_count += 1
            else:
                _save_rgb(os.path.join(train_hr_dir, f"{name}.png"), tile)
                train_count += 1

    if train_count == 0 and val_count == 0:
        raise RuntimeError("All candidate SVGs failed to render.")

    if preview_path:
        val_files = sorted(str(p) for p in Path(val_lr_dir).glob("*.png"))[:8]
        preview_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for lp in val_files:
            hp = os.path.join(val_hr_dir, os.path.basename(lp))
            lr_bgr = cv2.imdecode(np.fromfile(lp, dtype=np.uint8), cv2.IMREAD_COLOR)
            hr_bgr = cv2.imdecode(np.fromfile(hp, dtype=np.uint8), cv2.IMREAD_COLOR)
            if lr_bgr is not None and hr_bgr is not None:
                preview_pairs.append((cv2.cvtColor(lr_bgr, cv2.COLOR_BGR2RGB), cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB)))
        if preview_pairs:
            _write_preview_sheet(preview_pairs, preview_path, scale=scale)

    meta = {
        "train_count": train_count,
        "val_count": val_count,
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
    p = argparse.ArgumentParser(description="Build synthetic 4x vector restorer dataset (v2)")
    p.add_argument("--out-dir", required=True, help="Output dataset root (`train/hr`, `val/hr`, `val/lr`)")
    p.add_argument("--svg-dir", help="Optional folder of clean .svg files")
    p.add_argument("--hr-dir", help="Optional folder of clean high-res PNG/JPG files")
    p.add_argument("--procedural", type=int, default=0, help="Number of procedural hard-example SVGs to add")
    p.add_argument("--hr-size", type=int, default=256, help="HR square target resolution (divisible by scale)")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0, help="Parallel render workers (0 = auto up to 4)")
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
        workers=args.workers,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
