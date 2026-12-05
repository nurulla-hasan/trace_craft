"""Universal high-precision image -> SVG vectorizer (Smart Path A).

    python build_planar.py input.jpg output.svg [clean|faithful]

Auto-routes between:
  1. Monochrome / 2-color line-art & typography (0% AI): Marching Squares + Dual-Contouring Corner Sharpening
     + Global MDL DP (L/A/C) + G2 Curvature-Energy Polishing -> pure single-ink evenodd SVG.
  2. Colored flat / cel-shaded / outlined illustrations: Local AI 4x restoration (with raw-1x hallucination
     & thin-filament guards) + Continuous Sub-Pixel Shared-Edge Refinement + Global MDL DP + G2 Fairing
     + CIE Lab palette consolidation across ALL foreground components on the canvas (icons + text).
"""
import os, sys, threading, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from . import planar
from . import segment as SEG
from . import palette as PAL
from . import monochrome as MONO
from . import _jit_kernels as JK
from .canvas_partition import split_grid_masked, partition_canvas_components
from .color_consolidate import (
    bounded_palette,
    consolidate_colors_tol,
    consolidate_colors,
    _resolve_seam_tokens,
    consolidate_colors_lab,
)


def _solve_component_v2(task):
    """Top-level multiprocessing worker for one isolated colored component."""
    idx, box, crop, up_crop, cfg = task
    x0, y0, x1, y1 = box
    L, pal, den, (w, h) = SEG.segment_sticker(crop, up_4x=up_crop, sheet_palette=cfg.get('sheet_palette'), **cfg['override'])
    critic_stats = {}
    use_cutout = bool(cfg.get('include_bg', True))
    res, _, regs = planar.planar_group(
        L, pal[:, ::-1], 0, 0, S=SEG.SCALE, err=cfg['err'], smooth=cfg['smooth'], den=den,
        return_regions=True, snap_tol=cfg['snap_tol'], merge_tol=cfg['merge_tol'],
        simplify=cfg['simplify'], max_dev=cfg['max_dev'], max_dc=cfg['max_dc'],
        prim_tol=cfg['prim_tol'], halo_clean=cfg['halo_clean'], seam_tokens=True,
        clip_id=None if use_cutout else f'cp-{idx:02d}', subpixel=cfg['subpixel'], mdl_solver=cfg['mdl_solver'],
        raw_crop=crop, pad=8, critic_stats_out=critic_stats,
        line_tol=cfg['line_tol'], arc_tol=cfg['arc_tol'], quad_tol=cfg['quad_tol'],
        sil_ox=float(x0 - 8), sil_oy=float(y0 - 8), return_layers=use_cutout,
    )
    if use_cutout:
        seams_inner, sil_d, fills_inner = res
        seam_g = f'<g transform="translate({x0-8},{y0-8})">{seams_inner}</g>' if seams_inner else ''
        fill_g = f'<g id="icon-{idx:02d}" transform="translate({x0-8},{y0-8})">{fills_inner}</g>'
        return idx, (seam_g, sil_d, fill_g), regs, critic_stats
    return idx, f'<g id="icon-{idx:02d}" transform="translate({x0-8},{y0-8})">{res}</g>', regs, critic_stats


def vectorize_array(img, segmenter='v2', ai_upscale=True, ai_model='auto', err=0.95, smooth=24, fill_tol=0, ink_tol=0, seeds=(1, 2, 3), rows=5, cols=10, palette_k=0, palette_tol=0.0, palette_de=8.5, regions_out=None, snap_tol=16.0, merge_tol=13.0, simplify=50e3, line_tol=0.08, arc_tol=0.12, quad_tol=0.16, max_dev=1.4, max_dc=70.0, prim_tol=0.32, halo_clean=True, pre_path=None, auto_mono=True, force_mono=False, universal_split=True, subpixel=True, mdl_solver=True, workers=0, up_sheet_cache=None, include_bg=True, **override):
    """Vectorize an in-memory BGR uint8 ndarray -> `(svg_str, meta_dict)`."""
    H, W = img.shape[:2]

    # Auto-detect (or force) pure monochrome / 2-color line-art & typography (0% AI!)
    if force_mono or auto_mono:
        is_mono, ink_bgr, ink_hex = MONO.detect_monochrome(img)
        if force_mono or is_mono:
            out, st = MONO.vectorize_monochrome(
                img, ink_bgr=ink_bgr, ink_hex=ink_hex, workers=workers, include_bg=include_bg
            )
            return out, {
                'mode': 'binary',
                'width': W,
                'height': H,
                'regions': int(st.get('groups', 1)),
                'paths': out.count('<path') + out.count('<circle') + out.count('<ellipse') + out.count('<rect') - (1 if include_bg else 0),
                'bytes': len(out.encode('utf-8')),
            }

    parts = []; all_regions = []
    if ai_upscale:
        up_sheet = up_sheet_cache if up_sheet_cache is not None else SEG.ai_upscale_sheet(img, model=ai_model, scale=SEG.SCALE)
    else:
        up_sheet = None

    cells = partition_canvas_components(img) if universal_split else split_grid_masked(img, 12, 0, cols=cols, rows=rows)
    if not cells:
        bg_rect = f'<rect id="background" width="{W}" height="{H}" fill="#ffffff"/>\n' if include_bg else ''
        empty_svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n{bg_rect}</svg>\n'
        return empty_svg, {'mode': 'color', 'width': W, 'height': H, 'regions': 0, 'paths': 0, 'bytes': len(empty_svg.encode('utf-8'))}

    sheet_palette = None
    if len(cells) >= 4 and palette_de >= 6.0:
        sheet_palette = PAL.discover_sheet_palette(
            up_sheet if up_sheet is not None else img, merge_de=5.5, is_ai=(up_sheet is not None)
        )

    cfg = dict(
        err=err, smooth=smooth, snap_tol=snap_tol, merge_tol=merge_tol, simplify=simplify,
        max_dev=max_dev, max_dc=max_dc, prim_tol=prim_tol, halo_clean=halo_clean,
        line_tol=line_tol, arc_tol=arc_tol, quad_tol=quad_tol, subpixel=subpixel,
        mdl_solver=mdl_solver, sheet_palette=sheet_palette, include_bg=include_bg, override=override,
    )
    tasks = []
    for i, ((x0, y0, x1, y1), crop) in enumerate(cells, 1):
        up_crop = None
        if up_sheet is not None:
            S = SEG.SCALE
            up_crop = up_sheet[y0 * S:y1 * S, x0 * S:x1 * S].copy()
            raw_c = img[y0:y1, x0:x1]
            masked_out = (crop == 255).all(2) & ~((raw_c == 255).all(2))
            if masked_out.any():
                m4 = cv2.resize(masked_out.astype(np.uint8), (up_crop.shape[1], up_crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                up_crop[m4] = 255
        tasks.append((i, (x0, y0, x1, y1), crop, up_crop, cfg))
    up_sheet = None

    main_file = getattr(sys.modules.get('__main__'), '__file__', '') or ''
    is_main_thread = threading.current_thread() is threading.main_thread()
    can_mp = (
        is_main_thread
        and os.path.isfile(main_file)
        and main_file.lower().endswith('.py')
        and 'uvicorn' not in main_file.lower()
        and not os.environ.get('RUN_MAIN')
    )
    tasks.sort(key=lambda t: -(t[2].shape[0] * t[2].shape[1]))
    eff_workers = workers if workers > 0 else (min(8, max(1, (os.cpu_count() or 2) - 1)) if len(tasks) >= 4 else 1)
    results = None
    if eff_workers > 1 and can_mp:
        try:
            ex = JK.get_process_pool(eff_workers)
            results = list(ex.map(_solve_component_v2, tasks))
        except BrokenProcessPool:
            JK.evict_process_pool(eff_workers)
            results = None
    if results is None and eff_workers > 1:
        old_cv_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            with ThreadPoolExecutor(max_workers=eff_workers) as ex:
                results = list(ex.map(_solve_component_v2, tasks))
        finally:
            cv2.setNumThreads(old_cv_threads)
    elif results is None:
        results = [_solve_component_v2(t) for t in tasks]
    critic_totals = {'dropout_px_4x': 0, 'color_fixes': 0}
    seam_parts, sil_parts = [], []
    for _, payload, regs, c_st in sorted(results, key=lambda r: r[0]):
        all_regions += regs
        if include_bg:
            seam_g, sil_d, fill_g = payload
            if seam_g:
                seam_parts.append(seam_g)
            if sil_d:
                sil_parts.append(sil_d)
            parts.append(fill_g)
        else:
            parts.append(payload)
        critic_totals['dropout_px_4x'] += int(c_st.get('dropout_px_4x', 0))
        critic_totals['color_fixes'] += int(c_st.get('color_fixes', 0))

    if include_bg:
        seams_group = (
            '<g id="seams" stroke-width="2.00" fill="none" stroke-linecap="butt">'
            + ''.join(seam_parts) + '</g>\n'
        ) if seam_parts else ''
        sil_all = ''.join(sil_parts)
        bg_el = f'<path id="background" fill="#ffffff" fill-rule="evenodd" d="M0 0H{W}V{H}H0z{sil_all}"/>\n'
        out = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'{seams_group}{bg_el}' + '\n'.join(parts) + '\n</svg>\n'
        )
    else:
        out = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            + '\n'.join(parts) + '\n</svg>\n'
        )
    if regions_out is not None: regions_out.extend(all_regions)
    if pre_path:
        import json
        with open(pre_path, 'w', encoding='utf-8') as f_pre:
            f_pre.write(_resolve_seam_tokens(out))
        with open(pre_path + '.regions.json', 'w', encoding='utf-8') as f_reg:
            json.dump(all_regions, f_reg)
    if palette_de:
        out, _ = consolidate_colors_lab(out, all_regions, de_tol=palette_de)
    else:
        if palette_k: out = consolidate_colors(out, all_regions, palette_k)
        if palette_tol: out = consolidate_colors_tol(out, all_regions, palette_tol)
        out = _resolve_seam_tokens(out)
    n_paths = out.count('<path') + out.count('<circle') + out.count('<ellipse') + out.count('<rect') - (1 if include_bg else 0)
    return out, {
        'mode': 'color',
        'width': W,
        'height': H,
        'regions': len(parts),
        'paths': max(0, n_paths),
        'bytes': len(out.encode('utf-8')),
        'critic_repairs': critic_totals,
    }


def build(src_path, dst_path, **kwargs):
    data = np.fromfile(src_path, dtype=np.uint8)
    raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size > 0 else None
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {src_path}")
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.ndim == 2:
        img = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        a = raw[:, :, 3:4].astype(np.float32) / 255.0
        img = np.clip(raw[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
    else:
        img = raw[:, :, :3]
    out, _ = vectorize_array(img, **kwargs)
    with open(dst_path, 'w', encoding='utf-8') as f_out:
        f_out.write(out)
    return out



# presets:   FAITHFUL = follows the source closely;  CLEAN = Precision Smart Path A (Sub-pixel + Global MDL + G2 + Auto-Mono)
FAITHFUL = dict(segmenter='v2', ai_upscale=True, err=0.65, smooth=12, simplify=0.0, snap_tol=8.0, merge_tol=8.0, line_tol=0.08, arc_tol=0.12, quad_tol=0.14, max_dev=1.0, max_dc=70.0, prim_tol=0.0, halo_clean=False, palette_de=3.5, palette_k=0, palette_tol=0.0, ink_tol=0, subpixel=True, mdl_solver=True)
CLEAN = dict(segmenter='v2', ai_upscale=True, err=0.95, smooth=24, simplify=50e3, snap_tol=16.0, merge_tol=13.0, line_tol=0.10, arc_tol=0.14, quad_tol=0.22, max_dev=1.4, max_dc=70.0, prim_tol=0.32, halo_clean=True, palette_de=8.8, palette_k=0, palette_tol=0.0, ink_tol=0, subpixel=True, mdl_solver=True)


if __name__ == '__main__':
    # python build_planar.py input.jpg output.svg [clean|faithful]
    preset = {'clean': CLEAN, 'faithful': FAITHFUL}[sys.argv[3] if len(sys.argv) > 3 else 'clean']
    build(sys.argv[1], sys.argv[2], **preset)
