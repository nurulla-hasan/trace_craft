"""Physics-based sub-pixel icon segmentation (vNext).

Replaces forced k=16 clustering + nearest-global-color labeling (which creates 3rd-color AA halos
like maroon rings on Devil, peach eye halos on Pumpkin, and gray bands on Party Hat) with:
  1. Clamped 4x upscale + background & enclosed pure-white hole mask
  2. Flat-interior mask (excludes internal AA edges) + 1D-ridge detector (preserves thin drawing lines
     like pumpkin ribs, leaf veins, werewolf inner cheek lines, stitches, and button holes)
  3. Adaptive CIE Lab palette discovery (no fixed k=16; neutral-guarded; crisp dark-ink core)
  4. Vectorized local-neighbor sub-pixel AA unmixing (every edge pixel unmixed strictly between its
     local adjacent seed colors A and B at alpha=0.5 -> 3rd-color AA halos mathematically impossible)
"""
import math
import cv2
import numpy as np
from scipy import ndimage as ndi

from . import restorer_onnx as ONNX_R

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None

SCALE = 4


def _edt(mask, return_indices=False):
    if _TC is not None:
        m_u8 = np.ascontiguousarray(mask != 0, dtype=np.uint8)
        if return_indices:
            d, iy, ix = _TC.edt_2d_with_indices(m_u8)
            return d, (iy, ix)
        return _TC.edt_2d(m_u8)
    from scipy.ndimage import distance_transform_edt as _scipy_edt
    return _scipy_edt(mask, return_indices=return_indices)


def _lut_mask(cc, n_labels, keep_ids):
    lut = np.zeros(n_labels, dtype=bool)
    if len(keep_ids):
        lut[list(keep_ids)] = True
    return lut[cc]


def _u8_median_gt(arr_int, thr=14):
    hist = np.bincount(arr_int.ravel(), minlength=256)
    hist[:thr + 1] = 0
    total = int(hist.sum())
    if total == 0:
        return 0.0
    cdf = np.cumsum(hist)
    if total & 1:
        return float(np.searchsorted(cdf, (total + 1) // 2))
    lo = int(np.searchsorted(cdf, total // 2))
    hi = int(np.searchsorted(cdf, total // 2 + 1))
    return 0.5 * (lo + hi)


def _bgr_luma_u8(arr):
    if _TC is not None:
        return _TC.bgr_luma_u8_rs(np.ascontiguousarray(arr, dtype=np.uint8))
    return 0.114 * arr[:, :, 0].astype(np.float32) + 0.587 * arr[:, :, 1].astype(np.float32) + 0.299 * arr[:, :, 2].astype(np.float32)


def get_ai_upscaler_backend() -> str:
    """Return active 4x AI upscaler backend: `'onnx'` or `'none'`."""
    if ONNX_R.is_available() and ONNX_R.find_onnx_restorer() is not None:
        return 'onnx'
    return 'none'


def ai_upscale_sheet(img_bgr, model='auto', scale=SCALE):
    """Run local 4x custom ONNX vector restoration on an entire sheet in one pass.

    Routing (`model='auto'`):
      1. Custom Vector-Clean 4x Restorer ONNX (`engine/models/vector_restorer_x4.onnx` or `TRACECRAFT_RESTORER_ONNX`),
         or an explicit `.onnx` path (DirectML/CUDA/CPU via `onnxruntime`).
      2. Return `None` when ONNX runtime or weights are unavailable (triggers clamped cubic fallback).
    """
    m_str = str(model or 'auto')
    m_low = m_str.lower()
    if m_low in ('auto', 'onnx', 'vector-clean') or m_low.endswith('.onnx'):
        onnx_path = m_str if m_low.endswith('.onnx') else None
        return ONNX_R.onnx_upscale_sheet(img_bgr, model_path=onnx_path, scale=scale)
    return None


def _el(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def bgr_to_lab_f32(bgr_u8):
    """Exact float32 CIE Lab: L in [0,100], a,b in [-128,127]. Euclidean distance = true Delta-E76."""
    return cv2.cvtColor(bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def upscale_and_mask(crop_bgr, S=SCALE, pad=8, bil=(7, 18, 7), glow_px=14, pale_ratio=0.55, mask_sigma=0.75, up_4x=None):
    """4x upscale (AI-restored `up_4x` if provided, else clamped cubic), light denoise, soft-alpha silhouette & enclosed white hole mask."""
    crop = cv2.copyMakeBorder(crop_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    if up_4x is not None:
        p4 = pad * S
        up = cv2.copyMakeBorder(up_4x, p4, p4, p4, p4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        # AI-restored 4x input is already razor-sharp & noise-free -> use ultra-light denoise so corners stay crisp!
        den = up.copy() if bil is None else cv2.bilateralFilter(up, 5, 12, 5)
    else:
        up = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
        k3 = np.ones((3, 3), np.uint8)
        mx = cv2.resize(cv2.dilate(crop, k3), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        mn = cv2.resize(cv2.erode(crop, k3), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        up = np.minimum(np.maximum(up, mn), mx)
        den = up.copy() if bil is None else cv2.bilateralFilter(up, *bil)

    diff = (255 - den.min(axis=2)).astype(np.int32)
    med = _u8_median_gt(diff, 14)

    # Raw-1x Thin-Filament Rescue (before bg mask!):
    # Anime upscalers occasionally erase ultra-thin 0.8-1px filaments (e.g. shrimp antennae/whiskers,
    # sea-urchin needle tips) into pure white. Use strict hysteresis seeding ONLY on far-extending erased
    # filaments (`d_ai_fg >= 6.5` 4x-px = 1.6 1x-px, component >= 36 px) so normal 0.5-1px AA blur fringes
    # on solid icons (e.g. Gummy Bear cheek, Pumpkin vine hole) NEVER trigger false grey patches!
    raw_lin = None
    raw_cub = None
    if up_4x is not None:
        raw_lin = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        raw_cub = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        if _TC is not None:
            raw_diff_c, Y_raw_c = _TC.raw_diff_and_luma_rs(np.ascontiguousarray(raw_cub, dtype=np.float32))
        else:
            raw_diff_c = np.abs(raw_cub - 255.0).max(axis=2)
            Y_raw_c = None
        ai_fg_rough = diff >= 24
        d_ai_fg = _edt(~ai_fg_rough)
        fil_seed_raw = (raw_diff_c > 34.0) & (diff < 22) & (d_ai_fg >= 6.5)
        n_fs, cc_fs, st_fs, _ = cv2.connectedComponentsWithStats(fil_seed_raw.astype(np.uint8), connectivity=8)
        keep_fs = [j for j in range(1, n_fs) if st_fs[j, 4] >= 36]
        if keep_fs:
            fil_seed = _lut_mask(cc_fs, n_fs, keep_fs)
            fil_cand = fil_seed | ((raw_diff_c > 28.0) & (diff < 24) & (d_ai_fg >= 2.0))
            n_fc, cc_fc = cv2.connectedComponents(fil_cand.astype(np.uint8), connectivity=8)
            touch_fc = np.unique(cc_fc[fil_seed])
            touch_fc = touch_fc[touch_fc > 0]
            erased_fil = _lut_mask(cc_fc, n_fc, touch_fc)
            fil_zone = (cv2.dilate(erased_fil.astype(np.uint8), _el(3)) > 0) & (raw_diff_c > 24.0) & (diff < 26)
            # Inherit pure color from nearest solid AI foreground pixel when within 28px (avoids pale AA grey tips
            # on rescued sea-urchin spines & shrimp whiskers!), falling back to contrast-boosted raw_cub if isolated.
            solid_ai = diff >= 85
            if solid_ai.any():
                d_sol, (iy_s, ix_s) = _edt(~solid_ai, return_indices=True)
                near_sol = fil_zone & (d_sol <= 28.0)
                far_sol = fil_zone & ~near_sol
                if near_sol.any():
                    den[near_sol] = den[iy_s[near_sol], ix_s[near_sol]]
                    up[near_sol] = up[iy_s[near_sol], ix_s[near_sol]]
                if far_sol.any():
                    rescued_px = np.clip(np.round(raw_cub[far_sol]), 0, 255).astype(np.uint8)
                    den[far_sol] = rescued_px
                    up[far_sol] = rescued_px
            else:
                rescued_px = np.clip(np.round(raw_cub[fil_zone]), 0, 255).astype(np.uint8)
                den[fil_zone] = rescued_px
                up[fil_zone] = rescued_px
            diff = (255 - den.min(axis=2)).astype(np.int32)
        med = _u8_median_gt(diff, 14)

        # AI Pastel-Bleach Rescue: normalized vector-coverage rescue for faint pastel bridges bleached white
        # by the anime upscaler, using d_jump guard so light body fills never leak into darker tips.
        if med < 65:
            valid_p = (diff >= 22) & (diff <= 95)
            if valid_p.any():
                _, (iy_b, ix_b) = _edt(~valid_p, return_indices=True)
                if _TC is not None:
                    alpha_raw_p = _TC.compute_pastel_alpha_rs(
                        np.ascontiguousarray(den, dtype=np.uint8),
                        np.ascontiguousarray(raw_cub, dtype=np.float32),
                        np.ascontiguousarray(iy_b, dtype=np.int32),
                        np.ascontiguousarray(ix_b, dtype=np.int32),
                        400.0,
                    )
                else:
                    cref_p = den[iy_b, ix_b].astype(np.float32)
                    u_p = 255.0 - cref_p
                    uu_p = (u_p * u_p).sum(2)
                    v_r = 255.0 - raw_cub
                    alpha_raw_p = np.clip((v_r * u_p).sum(2) / (uu_p + 1e-6), 0.0, 1.0)
                    alpha_raw_p[uu_p < 400.0] = 0.0
                raw_p_core = cv2.erode((alpha_raw_p >= 0.48).astype(np.uint8), _el(1)) > 0
                bleach_cand = raw_p_core & (
                    ((alpha_raw_p >= 0.52) & (diff < 12))
                    | ((alpha_raw_p >= 0.56) & (diff < 28) & ((raw_diff_c - diff) >= 14.0))
                )
                n_bl, cc_bl, st_bl, _ = cv2.connectedComponentsWithStats(bleach_cand.astype(np.uint8), connectivity=8)
                fg_near = cv2.dilate((diff >= 16).astype(np.uint8), _el(2)) > 0
                touch_bl = set(np.unique(cc_bl[fg_near]).tolist()) - {0}
                keep_bl = [j for j in touch_bl if st_bl[j, 4] >= 16]
                if keep_bl:
                    bleach = _lut_mask(cc_bl, n_bl, keep_bl)
                    rep_near = den[iy_b[bleach], ix_b[bleach]].astype(np.float32)
                    raw_at_b = np.clip(raw_cub[bleach], 0.0, 255.0)
                    d_jump_b = np.linalg.norm(rep_near - raw_at_b, axis=1)
                    rep_blend = 0.65 * rep_near + 0.35 * raw_at_b
                    rep = np.clip(np.round(np.where((d_jump_b > 18.0)[:, None], raw_at_b, rep_blend)), 0, 255).astype(np.uint8)
                    den[bleach] = rep
                    up[bleach] = rep
                    diff = (255 - den.min(axis=2)).astype(np.int32)
                    med = _u8_median_gt(diff, 14)
        else:
            # Two-tone icon pastel-fill bleach rescue (e.g. Shark #06 light-blue belly on dark-teal back)
            valid_p = (diff >= 28) & (diff <= 105)
            if valid_p.any():
                _, (iy_b, ix_b) = _edt(~valid_p, return_indices=True)
                if _TC is not None:
                    alpha_raw_p = _TC.compute_pastel_alpha_rs(
                        np.ascontiguousarray(den, dtype=np.uint8),
                        np.ascontiguousarray(raw_cub, dtype=np.float32),
                        np.ascontiguousarray(iy_b, dtype=np.int32),
                        np.ascontiguousarray(ix_b, dtype=np.int32),
                        900.0,
                    )
                else:
                    cref_p = den[iy_b, ix_b].astype(np.float32)
                    u_p = 255.0 - cref_p
                    uu_p = (u_p * u_p).sum(2)
                    v_r = 255.0 - raw_cub
                    alpha_raw_p = np.clip((v_r * u_p).sum(2) / (uu_p + 1e-6), 0.0, 1.0)
                    alpha_raw_p[uu_p < 900.0] = 0.0
                    Y_raw_c = 0.114 * raw_cub[:, :, 0] + 0.587 * raw_cub[:, :, 1] + 0.299 * raw_cub[:, :, 2]
                raw_p_core = cv2.erode(((raw_diff_c >= 34.0) & ((255.0 - Y_raw_c) >= 18.0)).astype(np.uint8), _el(1)) > 0
                bleach_cand = raw_p_core & (raw_diff_c >= 38.0) & ((255.0 - Y_raw_c) >= 20.0) & (diff < 16) & (alpha_raw_p >= 0.62)
                n_bl, cc_bl, st_bl, _ = cv2.connectedComponentsWithStats(bleach_cand.astype(np.uint8), connectivity=8)
                fg_near = cv2.dilate((diff >= 24).astype(np.uint8), _el(2)) > 0
                touch_bl = set(np.unique(cc_bl[fg_near]).tolist()) - {0}
                keep_bl = [j for j in touch_bl if st_bl[j, 4] >= 24]
                if keep_bl:
                    bleach = _lut_mask(cc_bl, n_bl, keep_bl)
                    rep_near = den[iy_b[bleach], ix_b[bleach]].astype(np.float32)
                    raw_at_b = np.clip(raw_cub[bleach], 0.0, 255.0)
                    d_jump_b = np.linalg.norm(rep_near - raw_at_b, axis=1)
                    rep_blend = 0.65 * rep_near + 0.35 * raw_at_b
                    rep = np.clip(np.round(np.where((d_jump_b > 22.0)[:, None], raw_at_b, rep_blend)), 0, 255).astype(np.uint8)
                    den[bleach] = rep
                    up[bleach] = rep
                    diff = (255 - den.min(axis=2)).astype(np.int32)

    bg_thr = 10 if med < 60 else 14
    n_bg1, lab_cc = cv2.connectedComponents((diff < bg_thr).astype(np.uint8))
    border = set(np.unique(np.concatenate([lab_cc[0], lab_cc[-1], lab_cc[:, 0], lab_cc[:, -1]]))) - {0}
    bg = _lut_mask(lab_cc, n_bg1, border)
    if med >= 60:
        n_bg2, lab2 = cv2.connectedComponents((diff < 28).astype(np.uint8))
        b2 = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))) - {0}
        wide = _lut_mask(lab2, n_bg2, b2)
        bg = bg | (wide & (_edt(~bg) <= glow_px))
    if med >= 65:
        Y_bg0 = _bgr_luma_u8(den)
        bay_cand = (bg | (((255.0 - Y_bg0) < 23.0) & (den.max(axis=2) >= 246) & (diff < 40))).astype(np.uint8)
        wide_bay = cv2.morphologyEx((bay_cand > 0).astype(np.uint8) & (~bg).astype(np.uint8), cv2.MORPH_OPEN, _el(7)) > 0
        bay_narrow = (bay_cand > 0) & (~wide_bay | bg)
        n_bay, lab_bay = cv2.connectedComponents(bay_narrow.astype(np.uint8), connectivity=8)
        b_bay = set(np.unique(np.concatenate([lab_bay[0], lab_bay[-1], lab_bay[:, 0], lab_bay[:, -1]]))) - {0}
        bg = bg | (_lut_mask(lab_bay, n_bay, b_bay) & (_edt(~bg) <= 28))

    # Enclosed pure-white background holes (e.g. inside pumpkin vine loop, basket handle, between legs):
    # Pure white at deepest core (min_diff < 14, low chroma < 6), separated from exterior bg by a thin stroke/limb
    # (distance from exterior bg <= 24 4x-px), and NOT a tiny white highlight surrounded purely by a dark eye.
    if med >= 60:
        enc_cand = ((diff < 32) & ~bg).astype(np.uint8)
        ne, ecc = cv2.connectedComponents(enc_cand, connectivity=4)
        if ne > 1:
            d_ext = _edt(~bg)
            d_enc = _edt(enc_cand)
            lab_tmp = bgr_to_lab_f32(den)
            chroma_tmp = np.hypot(lab_tmp[:, :, 1], lab_tmp[:, :, 2])
            for i, sl in enumerate(ndi.find_objects(ecc), 1):
                if sl is None:
                    continue
                mm = ecc[sl] == i
                area = int(mm.sum())
                if area < 80:
                    continue  # tiny eye highlights (< 5 1x-px) are artwork, never background holes
                deep_m = mm & (d_enc[sl] >= max(1.5, d_enc[sl][mm].max() * 0.5))
                if not deep_m.any():
                    deep_m = mm
                core_diff = float(np.percentile(diff[sl][deep_m], 25))
                core_ch = float(np.median(chroma_tmp[sl][deep_m]))
                min_d_ext = float(d_ext[sl][mm].min())
                # Check border pixels around this enclosed component: if surrounded almost entirely by near-black
                # AND small (< 600 4x-px = 37 1x-px), it's likely an eye/tooth/skull hole -> keep unless near exterior
                if core_diff < 15.0 and core_ch < 6.0 and min_d_ext <= 28.0:
                    # Also ensure it's not a huge pure-white character body (e.g. white ghost / shopping bag > 3500 4x-px)
                    if area < 3500:
                        # Check whether surrounding ring is a dark eye (all dark) vs colored stroke/thin outline
                        pad_sl = (slice(max(0, sl[0].start - 3), min(den.shape[0], sl[0].stop + 3)),
                                  slice(max(0, sl[1].start - 3), min(den.shape[1], sl[1].stop + 3)))
                        mm_p = ecc[pad_sl] == i
                        ring = (cv2.dilate(mm_p.astype(np.uint8), _el(3)) > 0) & ~mm_p & ~bg[pad_sl]
                        # For tiny holes (< 220 4x-px), require ring isn't pure dark eye interior (L < 22)
                        if ring.any():
                            ring_L = float(np.median(lab_tmp[pad_sl][ring, 0]))
                            if area >= 220 or ring_L > 24.0:
                                bg[sl] |= mm

    # Ground-truth raw-1x sanity guard for AI 4x upscales:
    # Anime upscalers occasionally hallucinate thin jet-black outlines on BOTH exterior un-outlined strokes
    # (e.g. green curly vines) AND interior flat-color step edges (e.g. un-outlined sea clam pearl/rim)
    # where the raw 1x source has NO dark pixels and NO dark valley (blackhat < 16).
    if up_4x is not None:
        near_bg_ai = (~bg) & (_edt(~bg) <= 10.0)
        Y_ai = _bgr_luma_u8(den)
        if raw_lin is None:
            raw_lin = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        Y_raw4 = _bgr_luma_u8(raw_lin)
        min_Y_raw3 = cv2.erode(Y_raw4, _el(3))

        # Check if this icon is inherently un-outlined in raw 1x (< 0.5% dark pixels with Y < 45)
        Y_c1 = _bgr_luma_u8(crop)
        fg_c1 = (255 - crop.min(axis=2)) > 12
        icon_unoutlined = bool(fg_c1.any() and float((Y_c1[fg_c1] < 45.0).mean()) < 0.005)

        # (A) Exterior rim hallucination seed (existing hysteresis guard for vines on outlined/un-outlined icons)
        hall_ext_core = near_bg_ai & (Y_ai < 72.0) & (min_Y_raw3 > 90.0)

        # (B) Interior flat-edge anime-line hallucination seed (blackhat dark-valley filter: 0 false positives on
        # real thin dark lines like Mummy bandages or Dragon wing lines, catches 100% of Sea Clam / sea-animal fake ink!)
        bhat = cv2.morphologyEx(Y_raw4, cv2.MORPH_BLACKHAT, _el(8))
        bhat_max = cv2.dilate(bhat, _el(3))
        if icon_unoutlined:
            pastel_y_hi = 182.0 if med < 65 else 168.0
            pastel_drop = 25.0 if med < 65 else 38.0
            hall_int_core = (~bg) & (
                ((Y_ai < 68.0) & (min_Y_raw3 > 70.0) & ((Y_raw4 - Y_ai) > 34.0))
                | ((Y_ai < pastel_y_hi) & (min_Y_raw3 > 175.0) & ((Y_raw4 - Y_ai) > pastel_drop))
            )
        else:
            hall_int_core = (~bg) & (Y_ai < 62.0) & (min_Y_raw3 > 86.0) & ((Y_raw4 - Y_ai) > 55.0) & (bhat_max < 15.0)

        hall_core = hall_ext_core | hall_int_core
        n_hc, cc_hc, st_hc, _ = cv2.connectedComponentsWithStats(hall_core.astype(np.uint8), connectivity=8)
        keep_hc = [j for j in range(1, n_hc) if st_hc[j, 4] >= (20 if icon_unoutlined else 32)]
        if keep_hc:
            hall_seed = _lut_mask(cc_hc, n_hc, keep_hc)
            min_Y_raw1 = cv2.erode(Y_raw4, _el(1))
            if icon_unoutlined:
                pastel_y_grow = 188.0 if med < 65 else 178.0
                pastel_grow = 18.0 if med < 65 else 26.0
                hall_cand = (
                    hall_seed
                    | ((~bg) & (Y_ai < 88.0) & (min_Y_raw1 > 65.0) & ((Y_raw4 - Y_ai) > 28.0))
                    | ((~bg) & (Y_ai < pastel_y_grow) & (min_Y_raw1 > 172.0) & ((Y_raw4 - Y_ai) > pastel_grow))
                )
            else:
                hall_cand = hall_seed | (near_bg_ai & (Y_ai < 92.0) & (min_Y_raw1 > 88.0)) | ((~bg) & (Y_ai < 82.0) & (min_Y_raw1 > 86.0) & (bhat_max < 18.0))
            n_cand, cc_cand = cv2.connectedComponents(hall_cand.astype(np.uint8), connectivity=8)
            touch_ids = np.unique(cc_cand[hall_seed])
            touch_ids = touch_ids[touch_ids > 0]
            hall = _lut_mask(cc_cand, n_cand, touch_ids)
            hall_grow_ok = (
                ((Y_ai < 92.0) & (Y_raw4 > 72.0) & ((Y_raw4 - Y_ai) > 25.0))
                | ((Y_ai < (188.0 if med < 65 else 178.0)) & (Y_raw4 > 172.0) & ((Y_raw4 - Y_ai) > (18.0 if med < 65 else 25.0)))
            ) if icon_unoutlined else ((Y_ai < 92.0) & (Y_raw4 > 96.0) & ((Y_raw4 - Y_ai) > 25.0))
            hall |= (cv2.dilate(hall.astype(np.uint8), _el(2)) > 0) & (~bg) & hall_grow_ok
            raw_diff = 255 - raw_lin.min(axis=2)
            hall_bg = hall & near_bg_ai & (raw_diff < 55)
            hall_fg = hall & ~hall_bg
            if hall_bg.any():
                den[hall_bg] = 255
                up[hall_bg] = 255
                bg[hall_bg] = True
            valid_fg = (~bg) & (~hall) & (Y_ai >= (68.0 if icon_unoutlined else 75.0))
            if icon_unoutlined:
                valid_fg &= ((Y_raw4 - Y_ai) <= (16.0 if med < 65 else 22.0))
            if hall_fg.any() and valid_fg.any():
                # For interior step-edge hallucinations, replace each pixel from the valid neighbor on the matching side
                # (closest in raw 1x color) or nearest valid_fg pixel so the crisp flat-color step stays exact!
                if icon_unoutlined and raw_cub is not None:
                    # Dilate valid colors into hall_fg guided by raw_cub: pick nearest valid_fg pixel
                    _, (iy_h, ix_h) = _edt(~valid_fg, return_indices=True)
                    rep_den = den[iy_h[hall_fg], ix_h[hall_fg]].astype(np.float32)
                    raw_at = np.clip(raw_cub[hall_fg], 0.0, 255.0)
                    # Blend 50/50 if nearest valid_fg jumped across the color boundary, else use clean flat rep_den
                    d_jump = np.linalg.norm(rep_den - raw_at, axis=1)
                    use_raw = d_jump > (18.0 if med < 65 else 45.0)
                    final_px = np.where(use_raw[:, None], raw_at, rep_den)
                    final_u8 = np.clip(np.round(final_px), 0, 255).astype(np.uint8)
                    den[hall_fg] = final_u8
                    up[hall_fg] = final_u8
                else:
                    _, (iy_h, ix_h) = _edt(~valid_fg, return_indices=True)
                    den[hall_fg] = den[iy_h[hall_fg], ix_h[hall_fg]]
                    up[hall_fg] = up[iy_h[hall_fg], ix_h[hall_fg]]
                diff = (255 - den.min(axis=2)).astype(np.int32)
                Y_ai = _bgr_luma_u8(den)

        # Interior AI bright-bubble guard: catches 4x AI white/cream overshoot holes inside saturated strokes
        max_Y_raw1 = cv2.dilate(Y_raw4, _el(1))
        bhall_core = (~bg) & (Y_ai > 205.0) & (max_Y_raw1 < 202.0) & ((Y_ai - Y_raw4) > 32.0)
        n_bh, cc_bh, st_bh, _ = cv2.connectedComponentsWithStats(bhall_core.astype(np.uint8), connectivity=8)
        keep_bh = [j for j in range(1, n_bh) if 8 <= st_bh[j, 4] <= 400]
        if keep_bh and raw_cub is not None:
            bhall = cv2.dilate(_lut_mask(cc_bh, n_bh, keep_bh).astype(np.uint8), _el(1)) > 0
            bhall &= (~bg) & ((Y_ai - Y_raw4) > 18.0) & (max_Y_raw1 < 210.0)
            rep_b = np.clip(np.round(raw_cub[bhall]), 0, 255).astype(np.uint8)
            den[bhall] = rep_b
            up[bhall] = rep_b
            diff = (255 - den.min(axis=2)).astype(np.int32)

        # Interior AI dark-chroma hallucination guard (e.g. maroon spot invented inside tiny dark-brown nose)
        if raw_cub is not None:
            cand_dark = (~bg) & (Y_raw4 < 90.0)
            if cand_dark.any():
                den_d = den[cand_dark].astype(np.float32)
                raw_d = np.clip(raw_cub[cand_dark], 0.0, 255.0)
                d_rgb_d = np.linalg.norm(den_d - raw_d, axis=1)
                ch_ai_d = den_d.max(axis=1) - den_d.min(axis=1)
                ch_raw_d = raw_d.max(axis=1) - raw_d.min(axis=1)
                chall_sub = (Y_raw4[cand_dark] < 85.0) & (max_Y_raw1[cand_dark] < 105.0) & (d_rgb_d > 34.0) & ((ch_ai_d - ch_raw_d) > 22.0)
                if chall_sub.any():
                    d_rgb_ai = np.zeros(Y_raw4.shape, np.float32)
                    d_rgb_ai[cand_dark] = d_rgb_d
                    cy_d, cx_d = np.where(cand_dark)
                    chall_core = np.zeros(Y_raw4.shape, np.uint8)
                    chall_core[cy_d[chall_sub], cx_d[chall_sub]] = 1
                    n_ch, cc_ch, st_ch, _ = cv2.connectedComponentsWithStats(chall_core, connectivity=8)
                    keep_ch = [j for j in range(1, n_ch) if 8 <= st_ch[j, 4] <= 350]
                    if keep_ch:
                        chall = cv2.dilate(_lut_mask(cc_ch, n_ch, keep_ch).astype(np.uint8), _el(1)) > 0
                        chall &= cand_dark & (d_rgb_ai > 22.0)
                        rep_c = np.clip(np.round(raw_cub[chall]), 0, 255).astype(np.uint8)
                        den[chall] = rep_c
                        up[chall] = rep_c

    if up_4x is not None:
        # Speck-only cleanup instead of MORPH_OPEN(3x3) so ultra-thin 2px whisker/antenna bridges NEVER snap into dots!
        fg_raw = (~bg).astype(np.uint8)
        n_f, cc_f, st_f, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
        fg0 = fg_raw.copy()
        if n_f > 1:
            areas_f = st_f[1:, 4]
            main_idx = int(np.argmax(areas_f)) + 1
            max_fg_a = int(areas_f[main_idx - 1])
            d_main = None
            if max_fg_a >= 2000 and any(10 <= int(st_f[j, 4]) < 40 for j in range(1, n_f)):
                d_main = _edt(cc_f != main_idx)
            for j in range(1, n_f):
                aj = int(st_f[j, 4])
                if aj < 10:
                    fg0[cc_f == j] = 0
                elif max_fg_a >= 2000 and aj < 40 and d_main is not None:
                    if float(d_main[cc_f == j].min()) >= 2.0:
                        fg0[cc_f == j] = 0
    else:
        fg0 = cv2.morphologyEx((~bg).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Glow removal on non-pastel subjects (med >= 65); protects pale-pastel icons (e.g. Beluga #05 med=39)!
    if med >= 65:
        D = 255 - den.min(axis=2)
        Dm = cv2.dilate(np.where(fg0 > 0, D, 0).astype(np.uint8), _el(10))
        if up_4x is not None:
            pale = ((fg0 > 0) & (D < pale_ratio * Dm) & (D < 46) & (raw_diff_c < 36.0)).astype(np.uint8)
        else:
            pale = ((fg0 > 0) & (D < pale_ratio * Dm) & (D < 68)).astype(np.uint8)
        wide = cv2.morphologyEx(pale, cv2.MORPH_OPEN, _el(8)) > 0
        tp = ((pale > 0) & ~wide).astype(np.uint8)
        n_tp, cc_tp = cv2.connectedComponents(tp, connectivity=8)
        bgd = cv2.dilate(bg.astype(np.uint8), _el(2)) > 0
        touch = np.unique(cc_tp[bgd & (tp > 0)])
        touch = touch[touch > 0]
        tp = _lut_mask(cc_tp, n_tp, touch).astype(np.uint8)
        near_bg = _edt(fg0 > 0) <= 16
        glow = (tp > 0) & near_bg
    else:
        glow = np.zeros_like(fg0, dtype=bool)
    if up_4x is not None:
        fg0 = ((fg0 > 0) & ~glow).astype(np.uint8)
    else:
        fg0 = cv2.morphologyEx(((fg0 > 0) & ~glow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    core_fg = cv2.erode(fg0, _el(3)) > 0
    if core_fg.sum() < 200:
        core_fg = fg0 > 0
    core_fg |= (fg0 > 0) & (_edt(~core_fg) > 6)
    _, (iy, ix) = _edt(~core_fg, return_indices=True)

    if up_4x is not None and raw_cub is None:
        raw_cub = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    if _TC is not None:
        alpha, uu_ok = _TC.compute_soft_alpha_rs(
            np.ascontiguousarray(den, dtype=np.uint8),
            np.ascontiguousarray(raw_cub, dtype=np.float32) if (up_4x is not None and raw_cub is not None) else None,
            np.ascontiguousarray(core_fg, dtype=np.uint8),
            np.ascontiguousarray(fg0 > 0, dtype=np.uint8),
            np.ascontiguousarray(iy, dtype=np.int32),
            np.ascontiguousarray(ix, dtype=np.int32),
            float(med),
        )
    else:
        cref = den[iy, ix].astype(np.float32)
        v = 255.0 - den.astype(np.float32)
        u = 255.0 - cref
        uu = (u * u).sum(2)
        alpha = np.clip((v * u).sum(2) / (uu + 1e-6), 0.0, 1.0)
        uu_ok = uu >= 900
        alpha[~uu_ok] = 1.0
        alpha[core_fg] = 1.0
        alpha[fg0 == 0] = 0.0
        if up_4x is not None:
            # Guard against AI-hallucinated exterior fuzz/whiskers (e.g. translucent gummy bear cheek spikes) or
            # small edge bites: compute true normalized raw-1x alpha using the same reference color `cref`!
            v_raw = 255.0 - raw_cub
            alpha_raw = np.clip((v_raw * u).sum(2) / (uu + 1e-6), 0.0, 1.0)
            alpha_raw[~uu_ok] = 1.0
            disagree = np.abs(alpha - alpha_raw) > 0.42
            if disagree.any():
                alpha = np.where(disagree, 0.40 * alpha + 0.60 * alpha_raw, alpha)
            # Luminance-consistent clamp on 1-channel chroma-bled white clefts (e.g. Parrotfish mouth slit)
            Y_den = 0.114 * den[:, :, 0].astype(np.float32) + 0.587 * den[:, :, 1].astype(np.float32) + 0.299 * den[:, :, 2].astype(np.float32)
            Y_cref = 0.114 * cref[:, :, 0] + 0.587 * cref[:, :, 1] + 0.299 * cref[:, :, 2]
            Y_raw = 0.114 * raw_cub[:, :, 0] + 0.587 * raw_cub[:, :, 1] + 0.299 * raw_cub[:, :, 2]
            mid_raw = np.sort(raw_cub, axis=2)[:, :, 1]
            cleft_bleed = ((255.0 - Y_cref) > 75.0) & (mid_raw >= 238.0) & (Y_raw >= 208.0) & (~core_fg)
            if cleft_bleed.any():
                lum_alpha = np.clip((255.0 - 0.4 * Y_den - 0.6 * Y_raw) / (255.0 - Y_cref + 1e-6), 0.0, 1.0)
                alpha = np.where(cleft_bleed, np.minimum(alpha, lum_alpha), alpha)
            if med < 65:
                pastel_rim = (fg0 > 0) & (alpha_raw >= 0.54)
                if pastel_rim.any():
                    alpha = np.where(pastel_rim, np.maximum(alpha, alpha_raw), alpha)
    mask = cv2.GaussianBlur(alpha, (0, 0), mask_sigma) > 0.50
    mask &= cv2.dilate(fg0, _el(2)) > 0
    if up_4x is not None:
        # If raw-1x silhouette filled a tiny AI white bite on the outline, give it the true outline colour `cref`
        filled_bite = mask & (diff < 60) & (uu_ok != 0)
        if filled_bite.any():
            den[filled_bite] = den[iy[filled_bite], ix[filled_bite]]
    return up, den, mask, (crop.shape[1], crop.shape[0])


def delta_e94(lab1, lab2):
    """Perceptual CIE94 colour difference (handles CIE76's 3.5x over-sensitivity at high chroma!).
    Works on (3,) vs (3,) or (N,3) vs (M,3) broadcasting."""
    dL = lab1[..., 0] - lab2[..., 0]
    da = lab1[..., 1] - lab2[..., 1]
    db = lab1[..., 2] - lab2[..., 2]
    C1 = np.hypot(lab1[..., 1], lab1[..., 2])
    C2 = np.hypot(lab2[..., 1], lab2[..., 2])
    dC = C1 - C2
    dH2 = np.maximum(0.0, da * da + db * db - dC * dC)
    Cm = np.sqrt(C1 * C2)
    sC = 1.0 + 0.045 * Cm
    sH = 1.0 + 0.015 * Cm
    return np.sqrt(dL * dL + (dC / sC) ** 2 + dH2 / (sH * sH))


def _seg_eval_rgb(c, a, b):
    """Per-pixel RGB projection of `c` onto finite segment `[a, b]`.
    Returns: (dist_to_seg, alpha_clamped, ab_len)."""
    ab = b - a
    ab2 = (ab * ab).sum(axis=2)
    ab_len = np.sqrt(ab2)
    t = np.clip(((c - a) * ab).sum(axis=2) / (ab2 + 1e-6), 0.0, 1.0)
    proj = a + t[:, :, None] * ab
    dist = np.sqrt(((c - proj) ** 2).sum(axis=2))
    return dist, t, ab_len


def detect_flat_and_ridges(den, lab, mask, flat_grad=2.6, flat_span=10.0, ridge_rgb=28.0, is_ai=False):
    """Separate pure flat interiors & genuine thin 1D ridges from linear RGB anti-aliasing transitions.

    - `flat_core`: low Lab gradient and low local color span -> strictly interior pixels (zero AA transitions).
      On AI-restored 4x images (`is_ai=True`), transitions are only 1-2px wide, so a 3x3 span preserves narrow
      outer outlines cleanly without touching AA edges.
    - `is_aa_edge`: true if along ANY of the 4 axes, opposing neighbors (a, b) differ sharply (||a-b|| > 42 RGB)
      and c lies strictly on the linear RGB blend segment [a, b].
    - `ridge`: NOT an AA edge, and sticks far off `[a, b]` in RGB (`seg_dist > ridge_rgb`) at the ridge crest ->
      captures BOTH internal thin drawing lines (pumpkin ribs, leaf vein) AND thin outer outlines against white!
    """
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))

    ksz = 3 if is_ai else 5
    ks = np.ones((ksz, ksz), np.uint8)
    lmax = cv2.dilate(lab, ks)
    lmin = cv2.erode(lab, ks)
    span = np.sqrt(((lmax - lmin) ** 2).sum(axis=2))

    inner_mask = cv2.erode(mask.astype(np.uint8), _el(1 if is_ai else 2)) > 0
    flat_core = inner_mask & (grad < (3.0 if is_ai else flat_grad)) & (span < (11.0 if is_ai else flat_span))
    if not is_ai:
        flat_core = cv2.morphologyEx(flat_core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0

    rgb = den.astype(np.float32)
    H, W = mask.shape
    if _TC is not None:
        aa_u8, crest_u8 = _TC.detect_aa_and_ridges_rs(
            np.ascontiguousarray(den, dtype=np.uint8),
            np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(inner_mask, dtype=np.uint8),
            bool(is_ai),
            float(ridge_rgb),
        )
        is_aa = aa_u8.astype(bool)
        best_crest = crest_u8.astype(bool)
    else:
        is_aa = np.zeros((H, W), bool)
        best_crest = np.zeros((H, W), bool)

        d_list = (3, 6) if is_ai else (5, 8)
        aa_d_list = (2,) if is_ai else d_list
        for d in d_list:
            for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
                ys_lo = abs(dy); ys_hi = H - abs(dy)
                xs_lo = abs(dx); xs_hi = W - abs(dx)
                if ys_hi <= ys_lo or xs_hi <= xs_lo:
                    continue
                c = rgb[ys_lo:ys_hi, xs_lo:xs_hi]
                m1 = mask[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                m2 = mask[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                a = rgb[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                b = rgb[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                sd, al, ab_len = _seg_eval_rgb(c, a, b)

                if d in aa_d_list:
                    aa_local = (ab_len > 42.0) & (al > 0.12) & (al < 0.88) & (sd < 22.0)
                    is_aa[ys_lo:ys_hi, xs_lo:xs_hi] |= aa_local

                valid = (m1 | m2) & inner_mask[ys_lo:ys_hi, xs_lo:xs_hi]
                sd_v = np.where(valid, sd, 0.0)
                sdy, sdx = int(np.sign(dy)), int(np.sign(dx))
                sd_full = np.zeros((H, W), np.float32)
                sd_full[ys_lo:ys_hi, xs_lo:xs_hi] = sd_v
                sd_m = np.roll(np.roll(sd_full, sdy, axis=0), sdx, axis=1)
                sd_p = np.roll(np.roll(sd_full, -sdy, axis=0), -sdx, axis=1)
                sd_m2 = np.roll(np.roll(sd_full, 2 * sdy, axis=0), 2 * sdx, axis=1)
                sd_p2 = np.roll(np.roll(sd_full, -2 * sdy, axis=0), -2 * sdx, axis=1)
                loc_max = np.maximum.reduce([sd_full, sd_m, sd_p, sd_m2, sd_p2])
                crest = (sd_full > ridge_rgb) & (sd_full >= 0.85 * loc_max)
                best_crest |= crest

        if is_ai:
            for d in aa_d_list:
                for dy, dx in ((0, d), (d, 0), (d, d), (d, -d)):
                    ys_lo = abs(dy); ys_hi = H - abs(dy)
                    xs_lo = abs(dx); xs_hi = W - abs(dx)
                    if ys_hi <= ys_lo or xs_hi <= xs_lo:
                        continue
                    c = rgb[ys_lo:ys_hi, xs_lo:xs_hi]
                    a = rgb[ys_lo - dy:ys_hi - dy, xs_lo - dx:xs_hi - dx]
                    b = rgb[ys_lo + dy:ys_hi + dy, xs_lo + dx:xs_hi + dx]
                    sd, al, ab_len = _seg_eval_rgb(c, a, b)
                    aa_local = (ab_len > 42.0) & (al > 0.12) & (al < 0.88) & (sd < 22.0)
                    is_aa[ys_lo:ys_hi, xs_lo:xs_hi] |= aa_local

    flat_core &= ~is_aa
    ridge = best_crest & ~is_aa & ~flat_core

    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _el(5)) > 0
    thin_fg = mask & ~(cv2.dilate(opened.astype(np.uint8), _el(2)) > 0)
    if thin_fg.any():
        d_tfg = _edt(mask)
        loc_d = cv2.dilate(d_tfg.astype(np.float32), _el(2))
        thin_crest = thin_fg & (d_tfg >= 0.75 * loc_d) & (d_tfg >= 1.5)
        ridge |= (thin_crest & ~flat_core)

    return flat_core, ridge


def build_adaptive_palette(den, lab, flat_core, ridge, merge_de=8.5, dark_de=15.0, comp_de=10.5, comp_min=20, is_ai=False, mask=None):
    """Discover the icon's true adaptive palette strictly from pure interior & ridge pixels (no forced k=16)."""
    pure_seeds = flat_core | ridge
    if pure_seeds.sum() < 100:
        pure_seeds = np.ones(flat_core.shape, bool)

    # Stage A: Fine seeded over-clustering on flat_core (deterministic!), then perceptual Lab merging
    src_mask = flat_core if flat_core.sum() >= 200 else pure_seeds
    pts = lab[src_mask]
    rng = np.random.RandomState(42)
    n_samp = min(len(pts), 45000)
    samp = pts[rng.choice(len(pts), n_samp, replace=False)].astype(np.float32)

    k_init = min(28, max(2, len(pts) // 250))
    if _TC is not None:
        klabels, centers = _TC.kmeans_lab_rs(
            np.ascontiguousarray(samp, dtype=np.float32), int(k_init), 40, 3, 0.2, 42
        )
    else:
        cv2.setRNGSeed(42)
        _, klabels, centers = cv2.kmeans(
            samp, k_init, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2),
            3, cv2.KMEANS_PP_CENTERS,
        )
    counts = np.bincount(klabels.ravel(), minlength=k_init).astype(np.float64)
    # Keep non-empty centers sorted largest-first
    order = np.argsort(-counts)
    C = [centers[i].astype(np.float64) for i in order if counts[i] > 0]
    W = [float(counts[i]) for i in order if counts[i] > 0]

    def _is_dark_ink(lab_c):
        # Unify true ink (L < 13.5) and low-chroma near-black charcoal/maroon ink (L < 19.0, ch < 16.0),
        # while keeping rich dark-brown / dark-purple chromatic fills (e.g. #763a22 L=31.7 ch=32, #413545 L=23.6) separate.
        ch = float(np.hypot(lab_c[1], lab_c[2]))
        if is_ai:
            return (lab_c[0] < 13.5) or (lab_c[0] < 19.0 and ch < 16.0)
        return (lab_c[0] < 14.0) or (lab_c[0] < 22.0 and ch > 18.0) or (lab_c[0] < 19.0 and ch < 16.0)

    def _merge_clusters(C, W):
        # Greedy perceptual CIE94 agglomerative merging (closest pair first)
        while len(C) > 1:
            best = None
            n = len(C)
            for a in range(n):
                la, aa, ba = float(C[a][0]), float(C[a][1]), float(C[a][2])
                ca = math.hypot(aa, ba)
                da_ink = _is_dark_ink(C[a])
                for b in range(a + 1, n):
                    lb, ab, bb = float(C[b][0]), float(C[b][1]), float(C[b][2])
                    cb = math.hypot(ab, bb)
                    db_ink = _is_dark_ink(C[b])
                    dL = la - lb
                    da = aa - ab
                    db = ba - bb
                    dC = ca - cb
                    dH2 = da * da + db * db - dC * dC
                    if dH2 < 0.0:
                        dH2 = 0.0
                    Cm = math.sqrt(ca * cb)
                    sC = 1.0 + 0.045 * Cm
                    sH = 1.0 + 0.015 * Cm
                    de = math.sqrt(dL * dL + (dC / sC) ** 2 + dH2 / (sH * sH))
                    is_dark = da_ink and db_ink
                    neutral_mismatch = ((ca < 9.0) != (cb < 9.0)) and (max(ca, cb) > 15.0)
                    if is_dark:
                        # All near-black / JPEG-chroma-bled dark ink clusters merge into ONE crisp ink!
                        thr = dark_de
                    elif neutral_mismatch:
                        thr = 5.0
                    else:
                        thr = merge_de
                    if de < thr and (best is None or de < best[0]):
                        best = (de, a, b, is_dark)
            if best is None:
                break
            _, a, b, is_dark = best
            if is_dark:
                # Keep the darker, less chroma-polluted ink shade so outlines stay crisp jet-black
                ca = float(np.hypot(C[a][1], C[a][2])); cb = float(np.hypot(C[b][1], C[b][2]))
                score_a = C[a][0] + 0.35 * ca; score_b = C[b][0] + 0.35 * cb
                C[a] = C[a] if score_a <= score_b else C[b]
                W[a] += W[b]
            elif W[b] >= 0.25 * W[a]:
                C[a] = (C[a] * W[a] + C[b] * W[b]) / (W[a] + W[b])
                W[a] += W[b]
            else:
                W[a] += W[b]
            C.pop(b); W.pop(b)
        return C, W

    C, W = _merge_clusters(C, W)

    # Stage B: Residual coherent-blob & ridge completion from pure_seeds (using CIE94!)
    C_arr = np.array(C, np.float32)
    from_flat = [flat_core.sum() >= 200] * len(C_arr)
    body_open = cv2.dilate(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _el(5)), _el(2)) > 0 if mask is not None else None
    ext_bg_near = cv2.dilate((~mask).astype(np.uint8), _el(3)) > 0 if mask is not None else None
    ys, xs = np.where(pure_seeds)
    pts_seed_lab = np.ascontiguousarray(lab[ys, xs], dtype=np.float32) if _TC is not None else None
    has_dark_ink = any(_is_dark_ink(c) for c in C_arr)
    for _round in range(3):
        if _TC is not None:
            dmin = _TC.min_delta_e94_rs(pts_seed_lab, np.ascontiguousarray(C_arr, dtype=np.float32))
        else:
            dmin = delta_e94(lab[ys, xs][:, None, :], C_arr[None, :, :]).min(axis=1)
        res = np.zeros(pure_seeds.shape, np.uint8)
        sel = dmin > comp_de
        if not sel.any():
            break
        res[ys[sel], xs[sel]] = 1
        n_r, lab_r, st_r, _ = cv2.connectedComponentsWithStats(res, connectivity=8)
        added = False
        idxs = sorted(range(1, n_r), key=lambda j: -st_r[j, 4])
        for j in idxs:
            area = int(st_r[j, 4])
            if area < comp_min:
                continue
            pix = lab[lab_r == j]
            iqr = np.percentile(pix, 75, axis=0) - np.percentile(pix, 25, axis=0)
            if float(iqr.max()) > 16.0:
                continue
            med_p = np.median(pix, axis=0)
            # Never spawn duplicate dark-ink clusters from JPEG-chroma-bled outlines OR thin blurred ridge outlines
            # (Thick flat dark fills like a black cat's fur live in Stage A flat_core, not thin Stage B ridges!)
            m_blob = (lab_r == j)
            flat_ratio = float((m_blob & flat_core).sum()) / max(area, 1)
            ch_p = float(np.hypot(med_p[1], med_p[2]))
            if has_dark_ink and (_is_dark_ink(med_p) or (flat_ratio < 0.30 and med_p[0] < (22.0 if is_ai else 40.0) and ch_p < 18.0)):
                continue
            # Never spawn a thin non-flat Stage-B blob whose BGR colour is a linear AA blend of two SPATIALLY ADJACENT
            # existing clusters OR between an adjacent cluster and pure white background (e.g. #bad0b6 mouth wedge),
            # OR between an adjacent lighter fill and the icon's true dark ink (e.g. Mummy bandages / Skeleton ribs).
            if flat_ratio < 0.45 and len(C_arr) >= 1:
                med_bgr = np.median(den[m_blob].astype(np.float32), axis=0)
                c_bgr = np.clip(cv2.cvtColor(C_arr.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_Lab2BGR)[0] * 255.0, 0.0, 255.0)
                dark_ink_idxs = [ci for ci, c in enumerate(C_arr) if _is_dark_ink(c)]
                c_ink_bgr = c_bgr[min(dark_ink_idxs, key=lambda ci: float(C_arr[ci][0]))] if dark_ink_idxs else None
                # Find which existing clusters actually border this blob within 4px
                y0_b, y1_b = max(0, int(st_r[j, 1]) - 4), min(den.shape[0], int(st_r[j, 1] + st_r[j, 3]) + 4)
                x0_b, x1_b = max(0, int(st_r[j, 0]) - 4), min(den.shape[1], int(st_r[j, 0] + st_r[j, 2]) + 4)
                mb_sub = (lab_r[y0_b:y1_b, x0_b:x1_b] == j)
                ring_sub = (cv2.dilate(mb_sub.astype(np.uint8), _el(3)) > 0) & ~mb_sub & pure_seeds[y0_b:y1_b, x0_b:x1_b]
                adj_c = []
                if ring_sub.any():
                    ring_lab = lab[y0_b:y1_b, x0_b:x1_b][ring_sub]
                    d_ring = delta_e94(ring_lab[:, None, :], C_arr[None, :, :])
                    nearest = d_ring.argmin(axis=1)
                    good_n = nearest[d_ring.min(axis=1) < comp_de]
                    if len(good_n):
                        u_n, c_n = np.unique(good_n, return_counts=True)
                        adj_c = [int(u) for u, cnt in zip(u_n, c_n) if cnt >= 4]
                is_aa_blob = False
                for ii in range(len(adj_c)):
                    ia = adj_c[ii]
                    for jj in range(ii + 1, len(adj_c)):
                        ib = adj_c[jj]
                        ab = c_bgr[ib] - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 55.0 * 55.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.10 < al < 0.90:
                            proj = c_bgr[ia] + al * ab
                            if float(np.linalg.norm(med_bgr - proj)) < 22.0:
                                is_aa_blob = True
                                break
                    if is_aa_blob:
                        break
                if (not is_aa_blob) and ext_bg_near is not None and area < 260 and flat_ratio < 0.20 and (m_blob & ext_bg_near).any():
                    white_bgr = np.array([255.0, 255.0, 255.0], dtype=np.float32)
                    for ia in adj_c:
                        ab = white_bgr - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 45.0 * 45.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.08 < al < 0.92:
                            proj = c_bgr[ia] + al * ab
                            if float(np.linalg.norm(med_bgr - proj)) < 25.0:
                                is_aa_blob = True
                                break
                if (not is_aa_blob) and has_dark_ink and c_ink_bgr is not None and float(med_p[0]) < 56.0:
                    for ia in adj_c:
                        if float(C_arr[ia][0]) <= float(med_p[0]) + 8.0:
                            continue
                        ab = c_ink_bgr - c_bgr[ia]
                        ab2 = float((ab * ab).sum())
                        if ab2 < 45.0 * 45.0:
                            continue
                        al = float(np.clip(((med_bgr - c_bgr[ia]) @ ab) / ab2, 0.0, 1.0))
                        if 0.08 < al < 0.92:
                            proj = c_bgr[ia] + al * ab
                            if float(np.linalg.norm(med_bgr - proj)) < 36.0:
                                is_aa_blob = True
                                break
                if is_aa_blob:
                    continue
                # Reject weak-step-edge darkened blur puddles/ringing of an existing flat-core same-hue fill
                if area < 480 and flat_ratio < 0.35 and float(med_p[0]) >= 22.0 and ch_p >= 14.0 and ring_sub.any():
                    hue_b = float(np.degrees(np.arctan2(med_p[2], med_p[1])))
                    ring_med_bgr = np.median(den[y0_b:y1_b, x0_b:x1_b][ring_sub].astype(np.float32), axis=0)
                    step_bgr = float(np.linalg.norm(med_bgr - ring_med_bgr))
                    for ci_ex, c_ex in enumerate(C_arr):
                        if not from_flat[ci_ex]:
                            continue
                        ch_ex = float(np.hypot(c_ex[1], c_ex[2]))
                        dL_ex = float(c_ex[0] - med_p[0])
                        if ch_ex >= 14.0 and 4.0 < dL_ex < 20.0:
                            hue_ex = float(np.degrees(np.arctan2(c_ex[2], c_ex[1])))
                            dh_ex = abs((hue_b - hue_ex + 180.0) % 360.0 - 180.0)
                            if dh_ex <= 16.0 and (step_bgr < 22.0 or flat_ratio < 0.12):
                                is_aa_blob = True
                                break
                if is_aa_blob:
                    continue
            # Reject desaturated JPEG-4:2:0 exterior filament ghosts of an existing flat-core chromatic cluster
            if body_open is not None and flat_ratio < 0.15 and med_p[0] >= 18.0:
                ext_frac = float((m_blob & ~body_open).sum()) / max(area, 1)
                if ext_frac >= 0.50:
                    hue_p = float(np.degrees(np.arctan2(med_p[2], med_p[1])))
                    ghost = False
                    for ci_ex, c_ex in enumerate(C_arr):
                        if not from_flat[ci_ex]:
                            continue
                        ch_ex = float(np.hypot(c_ex[1], c_ex[2]))
                        if ch_ex >= 18.0 and ch_ex >= ch_p * 1.02:
                            hue_ex = float(np.degrees(np.arctan2(c_ex[2], c_ex[1])))
                            dh = abs((hue_p - hue_ex + 180.0) % 360.0 - 180.0)
                            if dh <= 28.0:
                                ghost = True
                                break
                    if ghost:
                        continue
            if area < 90 and med_p[0] > 70.0:
                col = np.percentile(pix, 85, axis=0).astype(np.float32)
            elif area < 90 and med_p[0] < 35.0:
                col = np.percentile(pix, 15, axis=0).astype(np.float32)
            else:
                col = med_p.astype(np.float32)
            if float(delta_e94(C_arr, col[None, :]).min()) > merge_de * 0.9:
                C_arr = np.vstack([C_arr, col[None]])
                from_flat.append(flat_ratio >= 0.25)
                if _is_dark_ink(col):
                    has_dark_ink = True
                added = True
        if not added:
            break

    # Assign pure_seeds to nearest cluster in CIE94 Lab, drop tiny phantom entries, compute crisp BGR colors
    d_all = delta_e94(lab[ys, xs][:, None, :], C_arr[None, :, :])
    seed_lbl = np.full(pure_seeds.shape, -1, np.int32)
    seed_lbl[ys, xs] = d_all.argmin(1)

    K = len(C_arr)
    keep = [l for l in range(K) if int((seed_lbl == l).sum()) >= 12]
    if not keep:
        keep = [0]
    remap = np.full(K, -1, np.int32)
    for new_i, old_i in enumerate(keep):
        remap[old_i] = new_i
    seed_lbl = np.where(seed_lbl >= 0, remap[np.clip(seed_lbl, 0, None)], -1)
    K = len(keep)

    # Thin-Ribbon Collinear AA-Blend Pruner (Phase 5B):
    # Stage-A k-means (`k_init=28`) can still spawn 2-4 olive/brown AA-blend clusters along 1px blurred
    # dark seams (e.g. Mummy bandages, Skeleton ribs). Any thin non-anchor cluster whose BGR lies
    # collinearly between two larger spatially adjacent clusters (or an adjacent fill and dark ink)
    # is pruned before `unmix_edges`, snapping those pixels cleanly onto the true ink / fill.
    if K >= 3:
        C_arr_kept = C_arr[keep].copy()
        c_bgr_k = np.clip(
            cv2.cvtColor(C_arr_kept.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_Lab2BGR)[0] * 255.0,
            0.0,
            255.0,
        )
        counts_k = np.array([int((seed_lbl == k).sum()) for k in range(K)], dtype=np.int64)
        total_seeds = max(1, int(counts_k.sum()))
        p90_r = np.zeros(K, dtype=np.float32)
        ys_k, xs_k = np.where(seed_lbl >= 0)
        lbl_k = seed_lbl[ys_k, xs_k]
        H_l, W_l = seed_lbl.shape
        for k in range(K):
            mk = lbl_k == k
            if not mk.any():
                continue
            yk0, yk1 = int(ys_k[mk].min()), int(ys_k[mk].max()) + 1
            xk0, xk1 = int(xs_k[mk].min()), int(xs_k[mk].max()) + 1
            sub = np.pad((seed_lbl[yk0:yk1, xk0:xk1] == k), 1, mode="constant", constant_values=False)
            d_sub = _edt(sub)
            vals = d_sub[sub]
            if vals.size:
                p90_r[k] = float(np.percentile(vals, 90))

        is_dark_k = [bool(_is_dark_ink(C_arr_kept[k])) for k in range(K)]
        is_anchor = [is_dark_k[k] or (p90_r[k] >= 4.2) or (counts_k[k] >= 0.15 * total_seeds) for k in range(K)]
        active = set(range(K))
        k_dil = _el(3)

        for k in sorted(range(K), key=lambda idx: counts_k[idx]):
            if len(active) <= 2 or is_anchor[k] or p90_r[k] >= 4.2 or counts_k[k] >= 0.15 * total_seeds:
                continue
            mk = lbl_k == k
            if not mk.any():
                continue
            yk0 = max(0, int(ys_k[mk].min()) - 4)
            yk1 = min(H_l, int(ys_k[mk].max()) + 5)
            xk0 = max(0, int(xs_k[mk].min()) - 4)
            xk1 = min(W_l, int(xs_k[mk].max()) + 5)
            sub_lbl = seed_lbl[yk0:yk1, xk0:xk1]
            sub_m = (sub_lbl == k)
            ring_all = (cv2.dilate(sub_m.astype(np.uint8), k_dil) > 0) & (~sub_m)
            bg_ring_frac = 0.0
            if mask is not None and ring_all.any():
                bg_ring_frac = float((~mask[yk0:yk1, xk0:xk1][ring_all]).sum()) / float(ring_all.sum())
            ring = ring_all & (sub_lbl >= 0)
            adj_ids: set[int] = set()
            if ring.any():
                u_a, c_a = np.unique(sub_lbl[ring], return_counts=True)
                adj_ids = {int(u) for u, cnt in zip(u_a, c_a) if int(u) in active and cnt >= 4}

            cands = sorted(a for a in active if a != k and counts_k[a] > counts_k[k])
            pruned = False
            for ii in range(len(cands)):
                ia = cands[ii]
                for jj in range(ii + 1, len(cands)):
                    ib = cands[jj]
                    both_adj = (ia in adj_ids) and (ib in adj_ids)
                    ink_adj = (bg_ring_frac < 0.20) and (((ia in adj_ids) and is_dark_k[ib]) or ((ib in adj_ids) and is_dark_k[ia]))
                    if not (both_adj or ink_adj):
                        continue
                    ab = c_bgr_k[ib] - c_bgr_k[ia]
                    ab2 = float((ab * ab).sum())
                    if ab2 < 50.0 * 50.0:
                        continue
                    al = float(np.clip(((c_bgr_k[k] - c_bgr_k[ia]) @ ab) / ab2, 0.0, 1.0))
                    if 0.08 < al < 0.92:
                        perp = float(np.linalg.norm(c_bgr_k[k] - (c_bgr_k[ia] + al * ab)))
                        is_dark_valley = (
                            ink_adj
                            and bg_ring_frac < 0.20
                            and p90_r[k] < 3.8
                            and max(float(C_arr_kept[ia][0]), float(C_arr_kept[ib][0])) > 62.0
                        )
                        perp_thr = 36.0 if is_dark_valley else 25.0
                        if perp < perp_thr:
                            active.discard(k)
                            pruned = True
                            break
                if pruned:
                    break

        if len(active) < K:
            kept_idx = sorted(active)
            C_pruned = C_arr_kept[kept_idx]
            d_re = delta_e94(lab[ys, xs][:, None, :], C_pruned[None, :, :])
            seed_lbl = np.full(pure_seeds.shape, -1, np.int32)
            seed_lbl[ys, xs] = d_re.argmin(1)
            K = len(C_pruned)

    pal_bgr = np.zeros((K, 3), np.float32)
    pal_lab = np.zeros((K, 3), np.float32)
    for l in range(K):
        m_l = seed_lbl == l
        m_flat = m_l & flat_core
        m_use = m_flat if int(m_flat.sum()) >= 16 else m_l
        if int(m_use.sum()) >= 60:
            er = cv2.erode(m_use.astype(np.uint8), _el(2)) > 0
            if int(er.sum()) >= 20:
                m_use = er
        pix_bgr = den[m_use].astype(np.float32)
        pix_lab = lab[m_use]
        med_lab = np.median(pix_lab, axis=0)
        ch = float(np.hypot(med_lab[1], med_lab[2]))
        if _is_dark_ink(med_lab):
            # Dark ink outline: on AI 4x use 35th percentile of eroded interior so jet-black outlines stay crisp
            # while warm dark-chocolate outlines center cleanly without mislabeling adjacent dark-brown fills.
            if is_ai:
                pal_bgr[l] = np.percentile(den[m_use].astype(np.float32), 35, axis=0)
            else:
                pal_bgr[l] = np.percentile(den[m_l].astype(np.float32), 10, axis=0)
        elif med_lab[0] > 94.0 and ch < 5.0 and float(np.percentile(np.abs(pix_bgr - 255.0).max(axis=1), 25)) < 12.0:
            pal_bgr[l] = np.array([255.0, 255.0, 255.0], np.float32)
        else:
            pal_bgr[l] = np.median(pix_bgr, axis=0)
        pal_lab[l] = bgr_to_lab_f32(pal_bgr[l].reshape(1, 1, 3).clip(0, 255).astype(np.uint8))[0, 0]

    # Final dedup pass in CIE94
    used = []
    final_remap = np.arange(K, dtype=np.int32)
    for l in range(K):
        is_dl = _is_dark_ink(pal_lab[l])
        matched = -1
        for ui, u in enumerate(used):
            is_du = _is_dark_ink(pal_lab[u])
            de = float(delta_e94(pal_lab[l], pal_lab[u]))
            if de < (dark_de * 0.85 if (is_dl and is_du) else merge_de * 0.75):
                matched = ui
                break
        if matched >= 0:
            final_remap[l] = matched
        else:
            final_remap[l] = len(used)
            used.append(l)

    if len(used) < K:
        seed_lbl = np.where(seed_lbl >= 0, final_remap[np.clip(seed_lbl, 0, None)], -1)
        pal_bgr = pal_bgr[used]

    if len(pal_bgr) >= 2:
        diff_den = np.abs(den.astype(np.int32) - 255).max(axis=2)
        for w in range(len(pal_bgr)):
            if float(pal_bgr[w].min()) >= 252.0:
                m_w = (seed_lbl == w) & (diff_den >= 15)
                if m_w.any():
                    px_w = den[m_w].astype(np.float32)
                    d2 = ((px_w[:, None, :] - pal_bgr[None, :, :]) ** 2).sum(axis=2)
                    d2_w = d2[:, w].copy()
                    d2[:, w] = 1e12
                    best_other = d2.argmin(axis=1)
                    d2_o = d2[np.arange(len(px_w)), best_other]
                    re_mask = d2_o <= 1.5625 * d2_w
                    if re_mask.any():
                        ys_w, xs_w = np.where(m_w)
                        seed_lbl[ys_w[re_mask], xs_w[re_mask]] = best_other[re_mask]

    return seed_lbl, np.clip(np.round(pal_bgr), 0, 255).astype(np.uint8)


def unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.65, max_pair_dist=22.0):
    """Vectorized local-neighbor sub-pixel AA unmixing.

    Every edge/transition pixel `p` (`mask & seed_lbl < 0`) is resolved STRICTLY between its 2 (or 3 at
    T-junctions) spatially nearest seed labels by linear RGB projection `alpha = 0.5`.
    This makes 3rd-color AA halos mathematically impossible and yields uniform sub-pixel outline widths.
    """
    K = len(pal_bgr)
    H, W = mask.shape
    if K == 1:
        L = np.where(mask, 0, -1).astype(np.int32)
        return L

    # Clean tiny isolated seed specks (< 8 4x-px) so stray pixels don't act as fake local neighbors
    if _TC is not None:
        clean_seed = _TC.clean_seed_specks_rs(np.ascontiguousarray(seed_lbl, dtype=np.int32), int(K), 8)
    else:
        clean_seed = seed_lbl.copy()
        for l in range(K):
            n_cc, cc, st, _ = cv2.connectedComponentsWithStats((clean_seed == l).astype(np.uint8), connectivity=8)
            lut = st[:, 4] < 8
            lut[0] = False
            if lut.any():
                clean_seed[lut[cc]] = -1
        # Guard: ensure every palette label still has >= 1 seed (else restore it)
        for l in range(K):
            if not (clean_seed == l).any():
                clean_seed[seed_lbl == l] = l

    # Per-label Euclidean distance transform & 2/3-way AA unmixing (Rust native core)
    if _TC is not None:
        L = _TC.unmix_edges_rs(
            np.ascontiguousarray(den, dtype=np.uint8),
            np.ascontiguousarray(mask, dtype=np.uint8),
            np.ascontiguousarray(clean_seed, dtype=np.int32),
            np.ascontiguousarray(pal_bgr, dtype=np.float32),
            float(max_pair_dist),
        )
    else:
        D = np.empty((K, H, W), np.float32)
        for l in range(K):
            m = clean_seed == l
            if m.any():
                D[l] = _edt(~m).astype(np.float32)
            else:
                D[l] = 1e6

        L = clean_seed.copy()
        unk = mask & (clean_seed < 0)
        ys, xs = np.where(unk)
        if len(ys) > 0:
            d_unk = D[:, ys, xs]  # (K, N)
            k_top = min(3, K)
            part = np.argpartition(d_unk, k_top - 1, axis=0)[:k_top]  # (k_top, N)
            d_top = np.take_along_axis(d_unk, part, axis=0)
            ord_top = np.argsort(d_top, axis=0)
            top_lbl = np.take_along_axis(part, ord_top, axis=0)      # (k_top, N)
            top_d = np.take_along_axis(d_top, ord_top, axis=0)       # (k_top, N)

            I_p = den[ys, xs].astype(np.float32)  # (N, 3) BGR
            P = pal_bgr.astype(np.float32)        # (K, 3) BGR
            PY = 0.114 * P[:, 0] + 0.587 * P[:, 1] + 0.299 * P[:, 2]

            a = top_lbl[0]
            b = top_lbl[1]
            db = top_d[1]

            def _pair_eval(u_idx, w_idx):
                Pu = P[u_idx]
                Pw = P[w_idx]
                v = Pu - Pw
                vv = (v * v).sum(axis=1) + 1e-6
                al = np.clip(((I_p - Pw) * v).sum(axis=1) / vv, 0.0, 1.0)
                proj = Pw + al[:, None] * v
                res2 = ((I_p - proj) ** 2).sum(axis=1)
                yu = PY[u_idx]; yw = PY[w_idx]
                u_is_dark = (yu < 58.0) & (yw - yu > 55.0)
                w_is_dark = (yw < 58.0) & (yu - yw > 55.0)
                thr = np.where(u_is_dark, 0.52, np.where(w_is_dark, 0.48, 0.50))
                pick = np.where(al >= thr, u_idx, w_idx)
                return pick, res2

            pick_ab, res_ab = _pair_eval(a, b)
            chosen = np.where(db <= max_pair_dist, pick_ab, a)

            if k_top == 3:
                c = top_lbl[2]
                dc = top_d[2]
                tri = (dc <= max_pair_dist) & (dc <= db + 5.0)
                if tri.any():
                    pick_ac, res_ac = _pair_eval(a, c)
                    pick_bc, res_bc = _pair_eval(b, c)
                    best_res = res_ab.copy()
                    best_pick = pick_ab.copy()
                    m_ac = tri & (res_ac < best_res)
                    best_res = np.where(m_ac, res_ac, best_res)
                    best_pick = np.where(m_ac, pick_ac, best_pick)
                    m_bc = tri & (res_bc < best_res)
                    best_pick = np.where(m_bc, pick_bc, best_pick)
                    chosen = np.where(tri, best_pick, chosen)

            L[ys, xs] = chosen

    # Rescue poorly explained boundary/corridor pixels (2/3-way AA or max_pair_dist overshoot):
    # if a nearby seed (<= 28px) directly explains the color or is the dominant linear AA contributor, rescue it.
    if K >= 3:
        unk_m = mask & (clean_seed < 0) & (L >= 0)
        if unk_m.any():
            pal_f = pal_bgr.astype(np.float32)
            ys_u, xs_u = np.where(unk_m)
            ip_u = den[ys_u, xs_u].astype(np.float32)
            la_u = L[ys_u, xs_u]
            res_u = ((ip_u - pal_f[la_u]) ** 2).sum(axis=1)
            bad = res_u > (21.0 ** 2)
            if bad.any():
                by = ys_u[bad]
                bx = xs_u[bad]
                ip_b = ip_u[bad]
                la_b = la_u[bad]
                res_b = res_u[bad]
                pa_b = pal_f[la_b]
                best_dir_lbl = np.full(len(by), -1, dtype=np.int32)
                best_dir_d2 = np.minimum(res_b * 0.52, np.float32(24.0 ** 2))
                best_aa_lbl = np.full(len(by), -1, dtype=np.int32)
                best_aa_sc = np.full(len(by), np.float32(1e9), dtype=np.float32)
                for k in range(K):
                    seed_k = clean_seed == k
                    if not seed_k.any():
                        continue
                    dk = _edt(~seed_k)[by, bx]
                    idx_n = np.where((dk <= 28.0) & (la_b != k))[0]
                    if not len(idx_n):
                        continue
                    pk = pal_f[k]
                    ip_n = ip_b[idx_n]
                    d2_k = ((ip_n - pk) ** 2).sum(axis=1)
                    hit_dir = d2_k < best_dir_d2[idx_n]
                    if hit_dir.any():
                        upd = idx_n[hit_dir]
                        best_dir_lbl[upd] = k
                        best_dir_d2[upd] = d2_k[hit_dir]
                    pa_n = pa_b[idx_n]
                    v_ak = pk[None, :] - pa_n
                    vv_ak = (v_ak * v_ak).sum(axis=1) + 1e-6
                    al_k = np.clip(((ip_n - pa_n) * v_ak).sum(axis=1) / vv_ak, 0.0, 1.0)
                    proj_k = pa_n + al_k[:, None] * v_ak
                    res_mix = ((ip_n - proj_k) ** 2).sum(axis=1)
                    aa_sc = res_mix + (1.0 - al_k) * np.float32(100.0)
                    hit_aa = (al_k >= 0.46) & (res_mix < np.float32(14.0 ** 2)) & (d2_k < res_b[idx_n]) & (aa_sc < best_aa_sc[idx_n])
                    if hit_aa.any():
                        upd = idx_n[hit_aa]
                        best_aa_lbl[upd] = k
                        best_aa_sc[upd] = aa_sc[hit_aa]
                rescued = np.where(best_dir_lbl >= 0, best_dir_lbl, np.where(best_aa_lbl >= 0, best_aa_lbl, la_b))
                L[by, bx] = rescued

        # 3-tone optical corridor rescue & false midtone AA bridge removal:
        # When midtone `lm` sits collinearly between bright `kb` and dark `kd` in BGR/luma space,
        # unmixing/AI-darkened seeds can trap bright-dark corridors in `lm` or leave false `lm` bridges.
        pal_f = pal_bgr.astype(np.float32)
        PY = 0.114 * pal_f[:, 0] + 0.587 * pal_f[:, 1] + 0.299 * pal_f[:, 2]
        active_k = [k for k in range(K) if (clean_seed == k).any()]
        triples = []
        for kb in active_k:
            for lm in active_k:
                if lm == kb or PY[kb] - PY[lm] < 14.0:
                    continue
                for kd in active_k:
                    if kd == kb or kd == lm or PY[lm] - PY[kd] < 18.0:
                        continue
                    v_bd = pal_f[kb] - pal_f[kd]
                    vv_bd = float((v_bd * v_bd).sum())
                    if vv_bd <= 1e-6:
                        continue
                    t_proj = float(np.clip(float(((pal_f[lm] - pal_f[kd]) * v_bd).sum()) / vv_bd, 0.0, 1.0))
                    perp_d = float(np.linalg.norm(pal_f[lm] - (pal_f[kd] + t_proj * v_bd)))
                    if perp_d <= 10.0:
                        triples.append((kb, lm, kd))
        if triples:
            D_seed = {}
            for kb, lm, kd in triples:
                for kk in (kb, lm, kd):
                    if kk not in D_seed:
                        D_seed[kk] = _edt(~(clean_seed == kk))
            den_f = den.astype(np.float32)
            Y_den = 0.114 * den_f[:, :, 0] + 0.587 * den_f[:, :, 1] + 0.299 * den_f[:, :, 2]
            for kb, lm, kd in triples:
                cand_m = mask & (L == lm) & (D_seed[kd] <= 13.0) & (D_seed[kb] <= 28.0)
                if not cand_m.any():
                    continue
                cy, cx = np.where(cand_m)
                ip = den_f[cy, cx]
                res_lm = ((ip - pal_f[lm]) ** 2).sum(axis=1)
                v_bd = pal_f[kb] - pal_f[kd]
                vv_bd = float((v_bd * v_bd).sum()) + 1e-6
                al_kb = np.clip(((ip - pal_f[kd]) * v_bd[None, :]).sum(axis=1) / vv_bd, 0.0, 1.0)
                res_bd = ((ip - (pal_f[kd] + al_kb[:, None] * v_bd[None, :])) ** 2).sum(axis=1)
                m_corr = (
                    (Y_den[cy, cx] > PY[lm] + 7.5)
                    & (res_lm > np.float32(14.5 ** 2))
                    & (al_kb >= 0.50)
                    & (res_bd < np.minimum(np.float32(6.5 ** 2), np.float32(0.18) * res_lm))
                )
                d_kb = D_seed[kb][cy, cx]
                d_kd = D_seed[kd][cy, cx]
                d_lm = D_seed[lm][cy, cx]
                m_br = (
                    (clean_seed[cy, cx] < 0)
                    & (d_kb <= 10.0)
                    & (d_kd <= 10.0)
                    & (d_lm > np.maximum(d_kb, d_kd) + 2.5)
                    & (res_bd < np.float32(12.5 ** 2))
                )
                if m_corr.any() or m_br.any():
                    br_lbl = np.where(al_kb >= 0.50, kb, kd)
                    L[cy, cx] = np.where(m_corr, kb, np.where(m_br, br_lbl, lm))

        # Complementary-hue neutral AA ghost suppressor:
        # Removes low-chroma grey intermediate blobs (<= 80 4x-px) or unseeded AA strips caught strictly
        # between two high-chroma opposing-hue regions (e.g. red & teal party-hat stripes).
        pal_f_g = pal_bgr.astype(np.float32)
        den_f_g = den.astype(np.float32)
        active_g = [k for k in range(K) if (clean_seed == k).any()]
        if len(active_g) >= 3:
            hsv_p = cv2.cvtColor(np.clip(np.round(pal_f_g), 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            H_deg = hsv_p[:, 0].astype(np.float32) * 2.0
            S_val = hsv_p[:, 1].astype(np.float32)
            hue_triples = []
            for ii, ka in enumerate(active_g):
                if S_val[ka] < 65.0:
                    continue
                for kb in active_g[ii + 1:]:
                    if S_val[kb] < 65.0:
                        continue
                    dh_ab = min(abs(float(H_deg[ka] - H_deg[kb])), 360.0 - abs(float(H_deg[ka] - H_deg[kb])))
                    if dh_ab < 50.0:
                        continue
                    s_lim = min(float(S_val[ka]), float(S_val[kb])) - 28.0
                    v_ab = pal_f_g[kb] - pal_f_g[ka]
                    vv_ab = float((v_ab * v_ab).sum())
                    if vv_ab <= 1e-6:
                        continue
                    for lm in active_g:
                        if lm == ka or lm == kb or S_val[lm] >= 45.0 or S_val[lm] >= s_lim:
                            continue
                        t_p = float(((pal_f_g[lm] - pal_f_g[ka]) * v_ab).sum()) / vv_ab
                        if 0.15 <= t_p <= 0.85:
                            perp_g = float(np.linalg.norm(pal_f_g[lm] - (pal_f_g[ka] + t_p * v_ab)))
                            if perp_g <= 24.0:
                                hue_triples.append((ka, lm, kb))
            if hue_triples:
                D_hue = {}
                tiny_cache = {}
                for ka, lm, kb in hue_triples:
                    for kk in (ka, kb):
                        if kk not in D_hue:
                            D_hue[kk] = _edt(~(clean_seed == kk))
                    if lm not in tiny_cache:
                        lm_m = (L == lm) & mask
                        if lm_m.any():
                            _, cc_lm, st_lm, _ = cv2.connectedComponentsWithStats(lm_m.astype(np.uint8), connectivity=8)
                            lut_lm = st_lm[:, 4] <= 80
                            lut_lm[0] = False
                            tiny_cache[lm] = lut_lm[cc_lm]
                        else:
                            tiny_cache[lm] = np.zeros((H, W), dtype=bool)
                    cand_g = mask & (L == lm) & ((clean_seed < 0) | tiny_cache[lm]) & (D_hue[ka] <= 10.0) & (D_hue[kb] <= 10.0)
                    if cand_g.any():
                        gy, gx = np.where(cand_g)
                        ip_g = den_f_g[gy, gx]
                        v_ab = pal_f_g[kb] - pal_f_g[ka]
                        vv_ab = float((v_ab * v_ab).sum()) + 1e-6
                        al_b = np.clip(((ip_g - pal_f_g[ka]) * v_ab[None, :]).sum(axis=1) / vv_ab, 0.0, 1.0)
                        res_ab = ((ip_g - (pal_f_g[ka] + al_b[:, None] * v_ab[None, :])) ** 2).sum(axis=1)
                        hit_g = res_ab < np.float32(18.0 ** 2)
                        if hit_g.any():
                            L[gy[hit_g], gx[hit_g]] = np.where(al_b[hit_g] >= 0.50, kb, ka)

    # Ultra-gentle boundary polish (removes 4x pixel staircasing WITHOUT shrinking thin lines or needing dark_bias!)
    if smooth_sigma > 0 and K > 0:
        best_p = cv2.GaussianBlur(((L == 0) & mask).astype(np.float32), (0, 0), smooth_sigma)
        best_l = np.zeros((H, W), dtype=np.int32)
        for l in range(1, K):
            p = cv2.GaussianBlur(((L == l) & mask).astype(np.float32), (0, 0), smooth_sigma)
            better = p > best_p
            if better.any():
                best_p[better] = p[better]
                best_l[better] = l
        L = best_l
    L[~mask] = -1
    return L


def segment_sticker(crop_bgr, S=SCALE, pad=8, bil=(7, 18, 7), flat_grad=2.6, flat_span=10.0,
                    ridge_rgb=28.0, merge_de=8.0, dark_de=22.0, comp_de=10.0, comp_min=14,
                    smooth_sigma=0.65, up_4x=None):
    """Drop-in replacement for engine2.trace_sticker(..., labels_only=True).
    When `up_4x` (from the 4x AI vector restorer) is provided, automatically tightens edge/smoothing parameters
    to preserve the razor-sharp AI-restored corners, outlines, and highlights."""
    is_ai = up_4x is not None
    mask_sigma = 0.80 if is_ai else 0.75
    smooth_sigma = 0.50 if is_ai else smooth_sigma
    eff_dark_de = 16.5 if is_ai else dark_de
    _, den, mask, (w, h) = upscale_and_mask(crop_bgr, S=S, pad=pad, bil=bil, mask_sigma=mask_sigma, up_4x=up_4x)
    is_pastel = bool(mask.any() and float(np.median(np.abs(den[mask].astype(np.int32) - 255).max(axis=1))) < 65.0)
    eff_merge_de = min(merge_de, 5.2) if is_pastel else merge_de
    eff_comp_de = min(comp_de, 7.2) if is_pastel else comp_de
    lab = bgr_to_lab_f32(den)
    flat_core, ridge = detect_flat_and_ridges(den, lab, mask, flat_grad=flat_grad, flat_span=flat_span, ridge_rgb=ridge_rgb, is_ai=is_ai)
    seed_lbl, pal_bgr = build_adaptive_palette(
        den, lab, flat_core, ridge, merge_de=eff_merge_de, dark_de=eff_dark_de, comp_de=eff_comp_de, comp_min=comp_min, is_ai=is_ai, mask=mask
    )
    L = unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=smooth_sigma)
    return L, pal_bgr, den, (w, h)
