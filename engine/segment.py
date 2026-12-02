"""Physics-based sub-pixel icon segmentation orchestrator."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from . import restorer_onnx as ONNX_R
from .unmix import _edt, unmix_edges
from .palette import (
    _lut_mask, _u8_median_gt, _bgr_luma_u8, _el,
    bgr_to_lab_f32, delta_e94, _seg_eval_rgb,
    detect_flat_and_ridges, build_adaptive_palette,
)

try:
    import tracecraft_core as _TC
except ImportError:
    _TC = None


SCALE = 4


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

def segment_sticker(crop_bgr, S=SCALE, pad=8, bil=(7, 18, 7), flat_grad=2.6, flat_span=10.0,
                    ridge_rgb=28.0, merge_de=8.0, dark_de=22.0, comp_de=10.0, comp_min=14,
                    smooth_sigma=0.65, up_4x=None, sheet_palette=None):
    """Drop-in replacement for engine2.trace_sticker(..., labels_only=True).
    When `up_4x` (from the 4x AI vector restorer) is provided, automatically tightens edge/smoothing parameters
    to preserve the razor-sharp AI-restored corners, outlines, and highlights."""
    is_ai = up_4x is not None
    mask_sigma = 0.80 if is_ai else 0.75
    smooth_sigma = 0.50 if is_ai else smooth_sigma
    eff_dark_de = 15.5 if is_ai else dark_de
    _, den, mask, (w, h) = upscale_and_mask(crop_bgr, S=S, pad=pad, bil=bil, mask_sigma=mask_sigma, up_4x=up_4x)
    raw_4x = None
    if is_ai:
        crop_pad = cv2.copyMakeBorder(crop_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        raw_4x = cv2.resize(crop_pad, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_NEAREST)
    is_pastel = bool(mask.any() and float(np.median(np.abs(den[mask].astype(np.int32) - 255).max(axis=1))) < 65.0)
    eff_merge_de = min(merge_de, 5.2) if is_pastel else merge_de
    eff_comp_de = min(comp_de, 7.2) if is_pastel else comp_de
    lab = bgr_to_lab_f32(den)
    flat_core, ridge = detect_flat_and_ridges(den, lab, mask, flat_grad=flat_grad, flat_span=flat_span, ridge_rgb=ridge_rgb, is_ai=is_ai)
    seed_lbl, pal_bgr = build_adaptive_palette(
        den, lab, flat_core, ridge, merge_de=eff_merge_de, dark_de=eff_dark_de, comp_de=eff_comp_de,
        comp_min=comp_min, is_ai=is_ai, mask=mask, raw_4x=raw_4x, sheet_palette=sheet_palette,
    )
    L = unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=smooth_sigma)
    return L, pal_bgr, den, (w, h)
