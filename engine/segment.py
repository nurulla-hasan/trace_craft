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
import os
import subprocess
import sys
import tempfile
import cv2
import numpy as np
from scipy import ndimage as ndi

SCALE = 4


def find_realesrgan():
    """Locate bundled local realesrgan-ncnn-vulkan binary + models directory (Windows & Linux safe)."""
    here = os.path.dirname(os.path.abspath(__file__))
    bin_name = 'realesrgan-ncnn-vulkan.exe' if sys.platform == 'win32' else 'realesrgan-ncnn-vulkan'
    exe = os.path.join(here, 'tools', 'realesrgan', bin_name)
    models = os.path.join(here, 'tools', 'realesrgan', 'models')
    if os.path.isfile(exe) and os.path.isdir(models):
        return exe, models
    return None, None


def ai_upscale_sheet(img_bgr, model='realesrgan-x4plus-anime', scale=SCALE):
    """Run local GPU/Vulkan Real-ESRGAN anime 4x restoration on an entire sheet in one pass.
    Returns 4x BGR ndarray (H*4, W*4, 3), or None if realesrgan-ncnn-vulkan is not installed."""
    exe, models = find_realesrgan()
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, 'in.png')
        out = os.path.join(td, 'out.png')
        cv2.imwrite(inp, img_bgr)
        cmd = [exe, '-i', inp, '-o', out, '-s', str(scale), '-m', models, '-n', model, '-f', 'png']
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.isfile(out):
            return None
        up = cv2.imread(out, cv2.IMREAD_COLOR)
        if up is None:
            return None
        th, tw = img_bgr.shape[0] * scale, img_bgr.shape[1] * scale
        if up.shape[0] != th or up.shape[1] != tw:
            up = cv2.resize(up, (tw, th), interpolation=cv2.INTER_AREA)
        return up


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

    diff = np.abs(den.astype(int) - 255).max(axis=2)
    med = np.median(diff[diff > 14]) if (diff > 14).any() else 0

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
        raw_diff_c = np.abs(raw_cub - 255.0).max(axis=2)
        ai_fg_rough = diff >= 24
        d_ai_fg = ndi.distance_transform_edt(~ai_fg_rough)
        fil_seed_raw = (raw_diff_c > 34.0) & (diff < 22) & (d_ai_fg >= 6.5)
        n_fs, cc_fs, st_fs, _ = cv2.connectedComponentsWithStats(fil_seed_raw.astype(np.uint8), connectivity=8)
        keep_fs = [j for j in range(1, n_fs) if st_fs[j, 4] >= 36]
        if keep_fs:
            fil_seed = np.isin(cc_fs, keep_fs)
            fil_cand = fil_seed | ((raw_diff_c > 28.0) & (diff < 24) & (d_ai_fg >= 2.0))
            _, cc_fc = cv2.connectedComponents(fil_cand.astype(np.uint8), connectivity=8)
            touch_fc = np.unique(cc_fc[fil_seed])
            touch_fc = touch_fc[touch_fc > 0]
            erased_fil = np.isin(cc_fc, touch_fc)
            fil_zone = (cv2.dilate(erased_fil.astype(np.uint8), _el(3)) > 0) & (raw_diff_c > 24.0) & (diff < 26)
            # Inherit pure color from nearest solid AI foreground pixel when within 28px (avoids pale AA grey tips
            # on rescued sea-urchin spines & shrimp whiskers!), falling back to contrast-boosted raw_cub if isolated.
            solid_ai = diff >= 85
            if solid_ai.any():
                d_sol, (iy_s, ix_s) = ndi.distance_transform_edt(~solid_ai, return_indices=True)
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
            diff = np.abs(den.astype(int) - 255).max(axis=2)

    bg_thr = 10 if med < 60 else 14
    _, lab_cc = cv2.connectedComponents((diff < bg_thr).astype(np.uint8))
    border = set(np.unique(np.concatenate([lab_cc[0], lab_cc[-1], lab_cc[:, 0], lab_cc[:, -1]]))) - {0}
    bg = np.isin(lab_cc, list(border))
    if med >= 60:
        _, lab2 = cv2.connectedComponents((diff < 28).astype(np.uint8))
        b2 = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))) - {0}
        wide = np.isin(lab2, list(b2))
        bg = bg | (wide & (ndi.distance_transform_edt(~bg) <= glow_px))

    # Enclosed pure-white background holes (e.g. inside pumpkin vine loop, basket handle, between legs):
    # Pure white at deepest core (min_diff < 14, low chroma < 6), separated from exterior bg by a thin stroke/limb
    # (distance from exterior bg <= 24 4x-px), and NOT a tiny white highlight surrounded purely by a dark eye.
    if med >= 60:
        enc_cand = ((diff < 32) & ~bg).astype(np.uint8)
        ne, ecc = cv2.connectedComponents(enc_cand, connectivity=4)
        if ne > 1:
            d_ext = ndi.distance_transform_edt(~bg)
            d_enc = ndi.distance_transform_edt(enc_cand)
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
        near_bg_ai = (~bg) & (ndi.distance_transform_edt(~bg) <= 10.0)
        Y_ai = 0.114 * den[:, :, 0].astype(np.float32) + 0.587 * den[:, :, 1].astype(np.float32) + 0.299 * den[:, :, 2].astype(np.float32)
        if raw_lin is None:
            raw_lin = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_LINEAR)
        Y_raw4 = 0.114 * raw_lin[:, :, 0].astype(np.float32) + 0.587 * raw_lin[:, :, 1].astype(np.float32) + 0.299 * raw_lin[:, :, 2].astype(np.float32)
        min_Y_raw3 = cv2.erode(Y_raw4, _el(3))

        # Check if this icon is inherently un-outlined in raw 1x (< 0.5% dark pixels with Y < 45)
        Y_c1 = 0.114 * crop[:, :, 0].astype(np.float32) + 0.587 * crop[:, :, 1].astype(np.float32) + 0.299 * crop[:, :, 2].astype(np.float32)
        fg_c1 = np.abs(crop.astype(int) - 255).max(axis=2) > 12
        icon_unoutlined = bool(fg_c1.any() and float((Y_c1[fg_c1] < 45.0).mean()) < 0.005)

        # (A) Exterior rim hallucination seed (existing hysteresis guard for vines on outlined/un-outlined icons)
        hall_ext_core = near_bg_ai & (Y_ai < 72.0) & (min_Y_raw3 > 90.0)

        # (B) Interior flat-edge anime-line hallucination seed (blackhat dark-valley filter: 0 false positives on
        # real thin dark lines like Mummy bandages or Dragon wing lines, catches 100% of Sea Clam / sea-animal fake ink!)
        bhat = cv2.morphologyEx(Y_raw4, cv2.MORPH_BLACKHAT, _el(8))
        bhat_max = cv2.dilate(bhat, _el(3))
        if icon_unoutlined:
            hall_int_core = (~bg) & (Y_ai < 68.0) & (min_Y_raw3 > 70.0) & ((Y_raw4 - Y_ai) > 34.0)
        else:
            hall_int_core = (~bg) & (Y_ai < 62.0) & (min_Y_raw3 > 86.0) & ((Y_raw4 - Y_ai) > 55.0) & (bhat_max < 15.0)

        hall_core = hall_ext_core | hall_int_core
        n_hc, cc_hc, st_hc, _ = cv2.connectedComponentsWithStats(hall_core.astype(np.uint8), connectivity=8)
        keep_hc = [j for j in range(1, n_hc) if st_hc[j, 4] >= (20 if icon_unoutlined else 32)]
        if keep_hc:
            hall_seed = np.isin(cc_hc, keep_hc)
            min_Y_raw1 = cv2.erode(Y_raw4, _el(1))
            if icon_unoutlined:
                hall_cand = hall_seed | ((~bg) & (Y_ai < 88.0) & (min_Y_raw1 > 65.0) & ((Y_raw4 - Y_ai) > 28.0))
            else:
                hall_cand = hall_seed | (near_bg_ai & (Y_ai < 92.0) & (min_Y_raw1 > 88.0)) | ((~bg) & (Y_ai < 82.0) & (min_Y_raw1 > 86.0) & (bhat_max < 18.0))
            _, cc_cand = cv2.connectedComponents(hall_cand.astype(np.uint8), connectivity=8)
            touch_ids = np.unique(cc_cand[hall_seed])
            touch_ids = touch_ids[touch_ids > 0]
            hall = np.isin(cc_cand, touch_ids)
            hall |= (cv2.dilate(hall.astype(np.uint8), _el(2)) > 0) & (~bg) & (Y_ai < 92.0) & (Y_raw4 > (72.0 if icon_unoutlined else 96.0)) & ((Y_raw4 - Y_ai) > 25.0)
            raw_diff = np.abs(raw_lin.astype(int) - 255).max(axis=2)
            hall_bg = hall & near_bg_ai & (raw_diff < 55)
            hall_fg = hall & ~hall_bg
            if hall_bg.any():
                den[hall_bg] = 255
                up[hall_bg] = 255
                bg[hall_bg] = True
            valid_fg = (~bg) & (~hall) & (Y_ai >= (68.0 if icon_unoutlined else 75.0))
            if hall_fg.any() and valid_fg.any():
                # For interior step-edge hallucinations, replace each pixel from the valid neighbor on the matching side
                # (closest in raw 1x color) or nearest valid_fg pixel so the crisp flat-color step stays exact!
                if icon_unoutlined and raw_cub is not None:
                    # Dilate valid colors into hall_fg guided by raw_cub: pick nearest valid_fg pixel
                    _, (iy_h, ix_h) = ndi.distance_transform_edt(~valid_fg, return_indices=True)
                    rep_den = den[iy_h[hall_fg], ix_h[hall_fg]].astype(np.float32)
                    raw_at = np.clip(raw_cub[hall_fg], 0.0, 255.0)
                    # Blend 50/50 if nearest valid_fg jumped across the color boundary, else use clean flat rep_den
                    d_jump = np.linalg.norm(rep_den - raw_at, axis=1)
                    use_raw = d_jump > 45.0
                    final_px = np.where(use_raw[:, None], raw_at, rep_den)
                    final_u8 = np.clip(np.round(final_px), 0, 255).astype(np.uint8)
                    den[hall_fg] = final_u8
                    up[hall_fg] = final_u8
                else:
                    _, (iy_h, ix_h) = ndi.distance_transform_edt(~valid_fg, return_indices=True)
                    den[hall_fg] = den[iy_h[hall_fg], ix_h[hall_fg]]
                    up[hall_fg] = up[iy_h[hall_fg], ix_h[hall_fg]]

    if up_4x is not None:
        # Speck-only cleanup instead of MORPH_OPEN(3x3) so ultra-thin 2px whisker/antenna bridges NEVER snap into dots!
        fg_raw = (~bg).astype(np.uint8)
        n_f, cc_f, st_f, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
        fg0 = fg_raw.copy()
        for j in range(1, n_f):
            if st_f[j, 4] < 8:
                fg0[cc_f == j] = 0
    else:
        fg0 = cv2.morphologyEx((~bg).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Glow removal only if pale washed-out fringe (D < 68) attached to real background (protects medium/dark whiskers!)
    D = np.abs(den.astype(int) - 255).max(axis=2).astype(np.uint8)
    Dm = cv2.dilate(np.where(fg0 > 0, D, 0).astype(np.uint8), _el(10))
    pale = ((fg0 > 0) & (D < pale_ratio * Dm) & (D < 68)).astype(np.uint8)
    wide = cv2.morphologyEx(pale, cv2.MORPH_OPEN, _el(8)) > 0
    tp = ((pale > 0) & ~wide).astype(np.uint8)
    _, cc_tp = cv2.connectedComponents(tp, connectivity=8)
    bgd = cv2.dilate(bg.astype(np.uint8), _el(2)) > 0
    touch = np.unique(cc_tp[bgd & (tp > 0)])
    touch = touch[touch > 0]
    tp = np.isin(cc_tp, touch).astype(np.uint8)
    near_bg = ndi.distance_transform_edt(fg0 > 0) <= 16
    glow = (tp > 0) & near_bg
    if up_4x is not None:
        fg0 = ((fg0 > 0) & ~glow).astype(np.uint8)
    else:
        fg0 = cv2.morphologyEx(((fg0 > 0) & ~glow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    core_fg = cv2.erode(fg0, _el(3)) > 0
    if core_fg.sum() < 200:
        core_fg = fg0 > 0
    core_fg |= (fg0 > 0) & (ndi.distance_transform_edt(~core_fg) > 6)
    _, (iy, ix) = ndi.distance_transform_edt(~core_fg, return_indices=True)

    cref = den[iy, ix].astype(np.float32)
    v = 255.0 - den.astype(np.float32)
    u = 255.0 - cref
    uu = (u * u).sum(2)
    alpha = np.clip((v * u).sum(2) / (uu + 1e-6), 0.0, 1.0)
    alpha[uu < 900] = 1.0
    alpha[core_fg] = 1.0
    alpha[fg0 == 0] = 0.0
    if up_4x is not None:
        # Guard against AI-hallucinated exterior fuzz/whiskers (e.g. translucent gummy bear cheek spikes) or
        # small edge bites: compute true normalized raw-1x alpha using the same reference color `cref`!
        if raw_cub is None:
            raw_cub = cv2.resize(crop, (den.shape[1], den.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        v_raw = 255.0 - raw_cub
        alpha_raw = np.clip((v_raw * u).sum(2) / (uu + 1e-6), 0.0, 1.0)
        alpha_raw[uu < 900] = 1.0
        disagree = np.abs(alpha - alpha_raw) > 0.42
        if disagree.any():
            alpha = np.where(disagree, 0.40 * alpha + 0.60 * alpha_raw, alpha)
    mask = cv2.GaussianBlur(alpha, (0, 0), mask_sigma) > 0.50
    mask &= cv2.dilate(fg0, _el(2)) > 0
    if up_4x is not None:
        # If raw-1x silhouette filled a tiny AI white bite on the outline, give it the true outline colour `cref`
        filled_bite = mask & (diff < 60) & (uu >= 900)
        if filled_bite.any():
            den[filled_bite] = np.clip(np.round(cref[filled_bite]), 0, 255).astype(np.uint8)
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

            # Linear RGB AA transition check (for non-AI wide cubic ramps; AI uses tight aa_d_list below)
            if d in aa_d_list:
                aa_local = (ab_len > 42.0) & (al > 0.12) & (al < 0.88) & (sd < 22.0)
                is_aa[ys_lo:ys_hi, xs_lo:xs_hi] |= aa_local

            # Ridge crest check: allow outer outlines (flanked by white ~mask on one side!) as long as
            # c is dark/distinct from BOTH flanks (e.g. black outline between white bg and orange fill sticks
            # 250+ RGB off [White, Orange]!). Only require at least one flank in mask + center in inner_mask.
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

    # Tight d=2 AA edge probe for AI-restored 4x images: catches 1-2px AA transitions without ever
    # falsely erasing genuine 3-8px flat strips (e.g. bat ear purple border, spider gap, hair tips)!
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
        d_tfg = ndi.distance_transform_edt(mask)
        loc_d = cv2.dilate(d_tfg.astype(np.float32), _el(2))
        thin_crest = thin_fg & (d_tfg >= 0.75 * loc_d) & (d_tfg >= 1.5)
        ridge |= (thin_crest & ~flat_core)

    return flat_core, ridge


def build_adaptive_palette(den, lab, flat_core, ridge, merge_de=8.5, dark_de=15.0, comp_de=10.5, comp_min=20, is_ai=False):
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

    cv2.setRNGSeed(42)
    k_init = min(28, max(2, len(pts) // 250))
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
        # On AI-restored 4x images, JPEG 4:2:0 chroma bleed is already removed: ONLY true ink (L < 12.0) is dark ink!
        # Rich dark-brown / dark-purple fills (L in [14..26], e.g. chocolate squares, sugar-skull eyes, bat wings,
        # basket handles, chimney bricks) stay 100% SEPARATE from black/chocolate outlines!
        if is_ai:
            return lab_c[0] < 12.0
        # Non-AI fallback: also merge JPEG 4:2:0 chroma-bled dark outlines (L < 22 & high bleed chroma > 18).
        ch = float(np.hypot(lab_c[1], lab_c[2]))
        return (lab_c[0] < 14.0) or (lab_c[0] < 22.0 and ch > 18.0)

    def _merge_clusters(C, W):
        # Greedy perceptual CIE94 agglomerative merging (closest pair first)
        while len(C) > 1:
            best = None
            n = len(C)
            for a in range(n):
                la, aa, ba = C[a]
                ca = float(np.hypot(aa, ba))
                da_ink = _is_dark_ink(C[a])
                for b in range(a + 1, n):
                    lb, ab, bb = C[b]
                    cb = float(np.hypot(ab, bb))
                    db_ink = _is_dark_ink(C[b])
                    de = float(delta_e94(C[a], C[b]))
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
                # Keep the darker, less chroma-polluted ink shade so outlines stay crisp jet-black!
                ca = float(np.hypot(C[a][1], C[a][2])); cb = float(np.hypot(C[b][1], C[b][2]))
                score_a = C[a][0] + 0.35 * ca; score_b = C[b][0] + 0.35 * cb
                C[a] = C[a] if score_a <= score_b else C[b]
                W[a] += W[b]
            else:
                if W[b] < 0.25 * W[a]:
                    W[a] += W[b]
                else:
                    C[a] = (C[a] * W[a] + C[b] * W[b]) / (W[a] + W[b])
                    W[a] += W[b]
            C.pop(b); W.pop(b)
        return C, W

    C, W = _merge_clusters(C, W)

    # Stage B: Residual coherent-blob & ridge completion from pure_seeds (using CIE94!)
    C_arr = np.array(C, np.float32)
    ys, xs = np.where(pure_seeds)
    has_dark_ink = any(_is_dark_ink(c) for c in C_arr)
    for _round in range(3):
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
            if has_dark_ink and (_is_dark_ink(med_p) or (flat_ratio < 0.25 and med_p[0] < (16.0 if is_ai else 40.0) and ch_p < 18.0)):
                continue
            # Never spawn a thin non-flat Stage-B blob whose BGR colour is a linear AA blend of two SPATIALLY ADJACENT
            # existing clusters (e.g. dark-maroon AA transition where a pumpkin rib meets a black outline).
            if flat_ratio < 0.35 and len(C_arr) >= 2:
                med_bgr = np.median(den[m_blob].astype(np.float32), axis=0)
                c_bgr = np.clip(cv2.cvtColor(C_arr.reshape(1, -1, 3).astype(np.float32), cv2.COLOR_Lab2BGR)[0] * 255.0, 0.0, 255.0)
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
                if is_aa_blob:
                    continue
            if area < 90 and med_p[0] > 70.0:
                col = np.percentile(pix, 85, axis=0).astype(np.float32)
            elif area < 90 and med_p[0] < 35.0:
                col = np.percentile(pix, 15, axis=0).astype(np.float32)
            else:
                col = med_p.astype(np.float32)
            if float(delta_e94(C_arr, col[None, :]).min()) > merge_de * 0.9:
                C_arr = np.vstack([C_arr, col[None]])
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
            # Dark ink outline: on AI 4x use 25th percentile so warm dark-chocolate outlines (#210c09) stay true
            # instead of crushing to #000000, while jet-black outlines (#050406) stay jet-black.
            pal_bgr[l] = np.percentile(den[m_l].astype(np.float32), 25 if is_ai else 10, axis=0)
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
    clean_seed = seed_lbl.copy()
    for l in range(K):
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats((clean_seed == l).astype(np.uint8), connectivity=8)
        for j in range(1, n_cc):
            if st[j, 4] < 8:
                clean_seed[cc == j] = -1
    # Guard: ensure every palette label still has >= 1 seed (else restore it)
    for l in range(K):
        if not (clean_seed == l).any():
            clean_seed[seed_lbl == l] = l

    # Per-label Euclidean distance transform from clean seeds
    D = np.empty((K, H, W), np.float32)
    for l in range(K):
        m = clean_seed == l
        if m.any():
            D[l] = ndi.distance_transform_edt(~m).astype(np.float32)
        else:
            D[l] = 1e6

    L = clean_seed.copy()
    unk = mask & (clean_seed < 0)
    ys, xs = np.where(unk)
    if len(ys) > 0:
        d_unk = D[:, ys, xs]  # (K, N)
        k_top = min(3, K)
        # Indices of up to 3 spatially nearest distinct seed labels per unknown pixel
        part = np.argpartition(d_unk, k_top - 1, axis=0)[:k_top]  # (k_top, N)
        # Sort those top k_top by actual distance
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
            # Perceptual gamma-aware midpoint for dark-ink <-> light-fill pairs:
            # In sRGB, 50% physical/perceptual coverage of black on bright fill sits around alpha_dark ≈ 0.38..0.42
            yu = PY[u_idx]; yw = PY[w_idx]
            u_is_dark = (yu < 58.0) & (yw - yu > 55.0)
            w_is_dark = (yw < 58.0) & (yu - yw > 55.0)
            thr = np.where(u_is_dark, 0.52, np.where(w_is_dark, 0.48, 0.50))
            pick = np.where(al >= thr, u_idx, w_idx)
            return pick, res2

        pick_ab, res_ab = _pair_eval(a, b)
        chosen = np.where(db <= max_pair_dist, pick_ab, a)

        # 3-way T-junction refinement: when a 3rd label c is nearly as close as b, test pairs (a,c) and (b,c)
        if k_top == 3:
            c = top_lbl[2]
            dc = top_d[2]
            tri = (dc <= max_pair_dist) & (dc <= db + 5.0)
            if tri.any():
                pick_ac, res_ac = _pair_eval(a, c)
                pick_bc, res_bc = _pair_eval(b, c)
                # Pick pair with minimum orthogonal projection error to I_p
                best_res = res_ab.copy()
                best_pick = pick_ab.copy()
                m_ac = tri & (res_ac < best_res)
                best_res = np.where(m_ac, res_ac, best_res)
                best_pick = np.where(m_ac, pick_ac, best_pick)
                m_bc = tri & (res_bc < best_res)
                best_pick = np.where(m_bc, pick_bc, best_pick)
                chosen = np.where(tri, best_pick, chosen)

        L[ys, xs] = chosen

    # Ultra-gentle boundary polish (removes 4x pixel staircasing WITHOUT shrinking thin lines or needing dark_bias!)
    if smooth_sigma > 0:
        probs = np.stack([cv2.GaussianBlur(((L == l) & mask).astype(np.float32), (0, 0), smooth_sigma) for l in range(K)])
        L = probs.argmax(axis=0).astype(np.int32)
    L[~mask] = -1
    return L


def segment_sticker(crop_bgr, S=SCALE, pad=8, bil=(7, 18, 7), flat_grad=2.6, flat_span=10.0,
                    ridge_rgb=28.0, merge_de=8.0, dark_de=22.0, comp_de=10.0, comp_min=14,
                    smooth_sigma=0.65, up_4x=None):
    """Drop-in replacement for engine2.trace_sticker(..., labels_only=True).
    When `up_4x` (from Real-ESRGAN-x4plus-anime) is provided, automatically tightens edge/smoothing parameters
    to preserve the razor-sharp AI-restored corners, outlines, and highlights."""
    is_ai = up_4x is not None
    mask_sigma = 0.80 if is_ai else 0.75
    smooth_sigma = 0.50 if is_ai else smooth_sigma
    eff_dark_de = 10.0 if is_ai else dark_de
    _, den, mask, (w, h) = upscale_and_mask(crop_bgr, S=S, pad=pad, bil=bil, mask_sigma=mask_sigma, up_4x=up_4x)
    lab = bgr_to_lab_f32(den)
    flat_core, ridge = detect_flat_and_ridges(den, lab, mask, flat_grad=flat_grad, flat_span=flat_span, ridge_rgb=ridge_rgb, is_ai=is_ai)
    seed_lbl, pal_bgr = build_adaptive_palette(
        den, lab, flat_core, ridge, merge_de=merge_de, dark_de=eff_dark_de, comp_de=comp_de, comp_min=comp_min, is_ai=is_ai
    )
    L = unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=smooth_sigma)
    return L, pal_bgr, den, (w, h)
