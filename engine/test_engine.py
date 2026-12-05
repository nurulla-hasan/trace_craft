"""Integration & contract tests for TraceCraft Vectorization Engine v4 (Smart Path A)."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from fastapi import UploadFile
from PIL import Image
import resvg_py

from .api import health, vectorize_endpoint
from .pipeline import detect_mode, load_image, vectorize_image


class TestTraceCraftEngineV4(unittest.TestCase):
    def test_health_endpoint_contract(self) -> None:
        res = health()
        self.assertEqual(res["status"], "ok")
        self.assertIn("smart-a", res["engine"])
        self.assertIn("aiUpscaler", res)

    def test_monochrome_auto_binary_and_transparent_bg(self) -> None:
        img = np.full((100, 180, 3), 255, np.uint8)
        cv2.putText(img, "TEST", (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.rectangle(img, (20, 56), (72, 90), (0, 0, 0), 3)
        cv2.circle(img, (130, 73), 16, (0, 0, 0), 3)

        self.assertEqual(detect_mode(img), "binary")

        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "mono.png")
            out_bg = os.path.join(td, "mono_bg.svg")
            out_nobg = os.path.join(td, "mono_nobg.svg")
            cv2.imwrite(inp, img)

            st_bg = vectorize_image(inp, out_bg, mode="auto", include_bg=True)
            with open(out_bg, encoding="utf-8") as f:
                svg_bg = f.read()
            ET.fromstring(svg_bg)
            self.assertEqual(st_bg["mode"], "binary")
            self.assertEqual((st_bg["width"], st_bg["height"]), (180, 100))
            self.assertIn('id="background"', svg_bg)
            self.assertIn('fill-rule="evenodd"', svg_bg)

            # Verify crisp visual reconstruction via resvg
            png = resvg_py.svg_to_bytes(svg_string=svg_bg, width=180, height=100, background="#ffffff")
            ren = cv2.cvtColor(np.array(Image.open(io.BytesIO(png)).convert("RGB")), cv2.COLOR_RGB2BGR)
            mae = float(np.abs(ren.astype(float) - img.astype(float)).mean())
            self.assertLess(mae, 6.0, f"Monochrome MAE too high: {mae:.2f}")

            # Verify include_bg=False omits background rect cleanly
            st_nobg = vectorize_image(inp, out_nobg, mode="auto", include_bg=False)
            with open(out_nobg, encoding="utf-8") as f:
                svg_nobg = f.read()
            ET.fromstring(svg_nobg)
            self.assertNotIn('id="background"', svg_nobg)
            self.assertGreater(st_nobg["paths"], 0)

    def test_colored_rgba_sticker_and_no_bg_export(self) -> None:
        # Transparent RGBA sticker (bright orange circle + black outline + green leaf)
        rgba = np.zeros((120, 120, 4), np.uint8)
        cv2.circle(rgba, (60, 64), 38, (10, 8, 20, 255), -1)
        cv2.circle(rgba, (60, 64), 33, (35, 130, 248, 255), -1)
        cv2.ellipse(rgba, (60, 24), (14, 7), -20, 0, 360, (60, 155, 75, 255), -1)

        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "sticker_alpha.png")
            out = os.path.join(td, "sticker.svg")
            cv2.imwrite(inp, rgba)

            loaded = load_image(inp)
            self.assertEqual(loaded.shape, (120, 120, 3))
            self.assertEqual(detect_mode(loaded), "color")

            stats = vectorize_image(inp, out, mode="auto", include_bg=False)
            with open(out, encoding="utf-8") as f:
                svg = f.read()
            ET.fromstring(svg)
            self.assertEqual(stats["mode"], "color")
            self.assertGreaterEqual(stats["regions"], 1)
            self.assertGreater(stats["paths"], 0)
            self.assertNotIn('id="background"', svg)
            self.assertIn("<clipPath", svg)

    def test_fastapi_vectorize_endpoint_contract(self) -> None:
        img = np.full((80, 120, 3), 255, np.uint8)
        cv2.rectangle(img, (18, 18), (54, 62), (0, 0, 0), 3)
        cv2.circle(img, (88, 40), 18, (0, 0, 0), 3)
        ok, buf = cv2.imencode(".png", img)
        self.assertTrue(ok)

        upload = UploadFile(filename="logo.png", file=io.BytesIO(buf.tobytes()))
        resp = asyncio.run(vectorize_endpoint(file=upload, mode="auto", include_bg=True))
        self.assertIn("svg", resp)
        self.assertIn("stats", resp)
        ET.fromstring(resp["svg"])
        for key in ("mode", "width", "height", "regions", "paths", "bytes", "elapsedMs"):
            self.assertIn(key, resp["stats"])
        self.assertEqual(resp["stats"]["mode"], "binary")

    def test_blank_white_image_safe_fallback(self) -> None:
        blank = np.full((64, 64, 3), 255, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "blank.png")
            out = os.path.join(td, "blank.svg")
            cv2.imwrite(inp, blank)
            st = vectorize_image(inp, out, mode="color", include_bg=True)
            with open(out, encoding="utf-8") as f:
                svg = f.read()
            ET.fromstring(svg)
            self.assertEqual(st["regions"], 0)

    def test_qa_20x_audit_detects_injected_defect(self) -> None:
        from tools.qa_20x_audit import audit_svg_pair

        img = np.full((120, 140, 3), 255, np.uint8)
        cv2.circle(img, (42, 60), 22, (40, 140, 230), -1)
        cv2.rectangle(img, (86, 40), (118, 72), (190, 75, 45), -1)

        # SVG matches circle accurately, but omits/breaks an injected 12x12 defect inside rectangle at (94..106, 48..60)
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="140" height="120" viewBox="0 0 140 120">'
            '<rect id="background" width="140" height="120" fill="#ffffff"/>'
            '<circle cx="42" cy="60" r="22" fill="#e68c28"/>'
            '<path fill="#2d4bbe" d="M86,40 h32 v32 h-32 z"/>'
            '<rect x="94" y="48" width="12" height="12" fill="#ffffff"/>'
            '</svg>'
        )
        with tempfile.TemporaryDirectory() as td:
            inp = os.path.join(td, "src.png")
            svg_p = os.path.join(td, "out.svg")
            grid_p = os.path.join(td, "grid.png")
            json_p = os.path.join(td, "report.json")
            cv2.imwrite(inp, img)
            with open(svg_p, "w", encoding="utf-8") as f:
                f.write(svg)

            rep = audit_svg_pair(inp, svg_p, out_grid=grid_p, out_json=json_p, top_k=3, zoom=10)
            self.assertTrue(os.path.isfile(grid_p))
            self.assertTrue(os.path.isfile(json_p))
            self.assertGreaterEqual(len(rep["hotspots"]), 1)
            top = rep["hotspots"][0]
            # Top hotspot window must overlap injected defect around x=100, y=54
            self.assertLessEqual(top["x0"], 104)
            self.assertGreaterEqual(top["x1"], 96)
            self.assertLessEqual(top["y0"], 58)
            self.assertGreaterEqual(top["y1"], 50)

    def test_onnx_restorer_tiled_inference_and_white_tile_skip(self) -> None:
        import struct
        from .restorer_onnx import onnx_upscale_sheet
        from .segment import ai_upscale_sheet

        # Check health contract includes aiUpscalerBackend
        h = health()
        self.assertIn("aiUpscalerBackend", h)
        self.assertIn(h["aiUpscalerBackend"], ("onnx", "none"))

        def _vi(n: int) -> bytes:
            out = bytearray()
            while True:
                b = n & 0x7F
                n >>= 7
                out.append(b | 0x80 if n else b)
                if not n:
                    return bytes(out)

        def _fb(fid: int, data: bytes) -> bytes:
            return _vi((fid << 3) | 2) + _vi(len(data)) + data

        def _fs(fid: int, s: str) -> bytes:
            return _fb(fid, s.encode("utf-8"))

        def _fi(fid: int, v: int) -> bytes:
            return _vi((fid << 3) | 0) + _vi(v)

        def _vinfo(name: str, elem_type: int, dims: list) -> bytes:
            shape = b"".join(
                _fb(1, _fi(1, d) if isinstance(d, int) else _fs(2, d)) for d in dims
            )
            return _fs(1, name) + _fb(2, _fb(1, _fi(1, elem_type) + _fb(2, shape)))

        scales_raw = struct.pack("<4f", 1.0, 1.0, 4.0, 4.0)
        scales_init = _fi(1, 4) + _fi(2, 1) + _fs(8, "scales") + _fb(9, scales_raw)
        node = (
            _fs(1, "input") + _fs(1, "") + _fs(1, "scales")
            + _fs(2, "output") + _fs(4, "Resize")
            + _fb(5, _fs(1, "mode") + _fs(4, "nearest") + _fi(20, 3))
        )
        graph = (
            _fb(1, node) + _fs(2, "resize4x") + _fb(5, scales_init)
            + _fb(11, _vinfo("input", 1, ["b", 3, "h", "w"]))
            + _fb(12, _vinfo("output", 1, ["b", 3, "h4", "w4"]))
        )
        onnx_bytes = _fi(1, 8) + _fb(7, graph) + _fb(8, _fs(1, "") + _fi(2, 17))

        img = np.full((140, 140, 3), 255, np.uint8)
        cv2.rectangle(img, (8, 8), (58, 58), (35, 130, 240), -1)
        cv2.circle(img, (32, 95), 20, (40, 165, 85), -1)

        with tempfile.TemporaryDirectory() as td:
            onnx_p = os.path.join(td, "resize4x.onnx")
            with open(onnx_p, "wb") as f:
                f.write(onnx_bytes)

            stats: dict = {}
            up = onnx_upscale_sheet(
                img, model_path=onnx_p, scale=4, tile=64, overlap=8, white_skip=True, stats_out=stats
            )
            self.assertIsNotNone(up)
            assert up is not None
            self.assertEqual(up.shape, (560, 560, 3))
            self.assertEqual(up.dtype, np.uint8)
            self.assertEqual(stats["tiles_total"], 9)
            self.assertGreaterEqual(stats["tiles_skipped_white"], 1)
            self.assertGreaterEqual(stats["tiles_inferred"], 1)

            expected = np.repeat(np.repeat(img, 4, axis=0), 4, axis=1)
            self.assertTrue(np.array_equal(up, expected), "Tiled ONNX upscale had seam/pixel mismatch!")

            up2 = ai_upscale_sheet(img, model=onnx_p, scale=4)
            self.assertIsNotNone(up2)
            assert up2 is not None
            self.assertTrue(np.array_equal(up2, expected))

    def test_rust_native_core_parity_with_python(self) -> None:
        import tracecraft_core as tc
        from scipy.ndimage import distance_transform_edt as scipy_edt
        from . import _jit_kernels as JK
        from . import bezier_fit as BF
        from . import planar as PL
        from . import segment as SEG

        h = health()
        self.assertTrue(h.get("nativeRustCore"), f"Expected nativeRustCore=True, got {h}")
        self.assertTrue(JK.HAS_RUST)

        rng = np.random.default_rng(123)

        # 1. 2D EDT & EDT with indices exact parity
        mask = (rng.random((64, 80)) > 0.25).astype(np.uint8)
        mask[10:20, 15:25] = 0
        d_py, (iy_py, ix_py) = scipy_edt(mask, return_indices=True)
        d_rs = tc.edt_2d(mask)
        d_rs2, iy_rs, ix_rs = tc.edt_2d_with_indices(mask)
        self.assertLess(float(np.max(np.abs(d_rs - d_py))), 1e-12)
        self.assertLess(float(np.max(np.abs(d_rs2 - d_py))), 1e-12)
        dist_from_idx = np.hypot(np.arange(64)[:, None] - iy_rs, np.arange(80)[None, :] - ix_rs)
        self.assertLess(float(np.max(np.abs(dist_from_idx - d_py))), 1e-12)
        self.assertTrue(np.all(mask[iy_rs, ix_rs] == 0))

        # 2. detect_aa_and_ridges_rs parity
        den = np.full((64, 64, 3), 255, np.uint8)
        cv2.circle(den, (32, 32), 20, (30, 120, 220), -1, cv2.LINE_AA)
        cv2.line(den, (16, 32), (48, 32), (20, 20, 20), 2, cv2.LINE_AA)
        m_fg = np.abs(den.astype(int) - 255).max(axis=2) > 8
        lab = SEG.bgr_to_lab_f32(den)
        fc_rs, rg_rs = SEG.detect_flat_and_ridges(den, lab, m_fg, is_ai=True)
        old_tc_seg = SEG._TC
        try:
            SEG._TC = None
            fc_py, rg_py = SEG.detect_flat_and_ridges(den, lab, m_fg, is_ai=True)
        finally:
            SEG._TC = old_tc_seg
        self.assertTrue(np.array_equal(fc_rs, fc_py))
        self.assertTrue(np.array_equal(rg_rs, rg_py))

        # 3. clean_labels_rs parity
        l_map = rng.choice([-1, 0, 1, 2], size=(48, 56), p=[0.2, 0.3, 0.3, 0.2]).astype(np.int32)
        l_map[10:25, 10:25] = 0
        l_map[25:40, 25:42] = 1
        cl_rs = PL.clean_labels(l_map, min_area=12)
        old_tc_pl = PL._TC
        try:
            PL._TC = None
            cl_py = PL.clean_labels(l_map, min_area=12)
        finally:
            PL._TC = old_tc_pl
        self.assertTrue(np.array_equal(cl_rs, cl_py))

        # 4. clean_seed_specks_rs parity
        seed_lbl = np.full((40, 48), -1, np.int32)
        seed_lbl[5:15, 5:15] = 0
        seed_lbl[20:30, 20:30] = 1
        seed_lbl[2, 2:4] = 0
        seed_lbl[3, 40:42] = 2
        cs_rs = tc.clean_seed_specks_rs(seed_lbl, 3, 8)
        cs_py = seed_lbl.copy()
        for lbl_i in range(3):
            n_cc, cc, st, _ = cv2.connectedComponentsWithStats((cs_py == lbl_i).astype(np.uint8), connectivity=8)
            lut = st[:, 4] < 8
            lut[0] = False
            if lut.any():
                cs_py[lut[cc]] = -1
        for lbl_i in range(3):
            if not (cs_py == lbl_i).any():
                cs_py[seed_lbl == lbl_i] = lbl_i
        self.assertTrue(np.array_equal(cs_rs, cs_py))

        # 5. min_delta_e94_rs parity
        pts_lab = (rng.random((200, 3)) * np.array([100.0, 80.0, 80.0]) - np.array([0.0, 40.0, 40.0])).astype(np.float32)
        cen_lab = (rng.random((7, 3)) * np.array([100.0, 80.0, 80.0]) - np.array([0.0, 40.0, 40.0])).astype(np.float32)
        de_rs = tc.min_delta_e94_rs(pts_lab, cen_lab)
        de_py = SEG.delta_e94(pts_lab[:, None, :], cen_lab[None, :, :]).min(axis=1)
        self.assertLess(float(np.max(np.abs(de_rs - de_py))), 1e-5)

        # 6. extract_chains_rs parity
        ch_rs = PL.extract_chains(cl_rs)
        old_tc_pl = PL._TC
        try:
            PL._TC = None
            ch_py = PL.extract_chains(cl_rs)
        finally:
            PL._TC = old_tc_pl
        self.assertEqual(len(ch_rs), len(ch_py))
        for cr, cp in zip(ch_rs, ch_py):
            self.assertEqual(cr["left"], cp["left"])
            self.assertEqual(cr["right"], cp["right"])
            self.assertEqual(cr["closed"], cp["closed"])
            self.assertTrue(np.array_equal(cr["pts"], cp["pts"]))

        # 7. taubin_rs parity (open & closed, with & without max_dev)
        poly = np.column_stack([np.linspace(0, 50, 25), np.sin(np.linspace(0, 3.14, 25)) * 10.0])
        for closed_flag in (False, True):
            for max_d in (None, 0.35):
                t_rs = BF.taubin(poly, 4, closed_flag, max_dev=max_d)
                old_tc_bf = BF._TC
                try:
                    BF._TC = None
                    t_py = BF.taubin(poly, 4, closed_flag, max_dev=max_d)
                finally:
                    BF._TC = old_tc_bf
                self.assertLess(float(np.max(np.abs(t_rs - t_py))), 1e-12)

        # 8. fit_mdl_dp_rs parity
        th = np.linspace(0, np.pi, 32)
        q_pts = np.column_stack([np.cos(th) * 40.0, np.sin(th) * 40.0]).astype(np.float64)
        tan_pts = np.column_stack([-np.sin(th), np.cos(th)]).astype(np.float64)
        nodes = np.array([0, 8, 16, 24, 31], dtype=np.int32)
        dp_rs, pa_rs, pk_rs, pc_rs = JK.jit_fit_mdl_dp(q_pts, tan_pts, nodes, 0.95, 4.0, True, 0.08, 0.12)
        dp_py, pa_py, pk_py, pc_py = JK._numba_fit_mdl_dp(q_pts, tan_pts, nodes, 0.95, 4.0, True, 0.08, 0.12)
        self.assertLess(float(np.max(np.abs(dp_rs - dp_py))), 1e-9)
        self.assertTrue(np.array_equal(pa_rs, pa_py))
        self.assertTrue(np.array_equal(pk_rs, pk_py))
        self.assertLess(float(np.max(np.abs(pc_rs - pc_py))), 1e-9)

        # 9. compute_pastel_alpha_rs & compute_soft_alpha_rs parity
        from . import curve_solver as CS
        den_s = np.clip(den.astype(np.int32) + rng.integers(-8, 9, size=den.shape), 0, 255).astype(np.uint8)
        raw_s = (den_s.astype(np.float32) * 0.98 + rng.uniform(-2.0, 2.0, size=den.shape)).astype(np.float32)
        fg0_s = (m_fg).astype(np.uint8)
        core_s = cv2.erode(fg0_s, np.ones((3, 3), np.uint8)) > 0
        _, (iy_s, ix_s) = scipy_edt(~core_s, return_indices=True)
        iy_s = iy_s.astype(np.int32)
        ix_s = ix_s.astype(np.int32)

        pa_rs2 = tc.compute_pastel_alpha_rs(den_s, raw_s, iy_s, ix_s, 400.0)
        cref_p = den_s[iy_s, ix_s].astype(np.float32)
        u_p = 255.0 - cref_p
        uu_p = (u_p * u_p).sum(2)
        pa_py2 = np.clip(((255.0 - raw_s) * u_p).sum(2) / (uu_p + 1e-6), 0.0, 1.0)
        pa_py2[uu_p < 400.0] = 0.0
        self.assertLess(float(np.max(np.abs(pa_rs2 - pa_py2))), 1e-5)

        for med_val in (40.0, 100.0):
            sa_rs, uu_rs = tc.compute_soft_alpha_rs(den_s, raw_s, core_s.astype(np.uint8), fg0_s, iy_s, ix_s, med_val)
            uu_py = uu_p >= 900.0
            a_py = np.clip(((255.0 - den_s.astype(np.float32)) * u_p).sum(2) / (uu_p + 1e-6), 0.0, 1.0)
            a_py[~uu_py] = 1.0
            a_py[core_s] = 1.0
            a_py[fg0_s == 0] = 0.0
            ar_py = np.clip(((255.0 - raw_s) * u_p).sum(2) / (uu_p + 1e-6), 0.0, 1.0)
            ar_py[~uu_py] = 1.0
            dis = np.abs(a_py - ar_py) > 0.42
            a_py = np.where(dis, 0.40 * a_py + 0.60 * ar_py, a_py)
            y_d = 0.114 * den_s[:, :, 0].astype(np.float32) + 0.587 * den_s[:, :, 1].astype(np.float32) + 0.299 * den_s[:, :, 2].astype(np.float32)
            y_c = 0.114 * cref_p[:, :, 0] + 0.587 * cref_p[:, :, 1] + 0.299 * cref_p[:, :, 2]
            y_r = 0.114 * raw_s[:, :, 0] + 0.587 * raw_s[:, :, 1] + 0.299 * raw_s[:, :, 2]
            mid_r = np.sort(raw_s, axis=2)[:, :, 1]
            cleft_b = ((255.0 - y_c) > 75.0) & (mid_r >= 238.0) & (y_r >= 208.0) & (~core_s)
            if cleft_b.any():
                lum_a = np.clip((255.0 - 0.4 * y_d - 0.6 * y_r) / (255.0 - y_c + 1e-6), 0.0, 1.0)
                a_py = np.where(cleft_b, np.minimum(a_py, lum_a), a_py)
            if med_val < 65.0:
                pr_m = (fg0_s > 0) & (ar_py >= 0.54)
                a_py = np.where(pr_m, np.maximum(a_py, ar_py), a_py)
            self.assertTrue(np.array_equal(uu_rs != 0, uu_py))
            self.assertLess(float(np.max(np.abs(sa_rs - a_py))), 1e-5)

        # 10. coalesce_smooth_segs_rs parity
        segs_in = [
            np.array([[0.0, 0.0], [10.0, 0.2], [20.0, 0.4], [30.0, 0.0]], dtype=np.float64),
            np.array([[30.0, 0.0], [40.0, -0.4], [50.0, -0.2], [60.0, 0.0]], dtype=np.float64),
            np.array([[60.0, 0.0], [70.0, 8.0], [80.0, 18.0], [85.0, 30.0]], dtype=np.float64),
            np.array([[85.0, 30.0], [90.0, 42.0], [92.0, 56.0], [90.0, 70.0]], dtype=np.float64),
        ]
        coal_rs = CS.coalesce_smooth_segs(segs_in, S=4.0, err=0.95, line_tol=0.16, arc_tol=0.20)
        old_tc_cs = CS._TC
        try:
            CS._TC = None
            coal_py = CS.coalesce_smooth_segs(segs_in, S=4.0, err=0.95, line_tol=0.16, arc_tol=0.20)
        finally:
            CS._TC = old_tc_cs
        self.assertEqual(len(coal_rs), len(coal_py))
        for sr, sp in zip(coal_rs, coal_py):
            self.assertLess(float(np.max(np.abs(sr - sp))), 1e-9)

        # 11. unmix_edges_rs parity
        seed_u = np.full((32, 32), -1, np.int32)
        seed_u[4:16, 4:14] = 0
        seed_u[4:16, 18:28] = 1
        mask_u = np.zeros((32, 32), bool)
        mask_u[4:16, 4:28] = True
        den_u = np.full((32, 32, 3), 255, np.uint8)
        den_u[:, :16] = (20, 40, 200)
        den_u[:, 16:] = (200, 120, 20)
        den_u[:, 14:18] = (110, 80, 110)
        pal_u = np.array([[20, 40, 200], [200, 120, 20]], dtype=np.float32)
        unmix_rs = SEG.unmix_edges(den_u, mask_u, seed_u, pal_u, smooth_sigma=0.65)
        old_tc_seg = SEG._TC
        try:
            SEG._TC = None
            unmix_py = SEG.unmix_edges(den_u, mask_u, seed_u, pal_u, smooth_sigma=0.65)
        finally:
            SEG._TC = old_tc_seg
        self.assertTrue(np.array_equal(unmix_rs, unmix_py))

        # 12. smooth_parallel_ribbon_rs parity (elongated thin ribbon: 120<=area<=12000, isoperim>=34)
        l_rib = np.full((40, 160), -1, np.int32)
        l_rib[14:22, 10:150] = 0  # area=1120, perim~296, area/perim~3.78 <= 2.8*4, p^2/a~78 >= 34
        ch_base = PL.extract_chains(l_rib)
        ch_rs_in = [dict(c, pts=c["pts"].copy()) for c in ch_base]
        ch_py_in = [dict(c, pts=c["pts"].copy()) for c in ch_base]
        PL.smooth_parallel_ribbon_chains(ch_rs_in, l_rib, S=4.0, max_shift=0.24)
        old_tc_pl = PL._TC
        try:
            PL._TC = None
            PL.smooth_parallel_ribbon_chains(ch_py_in, l_rib, S=4.0, max_shift=0.24)
        finally:
            PL._TC = old_tc_pl
        for cr, cp in zip(ch_rs_in, ch_py_in):
            self.assertLess(float(np.max(np.abs(cr["pts"] - cp["pts"]))), 1e-9)

        # 13. scan_straight_runs_rs parity
        pw = np.vstack([
            np.column_stack([np.linspace(0, 30, 16), np.zeros(16)]),
            np.column_stack([np.linspace(32, 48, 9), np.linspace(2, 26, 9)]),
        ]).astype(np.float64)
        sr_rs = JK.jit_scan_straight_runs(pw, 0.35, 3.0)
        sr_py = JK._numba_scan_straight_runs(pw, 0.35, 3.0)
        for a, b in zip(sr_rs, sr_py):
            self.assertTrue(np.allclose(a, b, atol=1e-12))

        # 14. g2_residuals_rs parity
        x_g2 = np.array([0.1, -0.1, 0.05, -0.05, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0], dtype=np.float64)
        g2_rs = JK.jit_g2_residuals(
            x_g2, 3,
            np.array([0.0, 0.0]), np.array([60.0, 0.0]),
            np.array([1.0, 0.0]), np.array([1.0, 0.0]),
            np.array([[20.0, 0.0], [40.0, 0.0]]),
            np.array([0.0, 0.0]),
            np.array([[0.0, 1.0], [0.0, 1.0]]),
            np.column_stack([np.linspace(0, 60, 12), np.zeros(12)]),
            np.tile(np.array([0.0, 0.33, 0.66, 1.0]), 3),
            np.array([0, 4, 8, 12], dtype=np.int32),
            4.0, 0.32, 0.06,
        )
        g2_py = JK._numba_g2_residuals(
            x_g2, 3,
            np.array([0.0, 0.0]), np.array([60.0, 0.0]),
            np.array([1.0, 0.0]), np.array([1.0, 0.0]),
            np.array([[20.0, 0.0], [40.0, 0.0]]),
            np.array([0.0, 0.0]),
            np.array([[0.0, 1.0], [0.0, 1.0]]),
            np.column_stack([np.linspace(0, 60, 12), np.zeros(12)]),
            np.tile(np.array([0.0, 0.33, 0.66, 1.0]), 3),
            np.array([0, 4, 8, 12], dtype=np.int32),
            4.0, 0.32, 0.06,
        )
        self.assertLess(float(np.max(np.abs(g2_rs - g2_py))), 1e-12)

        # 15. arc_turning_angles_rs parity
        ps_a = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 24, endpoint=False)) * 12.0,
                                np.sin(np.linspace(0, 2 * np.pi, 24, endpoint=False)) * 12.0]).astype(np.float64)
        seg_l = np.hypot(*np.diff(np.vstack([ps_a, ps_a[:1]]), axis=0).T)
        cum_a = np.concatenate([[0.0], np.cumsum(seg_l)])
        per_a = float(cum_a[-1])
        af_rs, am_rs = JK.jit_arc_turning_angles(ps_a, cum_a, seg_l, per_a, 1.3, 2.8)
        af_py, am_py = JK._numba_arc_turning_angles(ps_a, cum_a, seg_l, per_a, 1.3, 2.8)
        self.assertLess(float(np.max(np.abs(af_rs - af_py))), 1e-11)
        self.assertLess(float(np.max(np.abs(am_rs - am_py))), 1e-11)

        # 16. kmeans_lab_rs determinism & cluster recovery
        samp_km = np.vstack([
            rng.normal([20.0, 0.0, 0.0], 1.0, (40, 3)),
            rng.normal([75.0, 40.0, -30.0], 1.0, (40, 3)),
            rng.normal([85.0, -35.0, 45.0], 1.0, (40, 3)),
        ]).astype(np.float32)
        km_l1, km_c1 = tc.kmeans_lab_rs(samp_km, 3, 40, 3, 0.2, 42)
        km_l2, km_c2 = tc.kmeans_lab_rs(samp_km, 3, 40, 3, 0.2, 42)
        self.assertTrue(np.array_equal(km_l1, km_l2))
        self.assertTrue(np.array_equal(km_c1, km_c2))
        self.assertEqual(km_c1.shape, (3, 3))
        sse_km = float(np.sum((samp_km - km_c1[km_l1]) ** 2))
        self.assertLess(sse_km, 600.0)

        # 17. bgr_luma_u8_rs & raw_diff_and_luma_rs parity
        lum_rs = tc.bgr_luma_u8_rs(den_s)
        lum_py = (0.114 * den_s[:, :, 0].astype(np.float32)
                  + 0.587 * den_s[:, :, 1].astype(np.float32)
                  + 0.299 * den_s[:, :, 2].astype(np.float32))
        self.assertLess(float(np.max(np.abs(lum_rs - lum_py))), 1e-4)

        rd_rs, yr_rs = tc.raw_diff_and_luma_rs(raw_s)
        rd_py = np.abs(raw_s - 255.0).max(axis=2)
        yr_py = 0.114 * raw_s[:, :, 0] + 0.587 * raw_s[:, :, 1] + 0.299 * raw_s[:, :, 2]
        self.assertLess(float(np.max(np.abs(rd_rs - rd_py))), 1e-4)
        self.assertLess(float(np.max(np.abs(yr_rs - yr_py))), 1e-4)

    def test_rust_ffi_rejects_malformed_inputs_without_panic(self) -> None:
        import tracecraft_core as tc

        # 4-channel image instead of 3-channel
        bgra = np.zeros((8, 8, 4), np.uint8)
        m = np.zeros((8, 8), np.uint8)
        with self.assertRaises(ValueError):
            tc.bgr_luma_u8_rs(bgra)
        with self.assertRaises(ValueError):
            tc.detect_aa_and_ridges_rs(bgra, m, m, True, 28.0)

        # Out-of-bounds / negative iy/ix indices (would panic or wrap in unsafe indexing)
        bgr = np.zeros((8, 8, 3), np.uint8)
        raw = np.zeros((8, 8, 3), np.float32)
        bad_iy = np.full((8, 8), -1, np.int32)
        good_ix = np.zeros((8, 8), np.int32)
        with self.assertRaises(ValueError):
            tc.compute_pastel_alpha_rs(bgr, raw, bad_iy, good_ix, 400.0)
        with self.assertRaises(ValueError):
            tc.compute_soft_alpha_rs(bgr, raw, m, m, bad_iy, good_ix, 50.0)

        # Empty nodes / negative max_shift / k=0 on non-empty k-means / invalid m in g2
        with self.assertRaises(ValueError):
            tc.fit_mdl_dp_rs(np.zeros((5, 2)), np.zeros((5, 2)), np.array([2], np.int32), 0.9, 4.0, True, 0.1, 0.1)
        with self.assertRaises(ValueError):
            tc.kmeans_lab_rs(np.zeros((10, 3), np.float32), 0, 10, 1, 0.1, 42)
        with self.assertRaises(ValueError):
            tc.smooth_parallel_ribbon_rs([np.zeros((4, 2))], [0], [-1], [True], np.zeros((4, 4), np.int32), 4.0, -0.1)
        with self.assertRaises(ValueError):
            tc.coalesce_smooth_segs_rs(np.zeros((2, 4, 2)), 0.0, 0.9, 0.1, 0.1)

    def test_16bit_png_and_degenerate_images(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 16-bit 3-ch & 4-ch RGBA PNGs through load_image + vectorize_image
            img16_3 = np.full((32, 32, 3), 65535, np.uint16)
            img16_3[8:24, 8:24] = (8000, 16000, 50000)
            p16_3 = os.path.join(td, "u16_rgb.png")
            cv2.imwrite(p16_3, img16_3)
            loaded3 = load_image(p16_3)
            self.assertEqual(loaded3.dtype, np.uint8)
            st16 = vectorize_image(p16_3, os.path.join(td, "u16_rgb.svg"), mode="color")
            self.assertGreater(st16["paths"], 0)

            img16_4 = np.zeros((32, 32, 4), np.uint16)
            img16_4[:, :, 3] = 32768  # 50% alpha
            p16_4 = os.path.join(td, "u16_rgba.png")
            cv2.imwrite(p16_4, img16_4)
            loaded4 = load_image(p16_4)
            self.assertEqual(loaded4.dtype, np.uint8)
            self.assertLess(int(loaded4[16, 16].mean()), 180)

            # Degenerate 1x1 & blank-white in binary mode with workers=4 (previously IndexError on empty loops)
            for name, arr, mode in (
                ("tiny1x1.png", np.full((1, 1, 3), 255, np.uint8), "auto"),
                ("black16.png", np.zeros((16, 16, 3), np.uint8), "binary"),
                ("white32.png", np.full((32, 32, 3), 255, np.uint8), "binary"),
            ):
                p_deg = os.path.join(td, name)
                o_deg = os.path.join(td, name + ".svg")
                cv2.imwrite(p_deg, arr)
                st_d = vectorize_image(p_deg, o_deg, mode=mode)
                self.assertTrue(os.path.isfile(o_deg))
                with open(o_deg, encoding="utf-8") as f:
                    ET.fromstring(f.read())
                self.assertIn("paths", st_d)

            from . import monochrome as MONO
            svg_empty, st_empty = MONO.vectorize_monochrome(np.full((32, 32, 3), 255, np.uint8), workers=4)
            ET.fromstring(svg_empty)
            self.assertEqual(st_empty["loops"], 0)

    def test_api_security_hardening_and_onnx_fallback(self) -> None:
        from fastapi import HTTPException
        from .restorer_onnx import onnx_upscale_sheet

        # Corrupt .onnx weights must fall back cleanly to None (not crash)
        with tempfile.TemporaryDirectory() as td:
            bad_onnx = os.path.join(td, "corrupt.onnx")
            with open(bad_onnx, "wb") as f:
                f.write(b"not-an-onnx-protobuf")
            img = np.full((16, 16, 3), 128, np.uint8)
            self.assertIsNone(onnx_upscale_sheet(img, model_path=bad_onnx, scale=4))
            self.assertIsNone(onnx_upscale_sheet(img, model_path=bad_onnx, tile=0))

        # Oversized upload rejected with HTTP 413 cleanly
        async def _call_big() -> None:
            from . import api as API
            old_cap = API._MAX_UPLOAD_BYTES
            try:
                API._MAX_UPLOAD_BYTES = 32
                up = UploadFile(filename="../../evil.exe", file=io.BytesIO(b"X" * 64))
                await vectorize_endpoint(file=up, mode="auto", include_bg=True)
            finally:
                API._MAX_UPLOAD_BYTES = old_cap

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(_call_big())
        self.assertEqual(ctx.exception.status_code, 413)

    def test_phase6_jpeg420_dark_seam_and_minor_shade_merge(self) -> None:
        from . import planar as PL
        from . import segment as SEG

        # Build a 40x40 1x crop + 160x160 4x image replicating:
        # - Black outline #050505 bgr=(5,5,5)
        # - Cream Mummy bandage fill #f9eac3 bgr=(195,234,249)
        # - Thin (3 4x-px) JPEG-4:2:0 blue-depleted olive seam #5a4722 bgr=(34,71,90) inside cream
        # - Low-chroma dark-maroon patch #28141e bgr=(30,20,40) adjacent to black outline
        # - Thick (28x28 4x-px) rich dark-chocolate fill #763a22 bgr=(34,58,118) that MUST stay separate
        up_4x = np.full((160, 160, 3), 255, np.uint8)
        up_4x[16:144, 16:144] = (5, 5, 5)
        up_4x[24:136, 24:136] = (195, 234, 249)
        # Interior thin 4:2:0 olive seam inside cream bandage + touching black border
        up_4x[52:55, 24:104] = (34, 71, 90)
        # Low-chroma dark-maroon patch (#352629) touching black border (L~16.5, ch~6.8)
        up_4x[24:50, 24:54] = (41, 38, 53)
        # Thick rich dark chocolate square (#763a22, L~31.7, ch~32) separated by cream
        up_4x[90:124, 90:124] = (34, 58, 118)

        crop_1x = cv2.resize(up_4x, (40, 40), interpolation=cv2.INTER_AREA)
        L, pal, den, _ = SEG.segment_sticker(crop_1x, up_4x=up_4x)
        _, _, regs = PL.planar_group(
            L,
            pal[:, ::-1],
            S=SEG.SCALE,
            err=0.95,
            smooth=24,
            den=den,
            return_regions=True,
            snap_tol=16.0,
            merge_tol=14.5,
            simplify=50e3,
            max_dc=70.0,
            prim_tol=0.32,
            halo_clean=True,
            raw_crop=crop_1x,
            pad=8,
        )

        rgbs = [
            np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], dtype=np.float32)
            for h, area in regs
            if area >= 16
        ]
        # 1. Thin JPEG-4:2:0 olive seam #5a4722 (rgb 90, 71, 34) MUST NOT survive as its own color
        olive_rgb = np.array([90.0, 71.0, 34.0], dtype=np.float32)
        self.assertTrue(
            all(float(np.linalg.norm(c - olive_rgb)) >= 30.0 for c in rgbs),
            f"Expected thin olive 4:2:0 seam merged away, got region colors: {regs}",
        )
        # 2. Black #050505 and low-chroma dark maroon #28141e MUST unify into ONE dark ink (Y < 35)
        dark_inks = [c for c in rgbs if (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) < 35.0]
        self.assertEqual(
            len(dark_inks),
            1,
            f"Expected exactly 1 unified dark ink, got {len(dark_inks)}: {regs}",
        )
        # 3. Rich dark chocolate fill #763a22 (rgb 118, 58, 34) MUST stay intact and separate
        choc_rgb = np.array([118.0, 58.0, 34.0], dtype=np.float32)
        self.assertTrue(
            any(float(np.linalg.norm(c - choc_rgb)) < 20.0 for c in rgbs),
            f"Expected rich dark chocolate fill #763a22 preserved separately, got: {regs}",
        )

    def test_phase6_consolidate_colors_lab_hue_and_seam_guard(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path stroke="SEAM:#000000:#352629" fill="none" d="M0 0L10 0"/>'
            '<path stroke="SEAM:#d7eef7:#c0e2f2" fill="none" d="M20 0L30 0"/>'
            '<path fill="#ff7d11" d="M0 0"/>'
            '<path fill="#eb7c20" d="M1 0"/>'
            '<path fill="#fdce17" d="M2 0"/>'
            '<path fill="#fec32f" d="M3 0"/>'
            '<path fill="#000000" d="M4 0"/>'
            '<path fill="#28141e" d="M5 0"/>'
            '<path fill="#352629" d="M6 0"/>'
            '<path fill="#351313" d="M6 1"/>'
            '<path fill="#ed8440" d="M6 2"/>'
            '<path fill="#fa872b" d="M6 3"/>'
            '<path fill="#e79659" d="M6 4"/>'
            '<path fill="#763a22" d="M7 0"/>'
            '<path fill="#d7eef7" d="M8 0"/>'
            '<path fill="#c0e2f2" d="M9 0"/>'
            '<path fill="#cbe8f6" d="M10 0"/>'
            '<path fill="#cbf3e0" d="M11 0"/>'
            '</svg>'
        )
        regions = [
            ("#000000", 44000),
            ("#ff7d11", 40000),
            ("#ed8440", 20000),
            ("#28141e", 16000),
            ("#fa872b", 15000),
            ("#d7eef7", 12000),
            ("#e79659", 12000),
            ("#fdce17", 8000),
            ("#eb7c20", 5000),
            ("#cbe8f6", 5000),
            ("#cbf3e0", 5000),
            ("#c0e2f2", 4000),
            ("#352629", 3700),
            ("#763a22", 3000),
            ("#fec32f", 2000),
            ("#351313", 900),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertIn(cmap["#eb7c20"], ("#ff7d11", "#fa872b"))
        self.assertEqual(cmap["#fec32f"], "#fdce17")
        self.assertEqual(cmap["#28141e"], "#000000")
        self.assertEqual(cmap["#352629"], "#000000")
        self.assertEqual(cmap["#351313"], "#000000")
        self.assertEqual(cmap["#fa872b"], "#fa872b")
        self.assertEqual(cmap["#e79659"], "#e79659")
        self.assertEqual(cmap["#763a22"], "#763a22")
        self.assertEqual(cmap["#c0e2f2"], "#c0e2f2")
        self.assertNotEqual(cmap["#cbe8f6"], cmap["#cbf3e0"])

    def test_phase6_rounded_rect_locks_straight_walls_without_flattening_circles(self) -> None:
        from . import planar as PL

        # 1. Rounded rectangle at 4x scale (180x136 box, corner radius r=24 4x-px = 6 1x-px; walls are 88 & 132 4x-px)
        # Note: corners are smooth G1 rounded arcs (turning < 54 deg), so fit_loop sees 0 hard corners!
        S = 4
        L_rect = np.full((176, 240), -1, np.int32)
        yy, xx = np.mgrid[0:176, 0:240]
        qx = np.abs(xx - 120.0) - (90.0 - 24.0)
        qy = np.abs(yy - 88.0) - (68.0 - 24.0)
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - 24.0
        L_rect[sdf <= 0.0] = 0

        chains = PL.extract_chains(L_rect)
        PL.subpixel_refine_chains(chains)
        segs = PL.fit_loop(
            chains[0]["pts"],
            err=0.95,
            smooth=24,
            max_dev=1.4,
            fair=True,
            S=S,
            mdl_solver=True,
            line_tol=0.10,
            arc_tol=0.14,
        )
        self.assertGreaterEqual(len(segs), 8)
        # Loop closure
        self.assertLess(float(np.hypot(*(segs[0][0] - segs[-1][3]))), 1e-4)

        # Must have 4 long straight H/V walls (>= 18 1x-px = 72 4x-px) with < 0.05 4x-px sag and exact axis alignment
        straight_hv = []
        for s in segs:
            ch = s[3] - s[0]
            L = float(np.hypot(*ch))
            if L < 18.0 * S:
                continue
            nn = np.array([-ch[1], ch[0]]) / L
            dev = max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn)))
            if dev < 0.05 and (abs(ch[0]) < 1e-6 or abs(ch[1]) < 1e-6):
                straight_hv.append((L, dev))
        self.assertGreaterEqual(
            len(straight_hv),
            4,
            f"Expected 4 crisp straight H/V walls on rounded rect, got {len(straight_hv)}: "
            + str([(round(float(np.hypot(*(s[3] - s[0]))), 1), round(float(s[3][0] - s[0][0]), 2), round(float(s[3][1] - s[0][1]), 2)) for s in segs]),
        )

        # Check G1 join smoothness between consecutive segments
        for k in range(len(segs)):
            c1, c2 = segs[k], segs[(k + 1) % len(segs)]
            v1 = c1[3] - c1[2]
            v2 = c2[1] - c2[0]
            n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
            if n1 > 1e-4 and n2 > 1e-4:
                dot = float((v1 / n1) @ (v2 / n2))
                self.assertGreater(dot, 0.985, f"Expected G1 smooth join at rounded rect corner, got dot={dot:.4f}")

        # 2. Open U-shaped chain with straight interior horizontal wall & fixed junction endpoints
        pts_u = chains[0]["pts"][:-1]
        # Take a sub-arc spanning top-left corner + top wall + top-right corner
        min_y_idx = int(np.argmin(pts_u[:, 1]))
        half = len(pts_u) // 3
        rolled = np.roll(pts_u, -((min_y_idx - half // 2) % len(pts_u)), axis=0)[:half]
        segs_open = PL.fit_chain(
            rolled, err=0.95, smooth=24, max_dev=1.4, S=S, fair=True, mdl_solver=True, line_tol=0.10, arc_tol=0.14
        )
        self.assertLess(float(np.hypot(*(segs_open[0][0] - rolled[0]))), 1e-6)
        self.assertLess(float(np.hypot(*(segs_open[-1][3] - rolled[-1]))), 1e-6)

        # 3. Circle protection: radius R = 25 1x-px (100 4x-px) MUST NOT emit long straight segments
        L_circ = np.full((260, 260), -1, np.int32)
        cy, cx = np.mgrid[0:260, 0:260]
        L_circ[(cx - 130.0) ** 2 + (cy - 130.0) ** 2 <= 100.0 ** 2] = 0
        c_chains = PL.extract_chains(L_circ)
        PL.subpixel_refine_chains(c_chains)
        c_segs = PL.fit_loop(
            c_chains[0]["pts"], err=0.95, smooth=24, max_dev=1.4, fair=True, S=S, mdl_solver=True, line_tol=0.10, arc_tol=0.14
        )
        long_lines = []
        for s in c_segs:
            ch = s[3] - s[0]
            L = float(np.hypot(*ch))
            if L >= 5.0 * S:
                nn = np.array([-ch[1], ch[0]]) / L
                dev = max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn)))
                if dev < 0.05 * S:
                    long_lines.append((L, dev))
        self.assertEqual(len(long_lines), 0, f"Circle should never be flattened into straight lines: {long_lines}")

    def test_phase7_blur_transition_mdl_merges_puddles_keeps_stripes(self) -> None:
        from . import planar as PL

        # Build a 200x200 4x canvas matching Wrapped Candy / PB Cup geometry:
        # 0: black outline (#0f0606), 1: tan bottom panel (#d4843b), 2: orange top fill (#ec7c1f)
        # 3: diffuse blurred gradient puddle (#d86314, area1=108, sharp < 0.35) -> MUST merge into orange!
        # 4: diffuse enclosed darker same-hue speck (#d26016, area1=9, dc~38) -> MUST merge into orange!
        # 5,6,7: three crisp step-edge vertical stripes (#9b4b1a, area1=10.5 each, dc~65, sharp~1.0) -> MUST survive!
        L = np.full((200, 200), -1, np.int32)
        L[16:184, 16:184] = 0
        L[28:100, 28:172] = 2
        L[100:172, 28:172] = 1
        L[76:100, 28:100] = 3
        L[40:52, 130:142] = 4
        for idx_s, x0 in enumerate((48, 86, 124), start=5):
            L[148:172, x0:x0 + 6] = idx_s

        den = np.full((200, 200, 3), 255, np.uint8)
        den[L == 0] = (6, 6, 15)        # #0f0606 BGR
        den[L == 1] = (59, 132, 212)    # #d4843b BGR
        den[L == 2] = (31, 124, 236)    # #ec7c1f BGR

        # Apply smooth vertical ramp into puddle L==3 & blurred speck L==4 while leaving crisp stripes untouched
        orange_band = np.full((72, 144, 3), (31, 124, 236), np.float32)
        orange_band[48:72, 0:72] = (20, 99, 216)   # #d86314 puddle core
        orange_band[12:24, 102:114] = (22, 96, 210)  # #d26016 speck core
        # Blur boundary around puddle (y=40..56) and speck (10..26, 100..116)
        blurred = cv2.GaussianBlur(orange_band, (0, 0), 4.2)
        den[68:84, 28:100] = np.clip(np.round(blurred[40:56, 0:72]), 0, 255).astype(np.uint8)
        den[84:100, 28:100] = (20, 99, 216)
        den[34:58, 124:148] = np.clip(np.round(blurred[6:30, 96:120]), 0, 255).astype(np.uint8)

        # Crisp unblurred step-edge stripes (dc ~ 66 vs tan, cost ~ 39k < simplify=50k)
        for idx_s in (5, 6, 7):
            den[L == idx_s] = (26, 85, 165)  # #a5551a BGR

        pal_rgb = np.array(
            [
                [15, 6, 6],
                [212, 132, 59],
                [236, 124, 31],
                [216, 99, 20],
                [210, 96, 22],
                [165, 75, 26],
                [165, 75, 26],
                [165, 75, 26],
            ],
            dtype=np.uint8,
        )
        _, _, regs = PL.planar_group(
            L,
            pal_rgb,
            S=4,
            err=0.95,
            smooth=24,
            max_dev=1.4,
            den=den,
            return_regions=True,
            snap_tol=16.0,
            merge_tol=13.0,
            simplify=50e3,
            max_dc=70.0,
            prim_tol=0.32,
            halo_clean=True,
            subpixel=True,
            mdl_solver=True,
        )

        rgbs = [
            (np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], dtype=np.float32), area)
            for h, area in regs
        ]
        # Diffuse puddle (#d86314 -> 216,99,20) and fake speck (#d26016 -> 210,96,22) MUST merge into orange (#ec7c1f)
        puddle_rgb = np.array([216.0, 99.0, 20.0], dtype=np.float32)
        self.assertTrue(
            all(float(np.linalg.norm(c - puddle_rgb)) >= 14.0 for c, _ in rgbs),
            f"Expected diffuse blur puddle & speck merged into orange, got: {regs}",
        )
        # Sharp vertical stripes (#a5551a -> 165,85,26) MUST all survive intact (~432 4x-px)
        stripe_rgb = np.array([165.0, 85.0, 26.0], dtype=np.float32)
        stripe_area = sum(a for c, a in rgbs if float(np.linalg.norm(c - stripe_rgb)) < 15.0)
        self.assertGreaterEqual(
            stripe_area,
            380,
            f"Expected all 3 sharp vertical stripes to survive (~432 4x-px), got stripe_area={stripe_area} in {regs}",
        )

    def test_phase7_hollow_square_ring_and_beveled_90deg_corners(self) -> None:
        import re as _re
        from . import planar as PL

        # 1. Hollow rectangular frame at exact Chocolate Bar scale (outer 56x76, inner 38x58 4x-px; wall 9 4x-px -> triggers ribbon smoother)
        S = 4
        L = np.full((120, 120), -1, np.int32)
        L[10:110, 10:110] = 0

        def _rrect_mask(cx, cy, hw, hh, r):
            yy, xx = np.mgrid[0:120, 0:120]
            qx = np.abs(xx - cx) - (hw - r)
            qy = np.abs(yy - cy) - (hh - r)
            return (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r) <= 0.0

        L[_rrect_mask(60.0, 60.0, 28.0, 38.0, 4.0)] = 1
        L[_rrect_mask(60.0, 60.0, 19.0, 29.0, 2.0)] = 2

        den = np.full((120, 120, 3), 255, np.uint8)
        den[L == 0] = (33, 52, 107)   # #6b3421 BGR
        den[L == 1] = (16, 35, 78)    # #4e2310 BGR
        den[L == 2] = (33, 52, 107)   # #6b3421 BGR

        pal_rgb = np.array([[107, 52, 33], [78, 35, 16], [107, 52, 33]], dtype=np.uint8)
        svg_out, _ = PL.planar_group(
            L,
            pal_rgb,
            S=S,
            err=0.95,
            smooth=24,
            max_dev=1.4,
            den=den,
            prim_tol=0.36,
            subpixel=True,
            mdl_solver=True,
            seams=False,
        )
        m_ring = _re.search(r'<path fill="#4e2310" d="([^"]+)"/>', svg_out)
        self.assertIsNotNone(m_ring, f"Expected #4e2310 hollow frame path in: {svg_out}")
        assert m_ring is not None
        d_ring = m_ring.group(1)
        n_lines = len(_re.findall(r"[lL]", d_ring))
        n_arcs = len(_re.findall(r"[aA]", d_ring))
        n_cubics = len(_re.findall(r"[cC]", d_ring))
        self.assertGreaterEqual(n_lines, 8, f"Expected >= 8 straight walls on hollow square frame, got d={d_ring}")
        self.assertEqual(n_arcs, 8, f"Expected 8 exact circular corner arcs on hollow square frame, got d={d_ring}")
        self.assertEqual(n_cubics, 0, f"Expected 0 cubic walls on hollow square frame, got d={d_ring}")

        # 2. Open U-shaped rectangular bracket with beveled 90-deg corners (`ang3 < 52`, `ang6 > 58`)
        L_u = np.full((140, 140), -1, np.int32)
        L_u[36:104, 24:100] = 0
        L_u[104:124, 16:108] = 1
        u_chains = PL.extract_chains(L_u)
        PL.subpixel_refine_chains(u_chains)
        u_open = max((c for c in u_chains if (not c["closed"]) and len(c["pts"]) > 40), key=lambda c: len(c["pts"]))
        pts_b = u_open["pts"].copy()
        for _ in range(8):
            pts_b[1:-1] = 0.5 * pts_b[1:-1] + 0.25 * (pts_b[:-2] + pts_b[2:])
        segs_u = PL.fit_chain(
            pts_b, err=0.95, smooth=24, max_dev=1.4, S=S, fair=False, mdl_solver=True, line_tol=0.10, arc_tol=0.14
        )
        self.assertEqual(len(segs_u), 3, f"Expected 3 crisp straight segments for U-bracket, got {len(segs_u)}")
        for s in segs_u:
            ch = s[3] - s[0]
            L_s = float(np.hypot(*ch))
            nn = np.array([-ch[1], ch[0]]) / max(L_s, 1e-6)
            dev = max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn)))
            self.assertLess(dev, 0.05, f"Expected straight segment in U-bracket, got dev={dev}")

    def test_phase7_collinear_tjunction_straightens_through_line(self) -> None:
        from . import planar as PL

        # 160x240 4x label grid with a continuous diagonal border (slope 0.22) between
        # dark region 0 below and 4 vertical stripe regions 1..4 above (3 degree-3 T-junctions!).
        L = np.full((160, 240), -1, np.int32)
        yy, xx = np.mgrid[0:160, 0:240]
        y_line = 80.0 + 0.22 * (xx - 20.0)
        box_m = (xx >= 20) & (xx < 220) & (yy >= 30) & (yy < 140)
        above = box_m & (yy < y_line)
        below = box_m & (yy >= y_line)
        L[below] = 0
        L[above & (xx < 70)] = 1
        L[above & (xx >= 70) & (xx < 120)] = 2
        L[above & (xx >= 120) & (xx < 170)] = 3
        L[above & (xx >= 170)] = 4

        chains = PL.extract_chains(L)
        PL.subpixel_refine_chains(chains)
        PL.straighten_collinear_tjunctions(chains, S=4.0)

        # Collect the 4 open chains along the diagonal border (region 0 on one side, {1,2,3,4} on other)
        diag_chains = [
            c for c in chains
            if (not c["closed"]) and (
                (c["left"] == 0 and c["right"] in (1, 2, 3, 4))
                or (c["right"] == 0 and c["left"] in (1, 2, 3, 4))
            )
        ]
        self.assertEqual(len(diag_chains), 4, f"Expected 4 diagonal T-junction sub-chains, got {len(diag_chains)}")

        all_pts = np.vstack([c["pts"] for c in diag_chains])
        cen = all_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(all_pts - cen, full_matrices=False)
        u_dir = vt[0]
        n_dir = np.array([-u_dir[1], u_dir[0]])
        max_perp = float(np.abs((all_pts - cen) @ n_dir).max())
        self.assertLess(
            max_perp,
            0.12,
            f"Expected all 4 T-junction diagonal sub-chains collinear within <0.12 4x-px, got max_perp={max_perp:.3f}",
        )

        # Verify 100% watertight T-junctions: vertical stem chain endpoints MUST match shared diagonal endpoints!
        by_v = {}
        for c in chains:
            if c["closed"]:
                continue
            by_v.setdefault(c["v"][0], []).append(c["pts"][0])
            by_v.setdefault(c["v"][-1], []).append(c["pts"][-1])
        tj_count = sum(1 for pts_v in by_v.values() if len(pts_v) == 3)
        self.assertGreaterEqual(tj_count, 3)
        for v_id, pts_v in by_v.items():
            if len(pts_v) == 3:
                for p_b in pts_v[1:]:
                    self.assertLess(float(np.hypot(*(p_b - pts_v[0]))), 1e-9, f"T-junction {v_id} split apart!")

    def test_phase7b_corridor_overshoot_sharp_rect_rx_and_no_double_chamfer(self):
        from engine import segment as SEG, planar as PL
        import cv2
        # (a) Corridor overshoot rescue: warm chocolate pixel strip between dark frame and outline
        H, W = 80, 80
        den = np.zeros((H, W, 3), dtype=np.uint8)
        pal_bgr = np.array([[36, 56, 116], [21, 32, 75], [4, 5, 26]], dtype=np.uint8)
        seed_lbl = np.full((H, W), -1, dtype=np.int32)
        seed_lbl[:, :25] = 0
        seed_lbl[10:24, 25:56] = 1
        seed_lbl[56:70, 25:56] = 1
        seed_lbl[24:56, 25:44] = 1
        seed_lbl[:, 56:] = 2
        for k in range(3):
            den[seed_lbl == k] = pal_bgr[k]
        den[24:56, 44:56] = [31, 45, 98]
        mask = np.ones((H, W), dtype=bool)
        L = SEG.unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.0)
        self.assertEqual(int(L[40, 49]), 0, f"Expected corridor label 0, got {int(L[40, 49])}")

        # (b) Sharp rounded rectangle rx must not be over-rounded by bonus bias
        img_r = np.zeros((96, 68), dtype=np.uint8)
        r_true = 3.5
        x0, y0, x1, y1 = 12.0, 16.0, 56.0, 80.0
        poly = []
        for a in np.linspace(np.pi, 1.5 * np.pi, 6):
            poly.append([x0 + r_true + r_true * np.cos(a), y0 + r_true + r_true * np.sin(a)])
        for a in np.linspace(-np.pi / 2, 0, 6):
            poly.append([x1 - r_true + r_true * np.cos(a), y0 + r_true + r_true * np.sin(a)])
        for a in np.linspace(0, np.pi / 2, 6):
            poly.append([x1 - r_true + r_true * np.cos(a), y1 - r_true + r_true * np.sin(a)])
        for a in np.linspace(np.pi / 2, np.pi, 6):
            poly.append([x0 + r_true + r_true * np.cos(a), y1 - r_true + r_true * np.sin(a)])
        cv2.fillPoly(img_r, [np.round(np.asarray(poly)).astype(np.int32)], 255)
        img_r = cv2.GaussianBlur(img_r, (5, 5), 1.4)
        _, bw = cv2.threshold(img_r, 127, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        P_rect = np.vstack([cnt, cnt[:1]])
        pr = PL.fit_primitive(P_rect, S=4)
        self.assertIsNotNone(pr)
        self.assertEqual(pr["kind"], "rect")
        self.assertLessEqual(pr["r"], 5.2, f"Expected crisp rect r<=5.2, got {pr['r']:.2f}")

        # (c) U-arch open chain with r=10 4x-px 90-deg bevels -> 3 straight sides, no 45-deg chamfers
        u_pts = []
        for y in np.linspace(140.0, 40.0, 26):
            u_pts.append([30.0, y])
        for t in np.linspace(0.2, 0.8, 4):
            u_pts.append([30.0 + 10.0 * t, 40.0 - 10.0 * t])
        for x in np.linspace(40.0, 160.0, 31):
            u_pts.append([x, 30.0])
        for t in np.linspace(0.2, 0.8, 4):
            u_pts.append([160.0 + 10.0 * t, 30.0 + 10.0 * t])
        for y in np.linspace(40.0, 140.0, 26):
            u_pts.append([170.0, y])
        segs = PL.fit_chain(np.asarray(u_pts, dtype=np.float64), err=0.6, smooth=14, step=2.0, S=4, fair=True, mdl_solver=True)
        self.assertEqual(len(segs), 3, f"Expected 3 U-arch segments without double-cut chamfers, got {len(segs)}")

    def test_phase7c_optical_corridor_sharp_1x_rect_and_collinear_merge(self):
        from engine import segment as SEG, planar as PL
        # (a1) 3-tone collinear palette corridor rescue (even when AI-darkened corridor seeded as midtone 1)
        H, W = 80, 80
        den = np.zeros((H, W, 3), dtype=np.uint8)
        pal_bgr = np.array([[35, 56, 115], [25, 36, 82], [6, 7, 29]], dtype=np.uint8)
        seed_lbl = np.full((H, W), -1, dtype=np.int32)
        seed_lbl[:, :30] = 0
        seed_lbl[20:60, 44:52] = 1
        seed_lbl[:, 54:] = 2
        den[:] = pal_bgr[2]
        den[seed_lbl == 0] = pal_bgr[0]
        den[seed_lbl == 1] = pal_bgr[1]
        den[20:60, 30:52] = [29, 46, 98]
        mask = np.ones((H, W), dtype=bool)
        L = SEG.unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.0)
        self.assertEqual(int(L[40, 48]), 0, f"Expected optical corridor pixel rescued to 0, got {int(L[40, 48])}")

        # (a2) False midtone AA bridge removal between 0 and 2 far from true midtone seed 1
        seed_b = np.full((H, W), -1, dtype=np.int32)
        seed_b[:, :50] = 0
        seed_b[:, 54:] = 2
        seed_b[2:14, 42:54] = 1
        den_b = np.zeros((H, W, 3), dtype=np.uint8)
        den_b[seed_b == 0] = pal_bgr[0]
        den_b[seed_b == 2] = pal_bgr[2]
        den_b[seed_b == 1] = pal_bgr[1]
        den_b[25:75, 50:54] = [18, 32, 73]
        L_b = SEG.unmix_edges(den_b, mask, seed_b, pal_bgr, smooth_sigma=0.0)
        self.assertNotEqual(int(L_b[50, 52]), 1, f"Expected no false midtone bridge at (50,52), got {int(L_b[50, 52])}")

        # (b) Collinear multi-piece straight chain merges cleanly into 1 straight cubic
        S = 4.0
        pts_chain = np.array([
            [87.34, 67.54],
            [83.79, 67.15],
            [64.17, 63.79],
            [63.24, 63.56],
            [17.00, 54.14],
        ], dtype=np.float64) * S
        segs_in = [
            np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)
            for p0, p1 in zip(pts_chain[:-1], pts_chain[1:])
        ]
        merged = PL._merge_collinear_line_segs(segs_in, S=S, closed=False)
        self.assertEqual(len(merged), 1, f"Expected 1 merged straight segment, got {len(merged)}")
        self.assertLess(float(np.hypot(*(merged[0][0] - pts_chain[0]))), 1e-6)
        self.assertLess(float(np.hypot(*(merged[0][3] - pts_chain[-1]))), 1e-6)

    def test_phase8_audit_regression_guards(self):
        import cv2
        from engine import segment as SEG, planar as PL
        S = 4

        # (a) self_critic_repair Check 2 must not overwrite dark outline with adjacent fur/fill
        raw_crop = np.full((60, 60, 3), 255, dtype=np.uint8)
        raw_crop[10:16, 10:16] = [59, 51, 67]  # BGR -> RGB [67, 51, 59]
        pad = 8
        L_sc = np.full(((60 + 2 * pad) * S, (60 + 2 * pad) * S), -1, dtype=np.int32)
        y0, x0 = pad * S, pad * S
        # Thick 6x6 1x patch + multiple 2-px thin outline strips totaling >= 400 1x-px
        L_sc[y0 + 10 * S:y0 + 16 * S, x0 + 10 * S:x0 + 16 * S] = 0
        for row_1x in (20, 26, 32, 38, 44, 50):
            L_sc[y0 + row_1x * S:y0 + (row_1x + 2) * S, x0 + 4 * S:x0 + 56 * S] = 0
        cols_sc = {0: np.array([24.0, 11.0, 15.0], dtype=float)}
        _, cols_sc_out, _ = PL.self_critic_repair(L_sc, cols_sc, raw_crop, pad=pad, S=S)
        self.assertLess(float(cols_sc_out[0][0]), 35.0, f"Dark outline hijacked by Check 2: {cols_sc_out[0]}")

        # (b) merge_blur_transitions_mdl case1 must preserve large deliberate cel-shading regions
        L_bl = np.zeros((160, 160), dtype=np.int32)
        L_bl[40:120, 40:120] = 1  # 400 1x-px (>= 220 1x-px) shaded region inside 1200 1x-px body
        den_bl = np.zeros((160, 160, 3), dtype=np.uint8)
        den_bl[L_bl == 0] = [34, 58, 118]
        den_bl[L_bl == 1] = [26, 43, 95]
        den_bl = cv2.GaussianBlur(den_bl, (9, 9), 2.5)
        cols_bl = {0: np.array([118.0, 58.0, 34.0]), 1: np.array([95.0, 43.0, 26.0])}
        _, cols_bl_out = PL.merge_blur_transitions_mdl(L_bl, cols_bl, den_bl, S=S)
        self.assertEqual(len(cols_bl_out), 2, f"Expected large cel-shading region preserved, got {cols_bl_out}")

        # (c) _merge_collinear_line_segs must preserve gentle circular curves (sag ~ 0.60 1x-px)
        R_arc = 260.0 * S
        dtheta = (12.0 * S) / R_arc
        thetas = [k * dtheta for k in range(4)]
        pts_arc = np.array([[R_arc * np.cos(t), R_arc * np.sin(t)] for t in thetas], dtype=np.float64)
        segs_arc = [
            np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)
            for p0, p1 in zip(pts_arc[:-1], pts_arc[1:])
        ]
        arc_out = PL._merge_collinear_line_segs(segs_arc, S=S, closed=False)
        self.assertEqual(len(arc_out), 3, f"Expected gentle curve preserved as 3 segs, got {len(arc_out)}")

        # (d) complementary-hue neutral grey AA triangle suppression between red and teal
        H, W = 80, 80
        pal_bgr = np.array([[40, 40, 220], [180, 190, 40], [115, 118, 128]], dtype=np.uint8)
        seed_g = np.full((H, W), -1, dtype=np.int32)
        seed_g[:, :38] = 0
        seed_g[:, 42:] = 1
        seed_g[38:42, 39:42] = 2  # tiny 12-px grey AA bridge seeded between red & teal
        den_g = np.zeros((H, W, 3), dtype=np.uint8)
        den_g[seed_g == 0] = pal_bgr[0]
        den_g[seed_g == 1] = pal_bgr[1]
        den_g[:, 38:42] = pal_bgr[2]
        L_g = SEG.unmix_edges(den_g, np.ones((H, W), dtype=bool), seed_g, pal_bgr, smooth_sigma=0.0)
        self.assertNotEqual(int(L_g[40, 40]), 2, f"Expected complementary neutral AA triangle suppressed, got {int(L_g[40, 40])}")

    def test_phase9_global_curve_optimizer_g2_knot_reduction_and_symmetry(self):
        from engine import global_optimizer as GO
        from engine import curve_solver as CS
        from engine import bezier_fit as BF

        S = 4.0

        def _bez(c, t):
            t = np.asarray(t)[:, None]
            mt = 1.0 - t
            return (mt ** 3) * c[0] + 3.0 * (mt ** 2) * t * c[1] + 3.0 * mt * (t ** 2) * c[2] + (t ** 3) * c[3]

        def _end_curv(c):
            v0, v1, v2 = c[1] - c[0], c[2] - c[1], c[3] - c[2]
            n0, n2 = float(np.hypot(*v0)), float(np.hypot(*v2))
            if n0 < 1e-9 or n2 < 1e-9:
                return 0.0, 0.0
            k0 = (2.0 / 3.0) * (v0[0] * v1[1] - v0[1] * v1[0]) / (n0 ** 3)
            k1 = (2.0 / 3.0) * (v1[0] * v2[1] - v1[1] * v2[0]) / (n2 ** 3)
            return float(k0), float(k1)

        def _g2_jump_sum(segs, closed=False):
            ks = [_end_curv(c) for c in segs]
            tot = sum((ks[k - 1][1] - ks[k][0]) ** 2 for k in range(1, len(segs)))
            if closed and len(segs) >= 2:
                tot += (ks[-1][1] - ks[0][0]) ** 2
            return float(tot)

        def _unit(v):
            n = float(np.hypot(*v))
            return v / n if n > 1e-9 else np.array([1.0, 0.0])

        # (a) Closed smooth oval loop with wrap-seam tangent/curvature kink + redundant knots
        N_oval = 120
        th = np.linspace(0.0, 2.0 * np.pi, N_oval, endpoint=False) + 0.35
        P_oval = np.column_stack([48.0 * S * np.cos(th), 32.0 * S * np.sin(th)])
        Q_closed = np.vstack([P_oval, P_oval[:1]])
        M_ov = 12
        idx_knots = np.linspace(0, N_oval, M_ov + 1).round().astype(int)
        segs_ov = []
        for k in range(M_ov):
            i0, i1 = idx_knots[k], idx_knots[k + 1]
            sub = Q_closed[i0:i1 + 1]
            p0, p3 = sub[0].copy(), sub[-1].copy()
            # Elliptical exact tangent at th
            t0 = _unit(np.array([-48.0 * S * np.sin(th[i0 % N_oval]), 32.0 * S * np.cos(th[i0 % N_oval])]))
            t3 = _unit(np.array([-48.0 * S * np.sin(th[i1 % N_oval]), 32.0 * S * np.cos(th[i1 % N_oval])]))
            chL = float(np.hypot(*(p3 - p0)))
            h1 = chL * (0.22 if k % 2 == 0 else 0.44)
            h2 = chL * (0.44 if k % 2 == 0 else 0.22)
            segs_ov.append(np.array([p0, p0 + h1 * t0, p3 - h2 * t3, p3], dtype=np.float64))
        # Introduce ~5 deg tangent kink and asymmetry right at wrap seam node 0 == M_ov
        rot = np.array([[np.cos(0.09), -np.sin(0.09)], [np.sin(0.09), np.cos(0.09)]])
        v_s = segs_ov[0][1] - segs_ov[0][0]
        segs_ov[0][1] = segs_ov[0][0] + (rot @ v_s)

        g2_before = _g2_jump_sum(segs_ov, closed=True)
        out_ov = GO.optimize_smooth_run(
            [("C", c.copy()) for c in segs_ov], Q_closed, S=S, err=0.95,
            closed=True, fair_weight=0.12, max_node_shift=0.35,
        )
        self.assertLess(float(np.hypot(*(out_ov[-1][3] - out_ov[0][0]))), 1e-9)
        self.assertGreaterEqual(len(out_ov), 4)
        self.assertLess(len(out_ov), len(segs_ov))
        # G1 tangent continuity at every join INCLUDING wrap seam
        for k in range(len(out_ov)):
            c1, c2 = out_ov[k], out_ov[(k + 1) % len(out_ov)]
            t_a = _unit(c1[3] - c1[2])
            t_b = _unit(c2[1] - c2[0])
            self.assertGreaterEqual(float(t_a @ t_b), 0.999)
        g2_after = _g2_jump_sum(out_ov, closed=True)
        self.assertLess(g2_after, g2_before * 0.55)
        # Max orthogonal curve distance vs Q_closed bounded
        dens = np.vstack([_bez(c, np.linspace(0.0, 1.0, 128)) for c in out_ov])
        d_orth = np.sqrt(((Q_closed[:, None, :] - dens[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        self.assertLessEqual(float(d_orth.max()), 0.50 * S)

        t_seam = _unit(Q_closed[2] - Q_closed[-3])
        solved_ov = CS.solve_smooth_span(Q_closed, t_seam, -t_seam, err=0.95, S=S, closed=True)
        self.assertLess(float(np.hypot(*(solved_ov[-1][3] - solved_ov[0][0]))), 1e-9)
        t_s0 = _unit(solved_ov[-1][3] - solved_ov[-1][2])
        t_s1 = _unit(solved_ov[0][1] - solved_ov[0][0])
        self.assertGreaterEqual(float(t_s0 @ t_s1), 0.998)

        # (b) Open smooth S-curve: orthogonal Newton reprojection, knot reduction, reversal symmetry
        c_master = np.array([
            [0.0, 0.0], [28.0 * S, -36.0 * S], [52.0 * S, 36.0 * S], [80.0 * S, 0.0]
        ], dtype=np.float64)
        ts_dense = np.linspace(0.0, 1.0, 81)
        Q_s = _bez(c_master, ts_dense)

        def _subdivide_cubic(c, ta, tb):
            # Evaluate sub-bezier reparameterized on [ta, tb] via Blossom / De Casteljau
            def _lerp_pts(pts, t):
                return [(1.0 - t) * pts[i] + t * pts[i + 1] for i in range(len(pts) - 1)]
            # Split at ta, take right half, then split right half at (tb-ta)/(1-ta)
            def _split(cc, t):
                q = _lerp_pts(cc, t)
                r = _lerp_pts(q, t)
                s = _lerp_pts(r, t)[0]
                return np.array([cc[0], q[0], r[0], s]), np.array([s, r[1], q[2], cc[3]])
            _, right = _split(c, ta)
            t2 = (tb - ta) / max(1.0 - ta, 1e-12)
            mid, _ = _split(right, t2)
            return mid

        knots_t = np.linspace(0.0, 1.0, 9)
        segs_s = [_subdivide_cubic(c_master, knots_t[i], knots_t[i + 1]) for i in range(8)]
        # Perturb interior handles slightly while preserving G1
        for k in range(1, 8):
            segs_s[k - 1][2] = segs_s[k - 1][3] - 0.85 * (segs_s[k - 1][3] - segs_s[k - 1][2])
            segs_s[k][1] = segs_s[k][0] + 1.15 * (segs_s[k][1] - segs_s[k][0])

        u_bad = np.clip(ts_dense + 0.06 * np.sin(np.pi * ts_dense), 0.0, 1.0)
        u_bad[0], u_bad[-1] = 0.0, 1.0
        u_rep = GO.reproject_params_newton(c_master, Q_s, u_bad, iters=2)
        err_u_bad = float(np.mean(np.sum((_bez(c_master, u_bad) - Q_s) ** 2, axis=1)))
        err_u_rep = float(np.mean(np.sum((_bez(c_master, u_rep) - Q_s) ** 2, axis=1)))
        self.assertLess(err_u_rep, err_u_bad * 0.25)

        typed_fwd = [("C", c.copy()) for c in segs_s]
        typed_rev = [("C", c[::-1].copy()) for c in reversed(segs_s)]
        fwd = GO.optimize_smooth_run(typed_fwd, Q_s, S=S, err=0.95, closed=False)
        rev = GO.optimize_smooth_run(typed_rev, Q_s[::-1].copy(), S=S, err=0.95, closed=False)
        self.assertLessEqual(len(fwd), 5)
        self.assertLess(float(np.hypot(*(fwd[0][0] - Q_s[0]))), 1e-9)
        self.assertLess(float(np.hypot(*(fwd[-1][3] - Q_s[-1]))), 1e-9)
        self.assertEqual(len(fwd), len(rev))
        for cf, cr in zip(fwd, [c[::-1] for c in reversed(rev)]):
            self.assertLess(float(np.max(np.abs(cf - cr))), 1e-9)

        ta_s = _unit(c_master[1] - c_master[0])
        tb_s = _unit(c_master[2] - c_master[3])
        sp_f = CS.solve_smooth_span(Q_s, ta_s, tb_s, err=0.95, S=S)
        sp_r = CS.solve_smooth_span(Q_s[::-1].copy(), tb_s, ta_s, err=0.95, S=S)
        self.assertEqual(len(sp_f), len(sp_r))
        for cf, cr in zip(sp_f, [c[::-1] for c in reversed(sp_r)]):
            self.assertLess(float(np.max(np.abs(cf - cr))), 1e-9)

        # (c) Hard geometry preservation: 'L' walls & 90-deg corner must not be touched or melted
        p_a, p_b = np.array([0.0, 0.0]), np.array([20.0 * S, 0.0])
        c_w1 = np.array([p_a, p_a + (p_b - p_a) / 3.0, p_a + 2.0 * (p_b - p_a) / 3.0, p_b])
        c_a1 = np.array([p_b, np.array([20.0 * S, 10.0 * S]), np.array([30.0 * S, 20.0 * S]), np.array([40.0 * S, 20.0 * S])])
        c_a2 = np.array([np.array([40.0 * S, 20.0 * S]), np.array([50.0 * S, 20.0 * S]), np.array([60.0 * S, 10.0 * S]), np.array([60.0 * S, 0.0])])
        p_c, p_d = np.array([60.0 * S, 0.0]), np.array([60.0 * S, -20.0 * S])
        c_w2 = np.array([p_c, p_c + (p_d - p_c) / 3.0, p_c + 2.0 * (p_d - p_c) / 3.0, p_d])
        Q_hard = np.vstack([
            np.column_stack([np.linspace(0.0, 20.0 * S, 10), np.zeros(10)]),
            _bez(c_a1, np.linspace(0.0, 1.0, 12))[1:],
            _bez(c_a2, np.linspace(0.0, 1.0, 12))[1:],
            np.column_stack([np.full(10, 60.0 * S), np.linspace(0.0, -20.0 * S, 10)])[1:],
        ])
        hard_out = GO.optimize_smooth_run([("L", c_w1.copy()), ("C", c_a1.copy()), ("C", c_a2.copy()), ("L", c_w2.copy())], Q_hard, S=S, err=0.95)
        self.assertLess(float(np.max(np.abs(hard_out[0] - c_w1))), 1e-9)
        self.assertLess(float(np.max(np.abs(hard_out[-1] - c_w2))), 1e-9)

        # (d) Long smooth chain M = 18 > 14 (beyond old M <= 14 cap)
        xs_w = np.linspace(0.0, 180.0 * S, 181)
        ys_w = 18.0 * S * np.sin(xs_w / (30.0 * S))
        Q_wave = np.column_stack([xs_w, ys_w])
        segs_w = []
        for k in range(18):
            sub_w = Q_wave[k * 10:(k + 1) * 10 + 1]
            t0 = _unit(np.array([1.0, (18.0 / 30.0) * np.cos(sub_w[0, 0] / (30.0 * S))]))
            t1 = _unit(np.array([1.0, (18.0 / 30.0) * np.cos(sub_w[-1, 0] / (30.0 * S))]))
            u_w = BF._chord_param(sub_w)
            cw = BF._gen_bezier(sub_w, u_w, t0, -t1)
            # Perturb handles asymmetrically so curvature jumps appear at all interior knots
            f0 = 0.72 if k % 2 == 0 else 1.28
            f1 = 1.28 if k % 2 == 0 else 0.72
            cw[1] = cw[0] + f0 * (cw[1] - cw[0])
            cw[2] = cw[3] + f1 * (cw[2] - cw[3])
            segs_w.append(cw)
        g2_w_before = _g2_jump_sum(segs_w, closed=False)
        w_out = GO.optimize_global_g2(segs_w, Q_wave, S=S, closed=False)
        self.assertEqual(len(w_out), 18)
        self.assertLess(float(np.hypot(*(w_out[0][0] - Q_wave[0]))), 1e-9)
        self.assertLess(float(np.hypot(*(w_out[-1][3] - Q_wave[-1]))), 1e-9)
        self.assertLess(_g2_jump_sum(w_out, closed=False), g2_w_before * 0.65)

        # (e) Polygonal curved 'L' chord run (Witch Hat brim pattern) collapses to <= 2 smooth curves
        # while exact vertical H/V stem at 90-deg corner stays bit-identical
        R_brim = 110.0 * S
        ang_b = np.linspace(0.5 * np.pi - 0.22, 0.5 * np.pi + 0.22, 7)
        arc_nodes = np.column_stack([R_brim * np.cos(ang_b), R_brim * np.sin(ang_b)])
        p_stem_top = arc_nodes[-1].copy()
        p_stem_bot = p_stem_top + np.array([0.0, -20.0 * S])
        c_stem = np.array([
            p_stem_top,
            p_stem_top + (p_stem_bot - p_stem_top) / 3.0,
            p_stem_top + 2.0 * (p_stem_bot - p_stem_top) / 3.0,
            p_stem_bot,
        ], dtype=np.float64)
        typed_brim = []
        Q_brim_parts = []
        for k in range(6):
            p0, p1 = arc_nodes[k], arc_nodes[k + 1]
            typed_brim.append(("L", np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)))
            # Sample dense reference points along true circle arc between p0..p1
            ak = np.linspace(ang_b[k], ang_b[k + 1], 8)
            arc_sub = np.column_stack([R_brim * np.cos(ak), R_brim * np.sin(ak)])
            Q_brim_parts.append(arc_sub if k == 0 else arc_sub[1:])
        typed_brim.append(("L", c_stem.copy()))
        Q_brim_parts.append(np.column_stack([np.full(10, p_stem_top[0]), np.linspace(p_stem_top[1], p_stem_bot[1], 10)])[1:])
        Q_brim = np.vstack(Q_brim_parts)

        brim_out = GO.optimize_smooth_run(typed_brim, Q_brim, S=S, err=0.95, closed=False)
        self.assertLessEqual(len(brim_out), 3)
        self.assertLess(float(np.max(np.abs(brim_out[-1] - c_stem))), 1e-9)
        dens_brim = np.vstack([_bez(c, np.linspace(0.0, 1.0, 64)) for c in brim_out])
        d_brim = np.sqrt(((Q_brim[:, None, :] - dens_brim[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        self.assertLessEqual(float(d_brim.max()), 0.45 * S)

    def test_phase9b_rounded_corner_preservation_and_concentric_buckle_rects(self):
        import re
        from engine import curve_solver as CS, planar as PL

        S = 4.0

        def _make_rrect_pts(w_1x, h_1x, r_1x, n_edge=12, n_arc=10):
            hw, hh, r = 0.5 * w_1x * S, 0.5 * h_1x * S, r_1x * S
            pts = []
            # Top edge (x from -hw+r to hw-r, y=-hh)
            for x in np.linspace(-hw + r, hw - r, n_edge, endpoint=False):
                pts.append([x, -hh])
            # Top-right arc (-pi/2 to 0)
            for a in np.linspace(-0.5 * np.pi, 0.0, n_arc, endpoint=False):
                pts.append([hw - r + r * np.cos(a), -hh + r + r * np.sin(a)])
            # Right edge
            for y in np.linspace(-hh + r, hh - r, n_edge, endpoint=False):
                pts.append([hw, y])
            # Bottom-right arc (0 to pi/2)
            for a in np.linspace(0.0, 0.5 * np.pi, n_arc, endpoint=False):
                pts.append([hw - r + r * np.cos(a), hh - r + r * np.sin(a)])
            # Bottom edge
            for x in np.linspace(hw - r, -hw + r, n_edge, endpoint=False):
                pts.append([x, hh])
            # Bottom-left arc (pi/2 to pi)
            for a in np.linspace(0.5 * np.pi, np.pi, n_arc, endpoint=False):
                pts.append([-hw + r + r * np.cos(a), hh - r + r * np.sin(a)])
            # Left edge
            for y in np.linspace(hh - r, -hh + r, n_edge, endpoint=False):
                pts.append([-hw, y])
            # Top-left arc (pi to 1.5*pi)
            for a in np.linspace(np.pi, 1.5 * np.pi, n_arc, endpoint=False):
                pts.append([-hw + r + r * np.cos(a), -hh + r + r * np.sin(a)])
            return np.asarray(pts, dtype=np.float64)

        # (1a) Rounded corners r=2.0*S and r=3.5*S must NEVER lock sharp corners
        for w1, h1, r1 in [(14.0, 14.0, 2.0), (20.0, 20.0, 3.5)]:
            P_rr = _make_rrect_pts(w1, h1, r1)
            _, lk = CS.sharpen_subpixel_corners(
                P_rr, closed=True, S=S, line_tol=0.14, min_run_len=4.2, max_bevel=3.6, corner_deg=56.0
            )
            self.assertEqual(len(lk), 0, f"Rounded rect r={r1}*S falsely locked corners: {lk}")

        # (1b) Open polyline: flat 90-deg bevel at start sharpens, smooth r=4.5*S shoulder later stays untouched
        pts_open = []
        for y in np.linspace(40.0 * S, 1.5 * S, 18):
            pts_open.append([0.0, y])
        for t in (0.33, 0.67):
            pts_open.append([1.5 * S * t, 1.5 * S * (1.0 - t)])  # flat 45-deg bevel
        for x in np.linspace(1.5 * S, 16.0 * S, 14):
            pts_open.append([x, 0.0])
        R_sh = 4.5 * S
        cen_sh = np.array([16.0 * S, R_sh])
        arc_angs = np.linspace(-0.5 * np.pi, 0.0, 14)[1:]
        shoulder_pts = np.column_stack([cen_sh[0] + R_sh * np.cos(arc_angs), cen_sh[1] + R_sh * np.sin(arc_angs)])
        pts_open.extend(shoulder_pts.tolist())
        for y in np.linspace(R_sh, 26.0 * S, 12)[1:]:
            pts_open.append([cen_sh[0] + R_sh, y])
        P_open = np.asarray(pts_open, dtype=np.float64)
        P_sharp, lk_open = CS.sharpen_subpixel_corners(
            P_open, closed=False, S=S, line_tol=0.14, min_run_len=4.2, max_bevel=3.6, corner_deg=56.0
        )
        self.assertEqual(len(lk_open), 1, f"Expected exactly 1 sharpened 90-deg corner, got {lk_open}")
        # Smooth shoulder points must retain their exact circular radius (never flattened!)
        cand_sh = P_sharp[(P_sharp[:, 0] > 16.5 * S) & (P_sharp[:, 0] < 20.4 * S) & (P_sharp[:, 1] < 4.4 * S)]
        self.assertGreaterEqual(len(cand_sh), 6)
        radial_err = np.abs(np.hypot(cand_sh[:, 0] - cen_sh[0], cand_sh[:, 1] - cen_sh[1]) - R_sh)
        self.assertLess(float(radial_err.max()), 0.05 * S, f"Shoulder arc flattened: radial_err={radial_err.max():.3f}")

        # (2) Robust near-square rounded-rect fit with 0.42*S localized bump
        P_bumpy = _make_rrect_pts(20.0, 20.0, 3.5, n_edge=14, n_arc=12)
        bump_idx = len(P_bumpy) // 3
        P_bumpy[bump_idx, 0] += 0.42 * S
        pr_b = PL.fit_primitive(np.vstack([P_bumpy, P_bumpy[:1]]), S=S, tol=0.42, allow_capsule=False)
        self.assertIsNotNone(pr_b, "Expected near-square rect with single 0.42*S bump to fit rect primitive")
        self.assertEqual(pr_b["kind"], "rect")
        self.assertLessEqual(abs(pr_b["r"] / S - 3.5), 0.6)
        self.assertAlmostEqual(pr_b["rot"], 0.0, places=1)

        # (3) Concentric hollow buckle frames in planar_group -> smooth A / rect primitives (no polygonal corners)
        L_bk = np.full((160, 200), -1, dtype=np.int32)
        yy, xx = np.mgrid[0:160, 0:200]
        cx0, cy0 = 100.0, 80.0

        def _rr_mask(hw, hh, r):
            qx = np.abs(xx - cx0) - (hw - r)
            qy = np.abs(yy - cy0) - (hh - r)
            return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r <= 0.0

        L_bk[_rr_mask(15.0 * S, 13.0 * S, 4.5 * S)] = 0   # outer dark outline
        L_bk[_rr_mask(10.2 * S, 10.0 * S, 3.5 * S)] = 1   # hollow yellow buckle
        L_bk[_rr_mask(7.0 * S, 6.75 * S, 1.5 * S)] = 2    # hollow inner dark frame
        L_bk[_rr_mask(4.3 * S, 4.0 * S, 0.5 * S)] = 3     # green center square
        pal_bk = [(18, 8, 8), (252, 206, 23), (18, 8, 8), (121, 204, 70)]
        svg_bk, _ = PL.planar_group(
            L_bk, pal_bk, S=S, err=0.95, smooth=24, max_dev=1.4, prim_tol=0.32, mdl_solver=True, subpixel=True
        )
        # Yellow outer buckle fill (#fcce17) & dark inner frame (#120808) must use smooth 'A' arcs
        m_yellow = re.search(r'<path fill="#fcce17" d="([^"]+)"', svg_bk)
        self.assertIsNotNone(m_yellow, f"Expected #fcce17 hollow buckle path in SVG:\n{svg_bk}")
        self.assertGreaterEqual(len(re.findall(r"[aA]", m_yellow.group(1))), 8, f"Expected 8 rounded-rect A arcs in hollow yellow buckle, got: {m_yellow.group(1)}")

        # (4) _merge_collinear_line_segs must NOT merge a tilted corner-entry stub into a long exact H/V wall
        y_w = 8.83 * S
        p_w0 = np.array([83.11 * S, y_w], dtype=np.float64)
        p_w1 = np.array([21.60 * S, y_w], dtype=np.float64)
        p_w2 = np.array([20.17 * S, 9.15 * S], dtype=np.float64)
        c_hv = np.array([p_w0, p_w0 + (p_w1 - p_w0) / 3.0, p_w0 + 2.0 * (p_w1 - p_w0) / 3.0, p_w1], dtype=np.float64)
        c_stub = np.array([p_w1, p_w1 + (p_w2 - p_w1) / 3.0, p_w1 + 2.0 * (p_w2 - p_w1) / 3.0, p_w2], dtype=np.float64)
        kept = PL._merge_collinear_line_segs([c_hv, c_stub], S=S, closed=False)
        self.assertEqual(len(kept), 2, "Expected exact H/V wall not tilted/merged with 1.5*S corner-entry stub")
        self.assertLess(abs(float(kept[0][3, 1]) - y_w), 1e-6)

    def test_phase10a_raw_raster_prevents_ai_black_crush(self) -> None:
        from . import segment as SEG

        # Warm dark-brown outline RGB(34, 14, 10) -> BGR(10, 14, 34) surrounding cream fill RGB(248, 236, 209)
        crop_bgr = np.full((64, 64, 3), 255, dtype=np.uint8)
        yy1, xx1 = np.mgrid[0:64, 0:64]
        r1 = np.hypot(xx1 - 32.0, yy1 - 32.0)
        crop_bgr[r1 <= 24.0] = (10, 14, 34)      # warm espresso brown
        crop_bgr[r1 <= 15.0] = (209, 236, 248)   # warm cream interior

        # Artificially crush dark pixels to (0, 0, 0) in 4x AI upscaled image
        up_4x = cv2.resize(crop_bgr, (256, 256), interpolation=cv2.INTER_NEAREST)
        up_4x[np.max(up_4x, axis=2) < 60] = (0, 0, 0)

        _, pal_bgr, _, _ = SEG.segment_sticker(crop_bgr, up_4x=up_4x)
        # Find the dark outline entry (smallest luma)
        lumas = 0.114 * pal_bgr[:, 0] + 0.587 * pal_bgr[:, 1] + 0.299 * pal_bgr[:, 2]
        dark_bgr = pal_bgr[int(np.argmin(lumas))]
        self.assertGreaterEqual(int(dark_bgr[2]), 22, f"Expected warm espresso outline R>=22 recovered from raw 1x, got BGR={dark_bgr.tolist()}")

    def test_phase10a_preserves_subtle_cel_shading(self) -> None:
        from . import segment as SEG

        # Large sticker (96x96) with two large flat brown tones separated by Delta-E94 ~6.0
        # Base brown RGB(122, 66, 44) -> BGR(44, 66, 122), Shade brown RGB(102, 50, 32) -> BGR(32, 50, 102)
        crop_bgr = np.full((96, 96, 3), 255, dtype=np.uint8)
        yy1, xx1 = np.mgrid[0:96, 0:96]
        r1 = np.hypot(xx1 - 48.0, yy1 - 48.0)
        crop_bgr[r1 <= 38.0] = (14, 18, 36)        # dark outline
        crop_bgr[r1 <= 32.0] = (44, 66, 122)       # base medium brown
        crop_bgr[(r1 <= 32.0) & (yy1 >= 54)] = (32, 50, 102)  # subtle cel shade bottom

        up_4x = cv2.resize(crop_bgr, (384, 384), interpolation=cv2.INTER_LINEAR)
        L_map, pal_bgr, _, _ = SEG.segment_sticker(crop_bgr, up_4x=up_4x)
        # Expect outline + cream/brown base + brown shade (>= 3 distinct foreground regions with significant area)
        large_labels = [l for l in range(len(pal_bgr)) if int((L_map == l).sum()) >= 200]
        self.assertGreaterEqual(len(large_labels), 3, f"Subtle cel-shading merged! Palette BGR={pal_bgr.tolist()}")

    def test_phase10b_zero_overshoot_handles(self) -> None:
        from . import bezier_fit as BF

        # Short asymmetric/skewed curve where unconstrained Schneider can produce huge handles (> 1.5*chord)
        t = np.linspace(0.0, 1.0, 10)
        p0 = np.array([0.0, 0.0])
        p1 = np.array([4.5, 0.0])
        p2 = np.array([-1.5, 4.0])
        p3 = np.array([3.5, 3.8])
        ctrl_ref = np.array([p0, p1, p2, p3], dtype=np.float64)
        Q = BF._bez(ctrl_ref, t)
        t1 = BF._unit(np.array([1.0, 0.0]))
        t2 = BF._unit(np.array([-1.0, 0.0]))
        segs = BF.fit_cubic(Q, t1, t2, err=0.95)
        for s in segs:
            ch = float(np.hypot(*(s[3] - s[0])))
            h1 = float(np.hypot(*(s[1] - s[0])))
            h2 = float(np.hypot(*(s[3] - s[2])))
            if ch > 1e-4:
                self.assertLessEqual(h1, 1.05 * ch + 1e-4, f"Overshoot handle h1={h1:.3f} vs ch={ch:.3f}")
                self.assertLessEqual(h2, 1.05 * ch + 1e-4, f"Overshoot handle h2={h2:.3f} vs ch={ch:.3f}")

    def test_phase10b_wide_curve_no_flat_apex_faceting(self) -> None:
        from . import global_optimizer as GO

        S = 4.0
        # Simulated 3-segment rim: C -> flat tangent H apex (10*S = 40 units long!) -> C, following a smooth ellipse y = 1.6*S*(x/30*S)^2
        def _ellipse_pt(x):
            return np.array([x, 1.8 * S * (x / (30.0 * S)) ** 2], dtype=np.float64)

        xs = np.linspace(-30.0 * S, 30.0 * S, 61)
        Q = np.array([_ellipse_pt(float(x)) for x in xs], dtype=np.float64)
        # Artificially build C -> 10*S flat horizontal L -> C matching Candy #38's flat-apex lock
        pL0 = Q[0]; pL1 = Q[25]; pR0 = Q[35]; pR1 = Q[-1]
        c_left = np.array([pL0, pL0 + (pL1 - pL0) / 3.0 + [0, 1.5], pL1 - [10.0, 0.2], pL1], dtype=np.float64)
        c_mid = np.array([pL1, pL1 + (pR0 - pL1) / 3.0, pL1 + 2.0 * (pR0 - pL1) / 3.0, pR0], dtype=np.float64)
        c_right = np.array([pR0, pR0 + [10.0, 0.2], pR1 - (pR1 - pR0) / 3.0 + [0, 1.5], pR1], dtype=np.float64)

        opt = GO.optimize_smooth_run([('C', c_left), ('L', c_mid), ('C', c_right)], Q, S=S, err=0.95, closed=False)
        # Flat-apex middle segment must be unlocked and absorbed into smooth curves (no >= 6*S flat straight line!)
        for s in opt:
            ch = s[3] - s[0]
            L = float(np.hypot(*ch))
            nn = np.array([-ch[1], ch[0]]) / max(L, 1e-9)
            dev = max(abs(float((s[1] - s[0]) @ nn)), abs(float((s[2] - s[0]) @ nn)))
            self.assertFalse(L >= 6.0 * S and dev < 0.02 * S, f"Flat apex was locked as straight wall: L={L:.1f}, dev={dev:.4f}")

    def test_phase10b_native_quad_mdl(self) -> None:
        from . import curve_solver as CS
        from . import svg_emit as EMIT

        S = 4.0
        t = np.linspace(0.0, 1.0, 29)
        Q0 = np.array([0.0, 0.0])
        Q1 = np.array([32.0, -28.0])
        Q2 = np.array([64.0, 0.0])
        pts = ((1.0 - t)[:, None] ** 2) * Q0 + (2.0 * (1.0 - t) * t)[:, None] * Q1 + (t[:, None] ** 2) * Q2
        ta = (Q1 - Q0) / np.hypot(*(Q1 - Q0))
        tb = (Q1 - Q2) / np.hypot(*(Q1 - Q2))
        typed = CS.fit_mdl_dp(pts, ta, tb, err=0.95, S=S, allow_arcs=True)
        self.assertEqual(len(typed), 1, f"Expected single quadratic fit, got {[(k, len(c)) for k, c in typed]}")
        self.assertEqual(typed[0][0], 'Q', f"Expected native 'Q' in MDL DP, got {typed[0][0]}")
        cmd, _ = EMIT.seg_rel(typed[0][1], S=S, ox=0.0, oy=0.0, cur=(0, 0))
        self.assertTrue(cmd.startswith('q'), f"Expected SVG 'q' emission, got {cmd}")

    def test_phase10c_thin_dark_seam_no_aa_brown(self) -> None:
        from . import palette as PAL

        # 160x160 4x image: warm cream interior (#f9eac3 = BGR(195,234,249)), dark ink outline (#1c0c00 = BGR(0,12,28)),
        # plus a 3px-wide Stage-B gamma-AA brown ridge (#806338 = BGR(56,99,128)) bridging cream and ink (NOT flat_core!).
        H, W = 160, 160
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[16:144, 16:144] = True
        den[16:144, 16:144] = (195, 234, 249)
        den[16:36, 16:144] = (0, 12, 28)       # thick dark ink block
        den[76:84, 24:136] = (0, 12, 28)       # horizontal dark bandage seam
        # Thin 1.5px-at-4x AA brown streak along BOTH edges of the bandage seam (area ~ 2*2*112 = 448? keep small comp ~ 2*80=160)
        den[74:76, 30:105] = (56, 99, 128)     # #806338 gamma-AA mix

        lab = PAL.bgr_to_lab_f32(den)
        fc = np.zeros((H, W), dtype=bool)
        fc[38:73, 24:136] = True               # cream flat core (1px-at-4x border outside AA slope)
        fc[87:136, 24:136] = True
        fc[18:34, 24:136] = True               # dark ink flat core
        ridge = np.zeros((H, W), dtype=bool)
        ridge[76:84, 24:136] = True
        ridge[74:76, 30:105] = True

        _, pal_bgr = PAL.build_adaptive_palette(
            den, lab, fc, ridge, merge_de=8.0, dark_de=15.5, comp_de=10.0, comp_min=14, is_ai=True, mask=mask
        )
        self.assertEqual(len(pal_bgr), 2, f"Expected phantom #806338 AA seam brown to be pruned, got {pal_bgr.tolist()}")

    def test_phase10c_cie94_sheet_consolidation(self) -> None:
        from . import build_planar as BP

        svg = '<svg xmlns="http://www.w3.org/2000/svg"><path fill="#ff7a0e" d="M0 0h10v10z"/><path fill="#eb8512" d="M20 0h10v10z"/></svg>'
        # Two high-chroma oranges with CIE94 < 5.5, d_rgb ~ 23 < 30, dL ~ 2.5, NO seam between them
        regions = [("#ff7a0e", 5000), ("#eb8512", 4000)]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#eb8512"], "#ff7a0e", f"Expected CIE94 sheet consolidation of same-hue saturated fills, got {cmap}")

    def test_phase11a_dark_body_fill_survives_separate_from_outline(self) -> None:
        from . import segment as SEG, palette as PAL

        # 96x96 1x crop: cream head (#f9ebd1) + large dark plum jumpsuit (#29161d)
        # surrounded by thin 3px dark outline (#080001) on white background.
        crop_bgr = np.full((96, 96, 3), 255, dtype=np.uint8)
        crop_bgr[12:84, 18:78] = (1, 0, 8)         # #080001 outline
        crop_bgr[15:42, 21:75] = (209, 235, 249)   # #f9ebd1 cream
        crop_bgr[45:81, 21:75] = (29, 22, 41)      # #29161d dark plum jumpsuit
        up_4x = cv2.resize(crop_bgr, (384, 384), interpolation=cv2.INTER_NEAREST)

        L_map, pal_bgr, _, _ = SEG.segment_sticker(crop_bgr, up_4x=up_4x)
        surviving_labs = []
        for i, bgr in enumerate(pal_bgr):
            if int((L_map == i).sum()) >= 400:
                lv = PAL.bgr_to_lab_f32(np.asarray(bgr, dtype=np.uint8).reshape(1, 1, 3))[0, 0]
                surviving_labs.append((float(lv[0]), float(np.hypot(lv[1], lv[2])), bgr.tolist()))

        self.assertGreaterEqual(len(surviving_labs), 3, f"Expected >=3 distinct fills, got {surviving_labs}")
        self.assertTrue(any(L < 6.5 for L, _, _ in surviving_labs), f"Missing dark outline: {surviving_labs}")
        self.assertTrue(any(7.5 <= L <= 15.0 and ch >= 7.5 for L, ch, _ in surviving_labs), f"Dark plum fill collapsed into outline: {surviving_labs}")
        self.assertTrue(any(L > 85.0 for L, _, _ in surviving_labs), f"Missing cream fill: {surviving_labs}")

    def test_phase11a_consolidate_colors_lab_dark_seam_guard(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path stroke="SEAM:#14080a:#29161d" fill="none" d="M0 0L10 0"/>'
            '<path stroke="SEAM:#150909:#27151b" fill="none" d="M10 0L20 0"/>'
            '<path stroke="SEAM:#14080a:#341417" fill="none" d="M20 0L30 0"/>'
            '<path fill="#14080a" d="M0 0"/>'
            '<path fill="#150909" d="M1 0"/>'
            '<path fill="#29161d" d="M2 0"/>'
            '<path fill="#341417" d="M3 0"/>'
            '<path fill="#27151b" d="M4 0"/>'
            '</svg>'
        )
        regions = [
            ("#14080a", 50000),
            ("#150909", 8000),
            ("#29161d", 4000),
            ("#341417", 3500),
            ("#27151b", 3000),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#150909"], "#14080a", f"Cross-sticker outlines should unify: {cmap}")
        self.assertEqual(cmap["#29161d"], "#29161d", f"Plum should stay separate from outline: {cmap}")
        self.assertEqual(cmap["#27151b"], "#29161d", f"Second plum should unify with #29161d, not #14080a: {cmap}")
        self.assertEqual(cmap["#341417"], "#341417", f"Burgundy should stay separate: {cmap}")

    def test_phase11a_enclosed_dark_highlight_not_pruned_by_ink_adj(self) -> None:
        from . import palette as PAL

        H, W = 160, 160
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[12:148, 12:148] = True
        den[16:72, 16:144] = (209, 236, 248)   # #f8ecd1 cream
        den[72:144, 16:144] = (5, 4, 10)       # #0a0405 dark ink
        den[102:110, 60:100] = (102, 100, 108) # #6c6466 enclosed mid-grey highlight

        lab = PAL.bgr_to_lab_f32(den)
        fc = np.zeros((H, W), dtype=bool)
        fc[18:70, 18:142] = True
        fc[74:142, 18:142] = True
        fc[102:110, 60:100] = True
        ridge = np.zeros((H, W), dtype=bool)

        _, pal_bgr = PAL.build_adaptive_palette(
            den, lab, fc, ridge, merge_de=8.0, dark_de=15.5, comp_de=10.0, comp_min=14, is_ai=True, mask=mask
        )
        self.assertEqual(len(pal_bgr), 3, f"Expected enclosed #6c6466 highlight preserved, got {pal_bgr.tolist()}")
        grey = np.array([102.0, 100.0, 108.0], dtype=np.float32)
        self.assertTrue(
            any(float(np.linalg.norm(c.astype(np.float32) - grey)) < 20.0 for c in pal_bgr),
            f"Enclosed #6c6466 missing from {pal_bgr.tolist()}",
        )

    def test_phase11a_p35_crushed_dark_outline_never_emits_pure_black(self) -> None:
        from . import palette as PAL

        # 160x160 4x image: cream fill + dark outline where 40% of outline pixels in `den` are
        # AI-crushed (0,0,0) and 60% are warm espresso (10,17,31), so med_den=[10,17,31] (max>=18)
        # while p35_den=[0,0,0]. Raw 1x has warm espresso (20,22,36) throughout.
        H, W = 160, 160
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        raw_4x = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[12:148, 12:148] = True

        den[16:72, 16:144] = (209, 236, 248)
        raw_4x[16:72, 16:144] = (209, 236, 248)

        # Outline band rows 72..144 (72*128 = 9216 px): bottom 40% crushed black, top 60% espresso
        den[72:144, 16:144] = (10, 17, 31)
        den[115:144, 16:144] = (0, 0, 0)
        raw_4x[72:144, 16:144] = (20, 22, 36)

        lab = PAL.bgr_to_lab_f32(den)
        fc = np.zeros((H, W), dtype=bool)
        fc[18:70, 18:142] = True
        fc[74:142, 18:142] = True
        ridge = np.zeros((H, W), dtype=bool)

        _, pal_bgr = PAL.build_adaptive_palette(
            den, lab, fc, ridge, merge_de=8.0, dark_de=15.5, comp_de=10.0, comp_min=14, is_ai=True, mask=mask, raw_4x=raw_4x
        )
        lumas = 0.114 * pal_bgr[:, 0] + 0.587 * pal_bgr[:, 1] + 0.299 * pal_bgr[:, 2]
        dark_bgr = pal_bgr[int(np.argmin(lumas))]
        self.assertGreaterEqual(
            float(dark_bgr.max()),
            12.0,
            f"AI-crushed p35 emitted pure black dark_bgr={dark_bgr.tolist()} from pal={pal_bgr.tolist()}",
        )

    def test_phase11b_tilted_long_lines_and_parallel_hv_jog_merge(self) -> None:
        from . import planar as PL

        S = 4.0

        def _line_cubic(a, b):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            d = b - a
            return np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64)

        # (a) Tilted long ridges from Candy #20 + near-line entry stub (dev=0.073*S <= 0.115*S)
        p_pre = np.array([-0.68 * S, -2.35 * S], dtype=np.float64)
        p0 = np.array([0.0, 0.0], dtype=np.float64)
        p1 = np.array([3.06 * S, 9.56 * S], dtype=np.float64)
        p2 = np.array([6.33 * S, 21.63 * S], dtype=np.float64)
        d_pre = p0 - p_pre
        n_pre = np.array([-d_pre[1], d_pre[0]], dtype=np.float64) / float(np.hypot(*d_pre))
        c_pre = np.array([
            p_pre,
            p_pre + d_pre / 3.0 + 0.073 * S * n_pre,
            p_pre + 2.0 * d_pre / 3.0 + 0.073 * S * n_pre,
            p0,
        ], dtype=np.float64)
        merged = PL._merge_collinear_line_segs([c_pre, _line_cubic(p0, p1), _line_cubic(p1, p2)], S=S, closed=False)
        self.assertEqual(len(merged), 1, f"Expected 3 collinear tilted ridges merged into 1, got {len(merged)}")
        self.assertLess(float(np.hypot(*(merged[0][0] - p_pre))), 1e-6)
        self.assertLess(float(np.hypot(*(merged[0][3] - p2))), 1e-6)

        # (b) Two parallel exact vertical walls separated by 0.18*S jog (Candy #20 [15] geometry)
        v0 = np.array([0.0, 0.0], dtype=np.float64)
        v1 = np.array([0.0, -7.99 * S], dtype=np.float64)
        v2 = np.array([-0.18 * S, -9.00 * S], dtype=np.float64)
        v3 = np.array([-0.18 * S, -23.71 * S], dtype=np.float64)
        merged_v = PL._merge_collinear_line_segs(
            [_line_cubic(v0, v1), _line_cubic(v1, v2), _line_cubic(v2, v3)], S=S, closed=False
        )
        self.assertEqual(len(merged_v), 1, f"Expected parallel V walls with 0.18*S jog merged into 1, got {len(merged_v)}")
        self.assertLess(float(np.hypot(*(merged_v[0][0] - v0))), 1e-6)
        self.assertLess(float(np.hypot(*(merged_v[0][3] - v3))), 1e-6)

    def test_phase11b_short_gap_no_zigzag_handle_loop(self) -> None:
        from . import curve_solver as CS

        S = 4.0
        # Exact Candy #20 Ridge 11 end gap geometry: ~1.0*S gap with mismatched flanking tangent u_prev
        G_raw = np.array(
            [[0.0, 0.0], [0.02, 0.25], [0.06, 0.50], [0.02, 0.78], [-0.15, 0.93]],
            dtype=np.float64,
        ) * S
        u_prev = np.array([0.082, 0.997], dtype=np.float64)
        u_prev /= float(np.hypot(*u_prev))
        segs = CS._fit_curved_gap(
            G_raw, G_raw[0].copy(), G_raw[-1].copy(), u_prev, None,
            sm_c=12, md_c=0.85, err_c=0.95, S=S, lt_eff=0.10, at_eff=0.14, fw=0.08, mns=0.24,
        )
        for c in segs:
            d = c[3] - c[0]
            L = float(np.hypot(*d))
            u = d / max(L, 1e-9)
            nn = np.array([-u[1], u[0]], dtype=np.float64)
            p1_proj = float((c[1] - c[0]) @ u)
            p2_proj = float((c[3] - c[2]) @ u)
            dev = max(abs(float((c[1] - c[0]) @ nn)), abs(float((c[2] - c[0]) @ nn)))
            self.assertLessEqual(p1_proj + p2_proj, 1.15 * L + 1e-6, f"Zig-zag handle overshoot: {p1_proj}+{p2_proj} > 1.15*{L}")
            self.assertLessEqual(dev, 0.12 * S, f"Expected straight gap instead of zig-zag cubic, got dev={dev/S:.3f}*S")

    def test_phase11b_open_end_tjunction_micro_notch_cleanup(self) -> None:
        from . import planar as PL

        S = 4.0

        def _line_cubic(a, b):
            a = np.asarray(a, dtype=np.float64)
            b = np.asarray(b, dtype=np.float64)
            d = b - a
            return np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64)

        # Case A: long straight + 0.94*S end notch (Candy #20 Ridge 11)
        a0 = np.array([0.0, 0.0], dtype=np.float64)
        a1 = np.array([2.15 * S, 26.07 * S], dtype=np.float64)
        a2 = np.array([2.00 * S, 27.00 * S], dtype=np.float64)
        out_a = PL._cleanup_open_end_notches([_line_cubic(a0, a1), _line_cubic(a1, a2)], S=S)
        self.assertEqual(len(out_a), 1, f"Case A should merge end notch, got {len(out_a)}")
        self.assertLess(float(np.hypot(*(out_a[0][0] - a0))), 1e-6)
        self.assertLess(float(np.hypot(*(out_a[0][3] - a2))), 1e-6)

        # Case B: 2.06*S curved start notch + long straight (Candy #20 Ridge 9)
        b0 = np.array([0.0, 0.0], dtype=np.float64)
        b1 = np.array([0.16 * S, 2.06 * S], dtype=np.float64)
        b2 = np.array([1.78 * S, 22.24 * S], dtype=np.float64)
        d_b = b1 - b0
        n_b = np.array([-d_b[1], d_b[0]], dtype=np.float64) / float(np.hypot(*d_b))
        c_b0 = np.array([b0, b0 + d_b / 3.0 + 0.22 * S * n_b, b0 + 2.0 * d_b / 3.0 + 0.15 * S * n_b, b1], dtype=np.float64)
        out_b = PL._cleanup_open_end_notches([c_b0, _line_cubic(b1, b2)], S=S)
        self.assertEqual(len(out_b), 1, f"Case B should merge start curved notch, got {len(out_b)}")
        self.assertLess(float(np.hypot(*(out_b[0][0] - b0))), 1e-6)
        self.assertLess(float(np.hypot(*(out_b[0][3] - b2))), 1e-6)

        # Case C: exact H wall + 1.46*S corner-entry stub (Candy #13 guard) MUST stay separate
        c0 = np.array([0.0, 0.0], dtype=np.float64)
        c1 = np.array([-61.5 * S, 0.0], dtype=np.float64)
        c2 = np.array([-62.92 * S, 0.32 * S], dtype=np.float64)
        out_c = PL._cleanup_open_end_notches([_line_cubic(c0, c1), _line_cubic(c1, c2)], S=S)
        self.assertEqual(len(out_c), 2, "Exact H wall + corner-entry stub must NOT be absorbed")

    def test_phase11c_discover_sheet_palette_extracts_canonical_colors(self) -> None:
        from . import palette as PAL

        sheet = np.full((240, 360, 3), 255, dtype=np.uint8)
        icons = [
            ((20, 20, 95, 95), (17, 125, 255)),     # orange #ff7d11
            ((130, 20, 205, 95), (20, 127, 252)),   # orange with slight JPEG drift
            ((240, 20, 315, 95), (179, 75, 143)),   # purple #8f4bb3
            ((20, 130, 95, 205), (177, 77, 145)),   # purple with slight drift
            ((130, 130, 205, 205), (70, 205, 120)), # green #78cd46
            ((240, 130, 315, 205), (23, 206, 253)), # yellow #fdce17
        ]
        for (x0, y0, x1, y1), fill_bgr in icons:
            sheet[y0:y1, x0:x1] = (4, 4, 30)  # dark outline #1e0404
            sheet[y0 + 10:y1 - 10, x0 + 10:x1 - 10] = fill_bgr

        sh_bgr, sh_lab = PAL.discover_sheet_palette(sheet, merge_de=5.5, is_ai=True)
        self.assertIsNotNone(sh_bgr)
        self.assertIsNotNone(sh_lab)
        self.assertGreaterEqual(len(sh_bgr), 4)
        self.assertLessEqual(len(sh_bgr), 7)
        for target in [(17, 125, 255), (179, 75, 143), (70, 205, 120), (4, 4, 30)]:
            t_arr = np.array(target, dtype=np.float32)
            dmin = float(np.linalg.norm(sh_bgr.astype(np.float32) - t_arr, axis=1).min())
            self.assertLess(dmin, 16.0, f"Missing canonical anchor near {target} in {sh_bgr.tolist()}")

    def test_phase11c_sheet_palette_snaps_drifted_small_fill_without_collapsing_cel_shade(self) -> None:
        from . import palette as PAL

        H, W = 128, 128
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[12:116, 12:116] = True
        den[12:116, 12:116] = (17, 125, 255)    # large orange base #ff7d11
        den[60:112, 16:64] = (8, 98, 224)      # cel-shade orange #e06208 (same sticker!)
        den[20:48, 84:112] = (204, 67, 188)    # small drifted purple #bc43cc (~784 px)

        lab = PAL.bgr_to_lab_f32(den)
        fc = np.zeros((H, W), dtype=bool)
        fc[14:114, 14:114] = True
        fc[58:62, 14:66] = False
        fc[58:114, 62:66] = False
        fc[18:50, 82:114] = False
        fc[22:46, 86:110] = True
        ridge = np.zeros((H, W), dtype=bool)

        sh_bgr = np.array([[17, 125, 255], [181, 60, 162]], dtype=np.float32)
        sh_lab = PAL.bgr_to_lab_f32(sh_bgr.reshape(-1, 1, 3).astype(np.uint8)).reshape(-1, 3)

        _, pal_bgr = PAL.build_adaptive_palette(
            den, lab, fc, ridge, merge_de=8.0, dark_de=15.5, comp_de=10.0, comp_min=14,
            is_ai=True, mask=mask, sheet_palette=(sh_bgr, sh_lab),
        )
        self.assertEqual(len(pal_bgr), 3, f"Expected all 3 fills preserved (cel-shade intact), got {pal_bgr.tolist()}")
        canon_purple = np.array([181.0, 60.0, 162.0], dtype=np.float32)
        d_purple = float(np.linalg.norm(pal_bgr.astype(np.float32) - canon_purple, axis=1).min())
        self.assertLess(d_purple, 4.0, f"Small purple fill did not snap to sheet canonical #a23cb5: {pal_bgr.tolist()}")

    def test_phase11c_consolidate_colors_lab_tail_cie94_preserves_seams_and_large_shades(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path stroke="SEAM:#c8500e:#c15e1f" fill="none" d="M0 0L10 0"/>'
            '<path fill="#a23cb5" d="M0 0"/><path fill="#fa5361" d="M1 0"/>'
            '<path fill="#517c2b" d="M2 0"/><path fill="#ed8f3e" d="M3 0"/>'
            '<path fill="#c8500e" d="M4 0"/><path fill="#592d23" d="M5 0"/>'
            '<path fill="#c55f26" d="M6 0"/><path fill="#dd6366" d="M7 0"/>'
            '<path fill="#617e3b" d="M8 0"/><path fill="#d08d4e" d="M9 0"/>'
            '<path fill="#4a2018" d="M10 0"/><path fill="#c15e1f" d="M11 0"/>'
            '</svg>'
        )
        regions = [
            ("#ed8f3e", 15000),
            ("#a23cb5", 14000),
            ("#fa5361", 12000),
            ("#592d23", 12000),
            ("#517c2b", 10000),
            ("#c8500e", 10000),
            ("#dd6366", 2200),
            ("#c55f26", 2000),
            ("#617e3b", 1800),
            ("#4a2018", 1400),
            ("#c15e1f", 1200),
            ("#d08d4e", 900),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#c55f26"], "#c8500e", f"Tail orange failed to merge: {cmap}")
        self.assertEqual(cmap["#dd6366"], "#fa5361", f"Tail coral failed to merge: {cmap}")
        self.assertEqual(cmap["#617e3b"], "#517c2b", f"Tail green failed to merge: {cmap}")
        self.assertEqual(cmap["#d08d4e"], "#ed8f3e", f"1-path outlier tan failed to merge: {cmap}")
        self.assertEqual(cmap["#4a2018"], "#592d23", f"Tail dark-medium brown failed to merge: {cmap}")
        self.assertEqual(cmap["#c15e1f"], "#c15e1f", f"Seam-separated shade collapsed: {cmap}")

    def test_phase11c_high_chroma_yellow_and_medium_tail_consolidation(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path stroke="SEAM:#fdce17:#fdd44a" fill="none" d="M0 0L10 0"/>'
            '<path fill="#fdce17" d="M0 0"/><path fill="#fdcf34" d="M1 0"/>'
            '<path fill="#592d23" d="M2 0"/><path fill="#602c1a" d="M3 0"/>'
            '<path fill="#2b161b" d="M4 0"/><path fill="#321112" d="M5 0"/>'
            '<path fill="#fbb408" d="M6 0"/><path fill="#feb637" d="M7 0"/>'
            '<path fill="#fdd44a" d="M8 0"/>'
            '</svg>'
        )
        regions = [
            ("#fdce17", 25000),
            ("#592d23", 18000),
            ("#2b161b", 12000),
            ("#fbb408", 10000),
            ("#fdcf34", 8000),
            ("#602c1a", 7500),
            ("#fdd44a", 5000),
            ("#feb637", 4000),
            ("#321112", 800),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#fdcf34"], "#fdce17", f"High-chroma yellow #fdcf34 failed to merge: {cmap}")
        self.assertEqual(cmap["#feb637"], "#fbb408", f"High-chroma amber tail #feb637 failed to merge: {cmap}")
        self.assertEqual(cmap["#321112"], "#2b161b", f"1-path dark-body stray #321112 failed to merge: {cmap}")
        self.assertEqual(cmap["#602c1a"], "#592d23", f"Medium-dark non-ink drift #602c1a failed to merge: {cmap}")
        self.assertEqual(cmap["#fdd44a"], "#fdd44a", f"Seam-protected yellow #fdd44a collapsed: {cmap}")

    def test_soc_module_boundaries_and_reexports(self) -> None:
        import ast
        import pathlib
        from . import build_planar as BP
        from . import canvas_partition as CP
        from . import color_consolidate as CC

        self.assertIs(BP.split_grid_masked, CP.split_grid_masked)
        self.assertIs(BP.partition_canvas_components, CP.partition_canvas_components)
        self.assertIs(BP.consolidate_colors_lab, CC.consolidate_colors_lab)
        self.assertIs(BP._resolve_seam_tokens, CC._resolve_seam_tokens)

        eng_dir = pathlib.Path(__file__).resolve().parent
        for mod_name in ("canvas_partition.py", "color_consolidate.py"):
            tree = ast.parse((eng_dir / mod_name).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level >= 1:
                    imported = {a.name for a in node.names}
                    self.assertNotIn("build_planar", imported)
                    self.assertNotIn("segment", imported)
                    if node.module:
                        self.assertNotIn(node.module, ("build_planar", "segment"))

    def test_soc_stage_helpers_present(self) -> None:
        from . import palette as PAL
        from . import segment as SEG

        for helper in (
            "_cluster_flat_core",
            "_complete_residual_clusters",
            "_prune_thin_aa_ribbons",
            "_detect_solid_dark_fill",
            "_sample_cluster_bgr",
            "_dedup_palette_clusters",
            "_reclaim_nonwhite_seeds",
            "_snap_to_sheet_palette",
        ):
            self.assertTrue(callable(getattr(PAL, helper)))

        for helper in (
            "_upscale_and_denoise",
            "_rescue_ai_erased_features",
            "_build_background_mask",
            "_suppress_ai_hallucinations",
            "_refine_soft_alpha_mask",
        ):
            self.assertTrue(callable(getattr(SEG, helper)))

    def test_phase12_transitive_seam_protects_cel_shade_consolidation(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path stroke="SEAM:#dd9b5c:#ebab6a" fill="none" d="M0 0L10 0"/>'
            '<path fill="#e8a96a" d="M0 0"/>'
            '<path fill="#ebab6a" d="M1 0"/>'
            '<path fill="#dd9b5c" d="M2 0"/>'
            '<path fill="#e9aa6b" d="M3 0"/>'
            '</svg>'
        )
        regions = [
            ("#e8a96a", 30000),
            ("#ebab6a", 26000),
            ("#dd9b5c", 14700),
            ("#e9aa6b", 5000),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#ebab6a"], "#e8a96a", f"Expected #ebab6a to merge into #e8a96a: {cmap}")
        self.assertEqual(cmap["#e9aa6b"], "#e8a96a", f"Expected unseamed #e9aa6b to merge into #e8a96a: {cmap}")
        self.assertNotEqual(cmap["#dd9b5c"], "#e8a96a", f"Transitive seam-protected #dd9b5c collapsed into #e8a96a: {cmap}")

    def test_phase12_large_darker_crimson_not_washed_by_tail_consolidation(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
            '<path fill="#f25b34" d="M0 0"/>'
            '<path fill="#e04827" d="M1 0"/>'
            '<path fill="#c8500e" d="M2 0"/>'
            '<path fill="#c55f26" d="M3 0"/>'
            '</svg>'
        )
        regions = [
            ("#f25b34", 30000),
            ("#e04827", 4621),
            ("#c8500e", 15000),
            ("#c55f26", 2000),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#e04827"], "#e04827", f"Large darker crimson #e04827 washed out into #f25b34: {cmap}")
        self.assertEqual(cmap["#c55f26"], "#c8500e", f"Small low-dL tail #c55f26 failed to consolidate: {cmap}")

    def test_phase12_absorb_halos_preserves_thin_dark_outline_and_solid_dark_fill(self) -> None:
        from . import region_cleanup as RC

        # Synthetic 4x grid (240x160):
        # Region 2: cream fill (#f8ecd1)
        # Region 1: large dark-maroon body fill (#2a171c, lum~30.8, area1~120)
        # Region 0: thin darker outline (#110808, lum~10.7, area1~15.7, thick1~0.50) bordering Region 1
        # Region 4: large black outline (#110808, area1~160)
        # Region 3: compact thick chromatic dark-maroon fill (#341417, 28x28 4x-px -> area1=49) inside Region 4
        # Region 5: thin low-chroma olive AA blotch (#2c2b24) bordering Region 4
        L = np.full((160, 240), -1, np.int32)
        L[10:150, 10:115] = 2
        L[25:85, 30:70] = 1
        L[25:85, 26:30] = 0   # thin 4x60 = 240 4x-px (area1=15.0, thick1=0.47) darker outline touching Region 1 (60px)
        L[20:100, 130:220] = 4
        L[36:64, 150:178] = 3  # compact 28x28 = 784 4x-px (area1=49) dark-maroon fill inside Region 4
        L[72:76, 150:200] = 5  # thin 4x50 = 200 4x-px (area1=12.5) olive blotch inside Region 4

        cols = {
            0: (17.0, 8.0, 8.0),
            1: (42.0, 23.0, 28.0),
            2: (248.0, 236.0, 209.0),
            3: (52.0, 20.0, 23.0),
            4: (17.0, 8.0, 8.0),
            5: (44.0, 43.0, 36.0),
        }
        den = np.full((160, 240, 3), 255, np.uint8)
        for rid, rgb in cols.items():
            den[L == rid] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))

        L_out, cols_out = RC.absorb_halos(L, cols, den, S=4)
        self.assertGreater(int((L_out == 0).sum()), 150, "Thin dark outline #110808 was swallowed by #2a171c!")
        self.assertGreater(int((L_out == 3).sum()), 500, "Compact chromatic dark fill #341417 was swallowed by outline!")
        self.assertEqual(int((L_out == 5).sum()), 0, f"Low-chroma AA blotch #2c2b24 should be absorbed! cols={cols_out}")

    def test_phase12_compact_chromatic_dark_fill_survives_palette_dedup(self) -> None:
        from . import palette as PAL

        den = np.full((120, 120, 3), 255, np.uint8)
        # Thin dark outline (#150b0c, L~3.9) + fill + compact 26x26 chromatic dark-maroon fill (#281112, BGR=(18,17,40), L~8.1, ch~12.6)
        den[12:108, 12:108] = (12, 11, 21)     # #150b0c dark outline (BGR)
        den[17:103, 17:103] = (68, 118, 239)   # #ef7644 fill (BGR)
        den[45:71, 45:71] = (18, 17, 40)       # compact chromatic dark fill (fc=676 < 1200, L~8.1, ch~12.6)

        lab = PAL.bgr_to_lab_f32(den)
        flat_core = np.zeros((120, 120), dtype=bool)
        flat_core[13:107, 13:107] = True

        m_fill = (den[:, :, 2] == 40) & (den[:, :, 0] == 18)
        m_out = (den[:, :, 2] == 21) & (den[:, :, 0] == 12)
        self.assertTrue(
            PAL._detect_solid_dark_fill(lab, flat_core, m_fill, True),
            "Compact high-chroma dark fill (676 px) should be protected as solid dark fill",
        )
        self.assertFalse(
            PAL._detect_solid_dark_fill(lab, flat_core, m_out, True),
            "Thin low-chroma dark outline must NOT be marked as solid dark fill",
        )

        seed_lbl = np.full((120, 120), -1, np.int32)
        seed_lbl[m_out] = 0
        seed_lbl[m_fill] = 1
        pal_bgr = np.array([[12.0, 11.0, 21.0], [18.0, 17.0, 40.0]], dtype=np.float32)
        pal_lab = np.array([lab[m_out][0], lab[m_fill][0]], dtype=np.float32)
        cnt_l = np.array([int(m_out.sum()), int(m_fill.sum())], dtype=np.int32)
        is_sd = [
            PAL._detect_solid_dark_fill(lab, flat_core, m_out, True),
            PAL._detect_solid_dark_fill(lab, flat_core, m_fill, True),
        ]
        _, pal_dedup = PAL._dedup_palette_clusters(
            den, lab, flat_core, seed_lbl, pal_bgr, pal_lab, cnt_l, is_sd, 8.0, 15.5, True, den.copy()
        )
        self.assertEqual(len(pal_dedup), 2, f"Compact chromatic dark fill collapsed into outline during dedup: {pal_dedup}")

    def test_phase13_sheet_palette_protects_medium_body_fill_and_guards_crimson_hue(self) -> None:
        from . import palette as PAL

        den = np.full((140, 140, 3), 255, np.uint8)
        mask = np.zeros((140, 140), dtype=bool)
        den[10:130, 10:130] = (12, 11, 21)         # dark outline (BGR)
        mask[10:130, 10:130] = True
        den[16:104, 16:104] = (52, 134, 224)       # ~7744 4x-px medium body fill (>= 4800, protected pre-unmix)
        den[84:124, 84:124] = (39, 72, 224)        # ~1600 4x-px deep crimson #e04827 (red/orange hue guard)
        den[18:54, 86:122] = (72, 206, 126)        # ~1296 4x-px drifted green accent (< 2000, snaps cleanly)

        lab = PAL.bgr_to_lab_f32(den)
        flat_core = np.zeros((140, 140), dtype=bool)
        flat_core[12:128, 12:128] = True
        ridge = np.zeros((140, 140), dtype=bool)

        sh_bgr = np.array([
            [48.0, 138.0, 232.0],   # sh_orange (close to protected >=4800 body fill)
            [38.0, 112.0, 238.0],   # orange-red >8.5 deg hue away from deep crimson
            [68.0, 203.0, 121.0],   # sh_green (close to <2000 green accent)
        ], dtype=np.float32)
        sh_lab = PAL.bgr_to_lab_f32(sh_bgr.reshape(-1, 1, 3).astype(np.uint8)).reshape(-1, 3)

        _, pal_bgr = PAL.build_adaptive_palette(
            den, lab, flat_core, ridge, merge_de=8.0, dark_de=15.5, comp_de=10.0, comp_min=14,
            is_ai=True, mask=mask, raw_4x=den.copy(), sheet_palette=(sh_bgr, sh_lab),
        )
        d_orange_orig = float(np.linalg.norm(pal_bgr.astype(np.float32) - np.array([52.0, 134.0, 224.0]), axis=1).min())
        self.assertLessEqual(d_orange_orig, 2.0, f"Medium body fill (>=4800 px) drifted prematurely: {pal_bgr.tolist()}")
        d_crim = float(np.linalg.norm(pal_bgr.astype(np.float32) - np.array([39.0, 72.0, 224.0]), axis=1).min())
        self.assertLessEqual(d_crim, 3.0, f"Deep crimson drifted across >8.5deg hue guard: {pal_bgr.tolist()}")
        d_green_sh = float(np.linalg.norm(pal_bgr.astype(np.float32) - sh_bgr[2], axis=1).min())
        self.assertLessEqual(d_green_sh, 2.5, f"Small drifted accent (<2000 px) failed to snap to sh_green: {pal_bgr.tolist()}")

    def test_phase12a_cross_icon_stray_consolidation_merges_strays_preserves_seams_and_same_icon(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#fa5361" d="M0 0"/><path fill="#a6e773" d="M1 0"/><path fill="#e8a96a" d="M2 0"/></g>'
            '<g id="icon-02"><path fill="#fa5361" d="M0 0"/><path fill="#413545" d="M1 0"/><path fill="#e8a96a" d="M2 0"/><path fill="#d06270" d="M3 0"/></g>'
            '<g id="icon-03"><path fill="#fa5361" d="M0 0"/><path fill="#413545" d="M1 0"/><path fill="#8a45b0" d="M2 0"/><path fill="#a460d0" d="M3 0"/></g>'
            '<g id="icon-04"><path fill="#a6e773" d="M0 0"/><path fill="#44283a" d="M1 0"/></g>'
            '<g id="icon-05"><path fill="#a6e773" d="M0 0"/><path fill="#e8a96a" d="M1 0"/><path fill="#dd9b5c" d="M2 0"/><path stroke="SEAM:#dd9b5c:#e8a96a" fill="none" d="M0 0L5 0"/></g>'
            '<g id="icon-06"><path fill="#413545" d="M0 0"/><path fill="#b7f864" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#8a45b0", 50000),
            ("#e8a96a", 25000),
            ("#fa5361", 20000),
            ("#a6e773", 18000),
            ("#413545", 18000),
            ("#44283a", 6000),
            ("#d06270", 6000),
            ("#a460d0", 2500),
            ("#dd9b5c", 2500),
            ("#b7f864", 1400),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#b7f864"], "#a6e773", f"Cross-icon small stray #b7f864 failed to merge: {cmap}")
        self.assertEqual(cmap["#44283a"], "#413545", f"Cross-icon medium drift #44283a failed to merge: {cmap}")
        self.assertEqual(cmap["#d06270"], "#d06270", f"Same-icon distinct fill #d06270 was collapsed: {cmap}")
        self.assertEqual(cmap["#a460d0"], "#a460d0", f"Same-icon small accent #a460d0 was collapsed: {cmap}")
        self.assertEqual(cmap["#dd9b5c"], "#dd9b5c", f"Seam-separated shade #dd9b5c was collapsed: {cmap}")

    def test_phase12a_single_icon_svg_skips_multi_icon_stray_pass(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="120" height="120">'
            '<path fill="#a6e773" d="M0 0"/>'
            '<path fill="#b7f864" d="M1 0"/>'
            '</svg>'
        )
        regions = [("#a6e773", 18000), ("#b7f864", 1400)]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#b7f864"], "#b7f864", f"Single-icon SVG should skip multi-icon stray pass: {cmap}")

    def test_phase14_reproject_seeds_and_dark_outline_protection(self) -> None:
        from . import palette as PAL
        from . import unmix as UX

        H, W = 120, 120
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[8:112, 8:112] = True

        # Palette: 0 = warm dark outline #180404, 1 = dark brown #4c1f18, 2 = bright yellow #ffcc11
        bgr_ink = (4, 4, 24)
        bgr_brown = (24, 31, 76)
        bgr_yellow = (17, 204, 255)
        bgr_border = (8, 11, 40)  # #280b08, Y=19.3 (warm dark-outline edge)

        # Paint outline, brown region, and yellow region separated by dark outline + narrow dark pinch
        den[8:112, 8:112] = bgr_ink
        den[16:54, 16:104] = bgr_brown
        den[64:104, 16:104] = bgr_yellow
        # Stolen outline border strip inside outline (y=54..58) and unseeded pinch gap (y=58..64, x=48..72)
        den[54:64, 16:104] = bgr_border

        seed_lbl = np.full((H, W), -1, dtype=np.int32)
        seed_lbl[8:54, 8:16] = 0
        seed_lbl[8:54, 104:112] = 0
        seed_lbl[64:112, 8:16] = 0
        seed_lbl[64:112, 104:112] = 0
        seed_lbl[104:112, 16:104] = 0
        seed_lbl[58:64, 16:48] = 0
        seed_lbl[58:64, 72:104] = 0
        # Brown interior + intentionally stale outline border seeds (y=54..58 mis-seeded to brown=1)
        seed_lbl[16:58, 16:104] = 1
        # Yellow interior
        seed_lbl[64:104, 16:104] = 2
        # Unseeded dark pinch gap at y=58..64, x=48..72 stays -1

        pal_bgr = np.array([bgr_ink, bgr_brown, bgr_yellow], dtype=np.uint8)
        lab = PAL.bgr_to_lab_f32(den)

        fixed_seed = PAL._reproject_seeds_to_palette(den, lab, seed_lbl, pal_bgr, is_ai=True)
        border_m = np.zeros((H, W), dtype=bool)
        border_m[54:58, 20:100] = True
        restored_frac = float((fixed_seed[border_m] == 0).mean())
        self.assertGreater(restored_frac, 0.95, f"Expected >95% border seeds restored to ink, got {restored_frac:.3f}")

        # Verify dark brown interior remains brown
        self.assertGreater(float((fixed_seed[20:50, 20:100] == 1).mean()), 0.98)

        L = UX.unmix_edges(den, mask, fixed_seed, pal_bgr, smooth_sigma=0.5)
        pinch_m = np.zeros((H, W), dtype=bool)
        pinch_m[58:63, 48:72] = True
        pinch_ink_frac = float((L[pinch_m] == 0).mean())
        self.assertGreater(pinch_ink_frac, 0.95, f"Expected >95% pinch outline rescued to ink, got {pinch_ink_frac:.3f}")
        self.assertGreater(float((L[20:50, 20:100] == 1).mean()), 0.98)

    def test_phase14_straight_wall_locking_with_jitter_preserves_circles(self) -> None:
        from . import curve_solver as CS
        from . import planar as PL

        S = 4.0
        # 26*S straight tilted wall (~8 deg) with localized 0.27*S raster wobble (zero mean sagitta, RMS < 0.145*S)
        n_pts = 53
        ang = np.radians(8.0)
        u_vec = np.array([np.cos(ang), np.sin(ang)])
        n_vec = np.array([-np.sin(ang), np.cos(ang)])
        ts = np.linspace(0.0, 26.0 * S, n_pts)
        wobble = np.zeros(n_pts, dtype=np.float64)
        for k in (10, 26, 40):
            wobble[k] = 0.27 * S * (1.0 if k != 26 else -1.0)
        pts_straight = ts[:, None] * u_vec[None, :] + wobble[:, None] * n_vec[None, :]

        segs_line = PL.fit_chain(
            pts_straight, err=0.95, smooth=24, max_dev=1.4, S=S, fair=False, mdl_solver=True, line_tol=0.08, arc_tol=0.12
        )
        self.assertEqual(len(segs_line), 1, f"Expected jittered straight wall to lock to 1 line segment, got {len(segs_line)}")
        c = segs_line[0]
        ch = c[3] - c[0]
        chL = float(np.hypot(ch[0], ch[1]))
        nn = np.array([-ch[1], ch[0]]) / chL
        perp_dev = max(abs(float((c[1] - c[0]) @ nn)), abs(float((c[2] - c[0]) @ nn)))
        self.assertLess(perp_dev, 0.08 * S, f"Locked segment not straight: perp_dev={perp_dev:.3f}")

        # _scan_locked_straight_runs on 12*S straight run with localized 0.16*S bump before a curved end
        n_s = 25
        run_pts = np.column_stack([np.linspace(0.0, 12.0 * S, n_s), np.zeros(n_s)])
        run_pts[12, 1] = 0.16 * S
        a_end = np.linspace(-0.5 * np.pi, 0.0, 14)[1:]
        r_end = 4.0 * S
        curve_end = np.column_stack([12.0 * S + r_end * np.cos(a_end), r_end + r_end * np.sin(a_end)])
        poly = np.vstack([run_pts, curve_end])
        runs = CS._scan_locked_straight_runs(poly, S=S, closed_loop=False)
        self.assertGreaterEqual(len(runs), 1, f"Expected _scan_locked_straight_runs to detect 12*S run with 0.16*S bump")

        # Smooth circular arc of radius 20*S spanning 50 deg (~17.5*S): must NOT flatten to a line!
        R_arc = 20.0 * S
        angs = np.linspace(-np.radians(25.0), np.radians(25.0), 36)
        pts_arc = np.column_stack([R_arc * np.cos(angs), R_arc * np.sin(angs)])
        segs_arc = PL.fit_chain(
            pts_arc, err=0.95, smooth=24, max_dev=1.4, S=S, fair=False, mdl_solver=True, line_tol=0.08, arc_tol=0.12
        )
        mid_pts = np.vstack([
            ((1 - t) ** 3) * s[0] + 3 * ((1 - t) ** 2) * t * s[1] + 3 * (1 - t) * (t ** 2) * s[2] + (t ** 3) * s[3]
            for s in segs_arc for t in np.linspace(0.0, 1.0, 17)
        ])
        rad_err = float(np.max(np.abs(np.hypot(mid_pts[:, 0], mid_pts[:, 1]) - R_arc)))
        self.assertLess(rad_err, 0.15 * S, f"Smooth circular arc flattened/distorted: rad_err={rad_err:.3f}")

    def test_phase14_region_colors_snaps_minor_same_hue_panel_drift(self) -> None:
        from . import region_cleanup as RC

        Lc = np.full((120, 120), -1, dtype=np.int32)
        den = np.full((120, 120, 3), 255, dtype=np.uint8)
        # Palette 0 = tan #d6863d -> BGR (61, 134, 214)
        pal_bgr = np.array([[61, 134, 214]], dtype=np.uint8)

        # Region 0: same-hue slight drift #c97a35 -> BGR (53, 122, 201), d_rgb ~ 19.4, dL < 4.5, dh < 3 deg
        Lc[10:50, 10:110] = 0
        den[10:50, 10:110] = (53, 122, 201)

        # Region 1: genuine darker shade #b05e1e -> BGR (30, 94, 176), d_rgb ~ 62.6, dL > 10
        Lc[60:100, 10:110] = 1
        den[60:100, 10:110] = (30, 94, 176)

        parent = {0: 0, 1: 0}
        cols = RC.region_colors(Lc, parent, den, pal_bgr, snap_tol=16.0)
        # Region 0 should snap to palette RGB [214, 134, 61]
        self.assertLess(float(np.linalg.norm(cols[0] - np.array([214.0, 134.0, 61.0]))), 1.5, f"Same-hue minor panel drift failed to snap: {cols[0]}")
        # Region 1 should preserve genuine darker shade RGB [176, 94, 30]
        self.assertLess(float(np.linalg.norm(cols[1] - np.array([176.0, 94.0, 30.0]))), 1.5, f"Genuine darker shade was wrongly snapped: {cols[1]}")

    def test_phase14b_collinear_midtone_bar_meeting_outline_no_concave_bite_or_foot(self) -> None:
        from . import unmix as UX

        H, W = 100, 100
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.zeros((H, W), dtype=bool)
        mask[5:95, 5:95] = True

        # Exact Candy #13 collinear 3-tone palette: 0=#733823, 1=#522419, 2=#1e0706
        pal_bgr = np.array([[35, 56, 115], [25, 36, 82], [6, 7, 30]], dtype=np.uint8)

        seed_lbl = np.full((H, W), -1, dtype=np.int32)
        seed_lbl[10:70, 10:42] = 0
        seed_lbl[10:70, 56:90] = 0
        seed_lbl[10:68, 44:54] = 1   # dark-brown vertical leg
        seed_lbl[74:92, 10:90] = 2   # black outline below

        den[10:70, 10:44] = pal_bgr[0]
        den[10:70, 54:90] = pal_bgr[0]
        den[10:68, 44:54] = (29, 42, 96)   # slightly warm vertical leg interior (d_lm=15.7, d_bd=3.4)
        den[68:70, 44:54] = (29, 42, 96)
        den[74:92, 10:90] = pal_bgr[2]
        # 50/50 linear AA strip between 0 and 2 outside the leg (plus leg transition at x=44..54)
        den[70:74, 10:44] = (20, 31, 72)
        den[70:74, 54:90] = (20, 31, 72)
        den[70:74, 44:54] = (25, 36, 82)

        L = UX.unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.5)

        leg_frac = float((L[56:68, 46:52] == 1).mean())
        self.assertGreaterEqual(leg_frac, 0.98, f"Collinear corridor chewed concave bite out of dark-brown bar: leg_frac={leg_frac:.3f}")

        aa_foot_left = int((L[70:74, 15:38] == 1).sum())
        aa_foot_right = int((L[70:74, 60:85] == 1).sum())
        self.assertEqual(aa_foot_left + aa_foot_right, 0, f"Linear 0/2 AA hijacked onto collinear midtone bar (foot flare): left={aa_foot_left}, right={aa_foot_right}")

    def test_phase15_narrow_bright_ridge_gap_between_midtone_and_dark_outline(self) -> None:
        from . import unmix as UX

        H, W = 80, 100
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        mask = np.ones((H, W), dtype=bool)

        # Collinear 3-tone Candy #13 palette (BGR): 0=medium brown, 1=dark brown, 2=dark outline
        pal_bgr = np.array([[35, 56, 116], [22, 36, 83], [10, 6, 36]], dtype=np.uint8)

        seed_lbl = np.full((H, W), -1, dtype=np.int32)
        seed_lbl[:, 0:30] = 0
        seed_lbl[:, 30:64] = 1
        seed_lbl[:, 67:100] = 2

        den[:, 0:30] = pal_bgr[0]
        den[:, 30:64] = pal_bgr[1]
        den[:, 67:100] = pal_bgr[2]
        den[:, 64:67] = (16, 22, 60)

        # Top half (y=5..45): bevel (23,33,78) + attenuated bright ridge gap (27,46,94) at x=54..64
        den[5:45, 30:54] = (23, 33, 78)
        den[5:45, 54:64] = (27, 46, 94)

        # Bottom half (y=50..78): solid dark-brown bevel directly touching outline (NO bright ridge)
        den[50:78, 30:64] = pal_bgr[1]

        L = UX.unmix_edges(den, mask, seed_lbl, pal_bgr, smooth_sigma=0.50)

        ridge_rescued = float((L[15:35, 56:62] == 0).mean())
        self.assertGreaterEqual(ridge_rescued, 0.80, f"Narrow bright ridge gap not rescued to midtone: rescued={ridge_rescued:.3f}")

        ctrl_kept = float((L[60:75, 40:62] == 1).mean())
        self.assertGreaterEqual(ctrl_kept, 0.95, f"Control dark bevel was falsely altered: kept={ctrl_kept:.3f}")

    def test_phase16a_snap_hv_caps_endpoint_shift_on_long_tilted_line(self) -> None:
        from . import curve_solver as CS

        S = 4.0
        # Seg 1 is 78px tall tilted 1.50 deg (dx = 2.04px -> endpoint shift would be 1.02px > max_shift 0.30px)
        dx_tilt = 2.04 * S
        L_y = 78.0 * S
        p0 = np.array([20.0 * S, 10.0 * S])
        p1 = np.array([100.0 * S, 10.0 * S])
        p2 = np.array([100.0 * S + dx_tilt, 10.0 * S + L_y])
        p3 = np.array([20.0 * S, 10.0 * S + L_y])

        def _line(a, b):
            d = b - a
            return np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64)

        closed_segs = [_line(p0, p1), _line(p1, p2), _line(p2, p3), _line(p3, p0)]
        snapped_c = CS.snap_hv_closed_segs(closed_segs, S=S, angle_deg=1.8, min_len=3.5, line_tol=0.16)
        self.assertGreater(abs(float(snapped_c[1][3, 0] - snapped_c[1][0, 0])), 1.5 * S,
                           f"Long 1.5deg tilted wall was over-snapped (>1px shift): {snapped_c[1]}")

        open_segs = [_line(p0, p1), _line(p1, p2), _line(p2, p3)]
        snapped_o = CS.snap_hv_open_segs(open_segs, S=S, angle_deg=1.8, min_len=3.5, line_tol=0.16)
        self.assertGreater(abs(float(snapped_o[1][3, 0] - snapped_o[1][0, 0])), 1.5 * S,
                           f"Open 1.5deg tilted wall was over-snapped: {snapped_o[1]}")

        # Genuinely near-vertical wall (dx = 0.35px -> 0.175px shift <= 0.30) must still snap cleanly
        p2_nv = np.array([100.0 * S + 0.35 * S, 10.0 * S + L_y])
        closed_nv = [_line(p0, p1), _line(p1, p2_nv), _line(p2_nv, p3), _line(p3, p0)]
        snapped_nv = CS.snap_hv_closed_segs(closed_nv, S=S, angle_deg=1.8, min_len=3.5, line_tol=0.16)
        self.assertLess(abs(float(snapped_nv[1][3, 0] - snapped_nv[1][0, 0])), 1e-4,
                        f"Near-vertical wall (0.175px shift) failed to snap: {snapped_nv[1]}")

        # _snap_run_axis_and_endpoints: cantilevered 78px run tilted 1.15deg (dx=1.57px > max_shift 0.30) must NOT snap
        Q_tilt = np.vstack([
            np.column_stack([np.linspace(100.0 * S, 100.0 * S + 1.57 * S, 40), np.linspace(10.0 * S, 88.0 * S, 40)]),
            np.array([[105.0 * S, 89.0 * S], [110.0 * S, 89.0 * S]]),
        ])
        u_t = (Q_tilt[39] - Q_tilt[0]) / np.hypot(*(Q_tilt[39] - Q_tilt[0]))
        sn_tilt = CS._snap_run_axis_and_endpoints([(0, 39, Q_tilt[0], u_t)], Q_tilt, closed_loop=False, S=S)
        self.assertGreater(abs(float(sn_tilt[0][3][0] - sn_tilt[0][2][0])), 1.2 * S,
                           f"_snap_run_axis_and_endpoints over-snapped 1.57px tilted run: {sn_tilt[0]}")
        Q_nv = np.vstack([
            np.column_stack([np.linspace(100.0 * S, 100.0 * S + 0.15 * S, 40), np.linspace(10.0 * S, 88.0 * S, 40)]),
            np.array([[105.0 * S, 89.0 * S], [110.0 * S, 89.0 * S]]),
        ])
        u_nv = (Q_nv[39] - Q_nv[0]) / np.hypot(*(Q_nv[39] - Q_nv[0]))
        sn_nv = CS._snap_run_axis_and_endpoints([(0, 39, Q_nv[0], u_nv)], Q_nv, closed_loop=False, S=S)
        self.assertLess(abs(float(sn_nv[0][3][0] - sn_nv[0][2][0])), 1e-4,
                        f"_snap_run_axis_and_endpoints failed to snap 0.15px run: {sn_nv[0]}")

    def test_phase16a_rescue_ai_erased_chromatic_cream_fill(self) -> None:
        from . import segment as SEG

        crop = np.full((48, 60, 3), 255, dtype=np.uint8)
        crop[10:38, 10:50] = (12, 11, 18)          # dark outline ring (med >= 65)
        crop[16:32, 16:25] = (210, 247, 254)      # enclosed cream tooth (area=2304 < 3500)
        crop[16:32, 35:44] = (255, 255, 255)      # genuine enclosed pure-white hole (area=2304 < 3500, d_ext=24<=28)

        raw_cub = cv2.resize(crop, (240, 192), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        den = cv2.resize(crop, (240, 192), interpolation=cv2.INTER_NEAREST)
        den[16 * 4:32 * 4, 16 * 4:25 * 4] = (254, 255, 255)  # simulate AI bleaching cream tooth to pure white
        diff = (255 - den.min(axis=2)).astype(np.int32)
        med = int(np.median(diff[diff > 14]))
        self.assertGreaterEqual(med, 65)

        bg = SEG._build_background_mask(den, diff, med, 14, raw_cub=raw_cub)
        tooth_bg = bg[18 * 4:30 * 4, 18 * 4:23 * 4]
        self.assertFalse(bool(tooth_bg.any()), "AI-bleached cream tooth was falsely punched as white background hole!")
        tooth_den = den[18 * 4:30 * 4, 18 * 4:23 * 4]
        self.assertLess(int(tooth_den[:, :, 0].mean()), 220, f"Cream tooth color not restored in den: {tooth_den.mean(axis=(0,1))}")
        white_hole_bg = bg[18 * 4:30 * 4, 37 * 4:42 * 4]
        self.assertTrue(bool(white_hole_bg.all()), "Genuine enclosed white hole failed to be marked as background!")

    def test_phase16a_color_consolidate_guards_pastel_pink_from_neon_red(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#f95360" d="M0 0h10v10z"/></g>'
            '<g id="icon-02"><path fill="#e97a73" d="M20 0h10v10z"/></g>'
            '<g id="icon-03"><path fill="#a6e773" d="M40 0h10v10z"/></g>'
            '<g id="icon-04"><path fill="#413545" d="M60 0h10v10z"/></g>'
            '</svg>'
        )
        regions = [
            ("#f95360", 25000),
            ("#a6e773", 18000),
            ("#413545", 15000),
            ("#e97a73", 1500),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#e97a73"], "#e97a73", f"Pastel pink #e97a73 collapsed into neon red #f95360: {cmap}")

    def test_phase16b_absorb_halos_fixes_misassigned_aa_rib_and_multi_neighbor_bridge(self) -> None:
        from . import region_cleanup as RC

        H, W = 120, 260
        L = np.full((H, W), -1, dtype=np.int32)
        den = np.full((H, W, 3), 255, dtype=np.uint8)

        # Case 1 (Chars #06 rid=88): thin region 2 with wrong orange col (250,192,105) but muddy AA den pixels
        L[10:110, 10:80] = 0     # cream (249, 236, 197)
        L[10:110, 42:62] = 1     # dark outline (18, 11, 12)
        L[30:66, 39:42] = 2      # 3x36 = 108 4x-px (area1=6.75, thick1<1.0) between 0 (left) and 1 (right)

        # Case 2 (Chars #19 rid=34): thin muddy brown 3 between black 4 (top/ends) and TWO similar yellows 5 & 6 (bottom)
        L[10:110, 95:175] = 4    # dark outline (31, 11, 6)
        L[44:105, 100:135] = 5   # yellow 1 (253, 188, 88)
        L[44:105, 135:170] = 6   # yellow 2 (255, 205, 87)
        L[40:44, 105:145] = 3    # 4x40 = 160 4x-px (area1=10.0, thick1<1.0) bridging 4, 5, 6 (no single pair >=74%!)

        # Control Case: genuine orange jewel 7 between cream 0 and dark 1 whose den MATCHES cols[7]
        L[10:110, 190:250] = 0
        L[10:110, 222:245] = 1
        L[30:66, 219:222] = 7    # 3x36 = 108 4x-px, same geometry as Case 1, but den == orange!

        cols = {
            0: (249.0, 236.0, 197.0),
            1: (18.0, 11.0, 12.0),
            2: (250.0, 192.0, 105.0),
            3: (117.0, 65.0, 37.0),
            4: (31.0, 11.0, 6.0),
            5: (253.0, 188.0, 88.0),
            6: (255.0, 205.0, 87.0),
            7: (250.0, 192.0, 105.0),
        }
        for rid, rgb in cols.items():
            den[L == rid] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))

        # Override den inside Case 1 (2) with muddy brown AA + faded dark rib, and Case 2 (3) with dark-yellow AA
        den[30:50, 39:42] = (77, 130, 163)   # BGR for muddy brown RGB(163, 130, 77)
        den[50:66, 39:42] = (26, 35, 50)     # BGR for faded dark rib RGB(50, 35, 26)
        den[40:44, 105:145] = (35, 80, 116)  # BGR for dark-yellow AA RGB(116, 80, 35)

        L_out, cols_out = RC.absorb_halos(L, cols, den, S=4)
        c_lbl, k_lbl = int(L_out[20, 20]), int(L_out[20, 50])
        c1_vals = set(np.unique(L_out[30:66, 39:42]).tolist())
        self.assertTrue(c1_vals <= {c_lbl, k_lbl}, f"Misassigned orange AA rib (Case 1) not dissolved into cream/black: {c1_vals}, {cols_out}")
        self.assertIn(k_lbl, c1_vals, "Faded dark rib pixels in Case 1 did not reconnect into dark outline!")

        k2_lbl, y1_lbl, y2_lbl = int(L_out[20, 120]), int(L_out[60, 120]), int(L_out[60, 145])
        c2_vals = set(np.unique(L_out[40:44, 105:145]).tolist())
        self.assertTrue(c2_vals <= {k2_lbl, y1_lbl, y2_lbl}, f"Multi-neighbor yellow/black AA bridge (Case 2) not dissolved: {c2_vals}, {cols_out}")

        ctrl_lbl = int(L_out[40, 220])
        self.assertNotIn(ctrl_lbl, (int(L_out[20, 200]), int(L_out[20, 230])), "Genuine orange jewel accent (Control) was falsely absorbed!")
        self.assertGreater(int((L_out[30:66, 219:222] == ctrl_lbl).sum()), 80, "Genuine orange jewel shrunk unexpectedly!")

    def test_phase17_merge_similar_and_absorb_halos_preserve_skeleton_dark_body_fill(self) -> None:
        from . import region_cleanup as RC

        # Synthetic 4x label map modeling Skeleton Cat (#36):
        # 0: black outline ink RGB(14, 7, 17)
        # 1: narrow dark transition RGB(25, 19, 37)
        # 2: large dark purple-grey body fill RGB(45, 43, 57), area1=600
        # 3: small rib-gap strip RGB(45, 43, 57), area1=18 bordering black ink
        # 4: cream rib bone RGB(249, 235, 208)
        L = np.full((160, 200), -1, dtype=np.int32)
        L[10:150, 10:190] = 0
        L[20:140, 20:140] = 2
        L[20:140, 20:26] = 1
        L[30:130, 146:152] = 3  # 6x100 = 600 4x-px -> area1=37.5, thick1=2.8? Make 4x72=288 -> area1=18, thick1=1.8
        L[30:130, 146:152] = 0
        L[30:102, 148:152] = 3  # 4x72 = 288 4x-px (area1=18) strip inside black outline
        L[40:120, 60:72] = 4

        cols = {
            0: (14.0, 7.0, 17.0),
            1: (25.0, 19.0, 37.0),
            2: (45.0, 43.0, 57.0),
            3: (45.0, 43.0, 57.0),
            4: (249.0, 235.0, 208.0),
        }
        den = np.full((160, 200, 3), 255, dtype=np.uint8)
        for rid, rgb in cols.items():
            den[L == rid] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))

        L_h, cols_h = RC.absorb_halos(L, cols, den, S=4)
        L_m, cols_m = RC.merge_similar(L_h, cols_h, 13.0)

        body_id = int(L_m[80, 100])
        ink_id = int(L_m[12, 12])
        self.assertNotEqual(body_id, ink_id, f"Dark purple-grey body fill collapsed into black outline! cols={cols_m}")
        self.assertGreater(float(cols_m[body_id][2]), 40.0, f"Dark purple-grey body fill darkened to {cols_m[body_id]}")
        strip_id = int(L_m[65, 150])
        self.assertNotEqual(strip_id, ink_id, f"Rib-gap dark purple-grey strip swallowed by black outline! cols={cols_m}")

    def test_phase17_refine_chains_1x_coverage_trims_onnx_thickened_thin_line(self) -> None:
        from . import topology as TOP

        # 1x raw image: 2px crisp dark line at x=19..21 on cream background (right=dark, left=cream when walking +y)
        raw_crop = np.full((40, 40, 3), (215, 240, 250), dtype=np.uint8)  # BGR cream RGB(250,240,215)
        raw_crop[:, 19:21] = (12, 10, 15)  # crisp 2px dark line
        # 4x chain placed 0.45 1x-px too wide on the right (at x_1x = 21.45 instead of 21.0; pad=0)
        x4 = 21.45 * 4.0
        pts = np.column_stack([np.full(20, x4), np.linspace(20.0, 140.0, 20)])
        chains = [dict(v=list(range(20)), pts=pts, left=1, right=0, closed=False)]
        pal_rgb = [(15.0, 10.0, 12.0), (250.0, 240.0, 215.0)]
        TOP.refine_chains_1x_coverage(chains, pal_rgb, raw_crop, pad=0, S=4)
        mid_x_1x = float(chains[0]['pts'][5:15, 0].mean()) / 4.0
        self.assertLess(mid_x_1x, 21.25, f"Thickened thin-line edge failed to pull back toward 21.0: got {mid_x_1x:.4f}")

    def test_phase17_fit_loop_preserves_frank_stitch_ticks_and_spider_spikes(self) -> None:
        from . import planar as PL
        from . import bezier_fit as BF

        # Synthetic 4x closed contour modeling post-subpixel_refine_chains thin stitch bar
        # (half-width=0.5 1x-px, 3 beveled cross-ticks protruding +-0.9 1x-px -> +-3.6 4x-px).
        pts_1x = [
            (0.0, -0.5), (3.3, -0.5), (4.0, -1.4), (5.0, -1.4), (5.7, -0.5),
            (8.3, -0.5), (9.0, -1.4), (10.0, -1.4), (10.7, -0.5),
            (13.3, -0.5), (14.0, -1.4), (15.0, -1.4), (15.7, -0.5), (18.0, -0.5),
            (18.0, 0.5), (15.7, 0.5), (15.0, 1.4), (14.0, 1.4), (13.3, 0.5),
            (10.7, 0.5), (10.0, 1.4), (9.0, 1.4), (8.3, 0.5),
            (5.7, 0.5), (5.0, 1.4), (4.0, 1.4), (3.3, 0.5), (0.0, 0.5), (0.0, -0.5),
        ]
        # Resample densely at 1.0 4x-px step and apply subpixel_refine_chains 0.25/0.5/0.25 smoothing
        P_4x = np.array(pts_1x, dtype=np.float64) * 4.0
        dense = []
        for a, b in zip(P_4x[:-1], P_4x[1:]):
            n_s = max(2, int(round(np.hypot(*(b - a)))))
            ts = np.linspace(0.0, 1.0, n_s, endpoint=False)[:, None]
            dense.append(a[None, :] + ts * (b - a)[None, :])
        Q_d = np.vstack(dense)
        for _ in range(2):
            Q_d = 0.5 * Q_d + 0.25 * (np.roll(Q_d, 1, axis=0) + np.roll(Q_d, -1, axis=0))
        pts_dense = np.vstack([Q_d, Q_d[:1]])

        segs = PL.fit_loop(pts_dense, err=0.95, smooth=24, max_dev=1.4, fair=False, S=4, mdl_solver=True)
        ts_eval = np.linspace(0.0, 1.0, 11)
        all_y = np.concatenate([BF._bez(s, ts_eval)[:, 1] for s in segs])
        self.assertGreater(float(all_y.max()) / 4.0, 1.15, f"Cross-tick tip melted below 1.15 1x-px: max_y={all_y.max()/4.0:.3f}")
        self.assertLess(float(all_y.min()) / 4.0, -1.15, f"Cross-tick tip melted above -1.15 1x-px: min_y={all_y.min()/4.0:.3f}")
        self.assertGreaterEqual(len(segs), 14, f"Stitch ticks lost sharp corners (got only {len(segs)} segs)")

    def test_phase17_absorb_halos_removes_misassigned_single_neighbor_aa_dots(self) -> None:
        from . import region_cleanup as RC

        H, W = 120, 240
        L = np.zeros((H, W), dtype=np.int32)
        den = np.full((H, W, 3), (37, 122, 250), dtype=np.uint8)  # orange RGB(250,122,37)

        # Region 1: Cupcake fake brown dot (area1=3.0, col=brown, den=orange-brown AA) inside orange
        L[30:36, 30:38] = 1
        den[30:36, 30:38] = (15, 69, 173)  # RGB(173, 69, 15)

        # Region 2: Genuine dark pupil dot (area1=3.0, col=near-black, den=near-black) -> MUST SURVIVE
        L[30:36, 80:88] = 2
        den[30:36, 80:88] = (24, 22, 28)

        # Region 3: Genuine yellow sprinkle dot (area1=3.0, col=yellow, den=yellow) -> MUST SURVIVE
        L[30:36, 130:138] = 3
        den[30:36, 130:138] = (60, 210, 250)

        # Region 4/5: Genuine white eye highlight (area1=2.0, col=white, den=195 grey AA) inside black eye -> MUST SURVIVE
        L[20:60, 170:220] = 4
        den[20:60, 170:220] = (12, 10, 12)
        L[30:36, 190:196] = 5
        den[30:36, 190:196] = (195, 195, 200)

        cols = {
            0: (250.0, 122.0, 37.0),
            1: (102.0, 51.0, 34.0),
            2: (15.0, 10.0, 12.0),
            3: (250.0, 210.0, 60.0),
            4: (12.0, 10.0, 12.0),
            5: (255.0, 255.0, 255.0),
        }
        L_out, cols_out = RC.absorb_halos(L, cols, den, S=4)
        orange_id = int(L_out[10, 10])
        eye_id = int(L_out[22, 172])
        self.assertEqual(int(L_out[33, 34]), orange_id, f"Misassigned single-neighbor brown AA dot survived: cols={cols_out}")
        self.assertNotEqual(int(L_out[33, 84]), orange_id, "Genuine dark pupil dot was falsely absorbed!")
        self.assertNotEqual(int(L_out[33, 134]), orange_id, "Genuine yellow sprinkle dot was falsely absorbed!")
        self.assertNotEqual(int(L_out[33, 193]), eye_id, "Genuine white eye highlight was falsely absorbed into black eye!")

    def test_phase17_consolidate_colors_lab_catches_high_chroma_and_cream_duplicates(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#753a23" d="M0 0"/><path fill="#863613" d="M1 0"/>'
            '<path fill="#f9f1d7" d="M2 0"/><path fill="#fcf6e9" d="M3 0"/></g>'
            '<g id="icon-02"><path fill="#fdb307" d="M0 0"/><path fill="#fdb83b" d="M1 0"/>'
            '<path fill="#592d23" d="M2 0"/><path fill="#320e0e" d="M3 0"/></g>'
            '<g id="icon-03"><path fill="#5f2b1a" d="M0 0"/><path fill="#3f1e17" d="M1 0"/>'
            '<path fill="#f07543" d="M2 0"/></g>'
            '<g id="icon-04"><path fill="#e76720" d="M0 0"/><path fill="#753a23" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#f9f1d7", 900000),
            ("#753a23", 270000),
            ("#592d23", 180000),
            ("#f07543", 95000),
            ("#5f2b1a", 72000),
            ("#320e0e", 38000),
            ("#fdb307", 25000),
            ("#3f1e17", 13700),
            ("#e76720", 8500),
            ("#863613", 8200),
            ("#fcf6e9", 4600),
            ("#fdb83b", 3400),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#863613"], "#753a23", f"High-chroma brown duplicate failed to merge: {cmap}")
        self.assertEqual(cmap["#fcf6e9"], "#f9f1d7", f"Off-white cream duplicate blocked by neutral_ch: {cmap}")
        self.assertEqual(cmap["#fdb83b"], "#fdb307", f"High-chroma amber duplicate failed to merge: {cmap}")
        self.assertEqual(cmap["#5f2b1a"], "#592d23", f"Medium brown blocked by min(L)<24 guard: {cmap}")
        self.assertEqual(cmap["#e76720"], "#f07543", f"Cross-icon orange stray failed to merge: {cmap}")
        self.assertEqual(cmap["#3f1e17"], "#320e0e", f"Dark-brown stray 10<=L<18 failed to merge: {cmap}")

    def test_phase18_inset_ink_chains_preserves_exterior_silhouette(self) -> None:
        from . import topology as TOPO

        # Region 0 = true dark ink (#140a0c, L~5, ch~5)
        # Region 1 = bright orange fill (#ff8c28, Y~155)
        # Region 2 = dark purple fill (#403647, Y~59)
        pal_rgb = np.array([
            [20, 10, 12],
            [255, 140, 40],
            [64, 54, 71],
        ], dtype=np.float64)
        ring = np.array([
            [0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0],
        ], dtype=np.float64)
        chains = [
            {"left": 0, "right": -1, "closed": True, "pts": ring.copy()},  # exterior ink vs bg
            {"left": 0, "right": 1, "closed": True, "pts": ring.copy()},   # interior ink vs bright fill
            {"left": 0, "right": 2, "closed": True, "pts": ring.copy()},   # interior ink vs dark purple fill
        ]
        TOPO.inset_ink_chains(chains, pal_rgb, S=4.0, amount_1x=0.06, exterior_amount_1x=0.0)
        np.testing.assert_allclose(chains[0]["pts"], ring, atol=1e-9, err_msg="Exterior silhouette was shifted!")
        shift_bright = np.linalg.norm(chains[1]["pts"][:-1] - ring[:-1], axis=1)
        self.assertGreater(float(shift_bright.min()), 0.20, f"Interior ink/fill chain did not shift ~0.24px: {shift_bright}")
        self.assertLess(float(shift_bright.max()), 0.40, f"Interior ink/fill chain shifted too much: {shift_bright}")
        # Wait: ink (#140a0c, Y=13) vs dark purple (#403647, Y=59) has luma diff = 46 >= 24;
        # vs very dark charcoal (#22181c, Y=26) has luma diff = 13 < 24 -> should NOT shift.
        pal_rgb2 = np.array([[20, 10, 12], [255, 140, 40], [34, 24, 28]], dtype=np.float64)
        c_char = {"left": 0, "right": 2, "closed": True, "pts": ring.copy()}
        TOPO.inset_ink_chains([c_char], pal_rgb2, S=4.0, amount_1x=0.06, exterior_amount_1x=0.0)
        np.testing.assert_allclose(c_char["pts"], ring, atol=1e-9, err_msg="Ink vs dark charcoal border was shifted!")

    def test_phase18_unify_thin_appendages_preserves_dark_purple_outlined_ears_and_legs(self) -> None:
        from . import region_cleanup as RC

        L = np.full((60, 80), -1, dtype=np.int32)
        # Solid circular body core (>= 15px diameter so morph_open keeps it)
        yy, xx = np.ogrid[:60, :80]
        L[(yy - 40) ** 2 + (xx - 40) ** 2 <= 14 ** 2] = 0
        # Thin dog ear / spider leg extending upward: 9px wide, 30px tall -> a4/max_dt^2 > 6.5
        # Outer 1px border is black ink (0), interior 7px core is dark purple #403647 (1)
        L[2:32, 35:44] = 0
        L[3:32, 36:43] = 1
        cols = {
            0: (20.0, 10.0, 12.0),   # dark ink Y=13.2
            1: (64.0, 54.0, 71.0),   # dark purple fill #403647, Y=58.9
        }
        L_out, _ = RC.unify_thin_appendages(L, cols, S=4)
        # Black outline on both left and right edges of the thin ear must survive
        self.assertEqual(int(L_out[10, 35]), 0, "Left black outline of dark-purple ear was erased!")
        self.assertEqual(int(L_out[10, 43]), 0, "Right black outline of dark-purple ear was erased!")
        self.assertEqual(int(L_out[10, 39]), 1, "Dark-purple ear core was erased!")

    def test_phase18_self_critic_rescues_ink_crushed_enclosed_detail_and_removes_chroma_leak(self) -> None:
        from . import palette as PAL
        from . import region_cleanup as RC
        from . import segment as SEG

        # (a) absorb_halos (1d): false high-chroma orange leak (#fa852d, 8 1x-px) on grey/white AA -> absorb
        # (b) absorb_halos (3c): enclosed neutral charcoal fill (>= 18 1x-px, thick >= 1.2) -> keep
        L = np.full((120, 140), -1, dtype=np.int32)
        L[10:110, 10:130] = 0          # dark ink outline
        L[20:95, 20:115] = 1            # cream/white bone interior
        L[50:58, 50:66] = 2             # 128 4x-px = 8.0 1x-px enclosed high-chroma orange leak inside bone
        L[62:82, 70:90] = 3             # 400 4x-px = 25 1x-px, thick ~ 2.5 enclosed charcoal fill touching ink
        L[62:82, 58:70] = 0             # ensure charcoal touches dark ink (id=0) strongly
        cols = {
            0: (19.0, 7.0, 9.0),        # dark ink (#130709), lum=11
            1: (238.0, 232.0, 224.0),   # bone cream
            2: (250.0, 133.0, 45.0),    # fake #fa852d chroma leak (ch ~ 66)
            3: (39.0, 19.0, 23.0),      # enclosed #271317 charcoal fill, lum ~ 25.4 (>= lum_ink+10)
        }
        den = np.full((120, 140, 3), 230, dtype=np.uint8)  # BGR
        den[L == 0] = (9, 7, 19)
        den[L == 1] = (224, 232, 238)
        den[L == 2] = (210, 212, 214)   # actual denoise is neutral grey/white (ch < 16), NOT orange
        den[L == 3] = (23, 19, 39)      # den median luma ~ 25.4 >= 11+12=23
        L_ab, cols_ab = RC.absorb_halos(L, cols, den, S=4)
        self.assertGreater(float(cols_ab[int(L_ab[54, 54])][2]), 180.0, f"Fake chroma leak was not absorbed into bone fill: cols={cols_ab}")
        self.assertGreater(float(cols_ab[int(L_ab[72, 80])][0]), 30.0, f"Enclosed charcoal interior fill was falsely swallowed into ink: cols={cols_ab}")

        # (c) self_critic_repair Check 3: compact orange candy (3x3 1x-px) swallowed by dark outline ink
        S, pad = 4, 2
        h, w = 24, 24
        raw_bgr = np.full((h, w, 3), 255, dtype=np.uint8)
        raw_bgr[4:20, 4:20] = (9, 7, 19)        # solid black ink box
        raw_bgr[10:13, 10:13] = (40, 140, 245)  # compact orange candy inside ink (9 1x-px >= 4)
        L_sc = np.full(((h + 2 * pad) * S, (w + 2 * pad) * S), -1, dtype=np.int32)
        y0, x0 = pad * S, pad * S
        L_sc[y0 + 4 * S:y0 + 20 * S, x0 + 4 * S:x0 + 20 * S] = 0  # entire interior swallowed by ink 0!
        cols_sc = {0: (19.0, 7.0, 9.0)}
        L_fix, cols_fix, stats_fix = RC.self_critic_repair(L_sc, cols_sc, raw_bgr, pad=pad, S=S)
        new_id = int(L_fix[y0 + 11 * S + 1, x0 + 11 * S + 1])
        self.assertNotEqual(new_id, 0, f"Swallowed candy core was not rescued from ink: stats={stats_fix}")
        self.assertLess(float(cols_fix[0][0]), 30.0, "Outline color itself should not be recolored!")
        self.assertGreater(float(cols_fix[new_id][0]), 180.0, f"Rescued candy color wrong: {cols_fix[new_id]}")

        # (d) palette._complete_residual_clusters: enclosed compact blob near ink-fill chord (perp_s ~ 22) kept
        den_p = np.full((64, 64, 3), 255, dtype=np.uint8)
        den_p[8:56, 8:56] = (9, 7, 19)          # black ink
        den_p[14:50, 14:32] = (40, 140, 245)    # bright orange
        # Enclosed compact midtone blob (10x10 = 100 >= 48) lying near the ink<->orange chord (perp ~ 22):
        # 0.5*(9,7,19) + 0.5*(40,140,245) = (24.5, 73.5, 132), shift G by +22 -> (25, 95, 132)
        den_p[24:34, 34:44] = (25, 95, 132)
        lab_p = PAL.bgr_to_lab_f32(den_p)
        mask_p = np.zeros((64, 64), dtype=bool)
        mask_p[8:56, 8:56] = True
        flat_core = np.zeros((64, 64), dtype=bool)
        flat_core[25:33, 35:43] = True          # flat_ratio ~ 0.64 >= 0.18
        pure_seeds = np.zeros((64, 64), dtype=bool)
        pure_seeds[10:54, 10:54] = True
        C_arr = np.vstack([
            lab_p[10, 10],   # ink
            lab_p[20, 20],   # orange
        ]).astype(np.float32)
        ys_p, xs_p = np.where(pure_seeds)
        C_out = PAL._complete_residual_clusters(
            den_p, lab_p, flat_core, pure_seeds, C_arr, ys_p, xs_p, mask_p,
            merge_de=6.0, comp_de=6.0, comp_min=48, is_ai=True,
        )
        self.assertGreaterEqual(len(C_out), 3, "Compact enclosed blob with perp_s~22 was falsely discarded as AA!")

        # (e) segment._refine_soft_alpha_mask: white cleft between ink walls preserved (not bridged black)
        crop = np.full((12, 16, 3), 255, dtype=np.uint8)
        crop[2:10, 2:7] = (10, 10, 15)          # left dark limb
        crop[2:10, 9:14] = (10, 10, 15)         # right dark limb; cols 7:9 = white cleft (Y=255)
        raw_cub = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        raw_diff_c = (255.0 - raw_cub.min(axis=2))
        den_s = np.full((48, 64, 3), 255, dtype=np.uint8)
        den_s[8:40, 8:56] = (10, 10, 15)        # ONNX bridged the 2px cleft into dark ink!
        bg_s = np.ones((48, 64), dtype=bool)
        bg_s[8:40, 8:56] = False
        diff_s = (255 - den_s.min(axis=2)).astype(np.int32)
        mask_s = SEG._refine_soft_alpha_mask(
            crop, den_s, bg_s, diff_s, med=120, pale_ratio=0.55, mask_sigma=0.75,
            up_4x=den_s, raw_cub=raw_cub, raw_diff_c=raw_diff_c,
        )
        self.assertFalse(bool(mask_s[24, 32]), "Verified white cleft was bridged solid by AI mask!")

    def test_phase18_color_consolidate_protects_large_shades_and_merges_multi_icon_small_strays(self) -> None:
        from . import build_planar as BP

        # 6 icons: distinct large shades >= 12000 4x-px must stay separate,
        # while a multi-icon small AA stray (ic_r=5, total 4800 4x-px, avg=960) & tiny seam stray merge.
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="200">'
            '<g id="icon-01"><path fill="#403545" d="M0 0"/><path fill="#e8a86a" d="M1 0"/>'
            '<path fill="#f5b654" d="M2 0"/><path stroke="SEAM:#fc872b:#ffa845" fill="none" d="M0 0L1 0"/>'
            '<path fill="#fc872b" d="M3 0"/><path fill="#ffa845" d="M4 0"/></g>'
            '<g id="icon-02"><path fill="#463751" d="M0 0"/><path fill="#f07543" d="M1 0"/>'
            '<path fill="#f5b654" d="M2 0"/><path fill="#ffa845" d="M3 0"/></g>'
            '<g id="icon-03"><path fill="#ed8440" d="M0 0"/><path fill="#ff7d12" d="M1 0"/>'
            '<path fill="#f5b654" d="M2 0"/><path fill="#ffa845" d="M3 0"/></g>'
            '<g id="icon-04"><path fill="#ec7c20" d="M0 0"/><path fill="#e361a8" d="M1 0"/>'
            '<path fill="#f5b654" d="M2 0"/><path fill="#ffa845" d="M3 0"/></g>'
            '<g id="icon-05"><path fill="#f466a3" d="M0 0"/><path fill="#f5b654" d="M1 0"/>'
            '<path fill="#ffa845" d="M2 0"/></g>'
            '<g id="icon-06"><path fill="#fc872b" d="M0 0"/><path fill="#e8a86a" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#ed8440", 110000),
            ("#fc872b", 91600),
            ("#403545", 81500),
            ("#ff7d12", 77000),
            ("#e8a86a", 75700),
            ("#f07543", 64300),
            ("#463751", 61100),
            ("#ec7c20", 36900),
            ("#e361a8", 16300),
            ("#f466a3", 13100),
            ("#f5b654", 4800),   # 5 icons, avg=960 -> previously skipped by ic_r<=3
            ("#ffa845", 2200),   # 5 icons sharing seam with #fc872b, avg=440
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#463751"], "#463751", f"Reaper robe #463751 collapsed into #403545: {cmap}")
        self.assertEqual(cmap["#f07543"], "#f07543", f"Dragon orange #f07543 collapsed into #ed8440: {cmap}")
        self.assertEqual(cmap["#ec7c20"], "#ec7c20", f"Apricot #ec7c20 collapsed into #ff7d12: {cmap}")
        self.assertEqual(cmap["#f466a3"], "#f466a3", f"Heart pink #f466a3 collapsed into #e361a8: {cmap}")
        self.assertEqual(cmap["#f5b654"], "#e8a86a", f"Multi-icon small stray #f5b654 survived: {cmap}")
        self.assertIn(cmap["#ffa845"], ("#fc872b", "#e8a86a"), f"Multi-icon seam AA stray #ffa845 survived: {cmap}")

    def test_phase18_short_curved_span_not_flattened_to_polygon_line(self) -> None:
        from . import planar as PL
        from . import svg_emit as SE

        # 1. Short curved span of chord ~16 4x-px (4.0*S < 5.0*S) with mid_sag = 0.12*S = 0.48px
        S = 4.0
        n_pts = 17
        xs = np.linspace(0.0, 16.0, n_pts)
        sag = 0.48  # 0.12 * S (0.065*S < 0.12*S < 0.16*S)
        ys = sag * 4.0 * (xs / 16.0) * (1.0 - xs / 16.0)
        chain_pts = np.stack([xs, ys], axis=1)
        segs = PL.fit_chain(chain_pts, err=0.9, smooth=0, max_dev=0.8, S=S, fair=False, mdl_solver=False)
        self.assertFalse(
            len(segs) == 1 and PL._is_line_seg(segs[0], S=S),
            f"Short curved span (mid_sag=0.12*S) was flattened to a polygon line: {segs}",
        )

        # Also check closed loop short span between two sharp corners (right-angle corners + 1 curved edge)
        top_x = np.linspace(0.0, 16.0, 17)
        top_y = -sag * 4.0 * (top_x / 16.0) * (1.0 - top_x / 16.0)
        right_y = np.linspace(0.0, 20.0, 21)[1:]
        right_x = np.full_like(right_y, 16.0)
        bot_x = np.linspace(16.0, 0.0, 17)[1:]
        bot_y = np.full_like(bot_x, 20.0)
        left_y = np.linspace(20.0, 0.0, 21)[1:]
        left_x = np.zeros_like(left_y)
        loop_pts = np.column_stack([
            np.concatenate([top_x, right_x, bot_x, left_x]),
            np.concatenate([top_y, right_y, bot_y, left_y]),
        ])
        loop_segs = PL.fit_loop(loop_pts, err=0.9, smooth=0, max_dev=0.8, fair=False, S=S, mdl_solver=False)
        self.assertFalse(
            all(PL._is_line_seg(sg, S=S) for sg in loop_segs),
            "Closed loop flattened its short curved edge into an all-line polygon!",
        )

        # 2. Smooth non-circular cubic -> emits compact 'q' with bit-identical control point under reversal
        # Skewed parabola P0=(0,0), Q1=(25,24), P3=(80,0) is non-circular (skips 'a'),
        # plus slight offset (+0.20 on control y) -> tangent dot ~0.997 (fails old 0.9985, passes 0.9965).
        p0 = np.array([0.0, 0.0])
        q1 = np.array([25.0, 24.0])
        p3 = np.array([80.0, 0.0])
        cub_fwd = np.array([p0, p0 + (2.0 / 3.0) * (q1 - p0), p3 + (2.0 / 3.0) * (q1 - p3), p3])
        cub_fwd[1, 1] += 0.20
        cub_fwd[2, 1] += 0.20
        d_fwd, _ = SE.chain_d([cub_fwd], S=S, ox=0.0, oy=0.0, move=True, quad_tol=0.22)
        cub_rev = PL._rev([cub_fwd])[0]
        d_rev, _ = SE.chain_d([cub_rev], S=S, ox=0.0, oy=0.0, move=True, quad_tol=0.22)
        self.assertIn("q", d_fwd, f"Smooth quadratic-like cubic was not emitted as 'q': {d_fwd}")
        self.assertIn("q", d_rev, f"Reversed smooth quadratic-like cubic was not emitted as 'q': {d_rev}")
        import re as _re
        num = r"(-?(?:\d+\.\d*|\.\d+|\d+))"
        m_f = _re.match(rf"M{num}\s*{num}q{num}\s*{num}", d_fwd)
        m_r = _re.match(rf"M{num}\s*{num}q{num}\s*{num}", d_rev)
        self.assertIsNotNone(m_f)
        self.assertIsNotNone(m_r)
        abs_qf = (round(float(m_f.group(1)) + float(m_f.group(3)), 2), round(float(m_f.group(2)) + float(m_f.group(4)), 2))
        abs_qr = (round(float(m_r.group(1)) + float(m_r.group(3)), 2), round(float(m_r.group(2)) + float(m_r.group(4)), 2))
        self.assertEqual(abs_qf, abs_qr, f"Reversal symmetry broken on quadratic 'q': {abs_qf} vs {abs_qr}")

    def test_phase19_align_mild_g1_tight_and_line_curve_join(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # 1) C-C join with 2.2 deg kink (dot ~ 0.99926 > legacy 0.9975)
        ang = math.radians(2.2)
        c1 = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]], dtype=np.float64)
        c2 = np.array([
            [30.0, 0.0],
            [30.0 + 10.0 * math.cos(ang), 10.0 * math.sin(ang)],
            [40.0, 5.0],
            [50.0, 10.0],
        ], dtype=np.float64)
        segs_cc = [c1.copy(), c2.copy()]
        GO._align_mild_g1(segs_cc, ["C", "C"], closed=False, S=S)
        t1 = segs_cc[0][3] - segs_cc[0][2]
        t2 = segs_cc[1][1] - segs_cc[1][0]
        dot_cc = float((t1 @ t2) / (np.hypot(*t1) * np.hypot(*t2)))
        self.assertLess(math.degrees(math.acos(min(1.0, max(-1.0, dot_cc)))), 0.2)
        np.testing.assert_allclose(segs_cc[0][3], [30.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(segs_cc[1][0], [30.0, 0.0], atol=1e-9)

        # 2) L-C join with 6.5 deg kink
        ang_lc = math.radians(6.5)
        l_seg = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]], dtype=np.float64)
        c_seg = np.array([
            [30.0, 0.0],
            [30.0 + 10.0 * math.cos(ang_lc), 10.0 * math.sin(ang_lc)],
            [42.0, 8.0],
            [56.0, 14.0],
        ], dtype=np.float64)
        segs_lc = [l_seg.copy(), c_seg.copy()]
        GO._align_mild_g1(segs_lc, ["L", "C"], closed=False, S=S)
        tl = segs_lc[0][3] - segs_lc[0][0]
        tc = segs_lc[1][1] - segs_lc[1][0]
        dot_lc = float((tl @ tc) / (np.hypot(*tl) * np.hypot(*tc)))
        self.assertLess(math.degrees(math.acos(min(1.0, max(-1.0, dot_lc)))), 0.2)
        # Straight line segment stays straight
        np.testing.assert_allclose(segs_lc[0], l_seg, atol=1e-9)

        # 3) Intentional 35 deg sharp corner must remain untouched
        ang_sh = math.radians(35.0)
        c_sharp = np.array([
            [30.0, 0.0],
            [30.0 + 10.0 * math.cos(ang_sh), 10.0 * math.sin(ang_sh)],
            [45.0, 15.0],
            [55.0, 22.0],
        ], dtype=np.float64)
        segs_sh = [c1.copy(), c_sharp.copy()]
        GO._align_mild_g1(segs_sh, ["C", "C"], closed=False, S=S)
        t1s = segs_sh[0][3] - segs_sh[0][2]
        t2s = segs_sh[1][1] - segs_sh[1][0]
        ang_after = math.degrees(math.acos(min(1.0, max(-1.0, float((t1s @ t2s) / (np.hypot(*t1s) * np.hypot(*t2s)))))))
        self.assertGreater(ang_after, 30.0)

        # 4) S=1.0 preserves legacy behavior (2.2 deg ignored, L-C skipped)
        segs_s1 = [c1.copy(), c2.copy()]
        GO._align_mild_g1(segs_s1, ["C", "C"], closed=False, S=1.0)
        np.testing.assert_allclose(segs_s1[0], c1, atol=1e-12)
        segs_lc1 = [l_seg.copy(), c_seg.copy()]
        GO._align_mild_g1(segs_lc1, ["L", "C"], closed=False, S=1.0)
        np.testing.assert_allclose(segs_lc1[1], c_seg, atol=1e-12)

    def test_phase19_polish_chain_g1_and_coalesce_symmetry_and_facets(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # 4 short L chords turning ~5 deg each (smooth arc staircase) + 1 tiny <1.4px micro-cubic
        pts = []
        r = 160.0
        for k in range(5):
            th = math.radians(-10.0 + 5.0 * k)
            pts.append(np.array([r * math.cos(th), r * math.sin(th)], dtype=np.float64))
        segs = []
        for a, b in zip(pts[:-1], pts[1:]):
            d = b - a
            segs.append(np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64))
        # Append a <1.4*S smooth micro-cubic continuing smoothly along the circle tangent
        p_last = pts[-1]
        th_end = math.radians(10.0 + 1.5)
        p_tiny = np.array([r * math.cos(th_end), r * math.sin(th_end)], dtype=np.float64)
        d_tiny = p_tiny - p_last
        segs.append(np.array([p_last, p_last + d_tiny / 3.0, p_last + 2.0 * d_tiny / 3.0, p_tiny], dtype=np.float64))

        out_fwd = GO.polish_chain_g1_and_coalesce(segs, S=S, closed=False, err=0.95)
        self.assertLess(len(out_fwd), len(segs), f"Expected fewer segments after coalescing, got {len(out_fwd)}")
        np.testing.assert_allclose(out_fwd[0][0], segs[0][0], atol=1e-9)
        np.testing.assert_allclose(out_fwd[-1][3], segs[-1][3], atol=1e-9)

        # Check G1 < 0.5 deg at interior smooth joins
        for a, b in zip(out_fwd[:-1], out_fwd[1:]):
            t1 = a[3] - a[2]
            t2 = b[1] - b[0]
            dot = float((t1 @ t2) / (np.hypot(*t1) * np.hypot(*t2)))
            self.assertLess(math.degrees(math.acos(min(1.0, max(-1.0, dot)))), 0.5)

        # Verify max deviation from original polyline stays within 0.25 * S
        ts = np.linspace(0.0, 1.0, 17)
        dense_out = np.vstack([
            ((1 - ts)[:, None] ** 3) * c[0]
            + 3 * ((1 - ts)[:, None] ** 2) * ts[:, None] * c[1]
            + 3 * (1 - ts)[:, None] * (ts[:, None] ** 2) * c[2]
            + (ts[:, None] ** 3) * c[3]
            for c in out_fwd
        ])
        arc_pts = np.vstack([p for p in pts] + [p_tiny])
        dists = np.sqrt(((dense_out[:, None, :] - arc_pts[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        # Compare against segment polyline (closest point to original segments)
        dense_in = np.vstack([
            ((1 - ts)[:, None] ** 3) * c[0]
            + 3 * ((1 - ts)[:, None] ** 2) * ts[:, None] * c[1]
            + 3 * (1 - ts)[:, None] * (ts[:, None] ** 2) * c[2]
            + (ts[:, None] ** 3) * c[3]
            for c in segs
        ])
        max_dev = float(np.sqrt(((dense_out[:, None, :] - dense_in[None, :, :]) ** 2).sum(axis=2)).min(axis=1).max())
        self.assertLess(max_dev, 0.25 * S)

        # Reversal symmetry
        segs_rev = [c[::-1].copy() for c in segs[::-1]]
        out_rev = GO.polish_chain_g1_and_coalesce(segs_rev, S=S, closed=False, err=0.95)
        out_rev_unflipped = [c[::-1].copy() for c in out_rev[::-1]]
        self.assertEqual(len(out_fwd), len(out_rev_unflipped))
        for ca, cb in zip(out_fwd, out_rev_unflipped):
            np.testing.assert_allclose(ca, cb, atol=1e-6)

    def test_phase19_seg_rel_g1_safe_line_tangent_exact_q_and_elliptical_arc(self) -> None:
        import math
        import re as _re
        from . import planar as PL
        from . import svg_emit as SE

        S = 4.0
        # (a) Short curved cubic (L=2.5px = 10 in 4x, tangents 9 deg off chord, dev ~ 0.10*S < 0.12*S)
        # Must NOT flatten to 'l' because endpoint tangents deviate > ~2.5 deg
        ang9 = math.radians(9.0)
        L_4x = 2.5 * S
        h_4x = 0.35 * L_4x
        c_short_curve = np.array([
            [0.0, 0.0],
            [h_4x * math.cos(ang9), h_4x * math.sin(ang9)],
            [L_4x - h_4x * math.cos(ang9), h_4x * math.sin(ang9)],
            [L_4x, 0.0],
        ], dtype=np.float64)
        cmd_a, _ = SE.seg_rel(c_short_curve, S=S, ox=0.0, oy=0.0, cur=(0, 0), line_tol=0.12, arc_tol=0.0, quad_tol=0.0)
        self.assertFalse(cmd_a.startswith("l"), f"seg_rel flattened curved 9-deg cubic to 'l': {cmd_a}")

        # (b) Asymmetric convex cubic well-approximated by tangent-intersection quadratic
        # Construct cubic near quadratic (0,0) -> (20,24) -> (80,0) with slight cubic perturbation
        p0 = np.array([0.0, 0.0])
        q1_true = np.array([20.0, 24.0])
        p3 = np.array([80.0, 0.0])
        cub_q = np.array([
            p0,
            p0 + (2.0 / 3.0) * (q1_true - p0),
            p3 + (2.0 / 3.0) * (q1_true - p3),
            p3,
        ], dtype=np.float64)
        # Perturb handle lengths asymmetrically while keeping exact endpoint tangents!
        t0_q = (cub_q[1] - cub_q[0]) / np.hypot(*(cub_q[1] - cub_q[0]))
        t1_q = (cub_q[3] - cub_q[2]) / np.hypot(*(cub_q[3] - cub_q[2]))
        cub_q[1] = cub_q[0] + 1.06 * (cub_q[1] - cub_q[0])
        cub_q[2] = cub_q[3] + 0.94 * (cub_q[2] - cub_q[3])
        d_qf, _ = SE.chain_d([cub_q], S=S, ox=0.0, oy=0.0, move=True, quad_tol=0.22)
        d_qr, _ = SE.chain_d([PL._rev([cub_q])[0]], S=S, ox=0.0, oy=0.0, move=True, quad_tol=0.22)
        self.assertIn("q", d_qf, f"Expected tangent-exact 'q' emission, got: {d_qf}")
        self.assertIn("q", d_qr, f"Expected reversed tangent-exact 'q' emission, got: {d_qr}")
        num = r"(-?(?:\d+\.\d*|\.\d+|\d+))"
        mf = _re.match(rf"M{num}\s*{num}q{num}\s*{num}", d_qf)
        mr = _re.match(rf"M{num}\s*{num}q{num}\s*{num}", d_qr)
        self.assertIsNotNone(mf)
        self.assertIsNotNone(mr)
        qf = np.array([float(mf.group(1)) + float(mf.group(3)), float(mf.group(2)) + float(mf.group(4))])
        qr = np.array([float(mr.group(1)) + float(mr.group(3)), float(mr.group(2)) + float(mr.group(4))])
        np.testing.assert_allclose(qf, qr, atol=1e-6)
        # Endpoint tangents of emitted 'q' match cubic tangents within < 0.5 deg
        tq0 = (qf * S - p0) / np.hypot(*(qf * S - p0))
        tq1 = (p3 - qf * S) / np.hypot(*(p3 - qf * S))
        self.assertLess(math.degrees(math.acos(min(1.0, max(-1.0, float(tq0 @ t0_q))))), 0.5)
        self.assertLess(math.degrees(math.acos(min(1.0, max(-1.0, float(tq1 @ t1_q))))), 0.5)

        # (c) Rotated elliptical arc cubic (rx=24*S, ry=10*S, rot=32 deg, span 75 deg)
        rx_e, ry_e, rot_deg = 24.0 * S, 10.0 * S, 32.0
        phi = math.radians(rot_deg)
        cphi, sphi = math.cos(phi), math.sin(phi)
        th0, th1 = math.radians(15.0), math.radians(90.0)
        def _el_pt_tan(th):
            xl, yl = rx_e * math.cos(th), ry_e * math.sin(th)
            px = cphi * xl - sphi * yl + 50.0 * S
            py = sphi * xl + cphi * yl + 50.0 * S
            dxl, dyl = -rx_e * math.sin(th), ry_e * math.cos(th)
            tx = cphi * dxl - sphi * dyl
            ty = sphi * dxl + cphi * dyl
            n = math.hypot(tx, ty)
            return np.array([px, py]), np.array([tx / n, ty / n]), math.hypot(tx, ty)
        ep0, et0, sp0 = _el_pt_tan(th0)
        ep3, et1, sp1 = _el_pt_tan(th1)
        dth = th1 - th0
        alpha = math.sin(dth) * (math.sqrt(4.0 + 3.0 * math.tan(dth / 2.0) ** 2) - 1.0) / 3.0
        # For exact affine image of unit circle: control offsets are alpha * r'(theta)
        dxl0, dyl0 = -rx_e * math.sin(th0), ry_e * math.cos(th0)
        dxl1, dyl1 = -rx_e * math.sin(th1), ry_e * math.cos(th1)
        v0 = np.array([cphi * dxl0 - sphi * dyl0, sphi * dxl0 + cphi * dyl0])
        v1 = np.array([cphi * dxl1 - sphi * dyl1, sphi * dxl1 + cphi * dyl1])
        cub_el = np.array([ep0, ep0 + alpha * v0, ep3 - alpha * v1, ep3], dtype=np.float64)
        d_ef, _ = SE.chain_d([cub_el], S=S, ox=0.0, oy=0.0, move=True, arc_tol=0.14, quad_tol=0.16)
        d_er, _ = SE.chain_d([PL._rev([cub_el])[0]], S=S, ox=0.0, oy=0.0, move=True, arc_tol=0.14, quad_tol=0.16)
        ma_f = _re.search(rf"a{num}\s*{num}\s*{num}\s*([01])\s*([01])\s*{num}\s*{num}", d_ef)
        ma_r = _re.search(rf"a{num}\s*{num}\s*{num}\s*([01])\s*([01])\s*{num}\s*{num}", d_er)
        self.assertIsNotNone(ma_f, f"Expected rotated elliptical 'a' command, got: {d_ef}")
        self.assertIsNotNone(ma_r, f"Expected reversed rotated elliptical 'a' command, got: {d_er}")
        rx_out, ry_out, rot_out = float(ma_f.group(1)), float(ma_f.group(2)), float(ma_f.group(3))
        self.assertGreater(abs(rx_out - ry_out), 2.0)
        self.assertGreater(abs(rot_out), 5.0)
        self.assertEqual(ma_f.group(1), ma_r.group(1))
        self.assertEqual(ma_f.group(2), ma_r.group(2))
        self.assertEqual(ma_f.group(3), ma_r.group(3))
        self.assertNotEqual(ma_f.group(5), ma_r.group(5), "Forward & reverse arc must flip sweep flag")
        # Raster parity between forward cubic SVG and emitted elliptical arc SVG via resvg_py
        svg_cub = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            f'<rect width="100" height="100" fill="#ffffff"/>'
            f'<path fill="none" stroke="#000000" stroke-width="2" d="M{cub_el[0,0]/S:.2f} {cub_el[0,1]/S:.2f}'
            f'C{cub_el[1,0]/S:.2f} {cub_el[1,1]/S:.2f} {cub_el[2,0]/S:.2f} {cub_el[2,1]/S:.2f} {cub_el[3,0]/S:.2f} {cub_el[3,1]/S:.2f}"/></svg>'
        )
        svg_arc_f = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            f'<rect width="100" height="100" fill="#ffffff"/>'
            f'<path fill="none" stroke="#000000" stroke-width="2" d="{d_ef}"/></svg>'
        )
        svg_arc_r = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
            f'<rect width="100" height="100" fill="#ffffff"/>'
            f'<path fill="none" stroke="#000000" stroke-width="2" d="{d_er}"/></svg>'
        )
        im_cub = np.array(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_cub, zoom=2))).convert("RGB"), dtype=np.float32)
        im_af = np.array(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_arc_f, zoom=2))).convert("RGB"), dtype=np.float32)
        im_ar = np.array(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_arc_r, zoom=2))).convert("RGB"), dtype=np.float32)
        self.assertLess(float(np.abs(im_cub - im_af).mean()), 0.5)
        self.assertLess(float(np.abs(im_af - im_ar).mean()), 0.05)

        # (d) S=1.0 keeps legacy behavior (does not emit rotated elliptical arc)
        cmd_s1, _ = SE.seg_rel(cub_el / S, S=1.0, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.18, quad_tol=0.22)
        self.assertTrue(cmd_s1.startswith("c"), f"S=1.0 must preserve legacy emission, got: {cmd_s1}")

    def test_phase19_gap_filler_butt_cap_width_2(self) -> None:
        from . import planar as PL

        L = np.zeros((40, 40), dtype=np.int32)
        L[:, :20] = 0
        L[:, 20:] = 1
        pal = np.array([[220, 60, 40], [40, 120, 220]], dtype=np.uint8)
        svg_part, _ = PL.planar_group(L, pal, S=4, err=0.95, seams=True, clip_id="cp-test", subpixel=False)
        self.assertIn('stroke-width="2.00" fill="none" stroke-linecap="butt"', svg_part)
        self.assertIn('clip-path="url(#cp-test)"', svg_part)

    def test_phase19_fit_primitive_small_rounded_rect_not_stolen_by_ellipse(self) -> None:
        from . import primitives as PR

        S = 4.0
        # 1) Small 3.0 x 4.5 (1x px) rounded rect with rx=0.55 (1x px) -> must return 'rect'
        hw, hh, rx_r = 1.5 * S, 2.25 * S, 0.55 * S
        pts_rect = []
        # Dense perimeter in CW order
        n_edge = 12
        for k in range(n_edge):
            u = -hw + rx_r + (2 * (hw - rx_r)) * k / n_edge
            pts_rect.append([u, -hh])
        for k in range(8):
            a = -np.pi / 2 + (np.pi / 2) * k / 8
            pts_rect.append([hw - rx_r + rx_r * np.cos(a), -hh + rx_r + rx_r * np.sin(a)])
        for k in range(n_edge):
            v = -hh + rx_r + (2 * (hh - rx_r)) * k / n_edge
            pts_rect.append([hw, v])
        for k in range(8):
            a = 0.0 + (np.pi / 2) * k / 8
            pts_rect.append([hw - rx_r + rx_r * np.cos(a), hh - rx_r + rx_r * np.sin(a)])
        for k in range(n_edge):
            u = hw - rx_r - (2 * (hw - rx_r)) * k / n_edge
            pts_rect.append([u, hh])
        for k in range(8):
            a = np.pi / 2 + (np.pi / 2) * k / 8
            pts_rect.append([-hw + rx_r + rx_r * np.cos(a), hh - rx_r + rx_r * np.sin(a)])
        for k in range(n_edge):
            v = hh - rx_r - (2 * (hh - rx_r)) * k / n_edge
            pts_rect.append([-hw, v])
        for k in range(8):
            a = np.pi + (np.pi / 2) * k / 8
            pts_rect.append([-hw + rx_r + rx_r * np.cos(a), -hh + rx_r + rx_r * np.sin(a)])
        pts_rect.append(pts_rect[0])
        pr_rect = PR.fit_primitive(np.array(pts_rect, dtype=np.float64) + 20.0 * S, S=S, tol=0.38, allow_capsule=True)
        self.assertIsNotNone(pr_rect)
        self.assertEqual(pr_rect["kind"], "rect", f"Small rounded rect was stolen by {pr_rect}")

        # 2) True 3.0 x 4.5 (1x px) ellipse -> must still return 'ellipse'
        th = np.linspace(0.0, 2.0 * np.pi, 65)
        pts_el = np.column_stack([1.5 * S * np.cos(th) + 20.0 * S, 2.25 * S * np.sin(th) + 20.0 * S])
        pr_el = PR.fit_primitive(pts_el, S=S, tol=0.38, allow_capsule=True)
        self.assertIsNotNone(pr_el)
        self.assertEqual(pr_el["kind"], "ellipse", f"True small ellipse misclassified as {pr_el}")

    def test_phase19_consolidate_sheet_strays_seam_fringe_and_dark_stray(self) -> None:
        from . import build_planar as BP

        # 5-icon synthetic sheet testing:
        # (i) 120 1x-px (=1920 4x-px) seam-sharing AA fringe (#e37f70 near #fa5361)
        # (ii) 75 1x-px (=1200 4x-px) dark stray (#451a0b near #331416)
        # (iii) distinct accent color (#2a9d8f) preserved
        # (iv) bright highlight (#f9ebc4) adjacent to mid-tone (#735351) preserved
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
            '<g id="icon-01"><g stroke-width="2.00" fill="none" stroke-linecap="butt">'
            '<path stroke="SEAM:#fa5361:#e37f70" d="M0 0"/>'
            '<path stroke="SEAM:#331416:#451a0b" d="M1 0"/>'
            '<path stroke="SEAM:#735351:#f9ebc4" d="M2 0"/>'
            '</g>'
            '<path fill="#fa5361" d="M0 0"/><path fill="#e37f70" d="M1 0"/>'
            '<path fill="#331416" d="M2 0"/><path fill="#451a0b" d="M3 0"/>'
            '<path fill="#735351" d="M4 0"/><path fill="#f9ebc4" d="M5 0"/></g>'
            '<g id="icon-02"><path fill="#fa5361" d="M0 0"/><path fill="#2a9d8f" d="M1 0"/></g>'
            '<g id="icon-03"><path fill="#fa5361" d="M0 0"/><path fill="#331416" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#735351" d="M0 0"/><path fill="#f9ebc4" d="M1 0"/></g>'
            '<g id="icon-05"><path fill="#fa5361" d="M0 0"/><path fill="#331416" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#fa5361", 25000),
            ("#331416", 18000),
            ("#735351", 12000),
            ("#f9ebc4", 1500),
            ("#2a9d8f", 1600),
            ("#e37f70", 1920),  # 120 1x-px seam fringe -> must merge into #fa5361
            ("#451a0b", 1200),  # 75 1x-px dark stray -> must merge into #331416
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#e37f70"], "#fa5361", f"Seam fringe #e37f70 survived: {cmap}")
        self.assertEqual(cmap["#451a0b"], "#331416", f"Dark stray #451a0b survived: {cmap}")
        self.assertEqual(cmap["#2a9d8f"], "#2a9d8f", f"Distinct accent #2a9d8f collapsed: {cmap}")
        self.assertEqual(cmap["#f9ebc4"], "#f9ebc4", f"Bright highlight #f9ebc4 collapsed: {cmap}")

    def test_phase20_fit_mdl_dp_no_polygonal_chopping_and_rust_parity(self) -> None:
        from . import _jit_kernels as JK

        S = 4.0
        # Gentle smooth curve of two 8*S spans where each half has peak sagitta 0.14*S
        # (< lt_long=0.19*S, > 0.085*S) and interior tangent at node 8 turns 5.8 deg.
        m_half = 9
        ta_ang = np.radians(5.8)
        ta = np.array([np.cos(ta_ang), np.sin(ta_ang)], dtype=np.float64)
        tb = np.array([-np.cos(ta_ang), np.sin(ta_ang)], dtype=np.float64)
        ts_u = np.linspace(0.0, 1.0, m_half)
        P0 = np.array([0.0, 0.0])
        P3 = np.array([8.0 * S, 0.0])
        h = 1.85 * S
        P1 = P0 + h * ta
        P2 = P3 + h * tb
        mt = (1.0 - ts_u)[:, None]
        t1 = ts_u[:, None]
        Q1h = (mt ** 3) * P0 + 3.0 * (mt ** 2) * t1 * P1 + 3.0 * mt * (t1 ** 2) * P2 + (t1 ** 3) * P3
        Q2h = Q1h[1:].copy()
        Q2h[:, 0] += 8.0 * S
        Q = np.vstack([Q1h, Q2h]).astype(np.float64)
        dQ1 = 3.0 * (mt ** 2) * (P1 - P0) + 6.0 * mt * t1 * (P2 - P1) + 3.0 * (t1 ** 2) * (P3 - P2)
        T1h = dQ1 / np.maximum(np.hypot(dQ1[:, 0], dQ1[:, 1])[:, None], 1e-12)
        T = np.vstack([T1h, T1h[1:]]).astype(np.float64)
        nodes = np.array([0, m_half - 1, len(Q) - 1], dtype=np.int32)
        dp_rs, pa_rs, pk_rs, pc_rs = JK.jit_fit_mdl_dp(Q, T, nodes, 0.95, S, True, 0.14, 0.18)
        dp_py, pa_py, pk_py, pc_py = JK._numba_fit_mdl_dp(Q, T, nodes, 0.95, S, True, 0.14, 0.18)
        self.assertLess(float(np.max(np.abs(dp_rs - dp_py))), 1e-9)
        self.assertTrue(np.array_equal(pa_rs, pa_py))
        self.assertTrue(np.array_equal(pk_rs, pk_py))
        self.assertLess(float(np.max(np.abs(pc_rs - pc_py))), 1e-9)
        # Backtrack chosen kinds
        kinds = []
        k = len(nodes) - 1
        while k > 0:
            kinds.append(int(pk_rs[k]))
            k = int(pa_rs[k])
        self.assertNotIn(1, kinds, f"Gentle smooth curve should not be chopped into straight 'L' polygons: {kinds}")
        # Also verify S=1.0 parity is untouched
        Q1 = Q / 4.0
        dp_rs1, pa_rs1, pk_rs1, pc_rs1 = JK.jit_fit_mdl_dp(Q1, T, nodes, 0.95, 1.0, True, 0.14, 0.18)
        dp_py1, pa_py1, pk_py1, pc_py1 = JK._numba_fit_mdl_dp(Q1, T, nodes, 0.95, 1.0, True, 0.14, 0.18)
        self.assertLess(float(np.max(np.abs(dp_rs1 - dp_py1))), 1e-9)
        self.assertTrue(np.array_equal(pa_rs1, pa_py1))
        self.assertTrue(np.array_equal(pk_rs1, pk_py1))

    def test_phase20_fit_mdl_dp_penalizes_micro_cubic_over_clean_span(self) -> None:
        from . import _jit_kernels as JK

        S = 4.0
        # Build a circular arc 0..25 + slightly curved 1.0*S tail 25..28 where whole 0..28 fits one cubic
        # within err=0.95 (sse/sigma2 ~ 4.8 -> cost ~ 15.2) while splitting at 25 gives A (6.8) + Q (7.6) = 14.4.
        # With Phase 20 micro-segment penalty on Q/C (ch_l < 1.2*S -> +5.5), whole 0..28 wins without a <1.5*S stub!
        R = 16.0 * S
        th = np.linspace(0.0, np.pi / 4.0, 26)
        pts_a = np.column_stack([R * np.cos(th), R * np.sin(th)])
        t_a = np.column_stack([-np.sin(th), np.cos(th)])
        # Append 3 points curving gently off the circle over 1.0*S (=4px) so tangent turns ~14 deg (fails L)
        p_end = pts_a[-1]
        u0 = t_a[-1]
        n0 = np.array([-u0[1], u0[0]])
        tail_s = np.array([0.5 * S, 1.0 * S])
        tail_pts = np.array([p_end + ds * u0 + (0.20 * S) * ((ds / S) ** 2) * n0 for ds in tail_s])
        Q = np.vstack([pts_a, tail_pts]).astype(np.float64)
        # Recompute exact discrete tangents via smoothed central diff at tail
        dQ = np.zeros_like(Q)
        dQ[0] = u0
        dQ[-1] = tail_pts[-1] - tail_pts[-2]
        dQ[1:-1] = Q[2:] - Q[:-2]
        dQ[:26] = t_a
        T = dQ / np.maximum(np.hypot(dQ[:, 0], dQ[:, 1])[:, None], 1e-12)
        nodes = np.array([0, 25, len(Q) - 1], dtype=np.int32)
        dp_rs, pa_rs, pk_rs, _ = JK.jit_fit_mdl_dp(Q, T, nodes, 0.95, S, True, 0.14, 0.18)
        dp_py, pa_py, pk_py, _ = JK._numba_fit_mdl_dp(Q, T, nodes, 0.95, S, True, 0.14, 0.18)
        self.assertLess(float(np.max(np.abs(dp_rs - dp_py))), 1e-9)
        self.assertTrue(np.array_equal(pa_rs, pa_py))
        self.assertEqual(int(pa_rs[-1]), 0, f"DP emitted a <1.5*S micro-stub instead of one clean span: prev_a={pa_rs}, kinds={pk_rs}")

    def test_phase20_polish_coalesces_long_ll_facets_and_absorbs_one_smooth_micro_cubic(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # Part 1: 3 consecutive long non-H/V straight facets (chord 10.0*S each) tilted 20, 24, 28 deg (4 deg kinks)
        pts_v = [np.array([0.0, 0.0], dtype=np.float64)]
        for ang_deg in (20.0, 24.0, 28.0):
            r = math.radians(ang_deg)
            pts_v.append(pts_v[-1] + 10.0 * S * np.array([math.cos(r), math.sin(r)]))
        segs_ll = [
            np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)
            for p0, p1 in zip(pts_v[:-1], pts_v[1:])
        ]
        out_fwd = GO.polish_chain_g1_and_coalesce(segs_ll, S=S, closed=False, err=0.95)
        segs_ll_rev = [c[::-1].copy() for c in segs_ll[::-1]]
        out_rev = GO.polish_chain_g1_and_coalesce(segs_ll_rev, S=S, closed=False, err=0.95)
        self.assertEqual(len(out_fwd), 1, f"Long 4-deg L-L facets failed to coalesce into 1 smooth cubic: len={len(out_fwd)}")
        self.assertEqual(len(out_rev), 1)
        np.testing.assert_allclose(out_fwd[0], out_rev[0][::-1], atol=1e-6)

        # Verify true 90-deg H/V corner stays 2 straight lines
        hv = [
            np.array([[0.0, 0.0], [16.0, 0.0], [32.0, 0.0], [48.0, 0.0]], dtype=np.float64),
            np.array([[48.0, 0.0], [48.0, 16.0], [48.0, 32.0], [48.0, 48.0]], dtype=np.float64),
        ]
        out_hv = GO.polish_chain_g1_and_coalesce(hv, S=S, closed=False, err=0.95)
        self.assertEqual(len(out_hv), 2)

        # Part 2: one_smooth micro-cubic: 45 deg sharp corner -> 1.4*S micro-cubic -> 2 deg smooth join to 12*S arc
        r1 = math.radians(45.0)
        r2 = math.radians(47.0)
        r3 = math.radians(82.0)
        p0 = np.array([0.0, 0.0])
        p1 = np.array([8.0 * S, 0.0])
        p2 = p1 + 1.4 * S * np.array([math.cos(r1), math.sin(r1)])
        p3 = p2 + 12.0 * S * np.array([math.cos(0.5 * (r2 + r3)), math.sin(0.5 * (r2 + r3))])
        u1s = np.array([math.cos(r1), math.sin(r1)])
        u1e = np.array([math.cos(r2), math.sin(r2)])
        u3 = np.array([math.cos(r3), math.sin(r3)])
        d1 = p1 - p0
        seg_pre = np.array([p0, p0 + d1 / 3.0, p0 + 2.0 * d1 / 3.0, p1], dtype=np.float64)
        seg_mic = np.array([p1, p1 + 0.46 * S * u1s, p2 - 0.46 * S * u1e, p2], dtype=np.float64)
        ch3 = float(np.hypot(*(p3 - p2)))
        seg_big = np.array([p2, p2 + 0.35 * ch3 * u1e, p3 - 0.35 * ch3 * u3, p3], dtype=np.float64)
        chain_m = [seg_pre, seg_mic, seg_big]
        out_m_f = GO.polish_chain_g1_and_coalesce(chain_m, S=S, closed=False, err=0.95)
        out_m_r = GO.polish_chain_g1_and_coalesce([c[::-1].copy() for c in chain_m[::-1]], S=S, closed=False, err=0.95)
        self.assertEqual(len(out_m_f), 2, f"one_smooth 1.4*S micro-cubic was not absorbed: len={len(out_m_f)}")
        self.assertEqual(len(out_m_r), 2)
        np.testing.assert_allclose(np.array(out_m_f), np.array([c[::-1] for c in out_m_r[::-1]]), atol=1e-6)

    def test_phase20_polish_snaps_lal_rounded_corner_fillet_to_exact_arc(self) -> None:
        import math
        from . import global_optimizer as GO
        from . import svg_emit as SE

        S = 4.0
        r = 3.0 * S
        k = (4.0 / 3.0) * math.tan(math.pi / 8.0) * r
        p_a = np.array([11.85 * S, 0.0])
        p_b = np.array([15.0 * S, 2.85 * S])
        seg1 = np.array([[0.0, 0.0], [3.95 * S, 0.0], [7.90 * S, 0.0], p_a], dtype=np.float64)
        # Slightly asymmetric corner fillet (s=3.15*S, t=2.85*S, tilted handles) -> fails 'a' without Pass D
        seg2 = np.array([
            p_a,
            p_a + np.array([0.92 * k, 0.07 * k]),
            p_b - np.array([0.07 * k, 1.08 * k]),
            p_b,
        ], dtype=np.float64)
        seg3 = np.array([p_b, [15.0 * S, 7.0 * S], [15.0 * S, 11.0 * S], [15.0 * S, 15.0 * S]], dtype=np.float64)
        segs = [seg1, seg2, seg3]
        out_f = GO.polish_chain_g1_and_coalesce(segs, S=S, closed=False, err=0.95)
        out_r = GO.polish_chain_g1_and_coalesce([c[::-1].copy() for c in segs[::-1]], S=S, closed=False, err=0.95)
        self.assertEqual(len(out_f), 3)
        self.assertEqual(len(out_r), 3)
        np.testing.assert_allclose(np.array(out_f), np.array([c[::-1] for c in out_r[::-1]]), atol=1e-6)
        d_str, _ = SE.chain_d(out_f, S=S, ox=0.0, oy=0.0, move=True)
        self.assertIn("a", d_str, f"Snapped L-A-L fillet did not emit circular 'a': {d_str}")
        # Verify <0.5 deg G1 error at both L-A and A-L joins
        u1 = (out_f[0][3] - out_f[0][0])
        t_ms = (out_f[1][1] - out_f[1][0])
        t_me = (out_f[1][3] - out_f[1][2])
        u2 = (out_f[2][3] - out_f[2][0])
        dot1 = float((u1 @ t_ms) / (np.hypot(*u1) * np.hypot(*t_ms)))
        dot2 = float((t_me @ u2) / (np.hypot(*t_me) * np.hypot(*u2)))
        self.assertLess(math.degrees(math.acos(max(-1.0, min(1.0, dot1)))), 0.5)
        self.assertLess(math.degrees(math.acos(max(-1.0, min(1.0, dot2)))), 0.5)

    def test_phase20_color_consolidate_unifies_warm_dark_ink_and_cleans_micro_strays(self) -> None:
        from . import build_planar as BP

        # Part 1: Non-seam JPEG-tinted outline ink (#291715, #150909) must unify into #130709,
        # while seamed chromatic dark plum (#29161d) stays separate.
        svg_dark = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">'
            '<g id="icon-01">'
            '<path stroke="SEAM:#130709:#29161d" fill="none" d="M0 0L10 0"/>'
            '<path fill="#130709" d="M0 0"/><path fill="#150909" d="M1 0"/></g>'
            '<g id="icon-02"><path fill="#291715" d="M0 0"/><path fill="#29161d" d="M1 0"/></g>'
            '</svg>'
        )
        regions_dark = [
            ("#130709", 50000),
            ("#150909", 6000),
            ("#291715", 6000),
            ("#29161d", 4000),
        ]
        _, cmap_dark = BP.consolidate_colors_lab(svg_dark, regions_dark, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap_dark["#150909"], "#130709", f"Near-black ink duplicate did not unify: {cmap_dark}")
        self.assertEqual(cmap_dark["#291715"], "#130709", f"JPEG-tinted outline ink #291715 split from #130709: {cmap_dark}")
        self.assertEqual(cmap_dark["#29161d"], "#29161d", f"Seamed chromatic dark plum #29161d swallowed: {cmap_dark}")

        # Part 2: 6-icon synthetic sheet with 4 micro-strays matching characters/candy failure modes
        svg_strays = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#e57e80" d="M0 0"/><path fill="#c9958e" d="M1 0"/></g>'
            '<g id="icon-02"><path fill="#735452" d="M0 0"/><path fill="#b2d169" d="M1 0"/><path fill="#cce396" d="M2 0"/></g>'
            '<g id="icon-03"><path fill="#a95a2a" d="M0 0"/><path fill="#e57e80" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#71665d" d="M0 0"/><path fill="#b2d169" d="M1 0"/></g>'
            '<g id="icon-05"><path fill="#71665d" d="M0 0"/><path fill="#a9684d" d="M1 0"/></g>'
            '<g id="icon-06"><path fill="#735452" d="M0 0"/><path fill="#a95a2a" d="M1 0"/></g>'
            '</svg>'
        )
        regions_strays = [
            ("#e57e80", 30000),
            ("#b2d169", 24000),
            ("#a95a2a", 18000),
            ("#735452", 12000),
            ("#a9684d", 1300),
            ("#cce396", 670),
            ("#71665d", 430),
            ("#c9958e", 120),
        ]
        _, cmap_strays = BP.consolidate_colors_lab(svg_strays, regions_strays, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap_strays["#c9958e"], "#e57e80", f"Pink micro-stray #c9958e survived: {cmap_strays}")
        self.assertEqual(cmap_strays["#71665d"], "#735452", f"Neutral-taupe micro-stray #71665d survived: {cmap_strays}")
        self.assertEqual(cmap_strays["#cce396"], "#b2d169", f"Light-green micro-stray #cce396 survived: {cmap_strays}")
        self.assertEqual(cmap_strays["#a9684d"], "#a95a2a", f"Brown micro-stray #a9684d survived: {cmap_strays}")

    def test_phase21_dark_ink_lab_and_solid_dark_fill_preserve_dark_plum_cluster(self) -> None:
        from . import palette as PAL

        def _bgr_lab(r: int, g: int, b: int) -> np.ndarray:
            return PAL.bgr_to_lab_f32(np.array([[[b, g, r]]], dtype=np.uint8))[0, 0]

        lab_ink = _bgr_lab(0x13, 0x07, 0x09)
        lab_red_ink = _bgr_lab(0x1f, 0x05, 0x07)
        lab_plum_25 = _bgr_lab(0x25, 0x11, 0x1a)
        lab_plum_29 = _bgr_lab(0x29, 0x16, 0x1d)
        lab_dk_grey = np.array([12.0, 2.0, -2.0], dtype=np.float32)

        self.assertTrue(PAL._is_dark_ink_lab(lab_ink, is_ai=True))
        self.assertTrue(PAL._is_dark_ink_lab(lab_red_ink, is_ai=True))
        self.assertTrue(PAL._is_dark_ink_lab(lab_dk_grey, is_ai=True))
        self.assertFalse(PAL._is_dark_ink_lab(lab_plum_25, is_ai=True), f"#25111a misclassified as outline ink: {lab_plum_25}")
        self.assertFalse(PAL._is_dark_ink_lab(lab_plum_29, is_ai=True), f"#29161d misclassified as outline ink: {lab_plum_29}")

        # Synthetic 4x image with #000000/#130709 outline + thick #25111a dark plum fill (L ~ 7.3, C ~ 12.1)
        H, W = 120, 120
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        den[10:110, 10:110] = (9, 7, 19)    # #130709 outline
        den[25:85, 25:85] = (26, 17, 37)     # #25111a dark plum fill
        fc = np.zeros((H, W), dtype=bool)
        fc[12:108, 12:108] = True
        lab_im = PAL.bgr_to_lab_f32(den)
        C_fc, _ = PAL._cluster_flat_core(lab_im, fc, merge_de=8.5, dark_de=15.0, is_ai=True)
        has_plum_c = any(5.8 <= float(c[0]) <= 12.0 and float(np.hypot(c[1], c[2])) >= 9.0 for c in C_fc)
        self.assertTrue(has_plum_c, f"#25111a dark plum collapsed in _cluster_flat_core: {C_fc}")

        m_plum = np.zeros((H, W), dtype=bool)
        m_plum[25:85, 25:85] = True
        self.assertTrue(PAL._detect_solid_dark_fill(lab_im, fc, m_plum, is_ai=True))

    def test_phase21_merge_similar_preserves_chromatic_dark_plum_next_to_outline(self) -> None:
        from . import region_cleanup as RC

        L = np.zeros((80, 120), dtype=np.int32)
        L[:, 40:120] = 1
        L[60:, 0:25] = 2  # Touches only region 0 (#130709), not region 1 (#29161d)
        cols = {
            0: (19.0, 7.0, 9.0),   # #130709 black outline
            1: (41.0, 22.0, 29.0), # #29161d chromatic dark plum (L=10.1, C=10.9, dRGB=33.3)
            2: (28.0, 20.0, 21.0), # #1c1415 neutral dark AA tint (L~7, C~3.5)
        }
        L_out, cols_out = RC.merge_similar(L, cols, tol=22.0)
        plum_id = int(L_out[20, 75])
        ink_id = int(L_out[20, 30])
        self.assertNotEqual(plum_id, ink_id, f"#29161d collapsed into #130709 in merge_similar: {cols_out}")
        self.assertEqual(int(L_out[70, 10]), ink_id, f"Neutral dark AA strip failed to merge into #130709: {cols_out}")

    def test_phase21_build_background_mask_preserves_warm_cream_bay(self) -> None:
        from . import segment as SEG

        H, W = 120, 120
        den = np.full((H, W, 3), 255, dtype=np.uint8)
        # Black outline border enclosing top/left/right of a 10x24 exterior-touching warm cream notch
        den[16:96, 16:104] = (9, 7, 19)         # #130709
        den[30:90, 30:90] = (215, 240, 249)     # #f9f0d7 warm cream interior
        # Open a 10px narrow cream neck touching white bg on the bottom
        den[90:102, 54:66] = (220, 242, 250)    # #faf2dc diff=35<40, 255-Y=13.5<23, span=30>=20
        # Plus a neutral JPEG white glow bay touching top bg
        den[8:16, 54:66] = (241, 242, 243)      # diff=14, span=2<20 -> neutral glow
        diff = (255 - den.min(axis=2)).astype(np.int32)
        bg = SEG._build_background_mask(den, diff, med=100, glow_px=14)
        self.assertFalse(bool(bg[95, 60]), "Warm cream #faf2dc exterior-adjacent fill falsely marked as background glow")
        self.assertTrue(bool(bg[12, 60]), "Neutral white JPEG glow bay failed to be masked as background")

    def test_phase22_refine_chains_1x_coverage_snaps_shifted_edge_and_exterior_ink(self) -> None:
        from . import topology as TOP

        S, pad = 4, 8
        h, w = 48, 48
        # Test A: 0.35 px shifted teal-vs-white edge snaps to < 0.40 * err_before with reversal symmetry
        raw = np.full((h, w, 3), 255, dtype=np.uint8)
        left_rgb = np.array([30.0, 120.0, 200.0])
        right_rgb = np.array([255.0, 255.0, 255.0])
        x_true = 24.0
        xs_c = np.arange(w) + 0.5
        alpha_x = np.clip(0.5 + (x_true - xs_c) / 1.2, 0.0, 1.0)
        row_rgb = np.clip(np.round(alpha_x[:, None] * left_rgb + (1.0 - alpha_x[:, None]) * right_rgb), 0, 255).astype(np.uint8)
        raw[:, :, :] = row_rgb[None, :, ::-1]

        ys_1x = np.linspace(8.0, 40.0, 33)
        x_shifted = (pad + x_true - 0.35) * S
        pts_fwd = np.column_stack([np.full_like(ys_1x, x_shifted), (pad + ys_1x) * S])
        pts_rev = pts_fwd[::-1].copy()
        pal_rgb = np.array([[30.0, 120.0, 200.0]], dtype=np.float64)
        c_fwd = [dict(v=[0, 1], left=-1, right=0, closed=False, pts=pts_fwd.copy())]
        c_rev = [dict(v=[1, 0], left=0, right=-1, closed=False, pts=pts_rev.copy())]
        TOP.refine_chains_1x_coverage(c_fwd, pal_rgb, raw, pad=pad, S=S)
        TOP.refine_chains_1x_coverage(c_rev, pal_rgb, raw, pad=pad, S=S)

        p_f = c_fwd[0]["pts"]
        np.testing.assert_allclose(p_f[0], pts_fwd[0])
        np.testing.assert_allclose(p_f[-1], pts_fwd[-1])
        np.testing.assert_allclose(p_f, c_rev[0]["pts"][::-1], atol=1e-9)
        err_before = abs(x_shifted - (pad + x_true) * S)
        err_after = abs(float(p_f[10:-10, 0].mean()) - (pad + x_true) * S)
        self.assertLess(err_after, 0.40 * err_before, f"Edge failed <0.40x snap: before={err_before:.2f}, after={err_after:.2f}")

        # Test B: Exterior dark outline (#130709) shifted outward by 0.35 px pulls back; unshifted stays <0.05 px
        raw_ink = np.full((h, w, 3), 255, dtype=np.uint8)
        ink_rgb = np.array([19.0, 7.0, 9.0])
        row_ink = np.clip(np.round(alpha_x[:, None] * ink_rgb + (1.0 - alpha_x[:, None]) * right_rgb), 0, 255).astype(np.uint8)
        raw_ink[:, :, :] = row_ink[None, :, ::-1]
        pal_ink = np.array([[19.0, 7.0, 9.0]], dtype=np.float64)

        x_out = (pad + x_true + 0.35) * S
        pts_out = np.column_stack([np.full_like(ys_1x, x_out), (pad + ys_1x) * S])
        c_out = [dict(v=[0, 1], left=-1, right=0, closed=False, pts=pts_out.copy())]
        TOP.refine_chains_1x_coverage(c_out, pal_ink, raw_ink, pad=pad, S=S)
        err_ink_after = abs(float(c_out[0]["pts"][10:-10, 0].mean()) - (pad + x_true) * S)
        self.assertLess(err_ink_after, 0.40 * err_before, f"Exterior dark ink failed pullback: after={err_ink_after:.2f}")

        x_crisp = (pad + x_true) * S
        pts_crisp = np.column_stack([np.full_like(ys_1x, x_crisp), (pad + ys_1x) * S])
        c_crisp = [dict(v=[0, 1], left=-1, right=0, closed=False, pts=pts_crisp.copy())]
        TOP.refine_chains_1x_coverage(c_crisp, pal_ink, raw_ink, pad=pad, S=S)
        drift_crisp = float(np.abs(c_crisp[0]["pts"][:, 0] - x_crisp).max()) / S
        self.assertLess(drift_crisp, 0.05, f"Unshifted crisp ink drifted {drift_crisp:.4f} px")

    def test_phase23_compact_micro_cubics_corner_suppression_and_short_q_emit(self) -> None:
        import math
        from . import global_optimizer as GO
        from . import svg_emit as SE

        S = 4.0
        # Test A: 0.95*S micro-cubic joined at ~19 deg (dot=0.9455, < 0.966) to a 10*S smooth curve
        # with <= 0.105*S deviation -> Phase 23 Pass B absorbs it into 1 cubic!
        ang_k = math.radians(19.0)
        p0 = np.array([0.0, 0.0])
        p1 = np.array([0.95 * S, 0.0])
        u2s = np.array([math.cos(ang_k), math.sin(ang_k)])
        p2 = p1 + 10.0 * S * np.array([math.cos(math.radians(29.0)), math.sin(math.radians(29.0))])
        u2e = np.array([math.cos(math.radians(39.0)), math.sin(math.radians(39.0))])
        # Sharp corner before micro-cubic (-40 deg) so releasing start tangent allows smooth fit within 0.105*S
        pre = np.array([[-8.0 * S * math.cos(math.radians(40.0)), 8.0 * S * math.sin(math.radians(40.0))],
                        [-4.0 * S * math.cos(math.radians(40.0)), 4.0 * S * math.sin(math.radians(40.0))],
                        [-2.0 * S * math.cos(math.radians(40.0)), 2.0 * S * math.sin(math.radians(40.0))],
                        p0], dtype=np.float64)
        c_mic = np.array([p0, p0 + 0.36 * S * np.array([1.0, 0.0]), p1 - 0.36 * S * np.array([1.0, 0.0]), p1], dtype=np.float64)
        ch2 = float(np.hypot(*(p2 - p1)))
        c_big = np.array([p1, p1 + 0.34 * ch2 * u2s, p2 - 0.34 * ch2 * u2e, p2], dtype=np.float64)
        chain_f = [pre, c_mic, c_big]
        out_f = GO.polish_chain_g1_and_coalesce(chain_f, S=S, closed=False, err=0.95)
        out_r = GO.polish_chain_g1_and_coalesce([c[::-1].copy() for c in chain_f[::-1]], S=S, closed=False, err=0.95)
        self.assertEqual(len(out_f), 2, f"1.1*S micro-cubic with 21-deg join failed Pass B absorption: len={len(out_f)}")
        self.assertEqual(len(out_r), 2)
        np.testing.assert_allclose(np.array(out_f), np.array([c[::-1] for c in out_r[::-1]]), atol=1e-6)

        # Test B: Short 1.8*S cubic with ~0.072*S quad error emits 'q' (and S=4.0 1.5*S 0.032*S bow emits 'l')
        q0 = np.array([0.0, 0.0])
        q1 = np.array([0.9 * S, 1.0 * S])
        q2 = np.array([1.8 * S, 0.0])
        cub_q = np.array([
            q0,
            q0 + 0.57 * (q1 - q0),
            q2 + 0.57 * (q1 - q2),
            q2,
        ], dtype=np.float64)
        d_q, _ = SE.seg_rel(cub_q, S, 0.0, 0.0, (0, 0), line_tol=0.12, arc_tol=0.18, quad_tol=0.22)
        self.assertTrue(d_q.startswith("q"), f"Short 1.8*S cubic with ~0.072*S quad dev did not emit 'q': {d_q}")

        cub_l = np.array([
            [0.0, 0.0],
            [0.5 * S, 0.032 * S],
            [1.0 * S, 0.032 * S],
            [1.5 * S, 0.0],
        ], dtype=np.float64)
        d_l, _ = SE.seg_rel(cub_l, S, 0.0, 0.0, (0, 0), line_tol=0.12, arc_tol=0.18, quad_tol=0.22)
        self.assertTrue(d_l.startswith("l"), f"Short 1.5*S micro-bow (0.032*S) did not emit 'l': {d_l}")

    def test_phase24_whole_icon_bilateral_symmetry_and_asymmetric_rejection(self) -> None:
        from . import topology as TOP

        S = 4.0
        xc = 120.0
        # Build symmetric multi-chain icon:
        # 0: exterior left half (v=0..1), 1: exterior right half (v=1..0),
        # 2: left interior curve (v=0..1), 3: right interior curve (v=1..0)
        ys = np.linspace(20.0, 140.0, 25)
        w_ext = 40.0 * np.sin(np.linspace(0.0, np.pi, 25))
        w_int = 18.0 * np.sin(np.linspace(0.0, np.pi, 25))
        # Subtle asymmetry jitter 0.14*S
        p_ext_l = np.column_stack([xc - w_ext, ys])
        p_ext_l[0, 0] = xc + 0.08 * S
        p_ext_l[-1, 0] = xc - 0.06 * S
        p_ext_l[10, 0] += 0.14 * S

        p_ext_r = np.column_stack([xc + w_ext[::-1], ys[::-1]])
        p_ext_r[0, 0] = p_ext_l[-1, 0]
        p_ext_r[-1, 0] = p_ext_l[0, 0]
        p_ext_r[12, 0] -= 0.12 * S

        p_int_l = np.column_stack([xc - w_int, ys])
        p_int_l[0] = p_ext_l[0].copy()
        p_int_l[-1] = p_ext_l[-1].copy()
        p_int_l[8, 0] -= 0.10 * S

        p_int_r = np.column_stack([xc + w_int[::-1], ys[::-1]])
        p_int_r[0] = p_ext_l[-1].copy()
        p_int_r[-1] = p_ext_l[0].copy()
        p_int_r[14, 0] += 0.11 * S

        pal_rgb = [np.array([250.0, 120.0, 20.0]), np.array([20.0, 10.0, 12.0])]
        # Note orientation: walking down ext_l (top->bot), bg=-1 is right, interior=0 is left -> wait: walking v0->v1 down: left=+x, right=-x!
        # Let left=+x: for ext_l (x<xc), left is region 0, right is -1 (bg). For ext_r (bot->top, walking up), left is -x = region 0, right is +x = -1!
        chains = [
            dict(v=[0, 1], left=0, right=-1, closed=False, pts=p_ext_l.copy()),
            dict(v=[1, 0], left=0, right=-1, closed=False, pts=p_ext_r.copy()),
            dict(v=[0, 1], left=1, right=0, closed=False, pts=p_int_l.copy()),
            dict(v=[1, 0], left=1, right=0, closed=False, pts=p_int_r.copy()),
        ]
        TOP.snap_icon_bilateral_symmetry(chains, pal_rgb, S=S)
        # Watertight check & exact mirror check across axis
        x_sym = float(chains[0]["pts"][0, 0])
        self.assertAlmostEqual(x_sym, float(chains[0]["pts"][-1, 0]), places=5)
        self.assertAlmostEqual(x_sym, float(chains[2]["pts"][0, 0]), places=5)
        np.testing.assert_allclose(chains[0]["pts"][:, 0] + chains[1]["pts"][::-1, 0], 2.0 * x_sym, atol=1e-5)
        np.testing.assert_allclose(chains[0]["pts"][:, 1], chains[1]["pts"][::-1, 1], atol=1e-5)
        np.testing.assert_allclose(chains[2]["pts"][:, 0] + chains[3]["pts"][::-1, 0], 2.0 * x_sym, atol=1e-5)

        # Asymmetric icon (2.5*S stem bulge on right) must stay 100% untouched
        asym = [dict(c, pts=c["pts"].copy()) for c in chains]
        asym[0]["pts"] = p_ext_l.copy()
        asym[1]["pts"] = p_ext_r.copy()
        asym[1]["pts"][12, 0] += 3.0 * S
        orig_pts = [c["pts"].copy() for c in asym]
        TOP.snap_icon_bilateral_symmetry(asym, pal_rgb, S=S)
        for c_out, p0 in zip(asym, orig_pts):
            np.testing.assert_array_equal(c_out["pts"], p0)

    def test_phase24_small_rounded_rect_recall_without_ellipse_false_positive(self) -> None:
        from . import primitives as PR

        S = 4.0
        # 10-point small rounded bar (ratio ~ 3.2, below legacy min_pts=12)
        hw, hh, r_c = 4.8 * S, 1.5 * S, 0.55 * S
        pts_10 = np.array([
            [-(hw - r_c), -hh], [0.0, -hh], [(hw - r_c), -hh],
            [hw, -(hh - r_c)], [hw, (hh - r_c)],
            [(hw - r_c), hh], [0.0, hh], [-(hw - r_c), hh],
            [-hw, (hh - r_c)], [-hw, -(hh - r_c)],
            [-(hw - r_c), -hh],
        ], dtype=np.float64) + np.array([30.0 * S, 30.0 * S])
        pr_rect = PR.fit_primitive(pts_10, S=S, tol=0.38, allow_capsule=True)
        self.assertIsNotNone(pr_rect)
        self.assertEqual(pr_rect["kind"], "rect", f"10-pt small rounded bar rejected or misclassified: {pr_rect}")

        # True rotated ellipse (rx=5*S, ry=2.5*S) must remain 'ellipse'
        th = np.linspace(0.0, 2.0 * np.pi, 49)
        u = 5.0 * S * np.cos(th)
        v = 2.5 * S * np.sin(th)
        ca, sa = np.cos(np.radians(25.0)), np.sin(np.radians(25.0))
        pts_el = np.column_stack([20.0 * S + u * ca - v * sa, 20.0 * S + u * sa + v * ca])
        pr_el = PR.fit_primitive(pts_el, S=S, tol=0.38, allow_capsule=True)
        self.assertIsNotNone(pr_el)
        self.assertEqual(pr_el["kind"], "ellipse", f"True ellipse misclassified as {pr_el}")

    def test_phase25_dark_slate_unification_stray_cleanup_and_enclosed_cream_guard(self) -> None:
        from . import build_planar as BP
        from . import segment as SEG

        # Part 1: #3c2e44 unifies into #403545 while #463751 stays separate; #948f96 / #fff057 / #a9b2a1 clean;
        # and #ffffff NEVER swallows warm cream #f9edd1!
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#403545" d="M0 0"/><path fill="#ffffff" d="M1 0"/>'
            '<path fill="#fdf4e1" d="M2 0"/><path fill="#fed877" d="M3 0"/></g>'
            '<g id="icon-02"><path fill="#3c2e44" d="M0 0"/><path fill="#ababae" d="M1 0"/></g>'
            '<g id="icon-03"><path fill="#463751" d="M0 0"/><path fill="#948f96" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#fff057" d="M0 0"/></g>'
            '<g id="icon-05"><path fill="#ababae" d="M0 0"/><path fill="#fed877" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#403545", 100000),
            ("#ffffff", 40000),
            ("#3c2e44", 60000),
            ("#463751", 61100),
            ("#ababae", 30000),
            ("#fed877", 25000),
            ("#fdf4e1", 2400),
            ("#948f96", 3200),
            ("#fff057", 1184),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#3c2e44"], "#403545", f"Near-identical dark slate #3c2e44 split from #403545: {cmap}")
        self.assertEqual(cmap["#463751"], "#463751", f"Distinct reaper purple #463751 collapsed: {cmap}")
        self.assertEqual(cmap["#fdf4e1"], "#fdf4e1", f"Warm cream #fdf4e1 bleached into #ffffff: {cmap}")
        self.assertEqual(cmap["#948f96"], "#ababae", f"Neutral grey stray #948f96 survived: {cmap}")
        self.assertEqual(cmap["#fff057"], "#fed877", f"Yellow micro-stray #fff057 survived: {cmap}")

        svg_b = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#c6c9cb" d="M0 0"/></g>'
            '<g id="icon-02"><path fill="#a9b2a1" d="M0 0"/></g>'
            '<g id="icon-03"><path fill="#c6c9cb" d="M0 0"/></g>'
            '<g id="icon-04"><path fill="#c6c9cb" d="M0 0"/></g>'
            '</svg>'
        )
        _, cmap_b = BP.consolidate_colors_lab(
            svg_b, [("#c6c9cb", 16000), ("#a9b2a1", 736)], de_tol=BP.CLEAN["palette_de"]
        )
        self.assertEqual(cmap_b["#a9b2a1"], "#c6c9cb", f"Grey-sage micro-stray #a9b2a1 survived: {cmap_b}")

        # Part 2: Warm cream bay (D=40 < 46, raw_diff=35 < 36, span=39 >= 20) adjacent to black outline & bg
        # must NOT be eroded into background by _refine_soft_alpha_mask!
        crop = np.full((64, 64, 3), 255, dtype=np.uint8)
        crop[10:54, 10:54] = (10, 8, 18)        # dark border
        crop[14:46, 14:50] = (215, 239, 253)    # warm cream #fdefd7 (D=40, span=38)
        crop[46:54, 24:40] = (215, 239, 253)    # narrow cream rim touching white bg at y=54
        up = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
        _, _, mask, _ = SEG.upscale_and_mask(crop, S=4, pad=8, up_4x=up)
        py4, px4 = (48 + 8) * 4, (32 + 8) * 4
        self.assertTrue(bool(mask[py4, px4]), "Warm cream exterior rim falsely masked out as pale glow!")

    def test_phase26_cutout_background_eliminates_clippath_with_zero_bleed(self) -> None:
        from . import build_planar as BP
        import resvg_py
        from PIL import Image
        import io

        img = np.full((160, 260, 3), 255, dtype=np.uint8)
        for cx in (70, 190):
            cv2.circle(img, (cx, 80), 42, (34, 34, 34), -1)
            cv2.circle(img, (cx, 80), 36, (79, 83, 217), -1)
            img[44:116, cx:cx + 36] = (183, 122, 51)
            # Re-clip right half to circle interior
            yy, xx = np.ogrid[:160, :260]
            outside_inner = ((xx - cx) ** 2 + (yy - 80) ** 2) > 36 ** 2
            outside_outer = ((xx - cx) ** 2 + (yy - 80) ** 2) > 42 ** 2
            img[outside_inner & ~outside_outer] = (34, 34, 34)
            img[outside_outer] = (255, 255, 255)

        svg_bg, _ = BP.vectorize_array(img, workers=1, ai_upscale=False, include_bg=True, auto_mono=False)
        self.assertNotIn("<clipPath", svg_bg, "include_bg=True must eliminate <clipPath> DOM nodes")
        self.assertNotIn("<defs>", svg_bg, "include_bg=True must eliminate <defs> DOM nodes")
        self.assertIn('<g id="seams"', svg_bg)
        self.assertIn('<path id="background" fill="#ffffff" fill-rule="evenodd"', svg_bg)

        svg_nobg, _ = BP.vectorize_array(img, workers=1, ai_upscale=False, include_bg=False, auto_mono=False)
        self.assertIn("<clipPath", svg_nobg, "include_bg=False must keep <clipPath> on transparent canvas")
        self.assertNotIn('id="background"', svg_nobg)

        png_bg = np.array(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_bg))).convert("RGB"))
        self.assertEqual(png_bg[5, 5].tolist(), [255, 255, 255])
        rgba_no = np.array(Image.open(io.BytesIO(resvg_py.svg_to_bytes(svg_nobg))).convert("RGBA"), dtype=np.float32)
        a = rgba_no[:, :, 3:4] / 255.0
        comp_no = (rgba_no[:, :, :3] * a + 255.0 * (1.0 - a)).astype(np.float32)
        mae = float(np.abs(png_bg.astype(np.float32) - comp_no).mean())
        self.assertLess(mae, 0.5, f"3-layer cutout diverged from clipPath render: mae={mae:.3f}")

    def test_phase27_ai_ringing_fringe_dedup_and_non_ai_ridge_rib(self) -> None:
        from . import segment as SEG
        from . import palette as PAL

        # 1) AI INTER_CUBIC dark ringing fringe (p90_r <= 2.2) merges into solid dark-chocolate outline
        raw1 = np.full((80, 100, 3), 255, np.uint8)
        cv2.rectangle(raw1, (14, 14), (86, 66), (35, 130, 235), -1)
        cv2.rectangle(raw1, (28, 22), (72, 58), (13, 11, 49), 6)
        cv2.rectangle(raw1, (34, 28), (66, 52), (42, 44, 76), -1)
        up1 = cv2.resize(raw1, (400, 320), interpolation=cv2.INTER_CUBIC)
        L1, pal1, _, _ = SEG.segment_sticker(raw1, up_4x=up1)
        pal_y = 0.114 * pal1[:, 0] + 0.587 * pal1[:, 1] + 0.299 * pal1[:, 2]
        darkest_lbl = int(np.argmin(pal_y))
        pad = 32
        dark_frac = float((L1[pad + 80:pad + 96, pad + 128:pad + 272] == darkest_lbl).mean())
        self.assertGreaterEqual(dark_frac, 0.90, f"AI dark ringing fringe stole darkest_lbl: {dark_frac:.2f}")

        # 2) Thick #29161d dark plum fill still stays distinct from #130709 outline
        den_p = np.full((120, 120, 3), 255, np.uint8)
        den_p[10:110, 10:110] = (9, 7, 19)
        den_p[25:95, 25:95] = (29, 22, 41)
        mask_p = np.zeros((120, 120), bool)
        mask_p[10:110, 10:110] = True
        lab_p = PAL.bgr_to_lab_f32(den_p)
        fc_p, rc_p = PAL.detect_flat_and_ridges(den_p, lab_p, mask_p, is_ai=True)
        _, pal_p = PAL.build_adaptive_palette(den_p, lab_p, fc_p, rc_p, is_ai=True, mask=mask_p)
        self.assertGreaterEqual(len(pal_p), 2, f"Thick #29161d fill collapsed into outline: {pal_p.tolist()}")

    def test_phase27b_pale_glow_rejects_warm_jpeg_bay_under_span30(self) -> None:
        from . import segment as SEG

        # Narrow warm-tinted JPEG glow bay (D=35 < 46, raw_diff=35 < 36, span=26 in [20, 30)) touching bg
        # Use saturated interior (diff >= 65) so med >= 65 triggers the pale-glow filter!
        crop = np.full((64, 64, 3), 255, dtype=np.uint8)
        crop[10:54, 10:54] = (10, 8, 18)        # dark outline
        crop[14:46, 14:50] = (30, 80, 180)      # saturated fill so med >= 65
        crop[51:54, 28:36] = (220, 234, 246)    # 3px-tall warm-tinted JPEG glow bay (span=26) touching bg at y=54
        up = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
        _, _, mask, _ = SEG.upscale_and_mask(crop, S=4, pad=8, up_4x=up)
        py4, px4 = (52 + 8) * 4, (32 + 8) * 4
        self.assertFalse(bool(mask[py4, px4]), "Warm-tinted JPEG glow bay (span=26 < 30) falsely kept as foreground!")

        # True warm-cream rim (D=40 < 46, raw_diff=35 < 36, span=38 >= 30) must remain foreground
        crop2 = np.full((64, 64, 3), 255, dtype=np.uint8)
        crop2[10:54, 10:54] = (10, 8, 18)
        crop2[14:46, 14:50] = (30, 80, 180)
        crop2[46:54, 24:40] = (215, 239, 253)   # warm cream rim (span=38) touching bg at y=54
        up2 = cv2.resize(crop2, (256, 256), interpolation=cv2.INTER_NEAREST)
        _, _, mask2, _ = SEG.upscale_and_mask(crop2, S=4, pad=8, up_4x=up2)
        py4_c, px4_c = (48 + 8) * 4, (32 + 8) * 4
        self.assertTrue(bool(mask2[py4_c, px4_c]), "True warm cream rim (span=38 >= 30) falsely masked out!")

    def test_phase27b_dark_chromatic_ink_preserves_distinct_maroon_vs_plum(self) -> None:
        from . import build_planar as BP

        # Warm dark maroon #331416 (ch=17.1, hue=20.6) shares a seam only with #130709,
        # not with cool dark plum #291419 (ch=12.0, hue=4.8), so it must NOT collapse into #291419,
        # while 1-LSB near-duplicate #281419 (ch=11.0, hue=5.2) still unifies into #291419.
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01">'
            '<path fill="#130709" d="M0 0"/><path fill="#291419" d="M1 0"/>'
            '<path fill="none" stroke="SEAM:#130709:#291419" stroke-width="2" d="M1 0 L2 0"/>'
            '<path fill="none" stroke="SEAM:#130709:#331416" stroke-width="2" d="M2 0 L3 0"/>'
            '</g>'
            '<g id="icon-02"><path fill="#281419" d="M0 0"/><path fill="#331416" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#130709", 80000),
            ("#291419", 25000),
            ("#331416", 8000),
            ("#281419", 6000),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#281419"], "#291419", f"Near-duplicate cool plum #281419 split: {cmap}")
        self.assertEqual(cmap["#331416"], "#331416", f"Distinct warm maroon #331416 collapsed into cool plum: {cmap}")

    def test_phase28_multi_neighbor_pinwheel_aa_blob_dissolved(self) -> None:
        from . import region_cleanup as RC

        # Synthetic 4x pinwheel of 6 spoke sectors (purple #8b44ad, orange #ff780e, yellow #ffc82a)
        # with an irregular #e9b074 AA-blend hub (area1 ~ 24 >= 18, thick1 < 0.48) whose den pixels
        # sit inside the 3-color linear-light triangle (each neighbor < 20% border, bypassing 2-way (1)/(1c)).
        H, W = 140, 140
        L = np.zeros((H, W), dtype=np.int32)
        yy, xx = np.mgrid[0:H, 0:W]
        ang = np.arctan2(yy - 70.0, xx - 70.0)
        L[(ang >= -np.pi) & (ang < -2 * np.pi / 3)] = 0
        L[(ang >= -2 * np.pi / 3) & (ang < -np.pi / 3)] = 1
        L[(ang >= -np.pi / 3) & (ang < 0.0)] = 2
        L[(ang >= 0.0) & (ang < np.pi / 3)] = 3
        L[(ang >= np.pi / 3) & (ang < 2 * np.pi / 3)] = 4
        L[(ang >= 2 * np.pi / 3)] = 5
        r = np.hypot(yy - 70.0, xx - 70.0)
        # Thin spoked star hub (area ~ 384 4x-px = 24 1x-px, high perimeter -> thick1 < 0.45)
        arm = np.zeros_like(ang, dtype=bool)
        for a0 in (-2 * np.pi / 3, -np.pi / 3, 0.0, np.pi / 3, 2 * np.pi / 3, np.pi):
            d_a = np.abs((ang - a0 + np.pi) % (2 * np.pi) - np.pi)
            arm |= (d_a < 0.14)
        hub = (r <= 4.5) | ((r <= 18.0) & arm)
        L[hub] = 6

        c_p = [139.0, 68.0, 173.0]   # #8b44ad
        c_o = [255.0, 120.0, 14.0]   # #ff780e
        c_y = [255.0, 200.0, 42.0]   # #ffc82a
        c_blend = [233.0, 176.0, 116.0]  # #e9b074 (3-color linear-light mix)
        cols_rgb = {0: c_p, 1: c_o, 2: c_y, 3: c_p, 4: c_o, 5: c_y, 6: c_blend}
        den = np.zeros((H, W, 3), dtype=np.uint8)
        for cid, rgb in cols_rgb.items():
            den[L == cid] = np.array(rgb[::-1], dtype=np.uint8)
        # Fill hub den pixels with graded 3-way mixtures inside the (p, o, y) triangle
        hy, hx = np.where(hub)
        base_cols = [np.array(c_p), np.array(c_o), np.array(c_y)]
        for idx_p, (y_p, x_p) in enumerate(zip(hy, hx)):
            k0 = idx_p % 3
            c_mix = 0.40 * base_cols[k0] + 0.35 * base_cols[(k0 + 1) % 3] + 0.25 * base_cols[(k0 + 2) % 3]
            den[y_p, x_p] = np.clip(np.round(c_mix[::-1]), 0, 255).astype(np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols_rgb, den, S=4)
        # Region 6 (#e9b074) must be completely dissolved into the real fills!
        self.assertEqual(len(cols_out), 6, f"Pinwheel AA hub #e9b074 survived: {cols_out}")
        for rgb in cols_out.values():
            self.assertGreater(float(np.linalg.norm(np.array(rgb) - np.array(c_blend))), 20.0)

    def test_phase28_real_highlight_preserved_between_three_fills(self) -> None:
        from . import region_cleanup as RC

        # Genuine specular highlight (#c48fdc, thick1 >= 0.85, flat den interior) touching 3 larger fills
        H, W = 120, 120
        L = np.zeros((H, W), dtype=np.int32)
        L[0:60, 0:60] = 0
        L[0:60, 60:120] = 1
        L[60:120, :] = 2
        # Solid circular/elliptical highlight radius ~ 11 (4x px) -> thick1 ~ 1.38 >= 0.85, flat interior
        yy, xx = np.mgrid[0:H, 0:W]
        hl = ((yy - 60.0) ** 2 + (xx - 60.0) ** 2) <= 11.0 ** 2
        L[hl] = 3
        cols_rgb = {
            0: [139.0, 68.0, 173.0],   # #8b44ad
            1: [255.0, 120.0, 14.0],   # #ff780e
            2: [255.0, 200.0, 42.0],   # #ffc82a
            3: [196.0, 143.0, 220.0],  # #c48fdc genuine lavender highlight
        }
        den = np.zeros((H, W, 3), dtype=np.uint8)
        for cid, rgb in cols_rgb.items():
            den[L == cid] = np.array(rgb[::-1], dtype=np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols_rgb, den, S=4)
        self.assertEqual(len(cols_out), 4, f"Genuine flat highlight was wrongly dissolved: {cols_out}")

    def test_phase28_two_neighbor_rim_highlight_preserved(self) -> None:
        from . import region_cleanup as RC

        # Thin rim highlight (#b974cc, thick1 ~ 0.40) wedged against dark outline (#1d090f, lum < 45)
        # and only 2 lighter fills (#8b44ad, #a42171) -> fewer than 3 distinct bright fills, must stay intact.
        H, W = 120, 120
        L = np.zeros((H, W), dtype=np.int32)
        L[:, 0:40] = 0     # dark outline (#1d090f, lum < 45)
        L[0:60, 40:] = 1   # purple fill
        L[60:, 40:] = 2    # magenta fill
        # Thin vertical highlight sliver along x=40..43, y=20..100 (area ~ 240 4x-px = 15 1x-px, thick1 ~ 0.35)
        L[20:100, 40:43] = 3
        cols_rgb = {
            0: [29.0, 9.0, 15.0],      # #1d090f dark outline (lum < 45)
            1: [139.0, 68.0, 173.0],   # #8b44ad
            2: [164.0, 33.0, 113.0],   # #a42171
            3: [185.0, 116.0, 204.0],  # #b974cc rim highlight
        }
        den = np.zeros((H, W, 3), dtype=np.uint8)
        for cid, rgb in cols_rgb.items():
            den[L == cid] = np.array(rgb[::-1], dtype=np.uint8)
        # Slight edge shading on highlight den pixels so IQR >= 18 won't falsely kill it
        den[20:60, 40, :] = np.array([175, 95, 195], dtype=np.uint8)
        den[60:100, 42, :] = np.array([210, 145, 225], dtype=np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols_rgb, den, S=4)
        self.assertIn(3, cols_out, f"2-fill + dark-outline rim highlight #b974cc was wrongly dissolved: {cols_out}")

    def test_phase28_10sector_pinwheel_dissolved(self) -> None:
        from . import region_cleanup as RC

        # 10-sector pinwheel of 3 distinct fill colors with larger AA hub (area1 ~ 44, thick1 ~ 0.52, n_big=10)
        H, W = 180, 180
        L = np.zeros((H, W), dtype=np.int32)
        yy, xx = np.mgrid[0:H, 0:W]
        ang = (np.arctan2(yy - 90.0, xx - 90.0) + np.pi) / (2.0 * np.pi) * 10.0
        sec_idx = np.clip(np.floor(ang).astype(np.int32), 0, 9)
        L[:, :] = sec_idx
        r = np.hypot(yy - 90.0, xx - 90.0)
        arm = np.zeros_like(r, dtype=bool)
        for k_s in range(10):
            a0 = -np.pi + k_s * (2.0 * np.pi / 10.0)
            a_ang = np.arctan2(yy - 90.0, xx - 90.0)
            d_a = np.abs((a_ang - a0 + np.pi) % (2.0 * np.pi) - np.pi)
            arm |= (d_a < 0.11)
        # Larger hub: r<=6.5 plus 10 thin spoke arms -> area1 ~ 44 (in [36, 60)), thick1 ~ 0.52 (in [0.50, 0.65))
        hub = (r <= 6.5) | ((r <= 24.0) & arm)
        L[hub] = 10

        pal3 = [
            [139.0, 68.0, 173.0],   # #8b44ad purple
            [255.0, 120.0, 14.0],   # #ff780e orange
            [255.0, 200.0, 42.0],   # #ffc82a yellow
        ]
        c_blend = [232.0, 168.0, 106.0]  # #e8a86a AA pinwheel center web
        cols_rgb = {k_s: pal3[k_s % 3] for k_s in range(10)}
        cols_rgb[10] = c_blend
        den = np.zeros((H, W, 3), dtype=np.uint8)
        for cid, rgb in cols_rgb.items():
            den[L == cid] = np.array(rgb[::-1], dtype=np.uint8)
        hy, hx = np.where(hub)
        for idx_p, (y_p, x_p) in enumerate(zip(hy, hx)):
            c_mix = (
                0.42 * np.array(pal3[idx_p % 3])
                + 0.33 * np.array(pal3[(idx_p + 1) % 3])
                + 0.25 * np.array(pal3[(idx_p + 2) % 3])
            )
            den[y_p, x_p] = np.clip(np.round(c_mix[::-1]), 0, 255).astype(np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols_rgb, den, S=4)
        self.assertNotIn(10, cols_out, f"10-sector pinwheel hub #e8a86a (area1~44, thick1~0.52) survived: {cols_out}")

    def test_phase29_cocircular_tjunctions_inner_ring(self) -> None:
        from collections import defaultdict
        from . import topology as TOPO
        from . import svg_emit as EMIT

        S = 4.0
        cx, cy, R = 200.0, 200.0, 38.0 * S
        n_sec = 10
        rng = np.random.RandomState(42)
        v_pts = []
        for k in range(n_sec):
            th = 2.0 * np.pi * k / n_sec
            rj = R + rng.uniform(-0.22 * S, 0.22 * S)
            v_pts.append(np.array([cx + rj * np.cos(th), cy + rj * np.sin(th)]))

        chains = []
        # 10 ring chains (left=0 dark ring, right=1..10 fills)
        for k in range(n_sec):
            k2 = (k + 1) % n_sec
            th0 = 2.0 * np.pi * k / n_sec
            th1 = 2.0 * np.pi * (k + 1) / n_sec
            ts = np.linspace(th0, th1, 18)
            r_arr = R + rng.uniform(-0.18 * S, 0.18 * S, size=len(ts))
            pts = np.column_stack([cx + r_arr * np.cos(ts), cy + r_arr * np.sin(ts)])
            pts[0] = v_pts[k].copy()
            pts[-1] = v_pts[k2].copy()
            chains.append(dict(v=[k, k2], pts=pts, left=0, right=k + 1, closed=False))
        # 10 inward radial spoke chains meeting at v=0..9 and center vertex v=10
        v_ctr = np.array([cx, cy])
        for k in range(n_sec):
            k_prev = (k - 1) % n_sec
            ts = np.linspace(0.0, 1.0, 12)
            pts = v_pts[k][None, :] + ts[:, None] * (v_ctr - v_pts[k])[None, :]
            chains.append(dict(v=[k, 10], pts=pts, left=k + 1, right=k_prev + 1, closed=False))

        starts = {l: defaultdict(list) for l in range(n_sec + 1)}
        bg_starts = defaultdict(list)
        ends = {}
        for ci, c in enumerate(chains):
            sv, ev = c["v"][0], c["v"][-1]
            starts[c["left"]][sv].append((ci, False))
            ends[(ci, False)] = ev
            starts[c["right"]][ev].append((ci, True))
            ends[(ci, True)] = sv

        circ_ov = TOPO.align_cocircular_tjunctions(chains, starts, bg_starts, ends, S=S)
        self.assertEqual(len(circ_ov), n_sec, f"Expected all {n_sec} inner ring chains fitted, got {len(circ_ov)}")
        for k in range(n_sec):
            # Junction vertex must lie cleanly on the fitted circle and match spoke endpoint to 0.000
            p_ring = chains[k]["pts"][0]
            p_spoke = chains[n_sec + k]["pts"][0]
            self.assertLess(float(np.hypot(*(p_ring - p_spoke))), 1e-6)
            d_txt, _ = EMIT.chain_d(circ_ov[k], S=S, ox=0.0, oy=0.0)
            self.assertIn("a", d_txt, f"Expected circular arc 'a' on ring chain {k}: {d_txt}")

    def test_phase29_partial_circle_lollipop_silhouette(self) -> None:
        import re
        from . import planar as PL
        from . import svg_emit as EMIT

        S = 4.0
        cx, cy, R = 200.0, 200.0, 41.0 * S
        # 330-deg circular head (from 105 deg around top to 75 deg in screen y-down coords)
        # Note: cos(75)=+0.258, sin(75)=+0.966 -> bottom-right stick join; cos(105)=-0.258, sin(105)=+0.966 -> bottom-left stick join
        thetas = np.linspace(np.radians(105.0), np.radians(435.0), 180, endpoint=True)
        rng = np.random.RandomState(7)
        rad_n = R + rng.uniform(-0.14 * S, 0.14 * S, size=len(thetas))
        head = np.column_stack([cx + rad_n * np.cos(thetas), cy + rad_n * np.sin(thetas)])
        # Rectangular stick going down from bottom-right to bottom-left
        xR, xL = float(head[-1, 0]), float(head[0, 0])
        y_top = float(head[-1, 1])
        y_bot = y_top + 45.0 * S
        stick_r = np.column_stack([np.full(24, xR), np.linspace(y_top, y_bot, 24)])
        stick_b = np.column_stack([np.linspace(xR, xL, 12), np.full(12, y_bot)])
        stick_l = np.column_stack([np.full(24, xL), np.linspace(y_bot, y_top, 24)])
        loop = np.vstack([head, stick_r[1:], stick_b[1:], stick_l[1:]])

        segs = PL.fit_loop(loop, err=0.95, smooth=24, fair=True, S=S, mdl_solver=True)
        d_txt, _ = EMIT.chain_d(segs, S=S, ox=0.0, oy=0.0)
        arc_radii = [float(m) for m in re.findall(r"a(\d+(?:\.\d+)?)\s+\d+(?:\.\d+)?\s+0\s+[01]\s+[01]", d_txt)]
        # Must emit circular arcs around R=41 along the 330-deg head
        head_arcs = [r for r in arc_radii if abs(r - 41.0) <= 0.6]
        self.assertGreaterEqual(len(head_arcs), 3, f"Lollipop head did not lock to circular arcs (arcs={arc_radii}): {d_txt[:200]}")

    def test_phase29_noncircular_rounded_rect_not_snapped(self) -> None:
        from . import topology as TOPO

        S = 4.0
        # 80*4 x 80*4 rounded square (rx=16*S) sampled densely
        pts = []
        x0, y0, w, h, r = 40.0 * S, 40.0 * S, 80.0 * S, 80.0 * S, 16.0 * S
        # top edge + TR arc + right edge + BR arc + bottom edge + BL arc + left edge + TL arc
        for t in np.linspace(x0 + r, x0 + w - r, 24, endpoint=False):
            pts.append([t, y0])
        for th in np.linspace(-np.pi / 2, 0, 12, endpoint=False):
            pts.append([x0 + w - r + r * np.cos(th), y0 + r + r * np.sin(th)])
        for t in np.linspace(y0 + r, y0 + h - r, 24, endpoint=False):
            pts.append([x0 + w, t])
        for th in np.linspace(0, np.pi / 2, 12, endpoint=False):
            pts.append([x0 + w - r + r * np.cos(th), y0 + h - r + r * np.sin(th)])
        for t in np.linspace(x0 + w - r, x0 + r, 24, endpoint=False):
            pts.append([t, y0 + h])
        for th in np.linspace(np.pi / 2, np.pi, 12, endpoint=False):
            pts.append([x0 + r + r * np.cos(th), y0 + h - r + r * np.sin(th)])
        for t in np.linspace(y0 + h - r, y0 + r, 24, endpoint=False):
            pts.append([x0, t])
        for th in np.linspace(np.pi, 1.5 * np.pi, 12, endpoint=False):
            pts.append([x0 + r + r * np.cos(th), y0 + r + r * np.sin(th)])
        arr = np.array(pts, dtype=np.float64)
        self.assertIsNone(TOPO.split_partial_circular_arc_loop(arr, S=S))

    def test_phase29_open_exterior_partial_circle_locked(self) -> None:
        import re
        from . import planar as PL
        from . import svg_emit as EMIT

        S = 4.0
        cx, cy, R = 200.0, 200.0, 41.0 * S
        thetas = np.linspace(np.radians(105.0), np.radians(435.0), 170, endpoint=True)
        head = np.column_stack([cx + R * np.cos(thetas), cy + R * np.sin(thetas)])
        # Append a stick stub at the end so endpoints are fixed open T-junctions
        p_end = head[-1]
        stick = np.column_stack([np.full(20, p_end[0]), np.linspace(p_end[1], p_end[1] + 40.0 * S, 20)])
        open_pts = np.vstack([head, stick[1:]])
        segs = PL.fit_chain(open_pts, err=0.95, smooth=24, fair=True, S=S, mdl_solver=True)
        self.assertLess(float(np.hypot(*(segs[0][0] - open_pts[0]))), 1e-6)
        self.assertLess(float(np.hypot(*(segs[-1][3] - open_pts[-1]))), 1e-6)
        d_txt, _ = EMIT.chain_d(segs, S=S, ox=0.0, oy=0.0)
        arc_radii = [float(m) for m in re.findall(r"a(\d+(?:\.\d+)?)\s+\d+(?:\.\d+)?\s+0\s+[01]\s+[01]", d_txt)]
        self.assertGreaterEqual(sum(1 for r in arc_radii if abs(r - 41.0) <= 0.6), 3, f"Open head failed circle lock: {d_txt[:180]}")

    def test_phase30_ll_kink_coalesces_to_exact_tangent_quad(self) -> None:
        from . import global_optimizer as GO
        from . import svg_emit as EMIT
        from . import bezier_fit as BF

        S = 4.0
        ang = np.radians(7.5)
        def _line_c(a, b):
            d = b - a
            return np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64)

        # Short kink (L1=3.2*S, L2=3.2*S, 7.5 deg): 0.5*h_mid ~ 0.105*S <= 0.11*S -> exact-tangent 'q'
        p0s = np.array([0.0, 0.0])
        p1s = np.array([3.2 * S, 0.0])
        p2s = p1s + np.array([3.2 * S * np.cos(ang), 3.2 * S * np.sin(ang)])
        res_s = GO.polish_chain_g1_and_coalesce([_line_c(p0s, p1s), _line_c(p1s, p2s)], S=S, closed=False, err=0.95)
        self.assertEqual(len(res_s), 1, f"Short 7.5-deg LL kink failed to coalesce: {len(res_s)} segs")
        t_in0 = res_s[0][1] - res_s[0][0]
        t_out1 = res_s[0][3] - res_s[0][2]
        u0 = (p1s - p0s) / np.hypot(*(p1s - p0s))
        u1 = (p2s - p1s) / np.hypot(*(p2s - p1s))
        self.assertGreater(float((t_in0 / np.hypot(*t_in0)) @ u0), np.cos(np.radians(0.5)))
        self.assertGreater(float((t_out1 / np.hypot(*t_out1)) @ u1), np.cos(np.radians(0.5)))
        d_s, _ = EMIT.chain_d(res_s, S=S, ox=0.0, oy=0.0)
        self.assertTrue("q" in d_s or "a" in d_s, f"Expected smooth 'q'/'a' command for short LL kink: {d_s}")

        # Longer kink (L1=11*S, L2=10*S, 7.5 deg): Pass B3 smooths via G1-bisector cubics with exact p1 vertex & <0.5 deg G1
        p0 = np.array([0.0, 0.0])
        p1 = np.array([11.0 * S, 0.0])
        p2 = p1 + np.array([10.0 * S * np.cos(ang), 10.0 * S * np.sin(ang)])
        res = GO.polish_chain_g1_and_coalesce([_line_c(p0, p1), _line_c(p1, p2)], S=S, closed=False, err=0.95)
        self.assertEqual(len(res), 2, f"Expected 2 G1-bisector cubics for long LL kink, got {len(res)} segs")
        self.assertLess(float(np.hypot(*(res[0][3] - p1))), 1e-6, "Long LL kink drifted from junction vertex p1!")
        t_jl = res[0][3] - res[0][2]
        t_jr = res[1][1] - res[1][0]
        self.assertGreater(float((t_jl / np.hypot(*t_jl)) @ (t_jr / np.hypot(*t_jr))), np.cos(np.radians(0.5)))
        t_s0 = res[0][1] - res[0][0]
        t_e1 = res[1][3] - res[1][2]
        u0_l = (p1 - p0) / np.hypot(*(p1 - p0))
        u1_l = (p2 - p1) / np.hypot(*(p2 - p1))
        self.assertGreater(float((t_s0 / np.hypot(*t_s0)) @ u0_l), np.cos(np.radians(0.5)))
        self.assertGreater(float((t_e1 / np.hypot(*t_e1)) @ u1_l), np.cos(np.radians(0.5)))
        d_txt, _ = EMIT.chain_d(res, S=S, ox=0.0, oy=0.0)
        self.assertTrue("c" in d_txt or "q" in d_txt, f"Expected smooth 'c'/'q' commands for long LL kink: {d_txt}")

    def test_phase30_hv_curve_apex_unlocked_while_box_wall_locked(self) -> None:
        from . import global_optimizer as GO

        S = 4.0
        def _line_c(a, b):
            d = b - a
            return np.array([a, a + d / 3.0, a + 2.0 * d / 3.0, b], dtype=np.float64)

        # Case 1: curve apex [+6 deg tilted L (11*S)] - [0 deg horizontal L (12*S)] - [-6 deg tilted L (11*S)]
        a6 = np.radians(6.0)
        q0 = np.array([0.0, 11.0 * S * np.sin(a6)])
        q1 = np.array([11.0 * S * np.cos(a6), 0.0])
        q2 = np.array([q1[0] + 12.0 * S, 0.0])
        q3 = np.array([q2[0] + 11.0 * S * np.cos(a6), q0[1]])
        apex_segs = [_line_c(q0, q1), _line_c(q1, q2), _line_c(q2, q3)]
        res_apex = GO.polish_chain_g1_and_coalesce(apex_segs, S=S, closed=False, err=0.95)
        self.assertLess(len(res_apex), 3, f"Curve-apex horizontal chord stayed locked: {len(res_apex)} segs")

        # Case 2: orthogonal box wall [90 deg vertical (12*S)] - [0 deg horizontal (12*S)] - [90 deg vertical (12*S)]
        b0 = np.array([0.0, 12.0 * S])
        b1 = np.array([0.0, 0.0])
        b2 = np.array([12.0 * S, 0.0])
        b3 = np.array([12.0 * S, 12.0 * S])
        box_segs = [_line_c(b0, b1), _line_c(b1, b2), _line_c(b2, b3)]
        res_box = GO.polish_chain_g1_and_coalesce(box_segs, S=S, closed=False, err=0.95)
        self.assertEqual(len(res_box), 3, f"Box wall corners were wrongly coalesced: {len(res_box)} segs")

    def test_phase30_g1_aligns_lc_cl_and_aa_within_15deg(self) -> None:
        from . import global_optimizer as GO

        S = 4.0
        # 1) L - C join at 12 deg
        p0 = np.array([0.0, 0.0])
        p1 = np.array([10.0 * S, 0.0])
        c_l = np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)
        a12 = np.radians(12.0)
        t12 = np.array([np.cos(a12), np.sin(a12)])
        p2 = p1 + np.array([12.0 * S, 3.0 * S])
        c_r = np.array([p1, p1 + 3.0 * S * t12, p2 - np.array([4.0 * S, 0.5 * S]), p2], dtype=np.float64)
        segs_lc = [c_l, c_r]
        mid_before = 0.125 * c_r[0] + 0.375 * c_r[1] + 0.375 * c_r[2] + 0.125 * c_r[3]
        GO._align_mild_g1(segs_lc, None, closed=False, S=S)
        t_j = (segs_lc[1][1] - segs_lc[1][0])
        u_l = np.array([1.0, 0.0])
        dot_lc = float((t_j / np.hypot(*t_j)) @ u_l)
        self.assertGreater(dot_lc, np.cos(np.radians(0.5)), f"12-deg L-C join not G1 aligned: dot={dot_lc}")
        mid_after = 0.125 * segs_lc[1][0] + 0.375 * segs_lc[1][1] + 0.375 * segs_lc[1][2] + 0.125 * segs_lc[1][3]
        self.assertLessEqual(float(np.hypot(*(mid_after - mid_before))), 0.25 * S)

        # 2) Non-straight C-C / A-A join at 8 deg
        a8 = np.radians(8.0)
        c1 = np.array([[0.0, 0.0], [3.0 * S, 1.0 * S], [7.0 * S, 0.0], [10.0 * S, 0.0]], dtype=np.float64)
        # Note exit tangent of c1 is +x; make entry tangent of c2 tilted +8 deg
        c2 = np.array([[10.0 * S, 0.0], [10.0 * S + 4.0 * S * np.cos(a8), 4.0 * S * np.sin(a8)], [17.0 * S, 3.0 * S], [20.0 * S, 4.0 * S]], dtype=np.float64)
        segs_cc = [c1, c2]
        GO._align_mild_g1(segs_cc, None, closed=False, S=S)
        t1 = (segs_cc[0][3] - segs_cc[0][2]); t1 /= np.hypot(*t1)
        t2 = (segs_cc[1][1] - segs_cc[1][0]); t2 /= np.hypot(*t2)
        self.assertGreater(float(t1 @ t2), np.cos(np.radians(0.5)), f"8-deg C-C join not G1 aligned: dot={float(t1@t2)}")

    def test_phase31_pair_of_sub_1_5px_micro_cubics_coalesces(self) -> None:
        from . import global_optimizer as GO

        S = 4.0
        # Two consecutive <1.2*S micro-cubics with midpoint offset ~0.125*S (> 0.105*S) and hard exterior corners
        p0 = np.array([0.0, 0.0])
        p1 = np.array([0.9 * S, 0.25 * S])
        p2 = np.array([1.7 * S, 0.70 * S])
        c1 = np.array([p0, np.array([0.30 * S, -0.06 * S]), np.array([0.62 * S, 0.22 * S]), p1], dtype=np.float64)
        c2 = np.array([p1, np.array([1.22 * S, 0.28 * S]), np.array([1.50 * S, 0.45 * S]), p2], dtype=np.float64)
        c0 = np.array([[0.0, 6.0 * S], [0.0, 4.0 * S], [0.0, 2.0 * S], p0], dtype=np.float64)
        c3 = np.array([p2, np.array([p2[0], p2[1] + 2.0 * S]), np.array([p2[0], p2[1] + 4.0 * S]), np.array([p2[0], p2[1] + 6.0 * S])], dtype=np.float64)
        res = GO.polish_chain_g1_and_coalesce([c0, c1, c2, c3], S=S, closed=False, err=0.95)
        self.assertEqual(len(res), 3, f"Pair of <1.5*S micro-cubics failed to coalesce: {len(res)} segs")

    def test_phase31_short_cubic_emits_quad_or_line_cleanly_at_S4(self) -> None:
        from . import svg_emit as EMIT

        S = 4.0
        # 1.2*S cubic with parallel endpoint tangents (det_r == 0 -> has_ray=False) and dev=0.065*S (>0.04*S)
        # Wait: mild S-inflection dev=0.065*S has q1 midpoint right on chord, max err < 0.07*S
        c = np.array([
            [10.0 * S, 10.0 * S],
            [10.40 * S, 10.065 * S],
            [10.80 * S, 9.935 * S],
            [11.20 * S, 10.00 * S],
        ], dtype=np.float64)
        cmd_f, end_f = EMIT.seg_rel(c, S=S, ox=0.0, oy=0.0, cur=(1000, 1000))
        self.assertTrue(cmd_f.startswith("q") or cmd_f.startswith("l"), f"Expected 'q' or 'l' for short 1.2*S cubic, got {cmd_f}")
        c_rev = c[::-1].copy()
        cmd_r, _ = EMIT.seg_rel(c_rev, S=S, ox=0.0, oy=0.0, cur=end_f)
        self.assertEqual(cmd_f[0], cmd_r[0])

    def test_phase31_short_s_inflection_emits_line_reversibly(self) -> None:
        from . import svg_emit as EMIT

        S = 4.0
        # 1.4*S S-inflection with dev_max = 0.20*S -> actual curve-to-chord max error ~0.0577*S <= 0.072*S
        c_s = np.array([
            [10.0 * S, 10.0 * S],
            [(10.0 + 1.4 / 3.0) * S, 10.20 * S],
            [(10.0 + 2.8 / 3.0) * S, 9.80 * S],
            [11.4 * S, 10.0 * S],
        ], dtype=np.float64)
        cmd_f, end_f = EMIT.seg_rel(c_s, S=S, ox=0.0, oy=0.0, cur=(1000, 1000))
        self.assertTrue(cmd_f.startswith("l"), f"Expected 'l' for flat-curve S-inflection at S=4, got {cmd_f}")
        cmd_r, _ = EMIT.seg_rel(c_s[::-1].copy(), S=S, ox=0.0, oy=0.0, cur=end_f)
        self.assertTrue(cmd_r.startswith("l"), f"Reversed S-inflection did not emit 'l': {cmd_r}")
        c_s1 = c_s / S
        cmd_s1, _ = EMIT.seg_rel(c_s1, S=1.0, ox=0.0, oy=0.0, cur=(1000, 1000), line_tol=0.12, arc_tol=0.18, quad_tol=0.22)
        self.assertTrue(cmd_s1.startswith("c"), f"S=1.0 path changed unexpectedly: {cmd_s1}")

    def test_phase31_S1_monochrome_unchanged(self) -> None:
        from . import svg_emit as EMIT

        # S=1.0 path must stay 100% invariant (exact quadratic elevated to cubic -> 'q')
        c_q = np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 1.0], [3.0, 3.0]], dtype=np.float64)
        cmd, end = EMIT.seg_rel(c_q, S=1.0, ox=0.0, oy=0.0, cur=(0, 0), line_tol=0.12, arc_tol=0.18, quad_tol=0.22)
        self.assertEqual(end, (300, 300))
        self.assertEqual(cmd, "q3 0 3 3")
        c_l = np.array([[0.0, 0.0], [1.0, 0.02], [2.0, 0.02], [3.0, 0.0]], dtype=np.float64)
        cmd_l, _ = EMIT.seg_rel(c_l, S=1.0, ox=0.0, oy=0.0, cur=(0, 0), line_tol=0.12, arc_tol=0.18, quad_tol=0.22)
        self.assertEqual(cmd_l, "l3 0")

    def test_phase32_cross_icon_near_dup_under_500px_merges(self) -> None:
        from . import build_planar as BP

        # Under <200 1x-px (180*16=2880 < 3200), cross-icon purple #69286e merges into #512d66 (578*16=9248),
        # whereas at 480 1x-px (7680 >= 3200), #69286e stays separate to preserve share_dE>5.
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#512d66" d="M0 0"/></g>'
            '<g id="icon-02"><path fill="#69286e" d="M0 0"/></g>'
            '<g id="icon-03"><path fill="#ff780e" d="M0 0"/></g>'
            '<g id="icon-04"><path fill="#8b44ad" d="M0 0"/></g>'
            '</svg>'
        )
        regions_small = [
            ("#ff780e", 80000),
            ("#8b44ad", 50000),
            ("#512d66", 9248),   # 578 * 16
            ("#69286e", 2880),   # 180 * 16 (< 200 1x-px)
        ]
        _, cmap_small = BP.consolidate_colors_lab(svg, regions_small, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap_small["#69286e"], "#512d66", f"Cross-icon <200px purple #69286e failed to merge: {cmap_small}")

        regions_480 = [
            ("#ff780e", 80000),
            ("#8b44ad", 50000),
            ("#512d66", 9248),   # 578 * 16
            ("#69286e", 7680),   # 480 * 16 (>= 200 1x-px distinct fill)
        ]
        _, cmap_480 = BP.consolidate_colors_lab(svg, regions_480, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap_480["#69286e"], "#69286e", f"Distinct 480px purple #69286e was over-merged: {cmap_480}")

    def test_phase32_tiny_single_icon_speck_merges_while_highlight_and_accent_preserved(self) -> None:
        from . import build_planar as BP

        # #ffe99e (5px, 1 icon) pale/neutral speck merges into #f9dbb2 (5346px),
        # while multi-icon highlight #c48fdc (6 icons) and distinct vivid teal accent #48a895 stay separate.
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#f9dbb2" d="M0 0"/><path fill="#ffe99e" d="M1 0"/>'
            '<path fill="none" stroke="SEAM:#f9dbb2:#ffe99e" stroke-width="2" d="M0 0 L1 0"/></g>'
            '<g id="icon-02"><path fill="#b667d1" d="M0 0"/><path fill="#c48fdc" d="M1 0"/></g>'
            '<g id="icon-03"><path fill="#c48fdc" d="M0 0"/><path fill="#70904d" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#c48fdc" d="M0 0"/><path fill="#48a895" d="M1 0"/></g>'
            '<g id="icon-05"><path fill="#c48fdc" d="M0 0"/></g>'
            '<g id="icon-06"><path fill="#c48fdc" d="M0 0"/></g>'
            '<g id="icon-07"><path fill="#c48fdc" d="M0 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#f9dbb2", 85536),  # 5346 * 16
            ("#70904d", 32000),
            ("#b667d1", 18352),
            ("#c48fdc", 4688),   # 293 * 16 across 6 icons -> real highlight
            ("#48a895", 1968),   # 123 * 16 vivid distinct teal accent
            ("#ffe99e", 80),     # 5 * 16 tiny speck
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#ffe99e"], "#f9dbb2", f"Tiny 5px speck #ffe99e stayed unmerged: {cmap}")
        self.assertEqual(cmap["#c48fdc"], "#c48fdc", f"Multi-icon highlight #c48fdc was wrongly swallowed: {cmap}")
        self.assertEqual(cmap["#48a895"], "#48a895", f"Vivid distinct accent #48a895 was wrongly swallowed: {cmap}")

    def test_phase32_bright_eye_iris_preserved(self) -> None:
        from . import build_planar as BP

        # Bright yellow eye iris #ffda84 (L=88.4 >= 82.0, a_r=5600, ic_r=2) shares a seam with
        # golden fill #ffcf6e (a_m=60000) and sits alongside #ffd048 (a_m=45000) & non-seam #fcd275 (a_m=6500).
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#ffcf6e" d="M0 0"/><path fill="#ffda84" d="M1 0"/>'
            '<path fill="none" stroke="SEAM:#ffcf6e:#ffda84" stroke-width="2" d="M0 0 L1 0"/></g>'
            '<g id="icon-02"><path fill="#ffd048" d="M0 0"/><path fill="#ffda84" d="M1 0"/></g>'
            '<g id="icon-03"><path fill="#fcd275" d="M0 0"/><path fill="#180a10" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#8b44ad" d="M0 0"/><path fill="#ffcf6e" d="M1 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#ffcf6e", 60000),
            ("#ffd048", 45000),
            ("#180a10", 30000),
            ("#8b44ad", 20000),
            ("#fcd275", 6500),
            ("#ffda84", 5600),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#ffda84"], "#ffda84", f"Bright eye iris #ffda84 wrongly collapsed: {cmap}")

    def test_phase33_local_sliver_merge_and_shadow_preservation(self) -> None:
        import cv2
        from . import region_cleanup as RC

        S = 4
        # (a) case1 ultra-diffuse (dE~19, ratio~0.29) + (b) case3 diffuse bright tip + (c) case4 thin sliver + thick shadow preserved
        L = np.full((160, 240), 0, dtype=np.int32)  # Region 0: main purple #8b44ad (dominant fill)
        L[10:20, 10:90] = 1     # Region 1: thin purple rim sliver (#703196, thick~1.11 < 1.38, area1=50 < 125) -> case4 merges into 0
        L[10:20, 90:130] = 2    # Region 2: orange neighbor (#ff780e) so Region 1 has >= 2 neighbors
        L[40:100, 10:60] = 3    # Region 3: thick purple cel-shadow (#703196, thick~3.41, area1=187.5) -> MUST preserve!
        L[40:100, 60:110] = 4   # Region 4: main yellow (#ffc82a, area1=187.5)
        L[40:76, 110:134] = 5   # Region 5: ultra-diffuse dark-yellow sliver (#ffa719, area1=54, ratio=0.29) -> case1 merges into 4
        L[118:150, 110:158] = 6 # Region 6: bright highlight (#ffdc7a, area1=96)
        L[110:118, 110:158] = 7 # Region 7: diffuse bright tip (#ffdd3b, area1=24 < 36, thick~0.86 < 0.95) -> case3 merges into 6

        cols = {
            0: np.array([139.0, 68.0, 173.0]),   # #8b44ad
            1: np.array([112.0, 49.0, 150.0]),   # #703196 (thin sliver)
            2: np.array([255.0, 120.0, 14.0]),   # #ff780e
            3: np.array([112.0, 49.0, 150.0]),   # #703196 (thick shadow)
            4: np.array([255.0, 200.0, 42.0]),   # #ffc82a
            5: np.array([255.0, 167.0, 25.0]),   # #ffa719
            6: np.array([255.0, 220.0, 122.0]),  # #ffdc7a
            7: np.array([255.0, 221.0, 59.0]),   # #ffdd3b
        }
        den = np.zeros((160, 240, 3), dtype=np.uint8)
        for rid, rgb in cols.items():
            den[L == rid] = np.clip(np.round(rgb[::-1]), 0, 255).astype(np.uint8)
        # Create diffuse transitions across 5<->4 and 7<->6 without blurring nearby purple Region 0
        den54 = np.where((L == 5)[..., None], cols[5][::-1], cols[4][::-1]).astype(np.uint8)
        den54 = cv2.GaussianBlur(den54, (17, 17), 5.0)
        m_diff54 = np.zeros(L.shape, dtype=bool)
        m_diff54[40:76, 102:118] = True
        den[m_diff54] = den54[m_diff54]

        den76 = np.where((L == 7)[..., None], cols[7][::-1], cols[6][::-1]).astype(np.uint8)
        den76 = cv2.GaussianBlur(den76, (21, 21), 6.0)
        m_diff76 = np.zeros(L.shape, dtype=bool)
        m_diff76[112:124, 110:158] = True
        den[m_diff76] = den76[m_diff76]

        L_out, cols_out = RC.merge_blur_transitions_mdl(L, cols, den, S=S)
        # Keep main purple (0), orange (2), thick shadow (3), main yellow (4), highlight (6) -> 5 regions left
        self.assertEqual(len(cols_out), 5, f"Expected regions 1, 5, 7 merged and 3 preserved (5 left), got {len(cols_out)}: {cols_out}")
        # Thick shadow pixels (row 70, col 35) must keep their own distinct region vs Region 0 (row 70, col 5)
        self.assertNotEqual(int(L_out[70, 35]), int(L_out[70, 5]), "Thick deliberate cel-shadow was wrongly swallowed!")
        # Thin rim sliver (row 15, col 50) must merge into main purple (row 70, col 5)
        self.assertEqual(int(L_out[15, 50]), int(L_out[70, 5]), "Thin low-saliency rim sliver failed to merge via case4!")
        # Ultra-diffuse yellow sliver (row 58, col 120) must merge into main yellow (row 70, col 80)
        self.assertEqual(int(L_out[58, 120]), int(L_out[70, 80]), "Ultra-diffuse yellow sliver failed to merge via case1!")
        # Diffuse bright tip (row 114, col 130) must merge into highlight (row 130, col 130)
        self.assertEqual(int(L_out[114, 130]), int(L_out[130, 130]), "Diffuse bright highlight tip failed to merge via case3!")

    def test_phase34_cocircular_tjunction_indented_and_hooked_spokes(self) -> None:
        import math
        from collections import defaultdict
        from . import topology as TOP

        S = 4.0
        cx, cy, R = 200.0, 200.0, 38.0 * S
        n_segs = 12
        n_pts = 32
        chains = []
        v_coords = []
        for k in range(n_segs):
            th = (2.0 * math.pi * k) / n_segs
            r_v = R - (0.65 * S if k in (0, 3, 6, 9) else 0.0)
            th_v = th + (0.04 if k == 1 else 0.0)  # ~1.5*S azimuthal shift on k=1
            v_coords.append(np.array([cx + r_v * math.cos(th_v), cy + r_v * math.sin(th_v)], dtype=np.float64))

        for k in range(n_segs):
            th0 = (2.0 * math.pi * k) / n_segs
            th1 = (2.0 * math.pi * ((k + 1) % n_segs)) / n_segs
            if th1 < th0:
                th1 += 2.0 * math.pi
            ts = np.linspace(th0, th1, n_pts)
            pts = np.column_stack([cx + R * np.cos(ts), cy + R * np.sin(ts)])
            pts[0] = v_coords[k].copy()
            pts[-1] = v_coords[(k + 1) % n_segs].copy()
            # Smoothly blend 3 samples near indented vertices without moving m_trim..end-m_trim
            if k in (0, 1, 3, 6, 9):
                d0 = pts[0] - np.array([cx + R * math.cos(th0), cy + R * math.sin(th0)])
                pts[1] += 0.6 * d0
                pts[2] += 0.3 * d0
            kn = (k + 1) % n_segs
            if kn in (0, 1, 3, 6, 9):
                d1 = pts[-1] - np.array([cx + R * math.cos(th1), cy + R * math.sin(th1)])
                pts[-2] += 0.6 * d1
                pts[-3] += 0.3 * d1
            chains.append({"pts": pts, "closed": False, "v": (k, kn), "left": 0, "right": 1})

        # Add hooked radial spoke at k=1: body along true radius at th=2*pi/12, tip hooked over last 2.5*S
        th_sp = (2.0 * math.pi * 1) / n_segs
        u_rad = np.array([math.cos(th_sp), math.sin(th_sp)], dtype=np.float64)
        cen = np.array([cx, cy], dtype=np.float64)
        n_sp = 60
        i1 = int(round(2.5 * S))
        rs = R - np.arange(n_sp, dtype=np.float64) * 1.0
        sp_pts = cen[None, :] + rs[:, None] * u_rad[None, :]
        p_anc = sp_pts[i1].copy()
        for j in range(i1):
            t_j = j / float(i1)
            sp_pts[j] = (1.0 - t_j) * v_coords[1] + t_j * p_anc
        chains.append({"pts": sp_pts, "closed": False, "v": (1, 100), "left": 2, "right": 3})

        # Add clean spoke at k=0 to test spoke tapering
        u_r0 = np.array([1.0, 0.0], dtype=np.float64)
        sp0 = cen[None, :] + rs[:, None] * u_r0[None, :]
        sp0[0] = v_coords[0].copy()
        chains.append({"pts": sp0, "closed": False, "v": (0, 101), "left": 3, "right": 4})

        starts = {0: defaultdict(list)}
        ends = {}
        for k in range(n_segs):
            e_t = (k, False)
            starts[0][k].append(e_t)
            ends[e_t] = (k + 1) % n_segs

        ov = TOP.align_cocircular_tjunctions(chains, starts, None, ends, S=S)
        self.assertEqual(len(ov), n_segs, f"Expected all {n_segs} loop chains overridden, got {len(ov)}")
        for k in range(n_segs):
            p_end = np.asarray(chains[k]["pts"][0], dtype=np.float64)
            self.assertAlmostEqual(float(np.hypot(*(p_end - cen))), R, delta=1e-2)
        # Watertight at k=1 and k=0, and hooked spoke ci=12 straightened near true radius
        self.assertLess(float(np.hypot(*(chains[12]["pts"][0] - chains[1]["pts"][0]))), 1e-6)
        self.assertLess(float(np.hypot(*(chains[13]["pts"][0] - chains[0]["pts"][0]))), 1e-6)
        v_tip = chains[12]["pts"][i1] - chains[12]["pts"][0]
        v_body = chains[12]["pts"][min(n_sp - 1, int(round(8.5 * S)))] - chains[12]["pts"][i1]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float((v_tip @ v_body) / (np.hypot(*v_tip) * np.hypot(*v_body)))))))
        self.assertLess(ang, 10.0, f"Hooked spoke failed to straighten: remaining angle={ang:.2f}deg")

    def test_phase34_post_cleanup_1e_cascading_aa_bridge(self) -> None:
        from . import region_cleanup as RC

        S = 4
        L = np.full((120, 120), 1, dtype=np.int32)  # Region 1: #8b44ad (left/top)
        L[:, 60:] = 2                              # Region 2: #ff780e (right)
        L[72:, :] = 3                              # Region 3: #ffc82a (bottom)
        # Central 3-way AA-bridge tan sliver (#e9b074): 3x40 = 120 px4 = 7.5 px^2, thick1 ~ 0.35 < 0.50
        L[32:72, 58:61] = 4
        # Shielding sliver 5 (#703196, 2x38 = 76 px4 = 4.75 px^2, thick1 ~ 0.24) covering >35% of Region 4's border
        # so Pass 0 absorbs 5 into Region 1 (3a) while Region 4 dissolves via (1e) once exposed on the next pass.
        L[32:70, 56:58] = 5
        # Secondary tiny 3-way pinwheel hub 6 elsewhere that triggers changed_1e=True on Pass 0
        # so the cascading dissolution of Region 4 exercises the Pass 2 only_1e cleanup loop.
        L[70:73, 20:32] = 6
        L[70:73, 32:40] = 2

        cols = {
            1: np.array([139.0, 68.0, 173.0]),   # #8b44ad
            2: np.array([255.0, 120.0, 14.0]),   # #ff780e
            3: np.array([255.0, 200.0, 42.0]),   # #ffc82a
            4: np.array([233.0, 176.0, 116.0]),  # #e9b074 (3-way AA bridge)
            5: np.array([128.0, 62.0, 162.0]),   # #803ea2 (within dc<24 of #8b44ad -> absorbed by (3a) into 1)
            6: np.array([233.0, 176.0, 116.0]),  # #e9b074 tiny 3-way hub on Pass 0
        }
        den = np.zeros((120, 120, 3), dtype=np.uint8)
        for rid, rgb in cols.items():
            den[L == rid] = np.clip(np.round(rgb[::-1]), 0, 255).astype(np.uint8)
        # Give region 4 and region 6 multi-fill mixed gradients (den_iqr >= 25) so (1e) recognizes them as AA webs
        den[32:72, 58:60] = cols[1][::-1].astype(np.uint8)
        den[32:72, 60:61] = cols[2][::-1].astype(np.uint8)
        den[64:72, 58:61] = cols[3][::-1].astype(np.uint8)
        den[70:72, 20:26] = cols[1][::-1].astype(np.uint8)
        den[70:72, 26:32] = cols[2][::-1].astype(np.uint8)
        den[72:73, 20:32] = cols[3][::-1].astype(np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols, den, S=S)
        # Center coordinates [32:72, 58:61] should no longer contain any #e9b074 region
        center_rids = set(int(u) for u in np.unique(L_out[32:72, 58:61]))
        tan_remaining = [
            rid for rid in center_rids
            if rid in cols_out and float(np.linalg.norm(cols_out[rid] - cols[4])) < 5.0
        ]
        self.assertEqual(tan_remaining, [], f"3-way AA bridge #e9b074 failed to dissolve after shielding sliver cleared: {cols_out}")

    def test_phase35_dehallucinate_rejects_asymmetric_u_capsule(self) -> None:
        import cv2
        from . import primitives as PR

        S = 4
        pad = 8
        H, W = 60, 40
        bg_rgb = np.array([32, 4, 6], dtype=np.uint8)
        fg_rgb = np.array([233, 176, 116], dtype=np.uint8)

        def _make_raw(round_top: bool):
            hi = np.full((H * S, W * S, 3), bg_rgb[::-1], dtype=np.uint8)
            x0, x1 = 17 * S, 23 * S  # width = 6 * S
            y0, y1 = 8 * S, 50 * S   # height = 42 * S
            r = 3 * S
            hi[y0 + (r if round_top else 0) : y1 - r, x0:x1] = fg_rgb[::-1]
            # Round bottom corners (y in y1-r..y1)
            cv2.circle(hi, (x0 + r, y1 - r), r, fg_rgb[::-1].tolist(), -1)
            if round_top:
                cv2.circle(hi, (x0 + r, y0 + r), r, fg_rgb[::-1].tolist(), -1)
            return cv2.resize(hi, (W, H), interpolation=cv2.INTER_AREA)

        L = np.zeros(((H + 2 * pad) * S, (W + 2 * pad) * S), dtype=np.int32)
        L[(8 + pad) * S : (50 + pad) * S, (17 + pad) * S : (23 + pad) * S] = 1
        pal_rgb = [tuple(int(v) for v in bg_rgb), tuple(int(v) for v in fg_rgb)]
        pr = {
            "kind": "rect",
            "cx": float((20 + pad) * S),
            "cy": float((29 + pad) * S),
            "w": float(42 * S),
            "h": float(6 * S),
            "r": float(3 * S),
            "rot": 90.0,
        }
        res_u = PR.dehallucinate_rect_radius_1x(pr, L, pal_rgb, _make_raw(round_top=False), pad=pad, S=S)
        self.assertIsNone(res_u, f"Asymmetric flat-top/round-bottom U-stick should reject capsule prim, got {res_u}")
        res_sym = PR.dehallucinate_rect_radius_1x(pr, L, pal_rgb, _make_raw(round_top=True), pad=pad, S=S)
        self.assertIsNotNone(res_sym)
        self.assertEqual(res_sym["kind"], "rect")

    def test_phase35_1e_lab_assigns_warm_pinwheel_center_to_orange(self) -> None:
        from . import region_cleanup as RC

        S = 4
        L = np.full((120, 120), 1, dtype=np.int32)  # Region 1: #8b44ad (purple)
        L[:, 60:] = 2                              # Region 2: #ff780e (orange)
        L[56:, :60] = 3                            # Region 3: #ffc82a (yellow, balanced 3-way border 10:13:15)
        L[60:, 60:] = 3
        L[48:64, 58:61] = 4                        # Region 4: small 3-way warm AA bridge touching 1, 2, 3

        cols = {
            1: np.array([139.0, 68.0, 173.0]),   # #8b44ad
            2: np.array([255.0, 120.0, 14.0]),   # #ff780e
            3: np.array([255.0, 200.0, 42.0]),   # #ffc82a
            4: np.array([212.0, 138.0, 118.0]),  # warm AA bridge within hull(1,2,3) & <42 RGB of den_mean
        }
        den = np.zeros((120, 120, 3), dtype=np.uint8)
        for rid, rgb in cols.items():
            den[L == rid] = np.clip(np.round(rgb[::-1]), 0, 255).astype(np.uint8)
        # Warm 1x center pixel RGB (205, 125, 116): closer in sRGB to purple (104.2 vs 113.7), closer in Lab to orange (55.6 vs 67.1)
        den[48:50, 58:61] = cols[1][::-1].astype(np.uint8)
        den[50:54, 58:61] = cols[3][::-1].astype(np.uint8)
        den[54:64, 58:61] = np.array([116, 125, 205], dtype=np.uint8)

        L_out, cols_out = RC.absorb_halos(L, cols, den, S=S)
        # Identify orange region at (row=30, col=90) and check warm center pixel (row=58, col=59) went to orange
        orange_id = int(L_out[30, 90])
        self.assertEqual(int(L_out[58, 59]), orange_id, f"Expected warm center pixel assigned to orange ({orange_id}), got {L_out[58, 59]} in {cols_out}")

    def test_phase36_prune_thin_aa_ribbons_preserves_outlined_thin_fill(self) -> None:
        from . import palette as PAL

        # Body (#685165), Outline (#000000), Thin Leg Fill (#482b40), Genuine AA Ribbon (#503848)
        pal_bgr = np.array(
            [
                [101, 81, 104],  # 0: body (anchor)
                [0, 0, 0],       # 1: outline (dark anchor)
                [64, 43, 72],    # 2: thin leg fill surrounded >90% by outline with 6px touch to body
                [72, 56, 80],    # 3: genuine AA ribbon sandwiched ~50/50 between body and outline
            ],
            dtype=np.uint8,
        )
        C_arr = PAL.bgr_to_lab_f32(pal_bgr.reshape(1, -1, 3)).reshape(-1, 3).astype(np.float32)

        H, W = 90, 90
        mask = np.ones((H, W), dtype=bool)
        seed_lbl = np.full((H, W), 1, dtype=np.int32)  # dark outline background
        seed_lbl[:35, :] = 0                           # body anchor (>15% seeds)

        # Outlined thin leg fill (label 2): 3px tall x 60px wide -> p90 < 4.2, ring mostly outline (1),
        # touching body (0) for only a 6px strip on top-left corner (< 5% of ring)
        seed_lbl[50:54, 15:75] = 2
        seed_lbl[46:50, 15:21] = 0  # 6px incidental touch between label 2 and body 0

        # Genuine thin AA ribbon (label 3): 2px tall x 30px wide right along the 0/1 border -> ~50/50 contact
        seed_lbl[34:36, 45:75] = 3

        pure_seeds = seed_lbl >= 0
        lab = PAL.bgr_to_lab_f32(pal_bgr[seed_lbl].astype(np.uint8))
        ys, xs = np.where(pure_seeds)
        out_lbl, K_out = PAL._prune_thin_aa_ribbons(lab, pure_seeds, ys, xs, seed_lbl.copy(), C_arr.copy(), mask, is_ai=True)

        self.assertEqual(K_out, 3, f"Expected 3 kept labels (ribbon 3 pruned, thin leg fill 2 kept), got {K_out}")
        # Leg fill interior pixels must retain their distinct label (not merged into body or outline)
        leg_lbl = int(out_lbl[51, 50])
        self.assertNotIn(leg_lbl, (int(out_lbl[10, 10]), int(out_lbl[70, 70])), "Outlined thin leg fill should not be pruned!")

    def test_phase36_unmix_rescues_noncollinear_gap_and_blocks_sharp_edge_halo(self) -> None:
        from . import unmix as UNM

        # 1. Non-collinear 3-way gap: body, eye, cheek (BGR)
        pal_bgr = np.array([[101, 82, 105], [34, 19, 36], [65, 117, 240]], dtype=np.uint8)
        mask = np.ones((24, 24), dtype=bool)
        seed = np.full((24, 24), -1, dtype=np.int32)
        seed[2:6, 8:16] = 0     # body (d=6 from gap)
        seed[9:15, 4:8] = 1     # eye (d=3)
        seed[10:16, 12:18] = 2  # cheek (d=2)
        den = np.zeros((24, 24, 3), dtype=np.uint8)
        for k in range(3):
            den[seed == k] = pal_bgr[k]
        den[seed < 0] = pal_bgr[0]
        den[11, 10] = np.array([73, 63, 137], dtype=np.uint8)
        L = UNM.unmix_edges(den, mask, seed, pal_bgr, smooth_sigma=0.5)
        self.assertEqual(int(L[11, 10]), 0, f"Expected gap pixel rescued back to body (0), got {L[11, 10]}")

        # 2. Sharp 2-color edge: black vs yellow with nearby olive seed must not get olive halo
        pal_bgr2 = np.array([[0, 0, 0], [0, 220, 255], [20, 100, 115]], dtype=np.uint8)
        mask2 = np.ones((20, 20), dtype=bool)
        seed2 = np.full((20, 20), -1, dtype=np.int32)
        seed2[:, :8] = 0
        seed2[:, 11:] = 1
        seed2[:5, 8:11] = 2
        den2 = np.zeros((20, 20, 3), dtype=np.uint8)
        for k in range(3):
            den2[seed2 == k] = pal_bgr2[k]
        den2[9, 9] = np.array([0, 110, 128], dtype=np.uint8)
        L2 = UNM.unmix_edges(den2, mask2, seed2, pal_bgr2, smooth_sigma=0.5)
        self.assertIn(int(L2[9, 9]), (0, 1), f"Sharp 2-color edge should pick black/yellow, not olive (2), got {L2[9, 9]}")

    def test_phase37_short_leg_ll_kink_coalesce_after_deloop(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        ang = math.radians(6.0)
        p0 = np.array([0.0, 0.0])
        p1 = np.array([6.0 * S, 0.0])
        p2 = p1 + np.array([1.3 * S * math.cos(ang), 1.3 * S * math.sin(ang)])
        p3 = p2 + np.array([6.0 * S * math.cos(ang), 6.0 * S * math.sin(ang)])
        c0 = np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1])
        u_mid = (p2 - p1) / math.hypot(*(p2 - p1))
        # Short 1.3*S micro-cubic with backward handles: _deloop_short_cubics flattens it to L -> 6 deg LL kink
        c1 = np.array([p1, p1 - 0.3 * S * u_mid, p2 + 0.3 * S * u_mid, p2])
        c2 = np.array([p2, p2 + (p3 - p2) / 3.0, p2 + 2.0 * (p3 - p2) / 3.0, p3])

        out = GO.polish_chain_g1_and_coalesce([c0, c1, c2], S=S, closed=False, err=0.95)
        # No short-leg 1..15 deg L-L kinks may survive
        for k in range(len(out) - 1):
            s_a, s_b = out[k], out[k + 1]
            t1 = GO._unit(s_a[3] - s_a[2])
            t2 = GO._unit(s_b[1] - s_b[0])
            join_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(t1 @ t2)))))
            if GO._is_straight_cubic(s_a, S=S) and GO._is_straight_cubic(s_b, S=S):
                self.assertFalse(1.0 < join_deg < 15.0, f"Residual LL kink ({join_deg:.2f} deg) after Pass B3a")
            else:
                self.assertLess(join_deg, 1.0, f"Expected G1 smooth join (<1 deg), got {join_deg:.2f} deg")

    def test_phase37_svg_emit_promotes_clean_circular_and_elliptical_arcs_color(self) -> None:
        import math
        from . import svg_emit as SE

        S = 4.0
        # 1. Circular arc (tan_err = 0.012 < 0.016, radial error between 0.09*S and 0.12*S)
        R = 40.0 * S
        th = math.radians(90.0)
        p0a = np.array([R, 0.0])
        p3a = np.array([R * math.cos(th), R * math.sin(th)])
        k_c = (4.0 / 3.0) * math.tan(0.25 * th) * R
        t0a = np.array([-math.sin(0.012), math.cos(0.012)])
        t1a = np.array([math.sin(th - 0.012), -math.cos(th - 0.012)])
        c_circ = np.array([p0a, p0a + 1.15 * k_c * t0a, p3a + 0.85 * k_c * t1a, p3a])
        cmd_c_strict, _ = SE.seg_rel(c_circ, S=S, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.089)
        cmd_c, _ = SE.seg_rel(c_circ, S=S, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.12)
        self.assertFalse(cmd_c_strict.startswith("a"), f"Expected old 0.09*S cap to reject arc, got {cmd_c_strict}")
        self.assertTrue(cmd_c.startswith("a"), f"Expected circular 'a' emission at S=4 with c_arc_lim=0.125*S, got {cmd_c}")

        # 2. Rotated elliptical arc with G1-safe tangents (cos > 0.9997) and radial error in (0.065*S, 0.095*S)
        phi = math.radians(30.0)
        rx, ry = 30.0 * S, 14.0 * S
        def _rot(vx, vy):
            return np.array([math.cos(phi) * vx - math.sin(phi) * vy, math.sin(phi) * vx + math.cos(phi) * vy])
        a1 = math.radians(60.0)
        p0e = _rot(rx, 0.0)
        p3e = _rot(rx * math.cos(a1), ry * math.sin(a1))
        t0e = _rot(0.0, ry); t0eu = t0e / math.hypot(*t0e)
        t1e = _rot(rx * math.sin(a1), -ry * math.cos(a1)); t1eu = t1e / math.hypot(*t1e)
        dth_err = 0.015
        t0ep = np.array([math.cos(dth_err) * t0eu[0] - math.sin(dth_err) * t0eu[1], math.sin(dth_err) * t0eu[0] + math.cos(dth_err) * t0eu[1]])
        t1ep = np.array([math.cos(-dth_err) * t1eu[0] - math.sin(-dth_err) * t1eu[1], math.sin(-dth_err) * t1eu[0] + math.cos(-dth_err) * t1eu[1]])
        det_p = t0ep[0] * (-t1ep[1]) - t0ep[1] * (-t1ep[0])
        dp = p3e - p0e
        s_p = (dp[0] * (-t1ep[1]) - dp[1] * (-t1ep[0])) / det_p
        q1p = p0e + s_p * t0ep
        w_con = math.cos(0.5 * a1)
        f_c = (4.0 / 3.0) * (w_con / (1.0 + w_con))
        c_ell = np.array([p0e, p0e + 1.025 * f_c * (q1p - p0e), p3e + 0.985 * f_c * (q1p - p3e), p3e])
        cmd_e_strict, _ = SE.seg_rel(c_ell, S=S, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.064)
        cmd_e, _ = SE.seg_rel(c_ell, S=S, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.12)
        self.assertFalse(cmd_e_strict.startswith("a"), f"Expected old 0.065*S cap to reject ellipse, got {cmd_e_strict}")
        self.assertTrue(cmd_e.startswith("a"), f"Expected elliptical 'a' emission at S=4 with el_lim=0.095*S, got {cmd_e}")

        # 3. Monochrome path (S=1.0) leaves rotated elliptical promotion disabled and obeys arc_tol=0.12 cap
        cmd_m, _ = SE.seg_rel(c_ell / S, S=1.0, ox=0.0, oy=0.0, cur=(0, 0), arc_tol=0.12)
        self.assertFalse(cmd_m.startswith("a"), f"Expected monochrome S=1.0 to keep S<=1.5 behavior without rotated ellipse 'a', got {cmd_m}")

    def test_phase38_scan_locked_straight_runs_rejects_gentle_arc_plateau_keeps_box_wall(self) -> None:
        import math
        from . import curve_solver as CS

        S = 4.0
        # 1. Gentle circular arc (R = 70*S, span = 36 deg, ~44px) must NOT lock a flat interior chord
        R = 70.0 * S
        n_arc = max(12, int(round((R * math.radians(36.0)) / 2.0)) + 1)
        th = np.linspace(-math.radians(18.0), math.radians(18.0), n_arc)
        Q_arc = np.stack([R * np.cos(th), R * np.sin(th)], axis=1)
        runs_arc = CS._scan_locked_straight_runs(Q_arc, S=S, closed_loop=False)
        self.assertEqual(runs_arc, [], f"Gentle smooth arc should not produce locked flat runs, got {runs_arc}")

        # 2. Genuine 20*S straight wall flanked by tight 3*S-radius 90deg corners MUST still lock
        r_c = 3.0 * S
        th_l = np.linspace(math.pi, math.pi / 2.0, 10, endpoint=False)
        c_l = np.stack([-10.0 * S + r_c * np.cos(th_l), -r_c + r_c * np.sin(th_l)], axis=1)
        xs_w = np.linspace(-10.0 * S, 10.0 * S, int(round(20.0 * S / 2.0)) + 1)
        wall = np.stack([xs_w, np.zeros_like(xs_w)], axis=1)
        th_r = np.linspace(math.pi / 2.0, 0.0, 10)[1:]
        c_r = np.stack([10.0 * S + r_c * np.cos(th_r), -r_c + r_c * np.sin(th_r)], axis=1)
        Q_wall = np.vstack([c_l, wall, c_r])
        runs_wall = CS._scan_locked_straight_runs(Q_wall, S=S, closed_loop=False)
        self.assertEqual(len(runs_wall), 1, f"Expected 1 locked straight wall between tight corners, got {runs_wall}")

    def test_phase39_align_mild_g1_weighted_long_arcs_symmetric(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # Asymmetric curved cubics (4*S and 24*S) meeting at a 10 deg kink:
        # length-weighted alignment absorbs more angle in the short handle so both shifts stay bounded.
        ang = math.radians(10.0)
        p0 = np.array([0.0, 0.0])
        pm = np.array([4.0 * S, 0.0])
        u2 = np.array([math.cos(ang), math.sin(ang)])
        p3 = pm + 24.0 * S * u2
        # Give c1 and c2 slight curvature perpendicular to their chords so neither is classified straight
        c1 = np.array([p0, p0 + np.array([1.33 * S, -0.45 * S]), pm - np.array([1.33 * S, 0.0]), pm], dtype=np.float64)
        n2_perp = np.array([-u2[1], u2[0]])
        c2 = np.array([pm, pm + 8.0 * S * u2, p3 - 8.0 * S * u2 + 1.2 * S * n2_perp, p3], dtype=np.float64)

        fwd = [c1.copy(), c2.copy()]
        GO._align_mild_g1(fwd, ["C", "C"], closed=False, S=S)
        t1 = (fwd[0][3] - fwd[0][2]) / np.hypot(*(fwd[0][3] - fwd[0][2]))
        t2 = (fwd[1][1] - fwd[1][0]) / np.hypot(*(fwd[1][1] - fwd[1][0]))
        join_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(t1 @ t2)))))
        self.assertLess(join_deg, 0.5, f"Expected weighted G1 alignment < 0.5 deg, got {join_deg:.3f} deg")

        rev = [c2[::-1].copy(), c1[::-1].copy()]
        GO._align_mild_g1(rev, ["C", "C"], closed=False, S=S)
        rev_back = [c[::-1].copy() for c in rev[::-1]]
        self.assertTrue(np.allclose(fwd[0], rev_back[0], atol=1e-12) and np.allclose(fwd[1], rev_back[1], atol=1e-12))

    def test_phase39_polish_ll_20deg_bend_and_lc_g1(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # 1. Non-HV 20 deg L-L bend -> smoothed to < 0.5 deg G1
        a1 = math.radians(15.0)
        a2 = math.radians(35.0)
        u1 = np.array([math.cos(a1), math.sin(a1)])
        u2 = np.array([math.cos(a2), math.sin(a2)])
        p0 = np.array([0.0, 0.0])
        pm = p0 + 10.0 * S * u1
        p2 = pm + 10.0 * S * u2
        c1 = np.array([p0, p0 + (pm - p0) / 3.0, p0 + 2.0 * (pm - p0) / 3.0, pm], dtype=np.float64)
        c2 = np.array([pm, pm + (p2 - pm) / 3.0, pm + 2.0 * (p2 - pm) / 3.0, p2], dtype=np.float64)
        sm = GO.polish_chain_g1_and_coalesce([c1, c2], S=S, closed=False)
        t_out = (sm[0][3] - sm[0][2]) / np.hypot(*(sm[0][3] - sm[0][2]))
        t_in = (sm[1][1] - sm[1][0]) / np.hypot(*(sm[1][1] - sm[1][0]))
        deg_ll = math.degrees(math.acos(max(-1.0, min(1.0, float(t_out @ t_in)))))
        self.assertLess(deg_ll, 0.5, f"Expected 20 deg L-L bend smoothed to < 0.5 deg, got {deg_ll:.3f}")

        # 2. 90 deg HV box corner stays sharp (~90 deg)
        h0 = np.array([0.0, 0.0]); h1 = np.array([12.0 * S, 0.0]); h2 = np.array([12.0 * S, 12.0 * S])
        ch = np.array([h0, h0 + (h1 - h0) / 3.0, h0 + 2.0 * (h1 - h0) / 3.0, h1], dtype=np.float64)
        cv = np.array([h1, h1 + (h2 - h1) / 3.0, h1 + 2.0 * (h2 - h1) / 3.0, h2], dtype=np.float64)
        box = GO.polish_chain_g1_and_coalesce([ch, cv], S=S, closed=False)
        tb1 = (box[0][3] - box[0][2]) / np.hypot(*(box[0][3] - box[0][2]))
        tb2 = (box[1][1] - box[1][0]) / np.hypot(*(box[1][1] - box[1][0]))
        deg_box = math.degrees(math.acos(max(-1.0, min(1.0, float(tb1 @ tb2)))))
        self.assertGreater(deg_box, 85.0, f"Expected 90 deg HV box corner preserved, got {deg_box:.2f}")

        # 3. 15 deg L-C join -> aligned to < 0.5 deg G1
        p_l0 = np.array([0.0, 0.0]); p_lm = np.array([3.0 * S, 0.0])
        ang_c = math.radians(15.0)
        uc = np.array([math.cos(ang_c), math.sin(ang_c)])
        nc = np.array([-uc[1], uc[0]])
        p_ce = p_lm + 6.0 * S * uc + 1.0 * S * nc
        cl = np.array([p_l0, p_l0 + (p_lm - p_l0) / 3.0, p_l0 + 2.0 * (p_lm - p_l0) / 3.0, p_lm], dtype=np.float64)
        cc = np.array([p_lm, p_lm + 2.0 * S * uc, p_ce - 2.0 * S * uc + 0.5 * S * nc, p_ce], dtype=np.float64)
        lc = GO.polish_chain_g1_and_coalesce([cl, cc], S=S, closed=False)
        tl = (lc[0][3] - lc[0][2]) / np.hypot(*(lc[0][3] - lc[0][2]))
        tc = (lc[1][1] - lc[1][0]) / np.hypot(*(lc[1][1] - lc[1][0]))
        deg_lc = math.degrees(math.acos(max(-1.0, min(1.0, float(tl @ tc)))))
        self.assertLess(deg_lc, 0.5, f"Expected 15 deg L-C join aligned to < 0.5 deg, got {deg_lc:.3f}")

    def test_phase39_pass_d_micro_fillet_snaps_to_circular_arc(self) -> None:
        import math
        from . import global_optimizer as GO
        from . import svg_emit as SE

        S = 4.0
        # 90 deg corner fillet with chord Lm ~ 0.735*S (< 0.8*S old floor, r_f ~ 0.52*S > 0.5*S svg_emit floor)
        r = 0.52 * S
        k = (4.0 / 3.0) * math.tan(math.pi / 8.0) * r
        p0 = np.array([0.0, 0.0])
        pa = np.array([5.0 * S, 0.0])
        pb = np.array([5.0 * S + r, r])
        p3 = np.array([5.0 * S + r, 5.0 * S])
        seg_p = np.array([p0, p0 + (pa - p0) / 3.0, p0 + 2.0 * (pa - p0) / 3.0, pa], dtype=np.float64)
        # Perturb middle fillet tangents ~10 deg so Pass D aligns & snaps to exact circular arc
        ang_p = math.radians(10.0)
        seg_m = np.array([
            pa,
            pa + k * np.array([math.cos(ang_p), math.sin(ang_p)]),
            pb - k * np.array([math.sin(ang_p), math.cos(ang_p)]),
            pb,
        ], dtype=np.float64)
        seg_n = np.array([pb, pb + (p3 - pb) / 3.0, pb + 2.0 * (p3 - pb) / 3.0, p3], dtype=np.float64)
        out = GO.polish_chain_g1_and_coalesce([seg_p, seg_m, seg_n], S=S, closed=False)
        self.assertEqual(len(out), 3)
        cmd_m, _ = SE.seg_rel(out[1], S=S, ox=0.0, oy=0.0, cur=(int(round(pa[0] / S * 100.0)), int(round(pa[1] / S * 100.0))))
        self.assertTrue(cmd_m.startswith("a"), f"Expected micro-fillet to snap to circular arc 'a', got {cmd_m}")

    def test_phase39b_prim_loop_d_circle_and_ellipse_zero_pole_kink(self) -> None:
        import math
        import re
        from . import primitives as PR

        S = 4.0

        def _check_loop(pr):
            d_fwd = PR.prim_loop_d(pr, S=S, ox=0.0, oy=0.0, rev=False)
            d_rev = PR.prim_loop_d(pr, S=S, ox=0.0, oy=0.0, rev=True)
            pat = re.compile(
                r"^M(-?[\d.]+) (-?[\d.]+)"
                r"A(-?[\d.]+) (-?[\d.]+) (-?[\d.]+) 0 ([01]) (-?[\d.]+) (-?[\d.]+)"
                r"A(-?[\d.]+) (-?[\d.]+) (-?[\d.]+) 0 ([01]) (-?[\d.]+) (-?[\d.]+)z$"
            )
            mf = pat.match(d_fwd)
            mr = pat.match(d_rev)
            self.assertIsNotNone(mf, f"Unexpected prim_loop_d format: {d_fwd}")
            self.assertIsNotNone(mr, f"Unexpected rev prim_loop_d format: {d_rev}")
            x0, y0 = float(mf.group(1)), float(mf.group(2))
            rx_e, ry_e, rot_e = float(mf.group(3)), float(mf.group(4)), float(mf.group(5))
            sweep_e = int(mf.group(6))
            x1, y1 = float(mf.group(7)), float(mf.group(8))
            x2, y2 = float(mf.group(13)), float(mf.group(14))
            self.assertEqual((x0, y0), (x2, y2))
            # Shared boundary endpoints remain identical on rev=True
            self.assertEqual((x0, y0), (float(mr.group(1)), float(mr.group(2))))
            self.assertEqual((x1, y1), (float(mr.group(7)), float(mr.group(8))))
            self.assertNotEqual(mf.group(6), mr.group(6))
            chord = math.hypot(x1 - x0, y1 - y0)
            self.assertLessEqual(2.0 * rx_e, chord + 1e-9, f"2*rx ({2*rx_e}) > chord ({chord}) causes pole kink in {d_fwd}")

            # Verify exact W3C SVG arc pole tangent kink < 0.1 deg between arc 1 end and arc 2 start at (x1, y1)
            rad = math.radians(rot_e)
            cr, sr = math.cos(rad), math.sin(rad)
            dx2, dy2 = 0.5 * (x0 - x1), 0.5 * (y0 - y1)
            x1p = cr * dx2 + sr * dy2
            y1p = -sr * dx2 + cr * dy2
            rx_s, ry_s = rx_e, ry_e
            lam = (x1p * x1p) / (rx_s * rx_s) + (y1p * y1p) / (ry_s * ry_s)
            if lam > 1.0:
                s = math.sqrt(lam)
                rx_s *= s
                ry_s *= s
            denom = rx_s * rx_s * y1p * y1p + ry_s * ry_s * x1p * x1p
            num = max(0.0, rx_s * rx_s * ry_s * ry_s - denom)
            coef = math.sqrt(num / denom) * (1.0 if sweep_e == 1 else -1.0)
            cxp = coef * rx_s * y1p / ry_s
            cyp = coef * (-ry_s) * x1p / rx_s
            sgn = 1.0 if sweep_e == 1 else -1.0
            # At pole p1 = (-x1p, -y1p): arc1 ends with center (cxp, cyp); arc2 starts with center (-cxp, -cyp)
            v1 = (-sgn * rx_s * (-y1p - cyp) / ry_s, sgn * ry_s * (-x1p - cxp) / rx_s)
            v2 = (-sgn * rx_s * (-y1p + cyp) / ry_s, sgn * ry_s * (-x1p + cxp) / rx_s)
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            dot_p = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            pole_kink_deg = math.degrees(math.acos(dot_p))
            self.assertLess(pole_kink_deg, 0.1, f"Pole kink {pole_kink_deg:.3f} deg in {d_fwd}")

        _check_loop({"kind": "circle", "cx": 77.285 * S, "cy": 52.69 * S, "rx": 0.896 * S, "ry": 0.896 * S, "rot": 0.0, "cw": True})
        _check_loop({"kind": "ellipse", "cx": 42.13 * S, "cy": 88.47 * S, "rx": 6.43 * S, "ry": 3.17 * S, "rot": 33.7, "cw": False})

    def test_phase39b_pass_b3_smooths_15deg_kink_next_to_hv_wall(self) -> None:
        import math
        from . import global_optimizer as GO

        S = 4.0
        # 1. 7.0*S tilted line meeting a 9.3*S vertical HV wall at 15 deg -> smoothed to < 0.5 deg G1
        p0 = np.array([120.35 * S, 504.80 * S])
        pm = np.array([122.15 * S, 511.53 * S])
        p2 = np.array([122.15 * S, 520.84 * S])
        c1 = np.array([p0, p0 + (pm - p0) / 3.0, p0 + 2.0 * (pm - p0) / 3.0, pm], dtype=np.float64)
        c2 = np.array([pm, pm + (p2 - pm) / 3.0, pm + 2.0 * (p2 - pm) / 3.0, p2], dtype=np.float64)
        sm = GO.polish_chain_g1_and_coalesce([c1, c2], S=S, closed=False)
        t_out = (sm[0][3] - sm[0][2]) / np.hypot(*(sm[0][3] - sm[0][2]))
        t_in = (sm[1][1] - sm[1][0]) / np.hypot(*(sm[1][1] - sm[1][0]))
        deg_15 = math.degrees(math.acos(max(-1.0, min(1.0, float(t_out @ t_in)))))
        self.assertLess(deg_15, 0.5, f"Expected 15 deg L-L kink next to vertical wall smoothed < 0.5 deg, got {deg_15:.3f}")

        # 2. 90 deg HV box corner stays sharp (> 85 deg)
        b0 = np.array([0.0, 0.0]); b1 = np.array([18.0 * S, 0.0]); b2 = np.array([18.0 * S, 18.0 * S])
        bh = np.array([b0, b0 + (b1 - b0) / 3.0, b0 + 2.0 * (b1 - b0) / 3.0, b1], dtype=np.float64)
        bv = np.array([b1, b1 + (b2 - b1) / 3.0, b1 + 2.0 * (b2 - b1) / 3.0, b2], dtype=np.float64)
        box = GO.polish_chain_g1_and_coalesce([bh, bv], S=S, closed=False)
        tb1 = (box[0][3] - box[0][2]) / np.hypot(*(box[0][3] - box[0][2]))
        tb2 = (box[1][1] - box[1][0]) / np.hypot(*(box[1][1] - box[1][0]))
        deg_box = math.degrees(math.acos(max(-1.0, min(1.0, float(tb1 @ tb2)))))
        self.assertGreater(deg_box, 85.0, f"Expected 90 deg HV box corner preserved, got {deg_box:.2f}")

    def test_phase39c_scan_locked_straight_runs_unlocks_organic_egg_shoulder_keeps_box_walls(self) -> None:
        import math
        from . import curve_solver as CS

        S = 4.0
        # 1. Organic egg/pumpkin shoulder: 9.3*S near-vertical tangent transitioning into an R=40*S arc -> unlocked!
        r_arc = 40.0 * S
        th_e = np.linspace(-math.radians(30.0), 0.0, 24, endpoint=False)
        arc_part = np.stack([r_arc * (np.cos(th_e) - 1.0), r_arc * np.sin(th_e)], axis=1)
        ys_v = np.linspace(0.0, 9.3 * S, int(round(9.3 * S / 2.0)) + 1)
        vert_part = np.stack([np.zeros_like(ys_v), ys_v], axis=1)
        Q_egg = np.vstack([arc_part, vert_part])
        runs_egg = CS._scan_locked_straight_runs(Q_egg, S=S, closed_loop=False)
        self.assertEqual(runs_egg, [], f"Organic shoulder should not lock straight vertical run, got {runs_egg}")

        # 2. Genuine 10*S straight wall flanked by 2.5*S 90-deg rounded-rect corners -> MUST keep 1 locked run!
        r_c = 2.5 * S
        th_l = np.linspace(math.pi, math.pi / 2.0, 10, endpoint=False)
        c_l = np.stack([-5.0 * S + r_c * np.cos(th_l), -r_c + r_c * np.sin(th_l)], axis=1)
        xs_w = np.linspace(-5.0 * S, 5.0 * S, int(round(10.0 * S / 2.0)) + 1)
        wall = np.stack([xs_w, np.zeros_like(xs_w)], axis=1)
        th_r = np.linspace(math.pi / 2.0, 0.0, 10)[1:]
        c_r = np.stack([5.0 * S + r_c * np.cos(th_r), -r_c + r_c * np.sin(th_r)], axis=1)
        Q_box = np.vstack([c_l, wall, c_r])
        runs_box = CS._scan_locked_straight_runs(Q_box, S=S, closed_loop=False)
        self.assertEqual(len(runs_box), 1, f"Expected 10*S box wall with 2.5*S corners to stay locked, got {runs_box}")

    def test_phase40_near_identical_seam_unifies_while_real_shading_stays_separate(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200">'
            '<g id="icon-01"><path fill="#c2e6ed" d="M0 0"/><path fill="#beeaec" d="M1 0"/>'
            '<path stroke="SEAM:#beeaec:#c2e6ed" fill="none" d="M0 0L1 0"/></g>'
            '<g id="icon-02"><path fill="#e8a86a" d="M0 0"/><path fill="#de9b5c" d="M1 0"/>'
            '<path stroke="SEAM:#de9b5c:#e8a86a" fill="none" d="M0 0L1 0"/></g>'
            '<g id="icon-03"><path fill="#c2e6ed" d="M0 0"/><path fill="#e8a86a" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#e8a86a" d="M0 0"/></g>'
            '<g id="icon-05"><path fill="#e8a86a" d="M0 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#e8a86a", 219760),
            ("#c2e6ed", 78288),
            ("#de9b5c", 14912),
            ("#beeaec", 12448),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#beeaec"], "#c2e6ed", f"Near-identical seam pair should unify: {cmap}")
        self.assertEqual(cmap["#de9b5c"], "#de9b5c", f"Real cel-shading seam pair must stay separate: {cmap}")

    def test_phase40_disjoint_cross_icon_near_dups_unify_without_collapsing_chroma_distinct_robe(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="200">'
            '<g id="icon-01"><path fill="#403545" d="M0 0"/></g>'
            '<g id="icon-02"><path fill="#f15709" d="M0 0"/><path fill="#463751" d="M1 0"/></g>'
            '<g id="icon-03"><path fill="#da580d" d="M0 0"/><path fill="#533b4f" d="M1 0"/></g>'
            '<g id="icon-04"><path fill="#da580d" d="M0 0"/><path fill="#533b4f" d="M1 0"/></g>'
            '<g id="icon-05"><path fill="#533b4f" d="M0 0"/></g>'
            '<g id="icon-06"><path fill="#533b4f" d="M0 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#403545", 100000),
            ("#f15709", 73000),
            ("#463751", 73000),
            ("#da580d", 22000),
            ("#533b4f", 21000),
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#da580d"], "#f15709", f"Disjoint orange near-dup should unify: {cmap}")
        self.assertEqual(cmap["#533b4f"], "#463751", f"Disjoint 4-icon purple near-dup should unify: {cmap}")
        self.assertEqual(cmap["#463751"], "#463751", f"Chroma-distinct #463751 must not collapse into #403545: {cmap}")

    def test_phase40_single_icon_isolum_low_chroma_seam_smudge_merges(self) -> None:
        from . import build_planar as BP

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="500" height="200">'
            '<g id="icon-01"><path fill="#695265" d="M0 0"/><path fill="#784b5d" d="M1 0"/>'
            '<path fill="#8e7189" d="M2 0"/>'
            '<path stroke="SEAM:#695265:#784b5d" fill="none" d="M0 0L1 0"/>'
            '<path stroke="SEAM:#695265:#8e7189" fill="none" d="M0 0L2 0"/></g>'
            '<g id="icon-02"><path fill="#695265" d="M0 0"/></g>'
            '<g id="icon-03"><path fill="#695265" d="M0 0"/></g>'
            '<g id="icon-04"><path fill="#695265" d="M0 0"/></g>'
            '<g id="icon-05"><path fill="#695265" d="M0 0"/></g>'
            '</svg>'
        )
        regions = [
            ("#695265", 320000),
            ("#784b5d", 6900),   # ic=1, dL=0.3, dRGB=18.4, d94=6.71 -> merges
            ("#8e7189", 6900),   # ic=1, dL~12.6 > 1.8, dRGB~47 -> stays separate
        ]
        _, cmap = BP.consolidate_colors_lab(svg, regions, de_tol=BP.CLEAN["palette_de"])
        self.assertEqual(cmap["#784b5d"], "#695265", f"Single-icon iso-lum seam smudge should merge: {cmap}")
        self.assertEqual(cmap["#8e7189"], "#8e7189", f"Higher-contrast shade must stay separate: {cmap}")


if __name__ == "__main__":
    unittest.main()
