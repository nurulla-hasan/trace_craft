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
        self.assertIn(h["aiUpscalerBackend"], ("onnx", "realesrgan", "none"))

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


if __name__ == "__main__":
    unittest.main()
