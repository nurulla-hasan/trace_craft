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


if __name__ == "__main__":
    unittest.main()
