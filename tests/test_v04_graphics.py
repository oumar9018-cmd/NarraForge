"""Automated tests for NARRAFORGE v0.4.0 Studio Graphics Core (Bloom, Surface Texture, Filmic Grade, Calligraphic Ink)."""

import unittest

import cairo
import numpy as np

from narraforge.render.effects import apply_bloom, apply_filmic_grade, apply_surface_texture
from narraforge.render.ink import draw_studio_gloved_hand, draw_studio_wine_glass, ink_cubic_stroke


class TestV04GraphicsCore(unittest.TestCase):
    def test_multi_pass_additive_bloom_wraps_bright_edges(self) -> None:
        frame = np.zeros((160, 240, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        # Place bright white-yellow candle core in center
        frame[70:90, 110:130, :3] = [255, 245, 200]
        before_outer = int(frame[62, 120, 0])
        out = apply_bloom(frame.copy(), threshold=180.0, intensity=0.8, radius=14.0)
        after_outer = int(out[62, 120, 0])
        self.assertEqual(before_outer, 0)
        self.assertGreater(after_outer, 15, "Bloom must wrap light beyond the bright core boundary")

    def test_surface_texture_and_filmic_grade(self) -> None:
        flat = np.full((120, 160, 4), [140, 140, 140, 255], dtype=np.uint8)
        textured = apply_surface_texture(flat.copy(), strength=0.08, seed=42)
        self.assertGreater(float(np.std(textured[:, :, 0])), 3.0)

        graded = apply_filmic_grade(flat.copy(), warmth=0.12, contrast=1.1, saturation=1.05)
        # Warmth lifts red channel above blue channel
        self.assertGreater(int(graded[60, 80, 0]), int(graded[60, 80, 2]))

    def test_calligraphic_ink_and_studio_props_render_cleanly(self) -> None:
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 320, 240)
        ctx = cairo.Context(surf)
        ink_cubic_stroke(ctx, (20, 40), (100, 10), (180, 90), (260, 40), 5.0, 2.0, wobble=0.9)
        draw_studio_wine_glass(ctx, 120, 180, 1.0)
        draw_studio_gloved_hand(ctx, 210, 160, 0.8)
        arr = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((240, 320, 4))
        self.assertGreater(int(arr[:, :, 3].sum()), 5000)


if __name__ == "__main__":
    unittest.main()
