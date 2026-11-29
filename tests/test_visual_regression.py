"""Visual regression test verifying pixel-level structural stability and non-degeneracy."""

import hashlib
import unittest
from pathlib import Path

import numpy as np

from narraforge.pipeline.engine import RenderEngine
from narraforge.render.cpu_backend import CPURenderBackend
from narraforge.scene.loader import load_scene

SHOWCASE_PATH = Path(__file__).resolve().parents[1] / "examples" / "showcase_scene.yaml"


class TestVisualRegression(unittest.TestCase):
    def test_showcase_visual_integrity_and_motion(self) -> None:
        scene = load_scene(SHOWCASE_PATH)
        engine = RenderEngine(backend=CPURenderBackend(use_native=True))

        f0 = engine.render_single_frame(scene, 0, quality="draft")
        f48 = engine.render_single_frame(scene, 48, quality="draft")
        f48_repeat = RenderEngine(backend=CPURenderBackend(use_native=True)).render_single_frame(scene, 48, quality="draft")

        # 1. Exact bit-for-bit determinism across independent engine instances
        h1 = hashlib.sha256(f48.tobytes()).hexdigest()
        h2 = hashlib.sha256(f48_repeat.tobytes()).hexdigest()
        self.assertEqual(h1, h2, "Rendering must be bit-for-bit deterministic")

        # 2. Non-blank, high-dynamic-range frame (not solid color or broken alpha)
        rgb_std = float(np.std(f48[:, :, :3]))
        self.assertGreater(rgb_std, 20.0, "Rendered frame lacks expected visual contrast/detail")
        self.assertEqual(int(f48[:, :, 3].min()), 255, "Final composited frame must be opaque")

        # 3. Verified animation delta between frame 0 and frame 48
        motion_mae = float(np.mean(np.abs(f48.astype(np.float32) - f0.astype(np.float32))))
        self.assertGreater(motion_mae, 4.0, "Expected clear visual motion between frame 0 and frame 48")


if __name__ == "__main__":
    unittest.main()
