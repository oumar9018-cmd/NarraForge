"""Automated tests for NARRAFORGE v1.0.0-rc1: declarative vector layer, universal DoF blur, and multi-core parallel rendering."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from narraforge.pipeline.engine import RenderEngine
from narraforge.scene.loader import load_scene


class TestV10CleanAndParallel(unittest.TestCase):
    def test_vector_layer_and_universal_dof_blur(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            yp = Path(td) / "vec_dof.yaml"
            yp.write_text("""
name: "Vector and DoF Test"
width: 320
height: 180
fps: 12
duration: 0.5
layers:
  - id: bg
    kind: background
    params: {top_color: "#0F172A", bottom_color: "#1E293B", radial: true}
  - id: poly
    kind: vector
    params:
      points: [[0.2, 0.8], [0.5, 0.2], [0.8, 0.8]]
      fill: "#38BDF8"
      stroke: "#F8FAFC"
      stroke_width: 3.0
      dof_blur: 2.0
  - id: ink_curve
    kind: vector
    params:
      bezier: [[0.1, 0.5], [0.3, 0.2], [0.7, 0.8], [0.9, 0.5]]
      stroke: "#F59E0B"
      width_start: 6.0
      width_end: 2.0
      wobble: 0.8
""", encoding="utf-8")
            scene = load_scene(yp)
            frame = RenderEngine().render_single_frame(scene, 0, quality="production")
            self.assertEqual(frame.shape, (180, 320, 4))
            self.assertGreater(float(np.std(frame[:, :, :3])), 15.0)

    def test_multicore_parallel_render_succeeds(self) -> None:
        showcase = Path(__file__).resolve().parents[1] / "examples" / "showcase_scene.yaml"
        scene = load_scene(showcase)
        scene.duration = 0.5  # 12 frames
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "parallel.mp4"
            stats = RenderEngine().render_video(scene, out_mp4, quality="draft", workers=2)
            self.assertTrue(out_mp4.exists())
            self.assertEqual(stats.total_frames, 12)
            self.assertEqual(stats.rendered_frames, 12)
            self.assertGreater(out_mp4.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
