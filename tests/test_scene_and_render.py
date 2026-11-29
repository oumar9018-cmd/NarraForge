"""Integration tests for Scene Graph, Rendering, Resumable FFmpeg Pipeline, Remote Worker, and Claude Offline Safety."""

import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from narraforge.ai.claude import ClaudeSceneAssistant
from narraforge.pipeline.engine import RenderEngine
from narraforge.remote.worker import create_worker_server, request_remote_frame
from narraforge.render.cpu_backend import CPURenderBackend
from narraforge.scene.loader import load_scene

SHOWCASE_PATH = Path(__file__).resolve().parents[1] / "examples" / "showcase_scene.yaml"


class TestSceneAndRenderPipeline(unittest.TestCase):
    def test_deterministic_frame_hash_and_render(self) -> None:
        scene = load_scene(SHOWCASE_PATH)
        s1 = scene.evaluate_frame(12, scale=0.5)
        s2 = scene.evaluate_frame(12, scale=0.5)
        self.assertEqual(s1.content_hash(), s2.content_hash())

        engine = RenderEngine(backend=CPURenderBackend(use_native=True))
        f1 = engine.render_single_frame(scene, 12, quality="draft")
        f2 = engine.render_single_frame(scene, 12, quality="draft")
        self.assertEqual(f1.shape, (360, 640, 4))
        self.assertTrue(np.array_equal(f1, f2))

    def test_native_vs_numpy_parity(self) -> None:
        scene = load_scene(SHOWCASE_PATH)
        f_native = RenderEngine(backend=CPURenderBackend(use_native=True)).render_single_frame(scene, 24, quality="draft")
        f_numpy = RenderEngine(backend=CPURenderBackend(use_native=False)).render_single_frame(scene, 24, quality="draft")
        mae = float(np.mean(np.abs(f_native.astype(np.float32) - f_numpy.astype(np.float32))))
        # Allow tiny rounding/PRNG grain difference (< 1.5 / 255)
        self.assertLess(mae, 1.5)

    def test_streaming_ffmpeg_and_resumable_render(self) -> None:
        scene = load_scene(SHOWCASE_PATH)
        scene.duration = 0.5  # 12 frames for fast integration test
        with tempfile.TemporaryDirectory() as td:
            out_mp4 = Path(td) / "out.mp4"
            ckpt_dir = Path(td) / "ckpt"
            engine = RenderEngine()

            stats1 = engine.render_video(scene, out_mp4, quality="draft", resume_dir=ckpt_dir)
            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 1000)
            self.assertEqual(stats1.rendered_frames, 12)

            # Second pass with same resume_dir should resume all 12 frames from checkpoint
            stats2 = engine.render_video(scene, out_mp4, quality="draft", resume_dir=ckpt_dir)
            self.assertEqual(stats2.resumed_frames, 12)
            self.assertEqual(stats2.rendered_frames, 0)

    def test_remote_worker_roundtrip(self) -> None:
        srv = create_worker_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            yaml_text = SHOWCASE_PATH.read_text(encoding="utf-8")
            rgba, meta = request_remote_frame(f"http://127.0.0.1:{port}", yaml_text, frame_index=5, quality="draft")
            self.assertEqual(meta["width"], 640)
            self.assertEqual(meta["height"], 360)
            self.assertEqual(rgba.shape, (360, 640, 4))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_claude_adapter_strictly_optional(self) -> None:
        assistant = ClaudeSceneAssistant(api_key="")
        self.assertFalse(assistant.is_configured())
        with self.assertRaises(RuntimeError):
            assistant.generate_scene_yaml("test")


if __name__ == "__main__":
    unittest.main()
