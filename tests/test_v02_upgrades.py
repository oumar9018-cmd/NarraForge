"""Automated tests for NARRAFORGE v0.2.0 upgrades:
1. Declarative Multi-Beat Timeline Sequencer & Transitions
2. Cached PNG Cutout Asset Layer with Pivot Rigging, DoF Blur & Alpha-Edge Rim-Light
3. Single-Pass Multi-Track Audio Mixing (VO + looped BGM + delayed SFX)
"""

import math
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from narraforge.pipeline.audio import AudioTrack, build_ffmpeg_audio_args
from narraforge.pipeline.engine import RenderEngine
from narraforge.render.assets import clear_asset_cache, load_rgba_asset, render_image_cutout_layer
from narraforge.scene.loader import load_scene
from narraforge.scene.timeline import blend_transition


def _write_test_wav(path: Path, freq: float, duration: float = 1.0, sr: int = 16000) -> None:
    n = int(sr * duration)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        data = b"".join(
            struct.pack("<h", int(12000 * math.sin(2.0 * math.pi * freq * i / sr)))
            for i in range(n)
        )
        wf.writeframes(data)


class TestV02Upgrades(unittest.TestCase):
    def test_png_cutout_cache_pivot_dof_and_rim_light(self) -> None:
        clear_asset_cache()
        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "cutout.png"
            im = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.ellipse([25, 25, 135, 135], fill=(40, 60, 100, 255))
            im.save(img_p)

            # Cache hit verification (identical object reference returned on second load)
            a1 = load_rgba_asset(img_p)
            a2 = load_rgba_asset(img_p)
            self.assertIs(a1, a2)

            # Render without vs with bright green rim light on right edge
            no_rim = render_image_cutout_layer(
                320, 180,
                {"src": str(img_p), "x": 0.5, "y": 0.5, "scale": 0.8, "rotation": 12.0},
                0.0, 0.0, 1.0, 1.0,
            )
            with_rim = render_image_cutout_layer(
                320, 180,
                {
                    "src": str(img_p), "x": 0.5, "y": 0.5, "scale": 0.8, "rotation": 12.0,
                    "rim_color": "#22FF44", "rim_intensity": 0.9, "rim_side": "right", "dof_blur": 1.5,
                },
                0.0, 0.0, 1.0, 1.0,
            )
            self.assertEqual(no_rim.shape, (180, 320, 4))
            # Green channel sum must increase noticeably due to rim light
            self.assertGreater(int(with_rim[:, :, 1].sum()), int(no_rim[:, :, 1].sum()) + 5000)
            # Far corner must remain transparent
            self.assertEqual(int(no_rim[0, 0, 3]), 0)

    def test_all_transition_blends(self) -> None:
        a = np.full((120, 160, 4), [200, 40, 40, 255], dtype=np.uint8)
        b = np.full((120, 160, 4), [40, 40, 200, 255], dtype=np.uint8)
        for kind in ("crossfade", "whip_pan_left", "whip_pan_right", "slide_up", "zoom_cut"):
            mid = blend_transition(a, b, 0.5, kind)
            self.assertEqual(mid.shape, a.shape)
            self.assertFalse(np.array_equal(mid, a))
            self.assertFalse(np.array_equal(mid, b))

    def test_declarative_timeline_and_multitrack_audio_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Create a custom cutout PNG + 3 audio tracks (VO, BGM, SFX)
            cutout_p = td_p / "badge.png"
            im = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
            ImageDraw.Draw(im).rounded_rectangle([10, 10, 110, 110], radius=24, fill=(56, 189, 248, 255))
            im.save(cutout_p)

            vo_p = td_p / "vo.wav"
            bgm_p = td_p / "bgm.wav"
            sfx_p = td_p / "sfx.wav"
            _write_test_wav(vo_p, 440.0, 1.5)
            _write_test_wav(bgm_p, 220.0, 1.0)
            _write_test_wav(sfx_p, 880.0, 0.3)

            yaml_p = td_p / "story.yaml"
            yaml_p.write_text(f"""
name: "Declarative Timeline Test"
width: 640
height: 360
fps: 12
audio_tracks:
  - path: "vo.wav"
    kind: "voiceover"
    start: 0.0
    volume: 1.0
  - path: "bgm.wav"
    kind: "music"
    start: 0.0
    volume: 0.2
    loop: true
    fade_in: 0.2
    fade_out: 0.2
  - path: "sfx.wav"
    kind: "sfx"
    start: 0.8
    volume: 0.8
timeline:
  - id: beat_1
    duration: 1.0
    caption: "Beat 1: Counter and Custom PNG Cutout"
    transition: {{kind: "whip_pan_left", duration: 0.3}}
    layers:
      - id: bg
        kind: background
        params: {{top_color: "#0F172A", bottom_color: "#1E293B"}}
      - id: badge
        kind: image
        params:
          src: "badge.png"
          x: 0.3
          y: 0.5
          rotation: [{{t: 0.0, v: -10.0}}, {{t: 1.0, v: 10.0}}]
          rim_color: "#F59E0B"
          rim_intensity: 0.8
      - id: num
        kind: counter
        params:
          x: 0.68
          y: 0.5
          font_size: 48
          color: "#38BDF8"
          prefix: "$"
          suffix: "B"
          value: [{{t: 0.0, v: 0.0}}, {{t: 1.0, v: 80.0}}]
  - id: beat_2
    duration: 1.0
    caption: "Beat 2: Speech Bubble Pop-In"
    layers:
      - id: bg2
        kind: background
        params: {{top_color: "#F4EFE2", bottom_color: "#E8DFC8"}}
      - id: bub
        kind: speech_bubble
        params:
          x: 0.5
          y: 0.45
          text: "ZERO PYTHON NEEDED!"
          scale: [{{t: 0.0, v: 0.1, easing: elastic_out}}, {{t: 0.6, v: 1.0}}]
""", encoding="utf-8")

            scene = load_scene(yaml_p)
            self.assertEqual(len(scene.timeline_beats), 2)
            self.assertAlmostEqual(scene.duration, 2.0)
            self.assertEqual(len(scene.audio_tracks), 3)

            out_mp4 = td_p / "timeline_out.mp4"
            stats = RenderEngine().render_video(scene, out_mp4, quality="production")
            self.assertTrue(out_mp4.exists())
            self.assertEqual(stats.total_frames, 24)

            # Verify both video AND mixed AAC audio stream exist in output MP4 via ffprobe
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "csv=p=0", str(out_mp4)],
                capture_output=True, text=True, check=True,
            ).stdout
            self.assertIn("video", probe)
            self.assertIn("audio", probe)


if __name__ == "__main__":
    unittest.main()
