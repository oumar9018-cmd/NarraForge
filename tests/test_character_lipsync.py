"""Unit tests for CharacterAsset, CharacterRig, and Lip-Sync engine."""

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from narraforge.character.lipsync import (
    LipSyncTimeline,
    Viseme,
    analyze_wav_lipsync,
    parse_rhubarb_json,
)
from narraforge.character.rig import CharacterAsset, CharacterRig
from narraforge.core.math3d import Vec2


class TestCharacterAndLipSync(unittest.TestCase):
    def test_character_identity_and_rig_pose(self) -> None:
        asset = CharacterAsset("hero_01", "Hero", outfit_primary="#2563EB")
        self.assertEqual(len(asset.identity_hash()), 12)
        rig = CharacterRig(asset)
        pose = rig.evaluate_pose(
            root_pos=Vec2(200.0, 400.0),
            right_hand_target=Vec2(265.0, 340.0),
            expression_name="happy",
            viseme=Viseme.D,
        )
        self.assertEqual(pose.viseme, Viseme.D)
        self.assertEqual(pose.expression.name, "happy")
        self.assertAlmostEqual(pose.right_hand.distance_to(Vec2(265.0, 340.0)), 0.0, delta=0.5)

    def test_text_and_rhubarb_lipsync(self) -> None:
        tl = LipSyncTimeline.from_text_schedule("mama open", start=0.0, duration=2.0)
        self.assertEqual(tl.viseme_at(0.01), Viseme.A)

        rhubarb_sample = json.dumps({
            "mouthCues": [
                {"start": 0.0, "end": 0.4, "value": "X"},
                {"start": 0.4, "end": 0.9, "value": "D"},
            ]
        })
        rtl = parse_rhubarb_json(rhubarb_sample)
        self.assertEqual(rtl.viseme_at(0.2), Viseme.X)
        self.assertEqual(rtl.viseme_at(0.6), Viseme.D)

    def test_wav_lipsync_analyzer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "voice.wav"
            sr = 16000
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                frames = []
                # 0.5s silence + 0.5s loud tone
                for i in range(sr):
                    val = 0 if i < sr // 2 else int(24000 * math.sin(2.0 * math.pi * 440.0 * i / sr))
                    frames.append(struct.pack("<h", val))
                wf.writeframes(b"".join(frames))

            tl = analyze_wav_lipsync(wav_p, frame_rate=24.0)
            self.assertEqual(tl.viseme_at(0.1), Viseme.X)
            self.assertNotEqual(tl.viseme_at(0.75), Viseme.X)


if __name__ == "__main__":
    unittest.main()
