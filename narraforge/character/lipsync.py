"""Preston Blair / Rhubarb-compatible viseme lip-sync engine.

Supports:
1. Built-in zero-dependency WAV amplitude + spectral-centroid viseme analyzer.
2. External Rhubarb Lip Sync (MIT) JSON cue-sheet import & optional CLI invocation.
3. Manual phoneme/viseme keyframe timelines.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import numpy as np


class Viseme(str, Enum):
    """Standard 9-shape Rhubarb / Preston Blair animation visemes."""

    X = "X"  # Idle / closed rest
    A = "A"  # Closed lips (P, B, M)
    B = "B"  # Slightly open clenched teeth (K, S, T)
    C = "C"  # Open mouth (EH, AE)
    D = "D"  # Wide open (AA)
    E = "E"  # Rounded medium (AO, ER)
    F = "F"  # Upper teeth on lower lip (F, V)
    G = "G"  # Tongue on upper teeth (L)
    H = "H"  # Tight rounded (UW, W)


@dataclass(frozen=True)
class MouthCue:
    start: float
    end: float
    viseme: Viseme


class LipSyncTimeline:
    """Deterministic time-indexed mouth viseme lookup."""

    def __init__(self, cues: List[MouthCue]) -> None:
        self.cues = sorted(cues, key=lambda c: c.start)

    def viseme_at(self, t: float) -> Viseme:
        for cue in self.cues:
            if cue.start <= t < cue.end:
                return cue.viseme
        return Viseme.X

    @classmethod
    def from_text_schedule(cls, text: str, start: float = 0.0, duration: float = 3.0) -> LipSyncTimeline:
        """Deterministic grapheme-to-viseme mapper for storyboard/script prototyping."""
        tokens = [ch.lower() for ch in text if ch.isalpha() or ch == " "]
        if not tokens:
            return cls([])
        step = duration / len(tokens)
        cues: List[MouthCue] = []
        mapping = {
            "p": Viseme.A, "b": Viseme.A, "m": Viseme.A,
            "f": Viseme.F, "v": Viseme.F,
            "l": Viseme.G,
            "o": Viseme.E, "u": Viseme.H, "w": Viseme.H,
            "a": Viseme.D, "e": Viseme.C, "i": Viseme.C,
            " ": Viseme.X,
        }
        t = start
        for ch in tokens:
            v = mapping.get(ch, Viseme.B)
            if cues and cues[-1].viseme == v:
                prev = cues[-1]
                cues[-1] = MouthCue(prev.start, t + step, v)
            else:
                cues.append(MouthCue(t, t + step, v))
            t += step
        return cls(cues)


def parse_rhubarb_json(json_text: str) -> LipSyncTimeline:
    """Parse standard Rhubarb Lip Sync JSON output into a LipSyncTimeline."""
    data = json.loads(json_text)
    cues = [
        MouthCue(
            start=float(c["start"]),
            end=float(c["end"]),
            viseme=Viseme(str(c["value"]).upper()),
        )
        for c in data.get("mouthCues", [])
    ]
    return LipSyncTimeline(cues)


def analyze_wav_lipsync(wav_path: str | Path, frame_rate: float = 24.0) -> LipSyncTimeline:
    """Pure-NumPy WAV audio-to-viseme analyzer (zero external binaries required).

    Uses short-time RMS energy + zero-crossing rate (ZCR) to classify speech frames
    into closed (X/A), fricative/dental (B/F), mid-open (C/E), and wide-open (D) shapes.
    """
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    win_size = max(1, int(framerate / frame_rate))
    total_windows = max(1, len(samples) // win_size)
    cues: List[MouthCue] = []

    peak_rms = 1e-6
    rms_list: List[float] = []
    zcr_list: List[float] = []
    for i in range(total_windows):
        seg = samples[i * win_size : (i + 1) * win_size]
        if len(seg) == 0:
            rms_list.append(0.0)
            zcr_list.append(0.0)
            continue
        rms = float(math.sqrt(float(np.mean(seg * seg))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg))))) if len(seg) > 1 else 0.0
        rms_list.append(rms)
        zcr_list.append(zcr)
        if rms > peak_rms:
            peak_rms = rms

    dt = 1.0 / frame_rate
    for i, (rms, zcr) in enumerate(zip(rms_list, zcr_list)):
        norm_rms = rms / peak_rms
        if norm_rms < 0.08:
            vis = Viseme.X
        elif norm_rms < 0.22:
            vis = Viseme.A if zcr < 0.12 else Viseme.F
        elif norm_rms < 0.45:
            vis = Viseme.B if zcr > 0.18 else Viseme.E
        elif norm_rms < 0.72:
            vis = Viseme.C
        else:
            vis = Viseme.D

        t0 = i * dt
        t1 = (i + 1) * dt
        if cues and cues[-1].viseme == vis:
            cues[-1] = MouthCue(cues[-1].start, t1, vis)
        else:
            cues.append(MouthCue(t0, t1, vis))
    return LipSyncTimeline(cues)


def run_rhubarb_cli(wav_path: str | Path, rhubarb_bin: Optional[str] = None) -> LipSyncTimeline:
    """Optional integration with external Rhubarb Lip Sync CLI if installed."""
    exe = rhubarb_bin or shutil.which("rhubarb")
    if not exe:
        return analyze_wav_lipsync(wav_path)
    res = subprocess.run(
        [exe, "-f", "json", str(wav_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return parse_rhubarb_json(res.stdout)
