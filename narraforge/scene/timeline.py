"""Declarative Multi-Beat Timeline Sequencer & Transition Engine (Zero-Python Storyboarding)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core.curves import Easing, evaluate_easing
from ..core.math3d import clamp
from .graph import Scene


@dataclass
class TransitionSpec:
    kind: str = "none"       # none | crossfade | whip_pan_left | whip_pan_right | slide_up | zoom_cut
    duration: float = 0.0    # seconds overlap at the end of a beat


@dataclass
class BeatClip:
    id: str
    scene: Scene
    start_time: float
    duration: float
    caption: str = ""
    transition: TransitionSpec = field(default_factory=TransitionSpec)

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


def blend_transition(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    progress: float,
    kind: str,
) -> np.ndarray:
    """Blend outgoing frame_a into incoming frame_b with progress in [0.0, 1.0]."""
    p = clamp(evaluate_easing(Easing.EASE_IN_OUT, progress), 0.0, 1.0)
    h, w = frame_a.shape[:2]
    k = kind.lower()

    if k == "crossfade":
        return cv2.addWeighted(frame_a, 1.0 - p, frame_b, p, 0.0)

    if k in ("whip_pan_left", "whip_pan_right"):
        shift = int(round(w * p))
        out = np.empty_like(frame_a)
        if k == "whip_pan_left":
            if shift < w:
                out[:, : w - shift] = frame_a[:, shift:]
            if shift > 0:
                out[:, w - shift :] = frame_b[:, :shift]
        else:
            if shift < w:
                out[:, shift:] = frame_a[:, : w - shift]
            if shift > 0:
                out[:, :shift] = frame_b[:, w - shift :]
        return out

    if k == "slide_up":
        shift = int(round(h * p))
        out = np.empty_like(frame_a)
        if shift < h:
            out[: h - shift, :] = frame_a[shift:, :]
        if shift > 0:
            out[h - shift :, :] = frame_b[:shift, :]
        return out

    if k == "zoom_cut":
        # Outgoing zooms in slightly while crossfading into incoming
        scale = 1.0 + 0.18 * p
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, scale)
        zoomed_a = cv2.warpAffine(frame_a, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.addWeighted(zoomed_a, 1.0 - p, frame_b, p, 0.0)

    return frame_b if p >= 0.5 else frame_a


class TimelineResolver:
    """Resolves active beat(s) and transition blend state for any global timestamp t."""

    def __init__(self, beats: List[BeatClip]) -> None:
        if not beats:
            raise ValueError("Timeline requires at least one beat.")
        self.beats = beats
        self.total_duration = beats[-1].end_time

    def resolve(self, t: float) -> Tuple[BeatClip, float, Optional[BeatClip], float, float]:
        """Return (primary_beat, primary_local_t, incoming_beat_or_None, incoming_local_t, transition_progress)."""
        t = clamp(t, 0.0, max(self.total_duration - 1e-6, 0.0))
        for i, beat in enumerate(self.beats):
            if beat.start_time <= t < beat.end_time or i == len(self.beats) - 1:
                local_t = max(0.0, t - beat.start_time)
                tr = beat.transition
                if (
                    i + 1 < len(self.beats)
                    and tr.kind != "none"
                    and tr.duration > 1e-4
                ):
                    tr_dur = min(tr.duration, beat.duration * 0.5)
                    tr_start = beat.end_time - tr_dur
                    if t >= tr_start:
                        prog = clamp((t - tr_start) / tr_dur, 0.0, 1.0)
                        next_beat = self.beats[i + 1]
                        return beat, local_t, next_beat, 0.0, prog
                return beat, local_t, None, 0.0, 0.0
        last = self.beats[-1]
        return last, max(0.0, t - last.start_time), None, 0.0, 0.0
