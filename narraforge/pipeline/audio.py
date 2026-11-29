"""Multi-track audio timeline specification and FFmpeg filter_complex builder.

Supports simultaneous Voiceover (VO), looped/faded Background Music (BGM),
and timestamped Sound Effects (SFX) muxed in a single streaming FFmpeg pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class AudioTrack:
    path: str
    kind: str = "voiceover"  # voiceover | music | sfx
    start: float = 0.0       # seconds offset on timeline
    volume: float = 1.0      # linear gain multiplier
    loop: bool = False
    fade_in: float = 0.0
    fade_out: float = 0.0


def build_ffmpeg_audio_args(
    tracks: List[AudioTrack],
    total_duration: float,
    video_input_index: int = 0,
) -> Tuple[List[str], List[str]]:
    """Return (input_args, filter_and_map_args) for FFmpeg single-pass multi-track mixing.

    Only existing audio files are included; returns ([], []) if no valid tracks exist.
    """
    valid = [t for t in tracks if t.path and Path(t.path).exists()]
    if not valid:
        return [], []

    input_args: List[str] = []
    filter_parts: List[str] = []
    mix_labels: List[str] = []

    for i, tr in enumerate(valid):
        in_idx = video_input_index + 1 + i
        if tr.loop:
            input_args.extend(["-stream_loop", "-1"])
        input_args.extend(["-i", str(tr.path)])

        chain: List[str] = [f"volume={max(0.0, float(tr.volume)):.4f}"]
        if tr.fade_in > 0.0:
            chain.append(f"afade=t=in:st=0:d={float(tr.fade_in):.3f}")
        if tr.fade_out > 0.0 and total_duration > tr.fade_out:
            fade_st = max(0.0, total_duration - float(tr.start) - float(tr.fade_out))
            chain.append(f"afade=t=out:st={fade_st:.3f}:d={float(tr.fade_out):.3f}")
        delay_ms = max(0, int(round(float(tr.start) * 1000.0)))
        if delay_ms > 0:
            chain.append(f"adelay={delay_ms}|{delay_ms}")

        lbl = f"a{i}"
        filter_parts.append(f"[{in_idx}:a]{','.join(chain)}[{lbl}]")
        mix_labels.append(f"[{lbl}]")

    if len(mix_labels) == 1:
        out_label = mix_labels[0]
        filter_complex = ";".join(filter_parts)
    else:
        mix_expr = "".join(mix_labels) + f"amix=inputs={len(mix_labels)}:duration=longest:dropout_transition=0:normalize=0[aout]"
        filter_parts.append(mix_expr)
        filter_complex = ";".join(filter_parts)
        out_label = "[aout]"

    map_args = [
        "-filter_complex", filter_complex,
        "-map", f"{video_input_index}:v:0",
        "-map", out_label,
        "-c:a", "aac",
        "-b:a", "192k",
        "-t", f"{total_duration:.4f}",
    ]
    return input_args, map_args
