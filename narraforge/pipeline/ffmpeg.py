"""Streaming raw-RGBA FFmpeg encoder keeping RAM usage O(1 frame) with multi-track audio mixing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

import numpy as np

from .audio import AudioTrack, build_ffmpeg_audio_args


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


class FFmpegStreamWriter:
    """Streams RGBA frames directly into FFmpeg stdin with optional single-pass multi-track audio mixing."""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: int = 24,
        codec: str = "libx264",
        crf: int = 18,
        preset: str = "medium",
        audio_path: Optional[str | Path] = None,
        audio_tracks: Optional[List[AudioTrack]] = None,
        total_duration: float = 0.0,
    ) -> None:
        if not ffmpeg_available():
            raise RuntimeError("FFmpeg binary not found in PATH.")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.codec = codec
        self.crf = crf
        self.preset = preset
        self.audio_path = Path(audio_path) if audio_path else None
        self.audio_tracks = list(audio_tracks or [])
        self.total_duration = float(total_duration)
        self._proc: Optional[subprocess.Popen] = None

    def __enter__(self) -> FFmpegStreamWriter:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgba",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
        ]

        # Prefer multi-track audio_tracks if provided; fall back to legacy single audio_path
        effective_tracks = list(self.audio_tracks)
        if not effective_tracks and self.audio_path and self.audio_path.exists():
            effective_tracks = [AudioTrack(path=str(self.audio_path), kind="voiceover", start=0.0, volume=1.0)]

        in_audio_args, map_audio_args = build_ffmpeg_audio_args(
            effective_tracks,
            total_duration=self.total_duration if self.total_duration > 0 else 600.0,
            video_input_index=0,
        )
        cmd.extend(in_audio_args)

        if self.codec == "libvpx-vp9":
            cmd.extend(["-c:v", "libvpx-vp9", "-crf", str(self.crf), "-b:v", "0", "-pix_fmt", "yuv420p"])
        else:
            cmd.extend(["-c:v", self.codec, "-preset", self.preset, "-crf", str(self.crf), "-pix_fmt", "yuv420p"])

        cmd.extend(map_audio_args)
        cmd.extend(["-movflags", "+faststart", str(self.output_path)])
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame(self, rgba: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegStreamWriter is not open.")
        if rgba.shape != (self.height, self.width, 4) or rgba.dtype != np.uint8:
            raise ValueError(f"Expected ({self.height}, {self.width}, 4) uint8, got {rgba.shape} {rgba.dtype}")
        self._proc.stdin.write(np.ascontiguousarray(rgba).tobytes())

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = ""
        if self._proc.stderr:
            stderr = self._proc.stderr.read().decode("utf-8", errors="replace")
            self._proc.stderr.close()
        ret = self._proc.wait()
        self._proc = None
        if exc_type is None and ret != 0:
            raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr}")
