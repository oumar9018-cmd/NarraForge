"""Core RenderEngine with deterministic evaluation, multi-core parallel workers, caching, and resumable export."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

from ..render.backend import QUALITY_PROFILES, QualityProfile, RenderBackend
from ..render.cpu_backend import CPURenderBackend
from ..scene.graph import Scene
from ..scene.timeline import TimelineResolver, blend_transition
from .cache import FrameCache
from .ffmpeg import FFmpegStreamWriter


def _worker_render_frame(args: Tuple[Scene, int, str, bool]) -> Tuple[int, str, np.ndarray]:
    """Top-level picklable worker function for bounded multi-core frame rendering."""
    scene, frame_index, quality, use_native = args
    engine = RenderEngine(backend=CPURenderBackend(use_native=use_native), cache=FrameCache(max_memory_frames=2))
    prof = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["production"])
    chash, render_fn = engine._compute_frame_and_hash(scene, frame_index, prof)
    return frame_index, chash, render_fn()


@dataclass
class RenderStats:
    total_frames: int
    rendered_frames: int
    cached_frames: int
    resumed_frames: int
    elapsed_sec: float
    avg_ms_per_frame: float
    effective_fps: float
    output_path: str


class RenderEngine:
    """High-performance CPU-first rendering orchestrator with multi-core streaming & checkpoint resume."""

    def __init__(
        self,
        backend: Optional[RenderBackend] = None,
        cache: Optional[FrameCache] = None,
    ) -> None:
        self.backend = backend or CPURenderBackend(use_native=True)
        self.cache = cache or FrameCache(max_memory_frames=16)

    def _compute_frame_and_hash(
        self,
        scene: Scene,
        frame_index: int,
        prof: QualityProfile,
        resolver: Optional[TimelineResolver] = None,
    ) -> Tuple[str, Callable[[], np.ndarray]]:
        """Return (deterministic_content_hash, lazy_render_fn) for single scenes or multi-beat timelines."""
        if not scene.timeline_beats:
            state = scene.evaluate_frame(frame_index, scale=prof.resolution_scale)
            return state.content_hash(), lambda: self.backend.render_frame(scene, state, prof)

        res = resolver or TimelineResolver(scene.timeline_beats)
        t = frame_index / max(scene.fps, 1)
        beat_a, local_a, beat_b, local_b, prog = res.resolve(t)
        state_a = beat_a.scene.evaluate_at_time(local_a, frame_index, scale=prof.resolution_scale)

        if beat_b is None:
            chash = hashlib.sha256(f"{beat_a.id}:{state_a.content_hash()}".encode("utf-8")).hexdigest()
            return chash, lambda: self.backend.render_frame(beat_a.scene, state_a, prof)

        state_b = beat_b.scene.evaluate_at_time(local_b, frame_index, scale=prof.resolution_scale)
        tr_kind = beat_a.transition.kind
        chash = hashlib.sha256(
            f"{beat_a.id}:{state_a.content_hash()}|{tr_kind}:{prog:.4f}|{beat_b.id}:{state_b.content_hash()}".encode("utf-8")
        ).hexdigest()

        def render_blended() -> np.ndarray:
            fa = self.backend.render_frame(beat_a.scene, state_a, prof)
            fb = self.backend.render_frame(beat_b.scene, state_b, prof)
            return blend_transition(fa, fb, prog, tr_kind)

        return chash, render_blended

    def render_single_frame(
        self,
        scene: Scene,
        frame_index: int,
        quality: str = "production",
    ) -> np.ndarray:
        prof = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["production"])
        chash, render_fn = self._compute_frame_and_hash(scene, frame_index, prof)
        cached = self.cache.get(chash)
        if cached is not None:
            return cached
        rgba = render_fn()
        self.cache.put(chash, rgba)
        return rgba

    def save_preview_png(
        self,
        scene: Scene,
        frame_index: int,
        output_path: str | Path,
        quality: str = "production",
    ) -> Path:
        rgba = self.render_single_frame(scene, frame_index, quality=quality)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba, mode="RGBA").save(out)
        return out

    def render_video(
        self,
        scene: Scene,
        output_path: str | Path,
        quality: str = "production",
        resume_dir: Optional[str | Path] = None,
        codec: str = "libx264",
        crf: int = 18,
        workers: int = 1,
        progress_cb: Optional[Callable[[int, int, bool], None]] = None,
    ) -> RenderStats:
        """Render a Scene or Timeline to MP4/WebM with optional multi-core bounded streaming & checkpoints."""
        t0 = time.perf_counter()
        prof: QualityProfile = QUALITY_PROFILES.get(quality, QUALITY_PROFILES["production"])
        total = scene.total_frames
        w = max(16, int(round(scene.width * prof.resolution_scale)) // 2 * 2)
        h = max(16, int(round(scene.height * prof.resolution_scale)) // 2 * 2)
        resolver = TimelineResolver(scene.timeline_beats) if scene.timeline_beats else None

        ckpt_dir = Path(resume_dir) if resume_dir else None
        manifest_path = ckpt_dir / "render_state.json" if ckpt_dir else None
        completed_hashes = {}
        if ckpt_dir:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if manifest_path and manifest_path.exists():
                completed_hashes = json.loads(manifest_path.read_text(encoding="utf-8"))

        rendered_count = 0
        cached_count = 0
        resumed_count = 0

        use_parallel = workers > 1 and isinstance(self.backend, CPURenderBackend) and ckpt_dir is None
        use_native = getattr(self.backend, "use_native", True)

        with FFmpegStreamWriter(
            output_path=output_path,
            width=w,
            height=h,
            fps=scene.fps,
            codec=codec,
            crf=crf,
            audio_path=scene.audio_path,
            audio_tracks=scene.audio_tracks,
            total_duration=scene.duration,
        ) as writer:
            if use_parallel:
                max_in_flight = max(2, workers * 2)
                pending: deque = deque()
                next_submit = 0
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    while next_submit < total and len(pending) < max_in_flight:
                        pending.append(pool.submit(_worker_render_frame, (scene, next_submit, quality, use_native)))
                        next_submit += 1

                    while pending:
                        fut = pending.popleft()
                        idx, _chash, frame_rgba = fut.result()
                        writer.write_frame(frame_rgba)
                        rendered_count += 1
                        if progress_cb:
                            progress_cb(idx + 1, total, False)
                        if next_submit < total:
                            pending.append(pool.submit(_worker_render_frame, (scene, next_submit, quality, use_native)))
                            next_submit += 1
            else:
                for idx in range(total):
                    chash, render_fn = self._compute_frame_and_hash(scene, idx, prof, resolver=resolver)
                    frame_key = str(idx)
                    frame_rgba: Optional[np.ndarray] = None
                    from_cache = False

                    if ckpt_dir and completed_hashes.get(frame_key) == chash:
                        fp = ckpt_dir / f"frame_{idx:06d}.npy"
                        if fp.exists():
                            frame_rgba = np.load(fp)
                            resumed_count += 1
                            from_cache = True

                    if frame_rgba is None:
                        cached = self.cache.get(chash)
                        if cached is not None:
                            frame_rgba = cached
                            cached_count += 1
                            from_cache = True

                    if frame_rgba is None:
                        frame_rgba = render_fn()
                        self.cache.put(chash, frame_rgba)
                        rendered_count += 1
                        if ckpt_dir:
                            np.save(ckpt_dir / f"frame_{idx:06d}.npy", frame_rgba)
                            completed_hashes[frame_key] = chash
                            if manifest_path and (idx % 10 == 0 or idx == total - 1):
                                manifest_path.write_text(json.dumps(completed_hashes), encoding="utf-8")

                    writer.write_frame(frame_rgba)
                    if progress_cb:
                        progress_cb(idx + 1, total, from_cache)

        elapsed = max(time.perf_counter() - t0, 1e-6)
        return RenderStats(
            total_frames=total,
            rendered_frames=rendered_count,
            cached_frames=cached_count,
            resumed_frames=resumed_count,
            elapsed_sec=elapsed,
            avg_ms_per_frame=(elapsed / total) * 1000.0,
            effective_fps=total / elapsed,
            output_path=str(output_path),
        )
