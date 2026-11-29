"""CPU-only hardware benchmark suite for NARRAFORGE."""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from narraforge.native.bridge import native_available
from narraforge.pipeline.cache import FrameCache
from narraforge.pipeline.engine import RenderEngine
from narraforge.render.backend import QUALITY_PROFILES
from narraforge.render.cpu_backend import CPURenderBackend
from narraforge.render.raster3d import render_mesh3d_layer
from narraforge.scene.loader import load_scene


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS reports bytes
    if platform.system().lower() == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def run_all_benchmarks() -> dict:
    scene_path = ROOT / "examples" / "showcase_scene.yaml"
    scene = load_scene(scene_path)
    results = {
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_cores": os.cpu_count() or 1,
        "native_cpp_active": native_available(),
        "benchmarks": {},
    }

    # 1. 3D Software Rasterizer: C++17 Native vs Pure NumPy (20 frames @ 1280x720)
    cam = {"eye_3d": [0.0, 0.8, 5.0], "target_3d": [0.0, 0.0, 0.0], "fov_deg": 45.0}
    lights = [{"kind": "directional", "position": [2.5, 4.0, 3.5], "color": "#FFFFFF", "intensity": 1.1}]
    params = {"primitive": "sphere", "scale": 1.3, "color": "#38BDF8", "rot_y": 0.6}

    t0 = time.perf_counter()
    for i in range(15):
        params["rot_y"] = i * 0.2
        render_mesh3d_layer(1280, 720, params, cam, lights, use_native=False)
    np_ms = (time.perf_counter() - t0) / 15.0 * 1000.0

    t0 = time.perf_counter()
    for i in range(15):
        params["rot_y"] = i * 0.2
        render_mesh3d_layer(1280, 720, params, cam, lights, use_native=True)
    cpp_ms = (time.perf_counter() - t0) / 15.0 * 1000.0

    results["benchmarks"]["3d_icosphere_720p"] = {
        "numpy_ms_per_frame": round(np_ms, 2),
        "native_cpp_ms_per_frame": round(cpp_ms, 2),
        "speedup_x": round(np_ms / max(cpp_ms, 1e-6), 2),
    }

    # 2. Full Showcase Scene (Draft 640x360 vs Production 1280x720)
    for qname in ("draft", "production"):
        backend = CPURenderBackend(use_native=True)
        prof = QUALITY_PROFILES[qname]
        n = 12
        t0 = time.perf_counter()
        for f in range(n):
            st = scene.evaluate_frame(f * 3, scale=prof.resolution_scale)
            backend.render_frame(scene, st, prof)
        elapsed = time.perf_counter() - t0
        ms = (elapsed / n) * 1000.0
        results["benchmarks"][f"showcase_{qname}"] = {
            "resolution": f"{st.width}x{st.height}",
            "ms_per_frame": round(ms, 2),
            "fps": round(n / elapsed, 2),
        }

    # 3. Cache hit speedup
    cache = FrameCache(max_memory_frames=16)
    engine = RenderEngine(backend=CPURenderBackend(use_native=True), cache=cache)
    t0 = time.perf_counter()
    engine.render_single_frame(scene, 10, quality="production")
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(50):
        engine.render_single_frame(scene, 10, quality="production")
    hot_ms = (time.perf_counter() - t0) / 50.0 * 1000.0
    results["benchmarks"]["frame_cache_720p"] = {
        "cold_ms": round(cold_ms, 2),
        "cached_ms": round(hot_ms, 4),
        "speedup_x": round(cold_ms / max(hot_ms, 1e-6), 1),
    }

    # 4. Streaming FFmpeg MP4 encode (24 frames @ draft)
    with tempfile.TemporaryDirectory() as td:
        out_mp4 = Path(td) / "bench.mp4"
        short_scene = load_scene(scene_path)
        short_scene.duration = 1.0  # 24 frames
        stats = RenderEngine().render_video(short_scene, out_mp4, quality="draft")
        results["benchmarks"]["streaming_ffmpeg_draft_24f"] = {
            "elapsed_sec": round(stats.elapsed_sec, 2),
            "ms_per_frame": round(stats.avg_ms_per_frame, 2),
            "effective_fps": round(stats.effective_fps, 2),
            "output_kb": round(out_mp4.stat().st_size / 1024.0, 1),
        }

    results["peak_rss_mb"] = round(peak_rss_mb(), 1)
    return results


if __name__ == "__main__":
    res = run_all_benchmarks()
    print(json.dumps(res, indent=2))
