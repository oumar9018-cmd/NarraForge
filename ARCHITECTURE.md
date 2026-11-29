# NARRAFORGE Systems & Graphics Architecture

## Design Philosophy
NARRAFORGE is built around one foundational invariant:

> **Deterministic Pure Evaluation (`evaluate(Scene, frame_index) -> FrameState`)**

Because every frame is computed strictly from `(Scene, frame_index, seed)` without mutable simulation drift, NARRAFORGE achieves four major capabilities simultaneously:
1. **Bit-Reproducible Output:** Identical frames across Linux, macOS, and Windows.
2. **Content-Addressed Caching:** Each `FrameState` produces a SHA-256 `content_hash()`. Static holds or repeated segments hit `FrameCache` in `< 0.25 ms` instead of re-rasterizing.
3. **Resumable Rendering:** Interrupted renders persist per-frame `.npy` checkpoints and a `render_state.json` hash manifest, resuming instantly from the exact last completed frame.
4. **Stateless Remote Workers:** Any self-hosted HTTP worker (`narraforge worker start`) can render arbitrary frame indices independently.

## Subsystem Map

1. **`narraforge.core` (Math, Curves, Physics, Kinematics)**
   - `math3d.py`: `Vec2`, `Vec3`, `Mat4` (TRS, `look_at`, perspective projection), `Color`, `DeterministicRNG` (SHA-256 frame-salted PRNG).
   - `curves.py`: Keyframe tracks with `linear`, `step`, `ease_in`, `ease_out`, `ease_in_out`, `sine_in_out`, `elastic_out`, `bounce_out`, `spring`, and Newton-Raphson `cubic_bezier`.
   - `physics.py`: Fixed-substep `SpringDamper`, closed-form stateless `ParticleSystem`, multi-octave `CameraShake`.
   - `ik.py`: Hierarchical `Skeleton` FK, analytic Law-of-Cosines 2-bone IK (`solve_two_bone_ik`), and multi-bone `solve_fabrik_ik`.

2. **`narraforge.character` (Rigging, Identity & Lip-Sync)**
   - `rig.py`: Persistent `CharacterAsset` (identity hash, palette, proportions, style, expression presets) + IK-driven `CharacterRig`.
   - `lipsync.py`: Standard 9-viseme (`A–H, X`) `LipSyncTimeline`, built-in NumPy RMS/ZCR WAV analyzer, grapheme storyboard scheduler, and optional Rhubarb Lip Sync CLI adapter.

3. **`narraforge.render` + `narraforge.native` (Hybrid 2D/2.5D/3D Engine)**
   - `backend.py`: Pluggable `RenderBackend` contract + adaptive `QualityProfile` (`draft`, `preview`, `production`, `4k`).
   - `raster3d.py`: Perspective 3D mesh rasterizer (backface culling, Z-buffer depth test, Blinn-Phong directional/point lighting).
   - `nf_raster.cpp`: Optional C++17 native shared library accelerating 3D triangle Z-buffer rasterization, 5-mode Porter-Duff compositing (`normal`, `multiply`, `screen`, `overlay`, `add`), and single-pass vignette + xorshift64* film grain, with automatic pure-NumPy fallback.
   - `cpu_backend.py`: Unified CPU-first backend combining Cairo 2D vector rendering, 2.5D parallax depth layers, 3D meshes, rigged characters, charts, particles, radial light glows, and post-FX.

4. **`narraforge.pipeline` (Streaming & Low-RAM Execution)**
   - `ffmpeg.py`: Streams raw RGBA frames directly into FFmpeg stdin (`O(1 frame)` memory footprint) with optional audio muxing.
   - `cache.py`: Bounded-RAM LRU + optional disk `FrameCache`.
   - `engine.py`: Orchestrates evaluation, caching, checkpoints, and streaming export.

5. **`narraforge.plugins`, `narraforge.remote`, `narraforge.ai`**
   - `registry.py`: `PluginRegistry` for swapping backends, custom effects, and procedural motions.
   - `worker.py`: Self-hosted stdlib `ThreadingHTTPServer` remote frame worker and HTTP client.
   - `claude.py`: Strictly optional Anthropic Claude scene assistant (never required by the core engine).
