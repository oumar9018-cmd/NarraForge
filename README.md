# NARRAFORGE

**Turn imagination into motion.**

NARRAFORGE is a fully open-source, cross-platform, CLI-first **2D / 2.5D / 3D animation and cinematic video production engine** built for CPU-first low-hardware rendering, bit-exact determinism, and zero-template creative freedom.

## Core Architecture & Capabilities (`v1.0.0-rc1`)

- **12 General-Purpose Declarative Layers (Zero-Python YAML):** `background`, `parallax`, `vector` (polygons & calligraphic cubic Bezier paths), `shape`, `image` (cached PNG/JPEG cutouts with pivot rigging, DoF blur & alpha-edge rim-light), `mesh3d` (primitives + Wavefront `.obj` loader), `character` (FK/2-bone IK + expressions + WAV/Rhubarb lip-sync), `text`, `counter`, `speech_bubble`, `chart`, and `particles` — with universal per-layer `dof_blur`.
- **Multi-Beat Timeline Sequencer:** Author multi-scene videos purely in YAML (`timeline:`) with `crossfade`, `whip_pan_left`, `whip_pan_right`, `slide_up`, and `zoom_cut` transitions plus synced captions.
- **Studio Graphics Core:** 1/4-res fast Multi-Pass Additive Bloom (`bloom`), cached painterly `surface_texture`, warm `filmic_grade`, radial glows, vignette, seeded film grain, and calligraphic nib-wobble ink strokes (`narraforge.render.ink`).
- **C++17 Native CPU Kernel + Pure-NumPy Fallback:** Optional compiled C++17 kernel (`narraforge/native/nf_raster.cpp`) accelerates 3D Z-buffer rasterization and compositing by **2.17x**, automatically falling back to pure NumPy when no C++ compiler is installed.
- **Low-Hardware & Multi-Core Pipeline:** Bounded multi-core parallel rendering (`--workers N`), O(1)-RAM raw RGBA streaming straight into FFmpeg, single-pass multi-track audio mixing (`voiceover` + looped/faded `music` + timestamped `sfx`), SHA-256 `FrameCache`, and checkpointed resumable rendering (`--resume-dir`).
- **Live Local Studio & Extensibility:** Built-in zero-dependency web previewer (`narraforge studio scene.yaml`), pluggable `RenderBackend` registry, self-hosted HTTP remote render workers (`narraforge worker start`), and strictly optional **Anthropic Claude** scene drafting (`narraforge ai-assist` — core engine runs 100% offline with zero AI dependencies).

## Quickstart

```bash
git clone https://github.com/<your-username>/narraforge.git
cd narraforge
pip install -e .
narraforge build-native
narraforge info
```

### Validate, Preview, Studio & Render
```bash
narraforge validate examples/zero_python_story.yaml
narraforge preview examples/showcase_scene.yaml --frame 48 -o preview.png
narraforge studio examples/showcase_scene.yaml
narraforge render examples/zero_python_story.yaml -o story.mp4 --quality production --workers 2
```

### Tests & Benchmarks
```bash
python -m unittest discover -s tests -v
python benchmarks/run_benchmarks.py
```

## Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Deterministic evaluation, compositing, and pipeline design
- [LICENSES_AUDIT.md](LICENSES_AUDIT.md) — Open-source research & dependency license audit
- [CONTRIBUTING.md](CONTRIBUTING.md) — Engineering standards & PR workflow

## License
Released under the [MIT License](LICENSE).
