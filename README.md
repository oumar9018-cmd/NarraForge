<p align="center">
  <img src="assets/banner.svg" alt="NARRAFORGE — Turn imagination into motion" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0--rc1-orange?style=for-the-badge" alt="Version 1.0.0-rc1"/>
  <img src="https://img.shields.io/badge/license-MIT-blue?style=for-the-badge" alt="MIT License"/>
  <img src="https://img.shields.io/badge/python-3.10%2B-yellow?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/C%2B%2B17-native%20kernel-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17 Native Kernel"/>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey?style=for-the-badge" alt="Cross Platform"/>
  <img src="https://img.shields.io/badge/PRs-welcome-brightgreen?style=for-the-badge" alt="PRs Welcome"/>
</p>

<p align="center">
  <b>A fully open-source, cross-platform, CLI-first 2D / 2.5D / 3D animation and cinematic video production engine</b><br/>
  built for CPU-first low-hardware rendering, bit-exact determinism, and zero-template creative freedom.
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1200&color=FF7A1A&center=true&vCenter=true&width=700&lines=Author+scenes+in+YAML+%E2%80%94+zero+Python+needed;Characters+with+IK%2C+expressions+%26+lip-sync;Render+on+any+CPU+%E2%80%94+no+GPU+required;Bit-exact+deterministic+output%2C+every+frame" alt="Typing animation"/>
</p>

---

## ✨ Why NARRAFORGE?

Most animation tools either lock you into templates or demand a powerful GPU workstation. NARRAFORGE takes a different road:

- 🎬 **You direct, the engine renders** — author complete multi-scene videos in plain YAML, no code required
- 🧠 **Zero-template freedom** — 12 general-purpose layers you combine however you imagine
- 💻 **Runs on modest hardware** — CPU-first pipeline with O(1)-RAM streaming into FFmpeg
- 🎯 **Bit-exact determinism** — the same scene renders the identical frame, every single time
- 🔓 **100% open source** — MIT licensed, no accounts, no subscriptions, no watermarks

## 🚀 Core Capabilities (`v1.0.0-rc1`)

### 🎨 12 Declarative Layers (Zero-Python YAML)
`background` · `parallax` · `vector` (polygons & calligraphic cubic Bezier paths) · `shape` · `image` (cached PNG/JPEG cutouts with pivot rigging, DoF blur & alpha-edge rim-light) · `mesh3d` (primitives + Wavefront `.obj` loader) · `character` (FK/2-bone IK + expressions + WAV/Rhubarb lip-sync) · `text` · `counter` · `speech_bubble` · `chart` · `particles` — with universal per-layer `dof_blur`.

### 🎞️ Multi-Beat Timeline Sequencer
Author multi-scene videos purely in YAML (`timeline:`) with `crossfade`, `whip_pan_left`, `whip_pan_right`, `slide_up`, and `zoom_cut` transitions plus synced captions.

### 🌟 Studio Graphics Core
1/4-res fast Multi-Pass Additive Bloom (`bloom`), cached painterly `surface_texture`, warm `filmic_grade`, radial glows, vignette, seeded film grain, and calligraphic nib-wobble ink strokes (`narraforge.render.ink`).

### ⚡ C++17 Native CPU Kernel + Pure-NumPy Fallback
Optional compiled C++17 kernel (`narraforge/native/nf_raster.cpp`) accelerates 3D Z-buffer rasterization and compositing by **2.17x**, automatically falling back to pure NumPy when no C++ compiler is installed.

### 🔋 Low-Hardware & Multi-Core Pipeline
Bounded multi-core parallel rendering (`--workers N`), O(1)-RAM raw RGBA streaming straight into FFmpeg, single-pass multi-track audio mixing (`voiceover` + looped/faded `music` + timestamped `sfx`), SHA-256 `FrameCache`, and checkpointed resumable rendering (`--resume-dir`).

### 🖥️ Live Local Studio & Extensibility
Built-in zero-dependency web previewer (`narraforge studio scene.yaml`), pluggable `RenderBackend` registry, self-hosted HTTP remote render workers (`narraforge worker start`), and strictly optional **Anthropic Claude** scene drafting (`narraforge ai-assist` — core engine runs 100% offline with zero AI dependencies).

## 🏁 Quickstart

```bash
git clone https://github.com/oumar9018-cmd/NarraForge.git
cd NarraForge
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

## 📚 Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Deterministic evaluation, compositing, and pipeline design
- [LICENSES_AUDIT.md](LICENSES_AUDIT.md) — Open-source research & dependency license audit
- [CONTRIBUTING.md](CONTRIBUTING.md) — Engineering standards & PR workflow

## 🤝 Contributing
Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## 📄 License
Released under the [MIT License](LICENSE).

---

<p align="center">
  <b>NARRAFORGE</b> — Turn imagination into motion. 🎬
</p>
