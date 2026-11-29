# Open-Source Technology Research & License Audit

Before writing NARRAFORGE, we evaluated existing open-source graphics, vector rendering, lip-sync, and video encoding technologies to decide what to **reuse**, what to **integrate as optional plugins**, and what to **engineer from scratch**.

## 1. Reuse vs. Integrate vs. Engineer From Scratch

| Subsystem | Decision | Technology | License | Engineering Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Video Encoding & Audio Muxing** | **Reuse (Subprocess)** | [FFmpeg](https://ffmpeg.org/) | LGPL-2.1 / GPL-2.0 (external CLI) | Industry-standard H.264/VP9/ProRes encoding & audio sync. Invoked via raw RGBA stdin pipe for O(1) RAM streaming and zero static license taint. |
| **2D Anti-Aliased Vector Rasterization** | **Reuse (Default Backend)** | [Cairo / pycairo](https://www.cairographics.org/) | LGPL-2.1 / MPL-1.1 | Mature, battle-tested cross-platform CPU 2D vector & typography rasterizer. Isolated behind `RenderBackend` so ThorVG or Skia can swap in seamlessly. |
| **Future High-Speed 2D/Lottie Backend** | **Plugin Target** | [ThorVG](https://www.thorvg.org/) / [tiny-skia](https://github.com/linebender/tiny-skia) | MIT / BSD-3-Clause | ThorVG offers AVX2/NEON SIMD CPU rasterization (~1.8x–2.9x faster on geometry-heavy vector workloads) and Lottie/SVG support under MIT; ideal Phase 2 `RenderBackend` plugin. |
| **Phoneme Lip-Sync (External)** | **Optional Adapter** | [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) | MIT | Standard 9-viseme (`A–H, X`) CLI tool. NARRAFORGE ships a built-in zero-binary NumPy WAV analyzer plus a native Rhubarb JSON/CLI adapter. |
| **Deterministic Scene Graph, FK/IK, Curves, 2.5D/3D Rasterizer, Compositor & Caching** | **Engineered From Scratch** | NARRAFORGE Core (`narraforge/` + `nf_raster.cpp`) | MIT | Existing animation suites (Blender/Synfig/OpenToonz) are heavy GUI monoliths; NARRAFORGE needs a deterministic, content-addressable, CLI-first, low-RAM hybrid 2D/2.5D/3D engine. |

## 2. Runtime Dependency License Audit

| Package | License | Usage in NARRAFORGE |
| :--- | :--- | :--- |
| `numpy` | BSD-3-Clause | Array math, 3D transforms, fallback rasterizer & compositor |
| `Pillow` | MIT-CMU | PNG preview & remote worker frame serialization |
| `pycairo` | LGPL-2.1-only / MPL-1.1 | Default CPU 2D vector backend (dynamically linked) |
| `PyYAML` | MIT | Declarative scene authoring format |
| `click` | BSD-3-Clause | Cross-platform terminal CLI |
| `rich` | MIT | Progress bars and hardware diagnostic tables |
| `FFmpeg` (external binary) | LGPL-2.1 / GPL-2.0 | Subprocess pipe only; not statically linked or redistributed |
| `Anthropic Claude API` (optional) | Commercial API (User-supplied key) | Strictly opt-in via `ANTHROPIC_API_KEY`; zero core engine dependency |
