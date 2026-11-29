"""NARRAFORGE CLI — Terminal-first cross-platform animation & cinematic production engine."""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from . import __version__
from .ai.claude import ClaudeSceneAssistant
from .native.bridge import build_native_kernel, native_available
from .pipeline.engine import RenderEngine
from .pipeline.ffmpeg import ffmpeg_available
from .plugins.registry import GLOBAL_REGISTRY
from .remote.worker import create_worker_server
from .studio.server import create_studio_server
from .render.backend import QUALITY_PROFILES
from .scene.loader import load_scene, validate_scene_dict

console = Console()


STARTER_SCENE = """name: "Starter Scene"
width: 1280
height: 720
fps: 24
duration: 3.0
background_color: "#0B1020"
seed: 42

camera:
  x: [{t: 0.0, v: 0.0, easing: ease_in_out}, {t: 3.0, v: 60.0, easing: ease_in_out}]
  y: 0.0
  zoom: [{t: 0.0, v: 1.0, easing: ease_in_out}, {t: 3.0, v: 1.06, easing: ease_in_out}]
  eye_3d: [0.0, 0.8, 5.2]
  target_3d: [0.0, 0.0, 0.0]

lights:
  - name: key
    kind: directional
    position: [2.5, 4.0, 3.5]
    color: "#FFF4E0"
    intensity: 1.15
  - name: horizon_glow
    kind: radial_glow
    position: [0.5, 0.42, 0.0]
    color: "#38BDF8"
    intensity: 0.22
    radius: 420

layers:
  - id: sky
    kind: background
    z_index: 0
    params:
      top_color: "#080D1A"
      bottom_color: "#1B2E4B"
  - id: cube
    kind: mesh3d
    z_index: 10
    params:
      primitive: cube
      scale: 1.35
      color: "#38BDF8"
      rot_x: 0.35
      rot_y: [{t: 0.0, v: 0.2, easing: linear}, {t: 3.0, v: 3.34, easing: linear}]
  - id: title
    kind: text
    z_index: 20
    parallax: 0.0
    params:
      text: "NARRAFORGE"
      x: 0.5
      y: 0.84
      font_size: 46
      color: "#F8FAFC"

post_effects:
  - kind: vignette
    strength: 0.38
  - kind: film_grain
    strength: 0.02
"""


@click.group()
@click.version_option(version=__version__, prog_name="narraforge")
def main() -> None:
    """NARRAFORGE — Open-Source Animation & Cinematic Production Engine."""


@main.command()
def info() -> None:
    """Display hardware, rendering backends, native C++ kernel, and FFmpeg status."""
    table = Table(title=f"NARRAFORGE v{__version__} Environment")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_row("Platform", f"{platform.system()} {platform.release()} ({platform.machine()})")
    table.add_row("CPU Cores", str(os.cpu_count() or 1))
    table.add_row("Registered Backends", ", ".join(GLOBAL_REGISTRY.list_backends()))
    table.add_row("C++17 Native Kernel", "ACTIVE" if native_available() else "Fallback (Pure NumPy)")
    table.add_row("FFmpeg", "AVAILABLE" if ffmpeg_available() else "NOT FOUND")
    table.add_row("Anthropic Claude (Optional)", "Configured" if ClaudeSceneAssistant().is_configured() else "Offline (Core Engine Independent)")
    console.print(table)


@main.command()
@click.argument("project_dir", type=click.Path(path_type=Path))
def init(project_dir: Path) -> None:
    """Scaffold a new NARRAFORGE project directory."""
    project_dir.mkdir(parents=True, exist_ok=True)
    scene_file = project_dir / "scene.yaml"
    if not scene_file.exists():
        scene_file.write_text(STARTER_SCENE, encoding="utf-8")
    (project_dir / "assets").mkdir(exist_ok=True)
    (project_dir / "renders").mkdir(exist_ok=True)
    console.print(f"[green]Initialized NARRAFORGE project at[/green] {project_dir}")
    console.print(f"Run: [cyan]narraforge render {scene_file} -o {project_dir / 'renders' / 'out.mp4'}[/cyan]")


@main.command()
@click.argument("scene_path", type=click.Path(exists=True, path_type=Path))
def validate(scene_path: Path) -> None:
    """Validate a scene YAML/JSON file."""
    data = yaml.safe_load(scene_path.read_text(encoding="utf-8"))
    errors = validate_scene_dict(data)
    if errors:
        for e in errors:
            console.print(f"[red]ERROR:[/red] {e}")
        raise SystemExit(1)
    scene = load_scene(scene_path)
    console.print(
        f"[green]Valid scene:[/green] '{scene.name}' "
        f"({scene.width}x{scene.height} @ {scene.fps}fps, {scene.duration}s = {scene.total_frames} frames, {len(scene.layers)} layers)"
    )


@main.command()
@click.argument("scene_path", type=click.Path(exists=True, path_type=Path))
@click.option("-f", "--frame", default=0, type=int, help="Frame index to render.")
@click.option("-o", "--output", default="preview.png", type=click.Path(path_type=Path))
@click.option("-q", "--quality", default="production", type=click.Choice(list(QUALITY_PROFILES.keys())))
def preview(scene_path: Path, frame: int, output: Path, quality: str) -> None:
    """Render a single frame to PNG for instant inspection."""
    scene = load_scene(scene_path)
    engine = RenderEngine()
    t0 = time.perf_counter()
    out = engine.save_preview_png(scene, frame, output, quality=quality)
    ms = (time.perf_counter() - t0) * 1000.0
    console.print(f"[green]Rendered frame {frame}[/green] -> {out} ({ms:.1f} ms)")


@main.command()
@click.argument("scene_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(path_type=Path))
@click.option("-q", "--quality", default="production", type=click.Choice(list(QUALITY_PROFILES.keys())))
@click.option("--codec", default="libx264", help="FFmpeg video codec (libx264, libvpx-vp9).")
@click.option("--crf", default=18, type=int, help="Constant Rate Factor (lower = higher quality).")
@click.option("--resume-dir", default=None, type=click.Path(path_type=Path), help="Checkpoint directory for resumable rendering.")
@click.option("-w", "--workers", default=1, type=int, help="Parallel CPU worker processes (default: 1).")
def render(
    scene_path: Path,
    output: Path,
    quality: str,
    codec: str,
    crf: int,
    resume_dir: Optional[Path],
    workers: int,
) -> None:
    """Render a scene to video via streaming FFmpeg pipeline."""
    scene = load_scene(scene_path)
    engine = RenderEngine()

    with Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as prog:
        task = prog.add_task(f"Rendering {scene.name}", total=scene.total_frames)

        def on_frame(done: int, total: int, from_cache: bool) -> None:
            prog.update(task, completed=done)

        stats = engine.render_video(
            scene,
            output_path=output,
            quality=quality,
            resume_dir=resume_dir,
            codec=codec,
            crf=crf,
            workers=workers,
            progress_cb=on_frame,
        )

    console.print(
        f"[green]Done![/green] {stats.output_path} | "
        f"{stats.total_frames} frames in {stats.elapsed_sec:.2f}s "
        f"({stats.avg_ms_per_frame:.1f} ms/frame, {stats.effective_fps:.1f} fps) | "
        f"rendered={stats.rendered_frames}, cached={stats.cached_frames}, resumed={stats.resumed_frames}"
    )


@main.command("build-native")
def build_native() -> None:
    """Compile the optional C++17 native CPU rendering kernel."""
    out = build_native_kernel(force=True)
    if out:
        console.print(f"[green]Built C++17 native kernel:[/green] {out}")
    else:
        console.print("[yellow]No C++17 compiler found; engine will use pure-NumPy fallback.[/yellow]")


@main.group()
def worker() -> None:
    """Optional self-hosted remote rendering worker."""


@worker.command("start")
@click.option("--host", default="127.0.0.1", help="Bind host.")
@click.option("--port", default=8765, type=int, help="Bind port.")
def worker_start(host: str, port: int) -> None:
    """Start a self-hosted HTTP remote render worker."""
    srv = create_worker_server(host=host, port=port)
    console.print(f"[green]NARRAFORGE remote worker listening on http://{host}:{port}[/green]")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


@main.command("ai-assist")
@click.argument("prompt")
@click.option("-o", "--output", default=None, type=click.Path(path_type=Path))
def ai_assist(prompt: str, output: Optional[Path]) -> None:
    """Optional Anthropic Claude scene generator (requires ANTHROPIC_API_KEY)."""
    assistant = ClaudeSceneAssistant()
    if not assistant.is_configured():
        console.print(
            "[yellow]ANTHROPIC_API_KEY is not set.[/yellow] "
            "Claude integration is strictly optional; NARRAFORGE works 100% offline."
        )
        raise SystemExit(1)
    resp = assistant.generate_scene_yaml(prompt)
    if output:
        output.write_text(resp.text, encoding="utf-8")
        console.print(f"[green]Saved Claude-assisted scene to[/green] {output} (tokens: {resp.input_tokens} in / {resp.output_tokens} out)")
    else:
        console.print(resp.text)



@main.command()
@click.argument("scene_path", type=click.Path(exists=True, path_type=Path))
@click.option("--host", default="127.0.0.1", help="Bind host.")
@click.option("--port", default=8787, type=int, help="Bind port.")
def studio(scene_path: Path, host: str, port: int) -> None:
    """Launch the local browser live-preview studio for a scene."""
    srv = create_studio_server(scene_path, host=host, port=port)
    console.print(f"[green]NARRAFORGE Studio live at http://{host}:{port}[/green] (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
