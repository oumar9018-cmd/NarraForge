"""Lightweight local web preview studio (`narraforge studio`) with zero extra dependencies."""

from __future__ import annotations

import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image

from ..pipeline.engine import RenderEngine
from ..scene.loader import load_scene

STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>NARRAFORGE Studio — Live Preview</title>
<style>
  body { margin:0; background:#0b0f19; color:#e2e8f0; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; padding:18px; }
  h1 { font-size:18px; letter-spacing:2px; margin:0 0 12px; color:#38bdf8; }
  #stage { border:1px solid #1e293b; border-radius:10px; max-width:960px; width:100%; background:#050811; box-shadow:0 16px 40px rgba(0,0,0,.5); }
  .controls { display:flex; gap:12px; align-items:center; width:100%; max-width:960px; margin-top:14px; background:#111827; padding:12px 16px; border-radius:10px; }
  input[type=range] { flex:1; }
  button, select { background:#1d4ed8; color:#fff; border:none; padding:7px 14px; border-radius:6px; cursor:pointer; font-weight:600; }
  select { background:#1e293b; }
  #meta { font-size:13px; color:#94a3b8; margin-top:8px; }
</style>
</head>
<body>
  <h1>NARRAFORGE STUDIO — LIVE PREVIEW</h1>
  <img id="stage" alt="Rendered Frame"/>
  <div class="controls">
    <button id="playBtn">Play</button>
    <input id="scrubber" type="range" min="0" max="95" value="0"/>
    <span id="frameLabel">0 / 95</span>
    <select id="quality">
      <option value="draft" selected>Draft (Fast)</option>
      <option value="preview">Preview</option>
      <option value="production">Production</option>
    </select>
    <button id="reloadBtn">Reload YAML</button>
  </div>
  <div id="meta">Loading scene metadata...</div>
<script>
let total = 96, fps = 24, playing = false, timer = null;
const stage = document.getElementById('stage');
const scrubber = document.getElementById('scrubber');
const label = document.getElementById('frameLabel');
const quality = document.getElementById('quality');
const meta = document.getElementById('meta');

async function loadMeta() {
  const r = await fetch('/api/meta');
  const d = await r.json();
  total = d.total_frames; fps = d.fps;
  scrubber.max = Math.max(0, total - 1);
  meta.textContent = `${d.name} | ${d.width}x${d.height} @ ${d.fps}fps (${d.duration}s = ${total} frames)`;
  showFrame(parseInt(scrubber.value, 10) || 0);
}
function showFrame(idx) {
  label.textContent = `${idx} / ${total - 1}`;
  stage.src = `/api/frame?f=${idx}&q=${quality.value}&_=${Date.now()}`;
}
scrubber.addEventListener('input', () => showFrame(parseInt(scrubber.value, 10)));
quality.addEventListener('change', () => showFrame(parseInt(scrubber.value, 10)));
document.getElementById('reloadBtn').addEventListener('click', loadMeta);
document.getElementById('playBtn').addEventListener('click', (e) => {
  playing = !playing;
  e.target.textContent = playing ? 'Pause' : 'Play';
  if (playing) {
    timer = setInterval(() => {
      let next = (parseInt(scrubber.value, 10) + 1) % total;
      scrubber.value = next;
      showFrame(next);
    }, Math.max(80, Math.round(1000 / Math.min(fps, 12))));
  } else { clearInterval(timer); }
});
loadMeta();
</script>
</body>
</html>
"""


def create_studio_server(scene_path: str | Path, host: str = "127.0.0.1", port: int = 8787) -> ThreadingHTTPServer:
    target = Path(scene_path).resolve()
    engine = RenderEngine()

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = STUDIO_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/meta":
                scene = load_scene(target)
                payload = json.dumps({
                    "name": scene.name,
                    "width": scene.width,
                    "height": scene.height,
                    "fps": scene.fps,
                    "duration": scene.duration,
                    "total_frames": scene.total_frames,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path == "/api/frame":
                qs = parse_qs(parsed.query)
                fidx = int(qs.get("f", ["0"])[0])
                qual = str(qs.get("q", ["draft"])[0])
                scene = load_scene(target)
                fidx = max(0, min(scene.total_frames - 1, fidx))
                rgba = engine.render_single_frame(scene, fidx, quality=qual)
                buf = io.BytesIO()
                Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
                raw = buf.getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_response(404)
            self.end_headers()

    return ThreadingHTTPServer((host, port), StudioHandler)
