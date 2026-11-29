"""Optional self-hosted HTTP remote rendering worker and client.

Enables users to offload single-frame or frame-range rendering to any external
self-hosted machine without mandatory cloud lock-in or third-party dependencies.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image

from ..pipeline.engine import RenderEngine
from ..scene.loader import load_scene


def _rgba_to_png_b64(rgba: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _png_b64_to_rgba(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str.encode("ascii"))
    img = Image.open(io.BytesIO(raw)).convert("RGBA")
    return np.array(img, dtype=np.uint8)


class _RenderWorkerHandler(BaseHTTPRequestHandler):
    engine: RenderEngine = RenderEngine()

    def log_message(self, format: str, *args) -> None:
        return  # Quiet default logging

    def _send_json(self, status: int, payload: Dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "backend": self.engine.backend.name})
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if self.path != "/render_frame":
            self._send_json(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            scene_yaml = body["scene_yaml"]
            frame_index = int(body.get("frame_index", 0))
            quality = str(body.get("quality", "production"))

            with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tf:
                tf.write(scene_yaml)
                tmp_path = Path(tf.name)
            try:
                scene = load_scene(tmp_path)
                rgba = self.engine.render_single_frame(scene, frame_index, quality=quality)
            finally:
                tmp_path.unlink(missing_ok=True)

            self._send_json(
                200,
                {
                    "frame_index": frame_index,
                    "width": int(rgba.shape[1]),
                    "height": int(rgba.shape[0]),
                    "png_base64": _rgba_to_png_b64(rgba),
                },
            )
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def create_worker_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _RenderWorkerHandler)


def request_remote_frame(
    worker_url: str,
    scene_yaml: str,
    frame_index: int = 0,
    quality: str = "production",
    timeout: int = 60,
) -> Tuple[np.ndarray, Dict]:
    """Send a frame render job to a self-hosted NARRAFORGE remote worker."""
    url = worker_url.rstrip("/") + "/render_frame"
    payload = json.dumps(
        {"scene_yaml": scene_yaml, "frame_index": frame_index, "quality": quality}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    rgba = _png_b64_to_rgba(data["png_base64"])
    return rgba, {"frame_index": data["frame_index"], "width": data["width"], "height": data["height"]}
