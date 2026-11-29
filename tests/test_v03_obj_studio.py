"""Automated tests for NARRAFORGE v0.3.0: Wavefront .obj 3D loader and live local Studio server."""

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from narraforge.render.raster3d import load_obj_mesh, render_mesh3d_layer
from narraforge.studio.server import create_studio_server

SHOWCASE_PATH = Path(__file__).resolve().parents[1] / "examples" / "showcase_scene.yaml"


class TestV03ObjAndStudio(unittest.TestCase):
    def test_wavefront_obj_mesh_load_and_render(self) -> None:
        obj_text = """
# Minimal tetrahedron .obj
v 0.0 1.0 0.0
v -1.0 -1.0 1.0
v 1.0 -1.0 1.0
v 0.0 -1.0 -1.0
f 1 2 3
f 1 3 4
f 1 4 2
f 2 4 3
"""
        with tempfile.TemporaryDirectory() as td:
            obj_p = Path(td) / "tetra.obj"
            obj_p.write_text(obj_text, encoding="utf-8")
            mesh = load_obj_mesh(obj_p, scale=1.2)
            self.assertEqual(mesh.vertices.shape, (4, 3))
            self.assertEqual(mesh.faces.shape, (4, 3))

            rgba = render_mesh3d_layer(
                320, 180,
                {"obj_path": str(obj_p), "scale": 1.2, "color": "#38BDF8", "rot_y": 0.4},
                {"eye_3d": [0.0, 0.5, 4.0], "target_3d": [0.0, 0.0, 0.0], "fov_deg": 45.0},
                [{"kind": "directional", "position": [2.0, 3.0, 4.0], "color": "#FFFFFF", "intensity": 1.0}],
                use_native=True,
            )
            self.assertEqual(rgba.shape, (180, 320, 4))
            self.assertGreater(int(rgba[:, :, 3].sum()), 0)

    def test_studio_local_web_preview_server(self) -> None:
        srv = create_studio_server(SHOWCASE_PATH, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("NARRAFORGE STUDIO", html)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=10) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(meta["width"], 1280)
                self.assertEqual(meta["total_frames"], 96)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/frame?f=0&q=draft", timeout=15) as resp:
                png_bytes = resp.read()
                self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
