"""Deterministic CPU 3D Software Rasterizer with Z-buffer and Blinn-Phong lighting."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.math3d import Color, Mat4, Vec3, clamp
from ..native.bridge import get_native_lib


@dataclass
class Mesh3D:
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray     # (F, 3) int32


def create_cube_mesh(size: float = 1.0) -> Mesh3D:
    s = size * 0.5
    v = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s],  [s, -s, s],  [s, s, s],  [-s, s, s],
    ], dtype=np.float64)
    f = np.array([
        [4, 5, 6], [4, 6, 7],  # front
        [1, 0, 3], [1, 3, 2],  # back
        [0, 4, 7], [0, 7, 3],  # left
        [5, 1, 2], [5, 2, 6],  # right
        [7, 6, 2], [7, 2, 3],  # top
        [0, 1, 5], [0, 5, 4],  # bottom
    ], dtype=np.int32)
    return Mesh3D(v, f)


def create_pyramid_mesh(size: float = 1.2, height: float = 1.5) -> Mesh3D:
    s = size * 0.5
    h = height * 0.5
    v = np.array([
        [-s, -h, -s], [s, -h, -s], [s, -h, s], [-s, -h, s],
        [0.0, h, 0.0],
    ], dtype=np.float64)
    f = np.array([
        [0, 2, 1], [0, 3, 2],
        [3, 2, 4], [2, 1, 4], [1, 0, 4], [0, 3, 4],
    ], dtype=np.int32)
    return Mesh3D(v, f)


def create_icosphere_mesh(radius: float = 1.0, subdivisions: int = 1) -> Mesh3D:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]
    verts = [np.array(p, dtype=np.float64) for p in verts]
    verts = [p / np.linalg.norm(p) * radius for p in verts]
    faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ]
    for _ in range(subdivisions):
        mid_cache: Dict[Tuple[int, int], int] = {}
        new_faces = []

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in mid_cache:
                return mid_cache[key]
            m = (verts[a] + verts[b]) * 0.5
            m = m / np.linalg.norm(m) * radius
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = new_faces
    return Mesh3D(np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32))



def load_obj_mesh(path: str | Path, scale: float = 1.0) -> Mesh3D:
    """Load an external Wavefront .obj 3D mesh (triangles & fan-triangulated quads/ngons)."""
    verts = []
    faces = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
            for i in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[i], idxs[i + 1]])
    if not verts or not faces:
        raise ValueError(f"OBJ mesh has no valid geometry: {path}")
    v = np.array(verts, dtype=np.float64)
    # Center & normalize to unit radius then apply scale
    center = (v.min(axis=0) + v.max(axis=0)) * 0.5
    v -= center
    max_ext = float(np.max(np.linalg.norm(v, axis=1)))
    if max_ext > 1e-9:
        v = (v / max_ext) * scale
    return Mesh3D(v, np.array(faces, dtype=np.int32))

def get_builtin_mesh(primitive: str, scale: float = 1.0) -> Mesh3D:
    p = primitive.lower()
    if p == "pyramid":
        return create_pyramid_mesh(size=scale * 1.2, height=scale * 1.5)
    if p == "sphere":
        return create_icosphere_mesh(radius=scale * 0.85, subdivisions=1)
    if p == "monolith":
        m = create_cube_mesh(size=1.0)
        m.vertices[:, 0] *= scale * 0.75
        m.vertices[:, 1] *= scale * 1.9
        m.vertices[:, 2] *= scale * 0.32
        return m
    return create_cube_mesh(size=scale)


def _rasterize_triangles_numpy(
    rgba: np.ndarray,
    zbuf: np.ndarray,
    tris_xy: np.ndarray,
    tris_z: np.ndarray,
    tris_col: np.ndarray,
) -> None:
    """Pure-NumPy vectorized bounding-box triangle rasterizer fallback."""
    h, w = rgba.shape[:2]
    for i in range(len(tris_xy)):
        x0, y0, x1, y1, x2, y2 = tris_xy[i]
        area = (x2 - x0) * (y1 - y0) - (y2 - y0) * (x1 - x0)
        if abs(area) < 1e-5:
            continue
        inv_area = 1.0 / area
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        w0 = (gx - x1) * (y2 - y1) - (gy - y1) * (x2 - x1)
        w1 = (gx - x2) * (y0 - y2) - (gy - y2) * (x0 - x2)
        w2 = (gx - x0) * (y1 - y0) - (gy - y0) * (x1 - x0)
        if area > 0:
            mask = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        else:
            mask = (w0 <= 0) & (w1 <= 0) & (w2 <= 0)
        if not np.any(mask):
            continue

        z = (w0 * tris_z[i, 0] + w1 * tris_z[i, 1] + w2 * tris_z[i, 2]) * inv_area
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        zmask = mask & (z < sub_z)
        if not np.any(zmask):
            continue

        sub_z[zmask] = z[zmask]
        sub_rgba = rgba[min_y : max_y + 1, min_x : max_x + 1]
        sub_rgba[zmask] = tris_col[i]


def render_mesh3d_layer(
    width: int,
    height: int,
    params: Dict,
    camera: Dict,
    lights: List[Dict],
    use_native: bool = True,
) -> np.ndarray:
    """Render a 3D mesh with perspective projection, backface culling, and Blinn-Phong lighting."""
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)

    if params.get("obj_path"):
        mesh = load_obj_mesh(params["obj_path"], scale=float(params.get("scale", 1.0)))
    else:
        mesh = get_builtin_mesh(params.get("primitive", "cube"), float(params.get("scale", 1.0)))
    pos = params.get("position", [0.0, 0.0, 0.0])
    rot = params.get("rotation", [0.0, 0.0, 0.0])
    rx = float(params.get("rot_x", rot[0] if len(rot) > 0 else 0.0))
    ry = float(params.get("rot_y", rot[1] if len(rot) > 1 else 0.0))
    rz = float(params.get("rot_z", rot[2] if len(rot) > 2 else 0.0))
    tx = float(params.get("pos_x", pos[0] if len(pos) > 0 else 0.0))
    ty = float(params.get("pos_y", pos[1] if len(pos) > 1 else 0.0))
    tz = float(params.get("pos_z", pos[2] if len(pos) > 2 else 0.0))

    model = Mat4.translation(tx, ty, tz) @ Mat4.euler_xyz(rx, ry, rz)
    eye = Vec3(*camera.get("eye_3d", [0.0, 0.8, 5.5]))
    target = Vec3(*camera.get("target_3d", [0.0, 0.0, 0.0]))
    fov = float(camera.get("fov_deg", 45.0))
    view = Mat4.look_at(eye, target)
    proj = Mat4.perspective(fov, width / max(height, 1), 0.1, 100.0)
    mvp = proj @ view @ model

    world_v = model.transform_points(mesh.vertices)[:, :3]
    clip_v = mvp.transform_points(mesh.vertices)

    base_col = Color.from_hex(params.get("color", "#4E89AE"))
    ambient = float(params.get("ambient", 0.20))
    diffuse_k = float(params.get("diffuse", 0.78))
    spec_k = float(params.get("specular", 0.40))
    shininess = float(params.get("shininess", 24.0))

    # Default directional light if none provided
    dir_lights = [l for l in lights if l.get("kind") in ("directional", "point")]
    if not dir_lights:
        dir_lights = [{"position": [2.5, 4.0, 3.5], "color": "#FFF6E8", "intensity": 1.0}]

    tris_xy_list = []
    tris_z_list = []
    tris_col_list = []

    for f0, f1, f2 in mesh.faces:
        c0, c1, c2 = clip_v[f0], clip_v[f1], clip_v[f2]
        if c0[3] <= 0.1 or c1[3] <= 0.1 or c2[3] <= 0.1:
            continue

        # World-space normal and backface culling
        v0, v1, v2 = world_v[f0], world_v[f1], world_v[f2]
        e1 = v1 - v0
        e2 = v2 - v0
        n = np.cross(e1, e2)
        n_len = float(np.linalg.norm(n))
        if n_len < 1e-9:
            continue
        n /= n_len

        center = (v0 + v1 + v2) / 3.0
        view_dir = eye.to_np() - center
        view_dir /= max(float(np.linalg.norm(view_dir)), 1e-9)
        if float(np.dot(n, view_dir)) <= 0.0:
            continue

        # Blinn-Phong lighting
        r_acc = base_col.r * ambient
        g_acc = base_col.g * ambient
        b_acc = base_col.b * ambient
        for l in dir_lights:
            lp = np.array(l.get("position", [2.5, 4.0, 3.5]), dtype=np.float64)
            ldir = lp - center
            ldir /= max(float(np.linalg.norm(ldir)), 1e-9)
            ndotl = max(0.0, float(np.dot(n, ldir)))
            half_v = ldir + view_dir
            half_v /= max(float(np.linalg.norm(half_v)), 1e-9)
            spec = pow(max(0.0, float(np.dot(n, half_v))), shininess) * spec_k
            lc = Color.from_hex(l.get("color", "#FFFFFF"))
            inten = float(l.get("intensity", 1.0))
            r_acc += (base_col.r * diffuse_k * ndotl + spec) * lc.r * inten
            g_acc += (base_col.g * diffuse_k * ndotl + spec) * lc.g * inten
            b_acc += (base_col.b * diffuse_k * ndotl + spec) * lc.b * inten

        col_u8 = [
            int(clamp(r_acc, 0.0, 1.0) * 255.0 + 0.5),
            int(clamp(g_acc, 0.0, 1.0) * 255.0 + 0.5),
            int(clamp(b_acc, 0.0, 1.0) * 255.0 + 0.5),
            255,
        ]

        # NDC -> screen space
        ndc0 = c0[:3] / c0[3]
        ndc1 = c1[:3] / c1[3]
        ndc2 = c2[:3] / c2[3]

        sx0 = (ndc0[0] * 0.5 + 0.5) * width
        sy0 = (0.5 - ndc0[1] * 0.5) * height
        sx1 = (ndc1[0] * 0.5 + 0.5) * width
        sy1 = (0.5 - ndc1[1] * 0.5) * height
        sx2 = (ndc2[0] * 0.5 + 0.5) * width
        sy2 = (0.5 - ndc2[1] * 0.5) * height

        tris_xy_list.append([sx0, sy0, sx1, sy1, sx2, sy2])
        tris_z_list.append([ndc0[2], ndc1[2], ndc2[2]])
        tris_col_list.append(col_u8)

    if not tris_xy_list:
        return rgba

    tris_xy = np.ascontiguousarray(tris_xy_list, dtype=np.float32)
    tris_z = np.ascontiguousarray(tris_z_list, dtype=np.float32)
    tris_col = np.ascontiguousarray(tris_col_list, dtype=np.uint8)

    lib = get_native_lib() if use_native else None
    if lib is not None:
        lib.nf_rasterize_triangles(
            rgba.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            zbuf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            width,
            height,
            tris_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tris_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tris_col.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            len(tris_xy),
        )
    else:
        _rasterize_triangles_numpy(rgba, zbuf, tris_xy, tris_z, tris_col)

    return rgba
