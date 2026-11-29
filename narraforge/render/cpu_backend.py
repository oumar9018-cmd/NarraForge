"""Unified CPU-first RenderBackend supporting 12 general-purpose declarative layer types."""

from __future__ import annotations

import math
from typing import Dict

import cairo
import cv2
import numpy as np

from ..character.lipsync import Viseme
from ..character.rig import CharacterAsset, CharacterRig
from ..core.math3d import Color, Vec2
from ..core.physics import ParticleSystem
from ..scene.graph import FrameState, Scene
from .assets import render_image_cutout_layer
from .backend import QualityProfile, RenderBackend
from .effects import apply_post_effects, apply_radial_light_glow, composite_rgba
from .ink import ink_cubic_stroke
from .raster3d import render_mesh3d_layer


def _cairo_surface_to_rgba(surface: cairo.ImageSurface) -> np.ndarray:
    """Convert Cairo ARGB32 (little-endian premultiplied BGRA) to straight RGBA uint8."""
    w = surface.get_width()
    h = surface.get_height()
    buf = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape((h, w, 4))
    bgra = buf.copy()
    rgba = np.empty_like(bgra)
    rgba[:, :, 0] = bgra[:, :, 2]
    rgba[:, :, 1] = bgra[:, :, 1]
    rgba[:, :, 2] = bgra[:, :, 0]
    rgba[:, :, 3] = bgra[:, :, 3]

    a = rgba[:, :, 3]
    mask = (a > 0) & (a < 255)
    if np.any(mask):
        scale = 255.0 / a[mask].astype(np.float32)
        for ch in range(3):
            rgba[:, :, ch][mask] = np.clip(rgba[:, :, ch][mask].astype(np.float32) * scale, 0, 255).astype(np.uint8)
    return rgba


def _set_color(ctx: cairo.Context, hex_str: str, alpha: float = 1.0) -> None:
    c = Color.from_hex(hex_str, alpha)
    ctx.set_source_rgba(c.r, c.g, c.b, c.a)


def _draw_background(ctx: cairo.Context, w: int, h: int, params: Dict) -> None:
    top = Color.from_hex(params.get("top_color", "#0A0F1E"))
    bottom = Color.from_hex(params.get("bottom_color", "#1A2948"))
    if params.get("radial", False):
        cx = float(params.get("cx", 0.5)) * w
        cy = float(params.get("cy", 0.45)) * h
        grad = cairo.RadialGradient(cx, cy, h * 0.05, cx, cy, max(w, h) * 0.72)
    else:
        grad = cairo.LinearGradient(0, 0, 0, h)
    grad.add_color_stop_rgb(0.0, top.r, top.g, top.b)
    grad.add_color_stop_rgb(1.0, bottom.r, bottom.g, bottom.b)
    ctx.set_source(grad)
    ctx.rectangle(0, 0, w, h)
    ctx.fill()


def _draw_parallax_ridge(ctx: cairo.Context, w: int, h: int, params: Dict, cam_x: float, parallax: float) -> None:
    color = params.get("color", "#142038")
    base_y = float(params.get("base_y", 0.72)) * h
    amp = float(params.get("amplitude", 65.0)) * (h / 720.0)
    freq = float(params.get("frequency", 0.0055))
    phase = float(params.get("phase", 0.0))
    shift = cam_x * parallax

    _set_color(ctx, color, 1.0)
    ctx.move_to(0, h)
    steps = max(48, w // 16)
    for i in range(steps + 1):
        x = (i / steps) * w
        wx = x + shift
        y = (
            base_y
            - math.sin(wx * freq + phase) * amp
            - math.cos(wx * freq * 2.1 + phase * 1.7) * (amp * 0.35)
        )
        ctx.line_to(x, y)
    ctx.line_to(w, h)
    ctx.close_path()
    ctx.fill()


def _draw_vector(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    """Render arbitrary declarative polygons, polylines, or calligraphic cubic Bezier paths."""
    norm = bool(params.get("normalized", True))
    sx = w if norm else scale_y
    sy = h if norm else scale_y

    bezier = params.get("bezier")
    if bezier and len(bezier) == 4:
        pts = [(float(p[0]) * sx, float(p[1]) * sy) for p in bezier]
        ink_cubic_stroke(
            ctx,
            pts[0], pts[1], pts[2], pts[3],
            w_start=float(params.get("width_start", 5.0)) * scale_y,
            w_end=float(params.get("width_end", 3.0)) * scale_y,
            color=str(params.get("stroke", "#14161D")),
            alpha=float(params.get("stroke_alpha", 1.0)),
            wobble=float(params.get("wobble", 0.6)) * scale_y,
            seed=int(params.get("seed", 11)),
        )
        return

    points = params.get("points", [])
    if len(points) < 2:
        return
    ctx.move_to(float(points[0][0]) * sx, float(points[0][1]) * sy)
    for pt in points[1:]:
        ctx.line_to(float(pt[0]) * sx, float(pt[1]) * sy)
    if params.get("closed", True):
        ctx.close_path()

    fill = params.get("fill")
    stroke = params.get("stroke")
    if fill:
        _set_color(ctx, fill, float(params.get("fill_alpha", 1.0)))
        if stroke:
            ctx.fill_preserve()
        else:
            ctx.fill()
    if stroke:
        _set_color(ctx, stroke, float(params.get("stroke_alpha", 1.0)))
        ctx.set_line_width(float(params.get("stroke_width", 3.0)) * scale_y)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.stroke()


def _draw_shape(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    shape = params.get("shape", "rect")
    x = float(params.get("x", 0.5)) * w if params.get("normalized", True) else float(params.get("x", 0.0)) * scale_y
    y = float(params.get("y", 0.5)) * h if params.get("normalized", True) else float(params.get("y", 0.0)) * scale_y
    rot_deg = float(params.get("rotation", 0.0))
    fill = params.get("fill", "#2B59C3")
    stroke = params.get("stroke")
    stroke_w = float(params.get("stroke_width", 2.0)) * scale_y

    ctx.save()
    ctx.translate(x, y)
    if abs(rot_deg) > 1e-4:
        ctx.rotate(math.radians(rot_deg))

    if shape == "circle":
        r = float(params.get("radius", 40.0)) * scale_y
        ctx.arc(0, 0, r, 0, math.tau)
    elif shape == "rounded_rect":
        rw = float(params.get("width", 240.0)) * scale_y
        rh = float(params.get("height", 100.0)) * scale_y
        rad = min(float(params.get("corner_radius", 14.0)) * scale_y, rw * 0.5, rh * 0.5)
        x0, y0 = -rw * 0.5, -rh * 0.5
        ctx.new_sub_path()
        ctx.arc(x0 + rw - rad, y0 + rad, rad, -math.pi * 0.5, 0)
        ctx.arc(x0 + rw - rad, y0 + rh - rad, rad, 0, math.pi * 0.5)
        ctx.arc(x0 + rad, y0 + rh - rad, rad, math.pi * 0.5, math.pi)
        ctx.arc(x0 + rad, y0 + rad, rad, math.pi, math.pi * 1.5)
        ctx.close_path()
    else:
        rw = float(params.get("width", 200.0)) * scale_y
        rh = float(params.get("height", 100.0)) * scale_y
        ctx.rectangle(-rw * 0.5, -rh * 0.5, rw, rh)

    if fill:
        _set_color(ctx, fill, float(params.get("fill_alpha", 1.0)))
        if stroke:
            ctx.fill_preserve()
        else:
            ctx.fill()
    if stroke:
        _set_color(ctx, stroke, 1.0)
        ctx.set_line_width(stroke_w)
        ctx.stroke()
    ctx.restore()


def _draw_text(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    text = str(params.get("text", ""))
    if not text:
        return
    x = float(params.get("x", 0.5)) * w
    y = float(params.get("y", 0.5)) * h
    size = float(params.get("font_size", 42.0)) * scale_y
    family = str(params.get("font_family", "Sans"))
    slant = cairo.FONT_SLANT_ITALIC if params.get("italic", False) else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if params.get("bold", True) else cairo.FONT_WEIGHT_NORMAL
    align = str(params.get("align", "center"))

    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    tx = x - ext.width * 0.5 - ext.x_bearing if align == "center" else (x - ext.width if align == "right" else x)
    ty = y + ext.height * 0.5

    if params.get("shadow", True):
        _set_color(ctx, "#000000", 0.55)
        ctx.move_to(tx + 2.5 * scale_y, ty + 2.5 * scale_y)
        ctx.show_text(text)

    _set_color(ctx, params.get("color", "#FFFFFF"), 1.0)
    ctx.move_to(tx, ty)
    ctx.show_text(text)


def _draw_counter(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    val = float(params.get("value", 0.0))
    prefix = str(params.get("prefix", ""))
    suffix = str(params.get("suffix", ""))
    decimals = int(params.get("decimals", 1))
    formatted = f"{prefix}{val:,.{decimals}f}{suffix}" if decimals > 0 else f"{prefix}{int(round(val)):,}{suffix}"
    p = dict(params)
    p["text"] = formatted
    _draw_text(ctx, w, h, p, scale_y)


def _draw_speech_bubble(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    scale = float(params.get("scale", 1.0))
    if scale <= 0.02:
        return
    cx = float(params.get("x", 0.5)) * w
    cy = float(params.get("y", 0.3)) * h
    bw = float(params.get("width", 360.0)) * scale_y
    bh = float(params.get("height", 92.0)) * scale_y
    rad = 20.0 * scale_y
    fill = params.get("fill", "#FFFDF7")
    ink = params.get("ink", "#181A1F")
    text = str(params.get("text", ""))
    text_color = params.get("color", "#181A1F")

    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(scale, scale)
    for ox, oy, is_shadow in [(6 * scale_y, 6 * scale_y, True), (0.0, 0.0, False)]:
        x0, y0 = -bw * 0.5 + ox, -bh * 0.5 + oy
        ctx.new_sub_path()
        ctx.arc(x0 + bw - rad, y0 + rad, rad, -math.pi * 0.5, 0)
        ctx.arc(x0 + bw - rad, y0 + bh - rad, rad, 0, math.pi * 0.5)
        ctx.arc(x0 + rad, y0 + bh - rad, rad, math.pi * 0.5, math.pi)
        ctx.arc(x0 + rad, y0 + rad, rad, math.pi, math.pi * 1.5)
        ctx.close_path()
        if is_shadow:
            _set_color(ctx, "#000000", 0.22)
            ctx.fill()
        else:
            _set_color(ctx, fill, 1.0)
            ctx.fill_preserve()
            _set_color(ctx, ink, 1.0)
            ctx.set_line_width(3.5 * scale_y)
            ctx.stroke()

    if text:
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(float(params.get("font_size", 24.0)) * scale_y)
        ext = ctx.text_extents(text)
        _set_color(ctx, text_color, 1.0)
        ctx.move_to(-ext.width * 0.5 - ext.x_bearing, ext.height * 0.5)
        ctx.show_text(text)
    ctx.restore()


def _draw_chart(ctx: cairo.Context, w: int, h: int, params: Dict, scale_y: float) -> None:
    x = float(params.get("x", 0.68)) * w
    y = float(params.get("y", 0.58)) * h
    cw = float(params.get("width", 320.0)) * scale_y
    ch = float(params.get("height", 170.0)) * scale_y
    progress = max(0.0, min(1.0, float(params.get("progress", 1.0))))
    values = [float(v) for v in params.get("values", [28, 46, 62, 85, 96])]
    accent = params.get("accent_color", "#38BDF8")
    bg = params.get("panel_color", "#0F172A")

    _set_color(ctx, bg, 0.82)
    ctx.rectangle(x - cw * 0.5, y - ch * 0.5, cw, ch)
    ctx.fill()
    _set_color(ctx, accent, 0.45)
    ctx.set_line_width(1.5 * scale_y)
    ctx.rectangle(x - cw * 0.5, y - ch * 0.5, cw, ch)
    ctx.stroke()

    title = params.get("title", "")
    if title:
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(14.0 * scale_y)
        _set_color(ctx, "#E2E8F0", 0.95)
        ctx.move_to(x - cw * 0.44, y - ch * 0.30)
        ctx.show_text(str(title))

    max_v = max(max(values), 1.0)
    bar_area_w = cw * 0.84
    bar_area_h = ch * 0.56
    bar_w = bar_area_w / max(len(values), 1) * 0.62
    gap = bar_area_w / max(len(values), 1)
    left = x - bar_area_w * 0.5
    bottom = y + ch * 0.38

    for idx, val in enumerate(values):
        bh = (val / max_v) * bar_area_h * progress
        bx = left + idx * gap + (gap - bar_w) * 0.5
        _set_color(ctx, accent if idx == len(values) - 1 else "#60A5FA", 0.92)
        ctx.rectangle(bx, bottom - bh, bar_w, bh)
        ctx.fill()


def _draw_character(
    ctx: cairo.Context,
    w: int,
    h: int,
    params: Dict,
    asset: CharacterAsset,
    scale_y: float,
    shadows: bool,
) -> None:
    rig = CharacterRig(asset)
    cx = float(params.get("x", 0.28)) * w
    cy = float(params.get("y", 0.66)) * h
    c_scale = float(params.get("scale", 1.0)) * scale_y

    l_hand_rel = params.get("left_hand_offset")
    r_hand_rel = params.get("right_hand_offset")
    l_target = Vec2(cx + l_hand_rel[0] * c_scale, cy + l_hand_rel[1] * c_scale) if l_hand_rel else None
    r_target = Vec2(cx + r_hand_rel[0] * c_scale, cy + r_hand_rel[1] * c_scale) if r_hand_rel else None
    if "right_hand_x" in params or "right_hand_y" in params:
        r_target = Vec2(
            cx + float(params.get("right_hand_x", 60.0)) * c_scale,
            cy + float(params.get("right_hand_y", -50.0)) * c_scale,
        )

    pose = rig.evaluate_pose(
        root_pos=Vec2(cx, cy),
        scale=c_scale,
        body_lean=float(params.get("body_lean", 0.0)),
        head_tilt=float(params.get("head_tilt", 0.0)),
        left_hand_target=l_target,
        right_hand_target=r_target,
        walk_phase=float(params.get("walk_phase", 0.0)),
        expression_name=str(params.get("expression", "neutral")),
        blink=float(params.get("blink", 0.0)),
        viseme=Viseme(str(params.get("viseme", "X"))),
    )

    if shadows:
        ctx.save()
        ctx.translate(cx, max(pose.left_foot.y, pose.right_foot.y) + 4.0 * c_scale)
        ctx.scale(1.0, 0.22)
        _set_color(ctx, "#000000", 0.42)
        ctx.arc(0, 0, 52.0 * c_scale, 0, math.tau)
        ctx.fill()
        ctx.restore()

    def draw_limb(p0: Vec2, p1: Vec2, p2: Vec2, color: str, width: float) -> None:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        _set_color(ctx, color, 1.0)
        ctx.set_line_width(width)
        ctx.move_to(p0.x, p0.y)
        ctx.line_to(p1.x, p1.y)
        ctx.line_to(p2.x, p2.y)
        ctx.stroke()

    draw_limb(pose.left_hip, pose.left_knee, pose.left_foot, asset.outfit_secondary, 14.0 * c_scale)
    draw_limb(pose.right_hip, pose.right_knee, pose.right_foot, asset.outfit_secondary, 14.0 * c_scale)
    draw_limb(pose.left_shoulder, pose.left_elbow, pose.left_hand, asset.outfit_primary, 12.0 * c_scale)
    _set_color(ctx, asset.skin_color, 1.0)
    ctx.arc(pose.left_hand.x, pose.left_hand.y, 7.0 * c_scale, 0, math.tau)
    ctx.fill()

    _set_color(ctx, asset.outfit_primary, 1.0)
    ctx.move_to(pose.left_shoulder.x, pose.left_shoulder.y)
    ctx.line_to(pose.right_shoulder.x, pose.right_shoulder.y)
    ctx.line_to(pose.right_hip.x + 4.0 * c_scale, pose.right_hip.y)
    ctx.line_to(pose.left_hip.x - 4.0 * c_scale, pose.left_hip.y)
    ctx.close_path()
    ctx.fill()

    _set_color(ctx, asset.accent_color, 0.95)
    ctx.set_line_width(4.5 * c_scale)
    ctx.move_to(pose.chest.x, pose.chest.y + 8.0 * c_scale)
    ctx.line_to(pose.hip.x, pose.hip.y - 10.0 * c_scale)
    ctx.stroke()

    hr = asset.head_radius * c_scale
    hc = pose.head_center
    _set_color(ctx, asset.skin_color, 1.0)
    ctx.arc(hc.x, hc.y, hr, 0, math.tau)
    ctx.fill()

    _set_color(ctx, asset.hair_color, 1.0)
    ctx.arc(hc.x, hc.y - hr * 0.14, hr * 1.03, math.pi * 1.05, math.pi * 1.98)
    ctx.close_path()
    ctx.fill()

    expr = pose.expression
    eye_dx = hr * 0.34
    eye_y = hc.y - hr * 0.08
    eye_r = hr * 0.13
    for sign in (-1.0, 1.0):
        ex = hc.x + sign * eye_dx
        ctx.save()
        ctx.translate(ex, eye_y)
        ctx.scale(1.0, max(0.1, expr.eye_openness))
        _set_color(ctx, "#FFFFFF", 1.0)
        ctx.arc(0, 0, eye_r, 0, math.tau)
        ctx.fill()
        _set_color(ctx, "#111827", 1.0)
        ctx.arc(expr.pupil_offset_x * eye_r * 0.4, expr.pupil_offset_y * eye_r * 0.4, eye_r * 0.52, 0, math.tau)
        ctx.fill()
        ctx.restore()

        _set_color(ctx, asset.hair_color, 1.0)
        ctx.set_line_width(2.8 * c_scale)
        by = eye_y - hr * (0.28 + 0.08 * expr.eyebrow_lift)
        tilt = expr.eyebrow_tilt * hr * 0.08 * sign
        ctx.move_to(ex - eye_r * 1.1, by + tilt)
        ctx.line_to(ex + eye_r * 1.1, by - tilt)
        ctx.stroke()

    my = hc.y + hr * 0.38
    v = pose.viseme
    _set_color(ctx, "#7A1F2B", 1.0)
    if v in (Viseme.X, Viseme.A):
        ctx.set_line_width(2.5 * c_scale)
        ctx.move_to(hc.x - hr * 0.24, my)
        ctx.curve_to(
            hc.x - hr * 0.08, my + expr.smile * hr * 0.14,
            hc.x + hr * 0.08, my + expr.smile * hr * 0.14,
            hc.x + hr * 0.24, my,
        )
        ctx.stroke()
    elif v in (Viseme.B, Viseme.F):
        ctx.rectangle(hc.x - hr * 0.22, my - hr * 0.06, hr * 0.44, hr * 0.12)
        ctx.fill()
        _set_color(ctx, "#FFFFFF", 0.95)
        ctx.rectangle(hc.x - hr * 0.18, my - hr * 0.05, hr * 0.36, hr * 0.05)
        ctx.fill()
    elif v in (Viseme.E, Viseme.H):
        ctx.arc(hc.x, my, hr * (0.14 if v == Viseme.H else 0.19), 0, math.tau)
        ctx.fill()
    else:
        mw = hr * 0.26
        mh = hr * (0.22 if v == Viseme.D else 0.15)
        ctx.save()
        ctx.translate(hc.x, my)
        ctx.scale(1.0, mh / max(mw, 1e-4))
        ctx.arc(0, 0, mw, 0, math.tau)
        ctx.fill()
        ctx.restore()

    draw_limb(pose.right_shoulder, pose.right_elbow, pose.right_hand, asset.outfit_primary, 12.0 * c_scale)
    _set_color(ctx, asset.skin_color, 1.0)
    ctx.arc(pose.right_hand.x, pose.right_hand.y, 7.0 * c_scale, 0, math.tau)
    ctx.fill()


def _draw_caption_overlay(frame: np.ndarray, text: str, use_native: bool) -> np.ndarray:
    if not text:
        return frame
    h, w = frame.shape[:2]
    sy = h / 720.0
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    bar_h = 50 * sy
    y0 = h - bar_h - 18 * sy
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(20 * sy)
    ext = ctx.text_extents(text)
    bw = min(w - 72 * sy, ext.width + 48 * sy)
    bx = (w - bw) * 0.5
    rad = 10 * sy
    ctx.new_sub_path()
    ctx.arc(bx + bw - rad, y0 + rad, rad, -math.pi * 0.5, 0)
    ctx.arc(bx + bw - rad, y0 + bar_h - rad, rad, 0, math.pi * 0.5)
    ctx.arc(bx + rad, y0 + bar_h - rad, rad, math.pi * 0.5, math.pi)
    ctx.arc(bx + rad, y0 + rad, rad, math.pi, math.pi * 1.5)
    ctx.close_path()
    _set_color(ctx, "#0F1218", 0.84)
    ctx.fill()
    _set_color(ctx, "#F8FAFC", 1.0)
    ctx.move_to(w * 0.5 - ext.width * 0.5 - ext.x_bearing, y0 + bar_h * 0.5 + ext.height * 0.5)
    ctx.show_text(text)
    cap_rgba = _cairo_surface_to_rgba(surf)
    return composite_rgba(frame, cap_rgba, opacity=1.0, blend_mode="normal", use_native=use_native)


class CPURenderBackend(RenderBackend):
    """Default deterministic CPU-first backend (Cairo 2D + Vector/Cutouts + C++17/NumPy 3D & Compositor)."""

    name = "cpu_cairo_native"

    def __init__(self, use_native: bool = True) -> None:
        self.use_native = use_native

    def render_frame(
        self,
        scene: Scene,
        state: FrameState,
        quality: QualityProfile,
    ) -> np.ndarray:
        w, h = state.width, state.height
        scale_y = h / 720.0
        bg = Color.from_hex(state.background_color).to_rgba_u8()

        frame = np.empty((h, w, 4), dtype=np.uint8)
        frame[:, :, 0] = bg[0]
        frame[:, :, 1] = bg[1]
        frame[:, :, 2] = bg[2]
        frame[:, :, 3] = 255

        cam = state.camera
        cam_x = float(cam.get("x", 0.0)) * scale_y
        cam_y = float(cam.get("y", 0.0)) * scale_y
        cam_zoom = float(cam.get("zoom", 1.0))

        for layer in state.layers:
            opacity = float(layer.get("opacity", 1.0))
            if opacity <= 1e-4:
                continue
            kind = layer["kind"]
            params = layer.get("params", {})
            blend = layer.get("blend_mode", "normal")
            parallax = float(layer.get("parallax", 1.0))
            layer_dof = float(params.get("dof_blur", 0.0)) * scale_y

            if kind == "image":
                img_rgba = render_image_cutout_layer(
                    w, h, params, cam_x, cam_y, cam_zoom, parallax, base_dir=scene.base_dir
                )
                composite_rgba(frame, img_rgba, opacity=opacity, blend_mode=blend, use_native=self.use_native)
                continue

            if kind == "mesh3d":
                mesh_rgba = render_mesh3d_layer(
                    w, h, params, cam, state.lights, use_native=self.use_native
                )
                if layer_dof > 0.1:
                    k = max(3, int(round(layer_dof * 4.0)) | 1)
                    mesh_rgba = cv2.GaussianBlur(mesh_rgba, (k, k), sigmaX=layer_dof, sigmaY=layer_dof)
                composite_rgba(frame, mesh_rgba, opacity=opacity, blend_mode=blend, use_native=self.use_native)
                continue

            surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
            ctx = cairo.Context(surface)
            ctx.set_antialias(cairo.ANTIALIAS_BEST if quality.antialias else cairo.ANTIALIAS_FAST)

            if kind != "background" and parallax > 0.0:
                ctx.translate(w * 0.5, h * 0.5)
                ctx.scale(cam_zoom, cam_zoom)
                ctx.translate(-w * 0.5 - cam_x * parallax, -h * 0.5 - cam_y * parallax)

            if kind == "background":
                _draw_background(ctx, w, h, params)
            elif kind == "parallax":
                _draw_parallax_ridge(ctx, w, h, params, cam_x, parallax)
            elif kind == "vector":
                _draw_vector(ctx, w, h, params, scale_y)
            elif kind == "shape":
                _draw_shape(ctx, w, h, params, scale_y)
            elif kind == "text":
                _draw_text(ctx, w, h, params, scale_y)
            elif kind == "counter":
                _draw_counter(ctx, w, h, params, scale_y)
            elif kind == "speech_bubble":
                _draw_speech_bubble(ctx, w, h, params, scale_y)
            elif kind == "chart":
                _draw_chart(ctx, w, h, params, scale_y)
            elif kind == "character":
                cid = params.get("character_id", "")
                asset = scene.characters.get(cid, CharacterAsset(cid or "default", "Character"))
                _draw_character(ctx, w, h, params, asset, scale_y, shadows=quality.enable_shadows)
            elif kind == "particles":
                ps = ParticleSystem(
                    count=int(params.get("count", 45)),
                    spread_x=w,
                    spread_y=h,
                    velocity=Vec2(float(params.get("vx", 14.0)), float(params.get("vy", -24.0))),
                    min_radius=float(params.get("min_radius", 1.5)) * scale_y,
                    max_radius=float(params.get("max_radius", 4.0)) * scale_y,
                    color_hex=params.get("color", "#FDE68A"),
                    seed=int(params.get("seed", state.seed)),
                )
                for p in ps.evaluate(state.time, w, h):
                    _set_color(ctx, p.color_hex, p.alpha)
                    ctx.arc(p.x, p.y, p.radius, 0, math.tau)
                    ctx.fill()

            layer_rgba = _cairo_surface_to_rgba(surface)
            if layer_dof > 0.1:
                k = max(3, int(round(layer_dof * 4.0)) | 1)
                layer_rgba = cv2.GaussianBlur(layer_rgba, (k, k), sigmaX=layer_dof, sigmaY=layer_dof)
            composite_rgba(frame, layer_rgba, opacity=opacity, blend_mode=blend, use_native=self.use_native)

        if quality.enable_post_fx:
            for light in state.lights:
                if light.get("kind") == "radial_glow":
                    pos = light.get("position", [0.5, 0.35, 0.0])
                    frame = apply_radial_light_glow(
                        frame,
                        float(pos[0]),
                        float(pos[1]),
                        float(light.get("radius", 360.0)) * scale_y,
                        light.get("color", "#FFB347"),
                        float(light.get("intensity", 0.25)),
                    )
            frame = apply_post_effects(
                frame,
                state.post_effects,
                frame_index=state.frame_index,
                seed=state.seed,
                use_native=self.use_native,
            )

        if state.caption:
            frame = _draw_caption_overlay(frame, state.caption, use_native=self.use_native)
        return frame
