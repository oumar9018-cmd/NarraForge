"""Calligraphic Hand-Inked Stroke Engine & Reusable Studio Props for NARRAFORGE v0.4.0.

Replaces sterile uniform computer lines with tapered, slightly organic hand-drawn
ink strokes and studio-proportioned reusable props (hands, wine glasses, cushions).
"""

from __future__ import annotations

import math
from typing import List, Tuple

import cairo

from ..core.math3d import Color, DeterministicRNG


def _hex(ctx: cairo.Context, hstr: str, alpha: float = 1.0) -> None:
    c = Color.from_hex(hstr, alpha)
    ctx.set_source_rgba(c.r, c.g, c.b, c.a)


def ink_cubic_stroke(
    ctx: cairo.Context,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    w_start: float,
    w_end: float,
    color: str = "#14161D",
    alpha: float = 1.0,
    wobble: float = 0.8,
    steps: int = 16,
    seed: int = 11,
) -> None:
    """Draw a tapered, hand-inked cubic Bezier stroke with subtle organic nib wobble."""
    rng = DeterministicRNG(seed).generator_for_frame(0, "ink_nib")
    jitter = rng.uniform(-wobble, wobble, size=(steps + 1, 2))
    jitter[0] = 0.0
    jitter[-1] = 0.0

    _hex(ctx, color, alpha)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    prev = p0
    for i in range(1, steps + 1):
        u = i / steps
        inv = 1.0 - u
        x = (
            inv * inv * inv * p0[0]
            + 3.0 * inv * inv * u * p1[0]
            + 3.0 * inv * u * u * p2[0]
            + u * u * u * p3[0]
            + float(jitter[i, 0])
        )
        y = (
            inv * inv * inv * p0[1]
            + 3.0 * inv * inv * u * p1[1]
            + 3.0 * inv * u * u * p2[1]
            + u * u * u * p3[1]
            + float(jitter[i, 1])
        )
        # Subtle pressure swell in the middle of the stroke
        pressure = 0.88 + 0.24 * math.sin(u * math.pi)
        w = (w_start + (w_end - w_start) * u) * pressure
        ctx.set_line_width(max(0.8, w))
        ctx.move_to(prev[0], prev[1])
        ctx.line_to(x, y)
        ctx.stroke()
        prev = (x, y)


def draw_studio_wine_glass(ctx: cairo.Context, x: float, y: float, scale: float) -> None:
    """Draw a translucent stemmed red-wine glass with meniscus and specular highlight."""
    s = scale
    ctx.save()
    ctx.translate(x, y)

    # Glass bowl silhouette (translucent)
    _hex(ctx, "#FEF3C7", 0.22)
    ctx.move_to(-22 * s, -72 * s)
    ctx.line_to(22 * s, -72 * s)
    ctx.curve_to(24 * s, -34 * s, 14 * s, -22 * s, 0, -22 * s)
    ctx.curve_to(-14 * s, -22 * s, -24 * s, -34 * s, -22 * s, -72 * s)
    ctx.close_path()
    ctx.fill()

    # Deep ruby wine fill inside lower bowl
    _hex(ctx, "#881337", 0.90)
    ctx.move_to(-20 * s, -48 * s)
    ctx.line_to(20 * s, -48 * s)
    ctx.curve_to(19 * s, -30 * s, 11 * s, -23 * s, 0, -23 * s)
    ctx.curve_to(-11 * s, -23 * s, -19 * s, -30 * s, -20 * s, -48 * s)
    ctx.close_path()
    ctx.fill()

    # Wine meniscus highlight
    _hex(ctx, "#F43F5E", 0.65)
    ctx.save()
    ctx.translate(0, -48 * s)
    ctx.scale(19 * s, 3.8 * s)
    ctx.arc(0, 0, 1.0, 0, math.tau)
    ctx.fill()
    ctx.restore()

    # Crisp glass rim, stem, and base
    _hex(ctx, "#FDE68A", 0.78)
    ctx.set_line_width(2.4 * s)
    ctx.move_to(-22 * s, -72 * s)
    ctx.curve_to(-24 * s, -34 * s, -14 * s, -22 * s, 0, -22 * s)
    ctx.curve_to(14 * s, -22 * s, 24 * s, -34 * s, 22 * s, -72 * s)
    ctx.stroke()

    ctx.set_line_width(2.8 * s)
    ctx.move_to(0, -22 * s)
    ctx.line_to(0, 14 * s)
    ctx.stroke()

    # Oval glass base
    ctx.save()
    ctx.translate(0, 15 * s)
    ctx.scale(18 * s, 4.5 * s)
    ctx.arc(0, 0, 1.0, 0, math.tau)
    ctx.set_line_width(2.4 / (18 * s))
    ctx.stroke()
    ctx.restore()

    # Specular vertical glass glint
    _hex(ctx, "#FFFFFF", 0.60)
    ctx.set_line_width(2.2 * s)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(-14 * s, -64 * s)
    ctx.curve_to(-15 * s, -52 * s, -13 * s, -40 * s, -10 * s, -34 * s)
    ctx.stroke()

    ctx.restore()


def draw_studio_gloved_hand(
    ctx: cairo.Context,
    x: float,
    y: float,
    scale: float,
    angle: float = -0.18,
    rim_color: str = "#86EFAC",
) -> None:
    """Draw a realistic studio-styled black-gloved hand with white shirt cuff & angled thumb/fingers."""
    s = scale
    ctx.save()
    ctx.translate(x, y)
    ctx.rotate(angle)

    # Dark suit sleeve
    _hex(ctx, "#11141C", 1.0)
    ctx.move_to(-140 * s, 32 * s)
    ctx.line_to(-54 * s, 18 * s)
    ctx.line_to(-58 * s, -18 * s)
    ctx.line_to(-140 * s, -10 * s)
    ctx.close_path()
    ctx.fill_preserve()
    _hex(ctx, "#05070B", 1.0)
    ctx.set_line_width(3.0 * s)
    ctx.stroke()

    # Crisp white dress-shirt cuff peaking out!
    _hex(ctx, "#E2E8F0", 0.96)
    ctx.move_to(-56 * s, 16 * s)
    ctx.line_to(-40 * s, 14 * s)
    ctx.line_to(-44 * s, -16 * s)
    ctx.line_to(-58 * s, -16 * s)
    ctx.close_path()
    ctx.fill_preserve()
    _hex(ctx, "#0F172A", 1.0)
    ctx.set_line_width(2.4 * s)
    ctx.stroke()

    # Black leather gloved palm + raised thumb + 4 naturally tapered fingers
    _hex(ctx, "#181C20", 1.0)
    ctx.move_to(-42 * s, 14 * s)
    ctx.curve_to(-16 * s, 22 * s, 14 * s, 20 * s, 32 * s, 14 * s)
    ctx.curve_to(42 * s, 6 * s, 42 * s, -14 * s, 24 * s, -18 * s)
    # Angled upper thumb
    ctx.curve_to(12 * s, -28 * s, 18 * s, -48 * s, 4 * s, -46 * s)
    ctx.curve_to(-10 * s, -44 * s, -16 * s, -22 * s, -42 * s, -14 * s)
    ctx.close_path()
    ctx.fill_preserve()
    _hex(ctx, "#05070B", 1.0)
    ctx.set_line_width(3.0 * s)
    ctx.stroke()

    # 4 naturally angled curved fingers reaching right
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    fingers = [
        (24, -14, 62, -20, 9.5),
        (28, -5, 68, -7, 9.8),
        (28, 4, 64, 5, 9.2),
        (22, 13, 52, 16, 8.2),
    ]
    for fx0, fy0, fx1, fy1, fw in fingers:
        _hex(ctx, "#181C20", 1.0)
        ctx.set_line_width(fw * s)
        ctx.move_to(fx0 * s, fy0 * s)
        ctx.curve_to((fx0 + 18) * s, (fy0 - 3) * s, (fx1 - 12) * s, (fy1 - 2) * s, fx1 * s, fy1 * s)
        ctx.stroke()
        # Subtle green leather rim highlight on top edge of each finger
        _hex(ctx, rim_color, 0.55)
        ctx.set_line_width(2.0 * s)
        ctx.move_to((fx0 + 4) * s, (fy0 - fw * 0.32) * s)
        ctx.line_to((fx1 - 4) * s, (fy1 - fw * 0.30) * s)
        ctx.stroke()

    ctx.restore()
