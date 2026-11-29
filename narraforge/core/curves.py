"""Keyframe animation tracks and parametric motion curves."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Sequence, Tuple

from .math3d import clamp, lerp


class Easing(str, Enum):
    LINEAR = "linear"
    STEP = "step"
    EASE_IN = "ease_in"
    EASE_OUT = "ease_out"
    EASE_IN_OUT = "ease_in_out"
    SINE_IN_OUT = "sine_in_out"
    ELASTIC_OUT = "elastic_out"
    BOUNCE_OUT = "bounce_out"
    SPRING = "spring"
    CUBIC_BEZIER = "cubic_bezier"


def cubic_bezier(t: float, p1x: float, p1y: float, p2x: float, p2y: float) -> float:
    """Evaluate a 2D cubic Bezier easing curve y(x=t) using Newton-Raphson + bisection."""
    t = clamp(t, 0.0, 1.0)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0

    def sample_x(u: float) -> float:
        inv = 1.0 - u
        return 3.0 * inv * inv * u * p1x + 3.0 * inv * u * u * p2x + u * u * u

    def sample_dx(u: float) -> float:
        inv = 1.0 - u
        return 3.0 * inv * inv * p1x + 6.0 * inv * u * (p2x - p1x) + 3.0 * u * u * (1.0 - p2x)

    def sample_y(u: float) -> float:
        inv = 1.0 - u
        return 3.0 * inv * inv * u * p1y + 3.0 * inv * u * u * p2y + u * u * u

    u = t
    lo, hi = 0.0, 1.0
    for _ in range(8):
        x = sample_x(u) - t
        if abs(x) < 1e-7:
            return sample_y(u)
        dx = sample_dx(u)
        if abs(dx) > 1e-6:
            next_u = u - x / dx
            if lo < next_u < hi:
                u = next_u
                continue
        if x > 0.0:
            hi = u
        else:
            lo = u
        u = 0.5 * (lo + hi)
    return sample_y(u)


def evaluate_easing(
    easing: Easing | str,
    t: float,
    bezier_params: Tuple[float, float, float, float] = (0.42, 0.0, 0.58, 1.0),
) -> float:
    t = clamp(t, 0.0, 1.0)
    e = Easing(easing) if isinstance(easing, str) else easing
    if e == Easing.LINEAR:
        return t
    if e == Easing.STEP:
        return 0.0 if t < 1.0 else 1.0
    if e == Easing.EASE_IN:
        return t * t * t
    if e == Easing.EASE_OUT:
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if e == Easing.EASE_IN_OUT:
        return 4.0 * t * t * t if t < 0.5 else 1.0 - pow(-2.0 * t + 2.0, 3) * 0.5
    if e == Easing.SINE_IN_OUT:
        return 0.5 * (1.0 - math.cos(math.pi * t))
    if e == Easing.ELASTIC_OUT:
        if t in (0.0, 1.0):
            return t
        return pow(2.0, -10.0 * t) * math.sin((t * 10.0 - 0.75) * (2.0 * math.pi / 3.0)) + 1.0
    if e == Easing.BOUNCE_OUT:
        n1, d1 = 7.5625, 2.75
        if t < 1.0 / d1:
            return n1 * t * t
        if t < 2.0 / d1:
            t -= 1.5 / d1
            return n1 * t * t + 0.75
        if t < 2.5 / d1:
            t -= 2.25 / d1
            return n1 * t * t + 0.9375
        t -= 2.625 / d1
        return n1 * t * t + 0.984375
    if e == Easing.SPRING:
        # Critically underdamped analytical spring response
        return 1.0 - math.exp(-6.0 * t) * math.cos(12.0 * t)
    if e == Easing.CUBIC_BEZIER:
        return cubic_bezier(t, *bezier_params)
    return t


@dataclass(frozen=True)
class Keyframe:
    time: float
    value: float
    easing: Easing = Easing.EASE_IN_OUT
    bezier: Tuple[float, float, float, float] = (0.42, 0.0, 0.58, 1.0)


class Track:
    """Time-indexed scalar animation track with deterministic interpolation."""

    def __init__(self, keyframes: Sequence[Keyframe]) -> None:
        if not keyframes:
            raise ValueError("Track requires at least one keyframe")
        self.keyframes: List[Keyframe] = sorted(keyframes, key=lambda k: k.time)

    @classmethod
    def constant(cls, value: float) -> Track:
        return cls([Keyframe(0.0, value, Easing.LINEAR)])

    @classmethod
    def from_list(cls, items: Sequence[dict]) -> Track:
        kfs = []
        for item in items:
            easing = Easing(item.get("easing", "ease_in_out"))
            bezier = tuple(item.get("bezier", (0.42, 0.0, 0.58, 1.0)))
            kfs.append(Keyframe(float(item["t"]), float(item["v"]), easing, bezier))
        return cls(kfs)

    def evaluate(self, t: float) -> float:
        if t <= self.keyframes[0].time:
            return self.keyframes[0].value
        if t >= self.keyframes[-1].time:
            return self.keyframes[-1].value
        for i in range(len(self.keyframes) - 1):
            k0 = self.keyframes[i]
            k1 = self.keyframes[i + 1]
            if k0.time <= t <= k1.time:
                span = k1.time - k0.time
                if span <= 1e-12:
                    return k1.value
                local_t = (t - k0.time) / span
                eased = evaluate_easing(k0.easing, local_t, k0.bezier)
                return lerp(k0.value, k1.value, eased)
        return self.keyframes[-1].value


def sample_procedural(fn: Callable[[float], float], t: float) -> float:
    return float(fn(t))
