"""Deterministic procedural animation and physics-based secondary motion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

from .math3d import DeterministicRNG, Vec2


@dataclass
class SpringDamper:
    """Analytical/fixed-step damped harmonic oscillator for secondary motion."""

    stiffness: float = 120.0
    damping: float = 14.0
    mass: float = 1.0

    def simulate(
        self,
        target_fn,
        t: float,
        initial_pos: float = 0.0,
        initial_vel: float = 0.0,
        dt: float = 1.0 / 120.0,
    ) -> Tuple[float, float]:
        """Deterministically integrate from t=0 to t with fixed substeps."""
        if t <= 0.0:
            return initial_pos, initial_vel
        steps = max(1, int(math.ceil(t / dt)))
        h = t / steps
        x = initial_pos
        v = initial_vel
        for i in range(steps):
            ti = i * h
            target = float(target_fn(ti))
            force = -self.stiffness * (x - target) - self.damping * v
            a = force / max(self.mass, 1e-6)
            v += a * h
            x += v * h
        return x, v


@dataclass(frozen=True)
class Particle:
    x: float
    y: float
    radius: float
    alpha: float
    color_hex: str


class ParticleSystem:
    """Closed-form deterministic particle emitter (stateless at any frame time t)."""

    def __init__(
        self,
        origin: Vec2 = Vec2(0.0, 0.0),
        count: int = 40,
        spread_x: float = 1200.0,
        spread_y: float = 700.0,
        velocity: Vec2 = Vec2(12.0, -28.0),
        gravity: float = 0.0,
        min_radius: float = 1.5,
        max_radius: float = 4.5,
        color_hex: str = "#F5D791",
        seed: int = 1337,
    ) -> None:
        self.origin = origin
        self.count = count
        self.spread_x = spread_x
        self.spread_y = spread_y
        self.velocity = velocity
        self.gravity = gravity
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.color_hex = color_hex
        self.seed = seed

    def evaluate(self, t: float, width: int, height: int) -> List[Particle]:
        rng = DeterministicRNG(self.seed).generator_for_frame(0, "particles")
        base_x = rng.uniform(0.0, self.spread_x, size=self.count)
        base_y = rng.uniform(0.0, self.spread_y, size=self.count)
        speed_scale = rng.uniform(0.4, 1.5, size=self.count)
        radii = rng.uniform(self.min_radius, self.max_radius, size=self.count)
        phases = rng.uniform(0.0, math.tau, size=self.count)

        particles: List[Particle] = []
        for i in range(self.count):
            px = (self.origin.x + base_x[i] + self.velocity.x * speed_scale[i] * t + math.sin(t * 1.3 + phases[i]) * 18.0) % max(width, 1)
            py = (self.origin.y + base_y[i] + self.velocity.y * speed_scale[i] * t + 0.5 * self.gravity * t * t) % max(height, 1)
            alpha = 0.25 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.1 + phases[i]))
            particles.append(Particle(float(px), float(py), float(radii[i]), float(alpha), self.color_hex))
        return particles


class CameraShake:
    """Multi-octave deterministic sinusoidal handheld camera drift & shake."""

    def __init__(self, amplitude_px: float = 6.0, frequency: float = 1.8, seed: int = 7) -> None:
        self.amplitude_px = amplitude_px
        self.frequency = frequency
        self.seed = seed

    def evaluate(self, t: float) -> Vec2:
        rng = DeterministicRNG(self.seed).generator_for_frame(0, "camshake")
        p = rng.uniform(0.0, math.tau, size=6)
        w = self.frequency * math.tau
        dx = (
            0.60 * math.sin(w * t * 0.5 + p[0])
            + 0.28 * math.sin(w * t * 1.13 + p[1])
            + 0.12 * math.sin(w * t * 2.41 + p[2])
        ) * self.amplitude_px
        dy = (
            0.60 * math.cos(w * t * 0.47 + p[3])
            + 0.28 * math.sin(w * t * 1.29 + p[4])
            + 0.12 * math.cos(w * t * 2.17 + p[5])
        ) * self.amplitude_px
        return Vec2(dx, dy)
