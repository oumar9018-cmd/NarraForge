"""Deterministic 2D/3D vector, matrix, color, and PRNG primitives.

All math operations are pure and deterministic across platforms so that
identical scene states produce bit-identical frame hashes and visual output.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


def clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


@dataclass(frozen=True)
class Vec2:
    x: float = 0.0
    y: float = 0.0

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2:
        return self.__mul__(scalar)

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> Vec2:
        mag = self.length()
        if mag < 1e-12:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / mag, self.y / mag)

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y

    def distance_to(self, other: Vec2) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def rotate(self, radians: float) -> Vec2:
        c = math.cos(radians)
        s = math.sin(radians)
        return Vec2(self.x * c - self.y * s, self.x * s + self.y * c)

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other: Vec3) -> Vec3:
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3) -> Vec3:
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar: float) -> Vec3:
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> Vec3:
        return self.__mul__(scalar)

    def __neg__(self) -> Vec3:
        return Vec3(-self.x, -self.y, -self.z)

    def length(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> Vec3:
        mag = self.length()
        if mag < 1e-12:
            return Vec3(0.0, 0.0, 0.0)
        return Vec3(self.x / mag, self.y / mag, self.z / mag)

    def dot(self, other: Vec3) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3) -> Vec3:
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def to_np(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def to_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass(frozen=True)
class Vec4:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    w: float = 1.0


@dataclass(frozen=True)
class Color:
    """RGBA color in [0.0, 1.0] linear-friendly float range."""

    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    a: float = 1.0

    @classmethod
    def from_hex(cls, hex_str: str, alpha: float = 1.0) -> Color:
        s = hex_str.strip().lstrip("#")
        if len(s) == 6:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            return cls(r, g, b, alpha)
        if len(s) == 8:
            r = int(s[0:2], 16) / 255.0
            g = int(s[2:4], 16) / 255.0
            b = int(s[4:6], 16) / 255.0
            a = int(s[6:8], 16) / 255.0
            return cls(r, g, b, a)
        raise ValueError(f"Invalid hex color: {hex_str}")

    def to_rgba_u8(self) -> Tuple[int, int, int, int]:
        return (
            int(clamp(self.r, 0.0, 1.0) * 255.0 + 0.5),
            int(clamp(self.g, 0.0, 1.0) * 255.0 + 0.5),
            int(clamp(self.b, 0.0, 1.0) * 255.0 + 0.5),
            int(clamp(self.a, 0.0, 1.0) * 255.0 + 0.5),
        )

    def to_tuple(self) -> Tuple[float, float, float, float]:
        return (self.r, self.g, self.b, self.a)

    def lerp(self, other: Color, t: float) -> Color:
        return Color(
            lerp(self.r, other.r, t),
            lerp(self.g, other.g, t),
            lerp(self.b, other.b, t),
            lerp(self.a, other.a, t),
        )


class Mat4:
    """Row-major 4x4 float64 homogeneous transformation matrix."""

    __slots__ = ("m",)

    def __init__(self, m: np.ndarray | None = None) -> None:
        if m is None:
            self.m = np.eye(4, dtype=np.float64)
        else:
            arr = np.asarray(m, dtype=np.float64)
            if arr.shape != (4, 4):
                raise ValueError(f"Expected (4,4) matrix, got {arr.shape}")
            self.m = arr.copy()

    @classmethod
    def identity(cls) -> Mat4:
        return cls()

    @classmethod
    def translation(cls, x: float, y: float, z: float) -> Mat4:
        m = np.eye(4, dtype=np.float64)
        m[0, 3] = x
        m[1, 3] = y
        m[2, 3] = z
        return cls(m)

    @classmethod
    def scale(cls, sx: float, sy: float, sz: float) -> Mat4:
        m = np.eye(4, dtype=np.float64)
        m[0, 0] = sx
        m[1, 1] = sy
        m[2, 2] = sz
        return cls(m)

    @classmethod
    def rotation_x(cls, rad: float) -> Mat4:
        c, s = math.cos(rad), math.sin(rad)
        m = np.eye(4, dtype=np.float64)
        m[1, 1], m[1, 2] = c, -s
        m[2, 1], m[2, 2] = s, c
        return cls(m)

    @classmethod
    def rotation_y(cls, rad: float) -> Mat4:
        c, s = math.cos(rad), math.sin(rad)
        m = np.eye(4, dtype=np.float64)
        m[0, 0], m[0, 2] = c, s
        m[2, 0], m[2, 2] = -s, c
        return cls(m)

    @classmethod
    def rotation_z(cls, rad: float) -> Mat4:
        c, s = math.cos(rad), math.sin(rad)
        m = np.eye(4, dtype=np.float64)
        m[0, 0], m[0, 1] = c, -s
        m[1, 0], m[1, 1] = s, c
        return cls(m)

    @classmethod
    def euler_xyz(cls, rx: float, ry: float, rz: float) -> Mat4:
        return cls.rotation_z(rz) @ cls.rotation_y(ry) @ cls.rotation_x(rx)

    @classmethod
    def look_at(cls, eye: Vec3, target: Vec3, up: Vec3 = Vec3(0.0, 1.0, 0.0)) -> Mat4:
        forward = (target - eye).normalized()
        right = forward.cross(up).normalized()
        true_up = right.cross(forward)
        m = np.eye(4, dtype=np.float64)
        m[0, 0], m[0, 1], m[0, 2] = right.x, right.y, right.z
        m[1, 0], m[1, 1], m[1, 2] = true_up.x, true_up.y, true_up.z
        m[2, 0], m[2, 1], m[2, 2] = -forward.x, -forward.y, -forward.z
        m[0, 3] = -right.dot(eye)
        m[1, 3] = -true_up.dot(eye)
        m[2, 3] = forward.dot(eye)
        return cls(m)

    @classmethod
    def perspective(cls, fov_deg: float, aspect: float, near: float, far: float) -> Mat4:
        f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
        m = np.zeros((4, 4), dtype=np.float64)
        m[0, 0] = f / max(aspect, 1e-6)
        m[1, 1] = f
        m[2, 2] = (far + near) / (near - far)
        m[2, 3] = (2.0 * far * near) / (near - far)
        m[3, 2] = -1.0
        return cls(m)

    def __matmul__(self, other: Mat4) -> Mat4:
        return Mat4(self.m @ other.m)

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform (N, 3) points returning (N, 4) homogeneous coordinates."""
        n = pts.shape[0]
        hom = np.ones((n, 4), dtype=np.float64)
        hom[:, :3] = pts
        return hom @ self.m.T


class DeterministicRNG:
    """Stateless/seeded deterministic PRNG for reproducible grain, particles, and camera shake."""

    def __init__(self, seed: int | str = 42) -> None:
        if isinstance(seed, str):
            digest = hashlib.sha256(seed.encode("utf-8")).digest()
            self.seed = int.from_bytes(digest[:8], "little")
        else:
            self.seed = int(seed) & 0xFFFFFFFFFFFFFFFF

    def generator_for_frame(self, frame_index: int, salt: str = "") -> np.random.Generator:
        key = f"{self.seed}:{frame_index}:{salt}".encode("utf-8")
        digest = hashlib.sha256(key).digest()
        frame_seed = int.from_bytes(digest[:8], "little")
        return np.random.default_rng(frame_seed)
