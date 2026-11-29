"""Core math, curves, physics, and kinematics primitives."""

from .math3d import Vec2, Vec3, Vec4, Mat4, Color, DeterministicRNG, clamp, lerp
from .curves import Keyframe, Track, Easing, cubic_bezier
from .physics import SpringDamper, ParticleSystem, CameraShake
from .ik import Bone, Skeleton, solve_two_bone_ik, solve_fabrik_ik

__all__ = [
    "Vec2",
    "Vec3",
    "Vec4",
    "Mat4",
    "Color",
    "DeterministicRNG",
    "clamp",
    "lerp",
    "Keyframe",
    "Track",
    "Easing",
    "cubic_bezier",
    "SpringDamper",
    "ParticleSystem",
    "CameraShake",
    "Bone",
    "Skeleton",
    "solve_two_bone_ik",
    "solve_fabrik_ik",
]
