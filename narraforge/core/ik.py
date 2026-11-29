"""Skeletal Forward Kinematics (FK), Analytic 2-Bone IK, and Multi-Bone FABRIK IK."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .math3d import Vec2, clamp


@dataclass
class Bone:
    name: str
    length: float
    local_angle: float = 0.0  # radians relative to parent
    parent: Optional[str] = None
    offset: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))


class Skeleton:
    """Hierarchical 2D skeletal rig supporting FK evaluation and IK overrides."""

    def __init__(self, root_position: Vec2 = Vec2(0.0, 0.0)) -> None:
        self.root_position = root_position
        self.bones: Dict[str, Bone] = {}
        self._order: List[str] = []

    def add_bone(self, bone: Bone) -> None:
        if bone.parent is not None and bone.parent not in self.bones:
            raise ValueError(f"Parent bone '{bone.parent}' not found for '{bone.name}'")
        self.bones[bone.name] = bone
        if bone.name not in self._order:
            self._order.append(bone.name)

    def evaluate_fk(self) -> Dict[str, Tuple[Vec2, Vec2, float]]:
        """Return {bone_name: (start_pos, end_pos, world_angle)} for all bones."""
        world: Dict[str, Tuple[Vec2, Vec2, float]] = {}
        for name in self._order:
            bone = self.bones[name]
            if bone.parent is None:
                start = self.root_position + bone.offset
                angle = bone.local_angle
            else:
                _, parent_end, parent_angle = world[bone.parent]
                start = parent_end + bone.offset.rotate(parent_angle)
                angle = parent_angle + bone.local_angle
            end = Vec2(
                start.x + math.cos(angle) * bone.length,
                start.y + math.sin(angle) * bone.length,
            )
            world[name] = (start, end, angle)
        return world


def solve_two_bone_ik(
    root: Vec2,
    target: Vec2,
    len1: float,
    len2: float,
    bend_direction: int = 1,
) -> Tuple[Vec2, Vec2]:
    """Analytic 2-bone IK solver returning (joint_pos, end_pos).

    Uses Law of Cosines with graceful clamping when target exceeds max reach.
    """
    delta = target - root
    dist = delta.length()
    max_reach = max(len1 + len2 - 1e-5, 1e-5)
    min_reach = abs(len1 - len2) + 1e-5

    base_angle = math.atan2(delta.y, delta.x) if dist > 1e-9 else 0.0
    clamped_dist = clamp(dist, min_reach, max_reach)

    cos_a = (len1 * len1 + clamped_dist * clamped_dist - len2 * len2) / max(2.0 * len1 * clamped_dist, 1e-9)
    cos_a = clamp(cos_a, -1.0, 1.0)
    angle_a = math.acos(cos_a)

    shoulder_angle = base_angle + (angle_a if bend_direction >= 0 else -angle_a)
    joint = Vec2(
        root.x + math.cos(shoulder_angle) * len1,
        root.y + math.sin(shoulder_angle) * len1,
    )
    if dist >= max_reach:
        end = Vec2(
            root.x + math.cos(base_angle) * (len1 + len2),
            root.y + math.sin(base_angle) * (len1 + len2),
        )
    else:
        to_end = (target - joint).normalized()
        end = joint + to_end * len2
    return joint, end


def solve_fabrik_ik(
    joints: List[Vec2],
    target: Vec2,
    tolerance: float = 1e-3,
    max_iterations: int = 20,
) -> List[Vec2]:
    """FABRIK (Forward And Backward Reaching Inverse Kinematics) for N-joint chains."""
    if len(joints) < 2:
        return list(joints)

    pts = list(joints)
    lengths = [pts[i].distance_to(pts[i + 1]) for i in range(len(pts) - 1)]
    total_len = sum(lengths)
    origin = pts[0]

    # Target unreachable: stretch straight toward target
    if origin.distance_to(target) >= total_len:
        direction = (target - origin).normalized()
        out = [origin]
        for seg_len in lengths:
            out.append(out[-1] + direction * seg_len)
        return out

    for _ in range(max_iterations):
        if pts[-1].distance_to(target) <= tolerance:
            break
        # Forward pass (end-effector to root)
        pts[-1] = target
        for i in range(len(pts) - 2, -1, -1):
            d = (pts[i] - pts[i + 1]).normalized()
            pts[i] = pts[i + 1] + d * lengths[i]
        # Backward pass (root to end-effector)
        pts[0] = origin
        for i in range(len(pts) - 1):
            d = (pts[i + 1] - pts[i]).normalized()
            pts[i + 1] = pts[i] + d * lengths[i]
    return pts
