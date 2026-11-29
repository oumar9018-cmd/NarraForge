"""Reusable Character Identity, Skeletal Rig, and Facial Expression System."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from ..core.ik import Bone, Skeleton, solve_two_bone_ik
from ..core.math3d import Vec2
from .lipsync import Viseme


@dataclass(frozen=True)
class ExpressionPreset:
    name: str
    eyebrow_tilt: float = 0.0      # -1 (angry) to +1 (worried/raised)
    eyebrow_lift: float = 0.0      # -1 to +1
    eye_openness: float = 1.0      # 0 (closed/blink) to 1.2 (wide)
    pupil_offset_x: float = 0.0    # -1 to +1
    pupil_offset_y: float = 0.0    # -1 to +1
    smile: float = 0.2             # -1 (frown) to +1 (smile)


DEFAULT_EXPRESSIONS: Dict[str, ExpressionPreset] = {
    "neutral": ExpressionPreset("neutral", 0.0, 0.0, 1.0, 0.0, 0.0, 0.15),
    "happy": ExpressionPreset("happy", 0.2, 0.35, 0.95, 0.0, 0.0, 0.85),
    "focused": ExpressionPreset("focused", -0.35, -0.15, 0.85, 0.15, 0.0, 0.0),
    "surprised": ExpressionPreset("surprised", 0.1, 0.85, 1.2, 0.0, -0.05, -0.1),
    "serious": ExpressionPreset("serious", -0.45, -0.25, 0.9, 0.0, 0.0, -0.35),
}


@dataclass
class CharacterAsset:
    """Persistent character identity definition reusable across scenes and episodes."""

    character_id: str
    name: str
    skin_color: str = "#E8B896"
    hair_color: str = "#1E222B"
    outfit_primary: str = "#2B59C3"
    outfit_secondary: str = "#162033"
    accent_color: str = "#F5A623"
    head_radius: float = 34.0
    torso_length: float = 82.0
    upper_arm_length: float = 44.0
    lower_arm_length: float = 40.0
    upper_leg_length: float = 48.0
    lower_leg_length: float = 46.0
    style: str = "stylized"  # stylized | anime | documentary | geometric
    expressions: Dict[str, ExpressionPreset] = field(default_factory=lambda: dict(DEFAULT_EXPRESSIONS))

    def identity_hash(self) -> str:
        payload = json.dumps(
            {
                "id": self.character_id,
                "skin": self.skin_color,
                "hair": self.hair_color,
                "p": self.outfit_primary,
                "s": self.outfit_secondary,
                "a": self.accent_color,
                "style": self.style,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


@dataclass
class CharacterPose:
    """Evaluated per-frame character pose ready for deterministic rendering."""

    hip: Vec2
    chest: Vec2
    head_center: Vec2
    head_tilt: float
    left_shoulder: Vec2
    left_elbow: Vec2
    left_hand: Vec2
    right_shoulder: Vec2
    right_elbow: Vec2
    right_hand: Vec2
    left_hip: Vec2
    left_knee: Vec2
    left_foot: Vec2
    right_hip: Vec2
    right_knee: Vec2
    right_foot: Vec2
    expression: ExpressionPreset
    viseme: Viseme


class CharacterRig:
    """Builds a hierarchical skeleton + 2-bone IK limbs for a CharacterAsset."""

    def __init__(self, asset: CharacterAsset) -> None:
        self.asset = asset

    def evaluate_pose(
        self,
        root_pos: Vec2,
        scale: float = 1.0,
        body_lean: float = 0.0,
        head_tilt: float = 0.0,
        left_hand_target: Optional[Vec2] = None,
        right_hand_target: Optional[Vec2] = None,
        walk_phase: float = 0.0,
        expression_name: str = "neutral",
        blink: float = 0.0,
        viseme: Viseme = Viseme.X,
    ) -> CharacterPose:
        a = self.asset
        skel = Skeleton(root_pos)
        skel.add_bone(Bone("spine", a.torso_length * scale, -math.pi * 0.5 + body_lean))
        skel.add_bone(Bone("neck", a.head_radius * 0.45 * scale, head_tilt, parent="spine"))
        fk = skel.evaluate_fk()

        hip = fk["spine"][0]
        chest = fk["spine"][1]
        head_center = fk["neck"][1] + Vec2(0.0, -a.head_radius * 0.72 * scale)

        shoulder_w = 24.0 * scale
        hip_w = 14.0 * scale
        left_shoulder = Vec2(chest.x - shoulder_w, chest.y + 8.0 * scale)
        right_shoulder = Vec2(chest.x + shoulder_w, chest.y + 8.0 * scale)

        u_arm = a.upper_arm_length * scale
        l_arm = a.lower_arm_length * scale

        if left_hand_target is None:
            left_hand_target = left_shoulder + Vec2(-22.0 * scale, (u_arm + l_arm) * 0.75)
        if right_hand_target is None:
            right_hand_target = right_shoulder + Vec2(28.0 * scale, (u_arm + l_arm) * 0.70)

        left_elbow, left_hand = solve_two_bone_ik(left_shoulder, left_hand_target, u_arm, l_arm, bend_direction=1)
        right_elbow, right_hand = solve_two_bone_ik(right_shoulder, right_hand_target, u_arm, l_arm, bend_direction=-1)

        u_leg = a.upper_leg_length * scale
        l_leg = a.lower_leg_length * scale
        left_hip = Vec2(hip.x - hip_w, hip.y)
        right_hip = Vec2(hip.x + hip_w, hip.y)

        stride_x = math.sin(walk_phase) * 24.0 * scale
        lift_l = max(0.0, math.cos(walk_phase)) * 10.0 * scale
        lift_r = max(0.0, -math.cos(walk_phase)) * 10.0 * scale

        left_foot_target = left_hip + Vec2(-stride_x, (u_leg + l_leg) * 0.94 - lift_l)
        right_foot_target = right_hip + Vec2(stride_x, (u_leg + l_leg) * 0.94 - lift_r)

        left_knee, left_foot = solve_two_bone_ik(left_hip, left_foot_target, u_leg, l_leg, bend_direction=-1)
        right_knee, right_foot = solve_two_bone_ik(right_hip, right_foot_target, u_leg, l_leg, bend_direction=1)

        base_expr = a.expressions.get(expression_name, DEFAULT_EXPRESSIONS["neutral"])
        expr = ExpressionPreset(
            name=base_expr.name,
            eyebrow_tilt=base_expr.eyebrow_tilt,
            eyebrow_lift=base_expr.eyebrow_lift,
            eye_openness=max(0.05, base_expr.eye_openness * (1.0 - blink)),
            pupil_offset_x=base_expr.pupil_offset_x,
            pupil_offset_y=base_expr.pupil_offset_y,
            smile=base_expr.smile,
        )

        return CharacterPose(
            hip=hip,
            chest=chest,
            head_center=head_center,
            head_tilt=head_tilt,
            left_shoulder=left_shoulder,
            left_elbow=left_elbow,
            left_hand=left_hand,
            right_shoulder=right_shoulder,
            right_elbow=right_elbow,
            right_hand=right_hand,
            left_hip=left_hip,
            left_knee=left_knee,
            left_foot=left_foot,
            right_hip=right_hip,
            right_knee=right_knee,
            right_foot=right_foot,
            expression=expr,
            viseme=viseme,
        )
