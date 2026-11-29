"""Unit tests for core math, motion curves, procedural physics, and FK/IK solvers."""

import math
import unittest

from narraforge.core.curves import Easing, Keyframe, Track, cubic_bezier
from narraforge.core.ik import Bone, Skeleton, solve_fabrik_ik, solve_two_bone_ik
from narraforge.core.math3d import Color, DeterministicRNG, Mat4, Vec2, Vec3
from narraforge.core.physics import CameraShake, ParticleSystem, SpringDamper


class TestCoreMathCurvesIK(unittest.TestCase):
    def test_vec_and_mat4(self) -> None:
        v = Vec3(3.0, 4.0, 0.0)
        self.assertAlmostEqual(v.length(), 5.0, places=6)
        n = v.normalized()
        self.assertAlmostEqual(n.length(), 1.0, places=6)

        m = Mat4.translation(2.0, -3.0, 5.0)
        import numpy as np
        out = m.transform_points(np.array([[1.0, 2.0, 3.0]]))
        self.assertAlmostEqual(out[0, 0], 3.0)
        self.assertAlmostEqual(out[0, 1], -1.0)
        self.assertAlmostEqual(out[0, 2], 8.0)

    def test_color_hex_and_lerp(self) -> None:
        c1 = Color.from_hex("#000000")
        c2 = Color.from_hex("#FFFFFF")
        mid = c1.lerp(c2, 0.5)
        self.assertEqual(mid.to_rgba_u8(), (128, 128, 128, 255))

    def test_track_easing_and_bezier(self) -> None:
        tr = Track([
            Keyframe(0.0, 0.0, Easing.LINEAR),
            Keyframe(2.0, 100.0, Easing.EASE_IN_OUT),
        ])
        self.assertAlmostEqual(tr.evaluate(0.0), 0.0)
        self.assertAlmostEqual(tr.evaluate(1.0), 50.0)
        self.assertAlmostEqual(tr.evaluate(2.0), 100.0)
        self.assertAlmostEqual(cubic_bezier(0.5, 0.42, 0.0, 0.58, 1.0), 0.5, places=3)

    def test_deterministic_rng_and_physics(self) -> None:
        rng1 = DeterministicRNG(42).generator_for_frame(5, "test").random()
        rng2 = DeterministicRNG(42).generator_for_frame(5, "test").random()
        self.assertEqual(rng1, rng2)

        sd = SpringDamper(stiffness=100.0, damping=18.0)
        x, _ = sd.simulate(lambda t: 10.0, t=2.0)
        self.assertAlmostEqual(x, 10.0, delta=0.2)

        ps = ParticleSystem(count=12, seed=99)
        self.assertEqual(ps.evaluate(1.5, 640, 360), ps.evaluate(1.5, 640, 360))

        cs = CameraShake(amplitude_px=5.0, seed=11)
        self.assertEqual(cs.evaluate(0.75), cs.evaluate(0.75))

    def test_fk_and_two_bone_ik(self) -> None:
        skel = Skeleton(Vec2(0.0, 0.0))
        skel.add_bone(Bone("upper", 50.0, 0.0))
        skel.add_bone(Bone("lower", 40.0, math.pi * 0.5, parent="upper"))
        fk = skel.evaluate_fk()
        self.assertAlmostEqual(fk["lower"][1].x, 50.0, places=5)
        self.assertAlmostEqual(fk["lower"][1].y, 40.0, places=5)

        root = Vec2(0.0, 0.0)
        target = Vec2(60.0, 35.0)
        joint, end = solve_two_bone_ik(root, target, 50.0, 45.0, bend_direction=1)
        self.assertAlmostEqual(root.distance_to(joint), 50.0, places=4)
        self.assertAlmostEqual(joint.distance_to(end), 45.0, places=4)
        self.assertAlmostEqual(end.distance_to(target), 0.0, places=3)

    def test_fabrik_multi_bone_ik(self) -> None:
        joints = [Vec2(0.0, 0.0), Vec2(30.0, 0.0), Vec2(60.0, 0.0), Vec2(90.0, 0.0)]
        target = Vec2(55.0, 45.0)
        solved = solve_fabrik_ik(joints, target, tolerance=1e-3, max_iterations=30)
        self.assertAlmostEqual(solved[0].distance_to(joints[0]), 0.0, places=5)
        self.assertAlmostEqual(solved[-1].distance_to(target), 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
