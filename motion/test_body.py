"""Force, rotation, reachability and path tests independent of archived results."""

import unittest
from math import pi, sqrt

import numpy as np
from scipy.integrate import quad

from .audit_time import bounds
from .body import Circle, Inertia, damping, yaw_budget
from .force import Fixed, al, best_fixed, planar_floor, reversible_peak
from .timing import Segment, optimal, optimize_heading, unrestricted


class Dynamics(unittest.TestCase):
    def setUp(self):
        self.m = Inertia(0.843, 1.04, 1.212, 0.084)
        self.c = Circle(self.m)

    def test_energy_identity(self):
        gen = np.random.default_rng(42)
        for u, a in zip(gen.normal(size=(10, 3)), gen.normal(size=(10, 3))):
            w = self.m.required(u, a)
            h = 1.0e-4
            rate = (self.m.energy(u + h * a) - self.m.energy(u - h * a)) / (2 * h)
            self.assertAlmostEqual(rate, u @ w, places=9)
            self.assertGreaterEqual(u @ damping().loads(u), 0.0)
            np.testing.assert_allclose(damping().loads(-u), -damping().loads(u))
        np.testing.assert_allclose(
            self.m.required([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]), 0.0
        )
        self.assertAlmostEqual(
            self.m.required([1.0, 0.0, -2.0], [0.0, 0.0, 0.0])[1], -2 * self.m.mx
        )
        self.assertAlmostEqual(
            yaw_budget()["neutral_kg"], yaw_budget()["dry_kg"] + yaw_budget()["gas_kg"]
        )

    def test_path(self):
        for angle in (-360.0, -90.0, 90.0, 180.0, 360.0):
            f = self.c.motion(12.0, angle, 0.25, 1201)
            self.assertAlmostEqual(f["theta"][-1], np.radians(angle))
            self.assertAlmostEqual(f["omega"][0], 0.0)
            self.assertAlmostEqual(f["omega"][-1], 0.0)
            np.testing.assert_allclose(f["force"][[0, -1]], 0.0, atol=1.0e-10)
            other = self.c.motion(24.0, angle, 0.25, 1201)
            np.testing.assert_allclose(other["force"] * 4, f["force"], atol=1.0e-12)
            np.testing.assert_allclose(
                self.c.forces(f["omega"], f["alpha"]), f["force"]
            )
        c = Circle(self.m, yaw_model=0.0)
        w = c.steady()
        self.assertAlmostEqual(w[1], -self.m.mx * c.radius * (2 * pi / 12) ** 2)
        self.assertAlmostEqual(w[2], 0.0)

    def test_allocator(self):
        gen = np.random.default_rng(5)
        tasks = gen.normal(size=(13, 3))
        for side in (0, 1):
            for f in (0.0, 0.51, 1.0):
                layout = Fixed(side, f)
                u = layout.commands(tasks)
                np.testing.assert_allclose(u @ layout.matrix, tasks, atol=1.0e-11)
                np.testing.assert_allclose(
                    (tasks @ layout.facets.T).max(axis=1), u.max(axis=1)
                )
                al0 = al.Allocator(al.Ports(f, f), 0.0, (side,) * 4)
                p = reversible_peak(al0, tasks)
                np.testing.assert_allclose(p, layout.peak(tasks), rtol=1.0e-8)
                for k in (0, 6):
                    self.assertAlmostEqual(al0.generic(tasks[k])[0], p[k])
        a = al.Allocator(reverse=0.6)
        np.testing.assert_allclose(
            reversible_peak(a, tasks), [a.solve(w).peak for w in tasks]
        )
        best, rating = best_fixed(tasks)
        self.assertAlmostEqual(best.peak(tasks).max(), rating)
        for side in (0, 1):
            for f in np.linspace(0, 1, 101):
                self.assertGreaterEqual(
                    Fixed(side, f).peak(tasks).max() + 1.0e-7, rating
                )

    def test_free_steering(self):
        arm = al.g.ARM * 0.001
        self.assertAlmostEqual(planar_floor([0, 0, 1.0]), 1 / (4 * arm), places=7)
        self.assertAlmostEqual(planar_floor([1.0, 1.0, 0]), sqrt(2) / 4, places=7)
        self.assertEqual(planar_floor([0.0, 0.0, 0.0]), 0.0)

    def test_integrals(self):
        for b in (-2.0, -1.0e-10, 0.0, 0.5, 1.99):
            s = Segment(0.0, 1.0, 2.0, b)
            u = 0.1
            v = 0.8
            distance, t = s.integrals(u, v)
            self.assertAlmostEqual(
                distance, quad(lambda y, b=b: 0.5 / (2.0 - b * y), u, v)[0], places=9
            )
            self.assertAlmostEqual(
                t,
                quad(lambda x, b=b: 1.0 / (2.0 - b * x * x), sqrt(u), sqrt(v))[0],
                places=9,
            )

    def test_time(self):
        for angle in (30.0, 90.0, 180.0, 360.0):
            fixed = optimize_heading(self.c, angle)
            smooth = self.c.motion(10.0, angle)
            power = fixed.peak(smooth["force"]).max()
            lower = optimal(self.c, fixed, angle, power)
            free = unrestricted(self.c, angle, power)
            self.assertLessEqual(lower.seconds, 10.0)
            self.assertLess(free.seconds, lower.seconds)
            self.assertAlmostEqual(
                sum([lower.accelerate_rad, lower.coast_rad, lower.brake_rad]),
                np.radians(angle),
                places=8,
            )
            self.assertAlmostEqual(
                optimal(self.c, fixed, -angle, power).seconds, lower.seconds
            )
            self.assertAlmostEqual(
                optimal(self.c, fixed, angle, power * 4).seconds * 2, lower.seconds
            )
            audit = bounds(self.c, angle, fixed, power, steps=100)
            self.assertGreaterEqual(audit["excess"], -1.0e-8)
            self.assertLess(audit["excess"], 0.016)
        # With zero drag a 90° turn joins the accelerating and braking
        # half-branches at terminal speed. Larger turns contain a plateau.
        free = unrestricted(Circle(self.m, cd=0.0), 180.0)
        self.assertAlmostEqual(free.coast_rad, pi / 2, places=7)
        self.assertAlmostEqual(free.accelerate_rad, pi / 4, places=7)
        self.assertAlmostEqual(free.accelerate_s, free.brake_s)


if __name__ == "__main__":
    unittest.main()
