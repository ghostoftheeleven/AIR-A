"""Independent LP and sampled-trajectory checks of six-axis capacity."""

import unittest
from dataclasses import replace
from math import cos, pi, radians, sin

import numpy as np
from scipy.optimize import linprog

from .authority import (
    Demand,
    available_z,
    best_level,
    best_tilt,
    cost,
    duration_for,
    facets,
    fastest,
    peak_wrench,
    profile_max,
    reduced,
)
from .body import Circle, Inertia
from .force import Fixed, ends
from .timing import optimal
from .wrench import (
    CONTROL,
    PLANE,
    SIGNS,
    Cant,
    Capacity,
    ReversibleSplit,
    Separate,
    Split,
    separate_forward,
)


def point_mass_case():
    # The fixtures do not depend on regeneration of the surface mesher.
    return Circle(Inertia(0.84335, 1.04522, 1.21234, 0.08346))


class SixAxis(unittest.TestCase):
    def test_lp(self):
        rng = np.random.default_rng(2381)
        for layout in (Split(), Split(11.0, 0.23), Split(37.0, 0.6, 1)):
            w = rng.normal(size=(4, 5, 6)) * [0.12, 0.15, 0.021, 0.009, 0.012, 0.016]
            q, p = layout.flat(w)
            np.testing.assert_allclose(
                q.reshape(4, 5, -1) @ layout.matrix.T, w, atol=1.0e-11
            )
            self.assertGreaterEqual(q.min(), 0.0)
            np.testing.assert_allclose(p, peak_wrench(layout, w), atol=1.0e-11)
            np.testing.assert_allclose(q.max(axis=(-2, -1)) * 2, p, atol=1.0e-11)
            for row, ref in zip(w.reshape(-1, 6), p.flat, strict=True):
                self.assertAlmostEqual(layout.lp(row), ref, places=8)

    def test_six(self):
        w = np.array([0.12, -0.17, 0.03, 0.004, -0.01, 0.08])
        layout = Split(24.0, 0.5)
        res = layout.solve(w)
        np.testing.assert_allclose(res.error(w), 0.0, atol=1.0e-11)
        np.testing.assert_allclose(res.loads, res.branch.sum(axis=0))
        r = ends()[0][0]
        force = moment = np.zeros(3)
        for sign, loads in zip(SIGNS, res.branch.T, strict=True):
            a = radians(layout.tilt)
            d = np.r_[
                cos(a) * sum(loads) * sign * layout.axis[:2],
                sin(a) * (loads[0] - loads[1]),
            ]
            force = force + d
            moment = moment + np.cross(np.r_[sign * r, 0.0], d)
        np.testing.assert_allclose(np.r_[force, moment], w, atol=1.0e-12)

    def test_z_authority(self):
        force = np.array([0.0, 0.0, 0.03, 0.0, 0.0, 0.0])
        for tilt in (9.0, 20.0, 34.0):
            model = Split(tilt)
            expected = 0.03 / (2 * sin(radians(tilt)))
            res = model.solve(force)
            self.assertAlmostEqual(res.peak, expected)
            np.testing.assert_allclose(res.branch[0], expected * 0.5, atol=2.0e-13)
            np.testing.assert_allclose(res.branch[1], 0.0, atol=2.0e-13)
            self.assertAlmostEqual(available_z(model, np.zeros(6), expected), 0.03)
        upright = Separate().solve(force)
        self.assertAlmostEqual(upright.peak, 0.0)
        self.assertAlmostEqual(upright.vertical, 0.03)
        np.testing.assert_allclose(separate_forward(force).achieved, force)
        self.assertTrue(np.isnan(available_z(Split(), [0.5, 0, 0, 0, 0, 0], 0.01)))

    def test_cant(self):
        model = Cant()
        res = model.solve([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            res.achieved[CONTROL], [0.1, 0.0, 0.0, 0.0], atol=3.0e-11
        )
        self.assertGreater(np.linalg.norm(res.achieved[3:5]), 0.04)
        self.assertTrue(any(model.det < 0.0))
        fixed = Cant(fraction=0.4)
        self.assertTrue(all(fixed.det > 0.0))

    def test_capacity(self):
        rng = np.random.default_rng(8291)
        for d, n in ((2, 5), (3, 5), (6, 8)):
            a = rng.uniform(-1.0, 1.0, (d, n))
            cap = Capacity(a)
            for _ in range(6):
                w = a @ rng.random(n)
                value = cap.min_peak(w)[0]
                self.assertAlmostEqual(value, cap.lp(w)[0], places=8)
                self.assertLessEqual(value, 1.0 + 1.0e-10)
        cap = Capacity(np.eye(2))
        self.assertTrue(np.isinf(cap.min_peak([1.0, -1.0])[0]))

    def test_reversible(self):
        rng = np.random.default_rng(167)
        for f in (0.0, 0.36, 1.0):
            rev = ReversibleSplit(20.0, f)
            for w in ([0.0, 0.0, 0.03, 0.0, 0.0, 0.0], rng.normal(size=6) * 0.02):
                grid = rev.costs(w)[0]
                expected = np.array([m.lp(w)[0] for m in rev.maps])
                np.testing.assert_allclose(grid, expected, atol=1.0e-7)
                result = rev.solve(w)
                self.assertAlmostEqual(result.peak, expected.min(), places=7)
                self.assertLessEqual(result.peak, Split(20.0, f).solve(w).peak + 1.0e-8)
                np.testing.assert_allclose(result.achieved, w, atol=1.0e-9)

    def test_inertial_torque(self):
        d = Demand(point_mass_case())
        for u, a in ((0.52, 0.07), (-0.32, 0.6), (0.0, 0.0)):
            loads = d.loads(u, a)
            torque = np.cross(
                [0.0, 0.0, -d.height],
                d.mass * d.circle.radius * np.array([a, -u * u, 0.0]),
            )
            np.testing.assert_allclose(loads[3:5], torque[:2], atol=1.0e-13)
            np.testing.assert_allclose(
                loads[PLANE], d.circle.forces(u, a), atol=1.0e-13
            )

    def test_bad(self):
        for f in [
            lambda: Split(0),
            lambda: Cant(reverse=0),
            lambda: ReversibleSplit(reverse=2),
            lambda: Split().solve(np.zeros(5)),
            lambda: Capacity(np.ones((2, 4))),
            lambda: available_z(Split(), np.ones(6), 0.1),
            lambda: Demand(point_mass_case(), height=-0.1),
        ]:
            with self.assertRaises(ValueError):
                f()


class Trajectory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Demand(point_mass_case())
        cls.plan = Split()

    def test_profile(self):
        x = np.linspace(0.0, 1.0, 50001)
        for a, b in ((0, 2), (3.5, 0.0), (1, 1), (0.1, 0.23), (20.0, 0.091)):
            sample = a * (x * x * (3.0 - 2 * x)) ** 2 + 6 * b * x * (1.0 - x)
            val = profile_max(a, b)
            self.assertGreaterEqual(val + 2.0e-14, max(sample))
            self.assertAlmostEqual(val, max(sample), places=7)

    def test_reduced(self):
        d = replace(self.d, height=0.0)
        for f in (0.0, 0.36, 1.0):
            for ramp in (0.0, 0.25):
                a, b, c = reduced(d, fraction=f, ramp=ramp)
                t, p = best_level(a, b, c)
                self.assertAlmostEqual(cost(d, Split(t, f), ramp=ramp), p, places=9)
                for tilt in [t * 0.99, t * 1.01, 4.0, 30.0]:
                    self.assertGreaterEqual(
                        cost(d, Split(tilt, f), ramp=ramp) + 1e-11, p
                    )
        self.assertEqual(best_level(0.0, 0.0, 1.0), (90.0, 1.0))
        self.assertEqual(best_level(2.0, 1.0, 0.0), (0.0, 2.0))

    def test_roll_in(self):
        for arc, r in ((360.0, 0.0), (360.0, 0.25), (-90.0, 0.4), (45.0, 0.12)):
            grid = self.d.grid(18.0, arc, r, samples=10001, steady=not r)
            est = cost(self.d, self.plan, 18.0, arc, r)
            fit = self.plan.flat(grid)[1].max()
            self.assertLessEqual(fit, est + 1.0e-10)
            self.assertAlmostEqual(est, fit, places=6)
            self.assertAlmostEqual(
                duration_for(self.d, self.plan, est, arc, r), 18.0, places=8
            )

    def test_tilt(self):
        q, p = best_tilt(self.d)
        for t in np.arange(2.0, 40.0, 2.0):
            self.assertGreaterEqual(cost(self.d, Split(t)) + 1e-10, p)
        self.assertAlmostEqual(cost(self.d, Split(q)), p, places=9)

    def test_time_baseline(self):
        d = replace(self.d, height=0.0, hold=0.0)
        for curve in (360.0, -270.0, 35.0):
            result = fastest(d, self.plan, 0.15, curve)
            reference = optimal(
                d.circle, Fixed(), curve, 0.15 * cos(radians(self.plan.tilt))
            )
            self.assertAlmostEqual(result.seconds, reference.seconds, places=8)
        self.assertTrue(np.isinf(duration_for(self.d, self.plan, 0.04)))
        with self.assertRaises(ValueError):
            fastest(self.d, self.plan, 0.04)

    def test_time_lp(self):
        # Piecewise-linear speed-squared feasibility on a uniform arc mesh.
        # Impose both endpoints of every interval. Maximizing sum(y) recovers
        # the pointwise fastest reachable profile on this convex path.
        from scipy.sparse import eye, kron

        d = self.d
        goal = fastest(d, self.plan, 0.18)
        f = facets(self.plan)
        v = 0.18 - d.hold * abs(f[:, 2])
        a, b = ((f @ d.basis()) / v[:, None]).T
        n = 500
        delta = 2 * pi / n
        A = kron(
            eye(n, n + 1, 0), np.r_[b - a / (2 * delta), -a / (2 * delta)][:, None]
        ) + kron(eye(n, n + 1, 1), np.r_[a / (2 * delta), b + a / (2 * delta)][:, None])
        result = linprog(
            -np.ones(n + 1),
            A_ub=A,
            b_ub=np.ones(A.shape[0]),
            bounds=[(0, 0)] + [(0, None)] * (n - 1) + [(0, 0)],
            method="highs",
        )
        self.assertTrue(result.success)
        s = np.sqrt(np.maximum(result.x, 0.0))
        t = np.sum(2 * delta / (s[1:] + s[:-1]))
        self.assertGreater(t, goal.seconds - 1.0e-8)
        self.assertLess(t / goal.seconds, 1.006)


if __name__ == "__main__":
    unittest.main()
