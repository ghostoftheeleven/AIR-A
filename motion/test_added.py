"""Independent geometry and added-inertia checks. Needs g++, NumPy, SciPy."""

import unittest
from math import factorial, pi

import numpy as np

from . import added as a
from . import apertures as ap
from . import sheets


class Potential(unittest.TestCase):
    def test_exact(self):
        for r in (0.3, 1.0, 2.0):
            expected = 4 * pi * r**3 * a.RHO / 6
            np.testing.assert_allclose(
                a.analytic((r,) * 3), [expected] * 3 + [0.0] * 3, rtol=1.0e-10
            )
        values = a.analytic((0.4, 0.4, 0.7))
        self.assertAlmostEqual(values[0], values[1])
        self.assertEqual(values[5], 0.0)
        self.assertGreater(values[1], values[2])
        self.assertAlmostEqual(values[3], values[4])
        exact = a.analytic((0.7, 0.5, 0.3))
        m = a.solve(a.ellipsoid((0.7, 0.5, 0.3), 16))
        np.testing.assert_allclose(m.mass, exact, rtol=0.009)
        self.assertLess(m.error, 2.0e-11)

    def test_closed(self):
        nominal = a.mesh(1)
        full = a.full(nominal)
        direct = a.direct(full)
        fast = a.solve(nominal)
        np.testing.assert_allclose(direct, np.diag(fast.mass), atol=2.0e-10)
        self.assertLess(np.max(abs(direct - direct.T)), 1.0e-11)
        for key in ("flat", "graded", "regular"):
            v = a.mesh(5, method=key)
            vol, area = a.validate(v)
            self.assertAlmostEqual(vol, fast.volume)
            self.assertAlmostEqual(area, fast.area)
        with self.assertRaises(ValueError):
            a.validate(nominal[1:])
        with self.assertRaises(ValueError):
            a.validate(nominal[:, ::-1])
        scaled = a.solve(1.7 * nominal)
        np.testing.assert_allclose(
            scaled.mass, fast.mass * np.array([1.7**3] * 3 + [1.7**5] * 3), rtol=1.0e-9
        )
        np.testing.assert_allclose(
            a.solve(nominal, which=(5, 0)).mass, fast.mass[[5, 0]], atol=1.0e-11
        )

    def test_self(self):
        # On the flat triangle, the principal-value solid angle is zero.
        tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        for shift in (0.0, 0.675):
            vertices = tri * 0.001 + shift
            x = vertices.mean(axis=1)[0]
            scalar, omega = a.panel_kernel(x, vertices)
            self.assertGreater(scalar[0], 0.0)
            self.assertAlmostEqual(omega[0], 0.0)


class Galerkin(unittest.TestCase):
    def test_rules(self):
        for order in (1, 2, 5, 6, 10):
            nodes, w = sheets.rule(order)
            self.assertTrue(np.all(nodes > 0))
            np.testing.assert_allclose(nodes.sum(axis=1), 1.0)
            for i in range(order + 1):
                for j in range(order - i + 1):
                    expected = 2 * factorial(i) * factorial(j) / factorial(i + j + 2)
                    value = w @ (nodes[:, 1] ** i * nodes[:, 2] ** j)
                    self.assertAlmostEqual(expected, value, places=11)

    def test_sheet(self):
        coarse = sheets.mass(sheets.disk(5), planes=4)
        fine = sheets.mass(sheets.disk(12), planes=4)
        ref = a.RHO * 8 / 3
        self.assertTrue(coarse.inertia[2] < fine.inertia[2] < ref)
        self.assertAlmostEqual(fine.inertia[2] / ref, 1.0, delta=0.034)
        self.assertAlmostEqual(fine.inertia[3] / (16 / 45 * a.RHO), 1.0, delta=0.06)
        np.testing.assert_allclose(fine.inertia[[0, 1, 5]], 0.0, atol=1.0e-13)
        self.assertAlmostEqual(fine.boundary, 2 * pi, delta=0.003)
        self.assertLess(fine.residual, 1.0e-9)

    def test_load(self):
        tri = a.mesh(3)
        closed = sheets.mass(tri)
        self.assertEqual(closed.boundary, 0.0)
        ref = a.solve(tri).mass[:3] + a.RHO * a.validate(tri)[0]
        np.testing.assert_allclose(closed.inertia[:3], ref, rtol=0.04)
        # The independent constant and continuous approximations must
        # converge towards one another when all grid spacings are halved.
        refined = a.mesh(6)
        better = sheets.mass(refined, which=(0, 1, 2))
        target = a.solve(refined, which=(0, 1, 2)).mass + a.RHO * a.validate(refined)[0]
        self.assertLess(
            np.linalg.norm(better.inertia - target),
            np.linalg.norm(closed.inertia[:3] - ref),
        )
        np.testing.assert_allclose(better.inertia, target, rtol=0.02)
        enlarged = sheets.mass(tri * 1.25)
        np.testing.assert_allclose(
            enlarged.inertia,
            closed.inertia * np.array([1.25**3] * 3 + [1.25**5] * 3),
            rtol=1.0e-8,
        )
        opened = sheets.mass(sheets.with_cell(2, 5))
        self.assertGreater(opened.boundary, 0.0)
        self.assertLess(opened.inertia[0], closed.inertia[0])
        self.assertLess(opened.inertia[1], closed.inertia[1])

    def test_apertures(self):
        for travel in (0.0, 10.0):
            solid_volume, solid_area = a.validate(a.octant(travel=0.001 * travel))
            vol, area = a.validate(ap.discretize("solid", travel, n=8, gas_n=0))
            self.assertAlmostEqual(vol, solid_volume)
            self.assertAlmostEqual(area, solid_area)
            clear = 8 * a.geometry(ap.build("clear", travel))[2].sum()
            idle = 8 * a.geometry(ap.build("idle", travel))[2].sum()
            mouth = 8 * a.geometry(ap.build("mouth", travel))[2].sum()
            h = 0.0648 + 2.0e-3 * travel
            self.assertAlmostEqual(idle - clear, 8 * 0.212 * h)
            self.assertAlmostEqual(solid_area - mouth, 8 * 0.1832 * h)
        tri = a.octant()[0]
        for ratio in (0.04, 0.16, 0.36):
            new = ap.rim(tri, ratio)
            self.assertAlmostEqual(
                a.geometry(new)[2].sum() / a.geometry(tri[None])[2][0], 1.0 - ratio
            )


if __name__ == "__main__":
    unittest.main()
