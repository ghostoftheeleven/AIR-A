"""Independent limits of relative exchange, passive losses and strip moments."""

import unittest
from math import pi

import numpy as np

from . import added, apertures, sheets
from . import exchange as ex
from . import permeability as per
from . import strips as st


class Field(unittest.TestCase):
    def test_sphere(self):
        target = np.array(
            [[0, 0, 0], [0.5, 0.4, 0.1], [2, 0, 0], [1.3, 1.3, 0.4], [-1.4, -1.7, -1.5]]
        )
        errors = []
        for n in (4, 8):
            sol = sheets.mass(added.ellipsoid([1.0] * 3, n))
            u = ex.field(sol.nodes, sol.faces, sol.phi, target)
            # Known interior velocity equals the body translation. Outside,
            # gradient of a dipole potential -x/(2r^3) in each direction.
            np.testing.assert_allclose(
                u[:2, :3], np.tile(np.eye(3), (2, 1, 1)), atol=0.002
            )
            x = target[2:]
            r = np.linalg.norm(x, axis=1)[:, None, None]
            correct = (3 * x[:, :, None] * x[:, None, :] / r**2 - np.eye(3)) / (
                2 * r**3
            )
            errors.append(np.max(abs(u[2:, :3] - correct)))
        self.assertLess(errors[-1], 0.0032)
        self.assertLess(errors[1] / errors[0], 0.35)
        self.assertLess(abs(u[:, 3:]).max(), 0.0025)
        v = ex.relative(sol.nodes, sol.faces, sol.phi, target)
        np.testing.assert_allclose(v[:2, :3], 0.0, atol=0.0002)
        np.testing.assert_allclose(
            v[:, 3:], -np.cross(np.eye(3)[None], target[:, None]), atol=0.0025
        )

    def test_area(self):
        for case, n in apertures.study("port") + apertures.study("relief"):
            if n != 10:
                continue
            pts, normal, area, parts = ex.probes(case, 3)
            self.assertEqual(len(parts), len(pts))
            if len(pts):
                np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.0)
                self.assertGreater(min(area), 0.0)
            full = added.geometry(added.octant(travel=case.extra * 0.001))[2].sum()
            self.assertAlmostEqual(
                area.sum(), full - added.geometry(case.raw())[2].sum()
            )
        with self.assertRaises(ValueError):
            ex.probes(apertures.Scenario("test"), 0)

    def test_power(self):
        r = {"surface": "upper", "open_m2": 0.01, "average_abs_ms": 2.0}
        for data in ([r, r], [dict(r, open_m2=-0.2)], [dict(r, surface="all")]):
            with self.assertRaises(ValueError):
                per.power(data)
        self.assertAlmostEqual(per.power([r, dict(r, surface="all")]), 0.04 * per.s.RHO)

    def test_periodic(self):
        t, g = per.periodic(0)
        np.testing.assert_allclose(g, np.sin(t))
        for lam in (0.03, 0.3, 1.0, 10.0):
            t, g = per.periodic(lam, 8192)
            step = t[1] - t[0]
            slope = (np.r_[g[1:], -g[0]] - np.r_[-g[-1], g[:-1]]) / (2 * step)
            np.testing.assert_allclose(slope, np.cos(t) - lam * g * abs(g), atol=2.0e-6)
        a = per.apparent(0.7, 1.2, 0.0, 0.03, 4.0)
        self.assertAlmostEqual(a["effective_kg"], 0.7)
        self.assertAlmostEqual(a["peak_mN"], 1000 * 0.7 * 0.03 * (pi / 2) ** 2)
        self.assertEqual(a["loss_J"], 0.0)
        x, y = [per.apparent(0.7, 1.2, 1.0, 0.04, t) for t in (1.0, 2.0)]
        self.assertGreater(x["effective_kg"], 0.7)
        self.assertAlmostEqual(x["effective_kg"], y["effective_kg"])
        self.assertAlmostEqual(x["loss_J"], 4 * y["loss_J"])
        self.assertAlmostEqual(x["peak_mN"], 4 * y["peak_mN"])
        with self.assertRaises(ValueError):
            per.apparent(0.7, 0.5, 1.0, 0.04, 3.0)


class Strips(unittest.TestCase):
    def test_rect(self):
        self.assertAlmostEqual(st.rect(7)[0], 0.421731, places=6)
        z, w = st.gauss(120)
        for width in (7.0, 10.0, 20.0, 44.9, 100.0):
            m, v = st.rect(width)
            self.assertGreater(m, 0.0)
            self.assertLess(m, 1.0)
            self.assertAlmostEqual(st.flux_profile(z, width) @ w * 0.5, v, places=8)
            self.assertAlmostEqual(
                m * st.H**2, st.rect(st.H, width)[0] * width**2, places=5
            )
        self.assertAlmostEqual(max(st.flux_profile(np.array([-1.0, 1.0]), 20)), 0.0)

    def test_layout(self):
        for n in (1, 3, 5, 7, 9):
            b = st.strip_count(n, 0.0)
            want = np.sort(np.cos(np.arange(1, n) * pi / n)) * st.W / 2
            np.testing.assert_allclose(b.cuts, want, atol=1.0e-10)
            if n == 1:
                continue
            for side in (0.0, 0.5, 1.0):
                b = st.strip_count(n, design_side=side)
                np.testing.assert_allclose(
                    b.signs @ b.moments(n - 2, side), 0.0, atol=2.0e-10
                )
        for n in (2, 4, 8, 16):
            b = st.layout("Q" + str(n))
            for side in (0.0, 0.5, 1.0):
                np.testing.assert_allclose(
                    b.signs @ b.moments(int(np.log2(n)) - 1, side), 0.0, atol=1.0e-10
                )

    def test_mismatch(self):
        b = st.layout("Q4")
        np.testing.assert_allclose(b.widths, 44.9)
        self.assertLess(b.metrics(quadratic=-0.5)["signed_fraction"], -0.18)
        for shape in ("Q5", "Q8"):
            q = st.layout(shape)
            self.assertAlmostEqual(q.metrics(quadratic=-0.5)["signed_fraction"], 0.0)
        moved = b.shifted([0.2, 0, 0])
        self.assertAlmostEqual(moved.metrics()["signed_fraction"], 0.4 / b.widths.sum())
        with self.assertRaises(ValueError):
            b.metrics(gradient=1.2)
        with self.assertRaises(ValueError):
            b.shifted([1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
