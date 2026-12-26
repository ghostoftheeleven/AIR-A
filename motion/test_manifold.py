"""LP, held-out asymmetric data and complete synthetic bench pipeline."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import installed
from .authority import Demand, cost
from .body import Circle, Inertia
from .continuous import Windows
from .manifold import Manifold, full_test, ideal, model
from .reversal_path import Lap
from .wrench import Split


def scenario(seconds=12.0):
    return Lap(
        Demand(Circle(Inertia(0.8433504667, 1.045221389, 1.21234, 0.083465))), seconds
    )


class Common(unittest.TestCase):
    def test_intersection(self):
        spec = [Windows(scenario(), t, 0.31) for t in (19.8, 22.8, 25.8)]
        common = Windows.common(spec)
        path = common.optimum(0.20)
        costs = [m.verify(path.changes) for m in spec]
        np.testing.assert_allclose(
            common.verify(path.changes), np.max(costs, axis=0), atol=1.0e-10
        )
        self.assertTrue(all(m.optimum(0.20).lower < path.upper + 1.0e-8 for m in spec))
        self.assertTrue(all(x <= path.upper + 1.0e-8 and e < 1.0e-9 for x, e in costs))
        with self.assertRaises(ValueError):
            Windows.common([])
        with self.assertRaises(ValueError):
            Windows.common([spec[0], Windows(scenario(30.0))])
        with self.assertRaises(ValueError):
            Windows.common([spec[0], Windows(replace(scenario(), ramp=0.3))])

    def test_exact(self):
        m = Manifold(ideal()[0])
        lap = scenario()
        self.assertAlmostEqual(m.entire(lap), cost(lap.request, Split()), places=8)
        bad = Manifold(ideal(dual=0.5)[0])
        tri = Manifold(ideal()[0, :, :2])
        self.assertAlmostEqual(tri.entire(lap), bad.entire(lap), places=8)
        for k in (0.5, 0.67, 0.95, 1.0):
            p = Manifold(ideal(dual=k)[0]).entire(lap)
            self.assertLessEqual(m.entire(lap), p + 1.0e-9)
            self.assertLessEqual(p, bad.entire(lap) + 1.0e-9)

    def test_moments(self):
        rng = np.random.default_rng(59153)
        for n in (3, 4):
            states = ideal(dual=0.79)[0, :n]
            m = Manifold(states + rng.normal(0, 0.01, states.shape))
            for _ in range(10):
                w = m.matrix @ rng.uniform(size=3 * n)
                q = m.checked(w)
                np.testing.assert_allclose(w, m.matrix @ q.ravel(), atol=1.0e-9)
                self.assertAlmostEqual(m.cost(w), q.sum(axis=1).max(), places=8)
                for v in [rng.normal(size=6), -w]:
                    m.checked(v)

    def test_timing(self):
        lap = scenario()
        spec = model(lap, ideal(dual=0.8))
        route = spec.optimum(0.2)
        self.assertAlmostEqual(route.upper, 0.7205144, places=5)
        self.assertEqual(len(route.changes), 2)
        p0 = Windows(lap).optimum(0.2)
        self.assertLess(p0.upper, route.lower)

    def test_error(self):
        lap = scenario()
        states = ideal()[0]
        m = Manifold(states)
        self.assertTrue(full_test(m, lap, np.full((4, 2), 0.001))["sufficient"])
        self.assertFalse(full_test(m, lap, np.full((4, 2), 0.20))["sufficient"])
        self.assertFalse(
            full_test(Manifold(0.6 * states), lap, np.zeros((4, 2)))["sufficient"]
        )
        with self.assertRaises(ValueError):
            full_test(m, lap, np.full((4, 2), -0.1))
        rng = np.random.default_rng(974)
        for _ in range(4):
            perturb = rng.normal(size=(*states.shape[:2], 2, 3))
            perturb /= np.linalg.norm(perturb, axis=-1, keepdims=True)
            test = Manifold(states + 0.001 * perturb.reshape(states.shape))
            self.assertLess(test.entire(lap), 1.0)

    def test_invalid(self):
        for v in (
            np.zeros((4, 3, 6)),
            np.zeros((4, 4, 6)),
            np.array(2),
            np.full((4, 2, 6), np.nan),
        ):
            with self.assertRaises(ValueError):
                Manifold(v)
        with self.assertRaises(ValueError):
            ideal(single=-0.1)


class Data(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            installed.demo(folder)
            f = folder / "synthetic-fixed"
            g = folder / "synthetic-two-way"
            a = json.loads((f / "assembled-result.json").read_text())
            b = json.loads((g / "assembled-result.json").read_text())
            self.assertEqual(a["origin"], "synthetic")
            self.assertEqual(len(b["records"]), 24)
            self.assertTrue(a["lap"]["full_forward_guard"]["sufficient"])
            self.assertAlmostEqual(a["lap"]["forward_scale"], 0.849399, places=5)
            self.assertTrue(all(r["F_reject_sum"] for r in b["comparison"].values()))
            self.assertTrue(
                all(
                    abs(r["F_norm_ratio"] - 0.8) < 1.0e-8
                    for r in b["comparison"].values()
                )
            )
            self.assertAlmostEqual(b["lap"]["conditional_scale"], 0.816108, places=4)
            self.assertEqual(b["lap"]["switching"], "ideal_zero_thrust_only")
            with self.assertRaises(ValueError):
                installed.reduce(f, True)
            path = f / "pp-M-ahead.csv"
            path.write_bytes((f / "pp-P-ahead.csv").read_bytes())
            with self.assertRaises(ValueError):
                installed.reduce(f)


if __name__ == "__main__":
    unittest.main()
