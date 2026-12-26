"""Independent tests of the polarity schedule and its continuous certificate."""

import unittest
from dataclasses import replace
from itertools import product

import numpy as np

from .authority import Demand, cost
from .body import Circle, Inertia
from .continuous import Windows, complement, critical, wave
from .reversal_path import Lap, Path
from .wrench import Split


def scenario():
    return Demand(Circle(Inertia(0.8433504667, 1.04522, 1.21234, 0.083465)))


class Profiles(unittest.TestCase):
    def test_turn(self):
        u = np.array(
            list(product((-1.0, 0.0, 1.0), repeat=2))
            + [(1.0, 1e-5), (1e-6, -1.0), (10.0, -300.0), (-32.0, 8.0)]
        )
        a, b = u.T
        x = critical(a, b)
        t = np.linspace(0.0, 1.0, 20001)[:, None]
        samples = wave(t, a, b, 0.0)
        at = wave(x, a, b, 0.0)
        for i in np.flatnonzero(b):
            sign = np.sign(b[i])
            self.assertGreaterEqual(
                at[i] * sign + 1.0e-12, np.max(samples[:, i] * sign)
            )

    def test_intervals(self):
        self.assertEqual(
            complement([(3.0, 5.0), (4.0, 6.0), (0.0, 2.0), (2.0, 2.5)], 7.0),
            [(2.5, 3.0), (6.0, 7.0)],
        )
        self.assertEqual(complement([(0.0, 0.5), (0.5, 1.0)], 1.0), [])

    def test_extrema(self):
        rng = np.random.default_rng(5796)
        for sign in (-1, 1):
            lap = Lap(scenario(), arc=sign * 220.0, n=40)
            test = rng.normal(size=(50, 6))
            points, crit = lap.sup(test)
            w = lap.request.grid(12.0, lap.arc, lap.ramp, 4001)
            values = (w @ test.T).max(axis=1)
            np.testing.assert_allclose(points, values[::100], atol=1.0e-12)
            for i in range(40):
                dense = values[i * 100 : i * 100 + 101].max(axis=0)
                self.assertTrue(np.all(crit[i] + 1.0e-13 >= dense))
                self.assertLess(np.max(crit[i] - dense), 3.0e-6)

    def test_invalid(self):
        for opts in ({"n": 1}, {"arc": 0.0}, {"ramp": 0.75}, {"seconds": -3}):
            with self.assertRaises(ValueError):
                Lap(scenario(), **opts)
        with self.assertRaises(ValueError):
            Path(Lap(scenario(), n=41))


class DeadTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = scenario()
        cls.lap = Lap(cls.request, n=240)
        cls.windows = Windows(cls.lap)
        cls.path = Path(cls.lap)

    def test_instant(self):
        s = self.path
        values = self.request.grid(samples=241)
        reference = s.layout.costs(values.reshape(-1, 6)).reshape(-1, 3, 16).max(axis=1)
        np.testing.assert_allclose(s.at_nodes, reference, atol=2.0e-9)
        self.assertAlmostEqual(s.stay[:, 0].max(), cost(self.request, Split()))
        self.assertLessEqual(s.instantaneous_lower, s.instantaneous_upper + 1.0e-10)

    def test_peak(self):
        old = 0.0
        for seconds in (0.05, 0.2, 0.5, 1.0, 2.0):
            result = self.windows.optimum(seconds)
            grid = self.path.optimize(seconds)
            self.assertGreaterEqual(
                result.upper + 1.0e-10, self.path.instantaneous_lower
            )
            self.assertLessEqual(result.lower, grid.peak + 1.0e-10)
            self.assertLess(result.upper - result.lower, 2.0e-7)
            self.assertGreaterEqual(result.upper + 2.0e-7, old)
            self.assertLess(result.mismatch, 1.0e-9)
            self.assertIsNone(
                self.windows.find(self.windows.intervals(result.lower), seconds)
            )
            self.assertIsNotNone(
                self.windows.find(self.windows.intervals(result.upper), seconds)
            )
            old = result.upper
        self.assertEqual(result.changes, ())

    def test_deactivation(self):
        d = 0.2
        route = self.windows.optimum(d)
        self.assertEqual(len(route.changes), 2)
        self.assertAlmostEqual(route.upper, 0.5975969, places=4)
        for event in route.changes:
            self.assertAlmostEqual(event.end_s - event.start_s, d)
            self.assertEqual(event.before ^ event.after, 1 << (3 - event.off))
            i = next(
                j
                for j, (a, b, c, _) in enumerate(self.windows.edges)
                if {a, b} == {event.before, event.after}
            )
            cap = self.windows.edges[i][-1]
            for t in np.linspace(event.start_s, event.end_s, 11):
                tau = t / self.lap.seconds
                r = self.lap.ramp
                x = min(1.0, min(tau, 1.0 - tau) / r)
                wmax = np.deg2rad(self.lap.arc) / self.lap.seconds / (1 - r)
                spin = wmax * x * x * (3.0 - 2.0 * x)
                acc = (
                    wmax
                    * 6
                    * x
                    * (1.0 - x)
                    * np.sign(0.5 - tau)
                    / (self.lap.seconds * r)
                )
                for z in (-0.03, 0.0, 0.03):
                    loads = self.request.loads(spin, acc, z)
                    # Three active sectors give a square invertible map.
                    q = np.linalg.solve(cap.matrix, loads)
                    self.assertGreaterEqual(q.min(), -1.0e-9)
                    self.assertLessEqual(q.max(), route.upper + 1.0e-8)
                    np.testing.assert_allclose(cap.matrix @ q, loads, atol=2.0e-12)

    def test_graph(self):
        # Compare analytic membership vs direct SVD facets away from boundaries.
        for spec in (
            self.windows,
            Windows(replace(self.lap, arc=-150.0), tilt=14.0, fraction=0.41),
        ):
            n = 551
            loads = spec.lap.request.grid(
                spec.T, spec.lap.arc, spec.lap.ramp, samples=n
            )
            times = spec.lap.request.circle.motion(
                spec.T, spec.lap.arc, spec.lap.ramp, samples=n
            )["time_s"]
            at = spec.intervals(0.48)
            for i, m in enumerate(spec.both):
                limits = m.min_peak(loads.reshape(-1, 6)).reshape(-1, 3).max(axis=1)
                analytic = np.zeros_like(times, dtype=bool)
                for a, b in at[i]:
                    analytic |= (times >= a) & (times <= b)
                # Exclude isolated admissible points, e.g. a zero-length
                # mode at rest can never serve as a physical off window.
                use = np.r_[False, (abs(limits[1:-1] - 0.48) > 1.0e-8), False]
                np.testing.assert_array_equal(analytic[use], (limits <= 0.48)[use])

    def test_terminal(self):
        with self.assertRaises(ValueError):
            self.path.optimize(0.0)
        with self.assertRaises(ValueError):
            self.windows.optimum(-0.1)
        full = cost(self.request, Split())
        a = self.path.optimize(13.0)
        self.assertEqual(a.count, 0)
        self.assertAlmostEqual(a.peak, full)
        self.assertEqual(self.windows.optimum(13.0).changes, ())


if __name__ == "__main__":
    unittest.main()
