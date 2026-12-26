"""Independent numerical and end-to-end video checks."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import pendulum as m
from . import report, tracking
from . import simulation as sim


class Physics(unittest.TestCase):
    def test_domain(self):
        for args in ((0.0, 700.0), (40.0, -9.0), (40.0, 0.0), (40.0, np.nan)):
            with self.assertRaises(ValueError):
                m.Rig(*args)
        for t in (np.ones(55), np.arange(55)[::-1], np.linspace(0, 0.15, 55)):
            with self.assertRaises(ValueError):
                m.fit(t, t, sim.RIG)

    def test_cord_and_support(self):
        r = m.Rig(40.0, 705.0, cords_g=0.9, tare_excess_g=0.2)
        expected = (40.0 + 0.45) * r.gravity / 0.705 / (40.0 + 0.3 + 0.2 + 5.0)
        self.assertAlmostEqual(r.omega_for(5.0) ** 2, expected)
        self.assertAlmostEqual(r.inferred(expected**0.5), 5.0)

    def test_jacobian(self):
        t = np.linspace(0.0, 2.05, 90)
        rig = m.Rig(39.0, 705.0, ratio=1.3)
        p = np.array([0.093, 0.025, 3.54, 0.064, 0.78, 0.62])
        calc, _, J = m.integrate(t, rig, p, True)
        independent = sim.sample(
            t, rig, rig.inferred(p[2]), p[3], p[4], p[0], p[1], p[5] * 1e3
        )[0]
        self.assertLess(float(np.max(abs(calc * 1e3 - independent))), 0.0002)
        step = 0.00012
        for i in range(len(p)):
            delta = np.eye(len(p))[i] * step
            numeric = (
                m.integrate(t, rig, p + delta, True)[0]
                - m.integrate(t, rig, p - delta, True)[0]
            ) / (2 * step)
            self.assertLess(float(np.max(abs(numeric - J[:, i]))), 0.0004)

    def test_noisy_independent(self):
        rng = np.random.default_rng(77)
        t = np.cumsum(rng.uniform(0.012, 0.036, 510))
        r = m.Rig(37.0, 680.0, cords_g=0.2, ratio=1.19, tare_excess_g=0.11)
        x = sim.sample(t, r, 8.52, 0.083, 0.46, -0.04, 0.083, 682.55)[0]
        noise = rng.normal(0.0, 0.17, len(t))
        noise[::71] += 2.3
        z = m.fit(t, x + noise, r)
        self.assertLess(abs(z.excess_g - 8.52), 0.055)
        self.assertLess(abs(z.point[4] - 0.46), 0.08)
        self.assertLess(abs(z.point[3] - 0.083), 0.009)
        self.assertFalse(z.flags())
        self.assertEqual(len(report.sensitivity(z, False)), 12)

    def test_undamped_energy(self):
        rig = replace(sim.RIG, ratio=1.23)
        t = np.linspace(0.0, 5.0, 201)
        w = rig.omega_for(9.43)
        q, v = m.integrate(t, rig, [0.13, 0.0, w, 0, 0, 0])
        s = q / rig.length
        energy = 0.5 * (1 + (rig.ratio - 1) * s * s) * v * v + w * w * (
            1 - np.sqrt(1 - s * s)
        )
        self.assertLess(float(np.ptp(energy)), 1.0e-7)

    def test_video(self):
        with TemporaryDirectory() as home:
            movie = Path(home) / "fixture.mkv"
            t, x, _ = sim.movie(movie, seconds=4.0, fps=34)
            track = tracking.recover(tracking.scan(movie))
            self.assertAlmostEqual(track.t[-1], t[-1])
            self.assertEqual(track.info["missing"][7], 2)
            self.assertFalse(track.info["flags"])
            error = track.x_mm - np.interp(track.t, t, x)
            self.assertLess(float(np.std(error)), 0.2)
            self.assertGreater(track.info["side_px"], 67.0)
            self.assertLess(track.info["side_px"], 75.0)

    def test_missing(self):
        with self.assertRaises(ValueError):
            tracking.recover([(i, {}) for i in range(60)])
        with self.assertRaises(ValueError):
            list(tracking.scan("/not-a-clip.mp4"))
        with TemporaryDirectory() as home:
            file = Path(home) / "xy.csv"
            file.write_text("t_s,x_mm\n.4,1\n.4,2\n")
            with self.assertRaises(ValueError):
                report.read_csv(file)
            file.write_text("t_s,x_mm\n.1,1\n.3,1\n.5,2\n")
            t, x = report.read_csv(file, 0.15, 0.25)
            np.testing.assert_allclose(t, [0.2])
            np.testing.assert_allclose(x, [1])

    def test_pose_outlier(self):
        def row(n):
            square = np.array(
                [[-36.0, -36.0], [36.0, -36.0], [36.0, 36.0], [-36.0, 36.0]]
            )
            ang = np.radians(3 * np.sin(n))
            turn = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
            return {
                12: square + [90, 100],
                19: square + [510, 100],
                7: square @ turn + [240, 100],
            }

        bad = tracking.recover([(n / 50.0, row(n)) for n in range(75)])
        self.assertGreater(bad.info["tilt_range_deg"], 5.0)
        self.assertTrue(bad.info["flags"])

    def test_blocks(self):
        base = {
            "usable": True,
            "flags": [],
            "synthetic": False,
            "gravity": 9.81,
            "cords_g": 0.14,
            "tare_excess_g": 0.0,
        }
        rows = [
            {
                **base,
                "state": state,
                "block": i,
                "excess_g": v - 0.01 * i * i,
                "record": f"{state}{i}",
            }
            for i in range(1, 6)
            for state, v in zip(report.STATES, [10.0, 7.0, 6.0])
        ]
        valid = report.paired(rows)
        self.assertAlmostEqual(valid["comparisons"][0]["mean_change_g"], -3.0)
        self.assertAlmostEqual(valid["comparisons"][1]["mean_change_g"], -1.0)
        with self.assertRaises(ValueError):
            report.paired(rows[:-1])
        for bad in (
            {"usable": False},
            {"synthetic": True},
            {"record": rows[1]["record"]},
            {"flags": ["problem"]},
            {"gravity": 9.80},
        ):
            with self.assertRaises(ValueError):
                report.paired([{**rows[0], **bad}, *rows[1:]])


if __name__ == "__main__":
    unittest.main()
