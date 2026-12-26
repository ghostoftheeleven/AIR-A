"""Buoyancy, altitude and vectoring checks."""

from dataclasses import replace
from math import cos, exp, radians, sin
from unittest import TestCase

from research.altitude import (
    Vertical,
    arrest,
    gradient_g_m,
    lift_command,
    limits,
    metrics,
    mixed,
    vertical_simulation,
    volume_equivalent,
)
from research.flight_limits import G
from research.study import pilot


class Heave(TestCase):
    def setUp(self):
        self.b, self.ring = pilot()

    def test_change_in_displacement(self):
        self.assertAlmostEqual(volume_equivalent(self.b, 0.001 * G), 0.83048, 4)
        scale = self.b.pressure_kpa * 1e3 / (G * self.b.rho)
        shift = self.b.outer_volume * self.b.rho * 1e3 * (1 - exp(-1 / scale))
        self.assertAlmostEqual(gradient_g_m(self.b), shift, 5)
        self.assertAlmostEqual(shift, 0.01926, 5)

    def test_climb_and_descent(self):
        for rise in (0.20, 0.50, -0.50):
            for t in (3.0, 4.0):
                self.assertEqual(lift_command(self.b, rise, t, 0), (0, 0, 0, 0))
                self.assertEqual(lift_command(self.b, rise, t, t), (rise, 0, 0, 0))
                a = limits(self.b, rise, t)
                d = limits(self.b, -rise, t)
                self.assertAlmostEqual(a["up_mn"], -d["down_mn"])
                self.assertAlmostEqual(a["per_unit_mn"], max(a["up_mn"], -a["down_mn"]) / 2)
        z = limits(self.b, 0.5, 4.0)
        self.assertAlmostEqual(z["up_mn"], 46.601, 3)
        self.assertAlmostEqual(z["down_mn"], -43.199, 3)

    def test_moments(self):
        r = replace(self.ring, reverse_ratio=0.0)
        for fx, fy, q in ((0, 0, 0), (0.04, 0.1, 0.004), (-0.1, -0.03, -0.01)):
            for fz in (0, -0.013, 0.018):
                components = mixed(r.split(fx, fy, q).commands, fz)
                for t, a in components:
                    self.assertLessEqual(abs(a), radians(30) + 1.0e-10)
                    self.assertAlmostEqual(t * sin(a), fz / 4.0, 9)
                planar = r.combine([t * cos(a) for t, a in components])
                for i, j in zip(planar, (fx, fy, q)):
                    self.assertAlmostEqual(i, j, 10)
                vert = [t * sin(a) for t, a in components]
                self.assertAlmostEqual(r.arm * (vert[1] - vert[3]), 0)
                self.assertAlmostEqual(r.arm * (vert[2] - vert[0]), 0)

    def test_symmetric_dynamics(self):
        a, b = [vertical_simulation(self.b, h, 4.0) for h in (0.5, -0.5)]
        for p, q in zip(a, b):
            self.assertAlmostEqual(p.height_m, -q.height_m, 12)
            self.assertLessEqual(abs(p.thrust_mn), 60.0 + 1e-8)
            self.assertLessEqual(abs(p.elevation_deg), 30.0 + 1e-8)
        m = metrics(a, 4)
        self.assertTrue(m["meets_targets"])
        for p, q in zip(a, a[1:]):
            self.assertLessEqual(abs(p.elevation_deg - q.elevation_deg), 0.500001)
        slow = vertical_simulation(
            self.b,
            0.50,
            4.0,
            Vertical(magnitude=0.02, inertia=1.30, wind_ms=-0.10, bias_g=0.5, cd=1.05),
        )
        self.assertFalse(metrics(slow, 4.0)["meets_targets"])

    def test_vertical_braking(self):
        for v in (0.1, 0.234375, 0.4):
            instant = self.b.stop(v, 0.06)
            delayed = arrest(self.b, v, -30.0)
            self.assertAlmostEqual(instant[0], delayed[0], 5)
            self.assertAlmostEqual(instant[1], delayed[1], 4)
            self.assertGreater(arrest(self.b, v)[0], instant[0])
            self.assertGreater(arrest(self.b, v, 30.0)[0], arrest(self.b, v)[0])
            self.assertAlmostEqual(
                arrest(self.b, v, 30.0)[0], arrest(self.b, v, 30.0, step=0.0025)[0], 3
            )
