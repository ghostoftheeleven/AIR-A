"""Independent checks for buoyancy, drift, sampled control and conserved impulses."""

import csv
import unittest
from dataclasses import replace
from math import exp, pi
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from research.flight_limits import G, Sphere

from .gas import CELL_D, CELL_VOLUME, Charge, R, Room
from .pulses import (
    ADIABATIC,
    GAS,
    K_REF,
    LIFT_PER_K,
    Observer,
    Plant,
    Settings,
    experiment,
    ideal_cycle,
    integrate,
    lag,
    return_width,
)
from .trials import lhs
from .vertical import Body, HeightCase


class GasTests(unittest.TestCase):
    def test_room(self):
        air = Room()
        self.assertAlmostEqual(air.rho, 1.19931, delta=8e-6)
        self.assertAlmostEqual(Room(rh=0.0).rho, 1.20455734, delta=2e-6)
        self.assertAlmostEqual(air.weather(dt=2, dp=300).xv, air.xv, 14)
        self.assertLess(Room(rh=0.6).rho, air.rho)
        self.assertLess(air.z, 1.0)
        with self.assertRaises(ValueError):
            Room(rh=1.0).weather(dt=-2)

    def test_geometry_and_legacy(self):
        sphere = Sphere(78.3, helium_fraction=0.95, volume_fraction=0.9)
        c = Charge.fill()
        self.assertAlmostEqual(sphere.volume, c.volume(), 14)
        self.assertAlmostEqual(sphere.outer_volume, CELL_VOLUME, 14)
        ideal = Room(rh=0.0)
        ideal_lift = c.volume() * ideal.rho * ideal.z - c.mass
        self.assertAlmostEqual(1000 * ideal_lift, sphere.lift_g, 9)
        self.assertAlmostEqual(c.cp / (R * c.moles), 2.55, 13)
        self.assertAlmostEqual(c.gamma, 51 / 31, 13)
        self.assertAlmostEqual(pi * CELL_D**2, 1.9260759, 6)

    def test_slack(self):
        for he in [0.0, 0.95, 1.0]:
            c = Charge.fill(he=he)
            for temp in (-0.3, 0.0, 0.2):
                s0 = c.state(delta=temp)
                for f in [0.0, 0.01, 0.5, 1.0]:
                    s = c.state(
                        air=f * s0.headroom * Room().rho, delta=temp, compliance=2.0
                    )
                    self.assertAlmostEqual(s0.lift, s.lift, 14)
                    self.assertAlmostEqual(s.gauge, 0.0, 9)
                    self.assertAlmostEqual(s.volume + s.headroom, CELL_VOLUME, 14)

    def test_ballast_inverse_and_volume(self):
        rng = np.random.default_rng(312)
        for _ in range(50):
            r = Room(rng.uniform(17, 26), rng.uniform(96000, 104000), rng.random())
            c = Charge.fill(r, volume=rng.uniform(0.196, 0.24))
            target = 10 ** rng.uniform(-7, -3)
            k = rng.choice([0.0, 0.01, 0.5, 5.0, 50.0, 500.0])
            air = c.air_for_ballast(target, r, compliance=k)
            s = c.state(r, air=air, compliance=k)
            self.assertAlmostEqual(c.state(r).lift - s.lift, target, 13)
            self.assertAlmostEqual(
                (r.p + s.gauge) * s.volume, r.p * (c.volume(r) + air / r.rho), 9
            )
            self.assertAlmostEqual(s.volume, CELL_VOLUME * (1 + k * s.gauge / r.p), 13)
            self.assertGreater(s.gauge, 0.0)

    def test_overfull(self):
        c = Charge.fill(volume=0.252)
        self.assertGreater(c.state().gauge, 0.0)
        with self.assertRaises(ValueError):
            c.air_for_ballast(1e-5)
        self.assertGreater(c.air_for_ballast(0.001), 0.0)

    def test_compression(self):
        c = Charge.fill()
        for mg in (0.0, 7.0, 100.0, 1000.0):
            m = mg / 1e6
            v, iso, ad, warm = c.constrained(m)
            self.assertAlmostEqual(Room().rho * (c.volume() - v), m, 13)
            self.assertAlmostEqual(
                (Room().p + ad) * v, c.moles * R * (Room().T + warm), 9
            )
            self.assertGreaterEqual(ad, iso)

    def test_domain(self):
        for f in (
            lambda: Room(rh=1.1),
            lambda: Room(t=-1),
            lambda: Room(p=float("nan")),
            lambda: Charge.fill(he=-0.1),
            lambda: Charge.fill(volume=-1.0),
            lambda: Charge.fill().state(air=-0.01),
            lambda: Charge.fill().state(cap=0.0),
            lambda: Charge.fill().air_for_ballast(-0.01),
            lambda: Charge.fill().constrained(0.5),
            lambda: Room(p=1000),
            lambda: Charge.fill().volume(delta=float("nan")),
        ):
            with self.assertRaises(ValueError):
                f()


class MotionTests(unittest.TestCase):
    def test_geometry_ties(self):
        root = Path(__file__).resolve().parents[1] / "output"
        with (root / "shell" / "projections.csv").open() as f:
            vertical = next(x for x in csv.DictReader(f) if x["yaw_deg"] == "vertical")
        self.assertAlmostEqual(Body().area, float(vertical["area_m2"]), 8)
        with (root / "bench" / "sheets" / "port" / "summary.csv").open() as f:
            row = next(x for x in csv.DictReader(f) if x["case"] == "idle_0_n23")
        self.assertAlmostEqual(Body().mz, float(row["Z"]), 8)

    def test_drift(self):
        b = Body()
        for excess, wind in [
            (1e-4, 0.0),
            (-1e-5, 0.0),
            (0.0, -0.03),
            (0.0, 0.05),
            (0.0, 0.0),
        ]:

            def rhs(t, s, wind=wind, excess=excess):
                rel = s[1] - wind
                return s[1], (G * excess - b.k * rel * abs(rel)) / b.mz

            z = solve_ivp(rhs, (0.0, 30.0), (0.0, 0.0), rtol=1e-11, atol=1e-13).y[0, -1]
            self.assertAlmostEqual(z, b.shift(excess, 30) + b.draft(wind, 30), 10)
        for t in (1.0, 10.0, 30.0, 120.0, 300.0):
            self.assertAlmostEqual(b.shift(b.tolerance(t), t), 0.1, 11)
            self.assertAlmostEqual(b.draft(b.max_draft(t), t), 0.1, 9)
        self.assertEqual(b.time(0.0), float("inf"))
        self.assertEqual(b.time(0.001, 0.0), 0.0)

    def test_reference(self):
        p = HeightCase(power=0.5)
        res = p.run(stop=0.1, max_step=0.2)
        self.assertAlmostEqual(res.t[-1], 32.66755, 4)
        self.assertEqual(res.status, 1)
        self.assertAlmostEqual(res.y[0, -1], 0.1, 12)
        # With no initial bias, heat, disturbance or control, neutral at
        # every height in a dry isothermal ideal environment; at z=0 here.
        np.testing.assert_array_equal(HeightCase().run(sec=4.0).y, 0)

    def test_linearized(self):
        for heat, grad, wind in [(0.5, 0.2, 0.0), (-0.1, -0.2, 0.0), (0.0, 0.4, -0.01)]:
            p = Plant(excess_g=0.02, heat_w=heat, gradient=grad, draft=wind)
            trace = experiment(p, seconds=20, enable=False)
            ref = HeightCase(power=heat, gradient=grad, draft=wind, excess=0.00002).run(
                sec=20.0, max_step=0.25
            )
            self.assertLess(abs(trace.true[-1, 0] - ref.y[0, -1]), 2e-5)

    def test_exact_firing(self):
        for g in (0.01, 0.1, 0.25, 0.5, 1.0, 2.0):
            c = ideal_cycle(g * 0.001)
            a = g * 0.001 * G / Body().mz
            b = 0.03 / Body().mz
            self.assertAlmostEqual(c.duty, c.pulse_s / (c.coast_s + c.pulse_s), 13)
            self.assertAlmostEqual(
                0.5 * a * (c.coast_s / 2) ** 2 + 0.5 * (b - a) * (c.pulse_s / 2) ** 2,
                0.16,
                13,
            )
            w = return_width(0.04, c.peak_speed, a, b, 0.45, 0.02)
            t = (w * b - c.peak_speed) / a
            z = 0.04 + c.peak_speed * t + 0.5 * a * t * t - b * w * (t - 0.45 - w / 2)
            self.assertAlmostEqual(z, -0.02, 12)
        with self.assertRaises(ValueError):
            ideal_cycle(0.005)

    def test_exponential(self):
        p = Plant(excess_g=0.0)
        for tau in (0.05, 0.25, 0.6):
            r, i, j = lag(0.3, tau)
            self.assertAlmostEqual(r, exp(-0.3 / tau), 14)
            end = (0.0, 0.0, 0.0, 0.0)
            for k in range(3):
                end = integrate(
                    end, 0.02, replace(p, thrust_tau=tau, cd=1e-12), 0.1, k * 0.1
                )
            self.assertAlmostEqual(end[0], 0.02 * (0.045 - j) / p.mz, 8)
            self.assertAlmostEqual(end[1], 0.02 * (0.3 - i) / p.mz, 7)

    def test_integrator(self):
        p = Plant(
            excess_g=0.1,
            draft=-0.025,
            heat_w=0.7,
            gradient=0.8,
            loss_g_day=0.35,
            scale=0.85,
        )
        y0 = (0.02, -0.018, 0.15, -0.012)

        def rhs(t, x):
            _z, v, delta, f = x
            lift = (p.excess_g - p.loss_g_day * t / 86400) * 0.001 + LIFT_PER_K * delta
            rel = v - p.draft
            return (
                v,
                (f + G * lift - p.cd * K_REF * rel * abs(rel)) / p.mz,
                p.heat_w / GAS.cp + (ADIABATIC - p.gradient) * v - delta / p.heat_tau,
                (0.03 * p.scale - f) / p.thrust_tau,
            )

        ref = solve_ivp(rhs, (0.0, 3.0), y0, rtol=1e-11, atol=1e-13).y[:, -1]
        errors = []
        for n in (30, 60, 120):
            result = y0
            for i in range(n):
                result = integrate(result, 0.03, p, 3 / n, i * 3 / n)
            errors.append(np.linalg.norm(result - ref))
        self.assertLess(errors[0], 2e-6)
        self.assertLess(errors[2], 0.085 * errors[0])

    def test_filter(self):
        o = Observer(Settings())
        for i in range(100):
            o.range_update(0.01 * i)
            o.predict(0.03 if i % 7 else 0.0)
            self.assertGreater(np.linalg.eigvalsh(o.P).min(), 0)
        np.testing.assert_allclose(o.P, o.P.T, atol=1e-15)

    def test_nominal(self):
        t = experiment(seconds=60)
        self.assertFalse(t.cutoff)
        self.assertLess(t.metrics(0.03)["peak_cm"], 8.0)
        self.assertEqual(np.abs(t.command).max(), 0.03)
        self.assertTrue(np.all(t.true[: np.flatnonzero(t.command)[0] + 3, 3] == 0))
        self.assertTrue(experiment(Plant(excess_g=4.0), seconds=60.0).cutoff)
        self.assertEqual(list(lhs(16, 123)), list(lhs(16, 123)))


if __name__ == "__main__":
    unittest.main()
