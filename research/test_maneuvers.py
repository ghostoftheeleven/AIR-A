"""Numerical and limiting-case checks for the AIR-A desktop models."""

from dataclasses import replace
from math import cos, hypot, pi, radians, sin, sqrt, tau
from random import Random
from unittest import TestCase

from research.arc_planner import constraints, controls, plan
from research.flight_limits import G
from research.forward import Stress, metrics, simulate
from research.maneuvers import (
    Pace,
    Route,
    cruise,
    demand,
    ideal_arc_force,
    samples,
    smooth_route,
    time_limit,
)
from research.packaging import arrangement, groove
from research.precision import drift
from research.propulsion import (
    Ring,
    Spinner,
    module_peak,
    prop_test,
    reversals,
    shell_diameter,
    static_reference,
    volume_loss,
)
from research.quiet import rescale
from research.scale import hardware, rotor_model
from research.study import pilot, targets
from research.turns import bearing
from research.walk import paths


class Paths(TestCase):
    def setUp(self):
        self.b, self.ring = pilot()
        self.ref = Route(duration=4)

    def test_derivatives_and_rest(self):
        for r in (
            self.ref,
            replace(self.ref, style="quintic"),
            smooth_route(self.b, self.ref),
            plan(self.b, self.ref, self.ring),
        ):
            self.assertEqual(tuple(r.profile(0)), (0, 0, 0))
            self.assertEqual(tuple(r.profile(1)), (1, 0, 0))
            for u in (0.027, 0.268, 0.474, 0.875, 0.986):
                h = 1e-6
                before, after = r.profile(u - h), r.profile(u + h)
                self.assertAlmostEqual(r.profile(u).speed, (after.p - before.p) / 2 / h, 7)
                self.assertAlmostEqual(r.profile(u).acc, (after.speed - before.speed) / 2 / h, 7)

    def test_force_by_finite_difference(self):
        for angle in (0, 90, 360):
            r = Route(
                1.2, 6, angle, "quintic", wind_x=-0.10, centre_y=0.20, climb=0.15, imbalance_g=0.2
            )
            for u in (0.036, 0.27, 0.54, 0.87):
                h = 1e-6
                p = demand(self.b, r, u)
                lo = demand(self.b, r, u - h)
                hi = demand(self.b, r, u + h)
                length = hypot(p.vx - r.wind_x, p.vy - r.wind_y, p.vz)
                for name, flow in zip("xyz", (r.wind_x, r.wind_y, 0)):
                    v = "v" + name
                    avg = (getattr(hi, name) - getattr(lo, name)) / (2 * h * r.duration)
                    dv = (getattr(hi, v) - getattr(lo, v)) / (2 * h * r.duration)
                    self.assertAlmostEqual(getattr(p, v), avg, 8)
                    f = self.b.effective_kg * dv + self.b.k * length * (getattr(p, v) - flow)
                    if name == "z":
                        f += 0.0002 * G
                    self.assertAlmostEqual(getattr(p, "f" + name), f, 8)

    def test_cruise_body_locked_and_rolling(self):
        r = Route(1.2, 8, 360, "rolling")
        d, c, f = cruise(self.b, r.length / r.duration, r.radius)
        self.assertAlmostEqual(f, 0.22938963, 7)
        z = replace(self.ring, offset_deg=bearing(self.b, 1.2))
        tr = samples(self.b, r, 80)
        for p in tr:
            self.assertAlmostEqual(p.inward, c)
            self.assertAlmostEqual(p.tangential, d)
            analytic = (f / sqrt(2) + z.rot_drag * (tau / 8) ** 2 / (2 * z.arm)) / (
                1 + z.reverse_ratio
            )
            self.assertAlmostEqual(z.demands(p).required, analytic, 10)
        self.assertEqual(sum(reversals(tr, z)), 0)
        fixed = replace(z, tracks=False)
        self.assertEqual(sum(reversals(tr, fixed)), 8)

    def test_time_bound_and_smoothing(self):
        for ang in (45, 90, 180, 360):
            r = replace(self.ref, angle=ang)
            f = ideal_arc_force(self.b, r)
            self.assertAlmostEqual(time_limit(self.b, r.radius, r.angle, f)[0], r.duration)
            self.assertAlmostEqual(f / 4, ideal_arc_force(self.b, replace(r, duration=8)))
            smooth = smooth_route(self.b, r)
            self.assertAlmostEqual(smooth.pace.angle_check, radians(ang), 4)
            self.assertGreater(max(p.thrust for p in samples(self.b, smooth)), f)
        self.assertAlmostEqual(ideal_arc_force(self.b, self.ref), 0.13810382, 7)
        for invalid in [dict(wind_x=0.1), dict(imbalance_g=1)]:
            with self.assertRaises(ValueError):
                ideal_arc_force(self.b, replace(self.ref, **invalid))

    def test_optimal_constraints(self):
        for z in [
            self.ring,
            replace(self.ring, tracks=False),
            replace(self.ring, reverse_ratio=0.0),
        ]:
            n = 240
            delta = radians(self.ref.angle) / n
            data = controls(self.b, self.ref, z, n)
            self.assertEqual(data[0], 0.0)
            self.assertEqual(data[-1], 0.0)
            for i, (v, w) in enumerate(zip(data, data[1:])):
                cj = constraints(self.b, 1.2, z, (i + 0.5) * delta, delta)
                self.assertLessEqual(max(a * v + b * w for a, b in cj), 1 + 1e-9)
            p = plan(self.b, self.ref, z)
            fine = plan(self.b, self.ref, z, n=960)
            self.assertLess(abs(p.pace.base_time / fine.pace.base_time - 1), 0.0001)

    def test_scaling_time(self):
        r = plan(self.b, self.ref, self.ring)
        f = module_peak(samples(self.b, r), self.ring)
        self.assertAlmostEqual(f * 1000, 87.074, 2)
        k = rescale(1000 * f, 50, 0.30)
        slower = replace(r, duration=k * r.duration)
        self.assertAlmostEqual(module_peak(samples(self.b, slower), self.ring), 0.035, 10)
        for name, b, ring, r in paths():
            start, end = demand(b, r, 0.0), demand(b, r, 1.0)
            self.assertAlmostEqual(end.y - start.y, r.duration)
            for key in ("x", "vx", "vy", "fx", "fy"):
                self.assertAlmostEqual(getattr(start, key), getattr(end, key), 8)
            self.assertAlmostEqual(ring.yaw_rate(start), ring.yaw_rate(end), 8)
            if name == "variable" and r.duration == 12:
                self.assertAlmostEqual(module_peak(samples(b, r, 2000), ring), 0.13447, 4)

    def test_reject_invalid(self):
        for kw in [dict(angle=-2), dict(duration=0), dict(angle=370), dict(style="test")]:
            with self.assertRaises(ValueError):
                Route(**kw)
        with self.assertRaises(ValueError):
            Pace(0.8, 0.3)
        with self.assertRaises(ValueError):
            plan(self.b, Route(angle=0), self.ring)
        with self.assertRaises(ValueError):
            rescale(10, 0)


class Allocation(TestCase):
    def test_balance(self):
        rng = Random(527)
        for rr in (0.0, 0.35, 0.60, 1.0):
            r = Ring(reverse_ratio=rr)
            for j in range(120):
                yaw = rng.uniform(-pi, pi)
                fx, fy, q = [rng.uniform(-1, 1) for i in range(3)]
                cap, cmd = r.split(fx, fy, q, yaw)
                self.assertLessEqual(max(cmd), cap + 1e-13)
                self.assertGreaterEqual(min(cmd), -rr * cap - 1e-13)
                self.assertAlmostEqual((max(cmd) - min(cmd)) / (1 + rr), cap)
                # Independent vector addition at four tangential attachment points.
                angles = [yaw + i * pi / 2 for i in range(4)]
                self.assertAlmostEqual(
                    sum(-sin(a) * v * d for a, v, d in zip(angles, cmd, r.signs)), fx
                )
                self.assertAlmostEqual(
                    sum(cos(a) * v * d for a, v, d in zip(angles, cmd, r.signs)), fy
                )
                for got, exp in zip(r.combine(cmd, yaw), (fx, fy, q)):
                    self.assertAlmostEqual(got, exp)
        self.assertEqual(Ring().split(0, 0).required, 0)

    def test_propeller_units(self):
        rpm, f, p, q, u, hz = prop_test(6)
        self.assertAlmostEqual(f, 0.18737737, 6)
        self.assertAlmostEqual(p, q * tau * rpm / 60)
        self.assertAlmostEqual(u, pi * 0.127 * rpm / 60)
        self.assertEqual(hz, rpm / 30)
        self.assertAlmostEqual(static_reference(0.150)[0], 4444.68, 1)
        self.assertAlmostEqual(static_reference(0.150, large=True)[0], 1482.81, 1)
        with self.assertRaises(ValueError):
            static_reference(2.0)
        with self.assertRaises(ValueError):
            Spinner(torque=0.0005)

    def test_spin(self):
        for big in (False, True):
            rot = rotor_model(big)
            for force in (0.075, 0.0, -0.08, 0.15):
                self.assertAlmostEqual(rot.thrust(rot.speed_for(force)), force)
            s = 0.0
            for j in range(420):
                mid, new = rot.advance(s, 0.15, 0.005)
                accel = (new - s) / 0.005
                self.assertLessEqual(
                    abs(rot.rate * rot.inertia * accel + rot.load * mid * abs(mid)),
                    rot.torque + 1e-9,
                )
                self.assertTrue(s <= new <= 1)
                s = new
            self.assertAlmostEqual(s, 1.0, 5)
        with self.assertRaises(ValueError):
            Spinner(reverse_ratio=0.0).speed_for(-0.1)

    def test_geometry(self):
        self.assertAlmostEqual(shell_diameter(0.64), 0.937709976, 8)
        self.assertEqual(groove(0.32, 0.075, 0.395), (0, 0, 0))
        v, area, more = groove(0.34, 0.075, 0.3254744)
        self.assertAlmostEqual(v, volume_loss(0.34, 0.075, 0.3254744, 0.68, n=350), 5)
        self.assertGreater(more, area)
        self.assertAlmostEqual(arrangement(68, 0.80)["removed_l"], 12.274, 3)
        self.assertAlmostEqual(arrangement(64)["equipment_g"], list(hardware())[0]["limit_g"])
        with self.assertRaises(ValueError):
            arrangement(70, 0.74)


class Response(TestCase):
    def setUp(self):
        self.b, self.z = pilot()
        self.r = plan(self.b, Route(duration=4), self.z)

    def test_ideal_tracking(self):
        sim = simulate(self.b, self.r, self.z, Stress(lag=0.0, delay=0.0, feedback=False))
        self.assertLess(max(f.error for f in sim), 2.0e-5)
        self.assertLess(max(abs(f.yaw_error) for f in sim), 1.0e-5)

    def test_dynamic_tracking(self):
        s = Stress(lag=0.04, wind_x=0.2, inertia_factor=1.30, drag_factor=1.05 / 0.80)
        a, b = [
            metrics(simulate(self.b, self.r, self.z, s, step=dt, rotor=Spinner()), 4, 0.15)
            for dt in (0.005, 0.0025)
        ]
        self.assertTrue(targets(a))
        self.assertLess(abs(a["max_cm"] - b["max_cm"]), 0.1)
        with self.assertRaises(ValueError):
            simulate(self.b, self.r, self.z, Stress(latency_s=0.001))
        with self.assertRaises(ValueError):
            simulate(self.b, self.r, self.z, rotor=Spinner())
        with self.assertRaises(ValueError):
            simulate(self.b, Route(style="rolling"), self.z)

    def test_periodic(self):
        b, z = pilot()
        z = replace(z, offset_deg=bearing(b, 1.2))
        r = Route(1.2, 12.0, 360.0, "rolling")
        q = simulate(b, r, z, Stress(lag=0.04), extra=1.0, rotor=Spinner(), periodic=True)
        self.assertLess(max(p.error for p in q), 2e-5)
        self.assertLess(max(abs(p.yaw_error) for p in q), 1.0e-5)

    def test_vertical(self):
        self.assertEqual(drift(self.b, self.r), (0.0, 0.0))
        x, v = drift(self.b, self.r, 0.5)
        self.assertAlmostEqual(x, 0.1032375, 5)
        self.assertLess(x, 0.5 * 0.0005 * G * 4**2 / self.b.effective_kg)
        self.assertAlmostEqual(drift(self.b, self.r, -0.5)[0], -x)
        self.assertAlmostEqual(drift(self.b, self.r, 0.5, step=0.0025)[0], x, 6)
