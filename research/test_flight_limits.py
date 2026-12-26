"""Независимые численные проверки расчётной записки AIR-A. Только стандартная библиотека."""

from dataclasses import replace
from math import cos, log10, pi, radians, sin
from unittest import TestCase

from research.flight_limits import (
    G, Sphere, acoustic_ceiling, ideal_disk_w, paddle_thrust, static_jet,
)


class FlightModel(TestCase):
    def test_capacity(self):
        body = Sphere()
        self.assertAlmostEqual(body.volume * 1000, 113.0973, places=4)
        self.assertAlmostEqual(body.lift_g, 117.36516, places=4)
        self.assertAlmostEqual(body.equipment_limit_g, 81.15030, places=4)
        for diameter, expected in [(60, 64.13), (65, 85.95)]:
            low = Sphere(diameter_cm=diameter, helium_fraction=.95, volume_fraction=.9)
            self.assertAlmostEqual(low.equipment_limit_g, expected, places=2)
            self.assertEqual(low.effective_kg, Sphere(diameter_cm=diameter).effective_kg)
        self.assertLess(Sphere(25).equipment_limit_g, 0)
        self.assertEqual(Sphere(helium_fraction=0).lift_g, 0)
        self.assertEqual(body.cruise_force(70, 0), 0)
        self.assertAlmostEqual(body.cruise_force(body.equipment_limit_g + 1, 0), G/1000)

    def test_stop_against_velocity_quadrature(self):
        # Independently integrate dt/dv and dx/dv from rest to initial speed.
        n = 4000
        for d in (40, 60, 85):
            for cd in (.47, .8):
                for v, reverse in ((.1, .00314), (.3, .03), (1, .3)):
                    body = Sphere(diameter_cm=d, cd=cd)
                    extra = body.excess_kg(100)
                    dv = v / n
                    t = distance = 0.0
                    for j in range(n):
                        u = (j + .5)*dv
                        dt = (body.effective_kg + extra)*dv / (reverse + body.drag(u))
                        t += dt
                        distance += u*dt
                    predicted, seconds = body.stop(v, reverse, extra)
                    self.assertAlmostEqual(predicted, distance, places=7)
                    self.assertAlmostEqual(seconds, t, places=7)
                    self.assertAlmostEqual(body.reverse_force(v, predicted, extra), reverse)

    def test_imbalance(self):
        body = Sphere()
        force = body.max_imbalance_g(.1, 30) * G / 1000
        v = x = 0.
        dt = .001
        for _ in range(30000):
            a = (force - body.drag(v))/body.effective_kg
            x += (v + .5*a*dt)*dt
            v += a*dt
        self.assertAlmostEqual(x, .1, places=6)

    def test_coasting_and_gliding(self):
        for drag in (.47, .8):
            body = Sphere(cd=drag)
            speed = .3
            half_s = body.effective_kg / (body.k * speed)
            distance, final = body.coast(speed, half_s)
            self.assertAlmostEqual(final, .15)
            self.assertEqual(body.coast(speed, 0), (0, speed))
            self.assertEqual(body.coast(0, half_s), (0, 0))
            v, x, dt = speed, 0., half_s / 2000
            for _ in range(2000):
                mid = v - body.drag(v)*dt/(2*body.effective_kg)
                x += mid*dt
                v -= body.drag(mid)*dt/body.effective_kg
            self.assertAlmostEqual(x, distance, places=6)
            self.assertAlmostEqual(v, final, places=6)
            lift = .5 * body.rho * speed**2 * .08
            self.assertAlmostEqual(body.glide_ratio(), lift / body.drag(speed))
        self.assertAlmostEqual(.5 * Sphere().glide_ratio(), .30, places=2)

    def test_fin_against_direct_integration(self):
        # Use 2D midpoint sums, independent of the closed radial integral.
        rho = Sphere().rho
        radial = 200
        angles = 360
        theta = radians(40)
        for f, u, beta in [(2, 0, .1), (2, .3, .1), (3, .3, .1), (3, .5, .2)]:
            force = 0.
            for j in range(angles):
                phase = (j+.5) * 2*pi / angles
                speed = 2*pi*f * theta * cos(phase)
                projection = cos(theta*sin(phase))
                for i in range(radial):
                    r = .2 * (i+.5) / radial
                    relative = speed*r - u*projection
                    force += relative*abs(relative)*projection*(1 if speed > 0 else beta)
            force *= .5*rho*1.28*.08 / (angles*radial)
            self.assertAlmostEqual(force, paddle_thrust(u, rho, f, beta), places=6)
        self.assertAlmostEqual(paddle_thrust(0, rho, return_ratio=1), 0)

    def test_flow_and_noise(self):
        rho = Sphere().rho
        for f in (0, .01, .03, 1.176798):
            for area in (5, 20, 100):
                u, litres, power = static_jet(f, area, rho)
                self.assertAlmostEqual(rho * u * litres / 1000, f)
                self.assertAlmostEqual(power, ideal_disk_w(f, 2*area/10000, rho))
        for bg in (20, 25, 30, 35):
            limit = acoustic_ceiling(bg)
            self.assertAlmostEqual(10*log10(10**(bg/10) + 10**(limit/10)), bg+1)

    def test_invalid_inputs(self):
        for invalid in [dict(diameter_cm=0), dict(cd=-1), dict(volume_fraction=0),
                        dict(helium_fraction=1.1), dict(temp_c=-273.15)]:
            with self.assertRaises(ValueError):
                replace(Sphere(), **invalid)
        with self.assertRaises(ValueError):
            static_jet(.03, 0, 1.2)
        with self.assertRaises(ValueError):
            paddle_thrust(.2, 1.2, return_ratio=1.1)
        with self.assertRaises(ValueError):
            Sphere().coast(.3, -1)
