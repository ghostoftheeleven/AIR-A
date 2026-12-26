"""Periodic flight at constant radius about a marker moving at 1 m/s.

Pure Python replay of research/fit_walk.py results. No tracking of a person.
The camera direction is mechanically independent of hull heading in this study.
"""

import csv
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from itertools import product
from math import cos, hypot, sin, tau
from pathlib import Path

from .forward import Stress, simulate
from .maneuvers import Motion, Route, samples
from .propulsion import Ring, Spinner, module_peak, reversals
from .study import WINDS, pilot, write_data
from .turns import bearing


def fourier(phase, coefs):
    """Angle perturbation, its first and second derivatives w.r.t. phase."""
    x = v = a = 0.0
    for i in range(3):
        j = i + 1
        c, s = cos(phase * j), sin(phase * j)
        p, q = coefs[i], coefs[i + 3]
        x += (p * s + q * (c - 1)) / j
        v += p * c - q * s
        a -= j * (p * s + q * c)
    return x, v, a


@dataclass(frozen=True)
class Lap(Route):
    coefs: tuple = (0.0,) * 6

    def profile(self, t):
        x, v, a = fourier(tau * t, self.coefs)
        return Motion(t + x / tau, 1 + v, tau * a)


@dataclass(frozen=True)
class OscillatingRing(Ring):
    coefs: tuple = (0.0,) * 6
    orientation: float = 0.0
    period: float = 12.0

    def yaw_rate(self, p):
        w = tau / self.period
        return w * fourier(w * p.t, self.coefs)[1]

    def turn(self, p):
        w = tau / self.period
        x, v, a = fourier(w * p.t, self.coefs)
        return self.orientation + x, w * w * (self.inertia * a + self.rot_drag * v * abs(v))


def paths():
    b, z = pilot()
    with Path(__file__).with_name("walk_profiles.csv").open(encoding="utf-8") as stream:
        lines = csv.reader(stream)
        next(lines)
        for row in lines:
            duration, speed, *coeff, orientation, estimate = map(float, row)
            ref = Route(1.2, duration, 360, "rolling", centre_y=speed)
            yield "uniform", b, replace(z, offset_deg=bearing(b, 1.2)), ref
            ring = OscillatingRing(
                **vars(z), coefs=tuple(coeff[6:]), orientation=orientation, period=duration
            )
            route = Lap(**vars(ref), coefs=tuple(coeff[:6]))
            yield "variable", b, ring, route


def walking():
    for name, b, ring, r in paths():
        tr = samples(b, r, 4000)
        yield dict(
            duration_s=r.duration,
            mode=name,
            centre_ms=r.centre_y,
            peak_mn=1000 * module_peak(tr, ring),
            total_mn=1000 * max(p.thrust for p in tr),
            relative_min_ms=r.radius * min(p.yaw_rate for p in tr),
            relative_max_ms=r.radius * max(p.yaw_rate for p in tr),
            ground_max_ms=max(p.speed for p in tr),
            omega_max=max(abs(ring.yaw_rate(p)) for p in tr),
            reversals=sum(reversals(tr, ring)),
        )


def replay(step=0.005):
    """Two periods from an exact rolling start. No need for zero terminal speed."""
    for name, b, ring, r in paths():
        rotor = Spinner()
        for wind, cd, mass in product(WINDS, (0.80, 1.05), (1.0, 1.30)):
            st = Stress(
                lag=rotor.response,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
            )
            f = simulate(b, r, ring, st, step=step, extra=r.duration, rotor=rotor, periodic=True)
            err = max(p.error for p in f) * 100
            yaw = max(abs(p.yaw_error) for p in f) * 360 / tau
            finish = f[-1]
            speed_err = hypot(finish.vx - f[0].vx, finish.vy - f[0].vy)
            ok = err <= 15 and yaw <= 10 and speed_err <= 0.10 and finish.error * 100 <= 10
            yield dict(
                duration_s=r.duration,
                mode=name,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                max_cm=err,
                yaw_deg=yaw,
                speed_error=speed_err,
                end_cm=finish.error * 100,
                min_radius=min(p.radius for p in f),
                meets_targets=int(ok),
            )


if __name__ == "__main__":
    p = ArgumentParser(description="Два круга с ходу вокруг движущейся метки")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "walking", walking())
    write_data(a.out, "travel", replay(a.step))
