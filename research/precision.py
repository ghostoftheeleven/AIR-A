"""Sensitivity to state updates and to uncompensated net vertical force.

The prescribed horizontal motion in the vertical estimate is exact. There is
no simulation of the pendulum dynamics, roll, pitch or an altitude controller.
"""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import hypot, radians, tan
from pathlib import Path

from .arc_planner import plan
from .flight_limits import G
from .forward import Stress, metrics, simulate
from .maneuvers import Route, demand, samples
from .propulsion import Spinner
from .study import WINDS, pilot, targets, write_data
from .turns import bearing


def routes():
    for a, t in ((90, 4.0), (360, 12.0)):
        b, z = pilot()
        if a == 360:
            z = replace(z, offset_deg=bearing(b, 1.2))
        yield b, z, plan(b, Route(1.2, t, a), z)


def feedback_trials(step=0.005):
    for b, z, r in routes():
        rotor = Spinner()
        for (sample, latency, gain), wind, cd, mass in product(
            (
                (0.0, 0.0, 3.0),
                (0.05, 0.05, 3.0),
                (0.10, 0.05, 3.0),
                (0.10, 0.10, 3.0),
                (0.20, 0.10, 3.0),
                (0.20, 0.10, 2.2),
            ),
            WINDS,
            (0.47, 0.80, 1.05),
            (1.0, 1.30),
        ):
            st = Stress(
                lag=rotor.response,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
                observation_s=sample,
                latency_s=latency,
                position_frequency=gain,
                yaw_frequency=gain,
            )
            f = simulate(b, r, z, st, step=step, rotor=rotor)
            met = metrics(f, r.duration, rotor.cap)
            yield dict(
                angle_deg=r.angle,
                duration_s=r.duration,
                observation_s=sample,
                latency_s=latency,
                gain_per_s=gain,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                **met,
                meets_targets=targets(met),
            )


def drift(body, route, extra_g=0.0, tilt_deg=0.0, step=0.005):
    """Vertical displacement (+ down). Constant sign bias along the *resultant*.

    Prescribe the horizontal thrust and ask what a vertical leakage of magnitude
    |Fxy| tan(epsilon) would do. This is not a prediction of rotor misalignment.
    """
    if step <= 0 or abs(tilt_deg) >= 90 or route.climb or route.imbalance_g:
        raise ValueError("Проверьте шаг, угол и нулевой перепад высоты")
    n = round(route.duration / step)
    if n < 1:
        raise ValueError("Слишком крупный шаг")
    dt = route.duration / n
    z = v = 0.0
    beta = tan(radians(tilt_deg))
    for j in range(n):
        p = demand(body, route, (j + 0.5) / n)
        load = extra_g * 0.001 * G + hypot(p.fx, p.fy) * beta
        u = hypot(p.vx - route.wind_x, p.vy - route.wind_y)

        def accel(w):
            return (load - body.k * hypot(u, w) * w) / body.effective_kg

        half = v + 0.5 * dt * accel(v)
        z += dt * half
        v += dt * accel(half)
    return z, v


def height_trials(step=0.005):
    for b, z, r in routes():
        for g, angle in (
            (0.0, 0.0),
            (0.1, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.0, 3.0),
            (0.5, 1.0),
        ):
            dz, end = drift(b, r, g, angle, step)
            # If a climb is demanded, use the same normalized time law as the arc.
            climb = replace(r, climb=0.20, imbalance_g=g)
            peak = max(
                abs(p.fz) + tan(radians(angle)) * hypot(p.fx, p.fy) for p in samples(b, climb, 1600)
            )
            yield dict(
                angle_deg=r.angle,
                duration_s=r.duration,
                bias_g=g,
                leak_angle_deg=angle,
                drop_cm=dz * 100,
                fall_speed_ms=end,
                climb_20cm_bound_mn=1000 * peak,
            )


if __name__ == "__main__":
    p = ArgumentParser(description="Проверить чувствительность к задержке измерений и перевесу")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "height", height_trials(a.step))
    write_data(a.out, "feedback", feedback_trials(a.step))
