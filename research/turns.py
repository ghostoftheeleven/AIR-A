"""Planar arc starts and stops. Test camera/body yaw schedules and non-reversing drives."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import atan2, degrees
from pathlib import Path

from .arc_planner import plan
from .forward import Stress, metrics, simulate
from .maneuvers import Route, cruise, samples
from .propulsion import Spinner, module_peak, reversals
from .study import WINDS, pilot, targets, write_data


def bearing(body, radius):
    drag, radial, _ = cruise(body, 1.0, radius)
    return 45 - degrees(atan2(drag, radial))


def arc_cases():
    b, z = pilot()
    for a, t in ((90, 4), (180, 6), (360, 8), (360, 10), (360, 12), (360, 14)):
        for how in ("fixed", "radial45", "cruise"):
            ring = replace(
                z, tracks=how != "fixed", offset_deg=bearing(b, 1.2) if how == "cruise" else 45.0
            )
            route = plan(b, Route(1.2, t, a), ring)
            tr = samples(b, route, 2400)
            req = module_peak(tr, ring)
            yield dict(
                angle_deg=a,
                duration_s=t,
                schedule=how,
                offset_deg=ring.offset_deg,
                total_mn=1000 * max(p.thrust for p in tr),
                speed_ms=max(p.speed for p in tr),
                module_mn=req * 1000,
                one_way_mn=req * 1600,
                changes=sum(reversals(tr, ring)),
            )


def revolution_trials(step=0.005):
    for reverse, t in product((0.6, 0.0), (8.0, 10.0, 12.0, 14.0)):
        b, z = pilot(reverse=reverse)
        z = replace(z, offset_deg=bearing(b, 1.2))
        route = plan(b, Route(1.2, t, 360), z)
        rotor = Spinner(reverse_ratio=reverse)
        for wind, cd, mass in product(WINDS, (0.47, 0.8, 1.05), (1.0, 1.30)):
            st = Stress(
                lag=rotor.response,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
            )
            f = simulate(b, route, z, st, step=step, rotor=rotor)
            met = metrics(f, t, rotor.cap)
            yield dict(
                reverse_ratio=reverse,
                duration_s=t,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                **met,
                meets_targets=targets(met),
            )


if __name__ == "__main__":
    p = ArgumentParser(description="Полный оборот с разгоном и остановкой")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "bearings", arc_cases())
    write_data(a.out, "revolutions", revolution_trials(a.step))
