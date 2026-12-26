"""Rescale an identical manoeuvre to an independently measured, quiet force.

No inference from dB, rpm or shaft power to thrust. The result is a kinematic
requirement for a shape in still air, before control error and actuator limits.
"""

from argparse import ArgumentParser
from dataclasses import replace
from math import sqrt
from pathlib import Path

from .arc_planner import plan
from .maneuvers import Route, samples
from .propulsion import module_peak
from .study import pilot, write_data
from .turns import bearing


def cases():
    b, z = pilot()
    for angle, t, rolling in ((90, 4, False), (180, 6, False), (360, 12, False), (360, 8, True)):
        ring = replace(z, offset_deg=45 if angle == 90 else bearing(b, 1.2))
        route = Route(1.2, t, angle, "rolling" if rolling else "ramp")
        if not rolling:
            route = plan(b, route, ring)
        yield ("rolling" if rolling else str(angle)), b, ring, route


def rescale(peak_mn, budget_mn, reserve=0):
    """Multiplier to duration. Keep the smoothing window's share fixed as well."""
    if peak_mn <= 0 or budget_mn <= 0 or not 0 <= reserve < 1:
        raise ValueError("Нужны положительная тяга и доля резерва в пределах [0,1)")
    return sqrt(peak_mn / (budget_mn * (1 - reserve)))


def sensitivity():
    for name, b, ring, ref in cases():
        tr = samples(b, ref, 4800)
        v = max(p.speed for p in tr)
        for rev in (0.6, 0.0):
            cap = 1000 * module_peak(tr, replace(ring, reverse_ratio=rev))
            for reserve in (0.0, 0.30):
                for budget in (5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 100, 120, 150, 180, 200):
                    factor = rescale(cap, budget, reserve)
                    yield dict(
                        mode=name,
                        reverse_ratio=rev,
                        budget_mn=budget,
                        reserve=reserve,
                        time_s=ref.duration * factor,
                        speed_ms=v / factor,
                        nominal_mn=cap,
                        smoothing_s=0.0 if ref.style == "rolling" else 0.3 * factor,
                    )


if __name__ == "__main__":
    p = ArgumentParser(description="Время манёвра при измеренном тихом пределе тяги")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "quiet", sensitivity())
