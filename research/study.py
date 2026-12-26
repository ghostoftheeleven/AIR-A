"""Reproduce the AIR-A manoeuvre comparisons, no network or optional packages.

python3 -B -m research.study --out output/dynamics
"""

import csv
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import atan2, degrees, pi
from pathlib import Path

from .arc_planner import plan
from .flight_limits import Sphere
from .forward import Stress, metrics, simulate
from .maneuvers import Route, cruise, ideal_arc_force, samples, smooth_route
from .propulsion import GWS, Ring, Spinner, module_peak, prop_test, reversals


def pilot(diameter=64, cd=0.8, mass_factor=1.0, reverse=0.6, angle=45):
    """The reference angular inertia and turn drag are scenarios, not measurements."""
    return (
        Sphere(diameter, cd=cd, added_mass_factor=1.5 * mass_factor - 1),
        Ring(
            arm=diameter / 200 + 0.075,
            offset_deg=angle,
            tracks=True,
            reverse_ratio=reverse,
            inertia=0.0105 if diameter >= 64 else 0.009,
        ),
    )


def write_data(folder, name, rows):
    rows = list(rows)
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        for row in rows:
            out.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def curves():
    for diameter, cd, added in [
        (60, 0.47, 1.0),
        (60, 0.80, 1.0),
        (64, 0.80, 1.0),
        (64, 0.80, 1.30),
        (64, 1.05, 1.30),
    ]:
        b, ring = pilot(diameter, cd, added)
        for sweep, t in [(90, 2.0), (90, 3.0), (90, 4.0), (180, 4.0), (360, 8.0), (360, 12.0)]:
            ref = Route(1.2, t, sweep)
            limit = ideal_arc_force(b, ref) * 1000
            for name, r in [
                ("quintic", replace(ref, style="quintic")),
                ("force", smooth_route(b, ref)),
                ("modules", plan(b, ref, ring)),
            ]:
                points = samples(b, r, 1600)
                yield dict(
                    diameter_cm=diameter,
                    cd=cd,
                    mass_factor=added,
                    angle_deg=sweep,
                    time_s=t,
                    method=name,
                    speed_max_ms=max(s.speed for s in points),
                    ideal_limit_mn=limit,
                    total_peak_mn=1000 * max(s.thrust for s in points),
                    per_unit_mn=1000 * module_peak(points, ring),
                    signs_changed=sum(reversals(points, ring)),
                )


def tracks():
    for d, cd, m in [(50, 0.47, 1), (55, 0.47, 1), (60, 0.47, 1), (64, 0.8, 1), (64, 0.8, 1.3)]:
        b, z = pilot(d, cd, m)
        for period in (6, 8, 10, 12, 16, 24):
            drag, radial, f = cruise(b, 2 * pi * 1.2 / period, 1.2)
            offset = 45 - degrees(atan2(drag, radial))
            aligned = replace(z, offset_deg=offset)
            for forward in (0.0, 0.20, 1.0):
                route = Route(1.2, period, 360, "rolling", centre_y=forward)
                traj = samples(b, route, 900)
                yield dict(
                    diameter_cm=d,
                    cd=cd,
                    mass_factor=m,
                    period_s=period,
                    centre_ms=forward,
                    offset_deg=offset,
                    drag_still_mn=drag * 1000,
                    radial_mn=radial * 1000,
                    total_peak_mn=1000 * max(s.thrust for s in traj),
                    fixed_unit_mn=1000 * module_peak(traj, replace(z, tracks=False, offset_deg=0)),
                    turning_unit_mn=1000 * module_peak(traj, aligned),
                    reversals=sum(reversals(traj, aligned)),
                )


def targets(met):
    """Practical screening settings for this experiment, not a safety standard."""
    return int(
        met["max_cm"] <= 15
        and met["speed_end"] <= 0.10
        and met["end_cm"] <= 10
        and met["yaw_deg"] <= 10
    )


WINDS = ((0.0, 0.0), (0.20, 0.0), (-0.20, 0.0), (0.0, -0.20), (0.0, 0.20))


def stress_table(step=0.005):
    """Deterministic grid. Counts are not estimates of real-world probabilities."""
    b, z = pilot()
    for duration in (3.0, 4.0, 5.0):
        q = plan(b, Route(duration=duration), z)
        for wind, cd, mass, cap, (delay, lag) in product(
            WINDS, (0.47, 0.8, 1.05), (1.0, 1.30), (0.10, 0.15, 0.20), ((0.06, 0.10), (0.10, 0.20))
        ):
            st = Stress(
                cap=cap,
                delay=delay,
                lag=lag,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
            )
            f = simulate(b, q, z, st, step=step)
            met = metrics(f, duration, cap)
            # Merely a diagnostic for this model. No collision-clearance certificate.
            yield dict(
                duration_s=duration,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                cap_mn=cap * 1000,
                delay_s=delay,
                lag_s=lag,
                **met,
                meets_targets=targets(met),
            )


def motor_table(step=0.005):
    """Compare one-way and reversible motors under identical environmental variations."""
    for reverse, duration in product((0.6, 0.0), (3.0, 4.0, 5.0)):
        b, z = pilot(reverse=reverse)
        q = plan(b, Route(duration=duration), z)
        for wind, cd, mass, torque in product(
            WINDS, (0.47, 0.8, 1.05), (1.0, 1.30), (0.003, 0.004, 0.006)
        ):
            rotor = Spinner(torque=torque, reverse_ratio=reverse)
            st = Stress(
                cap=rotor.cap,
                lag=rotor.response,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
            )
            f = simulate(b, q, z, st, step=step, rotor=rotor)
            met = metrics(f, duration, rotor.cap)
            yield dict(
                reverse_ratio=reverse,
                duration_s=duration,
                torque_mnm=torque * 1000,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                **met,
                meets_targets=targets(met),
            )


def path_samples():
    b, z = pilot()
    for duration in (3.0, 4.0, 5.0):
        q = plan(b, Route(duration=duration), z)
        for p in samples(b, q, int(duration * 100)):
            cap, forces = z.demands(p)
            yield dict(
                duration_s=duration,
                t_s=p.t,
                x_m=p.x,
                y_m=p.y,
                vx_ms=p.vx,
                vy_ms=p.vy,
                yaw_deg=degrees(z.turn(p)[0]),
                fx_mn=p.fx * 1000,
                fy_mn=p.fy * 1000,
                peak_per_unit_mn=cap * 1000,
                **{f"unit{i + 1}_mn": 1000 * x for i, x in enumerate(forces)},
            )


def tables(path, step=0.005):
    path.mkdir(parents=True, exist_ok=True)
    write_data(path, "arc", curves())
    write_data(path, "orbit", tracks())
    write_data(path, "trace", path_samples())
    write_data(
        path,
        "propeller",
        (
            dict(rpm=rpm, thrust_mn=f * 1000, shaft_w=p, torque_mnm=q * 1000, tip_ms=u, bpf_hz=a)
            for rpm, f, p, q, u, a in (prop_test(i, Sphere().rho) for i in range(len(GWS)))
        ),
    )
    write_data(path, "stress", stress_table(step))
    write_data(path, "motors", motor_table(step))


if __name__ == "__main__":
    p = ArgumentParser(description="Воспроизвести исследование движения AIR-A")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005, help="шаг интегратора, с")
    a = p.parse_args()
    tables(a.out, a.step)
