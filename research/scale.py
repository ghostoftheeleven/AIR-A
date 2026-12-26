"""Small and large rotor trade, plus the effect of *net* available module force.

The larger geometry deliberately leaves the same motor/guards mass allowance
as the small version. This is optimistic. Moment limits are independent axes
of a comparison, not ratings for any particular motor.
"""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import cos, pi, sin
from pathlib import Path

from .arc_planner import plan
from .forward import Stress, metrics, simulate
from .maneuvers import Route, samples
from .propulsion import (
    Spinner,
    module_peak,
    reversals,
    shell_diameter,
)
from .study import WINDS, pilot, targets, write_data


def geometry(large=False, reverse=0.6):
    d, duct, blade, mass = (0.68, 0.242, 0.2286, 7.0) if large else (0.64, 0.14, 0.127, 1.4)
    b, z = pilot(d * 100, reverse=reverse)
    z = replace(z, arm=(d + duct) / 2 + 0.005, inertia=0.019 if large else z.inertia)
    return b, z, duct, blade, mass


def rotor_model(large=False, reverse=0.6, torque_mnm=6.0):
    b, z, duct, blade, mass = geometry(large, reverse)
    inertia = mass * 0.001 * (0.55 * blade / 2) ** 2 + 0.3e-6
    return Spinner(large=large, reverse_ratio=reverse, torque=torque_mnm * 0.001, inertia=inertia)


def hardware():
    for large in (False, True):
        b, z, duct, blade, mass = geometry(large)
        rot = rotor_model(large)
        rpm = rot.rate * 30 / pi
        total = 4 * (6.3 + mass + 3.0) + 28.0 + 5.0
        yield dict(
            gas_cm=b.diameter_cm,
            blade_cm=100 * blade,
            mass_g=mass,
            full_d_cm=100 * shell_diameter(b.diameter_cm * 0.01, duct),
            equipment_g=total,
            limit_g=b.lift_g * 0.855 - b.envelope_g,
            moment_kg_m2=z.inertia,
            rpm=rpm,
            bpf_hz=rpm / 30,
            tip_ms=rot.rate * blade / 2,
            shaft_w=rot.shaft,
            steady_mnm=rot.load * 1000,
            rotor_inertia_gcm2=rot.inertia * 1e7,
            zero_to_max_ideal_s=rot.rate * rot.inertia / rot.torque,
        )


def size_trials(step=0.005):
    for large, rev, t in product((False, True), (0.0, 0.6), (3.0, 4.0, 5.0, 6.0, 8.0)):
        b, z, duct, blade, mass = geometry(large, rev)
        route = plan(b, Route(duration=t), z)
        path = samples(b, route, 1600)
        peak = 1000 * module_peak(path, z)
        turns = sum(reversals(path, z))
        # Rigid body velocity at a tangential rotor. Absolute projection includes
        # flows of either sign. Induced flow and the shell wake are omitted.
        ax = max(
            abs(
                -p.vx * sin(z.turn(p)[0] + i * pi * 0.5)
                + p.vy * cos(z.turn(p)[0] + i * pi * 0.5)
                + z.arm * p.yaw_rate
            )
            for p in path
            for i in range(4)
        )
        for torque in (4.0, 6.0, 12.0, 24.0):
            rotor = rotor_model(large, rev, torque)
            st = Stress(lag=rotor.response)
            met = metrics(simulate(b, route, z, st, step=step, rotor=rotor), t, rotor.cap)
            yield dict(
                gas_cm=b.diameter_cm,
                blade_cm=100 * blade,
                duration_s=t,
                reverse_ratio=rev,
                torque_mnm=torque,
                peak_mn=peak,
                axial_abs_ms=ax,
                reversals=turns,
                **met,
                meets_targets=targets(met),
            )


def capability_trials(step=0.005):
    """Treat 100/120/150 mN as measured net forces at full rotor speed in flight.

    Use the *same* rotor's design speed, inertia and load. Here only an assumed
    loss of available force changes. No time-varying wind-tunnel data are inferred.
    """
    for rev, t in product((0.0, 0.6), (4.0, 5.0)):
        b, z = pilot(reverse=rev)
        q = plan(b, Route(duration=t), z)
        for wind, cd, mass, cap in product(
            WINDS, (0.47, 0.8, 1.05), (1.0, 1.30), (0.10, 0.12, 0.15)
        ):
            rot = Spinner(torque=0.004, reverse_ratio=rev, cap=cap, retained=0.8 * (cap / 0.15))
            st = Stress(
                cap=cap,
                lag=rot.response,
                wind_x=wind[0],
                wind_y=wind[1],
                drag_factor=cd / b.cd,
                inertia_factor=mass,
            )
            f = simulate(b, q, z, st, step=step, rotor=rot)
            met = metrics(f, t, rot.cap)
            yield dict(
                reverse_ratio=rev,
                duration_s=t,
                net_mn=cap * 1000,
                wind_x=wind[0],
                wind_y=wind[1],
                cd=cd,
                mass_factor=mass,
                **met,
                meets_targets=targets(met),
            )


if __name__ == "__main__":
    p = ArgumentParser(description="Влияние размера и тяги модуля")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "sizes", hardware())
    write_data(a.out, "size_trials", size_trials(a.step))
    write_data(a.out, "capability", capability_trials(a.step))
