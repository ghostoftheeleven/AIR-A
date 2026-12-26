"""Reference manoeuvres, altitude authority and reversal sensitivity.

Export only force envelopes and calculated schedules for analysis. No
hardware mapping, no controller and no measured thrust or noise implied.
"""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from math import radians, sin
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from prototype.series import write_table

from .authority import (
    Demand,
    available_z,
    best_tilt,
    cost,
    duration_for,
    fastest,
    peak_wrench,
)
from .body import Circle, Inertia
from .continuous import Windows
from .force import Fixed, reversible_peak
from .reversal_path import Lap
from .reversal_path import Path as GridPath
from .wrench import PLANE, Cant, Split, horizontal, residual_tilt

ROOT = Path("output/bench/motion/control")


def movement(req, duration, dynamic=True, fraction=1.0, tilt=20.0, reverse=0.6):
    # The static reversible limit assumes an instantaneous polarity change.
    # Record the best possible and a fixed polarity optimum separately.
    values = req.grid(duration, steady=not dynamic, samples=481)
    commands = values.reshape(-1, 6)
    flat = commands[:, PLANE]
    c = Cant(tilt, fraction, reverse)
    _signed, peak, actual = c.flat(commands)
    moments = np.linalg.norm(actual[:, 3:5] - commands[:, 3:5], axis=1)
    worst_tilt = (
        residual_tilt(np.max(moments), req.mass, req.height) if req.height else None
    )
    separate = reversible_peak(horizontal(fraction, reverse), flat).max()
    q = Split(tilt, fraction)
    rated = cost(req, q, duration, ramp=0.25 if dynamic else 0.0)
    branch, _ = q.flat(values)
    np.testing.assert_allclose(
        branch.reshape(-1, 8) @ q.matrix.T, commands, atol=2.0e-10
    )
    if dynamic:
        path = GridPath(Lap(req, duration), tilt, fraction, reverse)
        lower = path.instantaneous_lower
        upper = path.instantaneous_upper
        frozen = float(path.stay.max(axis=0).min())
    else:
        path = Windows(Lap(req, duration), tilt, fraction, reverse)
        loc = path.layout.costs(commands)
        lower = float(loc.min(axis=1).max())
        upper = float(loc.max(axis=0).min())
        frozen = upper
    return {
        "duration_s": duration,
        "dynamic": int(dynamic),
        "fraction": fraction,
        "tilt_deg": tilt,
        "h_mm": req.height * 1000,
        "z_mN": req.hold * 1000,
        "reverse": reverse,
        "separate_flat_mN": separate * 1000,
        "separate_aux_mN": req.hold * 1000,
        "separate_unbalanced_mNm": np.linalg.norm(commands[:, 3:5], axis=1).max()
        * 1000,
        "cant_mN": peak.max() * 1000,
        "cant_unbalanced_mNm": 1000 * max(moments),
        "cant_sine_estimate_deg": worst_tilt
        if worst_tilt is not None and np.isfinite(worst_tilt)
        else None,
        "fixed_split_mN": rated * 1000,
        "individual_branch_mN": rated * 500,
        "reversible_fixed_pattern_mN": frozen * 1000,
        "optimistic_low_mN": lower * 1000,
        "optimistic_high_mN": upper * 1000,
    }


def scan(req, folder):
    rows = []
    for h, z, t, dyn in product(
        (0.0, 0.05), (0.03, 0.003), (12.0, 20.0, 30.0, 45.0, 60.0), (0, 1)
    ):
        rows.append(movement(replace(req, height=h, hold=z), t, bool(dyn)))
    write_table(folder / "layouts.csv", rows)
    rows = []
    for h, z, t, frac, ramp in product(
        (0.0, 0.05),
        (0.03, 0.01),
        (12.0, 20.0, 30.0, 40.0, 60.0),
        (0.0, 0.4, 1.0),
        (0.0, 0.25),
    ):
        a = replace(req, height=h, hold=z)
        tilt, peak = best_tilt(a, fraction=frac, duration=t, ramp=ramp)
        opt = Split(tilt, frac)
        base = Split(20.0, frac)
        force = cost(a, opt, t, ramp=ramp)
        if abs(force - peak) > 1.0e-9:
            raise ValueError("Check minimizing tilt")
        w = replace(a, hold=0.0).grid(t, steady=not ramp, ramp=ramp, samples=481)[:, 0]
        horizontal = cost(replace(a, hold=0.0), base, t, ramp=ramp)
        on = cost(a, base, t, ramp=ramp)
        rows.append(
            {
                "height_mm": h * 1.0e3,
                "z_mN": z * 1.0e3,
                "period_s": t,
                "ramp": ramp,
                "fraction": frac,
                "heading_deg": Fixed(0, frac).angle,
                "baseline_tilt_deg": 20.0,
                "no_z_peak_mN": horizontal * 1.0e3,
                "constant_reserve_mN": on * 1.0e3,
                "available_z_mN_at_no_z_peak": np.min(available_z(base, w, horizontal))
                * 1.0e3,
                "best_tilt_deg": tilt,
                "best_peak_mN": peak * 1.0e3,
            }
        )
    write_table(folder / "tilts.csv", rows)


def times(req, folder):
    rows = []
    for z, frac, arc, p in product(
        (0.0, 0.003, 0.01, 0.03),
        (0.4, 1.0),
        (30.0, 90.0, 180.0, 360.0),
        (
            0.01,
            0.015,
            0.02,
            0.03,
            0.04,
            0.05,
            0.06,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.40,
            0.50,
            0.70,
            0.9,
        ),
    ):
        a = replace(req, hold=z)
        q = Split(20.0, frac)
        threshold = z / (2 * sin(radians(q.tilt)))
        rec = {
            "z_mN": 1.0e3 * z,
            "tilt_deg": q.tilt,
            "fraction": frac,
            "angle_deg": arc,
            "capacity_mN": p * 1.0e3,
            "min_for_hover_mN": threshold * 1000,
            "can_maneuver": int(p > threshold),
            "steady_s": None,
            "instant_s": None,
            "ramp25_s": None,
            "chosen_s": None,
            "chosen_ramp": None,
        }
        if p > threshold:
            elapsed = fastest(a, q, p, arc)

            def value(ramp, a=a, q=q, p=p, arc=arc):
                return duration_for(a, q, p, arc, ramp)

            result = minimize_scalar(value, bounds=(0.025, 0.50), method="bounded")
            t, rate = min((result.fun, result.x), (value(0.5), 0.5))
            baseline = value(0.25)
            if (
                t > baseline + 1.0e-5
                or t < elapsed.seconds - 1.0e-5
                or abs(cost(a, q, t, arc, rate) - p) > 1.0e-8
            ):
                raise ArithmeticError("Timing")
            rec.update(
                steady_s=value(0.0),
                instant_s=elapsed.seconds,
                ramp25_s=baseline,
                chosen_s=t,
                chosen_ramp=rate,
            )
        rows.append(rec)
    write_table(folder / "durations.csv", rows)


def reversals(req, folder):
    rows = []
    schedules = []
    for duration, hold in product(
        [12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0], [0.03, 0.003]
    ):
        cfg = replace(req, hold=hold)
        lap = Lap(cfg, duration)
        w = Windows(lap)
        base = w.maximum(0, 0.0, duration)[0]
        last = 0.0
        for dwell in [0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]:
            result = w.optimum(dwell, tol=4.0e-7)
            if result.upper < last - 5.0e-7:
                raise ArithmeticError("Time dependence")
            last = result.upper
            row = {
                "period_s": duration,
                "reserve_mN": hold * 1000,
                "dead_s": dwell,
                "forward_mN": base * 1.0e3,
                "lower_mN": result.lower * 1000,
                "upper_mN": result.upper * 1000,
                "switches": len(result.changes),
                "savings_pct": 100 * (1.0 - result.upper / base),
                "maximum_violation": result.mismatch,
            }
            rows.append(row)
            for k, change in enumerate(result.changes):
                schedules.append(
                    {
                        "period_s": duration,
                        "reserve_mN": hold * 1000,
                        "dead_s": dwell,
                        "step": k + 1,
                        "from_mode": f"{change.before:04b}",
                        "to_mode": f"{change.after:04b}",
                        "off_corner": change.off + 1,
                        "begin_s": change.start_s,
                        "end_s": change.end_s,
                    }
                )
        write_table(folder / "reversals.csv", rows)
        write_table(folder / "schedules.csv", schedules)
        print(
            f"Coverage {duration}s | Z ±{hold * 1000:g}mN | {len(rows)} optima",
            flush=True,
        )


def trajectory(req, folder):
    # Record simultaneous force, vertical correction and torque at each point.
    rows = []
    for T in (12.0, 30.0, 45.0):
        q = Split()
        w = req.grid(T, samples=241)
        level = w[:, 1]
        peak = peak_wrench(q, w)
        psi = req.circle.motion(T, samples=241)
        branch, _rating = q.flat(w)
        available = available_z(q, level, 0.10)
        for k, t in enumerate(psi["time_s"]):
            line = {
                "duration_s": T,
                "time_s": t,
                "position_deg": np.rad2deg(psi["theta"][k]),
                "speed_ms": psi["speed"][k],
                "omega": psi["omega"][k],
                "alpha": psi["alpha"][k],
                "Fx_mN": level[k, 0] * 1.0e3,
                "Fy_mN": level[k, 1] * 1.0e3,
                "Mx_mNm": level[k, 3] * 1.0e3,
                "My_mNm": level[k, 4] * 1.0e3,
                "Mz_mNm": level[k, 5] * 1.0e3,
                "peak_no_Z_mN": peak[k, 1] * 1.0e3,
                "peak_Z_mN": max(peak[k]) * 1.0e3,
                "z_available_at_100mN": available[k] * 1.0e3
                if np.isfinite(available[k])
                else None,
            }
            for i, axis in enumerate("pm"):
                for j in range(4):
                    line[f"branch_{axis}{j + 1}_mN_for_plus_30"] = (
                        branch[k, 2, i, j] * 1.0e3
                    )
            rows.append(line)
    write_table(folder / "trajectory.csv", rows)


def run(root, group):
    root.mkdir(exist_ok=True, parents=True)
    req = Demand(Circle(Inertia.example()))
    for task in (trajectory, scan, reversals, times):
        if group in ("all", task.__name__):
            print(task.__name__, flush=True)
            task(req, root)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument(
        "group",
        choices=["all", "trajectory", "scan", "times", "reversals"],
        nargs="?",
        default="all",
    )
    args = cli.parse_args()
    run(args.root, args.group)
