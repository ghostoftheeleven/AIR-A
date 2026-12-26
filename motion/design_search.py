"""Explore the design space of installed branch forces. No actuator I/O.

Fraction is the measured direction between the rotor axis (0) and the
surface normal (1); it cannot be selected by software. Tilt is also an
effective force angle. Optimizers find candidates, never a proof of global
optimality. Each final candidate is verified by interval reachability.
"""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from prototype.series import write_table

from .authority import Demand, cost
from .body import Circle, Inertia
from .continuous import Windows
from .force import Fixed
from .reversal_path import Lap
from .wrench import Split


def search(request, seconds=12.0, delay=0.2, reverse=0.6, arc=360.0, use_reverse=True):
    store = []

    def objective(x, accurate=False):
        f, t, ramp = map(float, x)
        if use_reverse:
            cfg = Lap(request, seconds=seconds, arc=arc, ramp=ramp)
            test = Windows(cfg, t, f, reverse)
            optimum = test.optimum(delay, tol=3.0e-9 if accurate else 8.0e-6)
            value = optimum.upper
            count = len(optimum.changes)
            error = optimum.upper - optimum.lower
        else:
            value = cost(request, Split(t, f), seconds, arc, ramp)
            count = 0
            error = 0.0
        row = {
            "duration_s": seconds,
            "arc_deg": arc,
            "z_mN": request.hold * 1e3,
            "h_mm": request.height * 1e3,
            "cd": request.circle.cd,
            "allow_reverse": int(use_reverse),
            "reverse": reverse,
            "delay_s": delay if use_reverse else 0.0,
            "fraction": f,
            "flank_deg": Fixed(0, f).angle,
            "tilt_deg": t,
            "ramp": ramp,
            "peak_mN": value * 1.0e3,
            "search_resolution_mN": error * 1.0e3,
            "changes": count,
            "verified": int(accurate),
        }
        store.append(row)
        return value

    def clipped(x):
        lower = [0.0, 5.0, 0.04]
        upper = [1.0, 45.0, 0.5]
        return np.clip(x, lower, upper)

    for x in product((0.08, 0.4, 0.7, 1.0), (11.0, 20.0, 30.0), (0.14, 0.25, 0.36)):
        objective(x)
    seed = sorted(store, key=lambda r: r["peak_mN"])
    centers = []
    for row in seed:
        x = np.array([row[k] for k in ("fraction", "tilt_deg", "ramp")])
        widths = np.array([0.13, 5.0, 0.07])
        if any(np.linalg.norm((x - y) / widths) < 1.9 for y in centers):
            continue
        simplex = np.vstack(
            [
                x,
                clipped(
                    x + np.diag(widths) * np.where(x > [0.8, 37.0, 0.4], -1.0, 1.0)
                ),
            ]
        )
        fit = minimize(
            objective,
            x,
            method="Nelder-Mead",
            bounds=[(0.0, 1.0), (5.0, 45.0), (0.04, 0.5)],
            options={
                "initial_simplex": simplex,
                "xatol": 5.0e-4,
                "fatol": 1.0e-5,
                "maxiter": 84,
            },
        )
        objective(fit.x, True)
        centers.append(x)
        if len(centers) == (2 if use_reverse else 4):
            break
    candidate = min(store, key=lambda r: r["peak_mN"])
    objective([candidate[k] for k in ("fraction", "tilt_deg", "ramp")], True)
    result = min((r for r in store if r["verified"]), key=lambda r: r["peak_mN"])
    return result, store


def run(root, smoke=False):
    root.mkdir(exist_ok=True, parents=True)
    demand = Demand(Circle(Inertia.example()))
    summary = []
    for t, reverse in [(12.0, False), (30.0, False), (12.0, True), (30.0, True)]:
        opt, path = search(demand, seconds=t, use_reverse=reverse)
        summary.append(opt)
        write_table(root / f"trace_{int(t)}_{int(reverse)}.csv", path)
        write_table(root / "candidates.csv", summary)
        print(opt, flush=True)
        if smoke:
            return


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("output/bench/motion/design"))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args.root, args.smoke)
