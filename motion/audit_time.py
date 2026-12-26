"""Independent feasible trajectory via a finite linear program on angle steps."""

from argparse import ArgumentParser
from math import cos, pi
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from prototype.series import write_table

from .body import Circle, Inertia
from .force import Fixed
from .timing import optimal, optimize_heading, unrestricted


def bounds(circle, angle, layout=None, capacity=1.0, steps=300, directions=32):
    """Piecewise constant angular acceleration in each spatial interval.

    Enforce both endpoint forces on each interval. The wrench along each
    interval then stays inside the convex set. For the unconstrained case,
    inscribe a regular polygon into the circular four-drive force set.
    """
    if steps < 2 or not 0 < abs(angle) <= 360 or capacity <= 0 or directions < 4:
        raise ValueError("Check parameters")
    sense = np.sign(angle)
    step = np.radians(abs(angle)) / steps
    if layout is None:
        theta = np.arange(directions) * (2 * pi / directions)
        h = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)] / (
            4 * cos(pi / directions)
        )
    else:
        # Derive capacities from independently enumerated pairs of actuator
        # forces, using the pseudoinverse of the physical wrench matrix.
        proj = np.linalg.pinv(layout.matrix.T)
        h = np.array([p - q for p in proj for q in proj if not np.all(p == q)])
    acc = h @ circle.forces(0.0, sense) / (2 * step)
    force = h @ circle.forces(sense)
    k = len(acc)
    left = np.r_[force - acc, -acc]
    right = np.r_[acc, force + acc]
    rows = np.arange(steps * 2 * k)
    cols = np.repeat(np.arange(steps), 2 * k)
    values = np.tile(np.c_[left, right], (steps, 1)).ravel()
    mat = coo_matrix(
        (values, (np.repeat(rows, 2), np.c_[cols, cols + 1].ravel())),
        shape=(steps * 2 * k, steps + 1),
    ).tocsr()
    # Rest at both ends. A feasible solution maximising summed speed²
    # supplies an upper bound on the minimum time in this relaxed model.
    sol = linprog(
        -np.ones(steps - 1),
        A_ub=mat[:, 1:-1],
        b_ub=np.full(len(rows), capacity),
        bounds=(0.0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-9},
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    y = np.r_[0.0, sol.x, 0.0]
    dt = 2 * step / (np.sqrt(y[:-1]) + np.sqrt(y[1:]))
    if np.min(dt) <= 0 or not np.isfinite(dt).all():
        raise ArithmeticError("Bad trajectory")
    alpha = np.diff(y) / (2 * step)
    w0 = circle.forces(sense * np.sqrt(y[:-1]), sense * alpha)
    w1 = circle.forces(sense * np.sqrt(y[1:]), sense * alpha)
    wrench = np.vstack([w0, w1])
    requirement = (
        np.linalg.norm(wrench[:, :2], axis=1).max() / 4
        if layout is None
        else layout.peak(wrench).max()
    )
    if requirement > capacity + 1.0e-7:
        raise ArithmeticError("Infeasible force")
    theory = (
        unrestricted(circle, angle, capacity)
        if layout is None
        else optimal(circle, layout, angle, capacity)
    )
    excess = float(dt.sum() / theory.seconds - 1)
    if excess < -1.0e-7:
        raise ArithmeticError("Constructed trajectory beats claimed lower bound")
    return {
        "angle_deg": angle,
        "steps": steps,
        "capacity_N": capacity,
        "directions": directions if layout is None else 0,
        "max_applied_N": float(requirement),
        "min_s": theory.seconds,
        "discrete_s": float(dt.sum()),
        "excess": excess,
    }


def run():
    rows = []
    for shape in ("clear", "solid"):
        c = Circle(Inertia.example(shape))
        for angle in (30.0, 90.0, 180.0, 360.0):
            for name, mount in (
                ("normal", Fixed()),
                ("optimized", optimize_heading(c, angle)),
                ("all", None),
            ):
                for steps in (60, 180, 540):
                    row = bounds(c, angle, mount, steps=steps, directions=32)
                    rows.append(dict(shape=shape, mount=name, **row))
    return rows


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/motion"))
    dest = cli.parse_args().out
    dest.mkdir(exist_ok=True, parents=True)
    data = run()
    write_table(dest / "bound_check.csv", data)
    for n in (60, 180, 540):
        print(n, max(r["excess"] for r in data if r["steps"] == n))
