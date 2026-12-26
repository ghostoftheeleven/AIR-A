"""Potential-flow reference for the 270 mm passive pendulum (X and Y swings).
SI units in motion.sheets. A rigid tapered internal paper body is included.
Collars, ink, suspension, seams and paper thickness are not flow boundaries.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from motion import added as a
from motion import sheets
from motion.apertures import build
from prototype.exclusive import study_lock
from prototype.series import write_table

from . import cell, folds, pattern

STATES = {
    "shell": ("solid", (), 0.0),
    "slot": ("idle", (), 0.0),
    "vent": ("idle", ("side", "back"), pattern.HOLE_FRACTION),
    "no_cell": ("idle", (), 0.0),
    "vent_no_cell": ("idle", ("side", "back"), pattern.HOLE_FRACTION),
}


def geometry(name):
    kind, zones, h = STATES[name]
    parts = build(kind, 0.0, zones, h) / folds.RATIO
    if not name.endswith("no_cell"):
        cell_surface = cell.shape()
        patch = cell_surface[cell_surface.mean(axis=1).min(axis=1) > 1.0e-6] * 0.001
        if not len(cell_surface) == 8 * len(patch):
            raise ValueError("Symmetry error")
        parts = np.r_[parts, patch]
    return parts


def solve(name, n):
    raw = geometry(name)
    tri = a.regular(raw, folds.R * 0.001 / n)
    print(f"{name} N{n} • {8 * len(tri)}", flush=True)
    obj = sheets.mass(tri, which=(0, 1, 2), max_mb=820)
    if (name == "shell") != (obj.boundary < 1.0e-9):
        raise ValueError("Unexpected topology")
    return dict(
        case=name,
        n=n,
        panels=obj.panels,
        surface_m2=obj.area,
        open_edge_m=obj.boundary,
        rho_kg_m3=a.RHO,
        residual=obj.residual,
        **{f"excess_{ax}_g": float(m * 1.0e3) for ax, m in zip("xyz", obj.inertia)},
    )


def run(out):
    rows = []
    with study_lock(out):
        for n in (10, 16, 22, 26):
            for name in STATES:
                path = out / f"{name}_n{n}.json"
                if not path.exists():
                    row = solve(name, n)
                    t = path.with_suffix(".tmp")
                    t.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
                    t.replace(path)
                row = json.loads(path.read_text())
                print(
                    " ≈", *[round(row[f"excess_{ax}_g"], 3) for ax in "xyz"], flush=True
                )
                rows.append(row)
                t = out / "summary.tmp"
                write_table(t, rows)
                t.replace(out / "summary.csv")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/P1/inertia"))
    run(cli.parse_args().out)
