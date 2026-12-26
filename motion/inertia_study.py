"""Convergence, physical scaling and reference checks for exterior added inertia."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from prototype.series import write_table

from . import added as a


def record(shape, method, n, tri, **extras):
    obj = a.solve(tri)
    row = {
        "shape": shape,
        "method": method,
        "n": n,
        "panels": obj.panels,
        "area_m2": obj.area,
        "volume_m3": obj.volume,
        "displaced_kg": obj.volume * a.RHO,
        **dict(zip(a.MODES, obj.mass)),
        **{"k" + k: v / (obj.volume * a.RHO) for k, v in zip(a.MODES[:3], obj.mass)},
        "assembly_error": obj.error,
        "linear_residual": obj.residual,
        "iterations_max": obj.iterations,
        **extras,
    }
    print(shape, method, n, obj.panels, np.round(obj.mass, 7), flush=True)
    return row, obj


def check(out):
    test = []
    for shape, axes in (
        ("unit_sphere", (1.0, 1.0, 1.0)),
        ("ellipsoid", (0.7, 0.5, 0.3)),
        ("prolate", (0.3, 0.3, 0.6)),
    ):
        expected = a.analytic(axes)
        for n in (4, 8, 16, 24, 32, 48):
            row, result = record(shape, "octa", n, a.ellipsoid(axes, n))
            for k, value, ref in zip(a.MODES, result.mass, expected):
                row["ref_" + k] = ref
                row["error_" + k] = value - ref
                row["relative_" + k] = value / ref - 1 if abs(ref) > 1.0e-10 else ""
            test.append(row)
            write_table(out / "references.csv", test)
        ok = abs(expected) > 1.0e-10
        if not np.all(abs(result.mass[ok] / expected[ok] - 1) < 0.0025):
            raise ValueError(f"{shape} error over tolerance")
    tri = a.mesh(1)
    direct = a.direct(a.full(tri))
    accelerated = a.solve(tri).mass
    np.testing.assert_allclose(direct, np.diag(accelerated), rtol=1.0e-9, atol=1.0e-9)
    np.savetxt(out / "direct.csv", direct, delimiter=",", fmt="%.15g")


def shells(out):
    summary = []
    for label, travel in [("closed", 0.0), ("expanded", 0.010)]:
        for method, ns in (
            ("regular", (5, 9, 13, 18, 24, 30)),
            ("flat", (1, 2, 3, 4, 5, 6, 8, 10)),
            ("graded", (2, 3, 4, 5, 6, 8, 10)),
        ):
            if travel and method != "graded":
                continue
            for n in ns:
                tri = a.mesh(n, method=method, travel=travel)
                row, sol = record(label, method, n, tri, travel_mm=1000 * travel)
                summary.append(row)
                write_table(out / "shells.csv", summary)
            np.savez_compressed(
                out / (label + "_" + method + ".npz"),
                panels=tri,
                phi=sol.potential,
                inertia=sol.mass,
                rho=a.RHO,
            )
    return summary


def primary(file="output/bench/inertia/shells.csv", label="closed"):
    with Path(file).open(encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["shape"] == label and r["method"] == "graded"
        ]
    row = max(rows, key=lambda x: int(x["n"]))
    if int(row["n"]) < 10:
        raise ValueError("Incomplete panel study")
    return np.array([float(row[k]) for k in a.MODES])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/inertia"))
    cli.add_argument("--only", choices=("check", "shells"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.only != "shells":
        check(args.out)
    if args.only != "check":
        shells(args.out)
