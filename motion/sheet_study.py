"""Two-sided fluid inertia study, with resumable results per independent mesh."""

import csv
import json
from argparse import ArgumentParser
from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np

from prototype.series import write_table

from . import added as a
from . import sheets


@dataclass(frozen=True)
class Case:
    shape: str
    n: int
    order: int = 5
    gas_n: int = 0
    method: str = "graded"
    travel_mm: float = 0.0

    @property
    def tag(self):
        return f"{self.shape}_{self.method}_{int(10 * self.travel_mm)}_{self.n}_{self.gas_n}_{self.order}"

    def trial(self):
        if self.shape == "disk":
            tri = sheets.disk(self.n)
            ref = np.array([0.0, 0.0, 8 / 3, 16 / 45, 16 / 45, 0.0]) * a.RHO
            return tri, ref
        if self.shape in ("sphere", "ellipsoid"):
            axes = (1.0,) * 3 if self.shape == "sphere" else (0.7, 0.5, 0.3)
            ref = a.analytic(axes)
            m = a.RHO * 4 * pi / 3 * np.prod(axes)
            b = np.roll(np.square(axes), -1)
            c = np.roll(b, -1)
            ref[:3] += m
            ref[3:] += m / 5 * (b - c) ** 2 / (b + c)
            return a.ellipsoid(axes, self.n), ref
        omit = {
            "solid": (),
            "clear": sheets.OPENINGS,
            "front": ("front_slot",),
            "flank": ("side_slot",),
            "back": (*sheets.OPENINGS, "back"),
            "eye": (*sheets.OPENINGS, "socket", "return"),
            "flank_back": (*sheets.OPENINGS, "side", "back"),
            "thin": (*sheets.OPENINGS, "side", "back", "socket", "return"),
            "open_side": (*sheets.OPENINGS, "side"),
        }
        tri = sheets.with_cell(
            self.n,
            self.gas_n,
            method=self.method,
            omit=omit[self.shape],
            travel=self.travel_mm / 1000,
        )
        return tri, None


def tasks(group):
    if group == "reference":
        for name in ("sphere", "ellipsoid", "disk"):
            for n in (4, 8, 16, 24, 32 if name != "disk" else 30):
                yield Case(name, n, method="analytic")
        for order in (1, 2, 6, 10):
            yield Case("disk", 10, order, method="analytic")
    elif group == "skin":
        for n in (3, 5, 7, 9):
            yield Case("solid", n, gas_n=2 * n)
            yield Case("clear", n, gas_n=2 * n)
            yield Case("clear", n, gas_n=2 * n, travel_mm=10.0)
    elif group == "check":
        for order in (1, 2, 5, 6, 10):
            yield Case("clear", 4, order, 10)
        for n in (9, 14, 18, 24):
            yield Case("clear", n, 5, n, "regular")
        for n in (3, 5, 7):
            yield Case("solid", n)
            yield Case("clear", n)
    elif group == "open":
        for n in (4, 6, 8):
            for name in (
                "front",
                "flank",
                "open_side",
                "back",
                "eye",
                "flank_back",
                "thin",
            ):
                yield Case(name, n, gas_n=2 * n)
    else:
        raise ValueError("Invalid group")


def calculate(test, out):
    dst = out / (test.tag + ".json")
    if dst.is_file():
        return json.loads(dst.read_text())
    tri, expected = test.trial()
    print("Starting", test.tag, 8 * len(tri), "equivalent panel count", flush=True)
    obj = sheets.mass(tri, test.order, planes=4 if test.shape == "disk" else 0)
    r = {
        "case": test.tag,
        "shape": test.shape,
        "method": test.method,
        "n": test.n,
        "gas_n": test.gas_n,
        "order": test.order,
        "travel_mm": test.travel_mm,
        "panels": obj.panels,
        "dofs_x": obj.dofs[0],
        "dofs_z": obj.dofs[2],
        "area_m2": obj.area,
        "exposed_m": obj.boundary,
        **dict(zip(a.MODES, map(float, obj.inertia))),
        "asymmetry_raw": obj.asymmetry,
        "residual": obj.residual,
    }
    if expected is not None:
        for i, k in enumerate(a.MODES):
            r["reference_" + k] = float(expected[i])
            r["error_" + k] = float(obj.inertia[i] - expected[i])
            r["relative_" + k] = (
                float(obj.inertia[i] / expected[i] - 1) if expected[i] > 0 else None
            )
    if not np.all(np.isfinite(obj.inertia)) or np.min(obj.inertia) < -1.0e-10:
        raise ArithmeticError("Invalid inertia")
    if test.shape in ("solid", "clear") and test.gas_n and test.n >= 5:
        np.savez_compressed(
            out / (test.tag + ".npz"),
            phi=obj.phi,
            loads=obj.loads,
            vertices=obj.nodes,
            faces=obj.faces,
            cell_size=test.gas_n**2,
            inertia=obj.inertia,
            rho=a.RHO,
        )
    contents = json.dumps(r, allow_nan=False, indent=2) + "\n"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(contents)
    tmp.replace(dst)
    print("Result", test.tag, obj.inertia.round(5), flush=True)
    return r


def run(root, group):
    from prototype.exclusive import study_lock

    out = root / group
    with study_lock(out):
        rows = []
        for test in tasks(group):
            rows.append(calculate(test, out))
            tmp = out / "summary.tmp"
            write_table(tmp, rows)
            tmp.replace(out / "summary.csv")


def select(shape, travel=0.0, n=9, path="output/bench/sheets/skin/summary.csv"):
    with Path(path).open(encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["shape"] == shape
            and int(r["n"]) == n
            and float(r["travel_mm"]) == travel
        ]
    if len(rows) != 1:
        raise ValueError("Missing or repeated configuration")
    return np.array([float(rows[0][k]) for k in a.MODES])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--out", type=Path, default=Path("output/bench/sheets"))
    args = cli.parse_args()
    for group in args.groups:
        run(args.out, group)
