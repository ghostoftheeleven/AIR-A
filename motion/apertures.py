"""Porosity scenarios referenced to the actual eight-panel skin and B1 port masks.

These ideal sheets isolate aperture geometry. They have no viscous resistance,
operating rotors, guide vanes, structural spars or access openings. An idle
cassette is approximated by a blank at its footprint, open surroundings can
communicate with the cavity. This is intentionally a limiting scenario.
"""

import itertools
import json
from argparse import ArgumentParser
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np

from prototype import layout as b
from prototype.series import write_table
from research import shell as s

from . import added as a
from . import sheets


def rim(vert, ratio):
    """Keep perimeter and cut a concentric similar triangle. ratio is hole area fraction."""
    if ratio == 0:
        return vert[None]
    if ratio == 1:
        return np.empty((0, 3, 3))
    if not 0 < ratio < 1:
        raise ValueError("Invalid area fraction")
    mid = vert.mean(axis=0)
    inside = mid + (vert - mid) * sqrt(ratio)
    rows = []
    for i in range(3):
        j = (i + 1) % 3
        rows.extend([(vert[i], vert[j], inside[j]), (vert[i], inside[j], inside[i])])
    return np.array(rows)


def places(side, travel_mm, case):
    p = s.vertices()
    x = np.array(p["H" if side == "face" else "E"]) * 0.675
    y = np.array(p["U"]) * 0.675
    x[2] += travel_mm * 0.001
    y[2] += travel_mm * 0.001
    window = b.Sector().port(side)
    along = window.margins[0] + b.FRAME_W / 2
    length = float(np.linalg.norm(y - x) * 1000)
    zero = np.array([0.0, 0.0, x[2]])
    if case == "idle":
        parts = [(along - b.FRAME_W / 2, along + b.FRAME_W / 2)]
    elif case == "mouth":
        parts = [(0.0, along - b.ACTIVE_W / 2), (along + b.ACTIVE_W / 2, length)]
    elif case == "solid":
        parts = [(0.0, length)]
    elif case == "clear":
        parts = []
    elif case == "idle_plus_tip":
        parts = [
            (along - b.FRAME_W / 2, along + b.FRAME_W / 2),
            (length - 20.0, length),
        ]
    else:
        raise ValueError("Unknown rim state")
    strip = []
    cuts = []
    for lo, hi in parts:
        if not 0 <= lo < hi <= length:
            raise ValueError("Block lies beyond edge")
        low = x + (y - x) * (lo / length)
        high = x + (y - x) * (hi / length)
        if side == "face":
            strip.extend([(low, high, high - zero), (low, high - zero, low - zero)])
        else:
            strip.extend([(high, low, low - zero), (high, low - zero, high - zero)])
        cuts.extend(t / length for t in (lo, hi) if 1.0e-6 < t < length - 1.0e-6)
    return x, y, np.array(strip).reshape(-1, 3, 3), sorted(set(cuts))


def split(vertices, x, y, cuts):
    """Propagate every closure endpoint into the neighbouring skin."""
    rows = []
    found = 0
    for tri in vertices:
        ix = np.flatnonzero(a.norms(tri - x) < 1.0e-10)
        iy = np.flatnonzero(a.norms(tri - y) < 1.0e-10)
        if not len(ix) or not len(iy):
            rows.append(tri)
            continue
        found += 1
        i, j = int(ix[0]), int(iy[0])
        k = 3 - i - j
        points = [x, *[x + (y - x) * t for t in cuts], y]
        if (j - i) % 3 != 1:
            points = points[::-1]
        rows.extend((u, v, tri[k]) for u, v in itertools.pairwise(points))
    if found != 1:
        raise ValueError("Aperture edge not unique")
    return np.array(rows)


def build(state, travel_mm=0.0, open_zones=(), ratio=0.0):
    if travel_mm < 0 or travel_mm > 10:
        raise ValueError("Check seam")
    t = []
    for role, *v in s.triangles():
        if role in sheets.OPENINGS:
            continue
        tri = np.array(v) * 0.675
        if tri.mean(axis=0).min() <= 0:
            continue
        tri[:, 2] += np.sign(tri[:, 2]) * 0.001 * travel_mm
        t.extend(rim(tri, ratio if role in open_zones else 0.0))
    t = np.array(t)
    for side in ("face", "flank"):
        start, end, cover, cuts = places(side, travel_mm, state)
        t = split(t, start, end, cuts)
        t = np.concatenate([t, cover])
    return t


def discretize(state="idle", travel_mm=0.0, open_zones=(), ratio=0.0, n=14, gas_n=12):
    parts = build(state, travel_mm, open_zones, ratio)
    tri = a.regular(parts, 0.675 / n)
    if gas_n:
        tri = np.concatenate([tri, a.ellipsoid((sheets.RADIUS,) * 3, gas_n)])
    return tri


@dataclass(frozen=True)
class Scenario:
    name: str
    mount: str = "idle"
    zones: tuple = ()
    hole_fraction: float = 0.0
    extra: float = 0.0

    def raw(self):
        return build(self.mount, self.extra, self.zones, self.hole_fraction)

    def mesh(self, n):
        return discretize(
            self.mount, self.extra, self.zones, self.hole_fraction, n, round(0.7 * n)
        )


def study(name):
    if name == "port":
        cases = [
            Scenario(m + f"_{round(d)}", m, extra=d)
            for d in (0.0, 10.0)
            for m in ("clear", "idle", "idle_plus_tip", "mouth", "solid")
        ]
        ns = [10, 16, 23]
    elif name == "relief":
        cases = [
            Scenario(role + f"_{int(100 * h)}", zones=(role,), hole_fraction=h)
            for h in (0.04, 0.16)
            for role in ("side", "back", "top", "wing", "return")
        ]
        cases.extend(
            [
                Scenario("hidden_04", zones=("side", "back"), hole_fraction=0.04),
                Scenario("hidden_16", zones=("side", "back"), hole_fraction=0.16),
            ]
        )
        ns = [10, 16, 21]
    else:
        raise ValueError("Invalid study")
    return [(v, n) for n in ns for v in cases]


def simulate(case, n, folder):
    tag = case.name + f"_n{n}"
    path = folder / (tag + ".json")
    if path.exists():
        return json.loads(path.read_text())
    tri = case.mesh(n)
    octant = case.raw()
    _, _, area, _ = a.geometry(octant)
    full_area = 8 * a.geometry(a.octant(travel=0.001 * case.extra))[2].sum()
    print("Begin", tag, len(tri), flush=True)
    obj = sheets.mass(tri)
    row = {
        "case": tag,
        "name": case.name,
        "mount": case.mount,
        "zones": "+".join(case.zones),
        "opening_fraction": case.hole_fraction,
        "extra_mm": case.extra,
        "n": n,
        "gas_n": round(0.7 * n),
        "panels": obj.panels,
        "skin_m2": float(8 * area.sum()),
        "holes_m2": float(full_area - 8 * area.sum()),
        "edges_m": obj.boundary,
        "dofs_x": obj.dofs[0],
        "residual": obj.residual,
        **dict(zip(a.MODES, map(float, obj.inertia))),
    }
    if n >= 16:
        np.savez_compressed(
            folder / (tag + ".npz"),
            phi=obj.phi,
            loads=obj.loads,
            vertices=obj.nodes,
            faces=obj.faces,
            cell_size=round(0.7 * n) ** 2,
            inertia=obj.inertia,
            rho=a.RHO,
        )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(tag, obj.inertia.round(5), flush=True)
    return row


def run(root, group):
    from prototype.exclusive import study_lock

    folder = root / group
    with study_lock(folder):
        rows = []
        for case, n in study(group):
            rows.append(simulate(case, n, folder))
            temp = folder / "summary.tmp"
            write_table(temp, rows)
            temp.replace(folder / "summary.csv")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--out", type=Path, default=Path("output/bench/sheets"))
    args = cli.parse_args()
    for group in args.groups:
        run(args.out, group)
