"""Bundle the M1 offline prototype with a compact exact projection of Damping."""

import json
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .body import damping
from .force import axial, ends
from .room import ROOT, Move, Room, inertia, outline
from .wrench import MASS, SX, SY

SOURCE = Path(__file__).with_name("plan")


def table():
    # Only u,r are nonzero. Reflection in x pairs terms of opposite
    # sign for v. For u,r we may merge j and -j without changing the
    # cubic dissipation function |j.(u,r)|^3 or its derivatives.
    d = damping()
    z = d.J[:, [0, 2]]
    mirror = np.where(z[:, 0] != 0, z[:, 0], z[:, 1]) < 0
    z[mirror] *= -1
    v, indices = np.unique(z.round(12), axis=0, return_inverse=True)
    total = np.bincount(indices.ravel(), weights=d.weight)
    keep = np.linalg.norm(v, axis=1) > 1.0e-14
    return np.c_[v[keep], total[keep]].round(14)


def parameters():
    from research import shell

    points, h = outline()
    p, n = ends()[0]
    axis = axial()[0][1]
    # Top projection of facets, only a technical footprint. Recesses
    # and channels are omitted and never counted as free space.
    panels = []
    for (sx, sy, sz), v in shell.octants():
        if sz < 0:
            continue
        for key, face in shell.FACES:
            if key not in ("crown", "back", "top", "wing", "side"):
                continue
            panels.append(
                [key, [[x * shell.SPAN_CM / 200 for x in v[name][:2]] for name in face]]
            )
    return {
        "panels": panels,
        "shape": points.tolist(),
        "half": h,
        "signs": np.c_[SX, SY].tolist(),
        "arm": p.tolist(),
        "axis": axis.tolist(),
        "normal": n.tolist(),
        "mass": MASS,
        "moments": {k: asdict(inertia(k)) for k in ("clear", "wide", "solid")},
        "drag": table().tolist(),
        "base": {**asdict(Move()), **asdict(Room())},
    }


def build(root=ROOT):
    root.mkdir(exist_ok=True, parents=True)
    content = (SOURCE / "layout.html").read_text(encoding="utf-8")
    for marker, source in (
        ("SCREEN", "screen.css"),
        ("SOLVER", "solver.js"),
        ("DRAW", "draw.js"),
    ):
        content = content.replace(
            "<!--" + marker + "-->",
            (SOURCE / source).read_text(encoding="utf-8").strip(),
        )
    content = content.replace(
        "/*DATA*/", json.dumps(parameters(), separators=(",", ":"), allow_nan=False)
    )
    if "<!--" in content or "/*DATA*/" in content:
        raise ValueError("Unresolved field")
    (root / "AIR-A-room.html").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    build(cli.parse_args().root)
