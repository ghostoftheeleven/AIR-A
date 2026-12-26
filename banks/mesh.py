"""Independent piecewise-linear extrusion for compact manufacturing STL files.

CAD remains analytic. This mesh uses an explicit chord bound for bends plus
96-sided fastener holes. Nominal coordinates in mm. Cross-checked against
the OCCT tessellation by symmetric difference, without fitting dimensions.
"""

from argparse import ArgumentParser
from math import cos, pi
from pathlib import Path

import manifold3d as md
import numpy as np
import trimesh as tr

from prototype import fit
from prototype import layout as b

from .layout import PLATES, ROOT, screen

N = 128
CIRCLE = 96


def piece(code):
    spec = screen(code)
    p = spec.profile
    body = md.Manifold.cube([p.width, p.height, p.length]).translate(
        [-p.width / 2, -p.height / 2, 0]
    )
    tools = []
    for x, z in spec.axes:
        tools.append(
            md.Manifold.cylinder(
                p.length + 2, b.HOLE * 0.5, b.HOLE * 0.5, CIRCLE
            ).translate([x, -z, -1])
        )
    # Polygon in the YZ plane. Its extrusion Z' maps to X, X' to Y, Y' to Z.
    level = np.linspace(0.0, p.length, N + 1 if p.rise else 2)
    for i, (lo, hi) in enumerate(spec.bank.intervals):
        for k in range(p.count):
            a, d = -np.array([spec.slot(i, t, k) for t in level]).T
            poly = md.CrossSection(
                [
                    np.vstack(
                        [np.column_stack([a, level]), np.column_stack([d, level])[::-1]]
                    )
                ]
            )
            if poly.is_empty():
                raise ValueError("check polygon orientation")
            tools.append(
                poly.extrude(hi - lo).transform(
                    [[0, 0, 1, lo], [1, 0, 0, 0], [0, 1, 0, 0]]
                )
            )
    result = md.Manifold.batch_boolean([body, *tools], md.OpType.Subtract)
    if result.status() != md.Error.NoError or result.is_empty():
        raise ValueError("Extrusion failed")
    return result


def compact(code, path):
    result = piece(code)
    spec = screen(code)
    p = spec.profile
    # On 0..1, the maximum absolute second derivative of 16t²(1-t)²
    # is 32. Linear interpolation error <= 32/(8 N²) times the rise.
    delta_bend = 4 * p.rise / N**2
    delta_hole = (1 - cos(pi / CIRCLE)) * b.HOLE * 0.5 if spec.axes else 0.0
    if max(delta_hole, delta_bend) > 0.0023:
        raise ValueError("Coarse mesh")
    data = result.to_mesh64()
    mesh = tr.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)
    mesh.export(path)
    read = tr.load_mesh(path)
    reconstructed = fit.manifold(read)
    nominal = spec.solid_mm3
    if (
        not read.is_volume
        or read.body_count != 1
        or abs(reconstructed.volume() / nominal - 1) > 0.0001
        or not np.allclose(read.extents, [p.width, p.height, p.length], atol=0.001)
        or not np.allclose(read.bounds[0], [-p.width / 2, -p.height / 2, 0], atol=0.001)
    ):
        raise ValueError("Wrong compact mesh")
    return reconstructed, {
        "faces": len(read.faces),
        "relative_ppm": round((reconstructed.volume() / nominal - 1) * 1e6, 4),
        "arc_error_bound_um": round(delta_bend * 1000, 5),
        "bore_error_bound_um": round(delta_hole * 1000, 5),
    }


def compare(root, code, original):
    path = root / "stl" / (code + ".stl")
    calc, report = compact(code, path)
    orig = tr.load_mesh(original)
    large = fit.manifold(orig)
    pos = calc - large
    neg = large - calc
    if pos.status() != md.Error.NoError or neg.status() != md.Error.NoError:
        raise ValueError("Symmetric difference failed")
    diff = (pos.volume() + neg.volume()) / large.volume()
    spec = screen(code)
    p = spec.profile
    projection = (
        2 * spec.free_mm2 * p.length / p.gap + len(spec.axes) * pi * b.HOLE * p.length
    )
    # OCCT used a 14 µm chord tolerance. Normalize different open fractions
    # by projected channel-wall and bore area, not material volume.
    distance = (pos.volume() + neg.volume()) / projection
    if distance > 0.006:
        raise ValueError(f"{code} average swept thickness {distance}")
    return dict(
        code=code,
        **report,
        occ_faces=len(orig.faces),
        excess_mm3=round(pos.volume(), 6),
        missing_mm3=round(neg.volume(), 6),
        symmetric_difference_pct=round(100 * diff, 6),
        weighted_difference_um=round(distance * 1000, 6),
    )


if __name__ == "__main__":
    from .cad import write_csv

    cli = ArgumentParser()
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--codes", nargs="+", default=PLATES)
    args = cli.parse_args()
    if args.source.resolve() == (args.root / "stl").resolve():
        raise ValueError("Use independent folders")
    (args.root / "stl").mkdir(exist_ok=True, parents=True)
    rows = []
    for code in args.codes:
        record = compare(args.root, code, args.source / (code + ".stl"))
        print(record, flush=True)
        rows.append(record)
    write_csv(args.root / "tessellation.csv", rows)
