"""Reopen the actual release artifacts, compare cut paths and physical scales."""

import csv
import json
import xml.etree.ElementTree as ET
from argparse import ArgumentParser
from pathlib import Path

import ezdxf
import numpy as np
import pymupdf
import trimesh as tr

from prototype import layout as b

from .layout import GASKETS, PLATES, ROOT, datum, gasket, screen

MM = 72.0 / 25.4


def maxdelta(x, y, limit=1e-3):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or not np.allclose(x, y, rtol=0.0, atol=limit):
        raise ValueError(f"Dimension mismatch {x!r} vs {y!r}")
    return float(np.max(abs(x - y)))


def stencil(code, folder, page):
    """Common datum: (0,0) in the physical centre. Z points up."""
    loops = [np.array(datum())]
    for lo, hi in gasket(code):
        h = b.ACTIVE_H / 2
        loops.append(np.array([(lo, -h), (hi, -h), (hi, h), (lo, h)]))
    centers = np.array([(x, z, b.HOLE / 2) for x, z in b.AXES])
    doc = ezdxf.readfile(folder / (code + ".dxf"))
    msp = doc.modelspace()
    if doc.units != ezdxf.units.MM:
        raise ValueError("DXF units")
    dx = [
        np.asarray(poly.get_points("xy")) - [106.0, 40.0]
        for poly in msp.query("LWPOLYLINE")
    ]
    dt = [maxdelta(x, t, 1e-7) for x, t in zip(dx, loops, strict=True)]
    circles = np.array(
        [
            (c.dxf.center[0] - 106, c.dxf.center[1] - 40, c.dxf.radius)
            for c in msp.query("CIRCLE")
        ]
    )
    dt.append(maxdelta(circles, centers))
    art = ET.parse(folder / (code + ".svg")).getroot()
    if not (
        art.attrib["width"] == "216.0mm"
        and art.attrib["height"] == "84.0mm"
        and [float(t) for t in art.attrib["viewBox"].split()]
        == [-2.0, -2.0, 216.0, 84.0]
    ):
        raise ValueError("SVG units")
    svg = []
    for item in art.findall(".//{*}polygon"):
        array = np.array(
            [list(map(float, pt.split(","))) for pt in item.attrib["points"].split()]
        )
        svg.append((array - [106.0, 40.0]) * [1.0, -1.0])
    st = [maxdelta(x, t, 1e-6) for x, t in zip(svg, loops, strict=True)]
    sc = [
        [
            float(c.attrib["cx"]) - 106.0,
            40.0 - float(c.attrib["cy"]),
            float(c.attrib["r"]),
        ]
        for c in art.findall(".//{*}circle")
    ]
    st.append(maxdelta(sc, centers))
    if code not in page.get_text():
        raise ValueError(f"Wrong template page {code}")
    paths = [
        part
        for part in page.get_drawings()
        if abs((part.get("width") or 0.0) / MM - 0.18) < 1.0e-5
    ]
    if len(paths) != len(loops) + 4:
        raise ValueError("Missing PDF lines")
    pair = []
    for index, q in enumerate(paths):
        off = np.array([148.5, 98.0])
        a, c = np.array(q["rect"]).reshape((2, 2)) / MM - off
        if index == 0 and q["items"][0][0] == "l":
            points = [list(item[1]) for item in q["items"]] + [list(q["items"][-1][2])]
            pair.append(maxdelta((np.array(points[:5]) / MM - off) * [1, -1], loops[0]))
        elif 1 <= index <= 4 and q["items"][0][0] == "c":
            x = (a + c) * 0.5
            center = centers[index - 1]
            pair.append(
                maxdelta(np.r_[x * [1, -1], 0.5 * (c - a)], center[[0, 1, 2, 2]])
            )
        elif index > 4 and q["items"][0][0] == "re":
            idx = index - 4
            pair.append(maxdelta([[a[0], -c[1]], [c[0], -a[1]]], loops[idx][[0, 2]]))
        else:
            raise ValueError("Wrong template shape")
    return {
        "windows": len(loops) - 1,
        "dxf_max_mm": max(dt),
        "svg_max_mm": max(st),
        "pdf_max_mm": max(pair),
    }


def mesh_audit(code, root):
    spec = screen(code)
    a = spec.profile
    mesh = tr.load_mesh(root / "stl" / (code + ".stl"))
    if (
        not mesh.is_volume
        or mesh.body_count != 1
        or abs(mesh.volume / spec.solid_mm3 - 1) > 0.0001
    ):
        raise ValueError("Invalid mesh")
    # Reconstruct each slot and each blind divider from the triangles.
    # Off-grid heights avoid coincident vertices.
    planes = np.r_[0.001, np.arange(0.271, 39.95, 1.447), 19.999, 39.999]
    sections = separators = 0
    error = 0.0
    for t in planes:
        seg = tr.intersections.mesh_plane(mesh, [0.0, 0.0, 1.0], [0.0, 0.0, t])
        x0, y0 = seg[:, 0, :2].T
        x1, y1 = seg[:, 1, :2].T

        def heights(x, x0=x0, x1=x1, y0=y0, y1=y1):
            use = (x0 <= x) & (x1 > x) | (x1 <= x) & (x0 > x)
            return np.sort(
                -y0[use] - (y1[use] - y0[use]) * (x - x0[use]) / (x1[use] - x0[use])
            )

        for j, (lo, hi) in enumerate(spec.bank.intervals):
            expected = np.r_[
                -a.height * 0.5,
                np.array([spec.slot(j, t, k) for k in range(a.count)]).ravel(),
                a.height * 0.5,
            ]
            for c in (0.007, 0.125, 0.5, 0.875, 0.993):
                error = max(
                    error, maxdelta(heights(lo + c * (hi - lo)), expected, 0.00231)
                )
                sections += 1
        for x in spec.bank.cuts:
            for c in (-0.58, 0.0, 0.58):
                error = max(
                    error, maxdelta(heights(x + c), [-a.height / 2.0, a.height / 2.0])
                )
                separators += 1
    return {
        "planes": len(planes),
        "profiles": sections,
        "divider_lines": separators,
        "max_error_um": error * 1.0e3,
    }


def audit(root, pdf):
    out = {}
    with pymupdf.open(pdf) as doc:
        if len(doc) != 14 or len(doc.get_toc()) != 14:
            raise ValueError("Pages or bookmarks")
        for page in doc:
            maxdelta([page.rect.width / MM, page.rect.height / MM], [297.0, 210.0])
        out["stencils"] = {
            code: stencil(code, root / "cut", doc[4 + i])
            for i, code in enumerate(GASKETS)
        }
    out["mesh"] = {code: mesh_audit(code, root) for code in PLATES}
    with (root / "slicing.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if tuple(row["code"] for row in rows) != PLATES or any(
        row["stations"] != row["contours_ok"]
        or row["divider_tests"] != row["divider_ok"]
        or row["outliers"] != "0"
        or row["warnings"]
        for row in rows
    ):
        raise ValueError("Slicing results")
    out["slicer"] = {
        key: sum(int(row[key]) for row in rows) for key in ("stations", "divider_tests")
    }
    out["assembly"] = json.loads((root / "fit.json").read_text())
    if len(out["assembly"]) != 8 or any(
        item["overlap_gt_1e-4_mm3"] or item["parts"] != 51
        for item in out["assembly"].values()
    ):
        raise ValueError("Assembly")
    for name, n in (
        ("AIR-A-B1.4", 51),
        ("Q4-G4P", 3),
        ("T3", 1),
        ("Q4", 1),
        ("Q5", 1),
        ("Q8", 1),
    ):
        scene = tr.load_scene(root / (name + ".glb"))
        if len(scene.geometry) != n:
            raise ValueError(f"Mesh count {name}")
        if n == 1:
            p = screen(name).profile
            maxdelta(scene.extents * 1000, [p.width, p.height, p.length])
    (root / "audit.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(
        len(out["stencils"]), "cut sheets,", len(out["mesh"]), "plates,", out["slicer"]
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument(
        "--pdf", type=Path, default=Path("output/pdf/AIR-A-B1.4-workshop.pdf")
    )
    args = cli.parse_args()
    audit(args.root, args.pdf)
