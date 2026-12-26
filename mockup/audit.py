"""Reconstruct the physical model from its printed nets and inspect generated files."""

import json
from argparse import ArgumentParser
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from shapely import Polygon

from . import cell, octants, physical, plates
from . import folds as f
from . import pattern as p


def check(condition, message):
    if not condition:
        raise ValueError(message)


def closed_joins():
    for name, sign in physical.ORDER.items():
        check((name[0] == "A") == bool(np.prod(sign) > 0), "Mis-numbered sector")
        for key in p.PAIR:
            other = list(sign)
            other[p.axis(key)] *= -1
            near = next(n for n, v in physical.ORDER.items() if v == tuple(other))
            check(
                near[0] != name[0]
                and np.allclose(
                    [f.PT[z] * sign for z in key], [f.PT[z] * other for z in key]
                ),
                "Cross-sector seam mismatch",
            )
    for k in f.USE:
        if len(f.USE[k]) == 2:
            [(_, a, b), (_, c, d)] = f.USE[k]
            check((a, b) == (d, c), "Edge orientation mismatch")
    check(
        set(p.PAIR + p.CUT + p.OCULUS + p.JOINS + ("HU", "EU", "Hj")) == set(f.USE),
        "Unspecified crease",
    )


def sector_fit():
    closed_joins()
    d = p.prepare()
    folded = {i: tri for g in p.PIECES for i, tri in p.foldback(d, min(g)).items()}
    error = max(
        np.linalg.norm(pos - f.PT[k])
        for tri in folded.values()
        for k, pos in tri.items()
    )
    check(error < 1.0e-7, "Fold-back error")
    for sign in (-1, 1):
        printed, flaps = octants.layout(sign)
        allpts = np.stack(
            [q for tri in printed.values() for q in tri.values()]
            + [q for tab in flaps.values() for q in tab]
        )
        check(
            (allpts.min(axis=0) > [10, 18]).all()
            and (allpts.max(axis=0) < [287, 191]).all(),
            "Margin conflict",
        )
    full, half = (p.tabs(d, v) for v in (True, False))
    bond_full, bond_half = (p.glued_area(d, ts) for ts in (full, half))
    check(len(full) == 13 and len(half) == 4, "Missing tab")
    skin = sum(f.facepoly(d, i).area for i in d)
    hole = sum(Polygon(p.window(d, i)).area for i in p.WINDOW)
    # Check that all additional glue tabs avoid the relief cutouts, standard
    # joints and each other on the faces that receive them in the final model.
    glued = [Polygon(t.xy(d, True)) for t in full]
    for k in p.OCULUS[1:]:
        i, a, b = f.USE[k][0]
        u, v = d[i][a], d[i][b]
        q = Polygon(plates.flap_pts(u, v, 2.7, 2.5)[1:-1])
        check(q.difference(f.facepoly(d, i)).area < 1.0e-7, "Lens tab overhang")
        glued.append(q)
    distance = []
    for k, (lo, hi) in p.COVER.items():
        i = f.USE[k][0][0]
        a, b = [d[i][v] for v in k]
        u = f.unit(b - a)
        mid = np.mean(list(d[i].values()), axis=0)
        vec = np.array([-u[1], u[0]])
        side = 1 if vec @ (mid - a) > 0 else -1
        q = Polygon(
            plates.flap_pts(a + u * lo, a + u * hi, p.STRIP_FLAP, 0.7, side, 1.3)[1:-1]
        )
        check(q.difference(f.facepoly(d, i)).area < 1.0e-7, "Strip tab overhang")
        if i in p.WINDOW:
            distance.append(q.distance(Polygon(p.window(d, i))))
        glued.append(q)
    check(min(distance) > 0.75, "Cutout too close to a strip")
    largest = max(a.intersection(b).area for a, b in combinations(glued, 2))
    check(largest < 1.0e-7, "Overlapping tabs")
    return {
        "max_foldback_mm": error,
        "bonded_mm2": 4 * (bond_full + bond_half),
        "max_overlap_mm2": largest,
        "min_strip_to_window_mm": min(distance),
        "shell_piece_net_area_mm2": skin,
        "window_removed_cm2": 0.08 * hole,
    }


def area(q):
    return Polygon(q).area


def layout_area():
    """Unprinted ideal area. Add fold allowances to the exposed triangles."""
    additions = {}
    d = p.prepare()
    additions["panels"] = 4 * sum(p.glued_area(d, p.tabs(d, x)) for x in (False, True))

    def tab(*args):
        return area(plates.flap_pts(*args)[1:-1])

    vertices = plates.iris_vertices()
    additions["eyes"] = 2 * sum(
        tab(a, b, 2.7, 2.5, -1)
        for a, b in pairwise(np.vstack([vertices, vertices[:1]]))
        if np.linalg.norm(b - a) > 10
    )
    additions["strips"] = 16 * tab(
        np.zeros(2), np.array([42.4, 0]), p.STRIP_FLAP, 0.7, 1, 1.3
    )
    additions["cell"] = 12 * sum(tab(a, b, 3.2, 1, -1) for a, b in pairwise(cell.ENDS))
    additions["caps"] = 24 * tab(
        np.zeros(2), np.array([cell.WIDTHS[0], 0]), 3, 0.6, -1, 0.59
    )
    additions["tube"] = 24 * tab(
        np.zeros(2), np.array([cell.HEX, 0]), 2.9, 0.85, -1, 0.7
    ) + 2 * tab(np.zeros(2), np.array([cell.TUBE, 0]), 3, 0.75, -1, 0.6)
    area_open = sum(v["area_mm2"] for v in physical.objects())
    area_vent = sum(v["area_mm2"] for v in physical.objects(True))
    area_closed = area_open + 4 * p.DEPTH * sum(f.LENGTH[k] for k in p.PORT)
    plain = {
        key: (v + sum(additions.values())) / 1.0e6
        for key, v in (("shell", area_closed), ("slot", area_open), ("vent", area_vent))
    }
    return {
        "tabs_mm2": additions,
        "areas_m2": plain,
        "paper_120_g_m2": {k: v * 120 for k, v in plain.items()},
        "marker_extra_g_at_120": 48**2 * 120 / 1.0e6,
    }


def geometry():
    stats = sector_fit()
    c = cell.check()
    area = layout_area()
    check(
        abs(
            1.0e4 * (area["areas_m2"]["slot"] - area["areas_m2"]["vent"])
            - stats["window_removed_cm2"]
        )
        < 1e-6,
        "Opening area disagreement",
    )
    return {"octants": stats, "cell": c, "paper_before_tape_ink_glue": area}


def pdf_audit(path):
    import cv2
    import pymupdf as pdf

    cv2.setNumThreads(1)
    mm = 72 / 25.4
    with pdf.open(path) as file:
        check(
            len(file) == 20 and len(file.get_toc()) == 20,
            "Print batch or bookmarks incomplete",
        )
        rules = []
        for i, page in enumerate(file, 1):
            check(
                np.max(abs(np.array(page.rect[2:]) / mm - [297.0, 210.0])) < 0.001,
                "Page size",
            )
            for entry in page.get_text("blocks"):
                x, y, X, Y = entry[:4]
                check(
                    0 <= x < X <= page.rect.width and 0 <= y < Y <= page.rect.height,
                    "Text extends beyond paper",
                )
            if 5 <= i <= 18:
                count = 0
                expected = 70 if 14 <= i <= 16 else 100
                for draw in page.get_drawings():
                    for item in draw["items"]:
                        if item[0] != "l":
                            continue
                        _, a, b = item
                        if (
                            abs(a.y - b.y) < 0.1
                            and a.y / mm > 180
                            and abs((b.x - a.x) / mm - expected) < 0.01
                        ):
                            count += 1
                            rules.append(float((b.x - a.x) / mm))
                check(count == 1, f"Wrong scale bar page {i}")
        # Test all three calibration squares from an actual rendered page.
        dpi = 180
        data = file[17].get_pixmap(dpi=dpi, colorspace=pdf.csGRAY)
        img = np.frombuffer(data.samples, dtype=np.uint8).reshape(
            data.height, data.width
        )
        detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        )
        corners, ids, _ = detector.detectMarkers(img)
        check(ids is not None and set(ids.ravel()) == {7, 12, 19}, "Marker IDs")
        sizes = {
            int(k): float(
                np.mean(np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1)) * 25.4 / dpi
            )
            for k, v in zip(ids.ravel(), np.array(corners).reshape(-1, 4, 2))
        }
        check(
            max(abs(z - 36.0) for z in sizes.values()) < 0.25, "Measurement square size"
        )
        return {
            "A4_pages": len(file),
            "bars_mm": rules,
            "marker_raster_mm": sizes,
            "dpi": dpi,
        }


def glb_audit(folder):
    import trimesh

    counts = {}
    for name in ("slot", "vent", "separate"):
        obj = trimesh.load_scene(folder / ("AIR-A-P1-" + name + ".glb"))
        check(len(obj.geometry) == 42, "Bad visible part count")
        expected = physical.objects(name == "vent")
        check({x["name"] for x in expected} == set(obj.geometry), "Mesh set changed")
        delta = max(
            abs(x["area_mm2"] - obj.geometry[x["name"]].area * 1.0e6) for x in expected
        )
        check(delta < 0.02, "Export area mismatch")
        if name != "separate":
            check(
                np.allclose(
                    obj.extents, [0.27, 0.27, 2 * f.PT["P"][1] / 1000], atol=2.0e-7
                ),
                "Wrong scale",
            )
        counts[name] = {
            "pieces": len(obj.geometry),
            "max_area_error_mm2": delta,
            "size_mm_Y_up": (obj.extents * 1000).tolist(),
        }
    return counts


def run(pdf, folder):
    result = geometry()
    result["PDF"] = pdf_audit(pdf)
    result["glTF"] = glb_audit(folder / "views")
    (folder / "geometry.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Validated printed geometry, markers, paper area and 3D assembly")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument(
        "--pdf", type=Path, default=Path("output/pdf/AIR-A-P1-workshop.pdf")
    )
    cli.add_argument("--folder", type=Path, default=Path("output/bench/P1"))
    args = cli.parse_args()
    run(args.pdf, args.folder)
