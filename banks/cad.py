"""B1.4 nominal solids, stencils and cross-checks. No machine control."""

import csv
import json
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq
import ezdxf
import numpy as np
import trimesh as tr

from prototype import fit
from prototype import layout as b
from prototype import parts as p
from prototype.manufacture import print_pose, verify_step

from .layout import (
    GASKETS,
    LABEL,
    PLATES,
    ROOT,
    SIZE,
    datum,
    gasket,
    screen,
    sheet_table,
)


def plate(code):
    spec = screen(code)
    a = spec.profile
    part = p.xy_frame(a.width, a.height, 0, a.length)
    tools = []
    for j, (lo, hi) in enumerate(spec.bank.intervals):
        for k in range(a.count):
            wire = p.passage_wire(a, k, float(lo))
            tool = cq.Solid.extrudeLinear(wire, [], (float(hi - lo), 0, 0))
            if spec.bank.signs[j] < 0:
                tool = tool.mirror("XY")
            tools.append(tool)
    part = part.cut(*tools)
    if spec.axes:
        part = p.drill(part, spec.axes, b.HOLE, -1, a.length + 1)
    part = p.single(part.clean())
    if abs(part.Volume() - spec.solid_mm3) > 1.0e-3:
        raise ValueError(f"{code} incorrect passage volume")
    # Every distinct lane has an end material lip. Check both lips and
    # interiors independently of the sign used when extruding the solids.
    for j, u in enumerate(spec.centre):
        for t in (0.2, a.length * 0.5, a.length - 0.2):
            for k in (0, a.count - 1):
                lo, hi = spec.slot(j, t, k)
                for z, must_fill in (
                    (lo - 0.35, True),
                    (0.5 * (lo + hi), False),
                    (hi + 0.35, True),
                ):
                    if part.isInside((float(u), t, z)) != must_fill:
                        raise ValueError(f"Bad slot {code} {j} {t} {k} {z}")
    return part


def sheet(code):
    y = SIZE.length
    wire = cq.Wire.makePolygon([(x, y, z) for x, z in datum()], close=True)
    stock = cq.Solid.extrudeLinear(wire, [], (0, b.SPACER, 0))
    zones = [
        p.box(
            float(lo), float(hi), y - 1, SIZE.seal + 1, -b.ACTIVE_H / 2, b.ACTIVE_H / 2
        )
        for lo, hi in gasket(code)
    ]
    body = stock.cut(*zones)
    return p.single(p.drill(body, b.AXES, b.HOLE, y - 1, SIZE.seal + 1))


def drawing(root, code):
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    layout = doc.modelspace()
    w, h = b.FRAME_W, b.FRAME_H
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w + 4}mm" height="{h + 4}mm" viewBox="-2 -2 {w + 4} {h + 4}">',
        f"<title>AIR-A · {code} · 1:1 · вид снаружи</title>",
        '<g fill="none" stroke="#151c26" stroke-width="0.15">',
    ]

    def loop(pts):
        layout.add_lwpolyline([(x + w / 2, z + h / 2) for x, z in pts], close=True)
        pairs = " ".join(f"{x + w / 2:.6f},{h / 2 - z:.6f}" for x, z in pts)
        svg.append(f'<polygon points="{pairs}"/>')

    loop(datum())
    h2 = b.ACTIVE_H / 2
    for lo, hi in gasket(code):
        loop(((lo, -h2), (hi, -h2), (hi, h2), (lo, h2)))
    for x, z in b.AXES:
        layout.add_circle((x + w / 2, z + h / 2), b.HOLE / 2)
        svg.append(
            f'<circle cx="{x + w / 2:.3f}" cy="{h / 2 - z:.3f}" r="{b.HOLE / 2}"/>'
        )
    svg += ["</g>", "</svg>", ""]
    (root / (code + ".svg")).write_text("\n".join(svg), encoding="utf-8")
    target = root / (code + ".dxf")
    doc.saveas(target)
    art = ezdxf.readfile(target)
    loops = list(art.modelspace().query("LWPOLYLINE"))
    if (
        art.units != ezdxf.units.MM
        or len(loops) != 1 + len(gasket(code))
        or len(art.modelspace().query("CIRCLE")) != 4
        or not all(row.closed for row in loops)
    ):
        raise ValueError("DXF mismatch")


def save_part(root, code, part, comparison=None):
    target = root / "step" / (code + ".step")
    cq.exporters.export(part, str(target))
    vol = verify_step(target, 1)
    exact = part.Volume()
    if abs(vol / exact - 1) > 5e-5:
        raise ValueError("STEP mismatch")
    row = {
        "code": code,
        "solid_cm3": round(exact * 0.001, 4),
        "step_delta_pct": round(100 * (vol / exact - 1), 6),
    }
    if code in GASKETS:
        drawing(root / "cut", code)
        fit.manifold(fit.triangulate(part))
        return row
    from .mesh import compare

    with TemporaryDirectory(prefix="air_a_tess_") as temp:
        raw = Path(temp) / (code + ".stl")
        ok = print_pose(code, part).exportStl(
            str(raw),
            tolerance=0.014,
            angularTolerance=0.045,
            relative=False,
            parallel=False,
        )
        if not ok:
            raise ValueError("OCC tessellation failed")
        result = compare(root, code, raw)
        if comparison is not None:
            comparison.append(result)
    return print_record(root, row, exact)


def print_record(root, row, exact):
    code = row["code"]
    path = root / "stl" / (code + ".stl")
    mesh = tr.load_mesh(path)
    spec = screen(code)
    a = spec.profile
    if (
        not mesh.is_volume
        or mesh.body_count != 1
        or abs(mesh.volume / exact - 1) > 0.001
        or abs(mesh.bounds[0, 2]) > 0.005
        or not np.allclose(mesh.extents, [a.width, a.height, a.length], atol=0.005)
    ):
        raise ValueError("STL mismatch")
    fit.manifold(mesh)
    over = (mesh.face_normals[:, 2] < -np.sqrt(0.5) - 1e-6) & (
        mesh.triangles_center[:, 2] > 0.05
    )
    return dict(
        **row,
        description=LABEL[code],
        free_mm2=round(spec.free_mm2, 2),
        **{
            f"bed_{i}_mm": round(float(j), 3)
            for i, j in zip("xyz", mesh.extents, strict=True)
        },
        facets=len(mesh.faces),
        overhang_cm2=round(float(mesh.area_faces[over].sum() / 100), 3),
        watertight=mesh.is_watertight,
        stl_delta_pct=round(100 * (mesh.volume / exact - 1), 6),
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def loaded(root, code):
    return p.single(cq.importers.importStep(str(root / "step" / f"{code}.step")).val())


def station(baseplate, root, platecode, selector):
    """Only two parts of the B1.3 assembly change, both at the flank."""
    if platecode not in PLATES or platecode == "T3":
        raise ValueError("Installation plate")
    if selector != "G1" and (selector not in GASKETS or selector[1] != platecode[1]):
        raise ValueError("Wrong selector")
    end = SIZE.port("flank")
    use = {"B_cassette": platecode}
    if selector != "G1":
        use["B_gasket"] = selector
    return [
        replace(
            item,
            code=use[item.name],
            solid=p.port_install(end, loaded(root, use[item.name])),
        )
        if item.name in use
        else item
        for item in baseplate
    ]


def scenes(root, name, parts, delta, step=False):
    model = cq.Assembly(name=name)
    raw = tr.Scene()
    rows = []
    for item in parts:
        rgb = b.PALETTE[item.material]
        if item.name == "B_cassette":
            rgb = (49, 82, 101)
        if item.name == "B_gasket":
            rgb = (233, 157, 54)
        if item.name == "B_mask":
            rgb = (211, 218, 219)
        model.add(item.solid, name=item.name, color=cq.Color(*(x / 255 for x in rgb)))
        mesh = fit.triangulate(item.solid)
        mesh.visual = tr.visual.TextureVisuals(
            material=tr.visual.material.PBRMaterial(
                name=item.name,
                baseColorFactor=list(rgb) + [255],
                metallicFactor=0.45 if item.material in ("steel", "brass") else 0.03,
                roughnessFactor=0.45,
            )
        )
        pos = np.array(delta.get(item.name, (0.0, 0.0, 0.0)))
        mesh.apply_translation(pos)
        mesh.apply_transform(
            np.array(
                [[0.001, 0, 0, 0], [0, 0, 0.001, 0], [0, -0.001, 0, 0], [0, 0, 0, 1]]
            )
        )
        raw.add_geometry(mesh, geom_name=item.name, node_name=item.name)
        rows.append(
            {
                "name": item.name,
                "code": item.code,
                "offset_mm": pos.tolist(),
                "color": rgb,
            }
        )
    target = root / (name + ".glb")
    raw.export(str(target))
    copy = tr.load_scene(target)
    if len(copy.geometry) != len(parts) or not np.allclose(
        raw.bounds, copy.bounds, atol=1.0e-6
    ):
        raise ValueError("GLB mismatch")
    if step:
        file = root / (name + ".step")
        model.export(str(file))
        read = verify_step(file, len(parts))
        if abs(read / sum(item.solid.Volume() for item in parts) - 1) > 5e-5:
            raise ValueError("Bad assembly STEP")
    (root / (name + ".json")).write_text(json.dumps(rows, indent=1) + "\n")


def assemblies(root):
    base = p.assembly(SIZE, opening=b.MASKS[1])
    results = {}
    for platecode, selector in [
        ("Q4", "G4P"),
        ("Q4", "G4M"),
        ("Q4", "G4N"),
        ("Q4U", "G1"),
        ("S4", "G4P"),
        ("S0", "G1"),
        ("Q5", "G5N"),
        ("Q8", "G8N"),
    ]:
        kit = station(base, root, platecode, selector)
        key = platecode + "-" + selector
        results[key] = fit.interference(kit)
        print(key, results[key], flush=True)
        if key == "Q4-G4P":
            scenes(root, "AIR-A-B1.4", kit, {}, True)
    (root / "fit.json").write_text(json.dumps(results, indent=2) + "\n")
    display = [
        p.Part("B_gasket", loaded(root, "G4P"), "mask", "local", "G4P"),
        p.Part("B_cassette", loaded(root, "Q4"), "screen", "local", "Q4"),
        p.Part("B_mask", p.mask(b.MASKS[1]), "mask", "local", "M848"),
    ]
    scenes(
        root,
        "Q4-G4P",
        display,
        {"B_gasket": [0.0, 50.0, 0.0], "B_mask": [0.0, -60.0, 0.0]},
    )
    for code in ("T3", "Q4", "Q5", "Q8"):
        scenes(
            root,
            code,
            [p.Part("B_cassette", loaded(root, code), "screen", "local", code)],
            {},
        )


def generate(root):
    for folder in ("step", "cut", "stl"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    rows = []
    comparison = []
    for code in PLATES:
        rows.append(save_part(root, code, plate(code), comparison))
        print(code, rows[-1]["solid_cm3"], "cm³", flush=True)
    write_csv(root / "prints.csv", rows)
    write_csv(root / "tessellation.csv", comparison)
    sheets = []
    for code, stats in zip(GASKETS, sheet_table(), strict=True):
        sheets.append(
            dict(
                **stats,
                **{
                    k: v
                    for k, v in save_part(root, code, sheet(code)).items()
                    if k != "code"
                },
            )
        )
    write_csv(root / "stencils.csv", sheets)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--mode", choices=["all", "parts", "assembly"], default="all")
    args = cli.parse_args()
    if args.mode != "assembly":
        generate(args.root)
    if args.mode != "parts":
        assemblies(args.root)
