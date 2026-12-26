"""Unfold / refold audit and an exact static description for the P1 render.

The PDF templates supply the actual print on the model. The exposed skins have
zero thickness. Glue, tape, thread and turned-under tabs are not rendered.
"""

import json
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from motion import apertures
from prototype import paper

from . import cell, octants, plates
from . import folds as f
from . import pattern as p

ORDER = {
    "A1": (-1, -1, 1),
    "A2": (1, 1, 1),
    "A3": (1, -1, -1),
    "A4": (-1, 1, -1),
    "B1": (1, -1, 1),
    "B2": (-1, 1, 1),
    "B3": (-1, -1, -1),
    "B4": (1, 1, -1),
}


def patch(q):
    return np.array(q)[[[0, 1, 2], [0, 2, 3]]]


def scene(name, objects, image, tri, uv, offset=(0.0, 0.0, 0.0), kind="outer", side=0):
    tri = np.asarray(tri)
    uv = np.asarray(uv)
    if uv.shape != tri.shape[:-1] + (2,) or not np.isfinite(uv).all():
        raise ValueError(f"{name} cannot be mapped")
    # UV triangle isometry ensures a printable shape without stretch.
    lens = lambda d: np.linalg.norm(d - np.roll(d, 1, axis=1), axis=2)
    err = float(np.abs(lens(tri) - lens(uv)).max())
    if err > 1.0e-6:
        raise ValueError(f"{name} stretched by {err}")
    x, y, z = np.split(tri, 3, axis=1)
    area = 0.5 * float(np.linalg.norm(np.cross(y - x, z - x), axis=-1).sum())
    if np.min(uv) < 0 or (np.max(uv, axis=(0, 1)) > [paper.W, paper.H]).any():
        raise ValueError(f"{name} exceeds page")
    objects.append(
        {
            "name": name,
            "page": image,
            "part": kind,
            "shift": [float(x) for x in offset],
            "side": side,
            "vertices": tri.tolist(),
            "print_mm": uv.tolist(),
            "error_mm": err,
            "area_mm2": area,
        }
    )


def wall(objs, vent):
    for name, sign in ORDER.items():
        parity = int(np.prod(sign))
        layout, _ = octants.layout(parity)
        for group, idx in ((p.HULL, "panel"), (p.BEAD, "rim")):
            tri = []
            uv = []
            for i in group:
                v = f.face3(i) * sign
                t = np.stack([layout[i][k] for k in f.FACE[i]])
                if parity < 0:
                    v, t = v[::-1], t[::-1]
                frac = p.HOLE_FRACTION if vent and i in p.WINDOW else 0
                tri.extend(apertures.rim(v, frac))
                uv.extend(apertures.rim(t, frac))
            scene(
                name + "_" + idx,
                objs,
                name[0],
                tri,
                uv,
                [0, 0, sign[2] * 118],
                idx,
                sign[2],
            )
    for key in p.PORT:
        a, b = [f.PT[v] for v in key]
        lo, hi = p.COVER[key]
        u = f.unit(b - a)
        x, y = a + u * lo, a + u * hi
        h = np.array([0.0, 0.0, p.DEPTH])
        v = patch([x, y, y - h, x - h])
        t = patch([[0, 0], [hi - lo, 0], [hi - lo, p.DEPTH], [0, p.DEPTH]]) + [13, 46]
        for j, (sx, sy) in enumerate(product((-1, 1), repeat=2)):
            q = v * [sx, sy, 1]
            if f.normal(q[0]) @ q[0].mean(axis=0) < 0:
                q = q[:, ::-1]
                uv = t[:, ::-1]
            else:
                uv = t
            scene(
                f"strip_{key}_{j + 1}",
                objs,
                "bridge",
                q,
                uv,
                [sx * 14, sy * 8, 0],
                "strip",
            )


def lens(objs):
    for sy, (cx, code) in zip((-1, 1), ((55, "front"), (148, "back"))):
        t = []
        tex = []
        for sx, sz in product((1, -1), repeat=2):
            for i in f.EYE:
                q = f.face3(i) * [sx, sy, sz]
                if sx * sy * sz < 0:
                    q = q[::-1]
                t.append(q)
                tex.append(q[:, [0, 2]] * [-sy, -1] + [cx, 63])
        scene(code + "_lens", objs, "optics", t, tex, [0, sy * 97, 0], "eye", sy)


def volume(objs):
    t = cell.shape().reshape(12, 14, 3, 3)
    for i in range(12):
        out = []
        for j in range(6):
            a, c = cell.ENDS[j : j + 2]
            b = a * [1, -1]
            d = c * [1, -1]
            out.extend([[b, a, d], [a, c, d]])
        tex = np.array(out) + [13, 40.5 + 46 * (i % 4)]
        scene(
            f"gore_{i + 1:02d}", objs, "gore" + str(i // 4), t[i, :12], tex, kind="cell"
        )
    for sy, i, cx, sign in ((1, 12, 130, "back"), (-1, 13, 48, "front")):
        v = t[:, i]
        tex = v[:, :, [0, 2]] * [-sy, -1] + [cx, 150]
        scene(sign + "_cap", objs, "optics", v, tex, kind="cell")
        y0 = cell.LATS[0]
        u = np.arange(7) * np.pi / 3
        low = np.stack(
            [cell.HEX * np.cos(u), y0 * np.ones_like(u), cell.HEX * np.sin(u)], axis=1
        )
        high = low + [0, cell.TUBE, 0]
        low[:, 1] *= sy
        high[:, 1] *= sy
        q = []
        uv = []
        for j in range(6):
            a = patch([low[j], low[j + 1], high[j + 1], high[j]])
            b = patch(
                [
                    [j * cell.HEX, 0],
                    [(j + 1) * cell.HEX, 0],
                    [(j + 1) * cell.HEX, cell.TUBE],
                    [j * cell.HEX, cell.TUBE],
                ]
            ) + [179.6, 119]
            if f.normal(a[0]) @ a[0].mean(axis=0) < 0:
                a, b = a[:, ::-1], b[:, ::-1]
            q.extend(a)
            uv.extend(b)
        scene(sign + "_tube", objs, "optics", q, uv, [0, sy * 43, 0], "tube", sy)


def objects(vent=False):
    items = []
    wall(items, vent)
    lens(items)
    volume(items)
    return items


def draw(out):
    import pymupdf as pdf

    out.mkdir(exist_ok=True, parents=True)
    names = ["A", "B", "optics", "gore0", "gore1", "gore2", "bridge"]
    path = out / "plates.pdf"
    b = paper.Sheet(path, len(names), "AIR-A / P1")
    for parity in (1, -1):
        octants.sector(b, parity, 0)
    plates.optics(b)
    for j in range(3):
        plates.gore_sheet(b, j)
    plates.bridges(b)
    b.save()
    with pdf.open(path) as file:
        for i, k in enumerate(names):
            # Square pixels. Edge rounding is adjusted when generating UVs.
            file[i].get_pixmap(dpi=168).save(out / (k + ".png"))
    for vent, name in ((False, "slot"), (True, "vent")):
        obs = objects(vent)
        (out / (name + ".json")).write_text(json.dumps(obs, allow_nan=False))
        print(name, len(obs), "pieces. max stretch", max(x["error_mm"] for x in obs))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    draw(cli.parse_args().out)
