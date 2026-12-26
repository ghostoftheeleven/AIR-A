"""Left- and right-handed plates of the decorative skin."""

import numpy as np
from shapely import Point, Polygon

from prototype import paper as P

from . import folds as f
from . import pattern as p
from .ink import (
    CUT,
    ICE,
    MARK,
    MILD,
    PALETTE,
    TAG,
    fold,
    line,
    lower,
    mark,
    note_edge,
    style,
    titles,
)


def place_number(b, pts, i, k, v, w, avoid):
    """Find a readable mark fully on paper, off the removable inserts."""
    poly = f.facepoly(pts, i)
    if i in p.WINDOW:
        poly = poly.difference(Polygon(p.window(pts, i)))
    r = 1.58 if len(p.SEAMS[k]) == 1 else 1.94
    u = f.unit(w - v)
    n = np.array([-u[1], u[0]])
    if (np.asarray(poly.centroid.coords[0]) - v) @ n < 0:
        n = -n
    for step in (r + 0.55, r + 1.5, r + 2.25, r + 3.1, r + 5.25, r + 7.5):
        for fraction in (0.5, 0.61, 0.39, 0.72, 0.28, 0.8, 0.2, 0.91, 0.09):
            q = v + (w - v) * fraction + n * step
            if poly.contains(Point(q).buffer(r + 0.13)) and all(
                np.linalg.norm(q - c) > r + d + 0.4 for c, d in avoid
            ):
                mark(b, q, p.SEAMS[k], P.WHITE, P.MUTED, r)
                avoid.append((q, r))
                return
    raise ValueError(f"No place for {k} on {i}")


def layout(sign):
    pts0 = p.prepare()
    mat = np.array([[1.0, 0.0], [0.0, -sign]])
    shift = np.array([12.0, 185.6 if sign > 0 else 24.7])
    pts = p.transform(pts0, mat, shift)
    ts = p.tabs(pts0, sign > 0)
    return pts, {t.k: t.xy(pts0) @ mat.T + shift for t in ts}


def sector(b, sign, index):
    full = sign > 0
    letter = "A" if full else "B"
    title = f"{letter}{index + 1}   ·   " + locations(sign)[index]
    titles(
        b,
        title,
        "СЕКТОР   /   " + title.upper(),
        "Печатная сторона снаружи    ·    Ориентиры даны со стороны переднего глаза",
    )
    lower(b)
    pts, ts = layout(sign)
    for i in pts:
        b.path([pts[i][k] for k in f.FACE[i]], PALETTE[f.ROLE[i]], None)
    for i in p.WINDOW:
        polygon = p.window(pts, i)
        for a1, b1 in zip(polygon, np.roll(polygon, -1, axis=0)):
            line(b, a1, b1, *style(3))
    # Printed cues on the outer facets take the place of stickers.
    for i, edge in ((4, "PT"), (6, "DI")):
        x, y = [pts[i][k] for k in edge]
        center = np.mean(list(pts[i].values()), axis=0)
        q = x * 0.47 + y * 0.53
        normal = np.array([1.0, -1.0]) * f.unit(y - x)[::-1]
        q = q + normal * np.sign((center - q) @ normal) * 3.2
        line(b, q - f.unit(y - x) * 8, q + f.unit(y - x) * 8, "#344654", 1.24)
    tint = {"socket", "return", "bezel"}
    for k in p.JOINS:
        [(i, a1, b1), _] = f.USE[k]
        fold(b, pts[i][a1], pts[i][b1], p.fold_angle(i, k), f.ROLE[i] in tint)
    avoid = []
    for i, k, a1, b1 in p.outline(pts):
        aa, bb = pts[i][a1], pts[i][b1]
        if k in ts and (k in p.PAIR or p.FLAPS[k] == i):
            v, w, x, y = ts[k]
            b.path([v, w, x, y], ICE, None)
            line(b, aa, v)
            line(b, y, bb)
            b.path([v, w, x, y], None, CUT, 0.18, False)
            a = p.fold_angle(i, k)
            if abs(a) < 1.0e-6:
                line(b, v, y, MILD, 0.13, [0.6, 1.0])
            else:
                fold(b, v, y, a)
            center = np.mean([v, w, x, y], axis=0)
            note_edge(b, center - (y - v), center + (y - v), p.SEAMS[k], 6.35, TAG)
        else:
            line(b, aa, bb, *style(0))
            if k in p.SEAMS:
                if k in ("hk", "Ii"):
                    line(b, aa, bb, MARK, 0.38)
                    if i != 18:
                        place_number(b, pts, i, k, aa, bb, avoid)
                elif k in p.OCULUS:
                    if k != "mn":
                        place_number(b, pts, i, k, aa, bb, avoid)
                else:
                    place_number(b, pts, i, k, aa, bb, avoid)
        if k in p.COVER:
            u, v = [pts[i][key] for key in k]
            tangent = f.unit(v - u)
            perp = np.array([-tangent[1], tangent[0]])
            centroid = np.mean(list(pts[i].values()), axis=0)
            perp = perp * np.sign(perp @ (centroid - u))
            for z in p.COVER[k]:
                point = u + z * tangent
                line(b, point, point + 1.72 * perp, TAG, 0.41)
            start, stop = [u + z * tangent for z in p.COVER[k]]
            line(b, start + 0.51 * perp, stop + 0.51 * perp, TAG, 0.24)
    b.disk(*pts[0]["T"], 0.93, None, TAG, 0.28)
    b.disk(*pts[0]["T"], 0.28, MARK, None)
    b.label(265, 35.6, letter + str(index + 1), 22.0, "K", TAG, "c")
    for j, key in enumerate(["Поперечина", "по бирюзовым", "отметкам"]):
        b.label(264, 153 + j * 4, key, 8.0, "M", P.MUTED, "c")
    b.line(255, 144.5, 273, 144.5, TAG, 0.4)
    for x in (255, 273):
        b.line(x, 142.8, x, 146.2, TAG, 0.34)


def locations(sign):
    return (
        [
            "спереди слева вверху",
            "сзади справа вверху",
            "спереди справа внизу",
            "сзади слева внизу",
        ]
        if sign > 0
        else [
            "спереди справа вверху",
            "сзади слева вверху",
            "спереди слева внизу",
            "сзади справа внизу",
        ]
    )
