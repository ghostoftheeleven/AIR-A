"""Printable P1 octants, relief cut-outs and fold validation in a flat plane."""

from dataclasses import dataclass
from itertools import combinations
from math import atan2, cos, sin, sqrt

import numpy as np
from shapely import Polygon

from motion.apertures import places

from . import folds as f

# Two pieces with four tabs for local seams and two tiny joins with internal tape.
# Same plate is used four times, a mirror with no cross-sector tabs four times.
CUT = ("KT", "DU", "HI", "di", "Ii", "hk")
JOINS = tuple(k for k in f.BACK if k not in CUT)
BEAD = (13, 14, 18, 19, 20, 21, 24, 25)
HULL = tuple(i for i in f.MAIN if i not in BEAD)
PIECES = (HULL, BEAD)
FLAPS = {"KT": 0, "DU": 10, "HI": 13, "di": 21}
PAIR = ("AK", "KN", "NS", "ES", "AP", "Pp", "pt", "km", "jk")
OCULUS = ("mn", "dn", "dt")
SEAMS = {k: str(i + 1) for i, k in enumerate((*CUT, *PAIR))}
SEAMS.update({k: "O" for k in OCULUS})
WINDOW = (1, 2, 9, 10)
PORT = {"HU": "face", "EU": "flank"}
DEPTH = 2 * f.PT["U"][2]
STRIP_FLAP = 1.5
COVER = {
    k: (
        places(side, 0, "idle")[3][0] * f.LENGTH[k],
        places(side, 0, "idle")[3][1] * f.LENGTH[k],
    )
    for k, side in PORT.items()
}
HOLE_FRACTION = 0.16
ANCHOR = f.PT["T"]


def transform(pts, mat=None, shift=None):
    if mat is None:
        mat = np.eye(2)
    if shift is None:
        shift = np.zeros(2)
    return {i: {k: mat @ p + shift for k, p in row.items()} for i, row in pts.items()}


def bounds(pts):
    allp = np.array([p for row in pts.values() for p in row.values()])
    return allp.min(axis=0), allp.max(axis=0)


def flat(group, angle):
    links = tuple(k for k in JOINS if f.BACK[k][0] in group)
    d = f.develop(links, min(group))
    if set(d) != set(group):
        raise ValueError("Check seam list")
    d = transform(d, f.rotation(np.radians(angle)))
    return transform(d, shift=-bounds(d)[0])


def axis(k):
    a, b = k
    [j] = np.flatnonzero((f.PT[a] == 0) & (f.PT[b] == 0))
    return int(j)


def fold_angle(i, k):
    if k in f.BACK:
        return f.crease(*f.BACK[k])
    [(_, a, b)] = f.USE[k]
    if k in OCULUS:
        v = np.array([0.0, 1.0, 0.0])
    elif k in PAIR:
        v = f.NOR[i].copy()
        v[axis(k)] *= -1
    else:
        raise ValueError("No hinge along an aperture")
    return atan2(f.unit(f.PT[b] - f.PT[a]) @ np.cross(f.NOR[i], v), f.NOR[i] @ v)


def outline(pts):
    for k, rows in f.USE.items():
        if k not in JOINS:
            for i, a, b in rows:
                if i in pts:
                    yield i, k, a, b


@dataclass(frozen=True)
class Flap:
    owner: int
    k: str
    a: str
    b: str
    dx: float
    w0: float
    w1: float
    inset: float

    @property
    def mate(self):
        return next((i for i, *_ in f.USE[self.k] if i != self.owner), self.owner)

    def xy(self, pts, target=False):
        i = self.mate if target else self.owner
        x, y = pts[i][self.a], pts[i][self.b]
        u = f.unit(y - x)
        v = np.array([u[1], -u[0]])
        # In a neighbouring mirror the same edge uses an identical face.
        if self.owner == self.mate and target:
            v *= -1
        return np.array(
            [
                x + u * self.inset,
                x + u * self.w0 + v * self.dx,
                y - u * self.w1 + v * self.dx,
                y - u * self.inset,
            ]
        )


def tab(pts, i, k, a, b):
    # Top edges meet at a common tip. Use only a central portion on very acute
    # triangles, reducing tab projection where the mating face tapers away.
    j = next((m for m, *_ in f.USE[k] if m != i), i)
    length = f.LENGTH[k]
    [c] = set(f.FACE[j]) - {a, b}
    p = f.PT[c] - f.PT[a]
    q = f.unit(f.PT[b] - f.PT[a]) @ p
    h = sqrt(max(0.0, p @ p - q * q))
    depth = 3.0 if length < 30 else 4.0
    inset = 0.6
    m0, m1 = max(1.0, q / h + 0.15), max(1.0, (length - q) / h + 0.15)
    for dx in np.arange(depth, 1.0, -0.25):
        if dx >= h - 0.3:
            continue
        side = 0.6
        w0, w1 = dx * m0 + side, dx * m1 + side
        if w0 + w1 > length - 3:
            continue
        t = Flap(i, k, a, b, dx, w0, w1, inset)
        poly = Polygon(t.xy(pts))
        if all(poly.intersection(f.facepoly(pts, j)).area < 1e-7 for j in pts):
            return t
    raise ValueError(f"No flap {k}")


def tabs(pts, full):
    out = []
    for i, k, a, b in outline(pts):
        if FLAPS.get(k) == i or k in PAIR and full:
            out.append(tab(pts, i, k, a, b))
    return out


def window(pts, i, frac=HOLE_FRACTION):
    if i not in WINDOW:
        raise ValueError("Panel with no auxiliary window")
    p = np.array([pts[i][k] for k in f.FACE[i]])
    return p.mean(0) + (p - p.mean(0)) * sqrt(frac)


def foldback(pts, root):
    """Fold a printed net using only its in-plane coordinates and hinge angles.

    Anchor the root triangle to the design, propagate rigid 3D rotations and
    translations, then compare every vertex (including all split vertices).
    """
    group = next(g for g in PIECES if root in g)
    joins = tuple(k for k in JOINS if f.BACK[k][0] in group)
    a, b, _ = f.FACE[root]
    e = f.unit(f.PT[b] - f.PT[a])
    u = f.unit(pts[root][b] - pts[root][a])
    mat = np.column_stack((e, np.cross(f.NOR[root], e))) @ np.array([u, [-u[1], u[0]]])
    tr = {root: (mat, f.PT[a] - mat @ pts[root][a])}
    for i, j, k in f.tree(joins, root):
        M, d = tr[i]
        [(_, a, b)] = [row for row in f.USE[k] if row[0] == i]
        u = M @ f.unit(pts[i][b] - pts[i][a])
        x, y, z = u
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        ang = fold_angle(i, k)
        turn = np.eye(3) + skew * sin(ang) + (skew @ skew) * (1 - cos(ang))
        tr[j] = turn @ M, M @ pts[i][a] + d - turn @ M @ pts[i][a]
    return {i: {k: M @ p + d for k, p in pts[i].items()} for i, (M, d) in tr.items()}


def glued_area(pts, flaps):
    """Reject spurious contact with panels, tabs and optional openings."""
    ps = [f.facepoly(pts, i) for i in pts] + [Polygon(t.xy(pts)) for t in flaps]
    largest = max(a.intersection(b).area for a, b in combinations(ps, 2))
    if largest > 1e-7:
        raise ValueError(f"Pattern overlap {largest:.6g}")
    bonded = [Polygon(t.xy(pts, True)) for t in flaps]
    for t, p in zip(flaps, bonded):
        if p.difference(f.facepoly(pts, t.mate)).area > 1e-7:
            raise ValueError(f"Overhang {t.k}")
        if (
            t.mate in WINDOW
            and p.intersection(Polygon(window(pts, t.mate))).area > 1e-7
        ):
            raise ValueError(f"Covered aperture {t.k}")
    for (a, ta), (b, tb) in combinations(zip(bonded, flaps), 2):
        if a.intersection(b).area > 1e-7:
            raise ValueError(f"Bond conflict {ta.k} {tb.k}")
    return float(sum(p.area for p in bonded))


def prepare():
    return flat(HULL, 55) | transform(flat(BEAD, 90), shift=np.array([232.0, 48.0]))


if __name__ == "__main__":
    d = prepare()
    print(COVER)
    print(
        "error",
        max(
            np.linalg.norm(p - f.PT[k])
            for g in PIECES
            for tri in foldback(d, min(g)).values()
            for k, p in tri.items()
        ),
    )
    for t in tabs(d, True):
        print(
            f"{t.k:>2} {t.owner:>2} {t.mate:>2} {t.dx:.1f} {Polygon(t.xy(d)).area:.2f} {np.degrees(fold_angle(t.owner, t.k)):.1f}"
        )
    print(glued_area(d, tabs(d, True)))
