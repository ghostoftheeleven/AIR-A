"""Develop and verify individual sectors, in mm at the size of the paper model.
All triangular patterns are CCW in a right-handed flat plane seen from outside.
The template designer mirrors sectors with odd determinant, before printing.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import atan2, cos, sin

import numpy as np
from shapely import Polygon

from research import shell as s

RATIO = 5
R = 5 * s.SPAN_CM / RATIO
PT = {k: np.array(v) * R for k, v in s.vertices().items()}
_INDEX = {tuple(v): k for k, v in s.vertices().items()}
CELLS = [
    (name, "".join(_INDEX[v] for v in face))
    for name, *face in s.triangles()
    if np.mean(face, axis=0).min() > 0 and name not in ("front_slot", "side_slot")
]
ROLE, FACE = zip(*CELLS)
OUTER = tuple(
    i for i, role in enumerate(ROLE) if role in {"crown", "back", "top", "wing", "side"}
)
RIM = tuple(i for i, role in enumerate(ROLE) if role in {"bezel", "return", "socket"})
MAIN = OUTER + RIM
EYE = tuple(i for i, role in enumerate(ROLE) if role == "glass")


def unit(p):
    return p / np.linalg.norm(p)


def normal(points):
    a, b, c = points
    return unit(np.cross(b - a, c - a))


def pairs(keys):
    return tuple(zip(keys, keys[1:] + keys[:1]))


def face3(i):
    return np.array([PT[k] for k in FACE[i]])


def edges(fig=MAIN):
    use = defaultdict(list)
    for i in fig:
        for a, b in pairs(FACE[i]):
            key = "".join(sorted((a, b)))
            use[key].append((i, a, b))
    return dict(use)


USE = edges()
JOINS = {tuple(sorted(q[0] for q in v)): k for k, v in USE.items() if len(v) == 2}
BACK = {k: p for p, k in JOINS.items()}
NOR = tuple(normal(face3(i)) for i in range(len(FACE)))
LENGTH = {k: float(np.linalg.norm(PT[k[0]] - PT[k[1]])) for k in USE}


def crease(i, j):
    """Signed rotation, positive for a ridge as seen on the printed surface."""
    key = JOINS[tuple(sorted((i, j)))]
    [(_, a, b)] = [row for row in USE[key] if row[0] == i]
    e = unit(PT[b] - PT[a])
    return atan2(float(e @ np.cross(NOR[i], NOR[j])), float(NOR[i] @ NOR[j]))


@lru_cache(None)
def local(i, a, b):
    # The same operation also works on the other side of a crease.
    idx = FACE[i]
    [c] = set(idx) - {a, b}
    p = unit(PT[b] - PT[a])
    q = np.cross(NOR[i], p)
    v = PT[c] - PT[a]
    return c, float(v @ p), float(v @ q)


def extend(i, a, b, x, y):
    c, w, h = local(i, a, b)
    u = unit(y - x)
    return {a: x, b: y, c: x + u * w + np.array([-u[1], u[0]]) * h}


def tree(joins, root):
    children = defaultdict(list)
    for key in joins:
        i, j = BACK[key]
        children[i].append((j, key))
        children[j].append((i, key))
    visited = {root}
    todo = [root]
    while todo:
        i = todo.pop()
        for j, key in children[i]:
            if j in visited:
                continue
            visited.add(j)
            todo.append(j)
            yield i, j, key
    if len(visited) != len(joins) + 1:
        raise ValueError("Forest or non-developable cycle")


def develop(joins, root=4):
    a, b = FACE[root][:2]
    pts = {
        root: extend(
            root, a, b, np.zeros(2), np.array([np.linalg.norm(PT[a] - PT[b]), 0.0])
        )
    }
    for i, j, key in tree(joins, root):
        a, b = key
        pts[j] = extend(j, a, b, pts[i][a], pts[i][b])
    return pts


def facepoly(pts, i):
    return Polygon([pts[i][v] for v in FACE[i]])


def check(pts, tol=1.0e-7):
    polygons = [facepoly(pts, i) for i in pts]
    return all(a.intersection(b).area < tol for a, b in combinations(polygons, 2))


def rotation(ang):
    return np.array([[cos(ang), -sin(ang)], [sin(ang), cos(ang)]])


def fits(pts, w=276, h=171):
    coords = np.stack([x for face in pts.values() for x in face.values()])
    # 0.5 degree resolution sufficient here. Final layout is validated exactly.
    t = np.arange(360) * np.pi / 360
    v = coords[:, 0:1] * np.cos(t) - coords[:, 1:2] * np.sin(t)
    span = np.ptp(v, axis=0)
    size = np.stack((span, np.roll(span, -180)), axis=1)
    scale = np.max(size / [w, h], axis=1)
    i = np.argmin(scale)
    return float(scale[i]), float(np.degrees(t[i])), size[i]


def options(fig):
    """Developer utility. The chosen net is fixed below for repeatability."""
    import networkx as nx

    g = nx.Graph()
    g.add_nodes_from(fig)
    g.add_edges_from([p for p in JOINS if set(p) <= set(fig)])
    for links in nx.SpanningTreeIterator(g):
        yield tuple(JOINS[tuple(sorted(p))] for p in links.edges)


def scan(fig=MAIN):
    pool = {JOINS[p] for p in JOINS if set(p) <= set(fig)}
    out = []
    n = 0
    for joins in options(fig):
        n += 1
        pts = develop(joins, fig[0])
        score, ang, size = fits(pts)
        if score > 1.3:
            continue
        if check(pts):
            missing = tuple(sorted(pool - set(joins)))
            out.append(
                (
                    round(score, 4),
                    round(sum(LENGTH[k] for k in missing), 2),
                    missing,
                    ang,
                    size,
                )
            )
    print(len(out), "valid of", n)
    for x in sorted(out)[:5]:
        print(x)
    for x in sorted(out, key=lambda v: v[1] + max(0, v[0] - 0.96) * 1e3)[:5]:
        print(x)


if __name__ == "__main__":
    for key, pair in JOINS.items():
        print(key, pair, round(np.degrees(crease(*key)), 2))
    for group in (OUTER, RIM, MAIN):
        scan(group)
