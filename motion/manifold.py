"""Installed 6-axis tests with a common plenum per sector.

Compare three empirically distinct settings (port A only, port B only,
both open) and off. Available states are assumed to be their convex hull.
This interpolation/fast dithering assumption is itself an experiment, not
a consequence of having measured the endpoints. All sectors may differ.
"""

from dataclasses import dataclass
from itertools import product
from math import isfinite

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from .continuous import Windows
from .reversal_path import Lap
from .wrench import Split


class Manifold:
    """Gauge of ∑ conv(0,Vi1,..,Vik) for one given set of active corners.

    Facets are enumerated by a 6-D hull of the Cartesian product's image.
    Recalculate the offset by support addition to avoid dependence on
    Qhull's choice of triangulation. Check independently by LP.
    """

    def __init__(self, states):
        v = np.asarray(states, float)
        if (
            v.ndim != 3
            or v.shape[0] not in (3, 4)
            or v.shape[1] not in (2, 3)
            or v.shape[2] != 6
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected 3-4 active corners, 2 or 3 settings in 6D")
        self.v = v
        n, k, _ = v.shape
        self.matrix = v.reshape(-1, 6).T
        if np.linalg.cond(self.matrix) > 1.0e6:
            raise ValueError("Uncontrollable or ill-conditioned arrangement")
        p = np.concatenate([np.zeros((n, 1, 6)), v], axis=1)
        ix = np.array(list(product(range(k + 1), repeat=n)))
        z = p[np.arange(n), ix].sum(axis=1)
        # Nonzero dimensions of different physical units. Balance scales
        # only for hull arithmetic and collapse duplicated plane normals.
        scale = np.max(abs(z), axis=0)
        q = ConvexHull(z / scale)
        y = q.equations[:, :6] / scale
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        _, idx = np.unique(y.round(10), axis=0, return_index=True)
        self.y = y[idx]
        self.h = np.maximum(
            0, (self.y @ self.matrix).reshape(len(idx), n, k).max(axis=2)
        ).sum(axis=1)
        if np.any(
            np.abs(
                -q.equations[idx, 6]
                / np.linalg.norm(q.equations[idx, :6] / scale, axis=1)
                - self.h
            )
            > 5.0e-9
        ):
            raise ArithmeticError("Inconsistent supporting hyperplane")
        good = self.h > np.max(self.h) * 1.0e-10
        self.cone = self.y[~good]
        self.bounds = self.y[good] / self.h[good, None]
        self.groups = np.repeat(np.eye(n), k, axis=1)

    def cost(self, w):
        goal = np.asarray(w, float)
        if goal.shape != (6,) or not np.isfinite(goal).all():
            raise ValueError("Check wrench")
        if np.max(self.cone @ goal, initial=0.0) > 1.0e-10:
            return np.inf
        return float(np.max(self.bounds @ goal, initial=0.0))

    def solve(self, w):
        n, k, _ = self.v.shape
        val = linprog(
            np.r_[np.zeros(k * n), 1.0],
            A_eq=np.c_[self.matrix, np.zeros(6)],
            b_eq=w,
            A_ub=np.c_[self.groups, -np.ones(n)],
            b_ub=np.zeros(n),
            bounds=(0, None),
            method="highs",
            options={
                "primal_feasibility_tolerance": 1.0e-9,
                "dual_feasibility_tolerance": 1.0e-9,
            },
        )
        if val.status == 2:
            return np.inf, None
        if not val.success:
            raise ArithmeticError(val.message)
        return val.fun, val.x[:-1].reshape(n, k)

    def checked(self, w):
        p, q = self.solve(w)
        if not np.isclose(p, self.cost(w), rtol=5.0e-8, atol=5.0e-9):
            raise ArithmeticError(f"LP/hull mismatch {p} vs {self.cost(w)}")
        return q

    def entire(self, lap):
        """Maximum over a ramped lap when the active set never changes."""
        return envelope(lap, self.bounds, self.cone)


def peaks(lap, rows):
    from .continuous import critical, wave

    a, b, c = lap.coefficients(rows)
    high = np.maximum(c, a + c)
    for v in (b, -b):
        high = np.maximum(high, wave(critical(a, v), a, v, c))
    return high


def envelope(lap, bounds, cone):
    if len(cone) and peaks(lap, cone).max() > 1.0e-10:
        return np.inf
    return float(peaks(lap, bounds).max(initial=0.0))


def full_test(cap, lap, error):
    """Conservative sufficient support test at exactly the logged drive limit.

    For each corner take worst Euclidean force and moment errors over all
    measured states. A Minkowski sum of error balls then encloses changes in
    the combined wrench for every feasible choice of convex weights.
    W + E in the nominal body implies W in every perturbed body by support
    subtraction in *all* directions. Adaptation is allowed after identification.
    A negative result carries no converse statement.
    """
    errors = np.asarray(error, float)
    if (
        errors.shape != (len(cap.v), 2)
        or np.any(errors < 0)
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Check error bounds for the active corners")
    ef, em = errors.sum(axis=0)
    pad = ef * np.linalg.norm(cap.y[:, :3], axis=1) + em * np.linalg.norm(
        cap.y[:, 3:], axis=1
    )
    required = peaks(lap, cap.y)
    slack = cap.h - required - pad
    j = np.argmin(slack)
    return {
        "sufficient": bool(slack[j] >= 0),
        "limiting_normal": cap.y[j].tolist(),
        "support": float(cap.h[j]),
        "goal": float(required[j]),
        "error": float(pad[j]),
        "margin": float(slack[j]),
    }


@dataclass(frozen=True)
class Graph:
    select: np.ndarray
    maps: tuple


def topology(v):
    """16 possible port selections, 32 single-corner off phases."""
    v = np.asarray(v, float)
    if v.ndim != 4 or v.shape[:2] != (2, 4):
        raise ValueError("Two tested polarities per sector required")
    modes = np.array(list(product((False, True), repeat=4)))
    panels = v[modes.astype(int), np.arange(4)]
    nodes = Graph(modes, tuple(Manifold(k) for k in panels))
    edges = []
    for i, mode in enumerate(modes):
        for j in np.flatnonzero(~mode):
            target = i ^ (1 << (3 - int(j)))
            edges.append((i, target, int(j), Manifold(np.delete(panels[i], j, axis=0))))
    return nodes, edges


def ideal(tilt=20.0, fraction=1.0, reverse=0.6, dual=1.0, single=1.0):
    """Constructed settings relative to an assumed half-area branch rating.
    dual=1, single=1 is the independent throttle model. dual=.5 means
    that opening both outlets supplies only the mean of their singles.
    """
    if any(not isfinite(x) or x <= 0 for x in (dual, reverse, single)):
        raise ValueError("Positive gains only")
    v = np.stack(
        [
            m
            * Split(tilt, fraction, k).matrix.T.reshape(2, 4, 6).transpose(1, 0, 2)
            * 0.5
            for k, m in enumerate([1.0, reverse])
        ]
    )
    return np.concatenate([single * v, dual * v.sum(axis=2, keepdims=True)], axis=2)


def model(lap: Lap, states):
    return Windows(lap, graph=topology(states))
