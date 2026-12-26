"""Continuous-time feasibility of finite reversal windows for one lap.

No grid of allowed switching times. A station is a connected interval of
one admissible polarity mode. A directed edge means one corner can remain
off over a subinterval long enough to change sign while all specified
wrenches stay feasible. Earliest arrival on a connected interval suffices,
since one can hold the same mode until the end of that interval.
"""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .reversal_path import Lap, topology

EPS = 2.0e-11
FORCE_EPS = 2.0e-12


def wave(x, a, b, c):
    return (x * x * (3 - 2 * x)) ** 2 * a + 6 * b * x * (1 - x) + c


def critical(a, b):
    """One turning point on 0..1. Maximum if b>0, minimum if b<0."""
    u = np.sign(b) * a
    v = abs(b)
    lo = np.zeros_like(a)
    hi = lo + 1.0
    for _ in range(53):
        x = (lo + hi) * 0.5
        left = (2 * u * x**3 * (3 - 2 * x) * (1 - x) + v * (1 - 2 * x)) > 0.0
        lo = np.where(left, x, lo)
        hi = np.where(left, hi, x)
    return np.where(b == 0.0, 0.0, 0.5 * (lo + hi))


def complement(forbidden, total):
    """Complement of finitely many open gaps. Ignore isolated points."""
    out = []
    start = 0.0
    for lo, hi in sorted(forbidden):
        if hi <= start:
            continue
        if lo > start + EPS:
            out.append((start, lo))
        start = hi
        if start >= total - EPS:
            break
    if start < total - EPS:
        out.append((start, total))
    return out


@dataclass(frozen=True)
class Transfer:
    start_s: float
    end_s: float
    before: int
    after: int
    off: int


@dataclass(frozen=True)
class Answer:
    lower: float
    upper: float
    changes: tuple[Transfer, ...]
    mismatch: float


class Windows:
    def __init__(self, lap: Lap, tilt=20.0, fraction=1.0, reverse=0.6, *, graph=None):
        if not 0 < lap.ramp <= 0.5:
            raise ValueError("A smooth rest-to-rest path required")
        layout, edges = topology(tilt, fraction, reverse) if graph is None else graph
        if len(layout.maps) != 16 or len(edges) != 32:
            raise ValueError("Check four-corner polarity graph")
        self.lap = lap
        self.T = lap.seconds
        self.ramp = lap.seconds * lap.ramp
        self.layout = layout
        self.edges = edges
        self.both = list(layout.maps) + [e[-1] for e in edges]
        rows = []
        for k, cap in enumerate(self.both):
            for isbox, test in [(True, cap.bounds), (False, cap.cone)]:
                if not len(test):
                    continue
                a, b, c = lap.coefficients(test)
                rows.extend(
                    (k, isbox, u, v, w) for u, v, w in zip(a, b, c, strict=True)
                )
        self.row = np.array([r[0] for r in rows], dtype=int)
        self.isbox = np.array([r[1] for r in rows], dtype=bool)
        self.a, self.b, self.c = np.array([r[2:] for r in rows]).T
        self.neighbours = defaultdict(list)
        for j, (m, n, corner, _) in enumerate(edges):
            self.neighbours[m].append((n, j + 16, corner))
            self.neighbours[n].append((m, j + 16, corner))
        self._ramps()

    @classmethod
    def common(cls, scenarios):
        """One switching timetable, reallocate loads within each scenario.

        All cases must share the path clock and the same polarity graph.
        Stacking inequalities takes the intersection of feasible schedules.
        """
        items = tuple(scenarios)
        if not items or any(
            (w.T, w.ramp, w.neighbours)
            != (items[0].T, items[0].ramp, items[0].neighbours)
            for w in items
        ):
            raise ValueError("Check scenario clocks and graph")
        problem = copy(items[0])
        for key in ("row", "isbox", "a", "b", "c"):
            setattr(problem, key, np.concatenate([getattr(w, key) for w in items]))
        problem._ramps()
        return problem

    def _ramps(self):
        self.turn = {s: critical(self.a, s * self.b) for s in (1, -1)}
        self.coast = self.a + self.c
        # Each monotone segment runs left to right in physical time. On
        # deceleration the polynomial's normalized variable runs backwards.
        self.sides = []
        for sense in (1, -1):
            t = self.turn[sense]
            for lo, hi in [(np.zeros_like(t), t), (t, np.ones_like(t))]:
                a, b, c = self.a, sense * self.b, self.c
                self.sides.append((sense, lo, hi, wave(lo, a, b, c), wave(hi, a, b, c)))

    def intervals(self, peak):
        """Maximal time intervals for each of the 16 modes and 32 off states."""
        if not isfinite(peak) or peak < 0:
            raise ValueError("Use a finite positive rating")
        limit = np.where(self.isbox, peak, FORCE_EPS)
        bad = [[] for _ in self.both]
        if self.T > 2 * self.ramp:
            for k in np.unique(self.row[self.coast > limit]):
                bad[k].append((self.ramp, self.T - self.ramp))
        for sense, low, high, start, end in self.sides:
            first, last = start > limit, end > limit
            selected = np.flatnonzero((first | last) & (high > low))
            if not len(selected):
                continue
            cut = selected[first[selected] != last[selected]]
            u, v = low[selected].copy(), high[selected].copy()
            if len(cut):
                a, b, c = self.a[cut], self.b[cut] * sense, self.c[cut] - limit[cut]
                l, h = low[cut], high[cut]
                flip = first[cut]
                for _ in range(50):
                    mid = 0.5 * (l + h)
                    move = (wave(mid, a, b, c) > 0.0) == flip
                    l = np.where(move, mid, l)
                    h = np.where(move, h, mid)
                ix = np.searchsorted(selected, cut)
                u[ix] = np.where(flip, u[ix], 0.5 * (l + h))
                v[ix] = np.where(flip, 0.5 * (l + h), v[ix])
            if sense == 1:
                u, v = u * self.ramp, v * self.ramp
            else:
                u, v = self.T - v * self.ramp, self.T - u * self.ramp
            for k, q, r in zip(self.row[selected], u, v, strict=True):
                bad[k].append((float(q), float(r)))
        return [complement(q, self.T) for q in bad]

    def find(self, intervals, dead, start=0, finish=0):
        """Fewest changes, then earliest arrival. Allow only one missing corner."""
        if (
            not isfinite(dead)
            or dead <= 0
            or start not in range(16)
            or finish not in range(16)
        ):
            raise ValueError("Invalid change duration or terminal modes")
        if not intervals[start] or intervals[start][0][0] > EPS:
            return None
        if not intervals[finish] or intervals[finish][-1][1] < self.T - EPS:
            return None
        goal = (finish, len(intervals[finish]) - 1)
        frontier = {(start, 0): (0.0, ())}
        earliest = {(start, 0): 0.0}
        # Within one polarity interval arriving earlier can never hurt. No
        # minimal route between two nodes needs to revisit the same interval.
        for _ in range(1 + sum(map(len, intervals[:16]))):
            if not frontier:
                return None
            if goal in frontier:
                return frontier[goal][1]
            candidate = {}
            for (m, j), (when, route) in frontier.items():
                last = intervals[m][j][1]
                for n, edge, corner in self.neighbours[m]:
                    for lo, hi in intervals[edge]:
                        if hi < when + dead - EPS or last < lo + dead - EPS:
                            continue
                        for index, (low, high) in enumerate(intervals[n]):
                            # Hold both endpoint polarities feasible throughout.
                            a = max(lo, when, low)
                            b = a + dead
                            if b > min(hi, high, last) + EPS:
                                continue
                            key = (n, index)
                            if b >= earliest.get(key, np.inf) - EPS:
                                continue
                            earliest[key] = b
                            candidate[key] = (b, (*route, Transfer(a, b, m, n, corner)))
            frontier = candidate
        raise ArithmeticError("Inconsistent polarity graph")

    def maximum(self, key, t0, t1):
        """Per-state peak and maximum positive-cone violation on a chosen interval."""
        if not (-EPS <= t0 <= t1 + EPS and t1 <= self.T + EPS):
            raise ValueError("Time limits")
        idx = self.row == key
        a, b, c = self.a[idx], self.b[idx], self.c[idx]
        out = np.full(len(a), -np.inf)
        if t0 <= self.T - self.ramp and t1 >= self.ramp:
            out = a + c
        for s, u, v in ((1, t0, t1), (-1, self.T - t1, self.T - t0)):
            if u > self.ramp + EPS or v < 0.0:
                continue
            low, high = np.clip([u / self.ramp, v / self.ramp], 0.0, 1.0)
            for t in [low, high, np.clip(self.turn[s][idx], low, high)]:
                out = np.maximum(out, wave(t, a, s * b, c))
        if not np.isfinite(out).all():
            raise ValueError("No time samples")
        inside = self.isbox[idx]
        return float(out[inside].max(initial=0.0)), float(out[~inside].max(initial=0.0))

    def verify(self, route, start=0, finish=0):
        test = []
        t = 0.0
        m = start
        for transfer in route:
            if (
                transfer.before != m
                or transfer.start_s < t - EPS
                or transfer.end_s <= transfer.start_s
            ):
                raise ArithmeticError("Bad schedule")
            state = next(
                e
                for n, e, k in self.neighbours[m]
                if n == transfer.after and k == transfer.off
            )
            test.append(self.maximum(m, t, transfer.start_s))
            test.append(self.maximum(state, transfer.start_s, transfer.end_s))
            m, t = transfer.after, transfer.end_s
        if m != finish:
            raise ArithmeticError("Terminal mode")
        test.append(self.maximum(m, t, self.T))
        return np.max(test, axis=0)

    def optimum(self, dead=0.2, tol=2.0e-7):
        """Bisection at common all-forward endpoints, no time quantization."""
        if not isfinite(tol) or tol <= 0.0 or not isfinite(dead) or dead <= 0.0:
            raise ValueError("Invalid tolerance or duration")
        lo = 0.0
        hi, err = self.maximum(0, 0.0, self.T)
        if err > FORCE_EPS:
            raise ArithmeticError("Base mode cannot cover the path")
        solution = ()
        while hi - lo > tol:
            x = (lo + hi) * 0.5
            route = self.find(self.intervals(x), dead)
            if route is None:
                lo = x
            else:
                hi = x
                solution = route
        measured, violation = self.verify(solution)
        if measured > hi + 5e-9 or violation > 2.0e-9:
            raise ArithmeticError(
                f"Continuous bound violated {measured} {hi} {violation}"
            )
        return Answer(lo, hi, solution, float(max(violation, measured - hi, 0.0)))
