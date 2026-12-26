"""Polarity scheduling for a hypothetical reversible split drive.

In each stable mode each corner can supply only one port, with arbitrary
independent positive and negative elevation branches. Changing a single
polarity requires that corner to contribute *nothing* for its prescribed
dead time. Other corners can retune instantly. A bottleneck shortest path
solves for peak required sector rating, then a second pass minimizes the
number of changes at that rating. This is not a flight controller.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite, radians

import numpy as np

from .authority import Demand
from .wrench import Capacity, ReversibleSplit


@dataclass(frozen=True)
class Lap:
    request: Demand
    seconds: float = 12.0
    arc: float = 360.0
    ramp: float = 0.25
    n: int = 480

    def __post_init__(self):
        if (
            not isfinite(self.seconds)
            or self.seconds <= 0
            or not 0 < abs(self.arc) <= 360.0
            or not 0 < self.ramp <= 0.5
            or self.n < 12
            or not isinstance(self.n, int)
        ):
            raise ValueError("Check lap parameters")

    @property
    def dt(self):
        return self.seconds / self.n

    def coefficients(self, test):
        a, b = self.request.basis(np.sign(self.arc)).T
        top = abs(radians(self.arc)) / (self.seconds * (1 - self.ramp))
        return (
            test @ b * top**2,
            test @ a * top / (self.seconds * self.ramp),
            abs(test[:, 2]) * self.request.hold,
        )

    def sup(self, tests):
        """Exact maximum of each support inequality on each time interval.

        On a ramp x=0..1, f=A*x^4*(3-2x)^2+6*B*x*(1-x)+C. For B>0
        the only internal maximum is found by bisection of f'. For B<0,
        the only internal critical point is a minimum. Test both endpoints.
        C is the worst-case contribution of the symmetric vertical interval.
        """
        A, B, C = self.coefficients(np.asarray(tests, float))
        m = round(self.ramp * self.n)
        if m < 1 or abs(self.n * self.ramp - m) > 1.0e-7:
            raise ValueError(
                "For the grid calculation ramp ends must coincide with nodes"
            )
        f = np.arange(self.n + 1)
        x = np.minimum(1.0, np.minimum(f, self.n - f) / m)
        spin = (x**2 * (3.0 - 2.0 * x)) ** 2
        accel = 6 * x * (1 - x) * np.sign(self.n * 0.5 - f)
        points = spin[:, None] * A + accel[:, None] * B + C
        upper = np.maximum(points[1:], points[:-1])
        for sense in (1, -1):
            use = np.flatnonzero(sense * B > 0.0)
            if not len(use):
                continue
            a, b = A[use], B[use] * sense
            lo, hi = np.zeros_like(a), np.ones_like(a)
            for _ in range(49):
                z = (lo + hi) * 0.5
                slope = 2 * a * z**3 * (3 - 2 * z) * (1 - z) + b * (1 - 2 * z)
                positive = slope > 0.0
                lo = np.where(positive, z, lo)
                hi = np.where(positive, hi, z)
            z = 0.5 * (lo + hi)
            k = np.minimum((z * m).astype(int), m - 1)
            if sense < 0:
                k = self.n - 1 - k
            y = a * (z * z * (3 - 2 * z)) ** 2 + 6 * b * z * (1 - z) + C[use]
            upper[k, use] = np.maximum(upper[k, use], y)
        return points, upper

    def caps(self, capacity):
        points, over = self.sup(capacity.bounds)
        rating = np.maximum(0.0, points.max(axis=1))
        bound = np.maximum(0.0, over.max(axis=1))
        if len(capacity.cone):
            slack_p, slack_b = self.sup(capacity.cone)
            rating[slack_p.max(axis=1) > 1e-10] = np.inf
            bound[slack_b.max(axis=1) > 1e-10] = np.inf
        return rating, bound


@lru_cache(maxsize=10)
def topology(tilt, fraction, reverse):
    layout = ReversibleSplit(tilt, fraction, reverse)
    edges = []
    for mode in range(16):
        for index in range(4):
            if layout.select[mode, index]:
                continue
            target = mode ^ (1 << (3 - index))
            clean = np.delete(layout.maps[mode].matrix, [index, index + 4], axis=1)
            other = np.delete(layout.maps[target].matrix, [index, index + 4], axis=1)
            if not np.allclose(clean, other):
                raise ArithmeticError("Wrong inactive corner")
            # With three active corners six columns remain. If these do not
            # span all moments, the special geometry must be handled separately.
            edges.append((mode, target, index, Capacity(clean)))
    return layout, edges


@dataclass(frozen=True)
class Step:
    begin: int
    end: int
    start: int
    finish: int
    off: int | None
    rating: float


@dataclass(frozen=True)
class Schedule:
    peak: float
    steps: tuple[Step, ...]
    count: int
    total_dead_s: float

    @property
    def changes(self):
        return [p for p in self.steps if p.start != p.finish]


class Path:
    """Robust Z reserve at every time, same schedule for both signs of Z."""

    def __init__(self, lap, tilt=20.0, fraction=1.0, reverse=0.6):
        self.lap = lap
        self.layout, edges = topology(tilt, fraction, reverse)
        rates = [lap.caps(m) for m in self.layout.maps]
        self.at_nodes = np.column_stack([q[0] for q in rates])
        self.stay = np.column_stack([q[1] for q in rates])
        self.connections = np.array([e[:3] for e in edges], dtype=int)
        self.change = np.column_stack([lap.caps(edge[-1])[1] for edge in edges])
        self.start, self.end, self.corners = self.connections.T
        if not np.isfinite(self.stay[:, 0]).all() or not np.all(
            (self.change + 1.0e-9)
            >= np.maximum(self.stay[:, self.start], self.stay[:, self.end])
        ):
            raise ArithmeticError("Inconsistent cone constraints")

    @property
    def instantaneous_lower(self):
        # Node values only. The true continuous optimum of this relaxation
        # can be larger at a mode change between nodes.
        return float(self.at_nodes.min(axis=1).max())

    @property
    def instantaneous_upper(self):
        # Fixed polarity only within each interval, no cost at moves.
        return float(self.stay.min(axis=1).max())

    def optimize(self, seconds, start=0, finish=0):
        if (
            not isfinite(seconds)
            or seconds <= 0
            or start not in range(16)
            or finish not in range(16)
        ):
            raise ValueError("Check dead time and terminal modes")
        n = self.lap.n
        width = max(1, ceil(seconds / self.lap.dt - 1.0e-10))
        if width <= n:
            # D[k,e] is the required rating throughout the off period.
            dead = np.lib.stride_tricks.sliding_window_view(
                self.change, width, axis=0
            ).max(-1)
        else:
            dead = np.zeros((0, 32))
        val = np.full((n + 1, 16), np.inf)
        val[0, start] = 0.0
        for k in range(1, n + 1):
            val[k] = np.maximum(val[k - 1], self.stay[k - 1])
            if k >= width:
                for i, j in [(self.start, self.end), (self.end, self.start)]:
                    costs = np.maximum(val[k - width, i], dead[k - width])
                    np.minimum.at(val[k], j, costs)
        peak = float(val[-1, finish])
        if not np.isfinite(peak):
            return Schedule(np.inf, (), 0, 0.0)
        counts = np.full((n + 1, 16), n + 1, dtype=int)
        counts[0, start] = 0
        previous = np.full((n + 1, 16), -1, dtype=int)
        edge = np.full_like(previous, -1)
        for k in range(1, n + 1):
            yes = self.stay[k - 1] <= peak + 1.0e-12
            counts[k, yes] = counts[k - 1, yes]
            previous[k, yes] = np.flatnonzero(yes)
            if k >= width:
                for i, j in [(self.start, self.end), (self.end, self.start)]:
                    c = counts[k - width, i] + 1
                    avail = np.flatnonzero(
                        (c < counts[k, j]) & (dead[k - width] <= peak + 1.0e-12)
                    )
                    for e in avail:
                        if c[e] < counts[k, j[e]]:
                            previous[k, j[e]] = i[e]
                            edge[k, j[e]] = e
                            counts[k, j[e]] = c[e]
        mode = finish
        trace = []
        k = n
        while k:
            old = previous[k, mode]
            if old < 0:
                raise ArithmeticError("Unreachable state")
            if old == mode:
                trace.append(
                    Step(
                        k - 1,
                        k,
                        int(old),
                        int(mode),
                        None,
                        float(self.stay[k - 1, mode]),
                    )
                )
                k -= 1
            else:
                j = edge[k, mode]
                trace.append(
                    Step(
                        k - width,
                        k,
                        int(old),
                        int(mode),
                        int(self.corners[j]),
                        float(dead[k - width, j]),
                    )
                )
                k -= width
            mode = old
        trace = merge(tuple(reversed(trace)))
        count = int(counts[n, finish])
        if (
            mode != start
            or count != sum(a.off is not None for a in trace)
            or abs(max(t.rating for t in trace) - peak) > 1.0e-9
        ):
            raise ArithmeticError("Invalid schedule")
        return Schedule(peak, trace, count, width * self.lap.dt * count)


def merge(steps):
    chain = []
    for step in steps:
        if chain and (step.begin != chain[-1].end or step.start != chain[-1].finish):
            raise ValueError("Discontinuous sequence")
        if chain and step.off is None and chain[-1].off is None:
            item = chain.pop()
            chain.append(
                Step(
                    item.begin,
                    step.end,
                    item.start,
                    step.finish,
                    None,
                    max(item.rating, step.rating),
                )
            )
        else:
            chain.append(step)
    return tuple(chain)
