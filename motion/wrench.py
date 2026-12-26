"""Static 6-component allocation at the center of buoyancy.

Each column is the *complete installed* reaction at an assumed line of action.
Nothing here identifies inlet momentum, angular momentum, pressure loading or
the force of a real motor from CFD at an isolated exit. Wrenches are SI,
ordered Fx,Fy,Fz,Mx,My,Mz. X right, Y aft, Z up.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import asin, cos, degrees, radians, sin, tan

import numpy as np
from scipy.optimize import linprog

from prototype.allocator import SIGNS, Allocator, Ports
from research.flight_limits import G

from .force import Fixed, at_angle, ends

CONTROL = [0, 1, 2, 5]
PLANE = [0, 1, 5]
SX, SY = SIGNS.T
CHI = SX * SY
MASS = 0.2713062343  # kg equivalent of displaced air in H1
HCG = 0.050  # test scenario below the center of buoyancy


def vec(w):
    w = np.asarray(w, float)
    if w.shape != (6,) or not np.isfinite(w).all():
        raise ValueError("Expected six finite components")
    return w


def warrant(tilt):
    if not 0 < tilt < 80:
        raise ValueError("Tilt between 0 and 80 degrees required")


def column(r, d):
    return np.r_[d, np.cross(r, d)]


def residual_tilt(torque, mass=MASS, h=HCG):
    """Static restoring angle estimate only. NaN if torque exceeds capacity."""
    moment = np.linalg.norm(torque)
    if min(mass, h) <= 0 or not np.isfinite(moment):
        raise ValueError("Invalid restoring-arm data")
    q = moment / (mass * G * h)
    return degrees(asin(q)) if q <= 1.0 else np.nan


def columns(side, fraction, tilt, z=0.0):
    """Tilt is the angle of the reaction above the horizontal, in degrees."""
    if side not in (0, 1) or not np.isfinite([fraction, tilt, z]).all():
        raise ValueError("Invalid port")
    axis = at_angle(side, fraction)[:2]
    p = ends()[side][0]
    a = radians(tilt)
    return np.array(
        [column(np.r_[s * p, z], np.r_[s * axis * cos(a), sin(a)]) for s in SIGNS]
    ).T


@dataclass(frozen=True)
class Result:
    peak: float  # max required rating of one horizontal sector, N
    loads: np.ndarray  # per-sector output in true full-force N (possibly signed)
    achieved: np.ndarray
    branch: np.ndarray | None = None
    vertical: float = 0.0  # separate total auxiliary actuator capacity in N

    def error(self, goal):
        return self.achieved - vec(goal)


@dataclass(frozen=True)
class Split:
    """One-way reaction with paired up/down branches in each of four ports.

    Each branch gets half the nominal sector area and can be throttled
    independently. Symmetric ABBA strips put both branch centroids at the
    same horizontal point. Peak rating = twice the largest single-branch
    force. No allowance for leakage or changed operating point.
    """

    tilt: float = 20.0
    fraction: float = 1.0
    side: int = 0

    def __post_init__(self):
        warrant(self.tilt)
        if self.side not in (0, 1) or not np.isfinite(self.fraction):
            raise ValueError("Invalid port selection")
        if min(abs(self.axis)) < 1.0e-9:
            raise ValueError("Rank deficient horizontal direction")

    @property
    def axis(self):
        return at_angle(self.side, self.fraction)

    @property
    def matrix(self):
        return np.hstack(
            [
                columns(self.side, self.fraction, self.tilt),
                columns(self.side, self.fraction, -self.tilt),
            ]
        )

    def flat(self, goals):
        """Vectorized exact solution. Arbitrary leading dimensions.
        Returns branch commands (...,2,4) in N and sector peak rating (...).
        """
        goals = np.asarray(goals, float)
        if goals.ndim == 0 or goals.shape[-1] != 6 or not np.isfinite(goals).all():
            raise ValueError("Six finite components expected")
        x, y = ends()[self.side][0]
        theta = radians(self.tilt)
        dx, dy, l = self.axis
        fx, fy, fz, mx, my, mz = np.moveaxis(goals, -1, 0)[..., None]
        h0 = (fx * SX / dx + fy * SY / dy + mz * CHI / l) / 4
        v0 = (fz + mx * SY / y - my * SX / x) / 4
        # All horizontal solutions are h0+b. All vertical ones v0+t*chi.
        # Bounds: h>=|v|/tan; P*cos>=h+|v|/tan. Eliminate b then
        # minimize over u=t/tan by intersecting two V-shaped envelopes.
        y0 = v0 * CHI / tan(theta)
        plus, minus = h0 + y0, h0 - y0
        up = plus.max(-1)
        down = minus.max(-1)
        low1 = plus.min(-1)
        low2 = minus.min(-1)
        # Midpoint of the minimum interval, symmetric on sign changes.
        u = 0.25 * (down - up + low2 - low1)
        q = y0 + u[..., None]
        bias = (abs(q) - h0).max(-1)
        h = h0 + bias[..., None]
        z = q * CHI
        branch = np.stack((h + z, h - z), axis=-2) * (0.5 / cos(theta))
        peak = np.maximum(up - low1, down - low2) / cos(theta)
        return np.maximum(branch, 0.0), peak

    def solve(self, goal):
        goal = vec(goal)
        branch, peak = self.flat(goal)
        achieved = self.matrix @ branch.ravel()
        if (
            not np.allclose(achieved, goal, rtol=1.0e-9, atol=2.0e-11)
            or abs(2 * branch.max() - peak) > 1.0e-10
        ):
            raise ArithmeticError("Inconsistent split solution")
        return Result(float(peak), branch.sum(axis=0), achieved, branch)

    def lp(self, goal):
        ref = linprog(
            np.r_[np.zeros(8), 1.0],
            A_ub=np.c_[2 * np.eye(8), -np.ones(8)],
            b_ub=np.zeros(8),
            A_eq=np.c_[self.matrix, np.zeros(6)],
            b_eq=vec(goal),
            bounds=(0, None),
            method="highs",
        )
        if not ref.success:
            raise ArithmeticError(ref.message)
        return ref.fun


class Cant:
    """One signed motor per corner. Positive flank tilt, negative face tilt.

    Solve the four controlled coordinates for all sign patterns. Check two
    remaining moments explicitly. The two directions need not be opposite.
    """

    def __init__(self, tilt=20.0, fraction=1.0, reverse=0.6):
        warrant(tilt)
        if not (0 < reverse <= 1 and np.isfinite(fraction)):
            raise ValueError("Need nonzero reverse thrust and valid angle")
        self.reverse = reverse
        self.tilt = tilt
        self.fraction = fraction
        m1 = columns(0, fraction, tilt)
        m2 = columns(1, fraction, -tilt)
        modes = np.array(list(product((0, 1), repeat=4)))
        self.sign = np.where(modes, -1.0, 1.0)
        self.physical = np.where(modes[:, None, :], m2[None], m1[None])
        self.gain = np.where(modes, reverse, 1.0)
        self.w = self.physical * self.gain[:, None, :]
        self.reduced = self.w[:, CONTROL, :]
        # Each piece of the map is linear on one signed orthant.
        self.det = np.linalg.det(self.reduced * self.sign[:, None, :])
        if np.any(abs(self.det) < 1.0e-9):
            raise ValueError("Degenerate basis, choose another orientation")
        self.inverse = np.linalg.inv(self.reduced)

    def flat(self, goals):
        x = np.asarray(goals, float)
        if x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all():
            raise ValueError("Expected N by 6")
        u = np.einsum("ijk,rk->rij", self.inverse, x[:, CONTROL])
        cost = np.where(u.min(-1) >= -1e-10, u.max(-1), np.inf)
        ix = np.argmin(cost, axis=1)
        ar = np.arange(len(goals))
        rating = cost[ar, ix]
        if not np.isfinite(rating).all():
            raise ValueError("Infeasible four-coordinate target")
        u = np.maximum(0.0, u[ar, ix])
        out = (self.w[ix] @ u[..., None])[..., 0]
        if not np.allclose(out[:, CONTROL], x[:, CONTROL], atol=2.0e-9):
            raise ArithmeticError("Balance failed")
        return self.sign[ix] * self.gain[ix] * u, rating, out

    def solve(self, goal):
        loads, rating, achieved = self.flat(vec(goal)[None, :])
        return Result(float(rating[0]), loads[0], achieved[0])


@lru_cache(maxsize=30)
def horizontal(fraction, reverse):
    return Allocator(Ports(fraction, fraction), reverse)


@dataclass(frozen=True)
class Separate:
    """Reversible planar drives plus an ideal centered vertical source."""

    fraction: float = 1.0
    reverse: float = 0.6

    def solve(self, goal):
        w = vec(goal)
        solution = horizontal(self.fraction, self.reverse).solve(w[PLANE])
        achieved = np.zeros(6)
        achieved[PLANE] = solution.delivered
        achieved[2] = w[2]
        return Result(solution.peak, solution.forces, achieved, vertical=abs(w[2]))


def separate_forward(goal, fraction=1.0):
    """Single-direction planar baseline with separate ideal vertical source."""
    w = vec(goal)
    fixed = Fixed(0, fraction)
    loads = fixed.commands(w[PLANE])
    achieved = np.zeros(6)
    achieved[PLANE] = loads @ fixed.matrix
    achieved[2] = w[2]
    return Result(float(loads.max()), loads, achieved, vertical=abs(w[2]))


class Capacity:
    """Gauge of the image of a unit box under a full-row-rank linear map.

    The image of [0,P]^n by matrix A is bounded by y.w <= P sum(max(y.A,0)).
    In d dimensions a facet has at least d-1 independent parallel generators.
    Enumerating these gives even the zero-support facets of a one-way drive.
    """

    def __init__(self, matrix):
        from itertools import combinations

        self.matrix = np.array(matrix, float)
        if self.matrix.ndim != 2 or not np.isfinite(self.matrix).all():
            raise ValueError("Expected a real matrix")
        d, n = self.matrix.shape
        if d < 2 or n < d or np.linalg.matrix_rank(self.matrix) != d:
            raise ValueError("Not full row rank")
        subset = np.array(list(combinations(range(n), d - 1)))
        _, s, vt = np.linalg.svd(self.matrix.T[subset], full_matrices=True)
        y = vt[s[:, -1] > 1e-10, -1, :]
        y = np.vstack((y, -y))
        support = np.maximum(0.0, y @ self.matrix).sum(axis=1)
        good = support > 1e-10
        self.cone = y[~good]
        self.bounds = y[good] / support[good, None]

    def min_peak(self, goals):
        a = np.atleast_2d(np.array(goals, float))
        if (
            a.ndim != 2
            or a.shape[1] != self.matrix.shape[0]
            or not np.isfinite(a).all()
        ):
            raise ValueError("Incompatible forces")
        costs = np.maximum(0.0, (a @ self.bounds.T).max(axis=1))
        if len(self.cone):
            costs[(a @ self.cone.T).max(axis=1) > 1e-10] = np.inf
        return costs

    def lp(self, w):
        d, n = self.matrix.shape
        result = linprog(
            np.r_[np.zeros(n), 1.0],
            A_ub=np.c_[np.eye(n), -np.ones(n)],
            b_ub=np.zeros(n),
            A_eq=np.c_[self.matrix, np.zeros(d)],
            b_eq=w,
            bounds=(0, None),
            method="highs",
            options={
                "primal_feasibility_tolerance": 1.0e-9,
                "dual_feasibility_tolerance": 1.0e-9,
            },
        )
        if result.status == 2:
            return np.inf, None
        if not result.success:
            raise ArithmeticError(result.message)
        return result.fun, result.x[:n]


class ReversibleSplit:
    """Either outlet per sector. Ideal independent ABBA feed for both polarities.

    Split individual port loads into paired vertical-tilt branches. At a
    particular instant one port per sector can deliver, never both together.
    A polarity switch is instantaneous for the static study only.
    """

    def __init__(self, tilt=20.0, fraction=1.0, reverse=0.6):
        warrant(tilt)
        if not 0 < reverse <= 1:
            raise ValueError("Unsupported reverse factor")
        self.tilt = tilt
        self.fraction = fraction
        self.reverse = reverse
        self.select = np.array(list(product((False, True), repeat=4)))
        self.gain = np.where(self.select, reverse, 1.0)
        r = np.tile(self.select, 2)
        self.ports = np.where(
            r[:, None, :],
            Split(tilt, fraction, 1).matrix[None],
            Split(tilt, fraction, 0).matrix[None],
        )
        self.maps = [
            Capacity(p * np.tile(g, 2) * 0.5)
            for p, g in zip(self.ports, self.gain, strict=True)
        ]

    def costs(self, goals):
        return np.stack([m.min_peak(goals) for m in self.maps], axis=-1)

    def solve(self, goal):
        goal = vec(goal)
        costs = self.costs(goal)[0]
        ix = np.argmin(costs)
        peak, values = self.maps[ix].lp(goal)
        if not np.isclose(peak, costs[ix], rtol=2.0e-8, atol=1.0e-9) or values is None:
            raise ArithmeticError("Capacity does not agree with LP")
        branch = values.reshape(2, 4) * self.gain[ix] * 0.5
        physical = self.ports[ix] @ branch.ravel()
        signed = branch.sum(axis=0) * np.where(self.select[ix], -1.0, 1.0)
        return Result(float(peak), signed, physical, branch)


def orbit_wrenches(
    circle, period=12.0, vertical=0.03, dynamic=False, angle=360.0, samples=241
):
    """Three simultaneous altitude demands at each planar state. No pre-tilt compensation."""
    if vertical < 0:
        raise ValueError("Specify a nonnegative magnitude")
    if dynamic:
        horizontal_force = circle.motion(period, angle=angle, samples=samples)["force"]
    else:
        horizontal_force = circle.steady(period)[None, :]
    goals = np.zeros((len(horizontal_force), 3, 6))
    goals[:, :, PLANE] = horizontal_force[:, None, :]
    goals[:, :, 2] = np.array([-vertical, 0.0, vertical])
    return goals.reshape(-1, 6)
