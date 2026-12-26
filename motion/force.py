"""Force and moment allocation. Steady, start/stop, and drive layout studies.

All forces in N at the complete mounted assembly, not at a bare rotor.
Angles parameterize the *measured effective reaction*, not the vane setting.
No simultaneous reverse and forward output of a given sector is allowed.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise, product
from math import atan2, cos, degrees, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from prototype import allocator as al
from prototype.series import write_table

from .body import Circle, Inertia, yaw_budget


@lru_cache(maxsize=1)
def ends():
    return tuple(al.Ports().sides())


@lru_cache(maxsize=1)
def axial():
    return tuple(al.Ports(0, 0).sides())


def at_angle(side=0, fraction=1.0):
    if side not in (0, 1) or not 0 <= fraction <= 1:
        raise ValueError("Check orientation")
    p, normal = ends()[side]
    _, rotor = axial()[side]
    theta = atan2(rotor[1], rotor[0])
    contrast = atan2(rotor[0] * normal[1] - rotor[1] * normal[0], rotor @ normal)
    angle = theta + fraction * contrast
    x, y = cos(angle), sin(angle)
    return np.array([x, y, p[0] * y - p[1] * x])


CHAR = np.column_stack([al.SIGNS, np.prod(al.SIGNS, axis=1)])
DIFF = np.array([(u - v) * 0.25 for u in CHAR for v in CHAR if not np.all(u == v)])


@dataclass(frozen=True)
class Fixed:
    """One-way, four mirrored sectors. No running reversal mechanism needed."""

    side: int = 0
    fraction: float = 1.0

    @property
    def column(self):
        return at_angle(self.side, self.fraction)

    @property
    def angle(self):
        x, y, _ = self.column
        return degrees(atan2(abs(y), abs(x)))

    @property
    def matrix(self):
        return CHAR * self.column

    @property
    def facets(self):
        """Feasibility of a request w with peak capacity P: facets @ w <= P."""
        if np.min(abs(self.column)) < 1.0e-9:
            raise ValueError("Rank-deficient direction")
        return DIFF / self.column

    def commands(self, w):
        """Continuous minimum commands, at least one drive idle.

        The Hadamard basis spans the three requested modes. The only omitted
        mode is a common nonnegative bias required to avoid negative outputs.
        """
        p = (np.asarray(w) / self.column) @ CHAR.T / 4
        return p - p.min(axis=-1, keepdims=True)

    def peak(self, w):
        return self.commands(w).max(axis=-1)


def best_fixed(loads, sides=(0, 1), multiplier=1.0):
    """Minimum common rating for the provided load envelope.

    Inside the angle bracket, abs(Fx / cos), abs(Fy / sin) and
    abs(torque / arm) are convex between singularities. The largest of
    their pairwise half-sums is convex too. Check endpoint angles.
    """
    loads = np.atleast_2d(loads)
    best = float("inf")
    chosen = None
    for side in sides:

        def goal(f, side=side):
            v = at_angle(side, f)
            if np.min(abs(v)) < 1.0e-9:
                return float("inf")
            components = np.abs(loads / v)
            per_sample = 0.5 * (components.sum(axis=1) - components.min(axis=1))
            return float(np.max(per_sample * multiplier))

        c0, c1 = (at_angle(side, i) for i in [0.0, 1.0])
        # Projection on X changes sign for one face. Include the singular
        # orientation only as an excluded boundary between smooth intervals.
        cuts = [0.0, 1.0]
        from scipy.optimize import brentq

        for j in np.flatnonzero(c0 * c1 < 0):
            cuts.append(
                brentq(lambda f, j=j, side=side: at_angle(side, f)[j], 0.0, 1.0)
            )
        cuts.sort()
        for lo, hi in pairwise(cuts):
            result = minimize_scalar(
                goal, bounds=(lo, hi), method="bounded", options={"xatol": 2.0e-10}
            )
            for t in (lo, result.x, hi):
                peak = goal(t)
                if peak < best:
                    best = peak
                    chosen = Fixed(side, t)
    if chosen is None:
        raise ArithmeticError("No direction available")
    if not np.isclose(np.max(chosen.peak(loads) * multiplier), best, atol=1.0e-9):
        raise ArithmeticError("Closed-form peak mismatch")
    return chosen, best


def reversible_peak(allocator, w):
    """Lower requirement if commands can switch direction instantaneously."""
    loads = np.atleast_2d(w)
    out = np.full((len(loads),), np.inf)
    for start in range(0, len(loads), 128):
        b = loads[start : start + 128]
        if len(allocator.maps):
            values = np.einsum("mij,bj->bmi", allocator.maps, b)
            feasible = values.min(axis=2) >= -1.0e-10
            out[start : start + len(b)] = np.min(
                np.where(feasible, values.max(axis=2), np.inf), axis=1
            )
        if allocator.singular:
            for j, row in enumerate(b):
                out[start + j] = min(
                    out[start + j], allocator.generic(row, allocator.singular)[0]
                )
    return out


def isotropic_floor(w):
    """No placement assumption except four units. Ignores torque."""
    return np.linalg.norm(np.asarray(w)[..., :2], axis=-1) * 0.25


def planar_floor(w):
    """Tight lower bound for four arbitrarily steerable horizontal thrusters.

    Dual to minimizing the largest Euclidean norm of four vectors, no slot
    restrictions. Each dual vector gives a valid bound, independent of solver
    accuracy. It cannot certify any real design meets that rating.
    """
    w = np.asarray(w, dtype=float)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError("Check forces")
    norm = np.linalg.norm(w)
    if norm < 1.0e-14:
        return 0.0
    pos = al.SIGNS * al.g.CENTRE[:2] * 0.001
    maps = np.block(
        [
            np.tile(np.eye(2), (4, 1)),
            np.column_stack([-pos[:, 1], pos[:, 0]]).reshape(-1, 1),
        ]
    )
    maps = maps.reshape(4, 2, 3)
    v = w / norm
    U, _, _ = np.linalg.svd(v[:, None], full_matrices=True)
    basis = U[:, 1:]

    def denominator(z):
        return np.linalg.norm(maps @ (v + basis @ z), axis=1).sum()

    r = minimize(denominator, np.zeros(2), method="BFGS", tol=1.0e-11)
    value = norm / min(denominator(r.x), denominator(np.zeros(2)))
    return max(value, float(isotropic_floor(w)))


def peak_time(capacity_mN, peak_N, base_s=12.0, reserve=0.0):
    """Drag and inertia scale quadratically for a time-dilated path."""
    if capacity_mN <= 0 or peak_N < 0 or base_s <= 0 or not 0 <= reserve < 1:
        raise ValueError("Check force/time")
    return base_s * sqrt(peak_N * 1000 / (capacity_mN * (1.0 - reserve)))


def steady():
    rows = []
    reversible = [al.Allocator(al.Ports(), r) for r in (0.6, 1.0)]
    for shape in ("sphere", "clear", "wide", "solid"):
        m = Inertia.example(shape)
        for cd, mix in product((0.35, 0.55, 0.8, 1.10), (0.0, 0.5, 1.0)):
            c = Circle(m, cd=cd, yaw_model=mix)
            w = c.steady()
            best, opt = best_fixed(w)
            d = {
                "shape": shape,
                "cd": cd,
                "moment_fraction": mix,
                "mx_kg": m.mx,
                "my_kg": m.my,
                "mz_kg": m.mz,
                "yaw_kgm2": m.yaw,
                "period_s": 12.0,
                "radius_m": 1.2,
                "force_x_mN": w[0] * 1000,
                "force_y_mN": w[1] * 1000,
                "yaw_mNm": w[2] * 1000,
                "force_only_floor_mN": 1000 * isotropic_floor(w),
                "steerable_floor_mN": 1000 * planar_floor(w),
                "normal_oneway_mN": 1000 * Fixed().peak(w),
                "normal_reverse60_mN": 1000 * reversible[0].solve(w).peak,
                "normal_reverse100_mN": 1000 * reversible[1].solve(w).peak,
                "fixed_best_mN": 1000 * opt,
                "fixed_fraction": best.fraction,
                "fixed_angle_deg": best.angle,
                "fixed_side": al.PORTS[best.side],
            }
            rows.append(d)
    return rows


def smooth_peak(c, angle, layout, ramp, base_s=12.0, points=401):
    state = c.motion(base_s, angle, ramp, points)
    forces = layout.commands(state["force"])
    i, j = np.unravel_index(forces.argmax(), forces.shape)
    return float(forces[i, j]), float(state["time_s"][i]), int(j)


def best_ramp(c, angle, layout, base_s=12.0):
    # Coarse grid over duration shares followed by bracketed refinement.
    ts = np.linspace(0.03, 0.5, 35)

    def goal(t):
        return smooth_peak(c, angle, layout, t, base_s, 1001)[0]

    values = np.array([goal(t) for t in ts])
    i = int(values.argmin())
    res = minimize_scalar(
        goal,
        bounds=(ts[max(0, i - 1)], ts[min(len(ts) - 1, i + 1)]),
        method="bounded",
        options={"xatol": 1.0e-7},
    )
    best = float(res.x if res.fun < values[i] else ts[i])
    return best, smooth_peak(c, angle, layout, best, base_s, 12001)


def scenario(c, layout):
    for angle in (90.0, 180.0, 360.0):
        yield (angle, 0.25, smooth_peak(c, angle, layout, 0.25, points=12001))
        t, load = best_ramp(c, angle, layout)
        yield (angle, t, load)
    commands = layout.commands(c.steady())
    yield (0.0, 0.0, (float(commands.max()), 0.0, int(commands.argmax())))


def maneuvers():
    scenarios = []
    for shape in ("clear", "solid"):
        c = Circle(Inertia.example(shape))
        target = c.motion(12.0, 360.0, 0.25, 1201)["force"]
        for title, layout in (
            ("normal", Fixed()),
            ("axis", Fixed(fraction=0.0)),
            ("best_cruise", best_fixed(c.steady())[0]),
            ("best_motion", best_fixed(target)[0]),
        ):
            for angle, ramp, (peak, instant, k) in scenario(c, layout):
                row = {
                    "shape": shape,
                    "mount": title,
                    "port": al.PORTS[layout.side],
                    "fraction": layout.fraction,
                    "angle_deg": layout.angle,
                    "travel_deg": angle,
                    "rolling": angle == 0.0,
                    "ramp_fraction": ramp,
                    "base_s": 12.0,
                    "peak_mN": 1000 * peak,
                    "peak_sector": al.NAMES[k],
                    "peak_s": instant,
                }
                for cap in (10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 250, 300, 400):
                    row[f"sec_{cap}mN"] = peak_time(cap, peak)
                scenarios.append(row)
    return scenarios


def polarities(c):
    w = c.steady()
    back = c.steady(direction=-1)
    profiles = np.vstack(
        (
            c.motion(12.0, 360.0, 0.25, 201)["force"],
            c.motion(12.0, -360.0, 0.25, 201)["force"],
        )
    )
    axes = np.diag([1.0, 1.0, 0.5])
    rows = []
    for ratio, pol in product((0.0, 0.6, 1.0), product((0, 1), repeat=4)):
        a = al.Allocator(al.Ports(), ratio, pol)
        peak = reversible_peak(a, np.vstack((w, back, axes, -axes, profiles)))

        def value(v):
            return float(v * 1000) if np.isfinite(v) else None

        rows.append(
            {
                "reverse": ratio,
                "front": "".join("F" if side else "S" for side in pol),
                "steady_mN": value(peak[0]),
                "opposite_mN": value(peak[1]),
                "steady_both_mN": value(peak[:2].max()),
                "ramp_both_mN": value(peak[8:].max()),
                "supports_all_axes": bool(np.all(np.isfinite(peak[2:8]))),
                "axis_score": value(peak[2:8].max()),
            }
        )
    return rows


def save(out):
    out.mkdir(exist_ok=True, parents=True)
    write_table(out / "cruise.csv", steady())
    write_table(out / "distribution.csv", [yaw_budget()])
    write_table(out / "maneuvers.csv", maneuvers())
    write_table(out / "mounts.csv", polarities(Circle(Inertia.example("clear"))))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/motion"))
    save(cli.parse_args().out)
