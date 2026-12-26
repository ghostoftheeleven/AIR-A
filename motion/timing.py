"""Minimum time for a prescribed circular arc under four fixed force caps.

A pointwise reachable envelope solves the 1-D path parameterization without
a controller, actuator lag or jerk constraints. Smooth feasible examples are
reported separately. Every number is conditional, in still air and SI units.
"""

import itertools
from argparse import ArgumentParser
from dataclasses import dataclass
from math import atan, atanh, exp, expm1, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

from prototype.series import write_table

from .body import Circle, Inertia
from .force import Fixed, best_fixed, best_ramp, peak_time


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    intercept: float
    slope: float

    # Maximum signed acceleration magnitude u(y) = intercept - slope*y,
    # where y is squared angular speed in radians²/s².
    def integrals(self, start_y, end_y, tail=None):
        a, b = self.intercept, self.slope
        if start_y == end_y:
            return 0.0, 0.0
        if a <= 0 or start_y < 0 or end_y < start_y:
            raise ValueError("Check integration limits")
        lo = a - b * start_y
        hi = a - b * end_y
        if tail is not None and b > 0 and abs(a - b * self.end) < 1.0e-12 * a:
            # At the active limit 1-y/y_cap can be smaller than machine epsilon.
            hi = a * tail
            u, v = sqrt(start_y), sqrt(end_y)
            k = sqrt(b / a)
            dist = log(lo / hi) / (2 * b)
            t = (log1p(k * v) - 0.5 * log(tail) - atanh(k * u)) / (a * k)
            return dist, t
        if min(lo, hi) <= 0 or (b > 0 and b * end_y / a >= 1):
            return np.inf, np.inf
        u, v = sqrt(start_y), sqrt(end_y)
        if abs(b) * end_y < 1.0e-9 * a:
            distance = (
                0.5 * (end_y - start_y) / a * (1.0 + 0.5 * b * (end_y + start_y) / a)
            )
            time = (v - u) / a * (1.0 + b * (end_y + u * v + start_y) / (3 * a))
        else:
            distance = log(lo / hi) / (2 * b)
            f = atanh if b > 0 else atan
            k = sqrt(abs(b) / a)
            if b > 0 and k * v >= 1:
                return np.inf, np.inf
            time = (f(k * v) - f(k * u)) / (a * k)
        return distance, time


def envelope(a, b, ycap, cap=1.0):
    idx = a > 1.0e-10
    p = cap / a[idx]
    q = b[idx] / a[idx]
    if not len(p):
        raise ArithmeticError("Unbounded acceleration")
    knots = {0.0, ycap}
    for i, qi in enumerate(q):
        for j, qj in enumerate(q[:i]):
            if abs(qi - qj) > 1.0e-14:
                cross = (p[i] - p[j]) / (qi - qj)
                if 1.0e-12 * ycap < cross < (1.0 - 1.0e-12) * ycap:
                    knots.add(float(cross))
    intervals = []
    knots = sorted(knots)
    for lower, upper in itertools.pairwise(knots):
        if upper - lower < 1.0e-12 * ycap:
            continue
        middle = (lower + upper) / 2
        k = np.argmin(p - middle * q)
        if (
            intervals
            and p[k] == intervals[-1].intercept
            and q[k] == intervals[-1].slope
        ):
            lower = intervals.pop().start
        intervals.append(Segment(float(lower), float(upper), float(p[k]), float(q[k])))
    return intervals


def cumulative(parts, bound, tail=None):
    elapsed = 0.0
    distance = 0.0
    for s in parts:
        if s.start >= bound:
            break
        x, t = s.integrals(s.start, min(s.end, bound), tail if s is parts[-1] else None)
        distance += x
        elapsed += t
    return distance, elapsed


@dataclass(frozen=True)
class Limit:
    seconds: float
    omega_max: float
    accelerate_rad: float
    coast_rad: float
    brake_rad: float
    accelerate_s: float
    brake_s: float
    idealized_limit: bool = False


def join(theta, ymax, evaluator):
    """Join acceleration and braking curves using q=-log(1-y/ymax)."""
    if theta <= 0 or ymax <= 0:
        raise ValueError("Need positive distance and capacity")

    def residual(q):
        a, b = evaluator(q)
        return a[0] + b[0] - theta

    hi = 100.0
    if residual(hi) <= 0:
        z = hi
    else:
        z = brentq(residual, 0.0, hi, xtol=1.0e-13, rtol=1.0e-13)
    y = -ymax * expm1(-z)
    (up, t1), (down, t2) = evaluator(z)
    if not np.all(np.isfinite([up, t1, down, t2])):
        raise ValueError("Unresolved asymptote")
    if up + down - theta > 1.0e-6:
        raise ArithmeticError("Distance error")
    coast = max(0.0, theta - up - down)
    omega = sqrt(y)
    return Limit(t1 + t2 + coast / omega, omega, up, coast, down, t1, t2)


def optimal(circle, layout, angle=360.0, capacity=1.0):
    """Analytic integration on each active linear facet. Instantaneous switching."""
    if not 0 < abs(angle) <= 360 or capacity <= 0:
        raise ValueError("Invalid request")
    sense = np.sign(angle)
    A = circle.forces(0.0, sense)
    B = circle.forces(sense, 0.0)
    h = layout.facets
    a, b = h @ A, h @ B
    corner = capacity / np.max(b)
    push = envelope(a, b, corner, capacity)
    brake = envelope(-a, b, corner, capacity)

    def distances(q):
        y = -corner * expm1(-q)
        t = exp(-q)
        return cumulative(push, y, t), cumulative(brake, y, t)

    return join(np.radians(abs(angle)), corner, distances)


def unrestricted(circle, angle=360.0, capacity=1.0):
    """Relax all actuation to four fully vectorable drives, with free yaw torque.

    |(mR*alpha + Dx*omega², -mR*omega²)| <= 4P.
    Includes body inertial cost of curving, omits all torque constraints.
    """
    if not 0 < abs(angle) <= 360 or capacity <= 0:
        raise ValueError("Invalid request")
    inertia = circle.inertia.mx * circle.radius
    drag = circle.forces(1.0)[0] / inertia
    free = 4 * capacity / inertia
    if drag < 0:
        raise ValueError("Check drag")
    ymax = free / np.hypot(1.0, drag)

    def integrate(q, sign):
        if q <= 0:
            return 0.0, 0.0
        # y = ymax*(1-exp(-z²)). Rationalize the denominator to handle
        # arbitrarily small acceleration near the terminal angular speed.
        end = sqrt(q)

        def dtheta(z):
            rem = exp(-z * z)
            num = sqrt(drag**2 + rem * (2.0 - rem)) + drag * (1.0 - rem)
            return (
                z * num / ((1.0 + drag**2) * (2.0 - rem)) if sign > 0 else z * rem / num
            )

        def dt(z):
            return (
                dtheta(z) / sqrt(-ymax * expm1(-z * z)) if z > 0 else sqrt(ymax) / free
            )

        cfg = {"epsrel": 1.0e-9, "epsabs": 1.0e-10}
        return quad(dtheta, 0, end, **cfg)[0], quad(dt, 0, end, **cfg)[0]

    t = join(
        np.radians(abs(angle)), ymax, lambda y: (integrate(y, 1.0), integrate(y, -1.0))
    )
    return Limit(
        t.seconds,
        t.omega_max,
        t.accelerate_rad,
        t.coast_rad,
        t.brake_rad,
        t.accelerate_s,
        t.brake_s,
        True,
    )


def optimize_heading(circle, angle):
    """Tune a common flank outlet angle to minimize the ideal motion time."""

    def value(x):
        return optimal(circle, Fixed(0, float(x)), angle).seconds

    grid = np.linspace(0.0, 1.0, 31)
    sample = np.array([value(x) for x in grid])
    i = int(sample.argmin())
    res = minimize_scalar(
        value, method="bounded", bounds=(grid[max(0, i - 1)], grid[min(i + 1, 30)])
    )
    x = float(grid[i]) if res.fun > sample[i] else float(res.x)
    return Fixed(0, x)


def study():
    records = []
    for shape in ("clear", "solid"):
        c = Circle(Inertia.example(shape))
        cruise = best_fixed(c.steady())[0]
        for angle in (30.0, 90.0, 180.0, 360.0):
            for name, layout in (
                ("normal", Fixed()),
                ("axis", Fixed(fraction=0.0)),
                ("cruise", cruise),
                ("optimal", optimize_heading(c, angle)),
                ("all_directions", None),
            ):
                res = optimal(c, layout, angle) if layout else unrestricted(c, angle)
                rating = (res.seconds / 12.0) ** 2
                ramp, profile = (
                    best_ramp(c, angle, layout)
                    if layout
                    else (None, (None, None, None))
                )
                if layout and rating > profile[0] * 1.00001:
                    raise ArithmeticError("Relaxation exceeds construction")
                row = {
                    "shape": shape,
                    "angle_deg": angle,
                    "layout": name,
                    "direction_deg": layout.angle if layout else None,
                    "fraction": layout.fraction if layout else None,
                    "lower_limit_mN_at_12s": rating * 1000,
                    "smooth_example_mN_at_12s": profile[0] * 1000 if layout else None,
                    "ramp_fraction": ramp,
                    "acceleration_deg": np.degrees(res.accelerate_rad),
                    "cruise_deg": np.degrees(res.coast_rad),
                    "decel_deg": np.degrees(res.brake_rad),
                    "peak_speed_ms_at_12s": res.omega_max * c.radius * sqrt(rating),
                    "accel_s_at_12s": res.accelerate_s / sqrt(rating),
                    "brake_s_at_12s": res.brake_s / sqrt(rating),
                }
                for cap in (10, 15, 20, 30, 40, 60, 100, 150, 200, 300):
                    row[f"limit_s_{cap}mN"] = peak_time(cap, rating)
                    row[f"smooth_s_{cap}mN"] = (
                        peak_time(cap, profile[0]) if layout else None
                    )
                records.append(row)
    return records


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/motion"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    write_table(args.out / "limits.csv", study())
