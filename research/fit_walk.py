"""Optional design of a periodic lap about a translating marker using SciPy.

Offline only. The fitted profiles are stored as numbers for the standard-library
simulation. This local optimization gives examples, not global optima.
"""

import csv
from argparse import ArgumentParser
from math import pi
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .study import pilot


def fit(duration, speed, n=160):
    """Three harmonics of orbital rate and independent body yaw rate."""
    body, ring = pilot()
    w = 2 * pi / duration
    phase = np.arange(n) * 2 * pi / n
    order = np.arange(1, 4)
    h = np.outer(phase, order)
    freq = np.tile(order, 2)
    pos = np.c_[np.sin(h), np.cos(h) - 1] / freq
    rate = np.c_[np.cos(h), -np.sin(h)]
    accel = -np.c_[np.sin(h), np.cos(h)] * freq
    radius = 1.2

    def constraints(q):
        wt = w * (1 + rate @ q[:6])
        at = w * w * (accel @ q[:6])
        theta = phase + pos @ q[:6]
        yaw = q[12] + pos @ q[6:12]
        wy = w * (rate @ q[6:12])
        ay = w * w * (accel @ q[6:12])
        c, s = np.cos(theta), np.sin(theta)
        vx, vy = -radius * s * wt, radius * c * wt + speed
        k = body.k * np.hypot(vx, vy)
        fx = body.effective_kg * radius * (-s * at - c * wt**2) + k * vx
        fy = body.effective_kg * radius * (c * at - s * wt**2) + k * vy
        x = (np.cos(yaw) * fx + np.sin(yaw) * fy) / 2
        y = (-np.sin(yaw) * fx + np.cos(yaw) * fy) / 2
        a = (ring.inertia * ay + ring.rot_drag * wy * abs(wy)) / (4 * ring.arm)
        base = np.c_[y + a, x - a, a - y, -x - a]
        required = np.ptp(base, axis=1) / (1 + ring.reverse_ratio)
        return np.r_[q[-1] - required, wt / w - 0.20, 2.0 - wt / w, 1.58 - abs(wy), 2.0 - abs(ay)]

    q = np.zeros(14)
    q[12] = -pi / 12
    q[-1] = -min(constraints(q)[:n])
    result = minimize(
        lambda x: x[-1] + 0.0001 * np.sum(x[:12] ** 2),
        q,
        method="SLSQP",
        constraints=[dict(type="ineq", fun=constraints)],
        bounds=[(-1.6, 1.6)] * 12 + [(-pi / 2, pi / 2), (0.0, 1.5)],
        options=dict(ftol=5.0e-10, maxiter=180),
    )
    if not result.success or min(constraints(result.x)) < -1e-6:
        raise ArithmeticError(result.message)
    return result.x


def save(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["duration_s", "speed_ms"]
            + ["k" + str(i + 1) for i in range(12)]
            + ["yaw0_rad", "estimate_n"]
        )
        for t in (8, 10, 12, 14, 16):
            writer.writerow([t, 1.0, *[f"{x:.12g}" for x in fit(t, 1.0)]])


if __name__ == "__main__":
    p = ArgumentParser(description="Вычислить варианты сопровождения с помощью SciPy")
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("walk_profiles.csv"))
    save(p.parse_args().out)
