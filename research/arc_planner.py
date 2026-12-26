"""Plan a rest-to-rest circular arc for four coplanar tangential modules.

Discrete squared-speed reachability, inspired by Pham & Pham, IEEE TRO 2018,
https://arxiv.org/abs/1707.07239 . No tracking or collision avoidance on hardware.
"""

from bisect import bisect_right
from dataclasses import replace
from math import cos, radians, sin, sqrt

from .maneuvers import SmoothArc, _check_similarity


def constraints(body, radius, ring, theta, delta):
    """Inequalities a*omega_i^2+b*omega_(i+1)^2 <= 1 newton per module.

    Local yaw is prescribed. Both force and moment are linear in angular acceleration
    alpha and squared angular speed z in still air. At the interval midpoint use
    alpha=(z1-z0)/(2*delta) and z=(z0+z1)/2.
    """
    if ring.signs != (1, -1, 1, -1):
        raise ValueError("Разрешены только чередующиеся направления")
    d = (0 if ring.tracks else theta) - radians(ring.offset_deg)
    c, s = cos(d), sin(d)
    m, k = body.effective_kg * radius, body.k * radius**2

    def axis(z, alpha):
        x = -0.5 * (m * z * c + (m * alpha + k * z) * s)
        y = 0.5 * (-m * z * s + (m * alpha + k * z) * c)
        w = (ring.inertia * alpha + ring.rot_drag * z) / (4 * ring.arm) if ring.tracks else 0
        return (w + y, -w + x, w - y, -w - x)

    left, right = axis(0.5, -0.5 / delta), axis(0.5, 0.5 / delta)
    factor = 1 / (1 + ring.reverse_ratio)
    for i in range(4):
        for j in range(4):
            if i != j:
                yield (left[i] - left[j]) * factor, (right[i] - right[j]) * factor


def controls(body, route, ring, n):
    """Admissible terminal speed is zero. Backward propagation and forward greedy step."""
    _check_similarity(route)
    if not route.angle or route.style == "rolling" or n < 12:
        raise ValueError("Нужна дуга между остановками и минимум 12 интервалов")
    delta = radians(route.angle) / n
    ceiling = 0.0
    bounds = []
    for i in reversed(range(n)):
        upper = [(ceiling, 0.0)]
        lower = [(0.0, 0.0)]
        before = float("inf")
        for a, b in constraints(body, route.radius, ring, (i + 0.5) * delta, delta):
            if b > 1e-12:
                upper.append((1 / b, -a / b))
            elif b < -1e-12:
                lower.append((1 / b, -a / b))
            elif a > 0:
                before = min(before, 1 / a)
        for q, p in lower:
            for u, v in upper:
                if p > v:
                    before = min(before, (u - q) / (p - v))
        if not (0 < before < float("inf")):
            raise ArithmeticError("Предел скорости не найден")
        ceiling = before
        bounds.append((lower, upper))
    z = [0.0]
    for lower, upper in reversed(bounds):
        b = min(u + v * z[-1] for u, v in upper)
        if b + 1e-8 < max(q + p * z[-1] for q, p in lower):
            raise ArithmeticError("Пустой интервал скорости")
        z.append(max(b, 0.0))
    return z


class RingArc(SmoothArc):
    """Integrable non-uniform speed trace, smoothed with a rectangular time window."""

    def __init__(self, body, route, ring, window=0.30, n=480):
        if not 0 < window < 0.8 * route.duration:
            raise ValueError("Недопустимое окно сглаживания")
        self.share = window / route.duration
        self.n = n
        self.z = controls(body, route, ring, n)
        speed = [sqrt(q) for q in self.z]
        length = radians(route.angle)
        times = [0.0]
        for a, b in zip(speed, speed[1:]):
            times.append(times[-1] + 2 * length / (n * (a + b)))
        self.base_time = times[-1]  # seconds with 1 N forward equivalent per module
        self.ts = [t / self.base_time for t in times]
        self.v = [v * self.base_time / length for v in speed]
        self.q = [0.0]
        for i in range(n):
            dt = self.ts[i + 1] - self.ts[i]
            self.q.append(self.q[-1] + dt * i / n + dt**2 * (2 * self.v[i] + self.v[i + 1]) / 6)

    def integrals(self, t):
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t >= 1:
            return 0.0, 1.0, self.q[-1] + (t - 1)
        i = bisect_right(self.ts, t) - 1
        d = t - self.ts[i]
        a = self.v[i]
        dv = (self.v[i + 1] - a) * d / (self.ts[i + 1] - self.ts[i])
        return (
            a + dv,
            i / self.n + d * (a + 0.5 * dv),
            self.q[i] + d * (i / self.n + d * (0.5 * a + dv / 6)),
        )


def plan(body, route, ring, window=0.30, n=480):
    return replace(route, style="smooth", pace=RingArc(body, route, ring, window, n))
