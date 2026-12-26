"""AIR-A stage 2: inverse dynamics in SI, no actuator or aircraft control.

Run from AIR-A: python3 -m research.maneuvers --help
A spherical, neutrally buoyant hull moves in a uniform flow, far from walls.
This model gives force requirements, never dBA or a safe standoff distance.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, isfinite, log, radians, sin, sqrt
from typing import NamedTuple

from .flight_limits import G, Sphere


class Motion(NamedTuple):
    """Position along a path as a fraction and its first two derivatives vs normalized time."""

    p: float
    speed: float
    acc: float


def _ramp(u, e):
    """Velocity 0 -> 1 with a trapezoidal acceleration. e is the time to full acceleration."""
    g = 1 / (1 - e)
    if u < e:
        return Motion(g * u**3 / (6 * e), g * u * u / (2 * e), g * u / e)
    if u <= 1 - e:
        return Motion(g * (0.5 * u * (u - e) + e * e / 6), g * (u - 0.5 * e), g)
    z = 1 - u
    return Motion(0.5 - z + g * z**3 / (6 * e), 1 - g * z * z / (2 * e), g * z / e)


@dataclass(frozen=True)
class Pace:
    """Trapezoid in acceleration, two different ramp durations, no infinite jerk."""

    up: float = 0.40
    down: float = 0.35
    edge: float = 0.15

    def __post_init__(self):
        if not (
            0 < self.edge <= 0.5 and self.up > 0 and self.down > 0 and self.up + self.down <= 1
        ):
            raise ValueError("Разгон и торможение должны укладываться во время движения")

    @property
    def top(self):
        return 1 / (1 - (self.up + self.down) / 2)

    def motion(self, t):
        if t < self.up:
            p, v, a = _ramp(t / self.up, self.edge)
            return Motion(self.top * self.up * p, self.top * v, self.top * a / self.up)
        if t > 1 - self.down:
            p, v, a = _ramp((1 - t) / self.down, self.edge)
            return Motion(1 - self.top * self.down * p, self.top * v, -self.top * a / self.down)
        return Motion(self.top * (t - 0.5 * self.up), self.top, 0.0)


def quintic(t):
    """Rest-to-rest fifth-order position. Zero acceleration at the endpoints."""
    return Motion(
        t**3 * (10 + t * (-15 + 6 * t)), 30 * t * t * (1 - t) ** 2, 60 * t * (1 - t) * (1 - 2 * t)
    )


@dataclass(frozen=True)
class Route:
    """Horizontal path in the room. arcs start at (r,0) turning counterclockwise.

    With angle=0, radius denotes the length of a straight segment along +y.
    Rolling starts are intended for modelling a steady circle or straight cruise.
    Wind and centre velocity in m/s refer to the laboratory frame.
    """

    radius: float = 1.2
    duration: float = 3.0
    angle: float = 90
    style: str = "ramp"
    pace: object = Pace()
    wind_x: float = 0.0
    wind_y: float = 0.0
    centre_x: float = 0.0
    centre_y: float = 0.0
    climb: float = 0.0
    imbalance_g: float = 0.0

    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values() if isinstance(x, (int, float))):
            raise ValueError("Недопустимый параметр маршрута")
        if self.radius <= 0 or self.duration <= 0 or not 0 <= self.angle <= 360:
            raise ValueError("Задайте положительные радиус и время, угол от 0 до 360°")
        if self.style not in ("quintic", "ramp", "rolling", "smooth"):
            raise ValueError("Неизвестный профиль")
        if self.style == "smooth" and not isinstance(self.pace, SmoothArc):
            raise ValueError("Нужен профиль SmoothArc")
        if self.style == "ramp" and not isinstance(self.pace, Pace):
            raise ValueError("Нужен профиль Pace")
        if self.style == "rolling" and self.climb:
            raise ValueError("Вертикальный манёвр задаётся между остановками")

    @property
    def length(self):
        return self.radius * (radians(self.angle) if self.angle else 1)

    def profile(self, t):
        if not 0 <= t <= 1:
            raise ValueError("Время вне маршрута")
        if self.style == "rolling":
            return Motion(t, 1, 0)
        if self.style == "quintic":
            return quintic(t)
        return self.pace.motion(t)


class Sample(NamedTuple):
    t: float
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    theta: float
    yaw_rate: float
    yaw_acc: float
    fx: float
    fy: float
    fz: float
    tangential: float
    inward: float

    @property
    def thrust(self):
        return hypot(self.fx, self.fy, self.fz)

    @property
    def speed(self):
        return hypot(self.vx, self.vy, self.vz)


def demand(body, route, fraction):
    """Exact kinematics. Thrust required at the centre, with uniform vector drag.

    Positive imbalance is an excess of mass in grams. First-order trim error treated
    as a vertical force alone, ignoring its small change to inertial mass.
    """
    p, v, a = route.profile(fraction)
    v /= route.duration
    a /= route.duration**2
    t = route.duration * fraction
    length = route.length
    sweep = radians(route.angle)
    theta = sweep * p
    c, s = cos(theta), sin(theta)
    x = route.centre_x * t + (route.radius * c if sweep else 0)
    y = route.centre_y * t + (route.radius * s if sweep else length * p)
    vx = route.centre_x - length * v * s
    vy = route.centre_y + length * v * c
    vz = route.climb * v
    ux, uy = vx - route.wind_x, vy - route.wind_y
    k = body.k * hypot(ux, uy, vz)
    m = body.effective_kg
    at, ar = length * a, length * sweep * v * v
    fx = -m * (at * s + ar * c) + k * ux
    fy = m * (at * c - ar * s) + k * uy
    fz = m * route.climb * a + k * vz + route.imbalance_g * G * 0.001
    return Sample(
        t,
        x,
        y,
        route.climb * p,
        vx,
        vy,
        vz,
        theta,
        sweep * v,
        sweep * a,
        fx,
        fy,
        fz,
        -fx * s + fy * c,
        -fx * c - fy * s,
    )


def samples(body, route, steps=1000):
    """Include every acceleration breakpoint independently of the grid."""
    if steps < 2:
        raise ValueError("Слишком мало интервалов")
    ts = {i / steps for i in range(steps + 1)}
    if route.style == "ramp":
        for z in (route.pace.edge, 1 - route.pace.edge, 1.0):
            ts.update((z * route.pace.up, 1 - z * route.pace.down))
    return [demand(body, route, t) for t in sorted(ts)]


def cruise(body, speed, radius=None):
    """Steady circle, still air. Returns drag, centripetal, and total force in N."""
    if speed < 0 or (radius is not None and radius <= 0):
        raise ValueError("Проверьте радиус и скорость")
    a = body.drag(speed)
    b = 0 if radius is None else body.effective_kg * speed * speed / radius
    return a, b, hypot(a, b)


def rudder(body, radius, speed, area=0.08, cl=0.6, cd=0.20):
    """Four passive, ideally aligned surfaces. Returns side force, added drag, motor demand."""
    drag, radial, _ = cruise(body, speed, radius)
    if min(area, cl, cd) < 0:
        raise ValueError("Площадь и коэффициенты должны быть неотрицательны")
    q = 0.5 * body.rho * speed**2 * area
    return q * cl, q * cd, hypot(drag + q * cd, radial - q * cl)


def _check_similarity(route):
    if (
        route.centre_x != route.wind_x
        or route.centre_y != route.wind_y
        or route.climb
        or route.imbalance_g
    ):
        raise ValueError(
            "Для подобия нужны неподвижный воздух относительно центра и постоянная высота без дисбаланса"
        )


def _arc_peak(body, route, pace, divisions=32):
    """Fast search for the peak force of an S-curve with constant curvature.

    In a constant-acceleration phase F^2 is convex in v^2. The two endpoints
    therefore suffice there. In the varying-acceleration phases sample both
    halves at normalized acceleration i/divisions. Check with samples() afterwards.
    """
    top = pace.top * route.length / route.duration
    e, m = pace.edge, body.effective_kg
    x = body.k * top**2
    y = (m * top**2 / route.radius) if route.angle else 0
    start = m * top / ((1 - e) * pace.up * route.duration)
    end = -m * top / ((1 - e) * pace.down * route.duration)
    best = x * x + y * y
    for i in range(1, divisions + 1):
        a = i / divisions
        low = 0.5 * e * a**2 / (1 - e)
        for q in (low * low, (1 - low) ** 2):
            best = max(best, max((start * a + x * q) ** 2, (end * a + x * q) ** 2) + (y * q) ** 2)
    return sqrt(best)


def tune_pace(body, route, edge=0.15):
    """Minimize the peak in a family of bounded-jerk profiles. Grid + local refinement."""
    _check_similarity(route)
    if route.style == "rolling":
        raise ValueError("При постоянной скорости нет участков разгона")
    best = float("inf")
    u = v = 0.25
    for step, n, div in ((0.025, 40, 16), (0.0025, 14, 28), (0.00025, 16, 48)):
        ru, rv = (0.0, 0.0) if n == 40 else (u, v)
        j0 = 1 if n == 40 else -n
        best = float("inf")
        for i in range(j0, n + 1):
            for j in range(j0, n + 1):
                a, b = round(ru + i * step, 8), round(rv + j * step, 8)
                if min(a, b) <= 0 or a + b > 1:
                    continue
                pace = Pace(a, b, edge)
                peak = _arc_peak(body, route, pace, div)
                if peak < best:
                    best, u, v = peak, a, b
    return Pace(u, v, edge)


def time_limit(body, radius, angle_deg, force_n, n=4096):
    """Infimum of rest-to-rest time for a circular arc in the stated horizontal model.

    The net propulsive force is a freely oriented disk of radius force_n.
    There is no yaw demand, slew-rate limit, wind, climbing or passive wing.
    Returns time in seconds, peak speed and fraction of arc at the switch.
    Scaling: y=v/sqrt(FR/m), c=kR/m, phi=asin(y^2), normalized time t*sqrt(F/mR).
    Integrating d(y^2)/d(theta)=2*(sqrt(1-y^4)-c*y^2) and the backwards
    braking counterpart gives the angles at speed y. The faster branch is
    inadmissible on each end, so intersect the two speed envelopes.
    """
    if not (
        radius > 0
        and 0 < angle_deg <= 360
        and force_n > 0
        and n >= 4
        and all(isfinite(x) for x in (radius, angle_deg, force_n))
    ):
        raise ValueError("Предел рассчитывается для дуги от 0 до 360° при ненулевой тяге")
    m = body.effective_kg
    c = body.k * radius / m
    angle = radians(angle_deg)

    def distance(phi, sign):
        return (
            0.5 * (phi - sign * c * log(max(1e-300, cos(phi) - sign * c * sin(phi)))) / (1 + c * c)
        )

    lo, hi = 0.0, atan2(1.0, c)
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if distance(mid, 1) + distance(mid, -1) < angle:
            lo = mid
        else:
            hi = mid
    peak = sqrt(sin(lo))
    # Integral of time minus distance/peak. The integrand stays bounded
    # even when the cruise limit is approached exponentially closely.
    extra = 0.0
    for i in range(n):
        y = peak * (i + 0.5) / n
        root = sqrt(1 - y**4)
        extra += (1 - y / peak) * (1 / (root - c * y * y) + 1 / (root + c * y * y))
    tau = angle / peak + peak * extra / n
    return (
        tau * sqrt(m * radius / force_n),
        peak * sqrt(force_n * radius / m),
        1 - distance(lo, -1) / angle,
    )


def ideal_arc_force(body, route):
    _check_similarity(route)
    if route.style == "rolling":
        return cruise(body, route.length / route.duration, route.radius if route.angle else None)[2]
    return (time_limit(body, route.radius, route.angle, 1)[0] / route.duration) ** 2


class SmoothArc:
    """Round the ideal rest-to-rest velocity with a time window.

    The shorter, initially non-smooth trace is extended by zero velocity, then
    averaged with a box filter. Integrate the piecewise-linear velocity exactly
    to preserve travel and reach zero speed and acceleration at both ends.
    """

    def __init__(self, body, radius, angle_deg, share=0.1, resolution=1500):
        if not (0 < share < 0.8 and isinstance(resolution, int) and resolution >= 60):
            raise ValueError("Ширина окна или разрешение вне диапазона")
        self.share = share
        self.n = n = resolution
        c = body.k * radius / body.effective_kg
        tau = time_limit(body, radius, angle_deg, body.effective_kg * radius)[0]
        self.tau = tau
        dt = tau / n

        def rk(y, sign):
            def rhs(z):
                return sqrt(max(0.0, 1 - z**4)) - sign * c * z * z

            k1 = dt * rhs(y)
            k2 = dt * rhs(y + 0.5 * k1)
            k3 = dt * rhs(y + 0.5 * k2)
            k4 = dt * rhs(y + k3)
            return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

        raw = [0.0]
        for _ in range(n):
            raw.append(rk(raw[-1], 1))
        speed = 0.0
        for i in range(n, -1, -1):
            if speed >= raw[i]:
                break
            raw[i] = speed
            speed = rk(speed, -1)
        # Normalize the arc length to 1 after discretizing the switch.
        norm = sum(raw) / n
        self.angle_check = norm * tau
        self.v = [a / norm for a in raw]
        self.x, self.q = [0.0], [0.0]
        for a, b in zip(self.v, self.v[1:]):
            self.q.append(self.q[-1] + self.x[-1] / n + (2 * a + b) / (6 * n * n))
            self.x.append(self.x[-1] + 0.5 * (a + b) / n)

    def integrals(self, t):
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t >= 1:
            return 0.0, 1.0, self.q[-1] + (t - 1)
        i = min(self.n - 1, int(t * self.n))
        d = t - i / self.n
        a = self.v[i]
        dv = (self.v[i + 1] - a) * self.n * d
        return (
            a + dv,
            self.x[i] + d * (a + 0.5 * dv),
            self.q[i] + self.x[i] * d + d * d * (0.5 * a + dv / 6),
        )

    def motion(self, t):
        if t <= 0 or t >= 1:
            return Motion(float(t > 0), 0.0, 0.0)
        h = self.share
        vb, xb, qb = self.integrals(t / (1 - h))
        va, xa, qa = self.integrals((t - h) / (1 - h))
        return Motion((qb - qa) * (1 - h) / h, (xb - xa) / h, (vb - va) / (h * (1 - h)))


def smooth_route(body, route, window=0.3):
    """Use a reference optimized in still air, also when testing disturbances."""
    return replace(
        route,
        style="smooth",
        pace=SmoothArc(body, route.radius, route.angle, window / route.duration),
    )


def report(body, route):
    traj = samples(body, route, 2000)
    peak = max(traj, key=lambda s: s.thrust)
    return {
        "peak_mn": peak.thrust * 1000,
        "peak_s": peak.t,
        "v_max": max(s.speed for s in traj),
        "inward_mn": 1000 * max(s.inward for s in traj),
        "accel_mn": 1000 * max(s.tangential for s in traj),
        "brake_mn": -1000 * min(s.tangential for s in traj),
    }


if __name__ == "__main__":
    p = ArgumentParser(description="Требуемая сила в горизонтальном манёвре AIR-A")
    p.add_argument("--diameter", type=float, default=60, help="диаметр гелиевой сферы, см")
    p.add_argument("--cd", type=float, default=0.47)
    p.add_argument(
        "--radius", type=float, default=1.2, help="радиус пути центра в м, при 0° длина отрезка"
    )
    p.add_argument("--time", type=float, default=3.0, help="время в с")
    p.add_argument("--angle", type=float, default=90, help="0° для прямой, до 360° для дуги")
    p.add_argument("--wind", type=float, default=0, help="равномерный поток вдоль +Y, м/с")
    p.add_argument("--walk", type=float, default=0, help="скорость центра маршрута вдоль +Y, м/с")
    p.add_argument("--climb", type=float, default=0, help="набор высоты в м")
    p.add_argument("--imbalance", type=float, default=0, help="статический перевес в г")
    p.add_argument(
        "--style", default="tuned", choices=["rolling", "quintic", "tuned", "ramp", "smooth"]
    )
    p.add_argument("--window", type=float, default=0.3, help="окно сглаживания для дуги, с")
    a = p.parse_args()
    b = Sphere(a.diameter, cd=a.cd)
    r = Route(a.radius, a.time, a.angle, "ramp" if a.style in ("tuned", "smooth") else a.style)
    if a.style == "smooth":
        r = smooth_route(b, r, a.window)
    if a.style == "tuned":
        r = replace(r, pace=tune_pace(b, r))
        print("Доли времени на разгон и торможение для спокойного воздуха", r.pace)
    if not any((a.wind, a.walk, a.imbalance, a.climb)) and a.angle:
        print(
            f"Нижняя граница горизонтальной силы для дуги в модели {1000 * ideal_arc_force(b, r):.2f} мН."
        )
    r = replace(r, wind_y=a.wind, centre_y=a.walk, climb=a.climb, imbalance_g=a.imbalance)
    ans = report(b, r)
    print(
        f"Длина относительно центра {r.length:.3f} м. Пиковая скорость в комнате {ans['v_max']:.3f} м/с."
    )
    print(f"Пик тяги {ans['peak_mn']:.2f} мН в момент {ans['peak_s']:.3f} с.")
    print(
        f"Идеальный остаток для оборудования {b.equipment_limit_g:.2f} г. Звук и работа приводов требуют измерений."
    )
