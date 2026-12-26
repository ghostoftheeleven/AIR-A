"""Planar force distribution for four horizontal, equally spaced tangential modules.

Forces are NET at each outlet, not the thrust of the naked propeller. A separate
vertical trim device is needed. This is a desktop design study, not a flight controller.
"""

from dataclasses import dataclass
from math import cos, hypot, isfinite, pi, radians, sin
from typing import NamedTuple

from .maneuvers import samples

# Static test points, UIUC Vol. 2 by Deters et al. GWS Direct Drive 5 x 3.
# https://m-selig.ae.illinois.edu/props/volume-2/data/gwsdd_5x3_static_0323rd.txt
GWS = (
    (1546.667, 0.102379, 0.054877),
    (1960.0, 0.106432, 0.054953),
    (2523.333, 0.103345, 0.050033),
    (2973.333, 0.105053, 0.047745),
    (3566.667, 0.108192, 0.047448),
    (3936.667, 0.109839, 0.047473),
    (4443.333, 0.109073, 0.046650),
    (4973.333, 0.109492, 0.048010),
)


# https://m-selig.ae.illinois.edu/props/volume-2/data/gwsdd_9x5_static_0797rd.txt
GWS9 = (
    (1430.0, 0.092491, 0.040151),
    (1756.667, 0.093638, 0.039669),
    (2033.333, 0.095029, 0.039341),
)


def prop_test(i, rho=1.20412, d=0.127, data=GWS):
    """RPM, thrust [N], shaft power [W], torque [Nm], tip speed [m/s], BPF [Hz]."""
    rpm, ct, cp = data[i]
    n = rpm / 60
    p = cp * rho * n**3 * d**5
    return rpm, ct * rho * n * n * d**4, p, p / (2 * pi * n), pi * n * d, 2 * n


def shell_diameter(gas_diameter=0.6, duct_outer=0.14, length=0.12, gap=0.005):
    """Bounding sphere on 4 tangent cylinders around a spherical gas cell, in metres."""
    return hypot(gas_diameter + 2 * (duct_outer + gap), length)


def volume_loss(radius, outlet_radius, axis_distance, length, n=500):
    """Intersection of one straight cylindrical duct with the nominal gas ball.

    The axis runs along Y through X=axis_distance, Z=0, centred on Y=0.
    Midpoint quadrature in the disk, exact intersection length along Y.
    Only a geometry study. No assumptions on gas containment or structure.
    """
    if n < 8 or min(radius, outlet_radius, length) <= 0 or axis_distance < 0:
        raise ValueError("Проверьте геометрию канала")
    step = 2 * outlet_radius / n
    v = 0.0
    for i in range(n):
        dx = (i + 0.5) * step - outlet_radius
        r2 = radius**2 - (axis_distance + dx) ** 2
        if r2 <= 0:
            continue
        zmax = min(r2, outlet_radius**2 - dx**2) ** 0.5
        h = 2 * zmax / n
        v += h * sum(
            min(length, 2 * (max(0.0, r2 - ((j + 0.5) * h - zmax) ** 2)) ** 0.5) for j in range(n)
        )
    return v * step


class Split(NamedTuple):
    required: float  # per module, forward-equivalent net N in the weaker direction
    commands: tuple  # signed physical N in each module's own orientation


@dataclass(frozen=True)
class Ring:
    arm: float = 0.375
    offset_deg: float = 0.0
    reverse_ratio: float = 1.0
    tracks: bool = False
    inertia: float = 0.006
    rot_drag: float = 0.002
    # Positive axes alternate to allow all planar directions even without reverse.
    signs: tuple = (1, -1, 1, -1)

    def __post_init__(self):
        if not (
            self.arm > 0
            and 0 <= self.reverse_ratio <= 1
            and self.inertia >= 0
            and self.rot_drag >= 0
            and len(self.signs) == 4
            and all(abs(x) == 1 for x in self.signs)
            and all(isfinite(x) for x in vars(self).values() if isinstance(x, (int, float)))
        ):
            raise ValueError("Проверьте параметры горизонтального привода")

    def turn(self, point):
        """Optionally rotate with the line of sight to the centre of the circle."""
        yaw = radians(self.offset_deg)
        moment = 0.0
        if self.tracks:
            yaw += point.theta
            moment = self.inertia * point.yaw_acc + self.rot_drag * point.yaw_rate * abs(
                point.yaw_rate
            )
        return yaw, moment

    def demands(self, point):
        angle, torque = self.turn(point)
        return self.split(point.fx, point.fy, torque, angle)

    def yaw_rate(self, point):
        return point.yaw_rate if self.tracks else 0.0

    def split(self, fx, fy, torque=0.0, yaw=0.0):
        """Minimize the largest normalized module load with one exact free parameter.

        g0-g2 = local Fy, g3-g1 = local Fx, arm*sum(g) = yaw torque.
        g = base + z*(+1,-1,+1,-1). The feasible z is an intersection of
        intervals with slopes 1 and reverse_ratio. The least capacity B makes
        all lower endpoints no larger than every upper endpoint.
        """
        c, s = cos(yaw), sin(yaw)
        x, y = (c * fx + s * fy) / 2, (c * fy - s * fx) / 2
        a = torque / (4 * self.arm)
        base = (a + y, a - x, a - y, a + x)
        null = (1, -1, 1, -1)
        centre = tuple(-b * n for b, n in zip(base, null))
        down = tuple(self.reverse_ratio if s * n == 1 else 1.0 for s, n in zip(self.signs, null))
        up = tuple(1.0 if s * n == 1 else self.reverse_ratio for s, n in zip(self.signs, null))
        cap = 0.0
        for i in range(4):
            for j in range(4):
                gap = centre[i] - centre[j]
                if gap <= 1e-15:
                    continue
                slope = down[i] + up[j]
                if slope == 0:
                    raise ValueError("Эта компоновка без реверса не даёт нужного вектора")
                cap = max(cap, gap / slope)
        lo = max(q - k * cap for q, k in zip(centre, down))
        hi = min(q + k * cap for q, k in zip(centre, up))
        z = min(max(0.0, lo), hi)  # least Euclidean norm among the minimizing splits
        return Split(cap, tuple(s * (b + n * z) for s, b, n in zip(self.signs, base, null)))

    def combine(self, commands, yaw=0.0):
        g = [a * b for a, b in zip(self.signs, commands)]
        x, y = g[3] - g[1], g[0] - g[2]
        c, s = cos(yaw), sin(yaw)
        return c * x - s * y, s * x + c * y, self.arm * sum(g)


def module_peak(points, ring):
    return max(ring.demands(p).required for p in points)


def forecast(body, route, ring, steps=1200):
    """No prediction of flow interaction or dBA. Module capability must be measured."""
    points = samples(body, route, steps)
    return module_peak(points, ring), max(abs(p.fz) for p in points)


def reversals(points, ring, threshold=0.005):
    """Count sign changes across the dead band for each module over one pass."""
    old, changes = [0] * 4, [0] * 4
    for p in points:
        for i, c in enumerate(ring.demands(p).commands):
            if abs(c) <= threshold:
                continue
            sign = 1 if c > 0 else -1
            if old[i] and old[i] != sign:
                changes[i] += 1
            old[i] = sign
    return tuple(changes)


def max_payload(body, reserve_g, fixed_g, fill=0.90, purity=0.95, n=4):
    """Mass ceiling per complete module after fixed equipment and reserve."""
    return (body.lift_g * fill * purity - body.envelope_g - fixed_g - reserve_g) / n


def static_reference(force_n, installed_ratio=0.80, rho=1.20412, large=False):
    """Piecewise linear UIUC interpolation. Ratio is hypothetical, not a duct model."""
    if installed_ratio <= 0 or force_n <= 0:
        raise ValueError("Проверьте тягу модуля и долю тяги после установки")
    f = force_n / installed_ratio
    d, data = (0.2286, GWS9) if large else (0.127, GWS)
    records = [prop_test(i, rho, d, data) for i in range(len(data))]
    for a, b in zip(records, records[1:]):
        if a[1] <= f <= b[1]:
            ratio = (f - a[1]) / (b[1] - a[1])
            rpm = a[0] + (b[0] - a[0]) * ratio
            w = a[2] + (b[2] - a[2]) * ratio
            return rpm, w, w * 60 / (2 * pi * rpm)
    raise ValueError("Требуется экстраполяция за пределы выбранных данных UIUC")


@dataclass(frozen=True)
class Spinner:
    """Alternative dynamic model with explicit angular inertia and torque limit.

    At full speed choose a reference shaft torque and angular velocity from open
    static data. A quadratic efficiency surrogate is used away from this point.
    The torque limit, inertia and retained fraction are hypotheses. No motor,
    controller, duct, cross-flow, reverse or noise qualification is implied.
    """

    cap: float = 0.15
    reverse_ratio: float = 0.6
    inertia: float = 2e-6
    torque: float = 0.004
    retained: float = 0.80
    response: float = 0.04
    large: bool = False

    def __post_init__(self):
        if not (
            0 <= self.reverse_ratio <= 1
            and min(self.inertia, self.torque, self.response) > 0
            and all(isfinite(x) for x in vars(self).values())
        ):
            raise ValueError("Проверьте параметры вращения")
        rpm, w, m = static_reference(self.cap, self.retained, large=self.large)
        if self.torque <= m:
            raise ValueError("Момента недостаточно для выхода на заданную тягу")
        object.__setattr__(self, "rate", rpm * 2 * pi / 60)
        object.__setattr__(self, "shaft", w)
        object.__setattr__(self, "load", m)

    def thrust(self, u):
        return self.cap * u * u * (1.0 if u >= 0 else -self.reverse_ratio)

    def speed_for(self, cmd):
        if cmd >= 0:
            return min(1.0, (cmd / self.cap) ** 0.5)
        if cmd < -1e-10 and self.reverse_ratio == 0:
            raise ValueError("Запрошена обратная тяга для одностороннего привода")
        return (
            -min(1.0, (-cmd / (self.cap * self.reverse_ratio)) ** 0.5)
            if self.reverse_ratio
            else 0.0
        )

    def slope(self, u, target):
        resisting = self.load * u * abs(u)
        j = self.inertia * self.rate
        motor = max(-self.torque, min(self.torque, j * (target - u) / self.response + resisting))
        return (motor - resisting) / j

    def advance(self, u, cmd, dt):
        v = self.speed_for(cmd)
        mid = u + 0.5 * dt * self.slope(u, v)
        end = u + dt * self.slope(mid, v)
        return mid, end
