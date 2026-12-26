"""AIR-A desktop stress tests. Uniform horizontal wind and idealized actuator response.

Only an ideal on-board state estimate is assumed. The turn is about a stationary
marker. No person, contacts, floor, ceiling, turbulence or physical control loop.
"""

from collections import deque
from dataclasses import dataclass
from math import exp, hypot, isfinite, tau
from typing import NamedTuple

from .maneuvers import demand


@dataclass(frozen=True)
class Stress:
    """All durations in seconds, cap in N per module, wind along laboratory X,Y."""

    cap: float = 0.150
    delay: float = 0.06
    lag: float = 0.10
    wind_x: float = 0.0
    wind_y: float = 0.0
    drag_factor: float = 1.0
    inertia_factor: float = 1.0
    feedback: bool = True
    preview: bool = True
    position_frequency: float = 3.0
    yaw_frequency: float = 3.0
    slew: float = 0.0  # optional N/s, 0 means no extra limit
    observation_s: float = 0.0  # 0 means fresh data at every integration step
    latency_s: float = 0.0  # separate from actuator/command transport delay

    def __post_init__(self):
        if not (
            all(isfinite(x) for x in vars(self).values())
            and min(self.cap, self.drag_factor, self.inertia_factor) > 0
            and min(
                self.delay,
                self.lag,
                self.slew,
                self.yaw_frequency,
                self.position_frequency,
                self.observation_s,
                self.latency_s,
            )
            >= 0
        ):
            raise ValueError("Недопустимый параметр проверки")


class Frame(NamedTuple):
    t: float
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    omega: float
    error: float
    yaw_error: float
    radius: float
    commands: tuple
    actual: tuple
    capacity: float


def _clip(q, low, high):
    return min(max(q, low), high)


def simulate(body, route, ring, stress=Stress(), step=0.005, extra=2.0, rotor=None, periodic=False):
    """Integrate planar motion including yaw, inertia and four signed forces.

    Commands use the nominal route (no disturbance rejection by a perfect wind
    sensor). Preview advances only a pre-planned reference by delay + lag. A PD
    correction based on the latest time-matched state errors is delayed with it.
    Optional sampling/latency affects feedback only, not the preplanned path.
    The whole demand vector is proportionally scaled on module saturation. Forces
    follow one-pole lag or the optional torque-limited rotor. States advanced with
    midpoint RK2, input piecewise constant. A periodic lap begins already moving,
    with actuators initialized at the required first force (clipped to capacity).
    """
    if (
        any((route.wind_x, route.wind_y, route.climb, route.imbalance_g))
        or not route.angle
        or (not periodic and (route.centre_x or route.centre_y or route.style == "rolling"))
        or (periodic and (route.angle != 360 or route.style != "rolling"))
    ):
        raise ValueError("Нужна горизонтальная дуга из покоя либо непрерывный оборот")
    if (
        min(step, ring.inertia) <= 0
        or extra < 0
        or max(stress.yaw_frequency, stress.position_frequency) * step > 0.2
    ):
        raise ValueError("Проверьте шаг, длительность и момент инерции")
    delay = round(stress.delay / step)
    cadence = round(stress.observation_s / step)
    latency = round(stress.latency_s / step)
    if (
        max(
            abs(delay * step - stress.delay),
            abs(cadence * step - stress.observation_s),
            abs(latency * step - stress.latency_s),
        )
        > 1.0e-8
    ):
        raise ValueError("Задержки и период измерений должны быть кратны шагу")
    cadence = max(1, cadence)
    feedback = deque([(0.0, 0.0, 0.0)] * latency)
    correction = (0.0, 0.0, 0.0)
    preview = (stress.delay + stress.lag) if stress.preview else 0
    ratio = exp(-step / stress.lag) if stress.lag > 0 else 0.0
    half_ratio = exp(-step / (2 * stress.lag)) if stress.lag > 0 else 0.0
    zeros = (0.0,) * 4
    if rotor is not None:
        if rotor.cap != stress.cap or rotor.reverse_ratio != ring.reverse_ratio:
            raise ValueError("Ограничения раскладки и роторов должны совпадать")
        if step > rotor.response / 3 or stress.slew > 0 or stress.lag != rotor.response:
            raise ValueError("Выберите либо модель силы, либо вращения с тем же временем отклика")
    spin = zeros
    start = demand(body, route, 0)
    actual = zeros
    if periodic:
        cap0, raw = ring.demands(start)
        actual = tuple(q * stress.cap / max(cap0, stress.cap) for q in raw)
        if rotor is not None:
            spin = tuple(rotor.speed_for(q) for q in actual)
    old = deque([actual] * delay)
    x, y, vx, vy = start.x, start.y, start.vx, start.vy
    yaw, omega = ring.turn(start)[0], ring.yaw_rate(start)
    m, k, iz = body.effective_kg * stress.inertia_factor, body.k * stress.drag_factor, ring.inertia
    wp, wa = stress.position_frequency, stress.yaw_frequency
    frames = []

    def ref(t):
        u = t / route.duration
        if not periodic or u <= 1:
            return demand(body, route, min(u, 1.0))
        turns = int(u)
        p = demand(body, route, u - turns)
        return p._replace(
            t=t,
            x=p.x + turns * route.duration * route.centre_x,
            y=p.y + turns * route.duration * route.centre_y,
            theta=p.theta + turns * tau,
        )

    def acceleration(u, v, angle, w, forces):
        fx, fy, q = ring.combine(forces, angle)
        rx, ry = u - stress.wind_x, v - stress.wind_y
        kd = k * hypot(rx, ry)
        return (fx - kd * rx) / m, (fy - kd * ry) / m, (q - ring.rot_drag * w * abs(w)) / iz

    for j in range(1 + round((route.duration + extra) / step)):
        t = j * step
        now = ref(t)
        future = ref(t + 0.5 * step + preview)
        yaw0, _ = ring.turn(now)
        yaw1, torque = ring.turn(future)
        fx, fy = future.fx, future.fy
        if stress.feedback:
            if j % cadence == 0:
                correction = (
                    body.effective_kg * (wp * wp * (now.x - x) + 2 * 0.9 * wp * (now.vx - vx)),
                    body.effective_kg * (wp * wp * (now.y - y) + 2 * 0.9 * wp * (now.vy - vy)),
                    iz * (wa * wa * (yaw0 - yaw) + 2 * 0.9 * wa * (ring.yaw_rate(now) - omega)),
                )
            feedback.append(correction)
            dx, dy, dq = feedback.popleft()
            fx += dx
            fy += dy
            torque += dq
        cap, requested = ring.split(fx, fy, torque, yaw1)
        if cap > stress.cap:
            requested = tuple(c * stress.cap / cap for c in requested)
        frames.append(
            Frame(
                t,
                x,
                y,
                vx,
                vy,
                yaw,
                omega,
                hypot(now.x - x, now.y - y),
                yaw - yaw0,
                hypot(x - route.centre_x * t, y - route.centre_y * t),
                requested,
                actual,
                cap,
            )
        )
        old.append(requested)
        target = old.popleft()
        mid = tuple(c + (b - c) * half_ratio for b, c in zip(actual, target))
        end = tuple(c + (b - c) * ratio for b, c in zip(actual, target))
        if rotor is not None:
            half_spin, spin = zip(*(rotor.advance(u, c, step) for u, c in zip(spin, target)))
            mid = tuple(rotor.thrust(u) for u in half_spin)
            end = tuple(rotor.thrust(u) for u in spin)
        if stress.slew > 0:
            limit = stress.slew * step
            mid = tuple(_clip(c, b - limit / 2, b + limit / 2) for b, c in zip(actual, mid))
            end = tuple(_clip(c, b - limit, b + limit) for b, c in zip(actual, end))
        ax, ay, aw = acceleration(vx, vy, yaw, omega, mid)
        u, v, w = vx + 0.5 * step * ax, vy + 0.5 * step * ay, omega + 0.5 * step * aw
        ax, ay, aw = acceleration(u, v, yaw + 0.5 * step * omega, w, mid)
        x, y, yaw = x + step * u, y + step * v, yaw + step * w
        vx, vy, omega = vx + step * ax, vy + step * ay, omega + step * aw
        actual = end
    return frames


def metrics(frames, duration, cap):
    finish = min(frames, key=lambda p: abs(p.t - duration))
    dt = frames[1].t - frames[0].t
    return dict(
        max_cm=max(p.error for p in frames) * 100,
        min_radius=min(p.radius for p in frames),
        end_cm=finish.error * 100,
        speed_end=hypot(finish.vx, finish.vy),
        after_cm=frames[-1].error * 100,
        saturated_s=dt * sum(p.capacity > cap + 1e-10 for p in frames[:-1]),
        yaw_deg=max(abs(p.yaw_error) for p in frames) * 57.295779513,
    )
