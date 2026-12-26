"""Altitude selection for a neutrally buoyant indoor platform (up is positive).

No connection to equipment. The closed-loop example is pure heave about a fixed
point. Four equal thrusters are already running and can turn through a common
elevation. The simultaneous translation extension is quasi-static only.
"""

from argparse import ArgumentParser
from collections import deque
from dataclasses import dataclass, replace
from itertools import product
from math import asin, atan2, degrees, exp, hypot, radians, sin, tan
from pathlib import Path
from typing import NamedTuple

from .flight_limits import G
from .maneuvers import quintic, samples
from .precision import routes
from .study import pilot, write_data


class Rise(NamedTuple):
    height: float
    speed: float
    acceleration: float
    force: float


def lift_command(b, rise, duration, time, mass_bias_g=0.0):
    """Quintic displacement from rest. Return to rest at the requested height."""
    if duration <= 0:
        raise ValueError("Нужно положительное время")
    h, v, a = quintic(min(1.0, max(0.0, time / duration)))
    h, v, a = h * rise, v * rise / duration, a * rise / duration**2
    return Rise(h, v, a, b.effective_kg * a + b.drag(v) + mass_bias_g * 0.001 * G)


def volume_equivalent(b, force):
    """Litres of *external displacement* equivalent to force [N], unchanged mass."""
    return force / (G * b.rho) * 1e3


def gradient_g_m(b):
    """Magnitude of isothermal lift change per metre at fixed external volume."""
    return b.outer_volume * b.rho**2 * G / b.pressure_kpa


def limits(b, rise, duration, tilt_deg=30.0, bias_g=0.0, n=4000):
    if not 0 < tilt_deg <= 90:
        raise ValueError("Угол отклонения должен быть от 0 до 90°")
    tr = [lift_command(b, rise, duration, duration * i / n, bias_g) for i in range(n + 1)]
    up = max(p.force for p in tr)
    down = min(p.force for p in tr)
    peak = max(abs(up), abs(down))
    each = peak / (4 * sin(radians(tilt_deg)))
    return dict(
        rise_m=rise,
        duration_s=duration,
        bias_g=bias_g,
        angle_deg=tilt_deg,
        speed_ms=max(abs(p.speed) for p in tr),
        up_mn=up * 1000,
        down_mn=down * 1000,
        per_unit_mn=each * 1e3,
        external_increase_l=volume_equivalent(b, up),
        external_decrease_l=-volume_equivalent(b, down),
    )


def elevation_tables():
    b, z = pilot()
    for (rise, duration), tilt, bias in product(
        ((0.2, 2), (0.2, 3), (0.2, 4), (0.5, 2), (0.5, 3), (0.5, 4), (0.5, 5), (0.5, 6), (1.0, 6)),
        (15.0, 30.0),
        (0.0, 0.5),
    ):
        yield limits(b, rise, duration, tilt, bias)


def mixed(tangential, vertical, max_angle_deg=30.0):
    """Equal vertical contribution to cancel all roll/pitch moments.

    For alternating, positive-only tangential commands, add the same component
    to each in its own positive direction. The net horizontal force and yaw are
    unchanged. Thus every channel has enough directional range at finite tilt.
    Returns (thrust magnitude N, signed elevation rad) in local positive axes.
    """
    if len(tangential) != 4 or not 0 < max_angle_deg < 90:
        raise ValueError("Нужно четыре канала с углом меньше 90°")
    h = vertical / 4.0
    added = abs(h) / tan(radians(max_angle_deg)) - min(tangential)
    return tuple((hypot(f + added, h), atan2(h, max(f + added, 0.0))) for f in tangential)


def combined_trials():
    for b, z, r in routes():
        z = replace(z, reverse_ratio=0.0)
        for climb, bias in product((0.0, 0.20, 0.50), (0.0, 0.5)):
            route = replace(r, climb=climb, imbalance_g=bias)
            tr = samples(b, route, 1600)
            q = [mixed(z.demands(p).commands, p.fz) for p in tr]
            yield dict(
                angle_deg=r.angle,
                duration_s=r.duration,
                climb_m=climb,
                bias_g=bias,
                vertical_peak_mn=max(abs(p.fz) for p in tr) * 1e3,
                max_per_unit_mn=max(t for g in q for t, a in g) * 1e3,
                total_module_peak_mn=max(sum(t for t, a in g) for g in q) * 1e3,
            )


@dataclass(frozen=True)
class Vertical:
    magnitude: float = 0.030  # net sustained thrust [N] of each unit
    limit_deg: float = 30.0
    slew_deg_s: float = 100.0
    lag_s: float = 0.08
    delay_s: float = 0.06
    position_sample_s: float = 0.05
    wind_ms: float = 0.0
    bias_g: float = 0.0
    inertia: float = 1.0
    cd: float = 0.80
    frequency: float = 2.2
    integral: float = 1.5


class State(NamedTuple):
    t: float
    command_m: float
    height_m: float
    speed_ms: float
    elevation_deg: float
    thrust_mn: float
    error_cm: float
    saturated: bool


def vertical_simulation(b, rise, duration, cfg=Vertical(), step=0.005, extra=2.0):
    """One-dimensional PD+I tracking with sampled position and velocity.

    Pre-spun, equally loaded channels. No body-rotation torques, wake interaction,
    state-estimation error, initial spool-up or power-down predictions. The
    commanded pitch has lag, finite slew and delay. Forces remain at prescribed
    magnitude while turning. Bias and wind are *not* passed to the controller.
    """
    if (
        min(step, cfg.lag_s, cfg.slew_deg_s, cfg.magnitude, cfg.inertia, cfg.cd) <= 0
        or not 0 < cfg.limit_deg < 90
        or min(extra, cfg.delay_s, cfg.position_sample_s) < 0
    ):
        raise ValueError("Проверьте параметры отклика")
    delay = round(cfg.delay_s / step)
    cadence = round(cfg.position_sample_s / step)
    total = round((duration + extra) / step)
    if (
        max(
            abs(delay * step - cfg.delay_s),
            abs(cadence * step - cfg.position_sample_s),
            abs(total * step - duration - extra),
        )
        > 1.0e-8
    ):
        raise ValueError("Периоды должны быть кратны шагу модели")
    cadence = max(1, cadence)
    ff = cfg.delay_s + cfg.lag_s
    mass = b.effective_kg * cfg.inertia
    k = b.k * cfg.cd / b.cd
    bias = cfg.bias_g * 0.001 * G
    load = 4 * cfg.magnitude
    limit = load * sin(radians(cfg.limit_deg))
    slew = radians(cfg.slew_deg_s)
    w = cfg.frequency
    pending = deque([0.0] * delay)
    z = v = tilt = err = area = correction = 0.0
    frames = []
    for j in range(total + 1):
        t = j * step
        now = lift_command(b, rise, duration, t)
        if j % cadence == 0:
            err = now.height - z
            correction = b.effective_kg * (
                w * w * err + 1.8 * w * (now.speed - v) + cfg.integral * area
            )
        demand = lift_command(b, rise, duration, t + ff + step * 0.5).force + correction
        saturated = abs(demand) > limit
        if not saturated or demand * err < 0:
            area += err * step
        target = asin(min(limit, max(-limit, demand)) / load)
        pending.append(target)
        goal = pending.popleft()

        def delta(dt):
            value = (goal - tilt) * (1 - exp(-dt / cfg.lag_s))
            return min(slew * dt, max(-slew * dt, value))

        def accel(rate, angle):
            s = rate - cfg.wind_ms
            return (load * sin(angle) - bias - k * s * abs(s)) / mass

        frames.append(
            State(
                t,
                now.height,
                z,
                v,
                degrees(tilt),
                1000 * load * sin(tilt),
                (now.height - z) * 100,
                saturated,
            )
        )
        mid = v + step * 0.5 * accel(v, tilt)
        z += mid * step
        v += accel(mid, tilt + delta(step * 0.5)) * step
        tilt += delta(step)
    return frames


def metrics(frames, duration):
    last = min(frames, key=lambda p: abs(p.t - duration))
    err = max(abs(p.error_cm) for p in frames)
    speed = abs(last.speed_ms)
    end = abs(last.error_cm)
    after = abs(frames[-1].error_cm)
    return dict(
        max_cm=err,
        end_cm=end,
        speed_end=speed,
        after_cm=after,
        max_tilt_deg=max(abs(p.elevation_deg) for p in frames),
        meets_targets=int(err <= 10 and end <= 5 and speed <= 0.05 and after <= 3),
    )


def tracking(step=0.005):
    b, z = pilot()
    for (rise, duration), power, wind, bias, m, cd in product(
        ((0.20, 3.0), (0.50, 4.0), (0.50, 5.0)),
        (0.020, 0.030, 0.040),
        (-0.10, 0.0, 0.10),
        (-0.5, 0.0, 0.5),
        (1.0, 1.30),
        (0.47, 0.80, 1.05),
    ):
        cfg = Vertical(magnitude=power, wind_ms=wind, bias_g=bias, inertia=m, cd=cd)
        tr = vertical_simulation(b, rise, duration, cfg, step)
        yield dict(
            rise_m=rise,
            duration_s=duration,
            each_mn=power * 1000,
            wind_ms=wind,
            bias_g=bias,
            mass_factor=m,
            cd=cd,
            **metrics(tr, duration),
        )


def arrest(b, speed, tilt_deg=0.0, cfg=Vertical(), step=0.005):
    """Unplanned stop from climb. Return height gained and reaction+braking time.

    Full downward vector requested at t=0. The actuator continues at its initial
    angle during the delay. The estimate is for this exact scenario only.
    """
    if speed < 0 or abs(tilt_deg) > cfg.limit_deg or min(step, cfg.lag_s, cfg.slew_deg_s) <= 0:
        raise ValueError("Проверьте начальное состояние и задержку")
    if speed == 0:
        return 0.0, 0.0
    delay = round(cfg.delay_s / step)
    if abs(delay * step - cfg.delay_s) > 1.0e-8:
        raise ValueError("Задержка должна быть кратна шагу")
    s = speed
    angle = radians(tilt_deg)
    goal = -radians(cfg.limit_deg)
    rate = radians(cfg.slew_deg_s)
    z = 0.0

    def accel(v, beta):
        relative = v - cfg.wind_ms
        weight = cfg.bias_g * 0.001 * G
        drag = b.k * cfg.cd / b.cd * relative * abs(relative)
        return (4 * cfg.magnitude * sin(beta) - weight - drag) / (b.effective_kg * cfg.inertia)

    for j in range(round(30 / step)):

        def pitch(dt):
            return (
                angle
                if j < delay
                else angle - max(0.0, min(rate * dt, (angle - goal) * (1.0 - exp(-dt / cfg.lag_s))))
            )

        a = accel(s + step * 0.5 * accel(s, angle), pitch(step * 0.5))
        if s + a * step <= 0:
            dt = -s / a
            return z + dt * s * 0.5, j * step + dt
        z += step * (s + 0.5 * a * step)
        s += a * step
        angle = pitch(step)
    raise ArithmeticError("Подъём не остановлен за 30 с")


def unplanned_stops(step=0.005):
    b, _ = pilot()
    for speed, tilt, m, w, bias in product(
        (0.10, 0.234375, 0.30, 0.40), (0.0, 30.0), (1.0, 1.30), (0.0, 0.10), (0.0, -0.5)
    ):
        gain, t = arrest(b, speed, tilt, Vertical(inertia=m, wind_ms=w, bias_g=bias), step)
        yield dict(
            speed_ms=speed,
            initial_elevation_deg=tilt,
            inertia=m,
            wind_ms=w,
            bias_g=bias,
            rise_cm=gain * 100,
            stop_s=t,
        )


if __name__ == "__main__":
    p = ArgumentParser(description="Вертикальная динамика AIR-A")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--step", type=float, default=0.005)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "altitude", elevation_tables())
    write_data(a.out, "combined", combined_trials())
    write_data(a.out, "braking", unplanned_stops(a.step))
    write_data(a.out, "elevation", tracking(a.step))
    write_data(
        a.out,
        "elevation_trace",
        (p._asdict() for p in vertical_simulation(pilot()[0], 0.50, 4.0, step=a.step)),
    )
