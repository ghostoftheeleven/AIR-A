"""Recompute the desired end of a pulse on each new range measurement.

Study only. No flight/actuator interface. The familiar baseline and fixed
durations are preserved in pulses.py to make failure cases reproducible.
"""

from dataclasses import dataclass
from math import sqrt

from .pulses import Observer, Settings


@dataclass(frozen=True)
class Guard(Settings):
    sigma: float = 0.011
    tau: float = 0.32
    delay_samples: int = 3
    jerk: float = 0.00015
    gate: float = 0.050
    head: float = 0.94
    coast_target: float = 0.019
    min_speed: float = 0.003
    min_pulse_s: float = 0.3
    max_pulse_s: float = 4.0
    lockout: float = 0.6
    sd_start: float = 0.002
    # Extra conservatism until observations separate gain and external bias
    uncertainty: float = 1.15
    brake_factor: float = 0.90
    early_width: float = 0.7
    switch_gain: float = 0.15

    def __post_init__(self):
        super().__post_init__()
        if not (
            0 < self.sd_start < 0.1
            and 0.1 <= self.brake_factor <= 2
            and self.min_pulse_s <= self.early_width <= self.max_pulse_s
            and 0 <= self.uncertainty <= 4
            and 0.001 <= self.switch_gain <= 1
        ):
            raise ValueError("Invalid receding pulse settings")


def decision(c, z, v, external, gain, gain_sd, spent, direction, pause):
    """z, v already include pending impulse and its first time moment.

    direction = +1 for cancelling an upward excursion, i.e. negative command.
    In flight, never reverse immediately. Hardware spin-down time is unknown.
    """
    if pause > 0:
        return 0
    a = max(-c.accel_limit, min(c.accel_limit, external))
    b = c.force * gain / c.mz
    d = c.delay_samples * c.dt + c.tau
    h = c.head
    e = z + v * h + 0.5 * a * h * h
    w0 = v + a * h
    # Brake early if available force is uncertain.
    reserve = max(0.28 * b, b * c.brake_factor - abs(a))
    stop = e + 0.5 * w0 * abs(w0) / reserve
    if not direction:
        if abs(stop) < c.gate:
            return 0
        sign = 1 if stop > 0 else -1
    else:
        sign = direction
        if spent * c.dt < c.min_pulse_s - 1e-10:
            return sign
        if spent * c.dt >= c.max_pulse_s - 1e-10:
            return 0
    x = sign * z
    w = sign * v
    g = sign * a
    if not direction:
        if sign * w0 < -0.5 * c.min_speed and x < 1.6 * c.gate:
            return 0
        if g < 0 and x + max(0.0, w) ** 2 / (-2 * g) < 1.17 * c.gate:
            return 0
    # A too-long first pulse is more expensive than a second correction.
    # Limit its duration if gain is still unobserved, unless drift is rapid.
    if (
        gain_sd > c.switch_gain
        and spent * c.dt >= c.early_width - 1e-10
        and w < 0.009
        and sign * stop < 1.3 * c.gate
    ):
        return 0
    # Infer the late root of the predicted zero-velocity position. Reduce
    # the return speed if the thrust gain is still uncertain, avoiding a
    # large reversal on the very first maneuver.
    bmax = b + c.uncertainty * gain_sd * c.force / c.mz
    if g <= 0:
        width = (w + g * d + c.min_speed) / (bmax - g)
    elif g > 0.88 * b:
        width = (w + g * d + c.min_speed) / max(0.2 * b, bmax - g)
    else:
        r = w + g * d
        q = 1 - g / bmax
        target = c.coast_target / (1 + 5 * gain_sd)
        radicand = r * r - q * (w * w - 2 * g * (x + target))
        width = (r + sqrt(max(0.0, radicand))) / (bmax - g)
    if direction:
        return sign if width > 0.5 * c.dt else 0
    if width < 0.5 * c.min_pulse_s:
        return 0
    return sign


class Guarded:
    def __init__(self, cfg):
        self.cfg = cfg
        self.filter = Observer(cfg)
        self.filter.P[1, 1] = cfg.sd_start**2
        self.spent = 0
        self.direction = 0
        self.pause = 0

    def step(self, obs):
        c = self.cfg
        o = self.filter
        o.range_update(obs)
        z, v, a = o.x[:3]
        # If all subsequent commands are zero, at late times their already
        # committed contribution to z(t) equals impulse*t minus first moment.
        moment = o.f * c.tau * c.tau
        for i, u in enumerate(o.queue):
            moment += u * c.dt * (c.tau + (i + 0.5) * c.dt)
        z -= moment * o.gain / c.mz
        v += o.future_delta_v
        direction = decision(
            c,
            z,
            v,
            a,
            o.gain,
            sqrt(max(o.P[3, 3], 0.0)),
            self.spent,
            self.direction,
            self.pause,
        )
        self.pause = max(0, self.pause - 1)
        if self.direction and not direction:
            self.pause = max(0, round(c.lockout / c.dt) - 1)
        self.spent = self.spent + 1 if direction else 0
        self.direction = direction
        u = -direction * c.force
        o.predict(u)
        return u
