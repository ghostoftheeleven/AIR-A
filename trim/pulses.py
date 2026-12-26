"""Pure numerical vertical hold with intermittent thrust. No hardware drivers.

The controller sees a scalar sampled range only. It has no access to the true
state, load / temperature, draft, realized actuator lag or plant coefficients.
Experiment design below is intentionally narrow. It assumes zero tilt, a
stationary flat reference and an independent symmetric vertical thrust axis.
"""

from dataclasses import dataclass
from itertools import groupby
from math import copysign, exp, sqrt

import numpy as np

from research.flight_limits import G

from .gas import Charge, Room, check
from .vertical import Body


@dataclass(frozen=True)
class Cycle:
    peak_speed: float
    coast_s: float
    pulse_s: float
    duty: float


IDLE_BODY = Body()


def ideal_cycle(excess, force=0.03, limit=0.08, body=IDLE_BODY):
    """No drag, instantaneous signed corrections with constant thrust magnitude.

    The acceleration while coasting is a>0, while firing -(b-a)<0. Half of each
    equal-speed segment fits 2*limit = V²/(2a) + V²/(2(b-a)).
    """
    check(excess, force, limit)
    a = abs(excess) * G / body.mz
    b = force / body.mz
    if not 0 < a < b or limit <= 0:
        raise ValueError(
            "A nonzero load, positive error budget and thrust reserve are needed"
        )
    v = 2 * sqrt(limit * a * (1 - a / b))
    return Cycle(v, 2 * v / a, 2 * v / (b - a), a / b)


@dataclass(frozen=True)
class Plant:
    """Linearized aerostat with quadratic drag. No room boundaries."""

    mz: float = Body().mz
    cd: float = 0.8
    excess_g: float = 0.10
    draft: float = 0.0
    gradient: float = 0.0
    heat_w: float = 0.0
    heat_tau: float = 120.0
    loss_g_day: float = 0.0
    sensor_sd: float = 0.005
    bias: float = 0.0
    missing: float = 0.02
    delay_samples: int = 2  # order-to-actuator pure delay
    thrust_tau: float = 0.25
    scale: float = 1.0

    def __post_init__(self):
        check(*vars(self).values())
        if min(self.mz, self.cd, self.thrust_tau, self.heat_tau, self.scale) <= 0:
            raise ValueError("Positive plant parameters required")
        if not (
            0 <= self.missing < 1
            and isinstance(self.delay_samples, int)
            and self.delay_samples >= 0
            and min(self.sensor_sd, self.loss_g_day) >= 0
        ):
            raise ValueError("Invalid sensor / delay / loss")


@dataclass(frozen=True)
class Settings:
    dt: float = 0.1
    force: float = 0.030
    mz: float = Body().mz
    tau: float = 0.25
    delay_samples: int = 2
    gate: float = 0.061
    head: float = 0.82
    min_speed: float = 0.0025
    coast_target: float = 0.021
    min_pulse_s: float = 0.3
    max_pulse_s: float = 3.0
    lockout: float = 1.0
    sigma: float = 0.005
    jerk: float = 0.00018
    accel_limit: float = 0.012
    gain_sd: float = 0.23
    gain_rate: float = 0.001

    def __post_init__(self):
        check(*vars(self).values())
        if (
            min(
                self.dt,
                self.force,
                self.mz,
                self.tau,
                self.gate,
                self.head,
                self.sigma,
                self.min_pulse_s,
                self.max_pulse_s,
                self.jerk,
                self.accel_limit,
            )
            <= 0
            or min(
                self.min_speed,
                self.lockout,
                self.coast_target,
                self.delay_samples,
                self.gain_sd,
                self.gain_rate,
            )
            < 0
            or not isinstance(self.delay_samples, int)
            or self.min_pulse_s > self.max_pulse_s
            or self.min_pulse_s < self.dt
        ):
            raise ValueError("Invalid pulse study settings")


def lag(dt, tau):
    """Integrals of the exponential lag for constant input over dt."""
    r = exp(-dt / tau)
    i = tau * (1 - r)
    j = tau * (dt - i)
    return r, i, j


class Observer:
    """Kalman estimate of [height, speed, external acceleration, thrust gain].

    Known modeled thrust is integrated separately and exactly on each step.
    White jerk drives the unknown acceleration. Joseph-form covariance update.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        h = cfg.dt
        self.x = np.array([0.0, 0.0, 0.0, 1.0])
        self.P = np.diag([0.01**2, 0.01**2, 0.004**2, cfg.gain_sd**2])
        self.A = np.eye(4)
        self.A[:3, :3] = np.array([[1, h, h * h / 2], [0, 1, h], [0, 0, 1.0]])
        self.Q = np.zeros((4, 4))
        self.Q[3, 3] = cfg.gain_rate**2 * h
        self.Q[:3, :3] = cfg.jerk**2 * np.array(
            [
                [h**5 / 20, h**4 / 8, h**3 / 6],
                [h**4 / 8, h**3 / 3, h * h / 2],
                [h**3 / 6, h * h / 2, h],
            ]
        )
        self.R = cfg.sigma**2
        self.U = np.eye(4)
        self.f = 0.0
        self.queue = [0.0] * cfg.delay_samples
        self.r, self.i, self.j = lag(h, cfg.tau)

    def range_update(self, obs):
        if obs is None:
            return
        k = self.P[:, 0] / (self.P[0, 0] + self.R)
        self.x += k * (obs - self.x[0])
        self.U[:, 0] = -k
        self.U[0, 0] += 1.0
        self.P = self.U @ self.P @ self.U.T + self.R * np.outer(k, k)

    def predict(self, command):
        self.queue.append(command)
        u = self.queue.pop(0)
        h, m = self.cfg.dt, self.cfg.mz
        self.A[0, 3] = (u * h * h * 0.5 + (self.f - u) * self.j) / m
        self.A[1, 3] = (u * h + (self.f - u) * self.i) / m
        self.x = self.A @ self.x
        self.f = u + (self.f - u) * self.r
        self.P = self.A @ self.P @ self.A.T + self.Q

    @property
    def future_delta_v(self):
        return (
            (self.f * self.cfg.tau + sum(self.queue) * self.cfg.dt)
            * self.gain
            / self.cfg.mz
        )

    @property
    def gain(self):
        return max(0.45, min(2.2, self.x[3]))


class Pulses:
    """Choose one bounded pulse when the predicted position exits the inner band."""

    def __init__(self, cfg, apex=True):
        self.apex = apex
        self.cfg = cfg
        self.left = 0
        self.idle = 0
        self.cmd = 0.0
        self.filter = Observer(cfg)

    def choose(self):
        c = self.cfg
        if self.left > 0:
            self.left -= 1
            return self.cmd
        if self.idle > 0:
            self.idle -= 1
            return 0.0
        z, v, a = self.filter.x[:3]
        v += self.filter.future_delta_v
        b = c.force * self.filter.gain / c.mz
        a = max(-c.accel_limit, min(c.accel_limit, a))
        # Estimate when braking must start. The true stop point depends on
        # plant uncertainty. Never claim hard geometric containment.
        lead = c.head
        v1 = v + a * lead
        stop = (
            z
            + v * lead
            + 0.5 * a * lead**2
            + 0.5 * v1 * abs(v1) / max(b - abs(a), 0.25 * b)
        )
        if abs(stop) < c.gate:
            return 0.0
        sign = copysign(1.0, stop)
        if sign * v1 < -0.5 * c.min_speed and abs(z) < c.gate * 1.6:
            return 0.0
        # Estimate a return speed which coasts approximately to the opposite
        # side. Skip pulses if the observed trajectory is already returning.
        outward = max(0.0, sign * a)
        speed = max(c.min_speed, sqrt(2 * outward * (c.coast_target + abs(stop))))
        delta = sign * v + speed + sign * a * (c.delay_samples * c.dt + c.tau)
        if delta <= 0:
            return 0.0
        width = delta / max(0.25 * b, b - outward)
        if self.apex:
            w = sign * v
            x = sign * z
            g = sign * a
            d = c.delay_samples * c.dt + c.tau
            # If the trajectory is already braking, prefer the natural apex.
            if g < 0 and x + max(0.0, w) ** 2 / (-2 * g) < 1.17 * c.gate:
                return 0.0
            if 0 < g < 0.88 * b:
                width = return_width(x, w, g, b, d, c.coast_target)
            else:
                width = (w + g * d + c.min_speed) / max(0.25 * b, b - g)
            if width <= 0:
                return 0.0
        width = max(c.min_pulse_s, min(c.max_pulse_s, width))
        self.left = max(1, round(width / c.dt)) - 1
        self.idle = round(c.lockout / c.dt)
        self.cmd = -sign * c.force
        return self.cmd

    def step(self, obs):
        self.filter.range_update(obs)
        u = self.choose()
        self.filter.predict(u)
        return u


def return_width(x, w, g, b, d, target):
    """Impulse width with an outward bias g, command acceleration -b, b>g.

    After the actuator decays, the integrated ZOH impulse displaces the
    trajectory by -b*tau*(t-d-tau/2). At zero velocity require x=-target.
    The late root places the minimum after the pulse, if physically possible.
    """
    check(x, w, g, b, d, target)
    if not 0 < g < b or d < 0 or target < 0:
        raise ValueError("Infeasible return trajectory")
    r = w + g * d
    q = 1 - g / b
    radicand = r * r - q * (w * w - 2 * g * (x + target))
    return max(0.0, (r + sqrt(max(0.0, radicand))) / (b - g))


FIXED = Settings(gain_sd=0.0, gain_rate=0.0)
BASELINE = Settings(
    gate=0.053,
    head=1.1,
    min_speed=0.006,
    coast_target=0.035,
    jerk=0.0003,
    gain_sd=0.0,
    gain_rate=0.0,
)


# Reference quantities at the center plane for linearization of the free charge.
ROOM = Room()
GAS = Charge.fill()
LIFT_PER_K = GAS.state().displaced / ROOM.T
SLOPE_P = -ROOM.rho * G
ADIABATIC = GAS.volume() * SLOPE_P / GAS.cp
K_REF = 0.5 * ROOM.rho * Body().area


def integrate(x, u, p, dt, t):
    """Split-step scheme. Exact lag & heat kernels, drag at midpoint.

    Ideal slack-cell lift is linearized in Tg-Ta. Small changes of Z, density
    with z and the influence of state on heat capacity are neglected. Validate
    against HeightCase. t marks the start of this interval.
    """
    z, v, delta, f = x

    def advance(h, vavg, deltaavg):
        r, i, j = lag(h, p.thrust_tau)
        thrust = p.scale * u
        d = f - thrust
        lift = (
            p.excess_g - p.loss_g_day * (t + 0.5 * h) / 86400
        ) * 0.001 + LIFT_PER_K * deltaavg
        rel = vavg - p.draft
        acc = (G * lift - p.cd * K_REF * rel * abs(rel) + thrust) / p.mz
        vel = v + acc * h + d * i / p.mz
        pos = z + v * h + 0.5 * acc * h * h + d * j / p.mz
        eq = p.heat_tau * (p.heat_w / GAS.cp + (ADIABATIC - p.gradient) * (pos - z) / h)
        temp = delta + (eq - delta) * (1 - exp(-h / p.heat_tau))
        return pos, vel, temp, thrust + d * r

    _, vm, dm, _ = advance(dt * 0.5, v, delta)
    return advance(dt, vm, dm)


@dataclass(frozen=True)
class Trace:
    time: np.ndarray
    true: np.ndarray
    observation: np.ndarray
    estimated: np.ndarray
    command: np.ndarray
    cutoff: bool

    def metrics(self, force):
        dt = self.time[1]
        z = self.true[:, 0]
        on = self.command != 0
        # The command applies during [t,t+dt). The actual thrust is sampled at
        # the start of each interval. Subthreshold intervals are NOT silence.
        low = np.abs(self.true[:-1, 3]) <= force * 0.05
        gaps = np.array([dt * len(list(b)) for key, b in groupby(low) if key])
        return {
            "duration_s": self.time[-1],
            "cutoff": int(self.cutoff),
            "peak_cm": 100 * np.abs(z).max(),
            "rms_cm": 100 * np.sqrt(np.mean(z**2)),
            "outside_pct": 100 * np.mean(np.abs(z) > 0.1),
            "cmd_pct": 100 * np.mean(on),
            "starts": int(on[0]) + int(np.count_nonzero(on[1:] & ~on[:-1])),
            "low_pct": 100 * np.mean(low),
            "longest_low_s": max(gaps, default=0.0),
            "median_low_s": float(np.median(gaps)) if len(gaps) else 0.0,
            "mean_mN": 1000 * np.mean(self.true[:-1, 3]),
            "abs_mean_mN": 1000 * np.mean(np.abs(self.true[:-1, 3])),
        }


def experiment(
    p=Plant(),
    cfg=Settings(),
    seconds=300.0,
    seed=0,
    steps=1,
    guard=0.4,
    enable=True,
    apex=True,
    policy=None,
):
    """One finite offline experiment with a range-only observation at each dt."""
    check(seconds, guard)
    if seconds < cfg.dt or guard <= 0 or type(steps) is not int or steps < 1:
        raise ValueError("Invalid duration, travel or integrator")
    n = round(seconds / cfg.dt)
    rng = np.random.default_rng(seed)
    noise = rng.normal(p.bias, p.sensor_sd, n)
    miss = rng.random(n) < p.missing
    time = np.arange(n + 1) * cfg.dt
    true = np.zeros((n + 1, 4))
    obs = np.full(n, np.nan)
    est = np.zeros((n + 1, 4))
    est[0, 3] = 1.0
    command = np.zeros(n)
    queue = [0.0] * p.delay_samples
    ctl = Pulses(cfg, apex) if policy is None else policy(cfg)
    x = (0.0, 0.0, 0.0, 0.0)
    h = cfg.dt / steps
    for i in range(n):
        y = None
        if not miss[i]:
            y = x[0] + noise[i]
            obs[i] = y
        u = ctl.step(y) if enable else 0.0
        est[i + 1] = ctl.filter.x
        command[i] = u
        queue.append(u)
        active = queue.pop(0)
        for k in range(steps):
            x = integrate(x, active, p, h, time[i] + k * h)
        true[i + 1] = x
        if abs(x[0]) > guard:
            n = i + 1
            break
    return Trace(
        time[: n + 1],
        true[: n + 1],
        obs[:n],
        est[: n + 1],
        command[:n],
        abs(x[0]) > guard,
    )
