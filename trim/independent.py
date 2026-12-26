"""Independent integration and covariance propagation for the hold study.

Uses the same range-only pulse decision as guarded.py. Everything else is
implemented a second way: rank-one Kalman measurement update, scalar expansion
of A P Aᵀ, algebraic impulse moments, RK4 plant with an exact force curve.
Accelerate large campaigns with optional numba. Handles scripted external
force pulses; these are loads on the body, not a model of unsteady wind.
"""

from collections import namedtuple
from dataclasses import fields
from math import exp, sqrt

import numpy as np

from research.flight_limits import G

from .guarded import Guard, Guarded, decision
from .pulses import ADIABATIC, GAS, K_REF, LIFT_PER_K, Plant, Trace, experiment
from .trials import lhs, named, write

try:
    from numba import njit
except ImportError:

    def njit(*args, **kwargs):
        return lambda f: f


def raw_type(cls):
    return namedtuple("Raw" + cls.__name__, [f.name for f in fields(cls)])


class Excitation(
    namedtuple(
        "Excitation",
        ["load", "period", "on", "drop", "bias_jump", "up_scale", "down_scale"],
    )
):
    __slots__ = ()


PLAIN = Excitation(0.0, 60.0, 0.0, 0.0, 0.0, 1.0, 1.0)
# Fixed challenge: 4 s of alternating +/- 3 mN every 60 s starting at t=30 s,
# 1 s range blackout from the same instant, +10 mm bias in the second half.
CHALLENGE = Excitation(0.003, 60.0, 4.0, 1.0, 0.01, 1.08, 0.92)
C_RAW = raw_type(Guard)
P_RAW = raw_type(Plant)
CAP = GAS.cp
decide = njit(cache=True)(decision)


@njit(cache=True)
def slope(t, v, d, f, p, load):
    lift = 0.001 * (p.excess_g - p.loss_g_day * t / 86400) + LIFT_PER_K * d
    rel = v - p.draft
    return (
        (G * lift - p.cd * K_REF * rel * abs(rel) + f + load) / p.mz,
        p.heat_w / CAP + (ADIABATIC - p.gradient) * v - d / p.heat_tau,
    )


@njit(cache=True)
def update(t, z, v, delta, f, p, u, dt, load):
    """Classical RK4 for position, velocity, temperature with exact f(t)."""
    h = dt * 0.5
    k = exp(-h / p.thrust_tau)
    mid = u + (f - u) * k
    final = u + (f - u) * k * k
    a1, d1 = slope(t, v, delta, f, p, load)
    v2 = v + h * a1
    a2, d2 = slope(t + h, v2, delta + h * d1, mid, p, load)
    v3 = v + h * a2
    a3, d3 = slope(t + h, v3, delta + h * d2, mid, p, load)
    v4 = v + dt * a3
    a4, d4 = slope(t + dt, v4, delta + dt * d3, final, p, load)
    return (
        z + dt * (v + 2 * (v2 + v3) + v4) / 6,
        v + dt * (a1 + 2 * (a2 + a3) + a4) / 6,
        delta + dt * (d1 + 2 * (d2 + d3) + d4) / 6,
        final,
    )


@njit(cache=True)
def covariance(p, q, h, x, y):
    # A00...A33 with A03=x, A13=y for a unit actuator gain.
    a = 0.5 * h * h
    p00, p01, p02, p03 = p[0], p[1], p[2], p[3]
    p11, p12, p13 = p[4], p[5], p[6]
    p22, p23, p33 = p[7], p[8], p[9]
    c0 = p00 + h * p01 + a * p02 + x * p03
    c1 = p01 + h * p11 + a * p12 + x * p13
    c2 = p02 + h * p12 + a * p22 + x * p23
    c3 = p03 + h * p13 + a * p23 + x * p33
    b1 = p11 + h * p12 + y * p13
    b2 = p12 + h * p22 + y * p23
    b3 = p13 + h * p23 + y * p33
    p[0] = c0 + h * c1 + a * c2 + x * c3 + q[0]
    p[1] = c1 + h * c2 + y * c3 + q[1]
    p[2] = c2 + q[2]
    p[3] = c3
    p[4] = b1 + h * b2 + y * b3 + q[4]
    p[5] = b2 + q[5]
    p[6] = b3
    p[7] = p22 + q[7]
    p[8] = p23
    p[9] = p33 + q[9]


@njit(cache=True)
def loop(p, c, steps, limit, noise, missing, challenge):
    n = len(noise)
    h = c.dt
    r = exp(-h / c.tau)
    i = c.tau * (1 - r)
    j = c.tau * (h - i)
    q = c.jerk**2 * np.array(
        [h**5 / 20, h**4 / 8, h**3 / 6, 0.0, h**3 / 3, h * h / 2, 0.0, h, 0.0, 0.0]
    )
    q[9] = c.gain_rate**2 * h
    cov = np.array(
        [0.01**2, 0.0, 0.0, 0.0, c.sd_start**2, 0.0, 0.0, 0.004**2, 0.0, c.gain_sd**2]
    )
    z = v = delta = f = 0.0
    x = w = a = fe = 0.0
    g = 1.0
    direction = spent = pause = 0
    true = np.zeros((n + 1, 4))
    prior = np.zeros((n + 1, 4))
    prior[0, 3] = 1.0
    command = np.zeros(n)
    obs = np.full(n, np.nan)
    count = n
    for k in range(n):
        t = k * h
        phase = (t + challenge.period * 0.5) / challenge.period
        elapsed = (phase - int(phase)) * challenge.period
        if elapsed + 1e-10 >= challenge.period:
            elapsed = 0.0
            phase += 1e-10
        load = 0.0
        if elapsed < challenge.on - 1e-10:
            load = challenge.load * (1 if int(phase) % 2 else -1)
        if not missing[k] and elapsed >= challenge.drop - 1e-10:
            obs[k] = z + noise[k] + (challenge.bias_jump if k >= n // 2 else 0.0)
            err = obs[k] - x
            d = 1.0 / (cov[0] + c.sigma**2)
            ax, aw, aa, ag = cov[0], cov[1], cov[2], cov[3]
            x += ax * d * err
            w += aw * d * err
            a += aa * d * err
            g += ag * d * err
            cov[0] -= ax * ax * d
            cov[1] -= ax * aw * d
            cov[2] -= ax * aa * d
            cov[3] -= ax * ag * d
            cov[4] -= aw * aw * d
            cov[5] -= aw * aa * d
            cov[6] -= aw * ag * d
            cov[7] -= aa * aa * d
            cov[8] -= aa * ag * d
            cov[9] -= ag * ag * d
        gain = min(2.2, max(0.45, g))
        impulse = fe * c.tau
        moment = impulse * c.tau
        for ell in range(c.delay_samples):
            m = k - c.delay_samples + ell
            if m >= 0:
                impulse += command[m] * h
                moment += command[m] * h * (c.tau + h * (ell + 0.5))
        sign = decide(
            c,
            x - moment * gain / c.mz,
            w + impulse * gain / c.mz,
            a,
            gain,
            sqrt(max(0.0, cov[9])),
            spent,
            direction,
            pause,
        )
        pause = max(0, pause - 1)
        if direction and not sign:
            pause = max(0, round(c.lockout / h) - 1)
        direction = sign
        spent = spent + 1 if sign else 0
        command[k] = -sign * c.force
        u = command[k - c.delay_samples] if k >= c.delay_samples else 0.0
        sx = (0.5 * h * h * u + (fe - u) * j) / c.mz
        sv = (h * u + (fe - u) * i) / c.mz
        fe = u + (fe - u) * r
        x += h * w + 0.5 * h * h * a + sx * g
        w += h * a + sv * g
        covariance(cov, q, h, sx, sv)
        prior[k + 1, 0] = x
        prior[k + 1, 1] = w
        prior[k + 1, 2] = a
        prior[k + 1, 3] = g
        actual = command[k - p.delay_samples] if k >= p.delay_samples else 0.0
        target = (
            actual
            * p.scale
            * (challenge.up_scale if actual > 0 else challenge.down_scale)
        )
        dh = h / steps
        for s in range(steps):
            z, v, delta, f = update(t + s * dh, z, v, delta, f, p, target, dh, load)
        true[k + 1, 0] = z
        true[k + 1, 1] = v
        true[k + 1, 2] = delta
        true[k + 1, 3] = f
        if abs(z) > limit:
            count = k + 1
            break
    return count, true, obs, prior, command, abs(z) > limit


NOMINAL_PLANT = Plant()
NOMINAL_GUARD = Guard()


def simulate(
    p=NOMINAL_PLANT,
    c=NOMINAL_GUARD,
    seconds=300.0,
    seed=0,
    steps=4,
    limit=0.4,
    challenge=PLAIN,
):
    if (
        type(steps) is not int
        or steps < 1
        or seconds < c.dt
        or limit <= 0
        or not all(np.isfinite(challenge))
        or challenge.period <= 0
    ):
        raise ValueError("Invalid trial settings")
    n = round(seconds / c.dt)
    rng = np.random.default_rng(seed)
    noise = rng.normal(p.bias, p.sensor_sd, n)
    miss = rng.random(n) < p.missing
    nn, true, obs, prior, cmd, cutoff = loop(
        P_RAW(**vars(p)), C_RAW(**vars(c)), steps, limit, noise, miss, challenge
    )
    return Trace(
        np.arange(nn + 1) * c.dt,
        true[: nn + 1],
        obs[:nn],
        prior[: nn + 1],
        cmd[:nn],
        cutoff,
    )


def crosscheck():
    for tag, p in named():
        a = experiment(p, Guard(), steps=4, policy=Guarded)
        b = simulate(p, steps=4)
        match = min(len(a.command), len(b.command))
        different = np.flatnonzero(a.command[:match] != b.command[:match])
        until = different[0] if len(different) else match
        yield {
            "case": tag,
            "common_samples": until,
            "total_a": len(a.command),
            "total_b": len(b.command),
            "same_commands": int(
                not len(different) and len(a.command) == len(b.command)
            ),
            "dz_mm": max(abs(a.true[: until + 1, 0] - b.true[: until + 1, 0])) * 1000,
            "observer_mm": max(
                abs(a.estimated[: until + 1, 0] - b.estimated[: until + 1, 0])
            )
            * 1000,
        }


def series(cfg, number, seed, noise, variant, challenge=PLAIN, steps=4):
    for i, (tag, p) in enumerate(lhs(number, seed)):
        tr = simulate(p, cfg, seed=noise + i, steps=steps, challenge=challenge)
        yield dict(
            case=tag,
            variant=variant,
            seed=noise + i,
            **vars(p),
            force_N=cfg.force,
            **tr.metrics(cfg.force),
            gain_final=tr.estimated[-1, 3],
            gain_true=p.scale * cfg.mz / p.mz,
        )


if __name__ == "__main__":
    write("independent", crosscheck())
    write("guarded_rk4", series(Guard(), 384, 13590, 226000, "guarded_rk4"))
