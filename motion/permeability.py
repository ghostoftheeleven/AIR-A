"""Sensitivity to passive losses. A diagnostic, not a second drag correction.

Use the shape of one ideal relative aperture-flow mode. Each patch class
gets its measured-in-the-simulation mean absolute normal speed. The cube of
this average is a lower estimate of the mean cube (Jensen) at that assumed
through-flow. K is unknown. A separate, scalar, unsteady damping model
investigates the effect of this missing physics on an oscillating rig.
"""

import csv
from argparse import ArgumentParser
from math import pi
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from prototype.series import write_table
from research import shell as s

from .body import damping


def read(file):
    with file.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def power(rows):
    by_area = {}
    for row in rows:
        part = row["surface"]
        if part == "all":
            continue
        if part in by_area:
            raise ValueError("Mixed conditions or duplicate surface")
        area, speed = float(row["open_m2"]), float(row["average_abs_ms"])
        if not np.isfinite([area, speed]).all() or area <= 0 or speed < 0:
            raise ValueError("Invalid area or speed")
        by_area[part] = 0.5 * s.RHO * area * speed**3
    if not by_area:
        raise ValueError("No sections")
    return sum(by_area.values())


def screen(folder):
    data = read(folder / "exchange" / "summary.csv")
    omega = 2 * pi / 12
    # Conditional hull work, including yaw in the panel sensitivity.
    v = np.array([1.2 * omega, 0.0, -omega])
    hull = float(damping().loads(v) @ v)
    out = []
    for name in sorted({r["shape"] for r in data}):
        for sub in (2, 4, 8):
            sample = [r for r in data if r["shape"] == name and int(r["sub"]) == sub]

            def group(scenario, sample=sample):
                return [r for r in sample if r["scenario"] == scenario]

            coast = group("orbit12")
            total = next(r for r in coast if r["surface"] == "all")
            q = power(coast)
            out.append(
                {
                    "shape": name,
                    "sub": sub,
                    "area_m2": float(total["open_m2"]),
                    "exchange_Ls": float(total["gross_L_s"]),
                    "mean_ms": float(total["average_abs_ms"]),
                    "p90_ms": float(total["p90_abs_ms"]),
                    "orbit_K1_W": q,
                    "orbit_reference_W": hull,
                    "K_for_reference": hull / q,
                    "K_for_half_reference": 0.5 * hull / q,
                    "side_coeff_kg_m": power(group("unit_side")),
                    "vertical_coeff_kg_m": power(group("unit_height")),
                }
            )
    return out


def periodic(lam, samples=1024):
    """Solve g'=cos(phi)-lambda*g*abs(g) over a half wave with odd symmetry.

    g = modal through-flow velocity / peak body velocity.
    phi = omega*t, lambda=C*amplitude/(m_closed - m_open).
    """
    if not np.isfinite(lam) or lam < 0 or samples < 100:
        raise ValueError("Invalid oscillator")
    phi = np.linspace(0, pi, samples, endpoint=False)
    if lam == 0:
        return phi, np.sin(phi)

    def integrate(initial, points=None):
        def rhs(t, y):
            return np.cos(t) - lam * y * abs(y)

        solution = solve_ivp(
            rhs,
            (0.0, pi),
            [initial],
            method="DOP853",
            rtol=3.0e-10,
            atol=3.0e-12,
            t_eval=points,
        )
        if not solution.success:
            raise ArithmeticError("Oscillator integration failure")
        return solution.y[0]

    x = brentq(lambda z: integrate(z)[-1] + z, -1.5, 1.5, xtol=1.0e-12)
    return phi, integrate(x, phi)


def apparent(m_open, m_closed, c, amplitude, period):
    """Fit the in-phase inertial and dissipative components over one cycle.

    Body speed U=A*w*sin(phi). Modal flow x=U_peak*g. The energy model
    T=.5 M_open U²+.5 (M_closed-M_open) (x-U)² gives the required force
    F=M_open U'+C x |x|, with (M_closed-M_open)(x'-U')=-C x |x|.
    """
    if (
        not np.isfinite([m_open, m_closed, c, amplitude, period]).all()
        or not 0 < m_open < m_closed
        or amplitude <= 0
        or period <= 0
        or c < 0
    ):
        raise ValueError("Check geometry, period or amplitude")
    delta = m_closed - m_open
    lam = c * amplitude / delta
    phi, g = periodic(lam)
    w = 2 * pi / period
    speed = amplitude * w
    vel = speed * np.sin(phi)
    acc = speed * w * np.cos(phi)
    x = speed * g
    required = m_open * acc + c * x * abs(x)
    fitted = (required @ acc) / (acc @ acc)
    damper = required @ vel / (vel @ vel)
    rms = np.sqrt(np.mean((required - fitted * acc - damper * vel) ** 2))
    work = period * np.mean(required * vel)
    diss = period * c * np.mean(abs(x) ** 3)
    if not np.isclose(work, diss, rtol=5.0e-6, atol=1.0e-10):
        raise ArithmeticError("Power inconsistency")
    if fitted < m_open - 1.0e-6 or fitted > m_closed + 1.0e-6 or damper < -1.0e-8:
        raise ArithmeticError("Outside limiting response")
    return {
        "model_lambda": lam,
        "effective_kg": fitted,
        "improvement_fraction": (m_closed - fitted) / delta,
        "equivalent_linear_Ns_m": damper,
        "residual_rms_mN": 1000 * rms,
        "peak_mN": 1000 * max(abs(required)),
        "through_speed_ratio": max(abs(g)),
        "loss_J": diss,
    }


def oscillation(folder, scenarios):
    port = read(folder / "port" / "summary.csv")
    relief = read(folder / "relief" / "summary.csv")
    table = {r["name"]: r for r in port + relief}
    out = []
    for rec in scenarios:
        if rec["sub"] != 8:
            continue
        name = rec["shape"]
        base = table[name]
        closed = table["solid_" + ("10" if float(base["extra_mm"]) else "0")]
        for axis, key in [("X", "side"), ("Z", "vertical")]:
            low = float(base[axis])
            high = float(closed[axis])
            for amplitude in (0.02, 0.05, 0.10, 0.20):
                for K in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
                    p = apparent(
                        low, high, K * rec[key + "_coeff_kg_m"], amplitude, 4.0
                    )
                    out.append(
                        dict(
                            name=name,
                            axis=axis,
                            open_kg=low,
                            closed_kg=high,
                            K=K,
                            amplitude_m=amplitude,
                            period_s=4.0,
                            **p,
                        )
                    )
    return out


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("output/bench/sheets"))
    folder = cli.parse_args().out
    diagnostic = screen(folder)
    write_table(folder / "work.csv", diagnostic)
    write_table(folder / "oscillation.csv", oscillation(folder, diagnostic))
