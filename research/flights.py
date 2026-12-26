"""Reanalyse raw *flight logs* from Wang et al. (2026), not AIR-A measurements.

Takes their archived public repository as input and writes derived metrics only.
numpy is needed only for reading and fitting the experimental tracks.
"""

import csv
import math
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

COMMIT = "2f601a11435e4b3793399ab048db0007ec5395eb"
REPO = "https://github.com/ChaoxiWXR/Winged-Blimps-Dual-Regime-Hybrid-Aerodynamic-Modeling-Dataset"
FIELDS = ("time", "x", "y", "z", "yaw", "vi_x", "vi_y", "fl", "fr", "rb0")
TAU = math.tau


def circle(x, y):
    """Fit the centre and radius by geometric least squares, algebraic initial guess."""
    design = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    a, b, _ = np.linalg.lstsq(design, x * x + y * y, rcond=None)[0]
    radius = np.hypot(x - a, y - b).mean()
    for _ in range(8):
        r = np.maximum(1e-10, np.hypot(x - a, y - b))
        J = np.column_stack(((a - x) / r, (b - y) / r, -np.ones(len(r))))
        inc = np.linalg.lstsq(J, radius - r, rcond=None)[0]
        a, b, radius = np.array([a, b, radius]) + inc
        if np.linalg.norm(inc) < 1e-9:
            break
    return a, b, radius


def read_log(stream):
    header = stream.readline().decode("utf-8-sig").strip().split(",")
    return np.loadtxt(stream, delimiter=",", usecols=[header.index(k) for k in FIELDS], ndmin=2).T


def segment(data, settling=2.0, tail=0.5):
    """Select the last geometric revolution with constant commands, at most one per log."""
    t, x, y, z, yaw, u, v, fl, fr, rb = data
    active = np.flatnonzero((fl > 0) | (fr > 0))
    if len(active) < 30:
        return "no_command", {}
    ix = np.flatnonzero((t >= t[active[0]] + settling) & (t <= t[active[-1]] - tail))
    if len(ix) < 30:
        return "short", {}
    t, x, y, z, yaw, u, v, fl, fr, rb = data[:, ix]
    if not np.all(np.isfinite(data[:, ix])) or np.min(np.diff(t)) < 0:
        return "invalid", {}
    if np.ptp(fl) > 0 or np.ptp(fr) > 0 or np.ptp(rb) > 0.0005:
        return "not_constant", {}
    # Yaw helps seed the search but the accepted angle comes from XY position.
    psi = np.unwrap(yaw)
    sign = 1 if psi[-1] > psi[0] else -1
    i = int(np.argmin(np.abs(sign * (psi[-1] - psi) - TAU)))
    if len(ix) - i < 30:
        return "incomplete", {}
    if abs(sign * (psi[-1] - psi[i]) - TAU) > 0.6:
        i = 0
    for _ in range(12):
        if len(ix) - i < 30:
            return "incomplete", {}
        a, b, R = circle(x[i:], y[i:])
        angle = np.unwrap(np.arctan2(y - b, x - a))
        progress = sign * (angle[-1] - angle)
        j = int(np.argmin(abs(progress - TAU)))
        if j == i:
            break
        i = j
    else:
        return "nonconverged", {}
    sweep = progress[i]
    if abs(sweep - TAU) > 0.04 or t[-1] - t[i] < 1 or R <= 0:
        return "incomplete", {}
    gap = np.diff(t[i:])
    dt = t[-1] - t[i]
    r = np.hypot(x[i:] - a, y[i:] - b)
    err = np.std(r) / R
    vfit = R * sweep / dt
    poly = np.hypot(np.diff(x[i:]), np.diff(y[i:])).sum() / dt
    speeds = np.hypot(u[i:], v[i:])
    mean = np.sum((speeds[1:] + speeds[:-1]) * gap) * 0.5 / dt
    inconsistency = max(abs(poly - mean), abs(poly - vfit)) / vfit
    mono = np.mean(sign * np.diff(angle[i:]) >= 0)
    cv = np.std(speeds) / mean if mean > 0 else float("inf")
    span = np.ptp(z[i:])
    stable = bool(
        gap.max() <= 0.08 and err <= 0.06 and mono >= 0.99 and cv <= 0.10 and inconsistency <= 0.03
    )
    stats = dict(
        t0=t[i],
        t1=t[-1],
        radius_m=R,
        period_s=dt,
        angle_deg=np.degrees(sweep),
        speed_ms=vfit,
        xy_poly_ms=poly,
        speed_check_ms=mean,
        cent_acc_ms2=vfit**2 / R,
        height_span_m=span,
        dz_m=z[-1] - z[i],
        radial_cv=err,
        speed_cv=cv,
        forward_share=mono,
        max_gap_s=gap.max(),
        inconsistency=inconsistency,
        recorded_rb0=rb[-1],
        cmd_left=fl[-1],
        cmd_right=fr[-1],
        first_row=ix[i] + 2,
        last_row=ix[-1] + 2,
    )
    if not stable:
        return "irregular", stats
    return ("level" if span <= 0.15 else "spiral"), stats


def analyse(archive, output, settling=2.0, tail=0.5):
    rows = []
    with ZipFile(archive) as source:
        names = sorted(f for f in source.namelist() if f.endswith(".csv") and "/data/" in f)
        if not names or not all(COMMIT in x.split("/")[0] for x in names):
            raise ValueError("Ожидается ZIP исходного коммита " + COMMIT)
        for f in names:
            if "/spiral_" not in f:
                continue
            with source.open(f) as stream:
                status, metrics = segment(read_log(stream), settling, tail)
            rows.append(dict(log=f.split("/data/")[-1], status=status, **metrics))
    header = list(dict.fromkeys(k for row in rows for k in row))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(x, 8) if isinstance(x, (float, np.floating)) else x
                    for k, x in row.items()
                }
            )
    print("Всего CSV", len(names), "спиралей", len(rows), Counter(r["status"] for r in rows))


if __name__ == "__main__":
    parser = ArgumentParser(description="Повторить анализ траекторий RGBlimp")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/dynamics/flight_log_metrics.csv"))
    parser.add_argument("--settling", type=float, default=2.0)
    parser.add_argument("--tail", type=float, default=0.5)
    a = parser.parse_args()
    analyse(a.archive, a.out, a.settling, a.tail)
