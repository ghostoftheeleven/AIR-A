"""Offline identification of *installed* force and torque from a logged step.

Consumes a synchronized six-axis balance and an independently signed shaft
speed (or optically verified sign with an ordinary tach for one-way tests).
This module cannot command a rotor. It models neither battery nor driver.
SI lengths and time, mN and mN m. No interpolation across missing samples.
"""

import csv
import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import asin, atan2, degrees, isfinite
from pathlib import Path

import numpy as np

ROOT = Path("output/bench/motion/response")
COLUMNS = (
    "time_s",
    "phase",
    "signed_rpm",
    "Fx_mN",
    "Fy_mN",
    "Fz_mN",
    "Mx_mNm",
    "My_mNm",
    "Mz_mNm",
    "status",
)
PHASES = ("off_a", "spin", "first", "change", "second", "stop", "off_b")
SOURCE = ("synthetic", "bench")


def real(x):
    return type(x) in (float, int) and isfinite(x)


def norm(x):
    return np.linalg.norm(x, axis=-1)


@dataclass(frozen=True)
class Config:
    origin: str
    specimen: str
    record: str
    clockwise_convention: str
    calibration_id: str
    dynamic_calibration: bool
    first_sign: int
    final_sign: int
    signed_validation: bool
    command_s: float
    r_sensor_from_B_m: list
    transform: list
    force_bound_mN: float
    torque_bound_mNm: float
    position_bound_mm: float
    rpm_bound: float
    timing_bound_ms: float
    max_gap_ms: float
    torque_band_mNm: float
    dwell_s: float = 0.20
    relative_band: float = 0.10

    def __post_init__(self):
        if self.origin not in SOURCE or not all(
            isinstance(s, str) and s.strip()
            for s in (
                self.specimen,
                self.record,
                self.clockwise_convention,
                self.calibration_id,
            )
        ):
            raise ValueError(
                "Record specimen, name, tach orientation, calibration and source"
            )
        if self.dynamic_calibration is not True or self.signed_validation is not True:
            raise ValueError(
                "Need validated dynamic uncertainty and independent shaft sign"
            )
        if (
            any(
                type(x) is not int or x not in (-1, 0, 1)
                for x in (self.first_sign, self.final_sign)
            )
            or self.final_sign == 0
        ):
            raise ValueError("Use 0 for an undriven start or +/-1 for a powered state")
        if not real(self.command_s):
            raise ValueError("Timestamp must be on the recorded clock")
        checks = [
            self.force_bound_mN,
            self.torque_bound_mNm,
            self.position_bound_mm,
            self.rpm_bound,
            self.timing_bound_ms,
            self.max_gap_ms,
            self.torque_band_mNm,
            self.dwell_s,
            self.relative_band,
        ]
        if not all(real(x) and x > 0 for x in checks) or self.relative_band > 0.20:
            raise ValueError("Supply finite positive uncertainty bounds and band <=20%")
        if self.dwell_s < 0.12 or self.max_gap_ms > 10.0 or self.timing_bound_ms > 10.0:
            raise ValueError(
                "At least 0.12 s plateau, gaps and timing bound at most 10 ms"
            )
        v = np.asarray(self.r_sensor_from_B_m)
        r = np.asarray(self.transform)
        if (
            v.shape != (3,)
            or r.shape != (3, 3)
            or any(
                t.dtype.kind not in "fiu" or not np.isfinite(t).all() for t in (v, r)
            )
        ):
            raise ValueError(
                "Finite 3-vector in m and a 3x3 sensor to body rotation required"
            )
        if (
            abs(np.linalg.det(r) - 1) > 1.0e-6
            or np.max(abs(r.T @ r - np.eye(3))) > 1.0e-6
        ):
            raise ValueError("Sensor to body transform must be a proper rotation")
        if norm(v) > 2.0:
            raise ValueError("Check origin distances (m)")


def read(path, cfg):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        r = csv.reader(stream)
        if tuple(next(r, ())) != COLUMNS:
            raise ValueError("Trace header mismatch")
        idx = []
        values = []
        for i, row in enumerate(r, 2):
            if len(row) != len(COLUMNS) or row[-1] != "ok" or row[1] not in PHASES:
                raise ValueError(f"Unknown, missing or rejected data on line {i}")
            idx.append(PHASES.index(row[1]))
            values.append([float(c) for c in row[:1] + row[2:-1]])
    raw = np.array(values)
    if not values or not np.isfinite(raw).all():
        raise ValueError("Expected finite non-empty trace")
    times, rpm = raw[:, :2].T
    if (
        np.min(np.diff(times), initial=1.0) <= 0
        or np.max(np.diff(times), initial=0) > cfg.max_gap_ms * 0.001 + 1.0e-10
    ):
        raise ValueError("Nonmonotonic or incomplete time series")
    if set(idx) != set(range(len(PHASES))) or np.any(np.diff(idx) < 0):
        raise ValueError("Each phase must appear once, in order")
    phases = {k: np.flatnonzero(np.array(idx) == i) for i, k in enumerate(PHASES)}
    for label in ("off_a", "first", "second", "off_b"):
        if np.ptp(times[phases[label]]) + 1.0e-10 < cfg.dwell_s:
            raise ValueError(f"Plateau too short: {label}")
    if not times[phases["first"][-1]] < cfg.command_s <= times[phases["change"][0]]:
        raise ValueError(
            "Command must lie after first, at or before first change sample"
        )
    return times, rpm, raw[:, 2:5], raw[:, 5:8], phases


def compensate(signal, phases, transform):
    # Assumption: tare stays inside ball enclosing initial/final zero
    # readings plus calibration error. Neither a drift model nor a proof.
    a, b = (signal[phases[k]] for k in ("off_a", "off_b"))
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    center = 0.5 * (ca + cb)
    radius = float(norm(np.vstack([a, b]) - center).max())
    return (signal - center) @ np.array(transform).T, {
        "center_sensor": center.tolist(),
        "observed_radius": radius,
        "change_norm": float(norm(ca - cb)),
    }


def angles(v, err):
    mag = float(norm(v))
    horiz = float(norm(v[:2]))
    if mag <= err:
        raise ValueError("Force is unresolved at specified error")
    return {
        "magnitude_mN": mag,
        "horizontal_mN": horiz,
        "unit": (v / mag).tolist(),
        "elevation_deg": degrees(atan2(v[2], horiz)),
        "cone_deg": degrees(asin(err / mag)),
        "azimuth_deg": degrees(atan2(v[1], v[0])) if horiz > err else None,
        "azimuth_bound_deg": degrees(asin(err / horiz)) if horiz > err else None,
    }


def impulse(t, v, start, end):
    # Sampled piecewise-linear reconstruction; expose norm and signed vector
    # integrals separately to distinguish cancellation from genuine coast.
    j = np.flatnonzero(t >= start)[0]
    if not j or end < j:
        raise ValueError("Impulse limits must lie within trace")
    h = (start - t[j - 1]) / (t[j] - t[j - 1])
    v0 = v[j - 1] * (1.0 - h) + v[j] * h
    path = np.vstack((v0, v[j : end + 1]))
    dt = np.diff(np.r_[start, t[j : end + 1]])
    q = norm(path)
    return {
        "vector": (0.5 * (dt @ (path[:-1] + path[1:]))).tolist(),
        "norm_integral": float(0.5 * dt @ (q[:-1] + q[1:])),
        "peak": float(q.max()),
    }


def analyse(cfg, data):
    t, rpm, f, m, ph = read(data, cfg)
    v = np.asarray(cfg.r_sensor_from_B_m)
    f, tare_f = compensate(f, ph, cfg.transform)
    m, tare_m = compensate(m, ph, cfg.transform)
    # Position vector from B to transducer origin, in body axes.
    m += np.cross(v, f)
    # A direct sample contains its own uncertainty plus the unobserved
    # portion of tare at the sample. Tare and sample errors may align.
    ef = tare_f["observed_radius"] + 2 * cfg.force_bound_mN
    em = (
        tare_m["observed_radius"]
        + 2 * cfg.torque_bound_mNm
        + norm(v) * ef
        + cfg.position_bound_mm * 0.001 * (norm(f) + ef)
    )
    if not np.isfinite(em).all():
        raise ValueError("Inconsistent scale")
    quiet = np.r_[ph["off_a"], ph["off_b"]]
    if np.max(abs(rpm[quiet])) > cfg.rpm_bound:
        raise ValueError("Non-zero shaft speed during tare")

    def plateau(name, sign):
        ix = ph[name]
        fc = f[ix].mean(axis=0)
        mc = m[ix].mean(axis=0)
        obs = {
            "F_mN": fc.tolist(),
            "M_B_mNm": mc.tolist(),
            "rpm": float(rpm[ix].mean()),
            "F_error_mN": ef,
            "M_B_error_mNm": float(em[ix].max()),
            "F_spread_mN": float(norm(f[ix] - fc).max()),
            "M_spread_mNm": float(norm(m[ix] - mc).max()),
        }
        if sign == 0:
            if (
                np.any(abs(rpm[ix]) > cfg.rpm_bound)
                or np.any(norm(f[ix]) > ef)
                or np.any(norm(m[ix]) > em[ix])
            ):
                raise ValueError("Start was marked idle but balance moved")
            return obs, None
        obs.update(angles(fc, ef))
        # Norm tolerances are relative to the smallest possible target
        # vector. The torque tolerance is absolute (torque may be zero).
        band = cfg.relative_band * (norm(fc) - ef)
        ok = (
            (norm(f - fc) + 2 * ef <= band)
            & (norm(m - mc) + em + obs["M_B_error_mNm"] <= cfg.torque_band_mNm)
            & (sign * rpm > cfg.rpm_bound)
        )
        if not np.all(ok[ix]):
            raise ValueError(
                f"{name} outside tolerance or shaft direction not confirmed"
            )
        return obs, ok

    a, _ = plateau("first", cfg.first_sign)
    b, settled = plateau("second", cfg.final_sign)
    indices = np.r_[ph["change"], ph["second"]]
    failures = indices[~settled[indices]]
    start = int(failures[-1] + 1 if len(failures) else indices[0])
    diff = float(t[start] - cfg.command_s)
    prev = max(float(t[start - 1] - cfg.command_s), 0.0)
    wait = cfg.timing_bound_ms * 0.001
    out = {
        "configuration": asdict(cfg),
        "trace_sha256": sha256(data.read_bytes()).hexdigest(),
        "samples": len(t),
        "max_gap_ms": float(np.max(np.diff(t)) * 1000),
        "tare_F_mN": tare_f,
        "tare_M_mNm": tare_m,
        "first": a,
        "second": b,
        "time_to_band_s": diff,
        "last_outside_s": prev,
        "timing_enclosure_s": [max(0.0, prev - wait), diff + wait],
        "observed_in_band_s": float(t[indices[-1]] - t[start]),
        "impulse_vs_zero_mNs": impulse(t, f, cfg.command_s, start),
        "angular_impulse_vs_zero_mNms": impulse(t, m, cfg.command_s, start),
        "peak_until_second_mN": float(norm(f[indices]).max()),
        "peak_over_final": float(norm(f[indices]).max() / b["magnitude_mN"]),
    }
    if cfg.first_sign:
        low, high = sorted([a, b], key=lambda item: item["rpm"])
        out.update(
            second_over_first=b["magnitude_mN"] / a["magnitude_mN"],
            angle_between_deg=degrees(
                np.arccos(np.clip(np.dot(a["unit"], b["unit"]), -1.0, 1.0))
            ),
        )
        if cfg.first_sign != cfg.final_sign:
            den = high["magnitude_mN"]
            num = low["magnitude_mN"]
            out.update(
                negative_over_positive=num / den,
                ratio_bounds=[(num - ef) / (den + ef), (num + ef) / (den - ef)],
            )
    return out


def dump(path, report, mode="w"):
    with path.open(mode, encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def fixture():
    # Entirely constructed data. No claim that these tolerances or loads
    # are available from any particular balance, drive or fixture.
    return Config(
        "synthetic",
        "ARTIFICIAL / NO MOTOR",
        "two fixed vectors, ideal steps",
        "positive by independent sign on reference shaft",
        "synthetic",
        True,
        1,
        -1,
        True,
        1.0,
        [0.48, 0.24, -0.05],
        [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        0.03,
        0.01,
        0.3,
        2.0,
        1.0,
        3.0,
        1.0,
    )


def example(path, config=None, delay=0.20, *, wrenches=None):
    cfg = fixture() if config is None else config
    if cfg.origin != "synthetic":
        raise ValueError("Artificial fixtures must be marked synthetic")
    v = cfg.r_sensor_from_B_m
    rot = np.asarray(cfg.transform)
    f0 = np.array([-80.0, -60.0, 25.0]) if cfg.first_sign else np.zeros(3)
    f1 = np.array([36.0, 48.0, 15.0])
    m0 = np.cross([0.51, 0.21, 0.0], f0)
    m1 = np.cross([0.30, 0.42, 0.0], f1)
    if wrenches is not None:
        (f0, m0), (f1, m1) = np.asarray(wrenches, float).reshape(2, 2, 3)
    phases = [0.30, 0.55, 1.0, 1.4, 1.8, 2.1]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for t in np.arange(1251) / 500.0:
            phase = PHASES[np.searchsorted(phases, t, side="right")]
            u = np.clip((t - 0.30) / 0.18, 0.0, 1.0) * np.clip(
                1.0 - (t - 1.0) / (delay * 0.55), 0.0, 1.0
            )
            w = np.clip((t - 1.0 - delay * 0.55) / (delay * 0.45), 0.0, 1.0) * np.clip(
                1.0 - (t - 1.8) / 0.18, 0.0, 1.0
            )
            f = u * f0 + w * f1
            m = u * m0 + w * m1
            raw_f = f @ rot + np.array([3.0, 1.0, 2.0])
            raw_m = (m - np.cross(v, f)) @ rot + np.array([-0.31, 0.84, -1.02])
            rpm = u * cfg.first_sign * 1200 + w * cfg.final_sign * 1100
            writer.writerow(
                [t, phase, rpm, *[f"{a:.9f}" for a in (*raw_f, *raw_m)], "ok"]
            )
    return cfg


def fill(root):
    root.mkdir(exist_ok=True, parents=True)
    file = root / "synthetic-fixture.csv"
    cfg = example(file)
    dump(root / "synthetic-fixture.json", asdict(cfg))
    dump(root / "synthetic-result.json", analyse(cfg, file))
    blank = {k: None for k in asdict(cfg)}
    blank.update(
        origin="bench",
        dynamic_calibration=False,
        signed_validation=False,
        max_gap_ms=5,
        dwell_s=0.2,
        relative_band=0.1,
    )
    with (root / "empty.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow(COLUMNS)
    dump(root / "empty.json", blank)


def load(path):
    def no_dupes(pairs):
        d = dict(pairs)
        if len(pairs) != len(d):
            raise ValueError("Duplicate JSON key")
        return d

    doc = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=no_dupes)
    if not isinstance(doc, dict):
        raise TypeError("Expected configuration object")
    return Config(**doc)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("demo")
    make.add_argument("--root", type=Path, default=ROOT)
    run = sub.add_parser("analyse")
    run.add_argument("config", type=Path)
    run.add_argument("trace", type=Path)
    run.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.action == "demo":
        fill(args.root)
    else:
        cfg = load(args.config)
        result = analyse(cfg, args.trace)
        dump(args.result, result, "x")
        print(cfg.origin, args.result)


if __name__ == "__main__":
    main()
