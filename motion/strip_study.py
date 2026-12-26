"""Sensitivity of counter-turning banks to span profile and divider location.

Positive weights are momentum at the lip of an ideal isolated lane. A
signed fraction is not a measurement of the force of a duct or a vehicle.
"""

import csv
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from prototype.series import write_table

from .strips import NAMES, layout

ROOT = Path("output/bench")
PROFILES = {
    "flat": (0, 0, 0),
    "left": (-0.50, 0, 0),
    "middle": (0, -0.50, 0),
    "edge": (0, 0.50, 0),
    "cubic": (0, 0, 0.50),
    "mixed": (0.30, -0.30, 0.30),
}
FOCUS = ("Q3", "Q4", "Q5", "Q5-mid", "Q5-fd", "Q8")


def number(value):
    return float(value)


def profiles():
    rows = []
    for name in NAMES:
        bank = layout(name)
        for side in (0.0, 0.50, 1.0):
            for kind, (gradient, quadratic, cubic) in PROFILES.items():
                rows.append(
                    dict(
                        bank=name,
                        wall_model=side,
                        profile=kind,
                        gradient=gradient,
                        p2=quadratic,
                        p3=cubic,
                        clear_fraction=bank.fraction,
                        **bank.metrics(side, gradient, quadratic, cubic),
                    )
                )
    return rows


def sections():
    out = []
    for name in NAMES:
        b = layout(name)
        for j, (span, sign) in enumerate(zip(b.intervals, b.signs, strict=True)):
            out.append(
                {
                    "bank": name,
                    "order": j + 1,
                    "sign": sign,
                    "left_mm": span[0],
                    "right_mm": span[1],
                    "open_mm": span[1] - span[0],
                    "divider_after_mm": b.gauge if j < len(b.cuts) else 0.0,
                    "divider_centre_mm": b.cuts[j] if j < len(b.cuts) else None,
                }
            )
    return out


def perturb():
    """Enumerate divider offsets at the corners of a box. No assertion
    that all interpolating offsets attain their extremum on that subset.
    """
    poly = np.asarray(
        [
            [1.0 - b * 0.5, a - 1.5 * c, 1.5 * b, 2.5 * c]
            for a, b, c in PROFILES.values()
        ]
    ).T
    for name in FOCUS:
        b = layout(name)
        for bound in (0.15, 0.30, 0.50):
            shifts = np.array(list(product((-bound, bound), repeat=len(b.cuts))))
            banks = [b.shifted(row) for row in shifts]
            for side in (0.0, 1.0):
                q = np.stack([m.moments(4, side=side) for m in banks])
                flux = q[:, :, :4] @ poly
                first = q[:, :, 1:5] @ poly
                signed = (flux * np.array(b.signs)[None, :, None]).sum(
                    axis=1
                ) / flux.sum(axis=1)
                arms = (
                    0.5
                    * b.width
                    * (first * np.array(b.signs)[None, :, None]).sum(axis=1)
                    / flux.sum(axis=1)
                )
                for k, kind in enumerate(PROFILES):
                    i = int(abs(signed[:, k]).argmax())
                    yield {
                        "bank": name,
                        "wall_model": side,
                        "profile": kind,
                        "error_mm": bound,
                        "corners": len(shifts),
                        "minimum": signed[:, k].min(),
                        "maximum": signed[:, k].max(),
                        "sampled_abs_max": abs(signed[i, k]),
                        "corner": "".join("+" if x > 0 else "-" for x in shifts[i]),
                        "sampled_arm_mm": max(abs(arms[:, k])),
                    }


def rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def finite(root):
    """Scale of a *lip* momentum bias with equal mirrored strength.
    Suppress the measured difference between the two mirrored geometries
    deliberately, to isolate the strip-profile effect for each mask.
    """
    base = rows(root / "array/base/summary.csv")
    model = [r for r in profiles() if r["bank"] in FOCUS and r["wall_model"] != 0.50]
    for key in ("quartic_648", "quartic_848"):
        entry = next(r for r in base if r["case"] == key)
        momentum = abs(float(entry["lip_vertical_n_per_m"]))
        for p in model:
            scale = layout(p["bank"]).width * momentum * p["momentum_ratio"]
            yield {
                "mask": entry["opening"],
                "bank": p["bank"],
                "profile": p["profile"],
                "wall_model": p["wall_model"],
                "flow_angle_deg": entry["lip_angle_deg"],
                "unsigned_flux_mN": scale,
                "signed_flux_mN": scale * p["signed_fraction"],
                "signed_flux_mNm": 0.001 * scale * p["signed_arm_mm"],
            }


def span_samples(folder, tag):
    summary = {r["case"]: r for r in rows(folder / "summary.csv")}[tag]
    widths = float(summary["width"])
    half = rows(folder / (tag + "_span.csv"))
    area = np.array([float(i["dz_mm"]) for i in half]) / widths
    loc = np.array([float(i["z_mm"]) for i in half]) * 2 / widths
    turn = -np.array([float(i["vertical_per_m"]) for i in half])
    dp = float(summary["pressure_total_loss_Pa"])
    if (
        abs(area.sum() - 0.5) > 1.0e-7
        or abs(2 * (area @ turn) + float(summary["edge_vertical_N_m"])) > 1.0e-9
    ):
        raise ArithmeticError("3D span normalization")
    return widths, dp, np.r_[-loc, loc], np.tile(area * turn, 2)


def weighted_banks(folder, bank, tags):
    # Reuse the normalized transverse distribution of a similar lane.
    # No interpolation or extrapolation of side-wall losses beyond 0.4 mm.
    maps = [span_samples(folder, name) for name in tags]
    b = layout(bank)
    if (
        len(maps) != len(b.signs)
        or max(abs(b.widths - np.array([q[0] for q in maps]))) > 0.40
    ):
        raise ValueError("Missing or mismatched 3D lane data")
    for setting in ("same_speed", "same_drop"):
        ref = span_samples(folder, "quarter")[1]
        q = []
        for (lo, hi), (_, dp, w, flux) in zip(b.intervals, maps, strict=True):
            x = (lo + hi + (hi - lo) * w) / b.width
            gain = 1.0 if setting == "same_speed" else ref / dp
            q.append((flux * (hi - lo) * gain) @ np.vander(x, 5, increasing=True))
        tab = np.array(q)
        for kind, (g, h, j) in PROFILES.items():
            shape = np.array([1 - 0.5 * h, g - 1.5 * j, 1.5 * h, 2.5 * j])
            total = tab[:, :4] @ shape
            signed = b.signs @ total
            moment = b.signs @ (tab[:, 1:] @ shape)
            yield {
                "bank": bank,
                "setting": setting,
                "profile": kind,
                "edge_flux_mN_per_pitch": total.sum(),
                "signed_mN_per_pitch": signed,
                "signed_fraction": signed / total.sum(),
                "signed_arm_mm": 0.5 * b.width * moment / total.sum(),
            }


CFD = {
    "Q4": ["quarter"] * 4,
    "Q8": ["eighth"] * 8,
    "Q5": ["edge", "quarter", "center", "quarter", "edge"],
}


def study(root=ROOT, with_span=False):
    dest = root / "motion/strips"
    dest.mkdir(exist_ok=True, parents=True)
    write_table(dest / "lanes.csv", sections())
    write_table(dest / "profiles.csv", profiles())
    write_table(dest / "corners.csv", list(perturb()))
    write_table(dest / "lip_scale.csv", list(finite(root)))
    if with_span:
        source = root / "span/screen"
        table = [
            r for name, tags in CFD.items() for r in weighted_banks(source, name, tags)
        ]
        write_table(dest / "weighted_3d.csv", table)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--with-span", action="store_true")
    args = cli.parse_args()
    study(args.root, args.with_span)
