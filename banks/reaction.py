"""Reduce stationary force measurements for the two opposed branches.

The signs of P and M are deliberately not assumed. Reuse the calibrated
benchtest windows, including zero brackets and noise status. One installed
sector cannot prove the forces or acoustics of the complete vehicle.
"""

import json
from argparse import ArgumentParser
from itertools import product
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from statistics import mean

from benchtest import trials


def box(row):
    axes = [(row[f"F{axis}_low_mN"], row[f"F{axis}_high_mN"]) for axis in "xyz"]
    if not all(isfinite(a) and isfinite(b) and a <= b for a, b in axes):
        raise ValueError("Invalid force intervals")

    def distance(bounds):
        lo, hi = bounds
        return max(0.0, lo, -hi), max(abs(lo), abs(hi))

    horizontal = tuple(
        hypot(x, y) for x, y in zip(distance(axes[0]), distance(axes[1]), strict=True)
    )
    # The horizontal norm may have an interior minimum (e.g. Fy spans 0).
    angle = [degrees(atan2(z, h)) for h, z in product(horizontal, axes[2])]
    return {
        "inclination_min_deg": min(angle) if horizontal[0] > 0 else None,
        "inclination_max_deg": max(angle) if horizontal[0] > 0 else None,
        "level_min_mN": horizontal[0],
        "level_max_mN": horizontal[1],
    }


def analyze(path, required=30.0):
    if not isfinite(required) or required <= 0:
        raise ValueError("Positive target required")
    path = Path(path)
    rows, blocks, info = trials.analysis(path)
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8-sig"))
    variants = sorted(info["variants"])
    if (
        info["mode"] != "sector"
        or plan["channels"] != 4
        or variants[0][:-1] != variants[1][:-1]
        or variants[0][-1] != "M"
        or variants[1][-1] != "P"
    ):
        raise ValueError(
            "Use mode sector, four sources and a P / M pair for one plate and mask"
        )
    for row in rows:
        row.update(box(row))
    limits = plan["limits"]
    equal = all(
        block["mean_force_difference_pct"] <= limits["mean_match_pct"] + 1.0e-10
        and block["force_difference_bound_pct"] <= limits["guard_match_pct"] + 1.0e-10
        for block in blocks
    )
    clean = all(
        row["force_usable"]
        and not set(row["notes"].split("|"))
        & {"disturbed", "quality_unchecked", "vibration_review"}
        for row in rows
    )
    signed = {}
    for key in variants:
        subset = [r for r in rows if r["variant"] == key]
        lo = min(r["Fz_low_mN"] for r in subset)
        hi = max(r["Fz_high_mN"] for r in subset)
        signed[key] = {
            "runs": len(subset),
            "Fz_low_mN": lo,
            "Fz_high_mN": hi,
            "Fz_mean_mN": mean(r["Fz_mN"] for r in subset),
            "z_sign": int(lo > 0) - int(hi < 0),
            "max_abs_Fy_mN": max(
                abs(r["Fy_" + end + "_mN"]) for r in subset for end in ("high", "low")
            ),
            "max_measured_W": max(r["electric_W"] for r in subset),
            "all_acoustic_windows_within": all(
                r["outcome"] == "within" for r in subset
            ),
        }
    up = next((k for k, s in signed.items() if s["z_sign"] == 1), None)
    down = next((k for k, s in signed.items() if s["z_sign"] == -1), None)
    authorities = bool(clean and equal and up and down)
    capacity = (
        4 * min(signed[up]["Fz_low_mN"], -signed[down]["Fz_high_mN"])
        if authorities
        else None
    )
    acoustic = all(s["all_acoustic_windows_within"] for s in signed.values())
    # Protect conclusions against one-block trials. Mechanical checks remain
    # useful even if the meter cannot resolve sound against its own noise.
    at_target = bool(authorities and capacity >= required - 1e-10 and len(blocks) >= 2)
    low, high = (signed[k] for k in variants)
    result = {
        "test": info["test"],
        "blocks": len(blocks),
        "target_x_mN": info["target_mN"],
        "goal_z_total_mN": required,
        "variants": signed,
        "mechanical_quality_ok": clean,
        "x_matched": equal,
        "sign_separation": authorities,
        "up": up if authorities else None,
        "down": down if authorities else None,
        "common_z_interval_mN": [
            0.5 * (low[f"Fz_{k}_mN"] + high[f"Fz_{k}_mN"]) for k in ("low", "high")
        ],
        "four_identical_z_both_directions_mN": capacity,
        "vertical_screen_passed": at_target,
        "acoustic_windows_within": acoustic,
        "both_stationary_screens_passed": at_target and acoustic,
        "note": "Guarded interval over measured windows. Four identical copies assumed. Common-mode half sum is not an N test. Moments, steering, switching, installed sound and flight remain unverified.",
    }
    return rows, result


def report(path, dest, required=30.0):
    rows, result = analyze(path, required)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    trials.write(dest / "vectors.csv", rows)
    (dest / "direction.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("series", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--z", type=float, default=30.0)
    options = cli.parse_args()
    print(json.dumps(report(options.series, options.output, options.z), indent=2))
