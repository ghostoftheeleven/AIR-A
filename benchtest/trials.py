"""Paired, force-matched runs, using existing 120 s sensor summaries.

The x axis is the desired positive *reaction* component. Rotate measured
forces to this frame before entry. The measured object is a complete channel
assembly or a full stationary airframe. No command output is generated.
"""

import csv
import json
import random
import re
import secrets
from itertools import groupby
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from statistics import mean

from . import VERSION
from .sound import bracket, budget

PHASES = ("off_1", "on_1", "on_2", "off_2")
NUMBERS = (
    "start_s",
    "duration_s",
    "Fx_mN",
    "Fy_mN",
    "Fz_mN",
    "electric_W",
    "rpm",
    "LAeq_dBA",
)
DESIGN = ("test", "block", "trial", "variant", "phase")
HEADER = (*DESIGN, *NUMBERS, "quality")
STRINGS = (
    "date",
    "room_and_conditions",
    "device_and_axis",
    "receiver_position",
    "sound_meter",
    "force_chain",
    "force_check",
    "power_meter",
    "mount_cables_guards",
    "speed_source",
)
UNCERTAINTY = (
    "level_allowance_dB",
    "chain_floor_max_dBA",
    "force_allowance_mN",
    "cal_before_dB",
    "cal_after_dB",
)
QUALITY = ("clear", "tone", "vibration", "disturbed", "unchecked")


def write(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()}
            )


def planned(p):
    for i, block in enumerate(p["blocks"], 1):
        for j, variant in enumerate(block, 1):
            for phase in PHASES:
                yield {
                    "test": p["test"],
                    "block": str(i),
                    "trial": str((i - 1) * 4 + j),
                    "variant": variant,
                    "phase": phase,
                }


def create(
    folder,
    variants=("Q848", "S848"),
    mode="sector",
    target=10.0,
    blocks=3,
    room=25.0,
    limit=1.0,
    channels=4,
    other=None,
    seed=None,
):
    if mode not in ("sector", "whole") or not 1 <= blocks <= 50:
        raise ValueError("Check test mode or number of blocks")
    if (
        len(variants) != 2
        or len(set(variants)) != 2
        or any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z_0-9-]{0,40}", v) for v in variants)
    ):
        raise ValueError("Specify two distinct short variant names")
    if not isfinite(target) or target <= 0:
        raise ValueError("A positive thrust target is necessary")
    b = budget(room, limit, channels, other)
    rng = random.Random(seed if seed is not None else secrets.randbits(64))
    a, beta = variants
    abba = [a, beta, beta, a]
    baab = [beta, a, a, beta]
    orders = [abba, baab] * (blocks // 2)
    if blocks % 2:
        orders.append(rng.choice((abba, baab)))
    rng.shuffle(orders)
    plan = {
        "test": secrets.token_hex(5),
        "version": VERSION,
        "mode": mode,
        "target_mN": target,
        "variants": list(variants),
        "blocks": orders,
        "design_room_dBA": room,
        "rise_dB": limit,
        "channels": channels,
        "other_dBA": other,
        "limits": {
            "force_band_pct": 5.0,
            "mean_match_pct": 2.0,
            "guard_match_pct": 5.0,
            "room_match_dB": 0.3,
            "power_drift_pct": 1.0,
            "thrust_drift_pct": 2.0,
            "on_drift_dB": 0.5,
            "off_drift_dB": 0.3,
            "cal_drift_dB": 0.3,
            "room_tolerance_dB": 1.0,
            "floor_margin_dB": 10.0,
            "min_s": 120.0,
        },
    }
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=False)
    (path / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (path / "setup.json").write_text(
        json.dumps(
            {**dict.fromkeys(STRINGS, ""), **dict.fromkeys(UNCERTAINTY)}, indent=2
        )
        + "\n"
    )
    write(
        path / "measurements.csv",
        [{**d, **dict.fromkeys(NUMBERS, ""), "quality": ""} for d in planned(plan)],
    )
    return {
        "test": plan["test"],
        "mode": mode,
        "runs": blocks * 4,
        "minimum_recorded_minutes": blocks * 32,
        "target_mN": target,
        "estimates_only": b,
    }


def number(value, field):
    if isinstance(value, bool):
        raise TypeError(f"{field}: numeric measurement required")
    try:
        v = float(value)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{field}: missing or non-numeric") from e
    if not isfinite(v):
        raise ValueError(f"{field}: non-finite value")
    return v


def validate(plan, setup):
    if plan["version"] != VERSION or plan["mode"] not in ("sector", "whole"):
        raise ValueError("Wrong test version or mode")
    a, b = plan["variants"]
    if (
        not plan["blocks"]
        or a == b
        or any(order not in ([a, b, b, a], [b, a, a, b]) for order in plan["blocks"])
    ):
        raise ValueError("This is not a two-variant ABBA schedule")
    if (
        any(number(v, k) <= 0 for k, v in plan["limits"].items())
        or number(plan["target_mN"], "target") <= 0
    ):
        raise ValueError("Invalid trial settings")
    for key in STRINGS:
        if not isinstance(setup.get(key), str) or not setup[key].strip():
            raise ValueError(key + ": describe the test setup in setup.json")
    instrument = {k: number(setup.get(k), k) for k in UNCERTAINTY}
    if instrument["force_allowance_mN"] <= 0 or instrument["level_allowance_dB"] <= 0:
        raise ValueError("Allowances must be positive")
    return instrument


def load(path):
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8-sig"))
    setup = json.loads((path / "setup.json").read_text(encoding="utf-8-sig"))
    instrument = validate(plan, setup)
    with (path / "measurements.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError("Wrong header or CSV delimiter")
        rows = list(reader)
    expected = list(planned(plan))
    if len(rows) != len(expected):
        raise ValueError("Incomplete series or extra measurements")
    last = 0.0
    for i, (wanted, row) in enumerate(zip(expected, rows), 2):
        if any(row[k] != v for k, v in wanted.items()) or None in row:
            raise ValueError(
                f"CSV line {i}: test, block, variant, order or field count mismatch"
            )
        if row.get("quality") not in QUALITY:
            raise ValueError(f"CSV line {i}: quality must be one of {QUALITY}")
        for key in NUMBERS:
            row[key] = number(row[key], f"CSV line {i}, {key}")
        if (
            row["duration_s"] < plan["limits"]["min_s"]
            or row["start_s"] < last - 1.0e-6
        ):
            raise ValueError(
                f"CSV line {i}: short, overlapping or out-of-order time window"
            )
        if row["phase"] == "on_2" and abs(row["start_s"] - last) > 1.0e-6:
            raise ValueError(f"CSV line {i}: the running windows must be consecutive")
        last = row["start_s"] + row["duration_s"]
        if row["rpm"] < 0 or row["electric_W"] < 0:
            raise ValueError(f"CSV line {i}: negative power or speed")
        if row["phase"].startswith("on"):
            if row["electric_W"] <= 0 or row["rpm"] <= 0:
                raise ValueError(f"CSV line {i}: missing rotation or power")
        elif row["rpm"] != 0:
            raise ValueError(f"CSV line {i}: the reference rotor is still turning")
    return plan, instrument, rows


def split_drift(a, b):
    if a <= 0 or b <= 0:
        return None
    return 200.0 * abs(a - b) / (a + b)


def component(rows, axis, allowance):
    off1, on1, on2, off2 = rows
    name = "F" + axis + "_mN"

    def t(r):
        return r["start_s"] + 0.5 * r["duration_s"]

    span = t(off2) - t(off1)

    def zero(r):
        return off1[name] + (t(r) - t(off1)) / span * (off2[name] - off1[name])

    values = [w[name] - zero(w) for w in (on1, on2)]
    # Guard intervals allow any zero between observed brackets. An allowance
    # applies to each corrected force, already including residual tare error.
    lo = min(on1[name], on2[name]) - max(off1[name], off2[name]) - allowance
    hi = max(on1[name], on2[name]) - min(off1[name], off2[name]) + allowance
    return values, lo, hi


def trial(rows, plan, info):
    off1, on1, on2, off2 = rows
    limits = plan["limits"]
    if any(abs(on1["duration_s"] - x["duration_s"]) > 1.0e-6 for x in rows):
        raise ValueError("Use four equal measurement durations in each run")
    metrics = {k: off1[k] for k in ("test", "block", "trial", "variant")}
    reason = []
    values = {}
    for axis in "xyz":
        pair, lo, hi = component(rows, axis, info["force_allowance_mN"])
        values[axis] = pair
        metrics.update(
            {f"F{axis}_mN": mean(pair), f"F{axis}_low_mN": lo, f"F{axis}_high_mN": hi}
        )
    x, y, z = (metrics[f"F{k}_mN"] for k in "xyz")
    thrust = split_drift(*values["x"])
    power = split_drift(on1["electric_W"], on2["electric_W"])
    metrics.update(
        horizontal_mN=hypot(x, y),
        inclination_deg=degrees(atan2(z, hypot(x, y))),
        azimuth_deg=degrees(atan2(y, x)),
        electric_W=mean([on1["electric_W"], on2["electric_W"]]),
        rpm=mean([on1["rpm"], on2["rpm"]]),
        power_drift_pct=power,
        thrust_drift_pct=thrust,
    )
    target = plan["target_mN"]
    tol = limits["force_band_pct"] * 0.01
    if (
        metrics["Fx_low_mN"] < target * (1 - tol) - 1e-10
        or metrics["Fx_high_mN"] > target * (1 + tol) + 1.0e-10
    ):
        reason.append("target_band")
    if thrust is None or thrust > limits["thrust_drift_pct"] + 1.0e-10:
        reason.append("thrust_drift")
    if power is None or power > limits["power_drift_pct"] + 1.0e-10:
        reason.append("power_drift")
    metrics["force_usable"] = not reason
    sound = bracket(
        off1["LAeq_dBA"],
        off2["LAeq_dBA"],
        [on1["LAeq_dBA"], on2["LAeq_dBA"]],
        info["level_allowance_dB"],
        info["chain_floor_max_dBA"],
    )
    metrics.update(sound)
    if (
        abs(info["cal_before_dB"] - info["cal_after_dB"])
        > limits["cal_drift_dB"] + 1.0e-10
    ):
        reason.append("calibration_drift")
    if sound["drift_off_dB"] > limits["off_drift_dB"] + 1.0e-10:
        reason.append("background_drift")
    if sound["drift_on_dB"] > limits["on_drift_dB"] + 1.0e-10:
        reason.append("running_drift")
    quality = {w["quality"] for w in rows}
    if "disturbed" in quality or any(w["quality"] != "clear" for w in (off1, off2)):
        reason.append("disturbed")
    if "unchecked" in quality:
        reason.append("quality_unchecked")
    if "tone" in quality:
        reason.append("tone_review")
    if "vibration" in quality:
        reason.append("vibration_review")
    if plan["mode"] == "whole":
        # A masking room must be comparable to the declared one.
        if (
            abs(sound["off_dBA"] - plan["design_room_dBA"])
            > limits["room_tolerance_dB"] + 1.0e-10
        ):
            reason.append("different_room_level")
        if sound["floor_margin_dB"] < limits["floor_margin_dB"] - 1.0e-10:
            reason.append("chain_self_noise")
        low, high, goal = (
            sound["delta_low_dB"],
            sound["room_rise_upper_dB"],
            plan["rise_dB"],
        )
    else:
        if sound["source_dBA"] is None:
            reason.append("insufficient_contrast")
        if (
            max(off1["LAeq_dBA"], off2["LAeq_dBA"]) + info["level_allowance_dB"]
            < info["chain_floor_max_dBA"]
        ):
            # When the reported *upper bound* is higher than the measured
            # background this needs review, it is not an impossible value.
            reason.append("review_chain_floor")
        low, high, goal = (
            sound["source_low_dBA"],
            sound["source_high_dBA"],
            budget(
                plan["design_room_dBA"],
                plan["rise_dB"],
                plan["channels"],
                plan["other_dBA"],
            )["one_dBA"],
        )
    if reason or low is None or high is None:
        outcome = "review"
    elif low > goal:
        outcome = "above"
    elif high <= goal:
        outcome = "within"
    else:
        outcome = "unresolved"
    return dict(
        **metrics,
        goal=goal,
        low=low,
        high=high,
        mode=plan["mode"],
        outcome=outcome,
        notes="|".join(reason),
    )


def analysis(path):
    plan, settings, rows = load(Path(path))
    results = [
        trial(list(w), plan, settings) for _, w in groupby(rows, lambda r: r["trial"])
    ]
    per_block = []
    a, b = plan["variants"]
    # Each block is its own paired contrast in dB. The two repeated readings
    # for each variant mitigate linear order effects, not arbitrarily varying
    # conditions. Preserve both guard limits instead of assigning a p-value.
    for block, items in groupby(results, lambda r: r["block"]):
        part = list(items)

        def at(v, col, part=part):
            return mean(row[col] for row in part if row["variant"] == v)

        scale = 100.0 / plan["target_mN"]
        match = abs(at(a, "Fx_mN") - at(b, "Fx_mN")) * scale
        guard = (
            max(
                at(a, "Fx_high_mN") - at(b, "Fx_low_mN"),
                at(b, "Fx_high_mN") - at(a, "Fx_low_mN"),
            )
            * scale
        )
        off_diff = abs(at(a, "off_dBA") - at(b, "off_dBA"))
        eligible = (
            all(row["outcome"] != "review" for row in part)
            and match <= plan["limits"]["mean_match_pct"] + 1.0e-10
            and guard <= plan["limits"]["guard_match_pct"] + 1.0e-10
            and (
                plan["mode"] == "sector"
                or off_diff <= plan["limits"]["room_match_dB"] + 1.0e-10
            )
        )
        rec = {
            "block": block,
            "variant_a": a,
            "variant_b": b,
            "metric": "source_dBA" if plan["mode"] == "sector" else "delta_dB",
            "eligible": eligible,
            "mean_force_difference_pct": match,
            "force_difference_bound_pct": guard,
            "background_difference_dB": off_diff,
            "diff_a_minus_b_dB": None,
            "diff_low_dB": None,
            "diff_high_dB": None,
            "quieter": None,
        }
        if eligible:
            lo = at(a, "low") - at(b, "high")
            hi = at(a, "high") - at(b, "low")
            rec.update(
                diff_a_minus_b_dB=at(a, rec["metric"]) - at(b, rec["metric"]),
                diff_low_dB=lo,
                diff_high_dB=hi,
                quieter=a if hi < 0 else b if lo > 0 else None,
            )
        per_block.append(rec)
    summary = {}
    for variant in (a, b):
        subset = [r for r in results if r["variant"] == variant]
        counts = {
            k: sum(r["outcome"] == k for r in subset)
            for k in ("within", "above", "review", "unresolved")
        }
        summary[variant] = {
            "runs": len(subset),
            "counts": counts,
            "all_windows_within": counts["within"] == len(subset),
            "mean_Fx_mN": mean(r["Fx_mN"] for r in subset),
        }
    if all(r["quieter"] == a for r in per_block):
        candidate = a
    elif all(r["quieter"] == b for r in per_block):
        candidate = b
    else:
        candidate = None
    return (
        results,
        per_block,
        {
            "test": plan["test"],
            "mode": plan["mode"],
            "goal": results[0]["goal"],
            "target_mN": plan["target_mN"],
            "variants": summary,
            "lower_in_every_block": candidate,
            "blocks": len(per_block),
            "single_block_only": len(per_block) == 1,
            "note": "Stationary screening only. No flight or perceptual validation.",
        },
    )


def report(path, dest):
    rows, blocks, summary = analysis(path)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "trials.csv", rows)
    write(dest / "contrasts.csv", blocks)
    (dest / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return summary
