"""Offline bridge from repeated six-axis records to a conditional lap test.

Every sector and shutter combination needs its own plateau in vehicle axes.
Only the specified load model is assessed. No acoustic, electrical, safety
or control verdict. Reversal projection is a diagnostic even if successful.
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

from prototype.allocator import NAMES

from . import stepresponse as sr
from .authority import Demand
from .body import Circle, Inertia
from .manifold import Manifold, full_test, ideal, model
from .reversal_path import Lap

MASKS = ("P", "M", "both")


def names(reversible):
    for i, j, k in product(range(4), range(3), range(2 if reversible else 1)):
        yield i, j, k, f"{NAMES[i]}-{MASKS[j]}-" + ("back" if k else "ahead")


def vector(level):
    return np.array([*level["F_mN"], *level["M_B_mNm"]]) * 0.001


def reduce(root, reversible=False):
    """Fixed names prevent combining a guessed mirror image with observations."""
    source = set()
    seen = set()
    parts = {}
    per = {}
    v = np.empty((2 if reversible else 1, 4, 3, 6))
    error = np.zeros((*v.shape[:3], 2))
    bounds = []
    for i, j, k, base in names(reversible):
        cfg = sr.load(root / (base + ".json"))
        if cfg.record != base or cfg.final_sign != (-1 if k else 1):
            raise ValueError(f"{base}: check direction and record ID")
        if cfg.first_sign != (-cfg.final_sign if reversible else 0):
            raise ValueError(
                f"{base}: need both directions for reversal, idle start otherwise"
            )
        if parts.setdefault(i, cfg.specimen) != cfg.specimen:
            raise ValueError("Check the installed sector identity")
        x = sr.analyse(cfg, root / (base + ".csv"))
        key = x["trace_sha256"]
        if key in seen:
            raise ValueError("Duplicate trace, measure each corner")
        seen.add(key)
        source.add(cfg.origin)
        level = x["second"]
        v[k, i, j] = vector(level)
        error[k, i, j] = [level["F_error_mN"] * 0.001, level["M_B_error_mNm"] * 0.001]
        if reversible:
            bounds.append(x["timing_enclosure_s"][1])
        per[base] = x
    if len(source) != 1 or len(set(parts.values())) != 4:
        raise ValueError("Use the same source class and four distinct assembly IDs")
    interactions = {}
    for k, i in product(range(len(v)), range(4)):
        rows = v[k, i] * 1000.0
        ref = rows[0] + rows[1]
        delta = rows[2] - ref
        e = error[k, i].sum(axis=0) * 1000
        mf = sr.norm(ref[:3])
        out = {
            "delta_F_mN": delta[:3].tolist(),
            "delta_M_mNm": delta[3:].tolist(),
            "F_error_mN": float(e[0]),
            "M_error_mNm": float(e[1]),
            "F_reject_sum": bool(sr.norm(delta[:3]) > e[0]),
            "M_reject_sum": bool(sr.norm(delta[3:]) > e[1]),
            "F_norm_ratio": float(sr.norm(rows[2, :3]) / mf) if mf > e[0] else None,
        }
        if reversible:
            mismatch_f, mismatch_m = [], []
            for j in range(3):
                base = f"{NAMES[i]}-{MASKS[j]}-" + ("ahead" if k else "back")
                other = per[base]["first"]
                d = vector(other) * 1000 - rows[j]
                mismatch_f.append(
                    float(
                        sr.norm(d[:3]) - other["F_error_mN"] - 1000 * error[k, i, j, 0]
                    )
                )
                mismatch_m.append(
                    float(
                        sr.norm(d[3:])
                        - other["M_B_error_mNm"]
                        - 1000 * error[k, i, j, 1]
                    )
                )
            out["history_mismatch"] = bool(max(mismatch_f + mismatch_m) > 1.0e-9)
        interactions[NAMES[i] + ("-" if k else "+")] = out
    info = {
        "origin": source.pop(),
        "installed": [parts[i] for i in range(4)],
        "reversible": reversible,
        "comparison": interactions,
        "records": per,
    }
    return info, v, error.max(axis=2), max(bounds, default=None)


def assess(
    data, seconds, *, inertia=None, arc=360.0, height=0.05, hold=0.03, ramp=0.25, cd=0.8
):
    info, states, err, dead = data
    body = Circle(Inertia.example() if inertia is None else inertia, cd=cd)
    demand = Demand(body, height=height, hold=hold)
    lap = Lap(demand, seconds, arc, ramp)
    direct = Manifold(states[0])
    peak = direct.entire(lap)
    idle = max(direct.cost(demand.loads(0, 0, z)) for z in (-hold, hold))

    def number(x):
        return None if not np.isfinite(x) else float(x)

    out = {
        "assumptions": {
            "seconds": seconds,
            "arc_deg": arc,
            "height_m": height,
            "hold_N": hold,
            "ramp": ramp,
            "cd": cd,
            "inertia": asdict(body.inertia),
            "radius_m": body.radius,
        },
        "hover_scale": number(idle),
        "forward_scale": number(peak),
        "full_forward_guard": full_test(direct, lap, err[0]),
    }
    if dead is not None:
        out["simplified_dead_s"] = dead
        if any(k.get("history_mismatch") for k in info["comparison"].values()):
            out["switching"] = "unresolved_hysteresis"
        elif not np.isfinite(peak):
            out["switching"] = "no_forward_upper_bound"
        elif dead <= 0.0:
            out["switching"] = "unresolved_timing"
        else:
            sim = model(lap, states)
            result = sim.optimum(dead, tol=2.0e-6)
            out["switching"] = "ideal_zero_thrust_only"
            out["conditional_scale"] = result.upper
            out["schedule"] = [asdict(x) for x in result.changes]
            out["supplied_grid_impulse_mNs"] = max(
                x["impulse_vs_zero_mNs"]["norm_integral"]
                for x in info["records"].values()
            )
    return out


def demo(root):
    root.mkdir(exist_ok=True, parents=True)
    for reversible in (False, True):
        folder = root / ("synthetic-two-way" if reversible else "synthetic-fixed")
        folder.mkdir(exist_ok=True)
        a = ideal(dual=0.8) * 200.0
        for i, j, k, base in names(reversible):
            cfg = replace(
                sr.fixture(),
                record=base,
                specimen=f"synthetic-{NAMES[i]}",
                first_sign=(1 if k else -1) if reversible else 0,
                final_sign=-1 if k else 1,
            )
            w = a[1 - k, i, j] if reversible else np.zeros(6)
            sr.example(folder / (base + ".csv"), cfg, wrenches=[w, a[k, i, j]])
            sr.dump(folder / (base + ".json"), asdict(cfg))
        data = reduce(folder, reversible)
        sr.dump(
            folder / "assembled-result.json", {**data[0], "lap": assess(data, 30.0)}
        )


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    make = commands.add_parser("demo")
    make.add_argument("--root", type=Path, default=sr.ROOT)
    run = commands.add_parser("assess")
    run.add_argument("folder", type=Path)
    run.add_argument("duration", type=float)
    run.add_argument("output", type=Path)
    run.add_argument("--reversible", action="store_true")
    args = parser.parse_args()
    if args.action == "demo":
        demo(args.root)
    else:
        data = reduce(args.folder, args.reversible)
        report = assess(data, args.duration)
        sr.dump(args.output, {**data[0], "lap": report}, "x")
        print(data[0]["origin"], args.output)


if __name__ == "__main__":
    main()
