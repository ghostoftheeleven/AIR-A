"""Common versus individually retimed polarity changes for a design candidate.

Bounds apply to a finite set of named scenarios. Branch forces are reallocated
for each realized scenario within one shared polarity schedule. Neither
precision of actual switches nor robustness between cases is implied.
"""

import csv
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from prototype.series import write_table

from .authority import Demand
from .body import Circle, Inertia
from .continuous import Windows
from .force import Fixed
from .reversal_path import Lap

ROOT = Path("output/bench/motion/design")


@dataclass(frozen=True)
class Case:
    fraction: float
    tilt: float
    ramp: float
    duration: float = 12.0
    reverse: float = 0.6
    height: float = 0.05
    cd: float = 0.8
    yaw: float = 1.0
    hold: float = 0.03

    def model(self, inertia):
        c = Circle(inertia, cd=self.cd, yaw_model=self.yaw)
        lap = Lap(
            Demand(c, height=self.height, hold=self.hold), self.duration, ramp=self.ramp
        )
        return Windows(lap, self.tilt, self.fraction, self.reverse)


def load(root, duration):
    with (root / "candidates.csv").open(encoding="utf-8") as f:
        row = next(
            row
            for row in csv.DictReader(f)
            if int(row["allow_reverse"]) and float(row["duration_s"]) == duration
        )
        return Case(
            *[
                float(row[k])
                for k in ("fraction", "tilt_deg", "ramp", "duration_s", "reverse")
            ]
        )


def scenarios(case):
    yield "nominal", case
    # In-plane axes on both ends interpolate through the same fraction.
    df = 3.0 / abs(Fixed(0, 0.0).angle - Fixed(0, 1.0).angle)
    for i, (da, dt) in enumerate(product((-df, 0.0, df), (-3.0, 0.0, 3.0))):
        if not (da or dt):
            continue
        fraction = max(0.0, min(1.0, case.fraction + da))
        yield f"angle_{i}", replace(case, tilt=case.tilt + dt, fraction=fraction)
    for i, (da, dt, gain) in enumerate(product((-df, df), (-3.0, 3.0), (0.45, 0.75))):
        fraction = max(0.0, min(1.0, case.fraction + da))
        yield (
            f"power_{i}",
            replace(case, tilt=case.tilt + dt, fraction=fraction, reverse=gain),
        )
    for i, (cd, height, press) in enumerate(
        product((0.55, 1.10), (0.035, 0.065), (0.5, 1.0))
    ):
        yield f"loads_{i}", replace(case, cd=cd, height=height, yaw=press)


def stress(root, seconds=12.0):
    base = load(root, seconds)
    items = list(scenarios(base))
    inertia = Inertia.example()
    models = [item.model(inertia) for _, item in items]
    baseline = models[0].optimum(0.2)
    rows = []
    for (name, item), w in zip(items, models, strict=True):
        result = w.optimum(0.2, tol=5.0e-7)
        fixed, conflict = w.verify(baseline.changes)
        rows.append(
            dict(
                scenario=name,
                **asdict(item),
                flank_deg=Fixed(0, item.fraction).angle,
                no_reverse_mN=w.maximum(0, 0.0, w.T)[0] * 1000,
                replan_mN=result.upper * 1.0e3,
                shifts=len(result.changes),
                nominal_path_feasible=int(conflict <= 1.0e-9),
                nominal_path_mN=fixed * 1.0e3 if conflict <= 1.0e-9 else None,
                positive_constraint_error=conflict,
            )
        )
    write_table(root / f"sensitivity_{int(seconds)}.csv", rows)
    tables = []
    events = []
    for key, n in [
        ("nominal", 1),
        ("angles", 9),
        ("plus_gain", 17),
        ("plus_loads", len(items)),
    ]:
        common = Windows.common(models[:n])
        for dead in (0.20, 0.30, 0.50):
            # One possible engineering interpretation of the extra time is
            # 50 or 150 ms all-off guard on either side of a 200 ms reversal.
            result = common.optimum(dead, tol=2.0e-6)
            fixed, conflict = common.maximum(0, 0.0, common.T)
            if conflict > 1.0e-9:
                raise ArithmeticError("Uncontrollable forward state")
            used = [m.verify(result.changes) for m in models[:n]]
            if any(p > result.upper + 5.0e-8 or err > 1.0e-9 for p, err in used):
                raise ArithmeticError("Individual timing verification failed")
            tables.append(
                {
                    "group": key,
                    "cases": n,
                    "dead_s": dead,
                    "no_reverse_mN": fixed * 1000,
                    "max_replan_200ms_mN": max(r["replan_mN"] for r in rows[:n]),
                    "invalid_frozen_200ms": sum(
                        1 - r["nominal_path_feasible"] for r in rows[:n]
                    ),
                    "common_lower_mN": result.lower * 1.0e3,
                    "common_peak_mN": result.upper * 1.0e3,
                    "switches": len(result.changes),
                    "worst_case": items[max(range(n), key=lambda j: used[j][0])][0],
                }
            )
            for i, t in enumerate(result.changes, 1):
                events.append(
                    {
                        "group": key,
                        "cases": n,
                        "dead_s": dead,
                        "change": i,
                        "off_corner": t.off + 1,
                        "before": f"{t.before:04b}",
                        "after": f"{t.after:04b}",
                        "at_s": t.start_s,
                        "until_s": t.end_s,
                    }
                )
            print(
                seconds,
                key,
                dead,
                "common",
                round(1000 * result.upper, 3),
                "mN",
                len(result.changes),
                "switches",
                flush=True,
            )
        write_table(root / f"robust_{int(seconds)}.csv", tables)
        if events:
            write_table(root / f"events_{int(seconds)}.csv", events)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--duration", type=float, default=12.0)
    args = cli.parse_args()
    stress(args.root, args.duration)
