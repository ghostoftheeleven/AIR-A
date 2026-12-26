"""Sparse log for apparent support. Independent block-wise error scenarios.

Input lift readings ALREADY have the sign of upward force and include any
consistent tare. No attempt to diagnose helium concentration from weight.
"""

import csv
import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import linprog

from research.flight_limits import R

from .gas import CELL_VOLUME, Charge, Room, check
from .trials import ROOT, write

COLUMNS = (
    "elapsed_h",
    "lift_1_g",
    "lift_2_g",
    "lift_3_g",
    "air_C",
    "p_Pa",
    "RH_pct",
    "gas_minus_air_K",
    "gauge_Pa",
)
DEMO = ROOT / "weighing"
DEFAULT_N = Charge.fill().moles


@dataclass(frozen=True)
class Bounds:
    """Half-widths for an illustrative corner analysis, not confidence bounds."""

    scale_g: float = 0.020
    air_K: float = 0.20
    pressure_Pa: float = 80.0
    humidity_pp: float = 1.5
    delta_K: float = 0.15
    gauge_Pa: float = 5.0
    moles_fraction: float = 0.03

    def __post_init__(self):
        check(*vars(self).values())
        if min(vars(self).values()) < 0 or self.moles_fraction >= 1:
            raise ValueError("Invalid error half-width")


@dataclass(frozen=True)
class Block:
    hours: float
    readings: tuple[float, float, float]
    room: Room
    delta: float | None
    gauge: float | None

    def __post_init__(self):
        check(self.hours, *self.readings)
        if self.hours < 0 or len(self.readings) != 3:
            raise ValueError("Use three readings and nonnegative elapsed time")
        if self.delta is not None:
            check(self.delta)
            if self.room.T + self.delta <= 0:
                raise ValueError("Nonpositive gas temperature")
        if self.gauge is not None and not 0 <= self.gauge <= 2000:
            raise ValueError("Gauge outside this near-ambient model")

    @property
    def raw(self):
        return median(self.readings)

    @property
    def spread(self):
        return max(self.readings) - min(self.readings)

    def values(self):
        return dict(
            zip(
                COLUMNS,
                [
                    self.hours,
                    *self.readings,
                    self.room.t,
                    self.room.p,
                    self.room.rh * 100,
                    self.delta,
                    self.gauge,
                ],
                strict=True,
            )
        )


def parse(path):
    items = []

    def optional(s):
        return None if not s.strip() else float(s)

    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or tuple(reader.fieldnames) != COLUMNS:
            raise ValueError(
                "Use the supplied CSV columns, comma separators and decimal points"
            )
        for lineno, row in enumerate(reader, start=2):
            try:
                if None in row or None in row.values():
                    raise ValueError("Row length mismatch")
                t, l1, l2, l3, ta, p, rh, dt, q = [row[k] for k in COLUMNS]
                items.append(
                    Block(
                        float(t),
                        tuple(map(float, (l1, l2, l3))),
                        Room(float(ta), float(p), float(rh) / 100),
                        optional(dt),
                        optional(q),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV line {lineno}: {exc}") from exc
    return items


def displacement(room, delta, gauge, n):
    """Air displacement [g] with measured or modeled mean pressure offset."""
    check(delta, gauge, n)
    if room.T + delta <= 0 or room.p + gauge <= 0 or n <= 0:
        raise ValueError("Infeasible gas state")
    v = n * R * (room.T + delta) / (room.p + gauge)
    return 1000 * room.rho * v, v


def bracket(item, n, b):
    dt, q = item.delta or 0.0, item.gauge or 0.0
    nominal, v = displacement(item.room, dt, q, n)
    corners = []
    max_fill = v
    for s1, s2, s3, s4, s5 in product((-1, 1), repeat=5):
        r = Room(
            item.room.t + s1 * b.air_K,
            item.room.p + s2 * b.pressure_Pa,
            min(1.0, max(0.0, item.room.rh + s3 * b.humidity_pp / 100)),
        )
        d, size = displacement(r, dt + s4 * b.delta_K, max(0.0, q + s5 * b.gauge_Pa), n)
        max_fill = max(max_fill, size)
        corners.append(d)
    if max_fill * (1 + b.moles_fraction) >= CELL_VOLUME:
        raise ValueError(
            "Possible taut envelope. The free expansion correction does not apply."
        )
    return nominal, min(corners), max(corners), 1000 * v


def linear_range(t, raw, lo, hi, bounds):
    """Range conditional on exactly linear drift in the retained medians.

    Unlike the median-of-slopes bracket, this assumes that a *single* line
    fits all the blocks within their error boxes. The amount-of-gas factor s
    is a common nuisance parameter. Center the regression so LP feasibility
    tolerances act on the increments rather than the entire balloon weight.
    """
    origin = (lo[0] + hi[0]) * 0.5
    a = np.column_stack([np.ones_like(t), t - t[0], lo - origin])
    m = np.column_stack([np.ones_like(t), t - t[0], hi - origin])
    rhs = raw - raw[0]
    limits = [
        (None, None),
        (None, None),
        (1 - bounds.moles_fraction, 1 + bounds.moles_fraction),
    ]
    result = []
    for direction in (1.0, -1.0):
        fit = linprog(
            [0.0, direction, 0.0],
            A_ub=np.vstack([a, -m]),
            b_ub=np.r_[rhs, -rhs] + bounds.scale_g,
            bounds=limits,
            method="highs",
        )
        if fit.status == 2:
            return None
        if not fit.success:
            raise ArithmeticError(fit.message)
        result.append(float(fit.x[1]))
    return result


def analyse(blocks, n=DEFAULT_N, bounds=None):
    if not 2 <= len(blocks) <= 1500:
        raise ValueError("Use 2 to 1500 blocks of three weighings")
    check(n)
    if bounds is None:
        bounds = Bounds()
    t, raw = np.array([(x.hours / 24, x.raw) for x in blocks]).T
    if (np.diff(t) <= 0).any():
        raise ValueError("Elapsed hours must be strictly increasing")
    d, lo, hi, volume = np.array([bracket(x, n, bounds) for x in blocks]).T
    # Assumed one charge error common to all points, independent reading
    # uncertainties at each time. Use extreme pairwise bounds BEFORE median.
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    raw_diff = raw[j] - raw[i]
    diff = d[j] - d[i]
    low = lo[j] - hi[i]
    high = hi[j] - lo[i]
    low -= bounds.moles_fraction * np.abs(low)
    high += bounds.moles_fraction * np.abs(high)
    lift_min = raw_diff - 2 * bounds.scale_g - high
    lift_max = raw_diff + 2 * bounds.scale_g - low
    lower = float(np.median(lift_min / dt))
    upper = float(np.median(lift_max / dt))
    warnings = []
    if any(x.delta is None for x in blocks):
        warnings.append(
            "Для части строк температура газа принята равной температуре воздуха."
        )
    if any(x.gauge is None for x in blocks):
        warnings.append("Для части строк перепад давления принят нулевым.")
    flagged = [float(x.hours) for x in blocks if x.spread > 2 * bounds.scale_g + 1e-10]
    if flagged:
        warnings.append(
            "Размах повторов превышает двойной допуск весов. Проверьте блоки на отметках "
            + ", ".join(f"{h:g}" for h in flagged)
            + " ч. Интервал может быть занижен."
        )
    linear = linear_range(t, raw, lo, hi, bounds)
    if linear is None:
        warnings.append("Одна прямая не описывает все медианы при заданных допусках.")
    if len(t) < 4:
        warnings.append(
            "Мало точек для распознавания выбросов. Проверьте повторы и добавьте блоки."
        )
    notes = {
        "blocks": len(t),
        "duration_h": (t[-1] - t[0]) * 24,
        "assumed_moles": n,
        "error_scenario": asdict(bounds),
        "raw_change_g_day": float(np.median(raw_diff / dt)),
        "weather_corrected_g_day": float(np.median((raw_diff - diff) / dt)),
        "slope_low_g_day": lower,
        "slope_high_g_day": upper,
        "if_linear_g_day": linear,
        "repeat_flags_h": flagged,
        "drift_scenario": "negative"
        if upper < 0
        else "positive"
        if lower > 0
        else "unresolved",
        "raw_delta_g": raw[-1] - raw[0],
        "weather_delta_g": d[-1] - d[0],
        "remaining_delta_g": raw[-1] - raw[0] - d[-1] + d[0],
        "max_repeat_span_g": max(x.spread for x in blocks),
        "warnings": warnings,
        "scope": "Сценарий по углам заданного диапазона. Остаток включает все неучтённые влияния. Знак минус означает уменьшение подъёма.",
    }
    rows = []
    for k, item in enumerate(blocks):
        rows.append(
            {
                "elapsed_h": item.hours,
                "lift_g": raw[k],
                "spread_g": item.spread,
                "weather_g": d[k] - d[0],
                "change_g": raw[k] - raw[0],
                "residual_g": raw[k] - raw[0] - d[k] + d[0],
                "estimated_L": volume[k],
                "gas_offset_assumed": int(item.delta is None),
                "gauge_assumed": int(item.gauge is None),
            }
        )
    return notes, rows


def demo():
    """Artificial readings with -0.14 g/day drift and a single gross reading."""
    points = [
        (0, 20, 101325, 50, 0, 4),
        (6, 21.2, 101520, 60, 0.08, 5),
        (24, 19.8, 100750, 41, -0.02, 4),
        (48, 20.6, 100920, 47, 0.06, 4),
        (72, 22.3, 101000, 55, 0.12, 6),
        (120, 21.2, 100040, 49, 0.05, 5),
        (168, 20.2, 100630, 57, -0.04, 4),
    ]
    for h, ta, p, rh, delta, q in points:
        room = Room(ta, p, rh / 100)
        disp, _ = displacement(room, delta, q, DEFAULT_N)
        # The absolute zero is arbitrary and the other two readings bracket it.
        base = disp - 97.5 - 0.14 * h / 24
        readings = (base - 0.01, base, base + (0.25 if h == 48 else 0.01))
        yield Block(h, readings, room, delta, q)


def evaluate(path, out, n=DEFAULT_N, bounds=None):
    notes, rows = analyse(parse(path), n, bounds)
    out = Path(out)
    targets = [out / "drift.csv", out / "summary.json"]
    if any(Path(path).resolve() == f.resolve() for f in targets):
        raise ValueError("Keep the observation log separate from result files")
    write("drift", rows, out)
    result = json.dumps(notes, ensure_ascii=False, indent=2, allow_nan=False)
    targets[1].write_text(result + "\n", encoding="utf-8")
    print(result)


def main():
    parser = ArgumentParser()
    parser.add_argument("log", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--moles", type=float, default=DEFAULT_N)
    parser.add_argument("--bounds", type=Path, help="JSON file of absolute half-widths")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        if args.log or args.out or args.bounds:
            parser.error("--demo uses a fixed artificial log and output directory")
        DEMO.mkdir(exist_ok=True, parents=True)
        (DEMO / "blank.csv").write_text(",".join(COLUMNS) + "\n")
        (DEMO / "bounds.json").write_text(json.dumps(asdict(Bounds()), indent=2) + "\n")
        write("synthetic", (b.values() for b in demo()), DEMO)
        evaluate(DEMO / "synthetic.csv", DEMO)
    elif args.log and args.out:
        b = Bounds(**json.loads(args.bounds.read_text())) if args.bounds else Bounds()
        evaluate(args.log, args.out, args.moles, b)
    else:
        parser.error("Specify --demo or provide a CSV and --out folder")


if __name__ == "__main__":
    main()
