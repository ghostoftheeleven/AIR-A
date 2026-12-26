"""Cross-check published dynamic scores and optionally a second integration step.

This checks numerical reproducibility, not real-world safety.
"""

import csv
from argparse import ArgumentParser
from pathlib import Path

GROUPS = {
    "stress": (
        540,
        ["duration_s", "wind_x", "wind_y", "cd", "mass_factor", "cap_mn", "delay_s", "lag_s"],
    ),
    "motors": (
        540,
        ["reverse_ratio", "duration_s", "torque_mnm", "wind_x", "wind_y", "cd", "mass_factor"],
    ),
    "size_trials": (80, ["gas_cm", "blade_cm", "duration_s", "reverse_ratio", "torque_mnm"]),
    "capability": (
        360,
        ["reverse_ratio", "duration_s", "net_mn", "wind_x", "wind_y", "cd", "mass_factor"],
    ),
    "revolutions": (240, ["reverse_ratio", "duration_s", "wind_x", "wind_y", "cd", "mass_factor"]),
    "travel": (200, ["duration_s", "mode", "wind_x", "wind_y", "cd", "mass_factor"]),
    "feedback": (
        360,
        [
            "angle_deg",
            "duration_s",
            "observation_s",
            "latency_s",
            "gain_per_s",
            "wind_x",
            "wind_y",
            "cd",
            "mass_factor",
        ],
    ),
    "elevation": (
        486,
        ["rise_m", "duration_s", "each_mn", "wind_ms", "bias_g", "mass_factor", "cd"],
    ),
}


def panel(folder, series):
    count, keys = GROUPS[series]
    with (folder / (series + ".csv")).open(encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    data = {}
    for record in records:
        key = tuple(record[k] for k in keys)
        if key in data:
            raise ValueError((series, "повтор строки", key))
        row = {k: float(v) if k != "mode" else v for k, v in record.items()}
        if series == "elevation":
            ok = (
                row["max_cm"] <= 10
                and row["end_cm"] <= 5
                and row["speed_end"] <= 0.05
                and row["after_cm"] <= 3
            )
        else:
            speed = "speed_error" if series == "travel" else "speed_end"
            ok = (
                row["max_cm"] <= 15
                and row["end_cm"] <= 10
                and row[speed] <= 0.10
                and row["yaw_deg"] <= 10
            )
        if row["meets_targets"] != int(ok):
            raise ValueError((series, key, "нарушение критерия или округление у порога"))
        data[key] = row
    if count != len(data):
        raise ValueError((series, count, len(data)))
    return data


def check(first, second=None):
    n = changed = 0
    diffs = []
    for group in GROUPS:
        a = panel(first, group)
        n += len(a)
        passed = sum(int(r["meets_targets"]) for r in a.values())
        print(f"{group:<14}{passed:4} / {len(a):3}", end="")
        if second:
            b = panel(second, group)
            if a.keys() != b.keys():
                raise ValueError((group, "разные сценарии"))
            delta = sum(a[k]["meets_targets"] != b[k]["meets_targets"] for k in a)
            changed += delta
            diffs.extend(
                abs(a[k]["max_cm"] - b[k]["max_cm"])
                for k in a
                if a[k]["meets_targets"] and b[k]["meets_targets"]
            )
            print(f"    сменили статус {delta}", end="")
        print()
    print("Прогонов, включая общие режимы разных серий", n)
    if diffs:
        print("Наибольшая разница пиковых ошибок в прошедших случаях, см", round(max(diffs), 5))
    if changed:
        raise ValueError("Поменялся статус в нескольких проверках", changed)


if __name__ == "__main__":
    p = ArgumentParser(description="Сверить пороги и результаты заданных сценариев")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    check(a.out, a.compare)
