"""Slicer audit of mirrored lanes on every layer, no G-code in output."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from prototype import slicing

from .layout import PLATES, ROOT, screen


def hits(edges, x):
    # The STL uses a +90° rotation around X. Global slice Y decreases with Z.
    a, b, c, d = edges.T
    use = ((a <= x) & (x < c)) | ((c <= x) & (x < a))
    return np.sort(
        125.0 - (b[use] + (d[use] - b[use]) * (x - a[use]) / (c[use] - a[use]))
    )


def inspect(code, segments):
    spec = screen(code)
    a = spec.profile
    expected = 2 * (a.count + 1)
    levels = round(a.length / 0.2)
    if len(segments) != levels:
        raise ValueError(f"{code} missing layers")
    rows = []
    miss = []
    partition = []
    closed = []
    defects = []
    for k in range(1, levels + 1):
        t = k * 0.2 - 0.1
        edges = np.array(segments[round(0.2 * k, 3)])
        for j, (lo, hi) in enumerate(spec.bank.intervals):
            goal = np.array([spec.slot(j, t, i) for i in range(a.count)])
            for q in (0.06, 0.27, 0.5, 0.73, 0.94):
                loc = lo + (hi - lo) * q
                z = hits(edges, 125.0 + loc)
                if len(z) != expected:
                    miss.append([k, j, q, len(z)])
                    continue
                openings = z[1:-1].reshape((-1, 2))
                delta = abs((openings - goal).mean(axis=1))
                gap = np.diff(openings, axis=1)
                rows.append(
                    (k, j, q, float(delta.max()), float(gap.min()), float(gap.max()))
                )
                # Profiles of the solid include a rim at both ends.
                if (
                    gap.min() < a.gap - 0.1
                    or gap.max() > a.gap + 1.0
                    or delta.max() > 0.3
                ):
                    defects.append(rows[-1])
        for j, cut in enumerate(spec.bank.cuts):
            z = hits(edges, 125.0 + cut)
            partition.append(len(z))
            if len(z) != 2 or abs(z[1] - z[0]) < a.height - 1.0:
                closed.append([k, j, len(z)])
    data = np.array(rows)
    if not len(rows):
        raise ValueError("Empty slice audit")
    check = {
        "layers": levels,
        "expected_hits": expected,
        "stations": levels * len(spec.bank.signs) * 5,
        "contours_ok": len(rows),
        "peak_centreline_error_mm": round(float(max(data[:, 3])), 6),
        "min_gap_between_paths_mm": round(float(min(data[:, 4])), 5),
        "max_gap_between_paths_mm": round(float(max(data[:, 5])), 5),
        "divider_tests": len(partition),
        "divider_ok": len(partition) - len(closed),
        "outliers": len(defects),
    }
    return {
        "audit": check,
        "bad_lanes": miss[:24],
        "bad_dividers": closed[:24],
        "first_outliers": defects[:24],
    }


def main():
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--temp", type=Path)
    cli.add_argument("--exe", default="prusa-slicer")
    cli.add_argument("--codes", nargs="+", default=PLATES)
    args = cli.parse_args()
    rows, info = slicing.run(
        args.root, args.temp, args.exe, args.codes, inspect=inspect
    )
    for row in rows:
        row.update(info["variants"][row["code"]]["audit"])
    name = "slicing" if tuple(args.codes) == PLATES else "check-" + "-".join(args.codes)
    with (args.root / (name + ".csv")).open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (args.root / (name + ".json")).write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    )
    for row in rows:
        if (
            row["warnings"]
            or row["stations"] != row["contours_ok"]
            or row["divider_tests"] != row["divider_ok"]
            or row["outliers"]
        ):
            raise ValueError(f"Inspect {row['code']}")


if __name__ == "__main__":
    main()
