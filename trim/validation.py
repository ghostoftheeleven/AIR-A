"""Frozen validation sets. Do not select controller gains on the holdout."""

import csv
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np

from .guarded import Guard, Guarded
from .independent import CHALLENGE, PLAIN, experiment, series, simulate
from .trials import ROOT, lhs, named, write


def replay():
    c = Guard()
    for i, (tag, p) in enumerate(lhs(384, 13590)):
        tr = experiment(p, c, seconds=300, seed=226000 + i, policy=Guarded)
        yield dict(
            case=tag,
            variant="guarded",
            seed=226000 + i,
            **vars(p),
            force_N=c.force,
            **tr.metrics(c.force),
            gain_final=tr.estimated[-1, 3],
            gain_true=p.scale * c.mz / p.mz,
        )


def example():
    c = Guard()
    for tag, p in named():
        tr = simulate(p, c)
        yield dict(
            case=tag,
            variant="guarded",
            seed=0,
            **vars(p),
            force_N=c.force,
            **tr.metrics(c.force),
            gain_final=tr.estimated[-1, 3],
            gain_true=p.scale * c.mz / p.mz,
        )


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def distribution(label, records):
    by_variant = {}
    for row in records:
        by_variant.setdefault(row["variant"], []).append(row)
    for variant, rows in by_variant.items():
        finished = [x for x in rows if int(x["cutoff"]) == 0]
        d = {
            "set": label,
            "variant": variant,
            "n": len(rows),
            "full": len(finished),
            "within10": sum(float(x["peak_cm"]) <= 10 for x in finished),
        }
        for key in [
            "peak_cm",
            "starts",
            "cmd_pct",
            "low_pct",
            "median_low_s",
            "outside_pct",
        ]:
            for n in (5, 50, 95, 100):
                d[f"{key}_p{n}"] = (
                    np.percentile([float(x[key]) for x in finished], n)
                    if finished
                    else ""
                )
        yield d


def aggregates():
    for source in ["lhs", "guarded", "guarded_rk4", "unseen", "stress", "authority"]:
        if (ROOT / f"{source}.csv").exists():
            yield from distribution(source, read(source))


def force_sweep():
    # An exploratory, paired comparison on a third set only.
    for f in [5, 10, 15, 20, 25, 30, 35, 40, 50, 60]:
        yield from series(
            replace(Guard(), force=0.001 * f), 512, 8432, 434500, f"{f:02d}mN"
        )


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "steps",
        nargs="*",
        default=["replay", "example", "unseen", "stress", "authority", "distribution"],
    )
    args = parser.parse_args()
    for step in args.steps:
        if step == "replay":
            write("guarded", replay())
        elif step == "example":
            write("guarded_cases", example())
        elif step in ("unseen", "stress"):
            # Paired: only changing the scripted disturbance.
            write(
                step,
                series(
                    Guard(),
                    2048,
                    720399,
                    513995,
                    step,
                    PLAIN if step == "unseen" else CHALLENGE,
                ),
            )
        elif step == "authority":
            write("authority", force_sweep())
        elif step == "distribution":
            write("distribution", aggregates())
        else:
            parser.error(f"Unexpected set {step}")


if __name__ == "__main__":
    main()
