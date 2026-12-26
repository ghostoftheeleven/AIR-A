"""Static scenarios and matched stress tests. All numbers are simulated.
Reproduce with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m trim.trials
"""

import csv
from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .pulses import BASELINE, FIXED, Plant, Settings, experiment

ROOT = Path(__file__).resolve().parents[1] / "output" / "bench" / "height"
VENT_MZ = 0.7395825782
VARIANTS = {
    "speed": (BASELINE, False),
    "apex": (FIXED, True),
    "adaptive": (Settings(), True),
}


def named():
    for g in [0, 0.01, 0.03, 0.10, 0.25, 0.5, 1.0, 2.0, 3.2]:
        yield f"load_{round(g * 1000)}", Plant(excess_g=g)
    for w in [0.03, 0.05, 0.10, 0.15]:
        yield f"draft_{round(w * 100)}", Plant(excess_g=0.0, draft=w)
    for h in [0.1, 0.5, 1.0]:
        yield f"heat_{round(h * 1000)}", Plant(excess_g=0.0, heat_w=h)
    yield "vent", Plant(mz=VENT_MZ)
    yield "slow", Plant(thrust_tau=0.5, scale=1.2)
    yield "under", Plant(thrust_tau=0.5, scale=0.7)
    yield "noisy", Plant(sensor_sd=0.01)
    yield "loss", Plant(excess_g=0.0, loss_g_day=0.35)
    yield (
        "room",
        Plant(
            excess_g=-0.1,
            loss_g_day=0.35,
            heat_w=0.5,
            gradient=0.5,
            draft=0.03,
            bias=-0.006,
            sensor_sd=0.009,
            delay_samples=3,
            thrust_tau=0.35,
            scale=0.88,
        ),
    )


def lhs(n, seed):
    """Latin hypercube, intentionally independent factors. No probability model."""
    rng = np.random.default_rng(seed)

    def spread(a, b):
        return a + (b - a) * ((rng.permutation(n) + rng.random(n)) / n)

    values = {
        "mz": spread(VENT_MZ, 1.26),
        "cd": spread(0.5, 1.2),
        "excess_g": spread(-0.5, 0.5),
        "draft": spread(-0.07, 0.07),
        "gradient": spread(-0.25, 1.2),
        "heat_w": spread(-0.3, 1.2),
        "heat_tau": spread(35.0, 240.0),
        "loss_g_day": spread(0.0, 2.0),
        "sensor_sd": spread(0.003, 0.015),
        "bias": spread(-0.015, 0.015),
        "missing": spread(0.0, 0.1),
        "delay_samples": spread(1.0, 6.0),
        "thrust_tau": spread(0.12, 0.55),
        "scale": spread(0.7, 1.22),
    }
    for k in range(n):
        d = {key: float(v[k]) for key, v in values.items()}
        d["delay_samples"] = int(d["delay_samples"])
        yield f"lhs_{k:04d}", Plant(**d)


def rows(cases, settings, seed=0, seconds=300.0, matched=False):
    for i, (tag, plant) in enumerate(cases):
        sample = seed + i if matched else seed
        for key, (cfg, apex) in settings.items():
            tr = experiment(plant, cfg, seconds=seconds, seed=sample, apex=apex)
            yield dict(
                case=tag,
                variant=key,
                seed=sample,
                **asdict(plant),
                force_N=cfg.force,
                **tr.metrics(cfg.force),
                gain_final=tr.estimated[-1, 3],
                gain_true=plant.scale * cfg.mz / plant.mz,
            )


def write(name, data, folder=ROOT):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".csv")
    temp = path.with_suffix(".pending")
    writer = None
    with temp.open("w", encoding="utf-8", newline="") as out:
        for i, row in enumerate(data):
            if writer is None:
                writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {
                    k: f"{v:.11g}" if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )
            if i % 50 == 0:
                out.flush()
    if writer is None:
        raise ValueError(f"No data for {name}")
    temp.replace(path)
    print(path, flush=True)


NOMINAL_SETTINGS = Settings()


def traces(tag, p, cfg=NOMINAL_SETTINGS, seed=0):
    tr = experiment(p, cfg, seed=seed)
    for i, t in enumerate(tr.time):
        z, v, delta, f = tr.true[i]
        ez, ev, ea, g = tr.estimated[i]
        end = i == len(tr.command)
        yield {
            "case": tag,
            "t_s": t,
            "z_m": z,
            "v_m_s": v,
            "dT_K": delta,
            "actual_N": f,
            "measurement_m": ""
            if end or np.isnan(tr.observation[i])
            else tr.observation[i],
            "set_N": "" if end else tr.command[i],
            "prior_m": ez,
            "prior_m_s": ev,
            "prior_m_s2": ea,
            "gain": g,
        }


def main():
    parser = ArgumentParser()
    parser.add_argument("tests", nargs="*", default=["named", "lhs", "sweep"])
    opts = parser.parse_args()
    for test in opts.tests:
        if test == "named":
            write("pulse", rows(named(), VARIANTS))
            for name in ["load_100", "room", "vent", "load_2000"]:
                write(f"trace_{name}", traces(name, dict(named())[name]))
        elif test == "lhs":
            write("lhs", rows(lhs(384, 13590), VARIANTS, seed=226000, matched=True))
        elif test == "sweep":
            choices = {
                f"f{fn}": (replace(Settings(), force=fn * 0.001), True)
                for fn in (5, 10, 15, 20, 30, 45, 60)
            }
            write("force", rows(named(), choices))
        else:
            parser.error(f"Unexpected set {test}")


if __name__ == "__main__":
    main()
