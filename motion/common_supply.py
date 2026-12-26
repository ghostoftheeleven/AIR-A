"""Cost of sharing flow. Conditional outlet capacities, no flow prediction."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from prototype.series import write_table

from .authority import Demand
from .body import Circle, Inertia
from .manifold import ideal, model
from .reversal_path import Lap
from .stress_drive import ROOT, load


def study(root=ROOT):
    ref = Inertia.example()
    basic = Demand(Circle(ref))
    rows = []
    for seconds in (12.0, 30.0):
        fav = load(root, seconds)
        for group, tilt, fraction, ramp in [
            ("normal", 20.0, 1.0, 0.25),
            ("tuned", fav.tilt, fav.fraction, fav.ramp),
        ]:
            lap = Lap(basic, seconds=seconds, ramp=ramp)
            for single, dual in [
                (1.0, 1.0),
                (1.0, 0.9),
                (1.0, 0.8),
                (1.0, 0.65),
                (1.0, 0.5),
                (0.8, 1.0),
                (0.6, 1.0),
                (1.2, 1.0),
                (1.5, 1.0),
                (2.0, 1.0),
            ]:
                states = ideal(tilt, fraction, dual=dual, single=single)
                spec = model(lap, states)
                steady = spec.layout.maps[0]
                hover = max(steady.cost(basic.loads(0, 0, z)) for z in (-0.03, 0.03))
                coast = max(
                    steady.cost(basic.loads(2 * np.pi / seconds, 0, z))
                    for z in (-0.03, 0.03)
                )
                check = spec.optimum(0.20, tol=5.0e-7)
                base = steady.entire(lap)
                if abs(base - spec.maximum(0, 0, seconds)[0]) > 1.0e-8:
                    raise ArithmeticError("No reversal consistency")
                for m in spec.both:
                    m.checked(m.matrix.mean(axis=1))
                rows.append(
                    {
                        "group": group,
                        "seconds": seconds,
                        "tilt_deg": tilt,
                        "fraction": fraction,
                        "ramp": ramp,
                        "single": single,
                        "dual": dual,
                        "hover_mN": hover * 1000,
                        "coast_mN": coast * 1000,
                        "forward_mN": base * 1000,
                        "with_switch_mN": check.upper * 1000,
                        "changes": len(check.changes),
                        "lower_mN": check.lower * 1000,
                        "checked_modes": len(spec.both),
                    }
                )
                print(
                    group,
                    seconds,
                    single,
                    dual,
                    round(base * 1.0e3, 2),
                    round(check.upper * 1.0e3, 2),
                    flush=True,
                )
                write_table(root / "shared_flow.csv", rows)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    study(cli.parse_args().root)
