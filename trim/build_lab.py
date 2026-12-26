"""Build a self-contained, no-network H1 simulator and compare JS with Python."""

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from research.flight_limits import G

from .guarded import Guard
from .independent import CHALLENGE, PLAIN, simulate
from .pulses import ADIABATIC, GAS, K_REF, LIFT_PER_K, Plant
from .trials import ROOT, named

LAB = Path(__file__).with_name("lab")
OUT = ROOT / "AIR-A-height.html"


def data():
    rng = np.random.default_rng(0)
    return {
        "controller": vars(Guard()),
        "defaultPlant": vars(Plant()),
        "noise": rng.normal(size=3000).tolist(),
        "draw": rng.random(3000).tolist(),
        "physics": {
            "gravity": G,
            "lift_k": LIFT_PER_K,
            "cap": GAS.cp,
            "k_ref": K_REF,
            "adiabatic": ADIABATIC,
        },
    }


def module():
    return (
        "const labData="
        + json.dumps(data(), separators=(",", ":"))
        + ";\n"
        + (LAB / "solver.js").read_text()
    )


def verify():
    cases = [(t, p, 0.03, False) for t, p in named()]
    for idx, force in enumerate((0.005, 0.015, 0.025, 0.060)):
        cases.append(
            (
                f"test_{idx}",
                replace(Plant(), draft=-0.04, gradient=0.8, excess_g=-0.12, heat_w=0.7),
                force,
                True,
            )
        )
    query = [(vars(p), f, b) for _, p, f, b in cases]
    script = (
        module()
        + "\nconst batch="
        + json.dumps(query)
        + """;
    console.log(JSON.stringify(batch.map(([p,f,hard])=>{
      const a=AirHeight.simulate(p,f,hard);
      const cmd=a.rows.slice(0,-1).map(x=>Math.sign(x[5]));
      return [cmd,a.rows.map(x=>x[1]),a.peak,a.starts,a.low,a.duty,a.median,a.duration];
    })));
    """
    )
    results = json.loads(
        subprocess.run(
            ["node", "-"], input=script, capture_output=True, text=True, check=True
        ).stdout
    )
    report = []
    for (tag, p, f, b), (cmd, z, peak, starts, low, duty, median, duration) in zip(
        cases, results, strict=True
    ):
        tr = simulate(p, replace(Guard(), force=f), challenge=CHALLENGE if b else PLAIN)
        m = tr.metrics(f)
        np.testing.assert_array_equal(np.sign(tr.command), cmd)
        np.testing.assert_allclose(tr.true[:, 0], z, rtol=0.0, atol=2e-10)
        np.testing.assert_allclose(
            [peak * 100, starts, low, duty, median, duration],
            [
                m[k]
                for k in (
                    "peak_cm",
                    "starts",
                    "low_pct",
                    "cmd_pct",
                    "median_low_s",
                    "duration_s",
                )
            ],
            atol=2e-8,
            rtol=0.0,
        )
        report.append(
            {
                "case": tag,
                "ticks": len(cmd),
                "max_z_diff_m": float(np.max(np.abs(tr.true[:, 0] - z))),
            }
        )
    return report


def build():
    report = verify()
    template = (LAB / "layout.html").read_text()
    for key, source in (
        ("SCREEN", (LAB / "screen.css").read_text()),
        ("ENGINE", module()),
        ("UI", (LAB / "draw.js").read_text()),
    ):
        token = "<!--" + key + "-->"
        if template.count(token) != 1:
            raise ValueError(f"Missing token {key}")
        template = template.replace(token, source)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "browser_check.json").write_text(json.dumps(report, indent=2) + "\n")
    OUT.write_text(template)
    print(f"{len(report)} JS comparisons OK. {OUT}")


if __name__ == "__main__":
    build()
