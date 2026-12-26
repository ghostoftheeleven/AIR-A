"""Independent swept envelope, analytic peaks and offline solver checks."""

import json
import shutil
import subprocess
import unittest
from dataclasses import asdict

import numpy as np

from .authority import Demand, cost, facets
from .body import Circle, damping
from .planner import SOURCE, parameters, table
from .room import Move, Room, inertia, outline, space
from .wrench import Split


class RoomTest(unittest.TestCase):
    def test_exact(self):
        for arc in (60, -40, 360):
            m = Move(arc=arc)
            d = Demand(Circle(inertia(m.shell)))
            self.assertAlmostEqual(
                m.effort()["peak_mN"], 1000 * cost(d, Split(), m.duration, arc)
            )
        self.assertAlmostEqual(space(m)["width_m"], 3.959094125)
        self.assertAlmostEqual(space(m)["depth_m"], 3.959094125)
        self.assertAlmostEqual(m.effort()["min_duration_s"], 29.80148079)

    def test_plan(self):
        rng = np.random.default_rng(59)
        p = outline()[0]
        for kind in ("arc", "shift"):
            for _ in range(10):
                arc = rng.uniform(-360, 360)
                m = Move(
                    kind=kind,
                    arc=arc,
                    orientation=rng.uniform(-180, 180),
                    radius=rng.uniform(0.8, 2),
                )
                r = Room(centered=False)
                q = np.linspace(-0.5, 0.5, 20001)[:, None]
                t = np.deg2rad(m.orientation + (q * arc if kind == "arc" else 0))
                x = p[:, 0] + (0.0 if kind == "arc" else q * m.length)
                y = p[:, 1] + m.radius
                v = x * np.cos(t) + y * np.sin(t)
                w = y * np.cos(t) - x * np.sin(t)
                g = space(m, r)
                for key, z in (("width_m", v), ("depth_m", w)):
                    high = max(r.reference, z.max())
                    low = min(-r.reference, z.min())
                    self.assertAlmostEqual(
                        g[key] - 2 * r.allowance, high - low, places=6
                    )

    def test_shift(self):
        m = Move(kind="shift", duration=4)
        self.assertAlmostEqual(m.effort()["peak_mN"], 201.2372511, places=6)
        self.assertAlmostEqual(space(m)["width_m"], 2.35)
        self.assertAlmostEqual(space(m, Room(centered=False))["depth_m"], 2.418243197)
        t = np.linspace(0, 1, 10001)
        x = np.minimum(1, np.minimum(t, 1 - t) / m.ramp)
        speed = x * x * (3 - 2 * x) * m.length / (m.duration * (1 - m.ramp))
        rate = (
            6
            * x
            * (1 - x)
            * np.sign(0.5 - t)
            * m.length
            / (m.duration**2 * m.ramp * (1 - m.ramp))
        )
        w = np.zeros((len(speed), 6))
        w[:, [0, 1, 5]] = damping().loads([1.0, 0.0, 0.0]) * speed[:, None] ** 2
        w[:, 0] += rate * inertia("clear").mx
        w[:, 4] = -0.2713062343 * m.height_cg * rate
        f = facets(Split())
        self.assertAlmostEqual(
            1000 * np.max(w @ f.T + abs(f[:, 2]) * m.hold),
            m.effort()["peak_mN"],
            places=4,
        )

    def test_drag(self):
        v = table()
        for u, w in [(1, 0), (0, 1), (0.4, -1), (-1.6, 2.0), (0.1, 2.1)]:
            velocity = v[:, :2] @ [u, w]
            dx, dz = (velocity * abs(velocity) * v[:, 2]) @ v[:, :2]
            np.testing.assert_allclose(
                [dx, 0, dz], damping().loads([u, 0, w], 1.0), atol=2.0e-11
            )

    @unittest.skipUnless(shutil.which("node"), "Node required for JS cross-check")
    def test_solve(self):
        cases = []
        for i in range(120):
            g = np.random.default_rng(424 + i)
            m = Move(
                kind="shift" if i % 4 == 0 else "arc",
                radius=g.uniform(0.75, 2),
                arc=g.uniform(-360, 360),
                length=g.uniform(0.2, 2),
                orientation=g.uniform(-180, 180),
                duration=g.uniform(1, 60),
                ramp=g.uniform(0.1, 0.5),
                hold=g.uniform(0.002, 0.04),
                capacity=g.uniform(0.01, 0.3),
                cd=g.uniform(0.3, 1.3),
                height_cg=g.uniform(0.0, 0.08),
                tilt=g.uniform(12.0, 50.0),
                fraction=g.uniform(),
                shell=("clear", "wide", "solid")[i % 3],
            )
            r = Room(
                width=g.uniform(2, 7),
                depth=g.uniform(2, 7),
                height=g.uniform(2, 4),
                level=g.uniform(0.8, 2.6),
                allowance=g.uniform(0, 0.35),
                centered=bool(i % 2),
            )
            cases.append((m, r))
        code = (
            (SOURCE / "solver.js")
            .read_text()
            .replace("/*DATA*/", json.dumps(parameters()))
        )
        code += (
            "\nconst cases="
            + json.dumps([{**asdict(m), **asdict(r)} for m, r in cases])
            + ";\nconsole.log(JSON.stringify(cases.map(p=>M1.solve(p).stats)))"
        )
        results = json.loads(subprocess.check_output(["node"], input=code, text=True))
        for (m, r), answer in zip(cases, results, strict=True):
            for k, v in {**space(m, r), **m.effort()}.items():
                if v is None or type(v) is bool:
                    self.assertIs(answer[k], v)
                else:
                    self.assertAlmostEqual(
                        answer[k], v, delta=max(1.0, abs(v)) * 2.0e-10
                    )

    def test_invalid(self):
        for c in (
            {"radius": 0.1},
            {"hold": -1},
            {"arc": np.nan},
            {"tilt": 89.0},
            {"kind": "fault"},
        ):
            with self.assertRaises(ValueError):
                Move(**c)
        self.assertIsNone(Move(capacity=0.015).effort()["min_duration_s"])
        self.assertFalse(space(Move(), Room(width=2.0))["meets_allowance"])


if __name__ == "__main__":
    unittest.main()
