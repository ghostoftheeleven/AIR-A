"""Manually shifted plates and analytic extreme positions in the hole domain."""

import unittest
from itertools import product

import numpy as np

from prototype import layout as b

from .layout import gasket, screen
from .register import SCENARIOS, Alignment, checks


class TestRegister(unittest.TestCase):
    def test_shifts(self):
        rng = np.random.default_rng(365)
        for case in SCENARIOS.values():
            bound = case.limits(36.8)
            n = 32000
            angle = np.deg2rad(bound["max_yaw_deg"]) * rng.uniform(-1, 1, n)
            d = bound["max_hole_motion_mm"]
            tr = rng.uniform(-d, d, (n, 2))
            c = np.cos(angle) - 1
            s = np.sin(angle)
            rotation = np.stack([[c, -s], [s, c]]).transpose(2, 0, 1)
            holes = np.asarray(b.AXES) @ rotation.transpose(0, 2, 1) + tr[:, None]
            good = np.max(np.linalg.norm(holes, axis=2), axis=1) <= d
            self.assertGreater(good.sum(), 4000)
            e = case.edge_error
            corners = np.array(
                list(product([-(91.6 + e), 91.6 + e], [-(36.8 + e), 36.8 + e]))
            )
            a = corners @ rotation[good].transpose(0, 2, 1) + tr[good, None]
            self.assertTrue((abs(a[:, :, 0]) <= bound["max_x_mm"] + 1.0e-10).all())
            self.assertTrue((abs(a[:, :, 1]) <= bound["max_z_mm"] + 1.0e-10).all())

    def test_equal_and_loose(self):
        for code in ("G4P", "G5M", "G8P"):
            self.assertGreater(checks(code)["min_wrong_lane_gap_mm"], 0.78)
            self.assertGreater(
                checks(code, SCENARIOS["small"])["min_wrong_lane_gap_mm"], 0.38
            )
            self.assertLess(
                checks(code, SCENARIOS["loose"])["min_wrong_lane_gap_mm"], 0
            )
        self.assertAlmostEqual(
            checks("G4P", Alignment(bore_diameter=3.0))["minimum_open_mm2"], 4939.2
        )
        self.assertIsNone(checks("G4N")["min_wrong_lane_gap_mm"])

    def test_actual_loose_contact(self):
        # Translation alone is sufficient to defeat isolation in this
        # manufactured worst-case combination. Check the +X edge of lane 1.
        fit = SCENARIOS["loose"]
        reach = fit.limits(36.8)["max_hole_motion_mm"]
        gap = screen("Q4").bank.intervals[1, 0] - gasket("G4P")[0][1]
        self.assertAlmostEqual(gap - 2 * fit.edge_error - reach, -0.1)

    def test_refuse(self):
        for invalid in (
            Alignment(bore_diameter=2.5),
            Alignment(bore_position=-1.0),
            Alignment(edge_error=9.0),
        ):
            with self.assertRaises(ValueError):
                checks("G4P", invalid)


if __name__ == "__main__":
    unittest.main()
