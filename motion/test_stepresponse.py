"""Independent numerical checks of torque transport, vector and time guards."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import stepresponse as s


class Trace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "artificial.csv"
        self.cfg = s.example(self.path)

    def test_exact(self):
        x = s.analyse(self.cfg, self.path)
        self.assertAlmostEqual(x["negative_over_positive"], 0.6)
        self.assertAlmostEqual(x["time_to_band_s"], 0.192)
        np.testing.assert_allclose(x["timing_enclosure_s"], [0.189, 0.193])
        self.assertAlmostEqual(x["second"]["elevation_deg"], 14.0362434679)
        np.testing.assert_allclose(x["first"]["F_mN"], [-80, -60, 25])
        # m = [.30,.42,0.] x [36.,48.,15.]
        np.testing.assert_allclose(x["second"]["M_B_mNm"], [6.3, -4.5, -0.72])
        # Linear deceleration to rest at .11, opposite acceleration over .09,
        # sampled .082 s of the second, triangle quadrature exact here.
        u = 0.11 / 2
        w = 0.082**2 / 0.18
        out = x["impulse_vs_zero_mNs"]
        f = np.array([-80, -60, 25])
        g = np.array([36, 48, 15])
        np.testing.assert_allclose(out["vector"], u * f + w * g)
        self.assertAlmostEqual(out["norm_integral"], u * s.norm(f) + w * s.norm(g))
        self.assertGreater(out["norm_integral"], s.norm(np.array(out["vector"])))
        self.assertLess(x["ratio_bounds"][0], 0.6)
        self.assertGreater(x["ratio_bounds"][1], 0.6)

    def test_late(self):
        lines = self.path.read_text().splitlines()
        # Last change-phase sample leaves the direction band with the correct
        # magnitude. A scalar 90% rise-time criterion would miss this.
        row = lines[700].split(",")
        row[3:6] = ["-45", "37", "17"]
        lines[700] = ",".join(row)
        self.path.write_text("\n".join(lines))
        x = s.analyse(self.cfg, self.path)
        self.assertAlmostEqual(x["time_to_band_s"], 0.4)

    def test_orientations(self):
        for sign, next_sign in [(1, 1), (0, 1), (-1, 1)]:
            cfg = replace(
                self.cfg, first_sign=sign, final_sign=next_sign, command_s=0.9991
            )
            s.example(self.path, cfg)
            x = s.analyse(cfg, self.path)
            self.assertAlmostEqual(x["time_to_band_s"], 0.1929)
            if sign < 0:
                self.assertAlmostEqual(x["negative_over_positive"], 1 / 0.6)
            else:
                self.assertNotIn("negative_over_positive", x)

    def test_axis(self):
        a = s.angles(np.array([0.01, 0, 100]), 0.05)
        self.assertIsNone(a["azimuth_deg"])
        self.assertGreater(a["cone_deg"], 0.02)
        with self.assertRaises(ValueError):
            s.angles(np.zeros(3), 0.2)

    def test_bad_config(self):
        for k, v in [
            ("transform", np.diag([-1, 1, 1]).tolist()),
            ("max_gap_ms", 11),
            ("dynamic_calibration", False),
            ("relative_band", 0.21),
            ("origin", "predicted"),
            ("signed_validation", 1),
            ("max_gap_ms", np.nan),
            ("r_sensor_from_B_m", [0.0, 406.0, 0.0]),
            ("first_sign", True),
        ]:
            with self.subTest(key=k), self.assertRaises(ValueError):
                replace(self.cfg, **{k: v})

    def test_inadequate(self):
        for k, v in [
            ("command_s", 0.95),
            ("first_sign", -1),
            ("final_sign", 1),
            ("force_bound_mN", 1.6),
            ("torque_bound_mNm", 0.25),
            ("position_bound_mm", 10),
            ("dwell_s", 0.5),
            ("max_gap_ms", 1),
        ]:
            with self.subTest(key=k), self.assertRaises(ValueError):
                s.analyse(replace(self.cfg, **{k: v}), self.path)

    def test_bad_trace(self):
        lines = self.path.read_text().splitlines()
        for change in (
            None,
            lines[200],
            lines[201].replace(",ok", ",sat"),
            "0.3,stop",
            lines[201].replace("spin", "first"),
            lines[201].replace(lines[201].split(",")[2], "NaN"),
        ):
            data = lines.copy()
            data[201:202] = [] if change is None else [change]
            self.path.write_text("\n".join(data))
            with self.assertRaises(ValueError):
                s.analyse(self.cfg, self.path)

    def test_file(self):
        s.fill(self.root)
        cfg = s.load(self.root / "synthetic-fixture.json")
        self.assertEqual(cfg, self.cfg)
        with self.assertRaises(ValueError):
            s.load(self.root / "empty.json")
        with self.assertRaises(ValueError):
            s.analyse(cfg, self.root / "empty.csv")
        with self.assertRaises(FileExistsError):
            s.dump(self.path, {}, "x")


if __name__ == "__main__":
    unittest.main()
