"""Deterministic geometry and fixture tests. No real data or machine control."""

import csv
import itertools
import json
import unittest
from math import atan, degrees, log10
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchtest import trials
from prototype import layout as b

from .layout import GASKETS, PLATES, datum, gasket, screen, sheet_table, width_at
from .reaction import analyze, box, report


class Hardware(unittest.TestCase):
    def test_slot_invariants(self):
        for code in PLATES:
            s = screen(code)
            self.assertAlmostEqual(s.profile.clear_width, s.bank.width)
            self.assertAlmostEqual(s.free_mm2 / s.profile.open_mm2, s.bank.fraction)
            for i, sign in enumerate(s.bank.signs):
                for k in range(s.profile.count):
                    left = s.slot(i, 0.0, k)
                    right = s.slot(i, 40.0, k)
                    self.assertEqual(left, right)
                    mid = s.slot(i, 20.0, k)
                    self.assertAlmostEqual(mid[1] - mid[0], 7.0)
                    if code.startswith("S"):
                        self.assertEqual(left, mid)
                    else:
                        margin = mid[0] - left[1] if sign > 0 else left[0] - mid[1]
                        self.assertAlmostEqual(margin, 2.2)
                        self.assertAlmostEqual(margin - 2 * 0.5, 1.2)
                    for z in (*left, *mid):
                        self.assertLessEqual(abs(z), s.profile.height / 2 - 3.19)
            if code != "T3":
                self.assertEqual(s.axes, b.AXES)
                self.assertAlmostEqual(s.profile.length, 40.0)
        self.assertAlmostEqual(screen("Q4").solid_mm3, screen("S4").solid_mm3)
        self.assertAlmostEqual(screen("T3").solid_mm3, 33696.0)

    def test_mask_deflection(self):
        self.assertEqual(datum()[3:], ((-102.0, 40.0), (-106.0, 36.0)))
        for item in sheet_table():
            code = item["code"]
            self.assertEqual(item["max_wrong_pm08_mm2"], 0.0)
            self.assertGreater(item["min_area_pm08_mm2"] / item["open_slot_mm2"], 0.979)
            intervals = gasket(code)
            self.assertTrue(all(d > a for a, d in intervals))
            self.assertTrue(
                all(y[0] - x[1] > 1.99 for x, y in itertools.pairwise(intervals))
            )
            v = width_at(code)
            for dx in np.linspace(-0.8, 0.8, 25):
                for dz in (-0.8, 0.8):
                    area = width_at(code, float(dx), dz)
                    self.assertTrue(np.array_equal(v > 0, area > 0))
                    self.assertGreaterEqual(
                        area.sum() + 0.001, item["min_area_pm08_mm2"]
                    )
        for key in "458":

            def get(mode, key=key):
                return width_at("G" + key + mode)

            np.testing.assert_allclose(get("P") + get("M"), get("N"))
            self.assertFalse((get("P") * get("M")).any())
        self.assertAlmostEqual(width_at("G4P").sum(), 4939.2)
        self.assertAlmostEqual(width_at("G4M").sum(), 4939.2)
        self.assertAlmostEqual(width_at("G5M").sum() - width_at("G5P").sum(), 44.8)
        self.assertEqual(len(GASKETS), 9)

    def test_invalid(self):
        for fun, code in [(screen, "Q6"), (gasket, "G7P"), (gasket, "Q4P")]:
            with self.assertRaises(ValueError):
                fun(code)


class Reactions(unittest.TestCase):
    """Known synthetic vectors test all decisions, including inconclusive data."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.path = self.home / "fixture"

    def prepare(
        self,
        p=8.0,
        m=-8.5,
        db=12.0,
        n=2,
        flip_x=0.0,
        status="clear",
        keys=("Q4P", "Q4M"),
    ):
        trials.create(self.path, variants=keys, blocks=n, seed=133, target=20.0)
        setup = dict.fromkeys(trials.STRINGS, "generated fixture")
        setup.update(
            level_allowance_dB=0.03,
            cal_before_dB=94.0,
            cal_after_dB=93.95,
            chain_floor_max_dBA=4.0,
            force_allowance_mN=0.15,
        )
        (self.path / "setup.json").write_text(json.dumps(setup))
        target = self.path / "measurements.csv"
        with target.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            pos = row["variant"] == keys[0]
            on = row["phase"].startswith("on")
            row.update(
                start_s=i * 130.0,
                duration_s=130.0,
                Fx_mN=20.0 + (flip_x if pos else 0) if on else 0.0,
                Fy_mN=0.0,
                Fz_mN=(p if pos else m) * int(on) + 0.001 * i,
                electric_W=0.75 if on else 0.0,
                rpm=1100 if on else 0.0,
                LAeq_dBA=10 * log10(10**0.55 + int(on) * 10 ** (0.1 * db)),
                quality=status if on else "clear",
            )
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=trials.HEADER)
            w.writeheader()
            w.writerows(rows)
        return analyze(self.path)[1]

    def test_good_pair(self):
        info = self.prepare()
        self.assertTrue(info["both_stationary_screens_passed"])
        self.assertEqual(info["up"], "Q4P")
        self.assertEqual(info["down"], "Q4M")
        self.assertAlmostEqual(
            info["four_identical_z_both_directions_mN"], 4 * (8 - 0.15 - 0.002)
        )
        self.assertAlmostEqual(info["variants"]["Q4P"]["Fz_mean_mN"], 8.0)
        result = self.home / "out"
        self.assertEqual(report(self.path, result), info)
        with self.assertRaises(FileExistsError):
            report(self.path, result)
        self.assertFalse(analyze(self.path, required=35.0)[1]["vertical_screen_passed"])

    def test_reversed(self):
        info = self.prepare(-9.0, 9.0, db=18.0)
        self.assertTrue(info["vertical_screen_passed"])
        self.assertFalse(info["acoustic_windows_within"])
        self.assertEqual(info["up"], "Q4M")
        self.assertEqual(info["down"], "Q4P")

    def test_z_ambiguous(self):
        info = self.prepare(m=-0.07)
        self.assertFalse(info["sign_separation"])
        self.assertIsNone(info["four_identical_z_both_directions_mN"])

    def test_out_of_band(self):
        self.assertFalse(self.prepare(flip_x=0.8)["x_matched"])

    def test_single(self):
        info = self.prepare(n=1)
        self.assertTrue(info["sign_separation"])
        self.assertFalse(info["vertical_screen_passed"])

    def test_noisy(self):
        info = self.prepare(db=7.0)
        self.assertTrue(info["vertical_screen_passed"])
        self.assertFalse(info["both_stationary_screens_passed"])

    def test_vibration(self):
        self.assertFalse(self.prepare(status="vibration")["mechanical_quality_ok"])

    def test_foreign(self):
        with self.assertRaises(ValueError):
            self.prepare(keys=("Q4P", "Q5M"))

    def test_box(self):
        interval = {
            "Fx_low_mN": 1.0,
            "Fx_high_mN": 2.0,
            "Fy_low_mN": -2.0,
            "Fy_high_mN": 1.0,
            "Fz_low_mN": -1.0,
            "Fz_high_mN": 2.0,
        }
        r = box(interval)
        self.assertAlmostEqual(r["level_min_mN"], 1.0)
        self.assertAlmostEqual(r["inclination_max_deg"], degrees(atan(2.0)))
        self.assertAlmostEqual(r["inclination_min_deg"], -45.0)
        self.assertIsNone(box({**interval, "Fx_low_mN": 0.0})["inclination_max_deg"])


if __name__ == "__main__":
    unittest.main()
