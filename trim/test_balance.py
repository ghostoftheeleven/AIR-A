from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from .balance import DEFAULT_N, Block, Bounds, Room, analyse, bracket, demo, parse

ZERO = Bounds(0, 0, 0, 0, 0, 0, 0)


class CorrectionTests(TestCase):
    def test_recovery(self):
        r, rows = analyse(list(demo()))
        self.assertLess(abs(r["weather_corrected_g_day"] + 0.14), 1e-12)
        self.assertEqual(r["repeat_flags_h"], [48.0])
        self.assertEqual(r["drift_scenario"], "unresolved")
        self.assertLess(r["if_linear_g_day"][0], -0.14)
        self.assertGreater(r["if_linear_g_day"][1], -0.14)
        self.assertAlmostEqual(rows[-1]["residual_g"], -0.98, 10)
        r, _ = analyse(list(demo()), bounds=ZERO)
        np.testing.assert_allclose(r["if_linear_g_day"], [-0.14, -0.14], atol=1e-10)

    def test_flat(self):
        items = [
            Block(0, (1.0,) * 3, Room(), None, None),
            Block(24, (1.0,) * 3, Room(), None, None),
        ]
        r, rows = analyse(items, bounds=ZERO)
        self.assertAlmostEqual(r["weather_corrected_g_day"], 0.0)
        self.assertEqual(rows[1]["gas_offset_assumed"], 1)
        self.assertEqual(rows[0]["gauge_assumed"], 1)
        self.assertEqual(len(r["warnings"]), 3)

    def test_bad_data(self):
        items = list(demo())
        for values in (items[:1], items[::-1], items + items[2:]):
            with self.assertRaises(ValueError):
                analyse(values)
        with self.assertRaises(ValueError):
            bracket(items[0], DEFAULT_N * 1.2, ZERO)
        with self.assertRaises(ValueError):
            replace(items[0], readings=(0.0, float("nan"), 0.0))
        with self.assertRaises(ValueError):
            Bounds(scale_g=-1.0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            path.write_text("wrong,columns\n")
            with self.assertRaises(ValueError):
                parse(path)

    def test_limits_and_nonlinear(self):
        items = [
            Block(h, (1.0 - h / 240,) * 3, Room(), 0.0, 0.0) for h in (0, 24, 48, 72)
        ]
        r, _ = analyse(items, bounds=replace(ZERO, scale_g=0.03))
        np.testing.assert_allclose(r["if_linear_g_day"], [-0.12, -0.08], atol=1e-10)
        self.assertEqual(r["drift_scenario"], "negative")
        items[2] = replace(items[2], readings=(1.5,) * 3)
        r, _ = analyse(items, bounds=replace(ZERO, scale_g=0.03))
        self.assertIsNone(r["if_linear_g_day"])
