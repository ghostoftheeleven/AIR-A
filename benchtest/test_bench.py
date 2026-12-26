"""Synthetic unit fixtures only. No observation here is a physical result."""

import csv
import json
import unittest
from math import hypot, log10
from pathlib import Path
from tempfile import TemporaryDirectory

from . import listening as l
from . import sound as s
from . import trials as t


def pair(a, b):
    return s.level_db(s.energy(a) + s.energy(b))


class Acoustics(unittest.TestCase):
    def test_energy(self):
        for db in (-5.0, 0.0, 12.5, 50.0, 90.0):
            self.assertAlmostEqual(s.level_db(s.energy(db)), db, places=12)
        self.assertAlmostEqual(s.average_db([10.0, 20.0]), 10 * log10(55))
        self.assertIsNone(s.difference(20, 25))
        self.assertIsNone(s.difference(30.999, 25))
        self.assertAlmostEqual(s.difference(pair(17, 7), 7), 17.0)
        self.assertAlmostEqual(s.difference(31, 25), 29.74372422564, places=8)
        with self.assertRaises(ValueError):
            s.level_db(0)

    def test_budgets(self):
        data = s.budget()
        self.assertAlmostEqual(data["whole_dBA"], 19.13174676, places=7)
        self.assertAlmostEqual(data["one_dBA"], 13.11114684, places=7)
        for k in (6, 10):
            off = data[f"measured_off_max_{k}dB"]
            self.assertAlmostEqual(pair(off, data["one_dBA"]) - off, k)
        other = s.budget(other=14.0)
        self.assertAlmostEqual(
            pair(pair(25.0, other["one_dBA"] + 10 * log10(4)), 14.0), 26.0
        )
        for case in [{"limit": 0.0}, {"channels": 0}, {"other": 20.0}]:
            with self.assertRaises(ValueError):
                s.budget(**case)

    def test_measured(self):
        # Common self-noise is present in all four windows.
        for floor in (5.0, 12.0, 18.0, 23.0):
            off = pair(floor, 25.0)
            on = pair(off, 19.131746756198847)
            result = s.bracket(off, off, [on, on], 0.001, floor)
            self.assertLessEqual(result["delta_low_dB"], 1.0)
            self.assertGreaterEqual(result["room_rise_upper_dB"], 1.0)
            self.assertIsNone(result["source_dBA"])
        case = s.bracket(7.0, 7.0, [pair(7.0, 12.5)] * 2, 0.1, 5.5)
        self.assertAlmostEqual(case["source_dBA"], 12.5)
        self.assertLess(case["source_low_dBA"], 12.5)
        self.assertGreater(case["source_high_dBA"], 12.5)
        hidden = s.bracket(7.0, 7.0, [13.1] * 2, 0.1, 5.5)
        self.assertIsNone(hidden["source_dBA"])
        self.assertIsNone(
            s.bracket(5.0, 5.0, [5.4, 5.5], 0.1, 5.0)["room_rise_upper_dB"]
        )


class Listening(unittest.TestCase):
    def test_exact(self):
        self.assertAlmostEqual(l.upper(0, 40), 1 - 0.05 ** (1 / 40))
        self.assertEqual(l.upper(40, 40), 1.0)
        self.assertAlmostEqual(l.upper(21, 40), 0.6623036272456473)
        self.assertAlmostEqual(l.binomial(18, 37, 0.5), 0.5)
        self.assertEqual(l.design(40)["range_to_support_limit"], [15, 21])
        self.assertEqual(l.design(80)["range_to_support_limit"], [33, 45])
        self.assertEqual(l.evaluate(14, 40)["flag"], "check_reversal")
        self.assertEqual(l.evaluate(25, 40)["flag"], "unresolved")
        self.assertEqual(l.evaluate(26, 40)["flag"], "detectable")

    def test_sequence(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "one"
            key = l.create(p, 40)
            with self.assertRaises(ValueError):
                l.score(p)
            with self.assertRaises(FileExistsError):
                l.create(p)

            def setseq(file, col, seq):
                with file.open("w", encoding="utf-8-sig", newline="") as out:
                    w = csv.writer(out)
                    w.writerow(["test", "trial", col])
                    for j, v in enumerate(seq, 1):
                        w.writerow([key, j, v])

            a = p / "listener" / "answers.csv"
            setseq(p / "operator" / "order.csv", "on_interval", [1, 2] * 20)
            setseq(a, "answer", [1] * 40)
            self.assertEqual(l.score(p)["flag"], "check_interval_bias")
            setseq(a, "answer", [1, 1, 2, 2] * 10)
            self.assertEqual(l.score(p)["flag"], "below_chosen_threshold")
            setseq(a, "answer", [2, 1] * 20)
            self.assertEqual(l.score(p)["flag"], "check_reversal")
            setseq(a, "answer", [1] * 39)
            with self.assertRaises(ValueError):
                l.score(p)


class Forms(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "test"
        t.create(self.home, blocks=2, seed=93)
        self.csv = self.home / "measurements.csv"
        self.ref = self.home / "setup.json"
        self.setup = dict.fromkeys(t.STRINGS, "synthetic test only")
        self.setup.update(
            level_allowance_dB=0.1,
            chain_floor_max_dBA=5.5,
            force_allowance_mN=0.1,
            cal_before_dB=94.1,
            cal_after_dB=94.0,
        )
        self.ref.write_text(json.dumps(self.setup))
        with self.csv.open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        for i, row in enumerate(self.rows):
            on = row["phase"].startswith("on")
            db = 12.8 if row["variant"] == "Q848" else 15.8
            row.update(
                start_s=120 * i,
                duration_s=120,
                Fx_mN=(10.0 if on else 0) + i * 0.01,
                Fy_mN=2.0 if on else 0,
                Fz_mN=-1.0 if on else 0,
                electric_W=1.0 if on else 0,
                rpm=900 if on else 0,
                LAeq_dBA=pair(db, 6.0) if on else 6.0,
                quality="clear",
            )

    def fill(self):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=t.HEADER)
            writer.writeheader()
            writer.writerows(self.rows)

    def test_usable(self):
        with self.assertRaises(ValueError):
            t.analysis(self.home)
        self.fill()
        rows, blocks, summary = t.analysis(self.home)
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(blocks), 2)
        for row in rows:
            self.assertAlmostEqual(row["Fx_mN"], 10.0)
            self.assertAlmostEqual(row["horizontal_mN"], hypot(10.0, 2.0))
        for block in blocks:
            self.assertAlmostEqual(block["diff_a_minus_b_dB"], -3.0)
        self.assertEqual(summary["lower_in_every_block"], "Q848")
        self.assertTrue(summary["variants"]["Q848"]["all_windows_within"])
        self.assertEqual(summary["variants"]["S848"]["counts"]["above"], 4)
        dest = self.home / "report"
        t.report(self.home, dest)
        with self.assertRaises(FileExistsError):
            t.report(self.home, dest)
        self.assertEqual(json.loads((dest / "summary.json").read_text()), summary)

    def test_whole(self):
        path = self.home / "plan.json"
        p = json.loads(path.read_text())
        p["mode"] = "whole"
        path.write_text(json.dumps(p))
        for row in self.rows:
            increase = 0.5 if row["variant"] == "Q848" else 1.6
            row["LAeq_dBA"] = 25.0 + (increase if row["phase"].startswith("on") else 0)
        self.fill()
        rows, _, summary = t.analysis(self.home)
        self.assertEqual(summary["lower_in_every_block"], "Q848")
        self.assertTrue(summary["variants"]["Q848"]["all_windows_within"])
        self.assertTrue(all(r["source_dBA"] is None for r in rows))
        self.assertTrue(any(r["outcome"] == "above" for r in rows))
        self.setup["chain_floor_max_dBA"] = 21
        self.ref.write_text(json.dumps(self.setup))
        self.assertTrue(
            all("chain_self_noise" in r["notes"] for r in t.analysis(self.home)[0])
        )

    def test_review(self):
        for i, key, replacement, reason in (
            (1, "Fx_mN", 10.31, "thrust_drift"),
            (1, "Fx_mN", 10.55, "target_band"),
            (1, "electric_W", 1.02, "power_drift"),
            (1, "quality", "tone", "tone_review"),
            (1, "quality", "vibration", "vibration_review"),
            (1, "LAeq_dBA", 8, "insufficient_contrast"),
            (3, "LAeq_dBA", 7, "background_drift"),
        ):
            before = self.rows[i][key]
            self.rows[i][key] = replacement
            self.fill()
            rows, blocks, summary = t.analysis(self.home)
            self.assertEqual(rows[0]["outcome"], "review")
            self.assertIn(reason, rows[0]["notes"])
            self.assertFalse(blocks[0]["eligible"])
            self.assertIsNone(summary["lower_in_every_block"])
            self.rows[i][key] = before

    def test_pairing(self):
        for r in self.rows:
            if r["phase"].startswith("on"):
                r["Fx_mN"] += 0.22 if r["variant"] == "Q848" else -0.22
        self.fill()
        rows, blocks, summary = t.analysis(self.home)
        self.assertTrue(all(r["force_usable"] for r in rows))
        self.assertTrue(all(not r["eligible"] for r in blocks))
        self.assertIsNone(summary["lower_in_every_block"])

    def test_invalid(self):
        for i, key, replacement in (
            (0, "start_s", -1.0),
            (2, "duration_s", 110.0),
            (1, "electric_W", 0.0),
            (1, "rpm", "nan"),
            (0, "rpm", 3.0),
            (2, "quality", ""),
            (3, "variant", "mixed"),
        ):
            before = self.rows[i][key]
            self.rows[i][key] = replacement
            self.fill()
            with self.assertRaises(ValueError):
                t.analysis(self.home)
            self.rows[i][key] = before


if __name__ == "__main__":
    unittest.main()
