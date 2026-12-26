"""Synthetic numeric fixtures, never measurements of AIR-A."""

import json
import unittest
import wave
from math import log10, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np

    from . import spectrum as sp
except ImportError:
    np = None


@unittest.skipIf(np is None, "Optional NumPy missing")
class FFT(unittest.TestCase):
    def test_scaling(self):
        for size in (199, 200, 4096):
            w = np.hanning(size + 1)[:-1]
            x = np.random.default_rng(42).normal(size=size)
            a = sp.window_power(x, w)
            self.assertAlmostEqual(
                a.sum(), (((x - x.mean()) * w) ** 2).sum() / np.sum(w * w), places=11
            )
        x = np.ones(101)
        self.assertAlmostEqual(sp.band(x, 0.5, 10.8, 29.3), 37.0)
        self.assertAlmostEqual(
            sp.band(x, 0.5, 10.8, 17.0) + sp.band(x, 0.5, 17.0, 29.3), 37.0
        )

    def test_recordings(self):
        for width in (2, 3, 4):
            cap = 1 << (8 * width - 1)
            raw = [0, 123, 1 - cap, -1, cap - 2, 111]
            pack = b"".join(k.to_bytes(width, "little", signed=True) for k in raw)
            out = sp.pcm(pack, width, 2, 1)
            np.testing.assert_array_equal(out, np.asarray(raw)[::2] / cap)
            with self.assertRaises(ValueError):
                sp.pcm((-cap).to_bytes(width, "little", signed=True), width, 1, 1)
            with self.assertRaises(ValueError):
                sp.pcm(pack, width, 2, 3)

    def test_band(self):
        lo, a, b, hi = sp.critical_edges(1600.0)
        np.testing.assert_allclose(
            (lo, a, b, hi), (1276.0, 1485.0, 1724.0, 2002.0), atol=1.0
        )
        self.assertAlmostEqual(sp.lth(167.5), 8.621226)
        self.assertAlmostEqual(sp.pr_target(100.0), 19.0)
        spectrum = np.zeros(12001)
        spectrum[[1400, 1600, 1800]] = [7.70e-5, 1.10e-3, 6.12e-5]
        self.assertAlmostEqual(
            sp.prominence(spectrum, 1.0, 1600.0),
            10 * log10(1.10e-3 / ((7.7e-5 + 6.12e-5) * 0.5)),
        )
        self.assertIsNone(sp.prominence(spectrum, 1.0, 73.0))
        for f in (89.1, 100.0, 120.0, 160.0, 170.0, 200.0, 500.0, 8000.0, 11000.0):
            pr = sp.prominence(np.ones(24001), 1.0, f)
            self.assertLess(abs(pr), 0.5)

    def test_calibration(self):
        a = np.zeros(16001)
        a[1000] = 0.01
        s = sp.Spectrum(32000, 32000, 20, a, a * 0, 10.0, 0.15)
        self.assertAlmostEqual(sp.calibration(s, 20 * log10(1 / 2.0e-5)), 10.0)
        with self.assertRaises(ValueError):
            sp.calibration(s, 94.0, 250.0)

    def test_end_to_end(self):
        # A numeric test with a 160 Hz component at order 8 (1 200 rpm)
        # and a persistent unrelated line at 50 Hz. Local temporary files
        # are deleted before leaving this test. Nothing is played.
        with TemporaryDirectory() as root:
            home = Path(root)
            sr = 32000
            t = np.arange(sr * 10) / sr
            rng = np.random.default_rng(41)
            x = rng.normal(size=len(t)) * 0.0005 + 0.001 * np.sin(2 * np.pi * 50 * t)
            for name, signal in [
                ("off", x),
                ("on", x + 0.02 * np.sin(2 * np.pi * 160 * t)),
            ]:
                with wave.open(str(home / name), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes((signal * 32768).round().astype("<i2").tobytes())
            spec = sp.read_pcm(home / "on")
            baseline = sp.read_pcm(home / "off")
            lines = sp.candidates(spec, baseline, baseline, 1200, 8, 1.0)
            self.assertEqual(lines[0]["peak_Hz"], 160.0)
            self.assertEqual(lines[0]["near_blade_harmonic"], 1)
            self.assertAlmostEqual(
                lines[0]["bins_dB_SPL"], 20 * log10(0.02 / sqrt(2) / 2e-5), delta=0.03
            )
            self.assertTrue(lines[0]["raw_PR_above"])
            self.assertFalse(
                next(r for r in lines if r["peak_Hz"] == 50.0)["candidate_added_line"]
            )
            result = sp.run(
                home / "off", home / "on", home / "off", 1200, 8, home / "results"
            )
            self.assertEqual(result["blade_pass_Hz"], 160.0)
            self.assertGreater(result["added"], 0)
            self.assertEqual(
                json.loads((home / "results" / "analysis.json").read_text())["windows"],
                [19] * 3,
            )


if __name__ == "__main__":
    unittest.main()
