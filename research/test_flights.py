"""Synthetic motion-capture tracks for checking the RGBlimp data analysis."""

from unittest import TestCase, skipIf

try:
    import numpy as np

    from research.flights import circle, segment
except ImportError:
    np = None


@skipIf(np is None, "Для обработки внешних журналов нужен NumPy")
class FlightLogs(TestCase):
    def reference(self, period=6, rate=0.0, direction=1):
        t = np.arange(1001) / 60
        w = direction * 2 * np.pi / period
        angle = w * t
        x = 3 + 0.75 * np.cos(angle)
        y = 0.75 * np.sin(angle) - 4
        z = 0.3 + t * rate
        u = -0.75 * w * np.sin(angle)
        v = 0.75 * w * np.cos(angle)
        yaw = np.angle(np.exp(1j * (angle + np.pi / 2)))
        fl = t * 0 + 140
        return np.vstack((t, x, y, z, yaw, u, v, fl, fl - 40, t * 0))

    def test_float(self):
        for d in (-1, 1):
            a = self.reference(direction=d)
            self.assertTrue(np.allclose(circle(a[1], a[2]), [3, -4, 0.75]))
            kind, row = segment(a)
            self.assertEqual(kind, "level")
            self.assertAlmostEqual(row["period_s"], 6)
            self.assertAlmostEqual(row["speed_ms"], np.pi / 4)
            self.assertAlmostEqual(row["radius_m"], 0.75)
            self.assertEqual(row["last_row"] - row["first_row"], 360)

    def test_criteria(self):
        kind, row = segment(self.reference(rate=-0.03))
        self.assertEqual(kind, "spiral")
        self.assertAlmostEqual(row["height_span_m"], 0.18)
        kind, row = segment(self.reference(period=18))
        self.assertEqual(kind, "incomplete")
        a = self.reference()
        a[5] *= 0.7
        self.assertEqual(segment(a)[0], "irregular")
        a[7, -60] += 1
        self.assertEqual(segment(a)[0], "not_constant")
        a[7:9] = 0
        self.assertEqual(segment(a)[0], "no_command")
