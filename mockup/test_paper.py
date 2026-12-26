"""Geometry checks. Use python -m mockup.audit for the printed/exported files."""

import unittest
from itertools import product

from motion import added, sheets

from . import audit, cell, physical, prediction
from . import folds as f
from . import pattern as p


class Paper(unittest.TestCase):
    def test_nets(self):
        state = audit.sector_fit()
        self.assertLess(state["max_foldback_mm"], 1e-8)
        self.assertGreater(state["min_strip_to_window_mm"], 0.75)
        self.assertAlmostEqual(state["window_removed_cm2"], 103.373671, places=5)

    def test_symmetry(self):
        self.assertEqual(set(physical.ORDER.values()), set(product((-1, 1), repeat=3)))
        self.assertEqual(len(p.JOINS), len(f.MAIN) - 2)
        for i, j in f.JOINS:
            self.assertAlmostEqual(f.crease(i, j), f.crease(j, i))
        a = p.prepare()
        self.assertTrue(f.check(a))

    def test_surrogate(self):
        data = cell.check()
        self.assertGreater(data["min_radial_clearance_mm"], 4.8)
        self.assertAlmostEqual(data["volume_l"], 1.809740914, places=7)

    def test_discretization(self):
        for name in prediction.STATES:
            t = prediction.geometry(name)
            n = added.regular(t, 0.0135)
            self.assertAlmostEqual(
                added.geometry(n)[2].sum(), added.geometry(t)[2].sum(), places=9
            )
            _pts, _faces, _sym, _flags, bound = sheets.connectivity(n)
            self.assertEqual(len(bound) == 0, name == "shell")

    def test_rendered_areas(self):
        for state in ("vent", "slot"):
            obj = physical.objects(vent=state == "vent")
            self.assertEqual(len(obj), 42)
            area = sum(r["area_mm2"] for r in obj if r["part"] != "tube") * 1.0e-6
            expect = added.geometry(prediction.geometry(state))[2].sum() * 8.0
            self.assertAlmostEqual(area, expect, places=8)
        result = audit.layout_area()
        self.assertAlmostEqual(result["areas_m2"]["slot"], 0.3087668334)


if __name__ == "__main__":
    unittest.main()
