"""Independent checks for the AIR-A external geometry and static estimates."""

from collections import Counter
from math import hypot, pi, sqrt
from unittest import TestCase

from research import shell as s
from research import shell_flow as flow


class Skin(TestCase):
    def test_closed_nominal_geometry(self):
        edges = Counter()
        vertices = set()
        triangles = list(s.triangles())
        self.assertEqual(len(triangles), 240)
        for _, a, b, c in triangles:
            self.assertGreater(s.norm(s.cross(s.sub(a, b), s.sub(a, c))), 1e-8)
            vertices.update((a, b, c))
            edges.update(((a, b), (b, c), (c, a)))
        self.assertEqual(len(vertices) - len(edges) // 2 + len(triangles), 2)
        self.assertTrue(all(v == 1 and edges[b, a] == 1 for (a, b), v in edges.items()))
        self.assertAlmostEqual(s.ENCLOSED * (0.675**3), 0.6230943751, 9)
        self.assertAlmostEqual(s.balance()["cover_m2"], 5.50708084326, 8)
        self.assertLess(s.GAS_VOL, s.ENCLOSED)

    def test_front_silhouette_does_not_depend_on_bladders(self):
        # Quarter outline from the centre to the side tip and on to the crown.
        points = [(0, 0), (1, 0), (1, 0.12), (0.565, 0.565), (0.12, 1), (0, 1)]
        twice = sum(x * v - y * u for (x, y), (u, v) in zip(points, points[1:]))
        self.assertAlmostEqual(flow.projected_area(), 2 * twice * 0.675**2)
        for waist, offset in ((s.RIM, 1), (s.WAIST, s.OFFSET)):
            pts = s.vertices(waist, offset)
            self.assertEqual([(pts[k][0], pts[k][2]) for k in "uDSTK"], points[1:])

    def test_distances(self):
        a, b, c = (0, 0, 0), (2, 0, 0), (0, 2, 0)
        self.assertEqual(s.point_triangle_distance((0.5, 0.5, 2), a, b, c), 2)
        self.assertAlmostEqual(s.point_triangle_distance((2, 2, 0), a, b, c), sqrt(2))
        self.assertEqual(s.point_triangle_distance((-3, -4, 0), a, b, c), 5)
        v = s.balance()
        self.assertGreater(v["chamber_skin_mm"], 22)
        self.assertGreater(v["module_skin_mm"], 22)
        self.assertGreater(v["module_gas_mm"], 98)
        self.assertGreater(min(s.MODULE[:2]) * 0.675, hypot(s.DUCT, s.LENGTH) / 2)
        self.assertLess(s.clearances(s.GAS, s.MODULE, s.RIM, 1)[0], 0)

    def test_projection_scale_and_symmetry(self):
        self.assertAlmostEqual(flow.projected_area(90), 1.0839696, 6)
        self.assertAlmostEqual(flow.projected_area(plan=True), 1.046117, 6)
        self.assertAlmostEqual(flow.projected_area(-29), flow.projected_area(29))
        self.assertAlmostEqual(
            flow.projected_area(37, width_cm=67.5) * 4, flow.projected_area(37)
        )

    def test_reference_ball(self):
        a = s.balance(64 / s.GAS[0])
        b = s.Sphere(64, helium_fraction=0.95, volume_fraction=0.9)
        self.assertAlmostEqual(a["net_g"], b.lift_g)
        self.assertAlmostEqual(a["cell_g"], b.envelope_g)
        self.assertAlmostEqual(a["available_g"], b.equipment_limit_g - s.BASE)
        self.assertAlmostEqual(a["available_g"], 5.47, 2)
        self.assertAlmostEqual(s.chamber((1, 1, 1))[1], 4 * pi / 3)
        self.assertLess(s.chamber((1, 0.95, 1))[0], 4 * pi)

    def test_accounting(self):
        a = s.balance()
        self.assertAlmostEqual(a["nominal_l"], 1000 * pi * (1.35 * 0.58) ** 3 / 6)
        self.assertAlmostEqual(a["available_g"], 89.057, 3)
        self.assertAlmostEqual(a["margin_g"], 13.986, 3)
        self.assertAlmostEqual(s.edges()["rib_g"], 19.027, 3)
        for w in (110, 120, 135, 150):
            for travel in (0, 10):
                a = s.balance(w, travel_mm=travel)
                self.assertAlmostEqual(
                    a["net_g"],
                    sum(
                        a[k]
                        for k in (
                            "cell_g",
                            "equipment_g",
                            "skin_g",
                            "frame_g",
                            "margin_g",
                        )
                    ),
                )
                self.assertAlmostEqual(a["skin_g"], 10 * a["cover_m2"])
        self.assertAlmostEqual(s.minimum(), 130.6573, 4)
        self.assertAlmostEqual(s.balance(s.minimum())["margin_g"], 0, 9)
        self.assertGreater(s.minimum(travel_mm=10), s.minimum())
        self.assertLess(s.balance(skin_g_m2=15)["margin_g"], 0)
        for settings in (
            {"width_cm": 0},
            {"fill": 1.5},
            {"gas_film": -1},
            {"purity": 0},
            {"travel_mm": -1},
        ):
            with self.assertRaises(ValueError):
                s.balance(**settings)


class Passage(TestCase):
    def test_disk(self):
        self.assertAlmostEqual(flow.section_of_disk(1, 2, -2, 2), pi)
        self.assertAlmostEqual(flow.section_of_disk(1, 2, 0, 2), pi / 2)
        self.assertAlmostEqual(flow.section_of_disk(1, 0.2, -0.2, 0.2), 0.16)
        self.assertAlmostEqual(flow.section_of_disk(1, 0.1, 2, 3), 0)

    def test_tilt(self):
        for travel in (0, 5, 10):
            a = s.balance(travel_mm=travel)
            b = flow.slots(extra_mm=travel)
            self.assertAlmostEqual(a["front_free_cm2"], b["face_free_cm2"])
            self.assertAlmostEqual(a["side_free_cm2"], b["flank_free_cm2"])
            self.assertLess(b["face_projected_cm2"], b["face_free_cm2"])
            self.assertLess(b["centreline_limit_deg"], 15)
            self.assertGreater(b["edge_clearance_mm"], s.DISK * 500)
        self.assertAlmostEqual(flow.slots()["straight_overlap"], 0.620246, 6)
        self.assertAlmostEqual(flow.slots()["required_30deg_mm"], 196.808, 3)
        self.assertGreater(flow.exit_turn()["relative"], 1)
        self.assertLess(flow.exit_turn(extra_mm=0)["relative"], 1)
        self.assertLess(flow.exit_turn(free=0.5)["relative"], 1)
        self.assertLess(flow.exit_turn(inset_mm=10)["relative"], 1)
        self.assertAlmostEqual(
            flow.exit_turn(angle_deg=0)["relative"],
            flow.slots(extra_mm=10)["face_relative"],
        )
        self.assertEqual(flow.exit_turn(inset_mm=200)["relative"], 0)

    def test_maximum_sweep(self):
        v = flow.footprint()
        self.assertAlmostEqual(v["centre_max_m"], 1.725)
        self.assertAlmostEqual(v["orbit_diameter_m"], 3.559094, 6)
        self.assertAlmostEqual(v["yaw_diameter_m"] * 100, s.balance()["turn_cm"])
        self.assertAlmostEqual(v["room_side_m"], v["orbit_diameter_m"] + 0.4)
        self.assertLess(v["orbit_diameter_m"], 2 * v["orbit_m"] + v["yaw_diameter_m"])
        with self.assertRaises(ValueError):
            flow.footprint(orbit_m=0.15)

    def test_cruise_only(self):
        area = flow.projected_area(90)
        a, b, c = (flow.cruise(t, area, k) for t, k in ((8, 0), (16, 0), (8, 1)))
        self.assertAlmostEqual(a["combined_mn"], 4 * b["combined_mn"])
        self.assertEqual(a["drag_mn"], c["drag_mn"])
        self.assertGreater(c["inward_mn"], a["inward_mn"])
        self.assertAlmostEqual(c["mass_kg"], s.ENCLOSED * 0.675**3 * s.RHO)
