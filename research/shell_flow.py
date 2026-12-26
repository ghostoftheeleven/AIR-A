"""Static packaging, aperture line of sight and reference motion for AIR-A.

No blade model, pressure drop, flow distribution or sound prediction here.
All lengths in metres unless the column explicitly indicates another unit.
"""

from argparse import ArgumentParser
from itertools import product
from math import asin, atan, cos, degrees, hypot, pi, radians, sin, sqrt, tan
from pathlib import Path

from . import shell as s
from .study import write_data


def section_of_disk(radius, half_height, left, right):
    """Area of a disk in the rectangle [left,right] x [-half_height,half_height]."""
    if radius <= 0 or half_height <= 0 or left > right:
        raise ValueError("Проверьте сечение")
    h = min(radius, half_height)
    inner = sqrt(max(0, radius * radius - h * h))

    def integral(x):
        k = min(radius, abs(x))

        def f(t):
            return t * sqrt(max(0, radius * radius - t * t)) + radius * radius * asin(
                t / radius
            )

        area = 2 * h * min(k, inner)
        if k > inner:
            area += f(k) - f(inner)
        return area if x > 0 else -area

    return integral(right) - integral(left)


def slots(width_cm=s.SPAN_CM, extra_mm=0, free=0.65, centre=s.MODULE):
    """Both faces for one module. Extra travel is per half and symmetric.

    The centreline is tangent to the circle through the four module centres.
    The projected apertures are rectilinear in the local disk plane. The
    figures compare useful geometrical areas only, not air volume per second.
    """
    if not (width_cm > 0 and 0 < free <= 1 and extra_mm >= 0):
        raise ValueError("Проверьте размах, раскрытие и долю просвета")
    scale = width_cm / 200
    h = s.SLIT * scale + extra_mm / 1000
    arm = hypot(*centre[:2])
    n = tuple(x / arm for x in centre[:2])
    axis = (-n[1], n[0])
    pts = s.vertices()
    disk = pi * (s.DISK / 2) ** 2
    data = {
        "width_cm": width_cm,
        "half_travel_mm": extra_mm,
        "gap_mm": 2 * h * 1000,
        "clear_fraction": free,
        "disk_cm2": disk * 1e4,
    }
    left, right, dist = -1.0e10, 1.0e10, []
    for name, a, b in (("face", "H", "U"), ("flank", "E", "U")):
        p = pts[a][:2]
        edge = s.sub(pts[b][:2], p)
        along = s.dot(edge, n)
        t = (arm - s.dot(p, n)) / along
        if not (0 <= t <= 1):
            raise ValueError("Ось не пересекает обе щели")
        hit = tuple(u + t * v for u, v in zip(p, edge))
        d = abs(s.dot(hit, axis)) * scale
        dist.append(d)
        left = max(left, -t * along * scale)
        right = min(right, (1 - t) * along * scale)
        data[name + "_centre_fraction"] = t
        data[name + "_reach_mm"] = d * 1000
        data[name + "_free_cm2"] = 2 * h * s.norm(edge) * scale * free * 1e4
        data[name + "_projected_cm2"] = 2 * h * along * scale * free * 1e4
        data[name + "_relative"] = 2 * h * along * scale * free / disk
    data.update(
        straight_overlap=section_of_disk(s.DISK / 2, h, left, right) / disk,
        centreline_limit_deg=degrees(atan(h / max(dist))),
        required_30deg_mm=2000 * max(dist) * tan(pi / 6),
        edge_clearance_mm=min(-left, right) * 1000,
        body_height_cm=width_cm + extra_mm / 5,
    )
    return data


def exit_turn(width_cm=s.SPAN_CM, extra_mm=10, free=0.65, inset_mm=5, angle_deg=30):
    """2D strip model at each local exit, after lateral flow redistribution.

    A centred sheet deflected uniformly at a horizontal distance 'inset'
    from the opening needs a clear projected height H cos(a)-2 inset sin(a).
    This is a geometric screening test only. In particular it does not assert
    uniform flow, the turning efficiency, available thrust or a noise level.
    """
    if not (0 <= angle_deg < 90 and inset_mm >= 0):
        raise ValueError("Проверьте положение направляющих")
    port = slots(width_cm, extra_mm, free)
    gap = port["gap_mm"]
    a = radians(angle_deg)
    base = min(port["face_relative"], port["flank_relative"])
    clear = max(0, gap * cos(a) - 2 * inset_mm * sin(a))
    return {
        "width_cm": width_cm,
        "half_travel_mm": extra_mm,
        "clear_fraction": free,
        "angle_deg": angle_deg,
        "inset_mm": inset_mm,
        "gap_mm": gap,
        "clear_mm": clear,
        "relative": base * clear / gap,
        "equal_disk_gap_mm": (gap / base + 2 * inset_mm * sin(a)) / cos(a),
    }


def footprint(width_cm=s.SPAN_CM, orbit_m=1.2, ceiling_m=2.6, clearance_m=0.2):
    """Level flight with the eye aimed radially inwards, no pitch/roll."""
    if width_cm <= 0 or min(orbit_m, ceiling_m) <= 0 or clearance_m < 0:
        raise ValueError("Проверьте габариты комнаты")
    scale = width_cm / 200
    pts = list(s.vertices().values())
    depth = max(y for _, y, _ in pts) * scale
    if orbit_m <= depth:
        raise ValueError("Край корпуса достигает оси облёта")
    radius = max(hypot(orbit_m + y * scale, x * scale) for x, y, z in pts)
    return {
        "width_cm": width_cm,
        "orbit_m": orbit_m,
        "yaw_diameter_m": 2 * scale * max(hypot(x, y) for x, y, z in pts),
        "orbit_inner_m": orbit_m - depth,
        "orbit_diameter_m": 2 * radius,
        "room_side_m": 2 * (radius + clearance_m),
        "centre_min_m": clearance_m + scale,
        "centre_max_m": ceiling_m - clearance_m - scale,
    }


def projected_area(yaw_deg=0, plan=False, width_cm=s.SPAN_CM):
    """Union of all projected faces, including the nominal mesh grille.

    Between consecutive projected vertex heights all interval ends in a
    horizontal scan are affine. Split at edge crossings: each sub-interval
    then has a linear union width and the midpoint integral is exact.
    """
    a = radians(yaw_deg)

    def project(p):
        x, y, z = p
        return (x, y) if plan else (cos(a) * x + sin(a) * y, z)

    tris = [tuple(map(project, face)) for _, *face in s.triangles()]
    levels = sorted({q for tri in tris for _, q in tri})
    total = 0
    for low, high in zip(levels, levels[1:]):
        if high - low < 1.0e-12:
            continue
        mid = (low + high) / 2
        lines = set()
        pairs = set()
        for tri in tris:
            span = []
            for (x, z), (u, v) in zip(tri, tri[1:] + tri[:1]):
                if min(z, v) < mid < max(z, v):
                    m = (u - x) / (v - z)
                    span.append((m, x - m * z))
            if len(span) == 2:
                pairs.add(tuple(sorted(span)))
                lines.update(span)
        cuts = {low, high}
        lines = list(lines)
        for i, (m, b) in enumerate(lines):
            for d, c in lines[:i]:
                if abs(m - d) > 1.0e-12:
                    q = (c - b) / (m - d)
                    if low + 1.0e-12 < q < high - 1.0e-12:
                        cuts.add(q)
        cuts = sorted(cuts)
        for z, v in zip(cuts, cuts[1:]):
            if v - z < 1.0e-13:
                continue
            q = (z + v) / 2
            spans = sorted(sorted((m * q + b, d * q + c)) for ((m, b), (d, c)) in pairs)
            end = -1.0e10
            for x, u in spans:
                if u > end:
                    total += (u - max(x, end)) * (v - z)
                    end = u
    return total * (width_cm / 200) ** 2


def cruise(period, area, entrained, cd=0.8, orbit_m=1.2, width_cm=s.SPAN_CM):
    """Illustrative steady orbit. Entrained air and Cd are scenario inputs.

    The two columns are conditional components, omitting external added mass,
    turning moments and the transient from rest. They cannot verify a flight.
    """
    if not (
        period > 0 and area > 0 and 0 <= entrained <= 1 and orbit_m > 0 and cd >= 0
    ):
        raise ValueError("Проверьте условия движения")
    speed = 2 * pi * orbit_m / period
    gas = s.balance(width_cm)["filled_l"] * 1.0e-3
    void = s.ENCLOSED * (width_cm / 200) ** 3 - gas
    mass = s.RHO * (gas + entrained * void)
    drag = 0.5 * s.RHO * cd * area * speed**2
    inward = mass * speed**2 / orbit_m
    return {
        "width_cm": width_cm,
        "period_s": period,
        "speed_ms": speed,
        "area_m2": area,
        "cd": cd,
        "entrained": entrained,
        "mass_kg": mass,
        "drag_mn": drag * 1000,
        "inward_mn": inward * 1000,
        "combined_mn": hypot(drag, inward) * 1000,
    }


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    write_data(
        folder,
        "aperture",
        [
            slots(w, dx, free)
            for w, dx, free in product(
                (120, 130, 135, 140, 150), (0, 7.6, 10, 15), (0.5, 0.65, 0.8)
            )
        ],
    )
    write_data(
        folder,
        "exit",
        [
            exit_turn(s.SPAN_CM, dx, free, dist, angle)
            for dx, free, dist, angle in product(
                (0, 7.6, 10, 15), (0.5, 0.65, 0.8), (0, 5, 10, 20), (0, 15, 30)
            )
        ],
    )
    write_data(
        folder,
        "room",
        [footprint(w) for w in (110, 120, 125, 130, 135, 140, 150, 155, 160)],
    )
    areas = [{"yaw_deg": k, "area_m2": projected_area(k)} for k in range(0, 91, 5)]
    areas.append({"yaw_deg": "vertical", "area_m2": projected_area(plan=True)})
    write_data(folder, "projections", areas)
    write_data(
        folder,
        "steady",
        [
            cruise(t, areas[-2]["area_m2"], f, cd)
            for t, f, cd in product((8, 12, 16, 24), (0, 0.5, 1), (0.5, 0.8, 1.1))
        ],
    )


if __name__ == "__main__":
    p = ArgumentParser(description="Сечение, габариты и движение декоративного корпуса")
    p.add_argument("--out", type=Path, default=Path("output/shell"))
    export(p.parse_args().out)
    print(slots())
    print(footprint())
