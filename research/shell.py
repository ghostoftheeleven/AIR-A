"""AIR-A • оболочка из восьми секторов. Геометрия и масса, без управления.

Run with python3 -B -m research.shell. The same surfaces feed the Blender model.
Coordinates are in half-spans, X right, Y aft, Z up. The nominal watertight mesh
closes the ventilation openings with screens for sizing. It is not a gas cell.
"""

from argparse import ArgumentParser
from itertools import product
from math import atanh, cos, hypot, isfinite, pi, radians, sqrt
from pathlib import Path

from .flight_limits import Sphere
from .study import write_data

RIM = 0.565
WAIST = 0.632
OFFSET = 1.18
SLIT = 0.048  # half the height of the slot, in half-spans
LENS = 0.551 * OFFSET
GAS = (0.58, 0.58, 0.58)
DUCT = 0.14  # outer diameter [m]
LENGTH = 0.12
DISK = 0.127
MODULE = (0.710, 0.490, 0.0)
SPAN_CM = 135
RHO = Sphere().rho
G_PER_L = Sphere().lift_g / (1000 * Sphere().outer_volume)
BASE = 75.8
FITTINGS = 5.0
FILM = 27.6


def sub(a, b):
    return tuple(i - j for i, j in zip(a, b))


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


def norm(v):
    return sqrt(dot(v, v))


def cross(a, b):
    x, y, z = a
    i, j, k = b
    return y * k - z * j, z * i - x * k, x * j - y * i


def vertices(waist=WAIST, offset=OFFSET):
    # I-S is the oblique crease, offset sets the aperture relief.
    def depth(u, v):
        return 0.81 - 1.35 * u - (0.81 / RIM - 1.35) * v

    cap = depth(0.12, 1)
    pts = {
        "S": (RIM, 0, RIM),
        "N": (0, 0, waist),
        "E": (waist, 0, SLIT),
        "T": (0.12, cap, 1),
        "K": (0, cap, 1),
        "A": (0, depth(0, 0.866), 0.866),
        "P": (0, depth(0, 0.505), 0.505),
        "I": (0.255, depth(0.255, 0.255), 0.255),
        "H": (0.422, depth(SLIT, 0.422), SLIT),
        "U": (1, depth(SLIT, 1), SLIT),
        "D": (1, cap, 0.12),
        "p": (0, 0.445, 0.422),
        "i": (0.233, 0.445, 0.233),
        "h": (0.371, 0.445, SLIT),
        "o": (0, 0.551, 0),
        "k": (0.371, 0.445, 0),
        "m": (0.296, 0.551, 0),
        "n": (0.296, 0.551, SLIT),
        "d": (0.212, 0.551, 0.212),
        "t": (0, 0.551, 0.30),
        "u": (1, depth(SLIT, 1), 0),
        "e": (waist, 0, 0),
        "j": (0.422, depth(SLIT, 0.422), 0),
    }
    return {
        k: (x, y * offset if k in "Ihipokmndt" else y, z)
        for k, (x, y, z) in pts.items()
    }


# Around one octant. The lower-case points o, k, j, u and e are on the
# horizontal centreline. Mirrored signs tile the entire outer surface.
FACES = (
    ("crown", "ATK"),
    ("back", "KTSN"),
    ("top", "PATSI"),
    ("wing", "ISDUH"),
    ("side", "ESD"),
    ("side", "EDU"),
    ("return", "PIi"),
    ("return", "Pip"),
    ("return", "IHh"),
    ("return", "Ihi"),
    ("glass", "omndt"),
    ("bezel", "mkhn"),
    ("bezel", "nhid"),
    ("bezel", "dipt"),
    ("socket", "khHj"),
    ("front_slot", "jHUu"),
    ("side_slot", "uUE"),
    ("side_slot", "uEe"),
)


def octants(waist=WAIST, offset=OFFSET):
    for sx, sy, sz in product((-1, 1), repeat=3):
        pts = {
            k: (x * sx, y * sy, z * sz)
            for k, (x, y, z) in vertices(waist, offset).items()
        }
        yield (sx, sy, sz), pts


def triangles(waist=WAIST, offset=OFFSET):
    for signs, pts in octants(waist, offset):
        for surface, keys in FACES:
            a = pts[keys[0]]
            for b0, c0 in zip(keys[1:-1], keys[2:]):
                b, c = pts[b0], pts[c0]
                n = cross(sub(b, a), sub(c, a))
                # The beveled eye recess is not star-shaped from the origin.
                inside = (
                    n[1] * signs[1] < 0
                    if surface in ("socket", "return", "bezel")
                    else dot(a, n) < 0
                )
                if inside:
                    b, c = c, b
                yield surface, a, b, c


def mesh_geometry(waist=WAIST, offset=OFFSET):
    area, volume = {}, 0
    for surface, a, b, c in triangles(waist, offset):
        n = cross(sub(b, a), sub(c, a))
        area[surface] = area.get(surface, 0) + norm(n) / 2
        volume += dot(a, n) / 6
    return area, volume


def point_triangle_distance(p, a, b, c):
    # Minimise the distance on the plane, then over the three finite edges.
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    n = cross(ab, ac)
    u = dot(cross(ap, ac), n) / dot(n, n)
    v = dot(cross(ab, ap), n) / dot(n, n)
    if u >= 0 and v >= 0 and u + v <= 1:
        return abs(dot(ap, n)) / norm(n)

    def segment(i, j):
        d, q = sub(j, i), sub(p, i)
        t = min(1.0, max(0.0, dot(q, d) / dot(d, d)))
        return norm(sub(q, [t * x for x in d]))

    return min(segment(a, b), segment(b, c), segment(c, a))


def chamber(axes=GAS):
    """Single spherical gas cell, with optional oblate geometry for comparison."""
    a, b, c = axes
    if not (a == c and 0 < b <= a):
        raise ValueError("Ожидается сплюснутый эллипсоид вращения")
    e = sqrt(1 - (b / a) ** 2)
    area = 4 * pi * a * a if e == 0 else 2 * pi * (a * a + b * b * atanh(e) / e)
    return area, 4 * pi * a * b * c / 3


def clearances(axes=GAS, centre=MODULE, waist=WAIST, offset=OFFSET):
    """Lower bounds in radius units, before hardware. Includes seams and vents.

    Scaling the chamber into a unit ball and multiplying by its shortest axis
    underestimates Euclidean distance. A sphere around a gimballed cylinder
    safely contains all its orientations.
    """

    def scale(p):
        return tuple(v / r for v, r in zip(p, axes))

    origin = (0, 0, 0)
    skin = min(
        point_triangle_distance(origin, scale(a), scale(b), scale(c))
        for _, a, b, c in triangles(waist, offset)
    )
    port = min(
        point_triangle_distance(centre, a, b, c)
        for _, a, b, c in triangles(waist, offset)
    )
    return ((skin - 1) * min(axes), port, (norm(scale(centre)) - 1) * min(axes))


AREAS, ENCLOSED = mesh_geometry()
GAS_AREA, GAS_VOL = chamber()
GAPS = clearances()


def balance(
    width_cm=SPAN_CM,
    skin_g_m2=10.0,
    frame_g=20.0,
    fill=0.90,
    purity=0.95,
    gas_film=FILM,
    equipment=BASE,
    open_area=0.65,
    travel_mm=0,
):
    """Unit conversion and static load budget. No calculated acoustic output."""
    if not all(
        isfinite(x)
        for x in (
            width_cm,
            skin_g_m2,
            frame_g,
            fill,
            purity,
            gas_film,
            equipment,
            open_area,
            travel_mm,
        )
    ):
        raise ValueError("Все входные значения должны быть конечными")
    if (
        width_cm <= 0
        or min(skin_g_m2, frame_g, gas_film, equipment, travel_mm) < 0
        or not all(0 < x <= 1 for x in (fill, purity, open_area))
    ):
        raise ValueError("Проверьте размер, массы и доли")
    r = width_cm / 200
    gas_l = GAS_VOL * r**3 * 1000
    lift = gas_l * fill * purity * G_PER_L
    cell = GAS_AREA * r**2 * gas_film + FITTINGS
    # Width and dry mass of a screen long enough for the selected travel.
    # A retracting screen keeps its mass in the closed pose too.
    slit_factor = 1 + travel_mm / (1000 * SLIT * r)
    screens = AREAS["front_slot"] + AREAS["side_slot"]
    cover = (sum(AREAS.values()) + (slit_factor - 1) * screens) * r**2
    allowance = lift - cell - equipment
    front = AREAS["front_slot"] * r**2 / 4 * slit_factor
    side = AREAS["side_slot"] * r**2 / 4 * slit_factor
    boundary = hypot(DUCT, LENGTH) / 2
    span_y = max(p[1] for p in vertices().values())
    return {
        "width_cm": width_cm,
        "depth_cm": span_y * width_cm,
        "max_height_cm": width_cm + travel_mm / 5,
        "turn_cm": max(hypot(x, y) for x, y, z in vertices().values()) * width_cm,
        "cover_m2": cover,
        "cell_m2": GAS_AREA * r**2,
        "nominal_l": gas_l,
        "filled_l": gas_l * fill,
        "net_g": lift,
        "cell_g": cell,
        "equipment_g": equipment,
        "available_g": allowance,
        "skin_g_m2": skin_g_m2,
        "skin_g": cover * skin_g_m2,
        "frame_g": frame_g,
        "margin_g": allowance - cover * skin_g_m2 - frame_g,
        "chamber_skin_mm": 1000 * GAPS[0] * r,
        "module_skin_mm": 1000 * (GAPS[1] * r - boundary),
        "module_gas_mm": 1000 * (GAPS[2] * r - boundary),
        "slit_mm": 10 * width_cm * SLIT + 2 * travel_mm,
        "free_fraction": open_area,
        "front_free_cm2": front * open_area * 1e4,
        "side_free_cm2": side * open_area * 1e4,
        "ratio_disk": min(front, side) * open_area / (pi * (DISK / 2) ** 2),
    }


def minimum(**kwargs):
    """Positive root of a cubic mass balance, for this fixed set of ratios."""
    lo, hi = 0, 100
    while balance(hi, **kwargs)["margin_g"] < 0:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if balance(mid, **kwargs)["margin_g"] < 0:
            lo = mid
        else:
            hi = mid
    return hi


def edges(threshold_deg=10, width_cm=SPAN_CM, grams_per_m=0.36):
    """Illustrative length of ribs along visible creases, each edge counted once."""
    normals = {}
    for _, a, b, c in triangles():
        normal = cross(sub(b, a), sub(c, a))
        for u, v in ((a, b), (b, c), (c, a)):
            normals.setdefault(tuple(sorted((u, v))), []).append(normal)
    use = [
        norm(sub(*edge)) * width_cm / 200
        for edge, (n, m) in normals.items()
        if dot(n, m) < cos(radians(threshold_deg)) * norm(n) * norm(m)
    ]
    return {
        "width_cm": width_cm,
        "min_angle": threshold_deg,
        "edge_count": len(use),
        "length_m": sum(use),
        "longest_m": max(use, default=0),
        "grams_per_m": grams_per_m,
        "rib_g": sum(use) * grams_per_m,
    }


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    write_data(
        folder,
        "mass",
        [
            balance(w, travel_mm=x)
            for w, x in product(
                (
                    64,
                    94,
                    100,
                    110,
                    64 / GAS[0],
                    115,
                    120,
                    125,
                    130,
                    135,
                    140,
                    145,
                    150,
                    155,
                    160,
                    165,
                    170,
                    175,
                    180,
                    190,
                    200,
                ),
                (0, 10),
            )
        ],
    )
    write_data(
        folder,
        "sensitivity",
        [
            {
                "skin_g_m2": skin,
                "frame_g": frame,
                "only_mass_min_cm": minimum(skin_g_m2=skin, frame_g=frame),
            }
            for skin, frame in product(
                (0, 6.8, 7.8, 10, 15, 16.8, 20, 25), (0, 20, 40, 60)
            )
        ],
    )
    write_data(
        folder, "ribs", [edges(t) for t in (1, 5, 8, 10, 15, 20, 25, 30, 35, 45)]
    )


if __name__ == "__main__":
    p = ArgumentParser(description="Сравнить оболочки AIR-A")
    p.add_argument("--out", type=Path, default=Path("output/shell"))
    export(p.parse_args().out)
    print("Минимальный размах по массе, см", round(minimum(), 2))
    for k, v in balance().items():
        print(k, round(v, 3))
