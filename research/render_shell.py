"""Static Blender 5 study of a real indoor AIR-A enclosure, no rig or animation.
From project root, blender -b --factory-startup -t 6 --python-exit-code 1 \
  --python research/render_shell.py -- --output output/shell --render hero front side open
"""

import sys
from argparse import ArgumentParser
from math import cos, pi, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import shell as sh

parser = ArgumentParser()
parser.add_argument("--output", type=Path, default=Path("output/shell"))
parser.add_argument("--render", nargs="*", default=["hero", "front", "side", "open"])
parser.add_argument("--resolution", type=int, default=1500)
parser.add_argument("--samples", type=int, default=36)
parser.add_argument("--width", type=float, default=sh.SPAN_CM / 100)
parser.add_argument("--model", action="store_true")
parser.add_argument("--alpha", action="store_true")
parser.add_argument(
    "--travel-mm",
    type=float,
    default=0,
    help="Separate upper and lower decorative halves by this much each",
)
args = parser.parse_args(
    sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
)
args.output = args.output.resolve()
args.output.mkdir(parents=True, exist_ok=True)
R = args.width / 2
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.name = "AIR-A   /   Оболочка 03"
sc.unit_settings.system = "METRIC"
sc.render.engine = "CYCLES"
sc.cycles.samples = args.samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.cycles.diffuse_bounces = 3
sc.cycles.use_adaptive_sampling = True
sc.cycles.adaptive_threshold = 0.012
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA" if args.alpha else "RGB"
sc.render.film_transparent = args.alpha
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -0.3
sc.world = bpy.data.worlds.new("Тёмная студия")
sc.world.use_nodes = True
sky = sc.world.node_tree.nodes["Background"]
sky.inputs[0].default_value = (0.20, 0.263, 0.38, 1)
sky.inputs[1].default_value = 0.5


def layer(name, group=None):
    c = bpy.data.collections.new(name)
    (group or sc.collection).children.link(c)
    return c


outer = layer("01    Грани корпуса")
optic = layer("02    Глаз и задняя крышка")
cells = layer("03    Внутренняя ячейка")
fans = layer("04    Резерв под каналы")
studio = layer("05    Студия")
segments = {}
for (sx, sy, sz), _ in sh.octants():
    name = "  ·  ".join(
        (
            "Перед" if sy < 0 else "Тыл",
            "верх" if sz > 0 else "низ",
            "право" if sx > 0 else "лево",
        )
    )
    segments[sx, sy, sz] = layer(name, outer)


def mat(name, rgb, rough=0.42, metal=0, glow=None, coat=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.16
    if glow:
        b.inputs["Emission Color"].default_value = (*glow[0], 1)
        b.inputs["Emission Strength"].default_value = glow[1]
    return m


white = mat("Фарфор", (0.798, 0.827, 0.847), 0.35, 0.095, coat=0.18)
cold = mat("Грань   /   лёд", (0.71, 0.77, 0.825), 0.37, 0.1, coat=0.1)
ivory = mat("Торец", (0.455, 0.508, 0.608), 0.44, 0.17)
orange = mat(
    "Янтарь", (0.98, 0.214, 0.008), 0.32, 0.17, ((0.90, 0.113, 0.002), 0.055), coat=0.34
)
hot = mat("Медь", (0.745, 0.118, 0.008), 0.32, 0.42)
carbon = mat("Графит", (0.062, 0.082, 0.123), 0.415, 0.48)
dark = mat("Антрацит", (0.019, 0.029, 0.048), 0.381, 0.55)
darker = mat("Шов", (0.0055, 0.0095, 0.0165), 0.414, 0.255)
nickel = mat("Никель", (0.337, 0.415, 0.509), 0.262, 0.822)
bright = mat("Алюминий", (0.611, 0.682, 0.792), 0.211, 0.914)
black = mat("Оптический блок", (0.003, 0.009, 0.019), 0.224, 0.278, coat=0.42)
glass = mat("Линза", (0.004, 0.013, 0.028), 0.197, 0.258, coat=0.4)
halo = mat("Подсветка", (0.005, 0.231, 0.371), 0.251, 0.284, ((0.011, 0.556, 1), 2.77))
skyblue = mat("Индикатор", (0.024, 0.435, 0.693), 0.244, 0.352)
ice = mat("Диафрагма", (0.104, 0.68, 0.90), 0.221, 0.138, ((0.012, 0.73, 1), 2.65))
core = mat("Световод", (0.82, 1, 1), 0.20, 0.12, ((0.40, 0.951, 1), 6.2))
gas = mat("Камера   /   обозначение", (0.025, 0.438, 0.571), 0.325, 0.34, coat=0.24)
gas_seam = mat("Кромка шва", (0.10, 0.68, 0.78), 0.348, 0.28)
mark = mat("Объём канала", (0.99, 0.277, 0.025), 0.334, 0.322, coat=0.1)


def obj(name, data, group):
    a = bpy.data.objects.new(name, data)
    group.objects.link(a)
    return a


def finish(a, bevel=0, thick=0, smooth=False):
    if smooth:
        for poly in a.data.polygons:
            poly.use_smooth = True
    if thick:
        q = a.modifiers.new("Толщина для показа", "SOLIDIFY")
        q.thickness = R * thick
        q.offset = -1
    if bevel:
        q = a.modifiers.new("Фаска", "BEVEL")
        q.width = R * bevel
        q.segments = 4
        q.harden_normals = True
        q.angle_limit = 0.25
        if not smooth:
            w = a.modifiers.new("Плоскости", "WEIGHTED_NORMAL")
            w.keep_sharp = True
    return a


def geo(name, vertices, faces, material, group, **kw):
    d = bpy.data.meshes.new(name)
    d.from_pydata([Vector(p) * R for p in vertices], [], faces)
    d.update()
    a = obj(name, d, group)
    mats = material if isinstance(material, list) else [material]
    for m in dict.fromkeys(mats):
        d.materials.append(m)
    if len(mats) > 1:
        for p, m in zip(d.polygons, mats):
            p.material_index = d.materials.find(m.name)
    return finish(a, **kw)


def strip(name, a, b, up, width, depth, material, group, bevel=0):
    u = Vector(b) - Vector(a)
    v = Vector(up).cross(u).normalized()
    n = u.cross(v).normalized()
    v *= width / 2
    n *= depth / 2
    pts = [
        Vector(p) + v * dv + n * dn
        for p in (a, b)
        for dv, dn in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    return geo(
        name,
        pts,
        [
            (3, 2, 1, 0),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ],
        material,
        group,
        bevel=bevel,
    )


def trim(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def body(signs, points):
    sx, sy, sz = signs
    g = segments[signs]
    v = {k: Vector(a) for k, a in points.items()}

    def patch(name, mapping, shrink=0, thick=0, bevel=0, move=(0, 0, 0)):
        keys, rows, mats = [], [], []
        for surf, seq in sh.FACES:
            if surf not in mapping:
                continue
            row = []
            for typ in seq:
                if typ not in keys:
                    keys.append(typ)
                row.append(keys.index(typ))
            a, b, c = (v[x] for x in seq[:3])
            norm = (b - a).cross(c - a)
            inside = (
                norm.y * sy < 0
                if surf in ("socket", "return", "bezel")
                else a.dot(norm) < 0
            )
            pieces = (
                [[row[0], row[j], row[j + 1]] for j in range(1, len(row) - 1)]
                if surf in ("top", "wing", "back", "bezel")
                else [row]
            )
            for piece in pieces:
                rows.append(piece[::-1] if inside else piece)
                mats.append(mapping[surf])
        mid = sum([v[k] for k in keys], Vector()) / len(keys)
        return geo(
            name,
            [v[k].lerp(mid, shrink) + Vector(move) for k in keys],
            rows,
            mats,
            g,
            thick=thick,
            bevel=bevel,
        )

    # Continuous light-blocking liner below the individual decorative facets.
    patch(
        "Внутренний кант",
        dict.fromkeys(("top", "back", "wing", "side", "crown", "return"), carbon),
        thick=0.008,
        move=(-sx * 0.0015, -sy * 0.003, -sz * 0.0015),
    )
    patch(
        "Панель",
        {"top": white, "wing": white, "back": cold, "side": cold, "return": ivory},
        shrink=0.005,
        thick=0.019,
        bevel=0.0078,
    )
    patch("Наконечник", {"crown": orange}, shrink=0.017, thick=0.016, bevel=0.0051)
    patch(
        "Гнездо",
        {"socket": dark, "glass": dark, "bezel": carbon},
        thick=0.006,
        bevel=0.0012,
    )
    patch(
        "Жалюзи",
        {"front_slot": darker, "side_slot": darker},
        thick=0.006,
        move=(-sx * 0.008, -sy * 0.012, 0),
    )

    def normal(s):
        a, b, c = (v[x] for x in s)
        n = (b - a).cross(c - a).normalized()
        return n if n.dot(a) > 0 else -n

    nt, nw = normal("PSI"), normal("ISD")
    ni = (nt + nw).normalized()

    def tape(label, a, b, n, w, d, m, lo, hi, h=0.0, bevel=0.00055):
        strip(
            label, trim(a, b, lo) + n * h, trim(a, b, hi) + n * h, n, w, d, m, g, bevel
        )

    tape("Фальц", v["I"], v["S"], ni, 0.005, 0.0033, ivory, 0.01, 0.992, 0.00040)
    tape("Паз", v["I"], v["S"], ni, 0.021, 0.0052, carbon, 0.325, 0.637, 0.0018, 0.0018)
    tape("Фиксатор", v["I"], v["S"], ni, 0.011, 0.0037, darker, 0.345, 0.616, 0.0046)
    nt = normal("PAT")
    a, b = v["T"], v["A"]
    centre = v["P"].lerp(v["S"], 0.31)
    cut = (b - a).normalized()
    slope = nt.cross(cut).normalized()
    if slope.dot(centre - b) < 0:
        slope = -slope
    tape(
        "Край",
        a + slope * 0.014,
        b + slope * 0.014,
        nt,
        0.008,
        0.0022,
        ivory,
        0.075,
        0.945,
        0.0011,
    )
    tape(
        "Метка",
        a + slope * 0.035,
        b + slope * 0.035,
        nt,
        0.01,
        0.0025,
        nickel,
        0.29,
        0.69,
        0.0011,
    )
    if sx < 0 and sy < 0 and sz > 0:
        p = trim(a, b, 0.72) + slope * 0.074 + nt * 0.002
        tri = (
            p + cut * 0.018 - slope * 0.017,
            p - cut * 0.021 - slope * 0.017,
            p + slope * 0.023,
        )
        geo("Ориентир", tri, [(0, 1, 2)], skyblue, g, thick=0.001)
    for start, end, nm, lab in (
        ("H", "U", normal("jHU"), "Торец"),
        ("U", "E", normal("uUE"), "Борт"),
    ):
        aa, bb = v[start], v[end]
        for ht, w, matx in (
            (0.036, 0.0068, nickel),
            (0.024, 0.005, carbon),
            (0.013, 0.0035, carbon),
            (0.003, 0.003, dark),
        ):
            move = Vector((0, 0, sz * (ht - sh.SLIT))) + Vector(
                (-sx * 0.008, -sy * 0.012, 0)
            )
            tape(lab, aa + move, bb + move, nm, w, 0.0028, matx, 0.004, 0.996, 0.0015)
        for t in (0.023, 0.968):
            p = trim(aa, bb, t) + Vector((-sx * 0.008, -sy * 0.012, 0)) + nm * 0.001
            strip(
                "Стойка", p, p - Vector((0, 0, sz * sh.SLIT)), nm, 0.009, 0.004, dark, g
            )
    # Two short printed strokes on the side facet, outside the air path.
    nc = normal("ESD")
    for t in (0.81, 0.834):
        p = trim(v["E"], v["D"], t).lerp(v["S"], 0.08) + nc * 0.001
        tape("Штрих", p, p.lerp(v["S"], 0.084), nc, 0.005, 0.002, ivory, 0, 1, 0)


for signs, points in sh.octants():
    body(signs, points)

if args.travel_mm:
    dz = args.travel_mm / 1000
    for (sx, sy, sz), group in segments.items():
        for part in group.objects:
            if part.name.startswith(("Жалюзи", "Торец", "Борт", "Стойка")):
                part.scale.z *= 1 + dz / (sh.SLIT * R)
            elif not part.name.startswith("Гнездо"):
                part.location.z += sz * dz


def lathe(name, origin, axis, profile, material, group, steps=96, bevel=0):
    """Section through axis with (radius, signed axial position) pairs."""
    axis = Vector(axis).normalized()
    u = axis.orthogonal().normalized()
    v = axis.cross(u)
    rings, pts, fs = [], [], []
    for rad, z in profile:
        if rad == 0:
            rings.append([len(pts)] * steps)
            pts.append(Vector(origin) + axis * z)
        else:
            rings.append(list(range(len(pts), len(pts) + steps)))
            for j in range(steps):
                phi = 2 * pi * j / steps
                pts.append(
                    Vector(origin) + axis * z + rad * (cos(phi) * u + sin(phi) * v)
                )
    for row, nxt in zip(rings, rings[1:]):
        for i in range(steps):
            k = (i + 1) % steps
            face = list(dict.fromkeys((row[i], row[k], nxt[k], nxt[i])))
            if len(face) > 2:
                fs.append(face)
    item = geo(name, pts, fs, material, group, smooth=True, bevel=bevel)
    for p in item.data.polygons:
        if abs(p.normal.dot(axis)) > 0.99999:
            p.use_smooth = False
    return item


def band(name, rin, rout, z1, z2, m, sy=-1, bevel=0.0011):
    b = min(bevel, (rout - rin) * 0.45, (z2 - z1) * 0.45)
    coords = [
        (rin, z1),
        (rout - b, z1),
        (rout, z1 + b),
        (rout, z2 - b),
        (rout - b, z2),
        (rin + b, z2),
        (rin, z2 - b),
        (rin, z1),
    ]
    return lathe(name, (0, 0, 0), (0, sy, 0), coords, m, optic, 144)


for sy in (-1, 1):
    band("Наружный обод", 0.202, 0.310, 0.501, 0.557, carbon, sy, 0.009)
    band("Кромка", 0.284, 0.303, 0.552, 0.563, nickel, sy, 0.003)
    band("Теневое кольцо", 0.217, 0.284, 0.550, 0.565, darker, sy, 0.003)
    band("Контур", 0.267, 0.278, 0.556, 0.568, bright, sy, 0.002)
    band("Диафрагма", 0.235, 0.268, 0.560, 0.570, carbon, sy, 0.003)
    band("Внутренний обод", 0.236, 0.244, 0.567, 0.571, nickel, sy, 0.001)
    for j in range(32):
        a = j * pi / 16
        u = Vector((cos(a), 0, sin(a)))
        anchor = Vector((0, sy * 0.5705, 0))
        strip(
            "Риска",
            anchor + 0.248 * u,
            anchor + (0.264 if j % 4 == 0 else 0.259) * u,
            (0, sy, 0),
            0.005 if j % 4 else 0.012,
            0.0009,
            bright if j % 4 == 0 else darker,
            optic,
        )
    for k in range(4):
        a = pi * (0.25 + 0.5 * k)
        n = Vector((cos(a), 0, sin(a)))
        p = Vector((0, sy * 0.5627, 0)) + 0.294 * n
        lathe(
            "Замок",
            p,
            (0, sy, 0),
            [(0, 0), (0.006, 0), (0.006, 0.0017), (0, 0.0017)],
            dark,
            optic,
            20,
        )
band("Затвор", 0, 0.238, 0.547, 0.574, carbon, 1, 0.005)
band("Заглушка", 0, 0.208, 0.570, 0.579, dark, 1, 0.008)
band("Задний диск", 0, 0.202, 0.568, 0.581, carbon, 1, 0.004)
strip(
    "Стыковка",
    (-0.145, 0.584, 0),
    (0.145, 0.584, 0),
    (0, 1, 0),
    0.036,
    0.009,
    darker,
    optic,
    0.003,
)
for x in (-0.05, 0, 0.05):
    strip(
        "Контакт",
        (x - 0.009, 0.589, 0),
        (x + 0.009, 0.589, 0),
        (0, 1, 0),
        0.012,
        0.003,
        orange,
        optic,
        0.001,
    )

band("Основа", 0, 0.238, 0.550, 0.575, black, -1, 0.008)
band("Световой кант", 0.226, 0.229, 0.574, 0.576, halo, -1, 0.00038)


def depth_at(r):
    return 0.569 + 0.037 * (1 - (r / 0.225) ** 2)


lathe(
    "Оптика",
    (0, 0, 0),
    (0, -1, 0),
    [(0.225 * i / 36, depth_at(0.225 * i / 36)) for i in range(36, -1, -1)],
    glass,
    optic,
    192,
)
for rr in (0.186, 0.191, 0.215):
    d = depth_at(rr)
    band(
        "Кольцо оптики",
        rr - 0.0011,
        rr + 0.0011,
        d - 0.0006,
        d + 0.0008,
        carbon,
        -1,
        0.00022,
    )


def pane(name, outline, material, at=0.610):
    geo(
        name,
        [(x, -at, z) for x, z in outline],
        [tuple(range(len(outline)))],
        material,
        optic,
        thick=0.0042,
        bevel=0.0012,
    )


for sx in (-1, 1):
    path = [
        (0.008, 0.150),
        (0.124, 0.032),
        (0.124, -0.031),
        (0.008, -0.15),
        (0.008, -0.072),
        (0.068, -0.002),
        (0.068, 0.002),
        (0.008, 0.072),
    ]
    pane(
        "Световая пластина",
        [(sx * x, z) for x, z in (path[::-1] if sx > 0 else path)],
        ice,
    )
band("Лимб", 0.050, 0.052, 0.603, 0.609, skyblue)
band("Зрачок", 0, 0.034, 0.604, 0.611, core)
for sx in (-1, 1):
    for sy in (-1, 1):
        p = sh.MODULE
        midpoint = Vector((p[0] * sx, p[1] * sy, 0))
        axis = Vector((-midpoint.y, midpoint.x, 0)).normalized()
        r, h = sh.DUCT / (2 * R), sh.LENGTH / (2 * R)
        lathe(
            "Габарит канала",
            midpoint,
            axis,
            [
                (0, -h),
                (r - 0.006, -h),
                (r, -h + 0.006),
                (r, h - 0.006),
                (r - 0.006, h),
                (0, h),
            ],
            mark,
            fans,
        )
        for k in (-1, 1):
            base = midpoint + axis * h * k
            lathe(
                "Решётка",
                base,
                axis * k,
                [(0, 0), (r * 0.88, 0), (r * 0.88, 0.001), (0, 0.001)],
                dark,
                fans,
                64,
            )
            for x in (0.46, 0.71):
                lathe(
                    "Решётка",
                    base,
                    axis * k,
                    [(r * x, 0.0011), (r * (x - 0.033), 0.0011)],
                    nickel,
                    fans,
                    64,
                )
            for j in range(6):
                d = Vector((0, 0, 1)) * cos(pi / 3 * j) + midpoint.normalized() * sin(
                    pi / 3 * j
                )
                p = base + axis * k * 0.0015
                strip("Решётка", p, p + d * r * 0.88, axis, 0.003, 0.0019, nickel, fans)
            lathe(
                "Центр",
                base,
                axis * k,
                [(r * 0.22, 0.002), (0, 0.002)],
                carbon,
                fans,
                40,
            )
for a in optic.objects:
    center_y = sum(p.co.y for p in a.data.vertices) / len(a.data.vertices)
    a.location.y += (1 if center_y > 0 else -1) * (sh.LENS - 0.551) * R
gx, gy, gz = sh.GAS
lathe(
    "Гелий   /   номинальный объём",
    (0, 0, 0),
    (0, 1, 0),
    [(gx * sin(pi * i / 96), -gy * cos(pi * i / 96)) for i in range(97)],
    gas,
    cells,
    160,
)
lathe(
    "Условный шов",
    (0, 0, 0),
    (0, 1, 0),
    [(gx + 0.0015, -0.004), (gx + 0.0015, 0.004)],
    gas_seam,
    cells,
    160,
)


def aim(o, point):
    o.rotation_euler = (
        (Vector(point) * R - o.location).to_track_quat("-Z", "Y").to_euler()
    )


def light(name, pos, color, power, size, height=None):
    d = bpy.data.lights.new(name, "AREA")
    d.energy = power * R**2
    d.color = color
    d.shape = "DISK" if not height else "RECTANGLE"
    d.size = size * R
    if height:
        d.size_y = height * R
    a = obj(name, d, studio)
    a.location = Vector(pos) * R
    aim(a, (0, 0, 0))
    return a


light("Ключ", (-3.3, -4.1, 4.7), (1, 0.922, 0.838), 635, 4.1, 2.2)
light("Заполнение", (3.9, -1.8, 1.9), (0.71, 0.85, 1), 227, 3.0, 1.77)
light("Контур", (1.3, 2.6, 3.1), (0.682, 0.862, 1), 693, 2.8, 1.15)
light("Отражение", (-2, 1, -1.2), (0.62, 0.757, 1), 88, 2.0, 0.4)
light("Тёплый кант", (3.5, 2.2, -1.2), (1, 0.73, 0.56), 187, 2.7, 0.54)
light("Снизу", (1.4, -3.6, -3.5), (0.731, 0.826, 1), 207, 4.0, 2.0)
light("Сбоку", (4.8, 0, 0.4), (1, 0.959, 0.912), 210, 2.8, 4.7)
light("Сверху", (0, -0.8, 4.3), (1, 0.946, 0.876), 170, 2.3, 1.6)
glint = light("Глаз", (-1.1, -3.3, 1.38), (0.72, 0.897, 1), 20, 1.34, 0.19)
glint.data.diffuse_factor = 0.0

camera = obj("Камера", bpy.data.cameras.new("Камера"), studio)
sc.camera = camera


def backdrop():
    m = mat("Фон", (0.022, 0.031, 0.047))
    t = m.node_tree

    def node(typ, x, y):
        a = t.nodes.new(typ)
        a.location = (x, y)
        return a

    coord = node("ShaderNodeTexCoord", -840, 100)
    diff = node("ShaderNodeVectorMath", -630, 100)
    diff.operation = "DISTANCE"
    diff.inputs[1].default_value = (0.475, 0.61, 0)
    t.links.new(coord.outputs["Window"], diff.inputs[0])
    ramp = node("ShaderNodeValToRGB", -390, 100)
    ramp.color_ramp.elements[0].color = (0.092, 0.136, 0.192, 1)
    ramp.color_ramp.elements[1].color = (0.008, 0.013, 0.024, 1)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.interpolation = "EASE"
    t.links.new(diff.outputs[1], ramp.inputs[0])
    light = node("ShaderNodeEmission", 0, 100)
    t.links.new(ramp.outputs[0], light.inputs[0])
    t.links.new(light.outputs[0], t.nodes["Material Output"].inputs[0])
    o = geo(
        "Студийный фон",
        [(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)],
        [(0, 1, 2, 3)],
        m,
        studio,
    )
    o.parent = camera
    o.location = (0, 0, -12 * R)
    o.visible_diffuse = o.visible_glossy = o.visible_shadow = False
    o.hide_render = args.alpha
    o.hide_set(True)
    return o


backdrop()


def view(k):
    yaw, pitch, size, ratio = {
        "hero": (29, 5.75, 3.24, 1.33),
        "angle": (22, 2.5, 2.72, 1.16),
        "front": (0, 0, 2.33, 1),
        "side": (90, 0, 2.33, 1),
        "top": (0, 90, 2.42, 1.12),
        "back": (180, 0, 2.33, 1),
        "open": (24, 23, 3.03, 1.33),
        "plan": (0, 90, 2.47, 1.1),
        "section": (0, 0, 2.33, 1),
    }[k]
    sc.render.resolution_x = args.resolution
    sc.render.resolution_y = round(args.resolution / ratio)
    sc.render.resolution_percentage = 100
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = size * R
    a, e = radians(yaw), radians(pitch)
    camera.location = Vector((sin(a) * cos(e), -cos(a) * cos(e), sin(e))) * R * 6
    aim(camera, (0, 0, 0))
    if k == "open":
        camera.location += camera.rotation_euler.to_quaternion() @ Vector(
            (0, -0.16 * R, 0)
        )
    cut = k in ("open", "plan", "section")
    for key, c in segments.items():
        _sx, sy, sz = key
        c.hide_render = c.hide_viewport = cut and (
            sz == 1 if k != "section" else sy < 0
        )
    for group in (fans, cells):
        group.hide_render = group.hide_viewport = False
    optic.hide_render = optic.hide_viewport = k == "section"
    sc.render.filepath = str(args.output / (k + ".png"))
    bpy.context.view_layer.update()


def save_mesh(key, filename):
    view(key)
    bpy.ops.object.select_all(action="DESELECT")
    for a in bpy.context.scene.objects:
        if a.type != "MESH" or not a.visible_get() or a in list(studio.objects):
            continue
        if key == "hero" and a.users_collection[0] in (cells, fans):
            continue
        a.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.output / filename),
        export_format="GLB",
        export_apply=True,
        export_animations=False,
        use_selection=True,
        export_cameras=False,
        export_lights=False,
    )


if args.model:
    view("hero")
    for screen in bpy.data.screens:
        for a in screen.areas:
            if a.type == "VIEW_3D":
                a.spaces.active.region_3d.view_rotation = (
                    camera.rotation_euler.to_quaternion()
                )
                a.spaces.active.region_3d.view_distance = 2.85 * R
                a.spaces.active.region_3d.view_perspective = "ORTHO"
                a.spaces.active.shading.color_type = "MATERIAL"
                a.spaces.active.overlay.show_overlays = False
    sc.render.filepath = "//hero.png"
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=str(args.output / "AIR-A.blend"), compress=True
    )
    save_mesh("hero", "AIR-A.glb")
    save_mesh("open", "AIR-A-open.glb")
for key in args.render:
    view(key)
    bpy.ops.render.render(write_still=True)
