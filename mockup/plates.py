"""Central cell, eyes, dark port bridges and calibration targets."""

from itertools import pairwise
from math import atan2, cos, pi, sin

import numpy as np

from prototype import paper as P

from . import cell
from . import folds as f
from . import pattern as p
from .ink import BLACK, CUT, ICE, MILD, TAG, THIN, VOID, line, lower, style, titles
from .tracking import fiducial_array


def flap_pts(a, b, h=3.0, edge=1.0, sgn=1.0, k=0.85):
    u = f.unit(b - a)
    w = sgn * np.array([-u[1], u[0]])
    return np.array(
        [
            a,
            a + edge * u,
            a + (edge + h * k) * u + h * w,
            b - (edge + h * k) * u + h * w,
            b - edge * u,
            b,
        ]
    )


def flap(b, a, v, h=3.0, edge=1.0, sgn=1.0, k=0.85, style_id=1):
    u, m, n, o, q, y = flap_pts(a, v, h, edge, sgn, k)
    b.path([m, n, o, q], ICE, None)
    for x1, x2 in ((u, m), (q, y)):
        line(b, x1, x2)
    b.path([m, n, o, q], None, CUT, THIN, False)
    line(b, m, q, *style(style_id))
    return m, n, o, q


def gore(b, x, y, no):
    high = cell.ENDS * [1, -1] + [x, y]
    low = cell.ENDS + [x, y]
    b.path(np.vstack((high, low[::-1])), "#F3F7F9", None)
    for a, v in pairwise(high):
        flap(b, a, v, 3.2, 1, -1.0)
    for a, v in pairwise(low):
        line(b, a, v)
    for j in range(len(high)):
        line(b, high[j], low[j], *style(0 if j in (0, len(high) - 1) else 1))
    b.label(x + 73.5, y + 1.6, f"{no:02d}", 12.7, "K", MILD, "c")
    b.arrow(x + 107, y, x + 114, y, MILD, 0.25, 1.8)
    b.label(x + 12, y + 1.05, "З", 8.5, "K", MILD)
    b.label(x + 166, y + 1.05, "П", 8.5, "K", MILD)


def gore_sheet(b, page):
    titles(
        b,
        "Вставка   ·   " + str(page + 1),
        "ЯЧЕЙКА   /   ПОЛОСЫ   " + str(4 * page + 1) + "–" + str(4 * page + 4),
        "Только воздух при комнатном давлении",
    )
    for j in range(4):
        gore(b, 13, 40.5 + j * 46.0, page * 4 + j + 1)
    b.label(207, 34, "Внутренняя ячейка", 14.5, "B", P.INK, limit=78)
    b.text(
        207,
        45,
        75,
        "Сделайте поперечные сгибы. Приближайте концы полосы друг к другу, печатью наружу.",
        10.0,
        5.2,
        bottom=70,
    )
    b.text(
        207,
        76,
        75,
        "Соедините 12 полос боковыми клапанами изнутри по порядку от 01 до 12. Замкните 12 на 01. Все стрелки смотрят к переднему глазу.",
        10.0,
        5.2,
        bottom=108,
    )
    for j, (k, txt) in enumerate([("П", "передний торец"), ("З", "задний торец")]):
        b.label(207, 120 + j * 7.8, k, 10.5, "K", TAG)
        b.label(216, 120 + j * 7.8, txt, 10.1, "M", P.INK)
    b.line(207, 138, 284, 138, P.LINE, 0.2)
    b.text(
        207,
        148,
        75,
        "Закройте оба торца крышками с листа 13. Воздух остаётся внутри. Не надувайте.",
        9.5,
        4.9,
        bottom=171,
    )
    b.rule(209, 184, 70)
    b.label(207, 199.9, "100%   ·   A4", 8.2, "K", P.MUTED)


def iris_vertices():
    # Project the four unaltered quarter lenses onto the same plane.
    points = {
        tuple(f.PT[v][[0, 2]] * [sx, sz])
        for v in "mndt"
        for sx in (1, -1)
        for sz in (1, -1)
    }
    return np.array(sorted(points, key=lambda q: atan2(q[1], q[0])))


def ring(b, origin, r0, r1, steps):
    for i in range(steps):
        t = i * 2 * pi / steps
        v = np.array([cos(t), sin(t)])
        line(b, origin + v * r0, origin + v * r1, "#84A0B4", 0.23 if i % 4 else 0.61)


def lens(b, x, y):
    # Flat, cut to the boundary of the four original glass patches.
    o = np.array([x, y])
    rim = iris_vertices() + o
    b.path(rim, VOID, None)
    for a, z in zip(rim, np.roll(rim, -1, axis=0)):
        if np.linalg.norm(z - a) < 10:
            line(b, a, z)
        else:
            flap(b, a, z, 2.7, 2.5, -1)
    for r, col in (
        (36.4, "#607687"),
        (35.9, "#273B4E"),
        (33.3, "#596F87"),
        (32.9, "#172337"),
        (32.3, "#9BE2EE"),
        (31.5, "#293B4B"),
        (30.4, "#142536"),
        (28.1, "#0E1926"),
        (25.5, "#152536"),
        (25.25, "#0A1724"),
    ):
        b.disk(*o, r, col, None)
    ring(b, o, 33.8, 35.35, 72)
    for i in range(8):
        t = (i + 0.5) * 2 * pi / 8
        u = np.array([cos(t), sin(t)])
        pt = o + 34.63 * u
        b.disk(*pt, 1.2, "#293B4B", None)
        b.disk(*pt, 0.81, "#152637", "#869EAA", 0.16)
    for sgn in (-1, 1):
        for d, c in ((1.10, "#184355"), (0.998, "#6DDDE9"), (0.929, "#DDFBFD")):
            b.path(
                o
                + d
                * np.array(
                    [
                        [1, -18.5],
                        [13.2, -2.1],
                        [13.2, 2.1],
                        [1, 18.5],
                        [1, 9.3],
                        [7.95, 0],
                        [1, -9.3],
                    ]
                )
                * [sgn, 1],
                c,
                None,
            )
    for r, c in (
        (6.6, "#407185"),
        (6.1, "#142F41"),
        (5.2, "#BEF7FF"),
        (4.4, "#F1FEFE"),
    ):
        b.disk(*o, r, c, None)
    b.disk(x - 2, y - 2, 1.8, P.WHITE, None)


def cap(b, x, y, name):
    a = cell.RADII[0]
    v = np.arange(12) * pi / 6
    pts = a * np.stack([np.cos(v), np.sin(v)], axis=1) + [x, y]
    b.path(pts, "#F3F7F9", None)
    for start, end in zip(pts, np.roll(pts, -1, axis=0)):
        flap(b, start, end, 3, 0.6, -1, 0.59)
    u = cell.HEX * np.stack([np.cos(v[::2]), np.sin(v[::2])], axis=1) + [x, y]
    for v0, v1 in zip(u, np.roll(u, -1, axis=0)):
        line(b, v0, v1, MILD, 0.18, [1.05, 0.75])
    b.label(x, y - 2, name, 11, "K", MILD, "c")
    b.cross(x, y + 3, 1.5)


def spacer(b, x, y):
    a = cell.HEX
    for i in range(6):
        w = x + a * i
        v = np.array([w, y])
        z = v + [a, 0]
        if i:
            line(b, v, v + [0, cell.TUBE], *style(1))
        else:
            line(b, v, v + [0, cell.TUBE])
        flap(b, v, z, 2.9, 0.85, -1, 0.7, 2)
        flap(b, v + [0, cell.TUBE], z + [0, cell.TUBE], 2.9, 0.85, 1, 0.7, 2)
    v = np.array([x + 6 * a, y])
    flap(b, v, v + [0, cell.TUBE], 3.0, 0.75, -1.0, 0.6)
    b.label(x + a * 2.5, y + 9.1, "C", 11, "K", P.MUTED, "c")
    b.label(x + a * 3.5, y + 9.1, "C", 11, "K", P.MUTED, "c")


def optics(b):
    titles(
        b,
        "Глаза и крышки",
        "СЕРДЦЕВИНА   /   ГЛАЗА И КРЫШКИ",
        "Проверьте посадку втулок до нанесения клея",
    )
    lower(b)
    for x, side in ((55, "П"), (148, "З")):
        lens(b, x, 63)
        b.label(x, 110.5, side + "   /   ГЛАЗ", 8.6, "K", P.MUTED, "c")
        cap(b, 48 if side == "П" else 130, 150, side)
    for y in (119, 151):
        spacer(b, 179.6, y)
    b.label(199, 31, "Две втулки C", 15, "B", P.INK)
    b.text(
        199,
        43,
        84,
        "Замкните каждую полосу в шестигранник. Сверьте высоту по месту. Номинальный зазор 15,79 мм, выкройка втулки 15,47 мм с поправкой на бумагу.",
        10,
        5.1,
        bottom=70,
    )
    b.text(
        199,
        73,
        84,
        "Клапаны по торцам отогните наружу. Приклейте втулку по пунктиру на крышку, затем по центру изнанки глаза. Клапаны по краю глаза загните назад.",
        10,
        5.1,
        bottom=106,
    )
    b.label(179.6, 179, "C   /   ВТУЛКИ МЕЖДУ ГЛАЗОМ И КРЫШКОЙ", 8.6, "K", P.MUTED)


def grille(b, x, y, w, permanent):
    # The two shallow tabs on a bridge keep the slanting openings unobstructed.
    # Dark strips conceal the interior optically but have no active parts.
    h = p.DEPTH
    if permanent:
        l = np.array([x, y])
        r = l + [w, 0.0]
        flap(b, l, r, p.STRIP_FLAP, 0.7, -1, 1.3)
        flap(b, l + [0, h], r + [0, h], p.STRIP_FLAP, 0.7, 1, 1.3)
        for q in (l, r):
            line(b, q, q + [0, h])
    b.rect(x, y, w, h, VOID, CUT if not permanent else None, 0.16)
    for j in range(8):
        b.line(
            x + 0.65,
            y + 1.23 + 1.5 * j,
            x + w - 0.65,
            y + 1.23 + 1.5 * j,
            "#637989" if j != 3 else "#8DDBEC",
            0.26 if j != 3 else 0.46,
        )


def bridges(b):
    titles(
        b,
        "Перемычки и съёмные накладки",
        "ЩЕЛИ   /   ЧЕТЫРЕ УГЛА ПО ДВЕ СТОРОНЫ",
        "Установите 8 перемычек. Съёмные полосы нужны для закрытого режима.",
    )
    lower(b, False)
    w0, w1 = [f.LENGTH[k] for k in ("HU", "EU")]
    w = p.COVER["HU"][1] - p.COVER["HU"][0]
    for j, (x, kind, sz) in enumerate(
        (
            (13, "М   /   ПЕРЕМЫЧКИ", w),
            (86, "F   /   У ГЛАЗА", w0),
            (181, "S   /   СБОКУ", w1),
        )
    ):
        b.label(x, 28, kind, 9.3, "K", P.MUTED)
        b.label(x, 38.3, f"{P.dec(sz, 2)} × {P.dec(p.DEPTH, 2)} мм", 12.5, "B", P.INK)
        for i in range(8 if j == 0 else 4):
            grille(b, x, 46 + i * (18.65 if j == 0 else 17), sz, j == 0)
            b.label(
                x - 1.6,
                53 + i * (18.65 if j == 0 else 17),
                str(i + 1),
                7.4,
                "C",
                P.MUTED,
                "r",
            )
    b.line(86, 118, 282, 118, P.LINE, 0.2)
    b.label(86, 128.8, "От разметки до перемычки", 13.6, "B", P.INK)
    b.text(
        86,
        138,
        88,
        "Восемь перемычек М одинаковы. Их боковые края ставьте между бирюзовыми рисками. Узкие клапаны подклейте к изнанке сектора.",
        9.6,
        4.8,
        bottom=162,
    )
    b.text(
        86,
        170,
        88,
        "В открытом режиме воздух проходит по обе стороны каждой М. Зазор между верхом и низом корпуса равен 12,96 мм.",
        9.6,
        4.8,
        bottom=186,
    )
    b.text(
        181,
        138,
        102,
        "Вдоль короткой кромки F отмеряйте 1,99 мм от глаза. На длинной S оставьте 29,58 мм от стыка переднего и заднего секторов до начала М.",
        9.6,
        4.8,
        bottom=161,
    )
    b.text(
        181,
        168,
        102,
        "Чтобы закрыть щели, положите накладки F и S поверх перемычек. Закрепите съёмной лентой по периметру без выступающих концов.",
        9.6,
        4.8,
        bottom=188,
    )


def fiducial(b, x, y, code, side=36.0):
    """The measured side excludes one white quiet cell on each side."""
    w = side / 6.0
    b.rect(x - 4 * w, y - 4 * w, 8 * w, 8 * w, P.WHITE, MILD, 0.13)
    for j, row in enumerate(fiducial_array(code)):
        for i, z in enumerate(row):
            if z == 0:
                b.rect(
                    x + (i - 3) * w, y + (j - 3) * w, w + 0.006, w + 0.006, BLACK, None
                )


def rig(b):
    titles(
        b,
        "Параллельный подвес и метки",
        "ПОДВЕС   /   РАЗМЕТКА ОПОРЫ",
        "Шаблон для переноса точек. Лист нагрузку не держит.",
    )
    lower(b, False)
    h, w, _ = p.ANCHOR
    x, y = 105, 67
    b.label(14, 29, "Вид сверху", 14, "B", P.INK)
    b.label(196, 29, "Ось X вдоль длинной стороны кадра", 9.1, "M", P.MUTED, "r")
    b.rect(x - w - 10, y - h - 8, 2 * w + 20, 2 * h + 16, "#F7F9FA", P.LINE, 0.17)
    for sigx in (-1, 1):
        for sigy in (-1, 1):
            # Rotate ninety degrees clockwise. +X (right) goes down, −Y (front) goes right.
            X = x - sigy * w
            Y = y + sigx * h
            b.disk(X, Y, 2.4, P.WHITE, TAG, 0.2)
            b.disk(X, Y, 0.46, TAG, None)
            b.cross(X, Y, 3.8)
            text = {(-1, -1): "A1", (1, 1): "A2", (1, -1): "B1", (-1, 1): "B2"}[
                sigx, sigy
            ]
            b.label(
                X + sigy * 6, Y + 1.25, text, 9.2, "K", P.INK, "l" if sigy > 0 else "r"
            )
    b.hdim(x - w, x + w, y - h, y - h - 10.4, P.dec(2 * w, 2) + " мм")
    b.vdim(y - h, y + h, x + w, x + w + 13.8, P.dec(2 * h, 2) + " мм")
    b.arrow(x, y, x + 16, y, TAG, 0.34)
    b.arrow(x, y, x, y + 14, TAG, 0.34)
    b.label(x + 19, y + 1, "к переднему глазу", 8.6, "M", TAG)
    b.label(x - 2, y + 14, "+X", 8.6, "K", TAG, "r")
    b.label(13, 103, "Три метки для видеозаписи", 13.4, "B", P.INK)
    for i, (cx, code, name) in enumerate(
        ((42, 7, "На макет"), (105, 12, "Фон слева"), (168, 19, "Фон справа"))
    ):
        fiducial(b, cx, 140, code)
        b.label(cx, 173.6, f"ID {code}   ·   " + name, 9.2, "B", P.INK, "c")
    b.label(
        105,
        184,
        "Чёрный квадрат 36 × 36 мм. Сохраните белое поле 6 мм по краям.",
        9.3,
        "M",
        P.MUTED,
        "c",
    )
    b.line(207, 26, 207, 184, P.LINE, 0.2)
    b.label(215, 34, "Подготовка", 13.7, "B", P.INK)
    note = [
        "Перенесите четыре центра на жёсткую закреплённую опору. Под ней оставьте свободное место над мягкой поверхностью.",
        "Измерьте четыре одинаковые рабочие длины нитей под нагрузкой от верхних точек до вершин макета.",
        "Метка 7 временно закрывает передний глаз. Её верх совпадает с верхом аппарата. Метки 12 и 19 разместите в кадре по краям на неподвижном фоне.",
        "Перед съёмкой взвесьте макет вместе с меткой, лентой и всеми установленными накладками.",
    ]
    for j, para in enumerate(note):
        b.text(
            215,
            [45, 81, 114, 156][j],
            70,
            para,
            9.45,
            4.85,
            bottom=[77, 112, 151, 183][j],
        )
