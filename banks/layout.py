"""One source of truth for section, solid, stencil and optical tests.

Local X goes across the aperture, Y runs into the plenum, Z points up.
All lengths are nominal millimetres. P/M label the geometry of the bend.
The actual force sign is for the balance to determine.
"""

from dataclasses import dataclass, replace
from math import pi
from pathlib import Path

import numpy as np

from motion.strips import Bank, layout
from prototype import layout as b
from prototype.louver import Path as Profile

ROOT = Path("output/bench/banks")
PLATES = ("T3", "Q4", "S4", "Q4U", "S0", "Q5", "Q8")
GASKETS = tuple("G" + group + code for group in "458" for code in "PMN")
INSET = 0.4
MARK = 4.0
SIZE = b.Sector()
LABEL = {
    "T3": "Проба перегородки и двух изгибов",
    "S0": "Прямой канал по центру",
    "S4": "Прямой контроль с тремя перегородками",
    "Q4U": "Четыре одинаковых изгиба",
    "Q4": "Рабочая кассета с четырьмя полосами",
    "Q5": "Пять полос для неравномерного потока",
    "Q8": "Восемь равных полос",
}


def datum():
    """Upper-left clipping of a stencil as seen from the exterior (-Y)."""
    x, z = b.FRAME_W / 2, b.FRAME_H / 2
    return ((-x, -z), (x, -z), (x, z), (-x + MARK, z), (-x, z - MARK))


@dataclass(frozen=True)
class Screen:
    code: str
    profile: Profile
    bank: Bank
    axes: tuple[tuple[float, float], ...] = b.AXES

    @property
    def holes_mm2(self):
        return pi / 4 * b.HOLE**2 * len(self.axes)

    @property
    def free_mm2(self):
        return sum(self.bank.widths) * self.profile.count * self.profile.gap

    @property
    def solid_mm3(self):
        p = self.profile
        return (p.width * p.height - self.holes_mm2 - self.free_mm2) * p.length

    def slot(self, j, t, k):
        if self.bank.signs[j] > 0:
            return self.profile.opening(t, k)
        lo, hi = self.profile.opening(t, self.profile.count - 1 - k)
        return -hi, -lo

    @property
    def centre(self):
        return np.mean(self.bank.intervals, axis=1)


def screen(code):
    if code not in PLATES:
        raise ValueError("Unknown screen")
    profile = SIZE.profile()
    if code == "T3":
        # A cutout of the transition between adjacent opposite bends.
        # Make both lanes as wide as an outer lane in the five-lane variant.
        w = layout("Q5").widths[0]
        width = round(2 * w + SIZE.blade, 2)
        h = profile.height - (profile.count - 3) * profile.pitch
        sub = replace(profile, count=3, height=h, width=width + 4.8, sidewall=2.4)
        return Screen(code, sub, Bank((0.0,), (1, -1), SIZE.blade, width), ())
    if code in ("S0", "S4"):
        profile = replace(SIZE, rise=0.0).profile("straight")
    bank = layout({"S0": "Q", "S4": "Q4", "Q4U": "Q4"}.get(code, code))
    if code == "Q4U":
        bank = replace(bank, signs=(1,) * 4)
    return Screen(code, profile, bank)


def gasket(code):
    """Selector replacing a compressed G1 sheet, never stacked with it.

    Windows are centred on individual lanes, .4 mm narrower per edge.
    The active group always has half the net slot width in each P/M pair
    prior to this inset. Odd counts lose more area in the group with one
    extra window. Measure each direction independently.
    """
    if code not in GASKETS:
        raise ValueError("Unknown sheet")
    q = screen("Q" + code[1])
    sign = {"P": 1, "M": -1, "N": 0}[code[2]]
    return tuple(
        (lo + INSET, hi - INSET)
        for (lo, hi), s in zip(q.bank.intervals, q.bank.signs, strict=True)
        if not sign or s == sign
    )


def width_at(code, dx=0.0, dz=0.0):
    """Effective area seen at the seam by each group, mm².

    Rigid translation relative to the nominal channel, clipped at the rim.
    No elastic seal, tilt, compliance, warp or bypass is represented.
    """
    q = screen("Q" + code[1])
    areas = []
    for i, (a, d) in enumerate(q.bank.intervals):
        width = sum(
            max(0.0, min(d, hi + dx) - max(a, lo + dx)) for lo, hi in gasket(code)
        )
        height = 0.0
        for k in range(q.profile.count):
            lo, hi = q.slot(i, q.profile.length, k)
            height += max(
                0.0, min(hi, b.ACTIVE_H / 2 + dz) - max(lo, -b.ACTIVE_H / 2 + dz)
            )
        areas.append(width * height)
    return np.array(areas)


def sheet_table():
    for code in GASKETS:
        q = screen("Q" + code[1])
        pairs = gasket(code)
        areas = width_at(code)
        area = areas.sum()
        corners = [
            width_at(code, x, z) for x in [-0.8, 0.0, 0.8] for z in [-0.8, 0.0, 0.8]
        ]
        yield {
            "code": code,
            "windows": len(pairs),
            "edges_mm": " | ".join(f"{lo:.4f} … {hi:.4f}" for lo, hi in pairs),
            "open_slot_mm2": round(area, 3),
            "share_pct": round(100 * area / q.free_mm2, 3),
            "min_area_pm08_mm2": round(min(v.sum() for v in corners), 3),
            "max_wrong_pm08_mm2": round(max(v[areas == 0].sum() for v in corners), 3),
        }
