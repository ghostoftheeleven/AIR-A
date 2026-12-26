"""Plan-view footprint and helium cost of four recessed tangential channels.

This is unpressurized geometry. Film curvature, seam loads and staying, a screen
to conceal the blade, inlet losses and interaction with the flow must be tested.
"""

from argparse import ArgumentParser
from math import asin, cos, hypot, pi, sqrt
from pathlib import Path

from .study import pilot, write_data


def groove(radius, relief, arm, n=4096):
    """Single cylindrical clearance, infinite length. Removed volume, removed area,
    added area. Integrate analytical disk slices and the exposed cylinder surface.
    """
    if n < 12 or min(radius, relief) <= 0 or arm < relief:
        raise ValueError("Проверьте размеры и шаг интегрирования")
    lo, hi = arm - relief, min(radius, arm + relief)
    if lo >= hi:
        return 0.0, 0.0, 0.0
    volume = removed = added = 0.0
    dx = (hi - lo) / n
    dphi = 2 * pi / n
    for i in range(n):
        x = lo + (i + 0.5) * dx
        r = sqrt(radius**2 - x * x)
        h = min(sqrt(max(0.0, relief**2 - (x - arm) ** 2)), r)
        arc = asin(min(1.0, h / r))
        removed += 4 * radius * arc * dx
        volume += 2 * dx * (h * sqrt(max(0.0, r * r - h * h)) + r * r * arc)
        phi = dphi * (i + 0.5)
        added += (
            2
            * relief
            * sqrt(max(0.0, radius**2 - arm**2 - relief**2 - 2 * arm * relief * cos(phi)))
            * dphi
        )
    return volume, removed, added


def arrangement(diameter_cm=64, target_m=None, form="groove", duct=0.14, length=0.12, gap=0.005):
    b, z = pilot(diameter_cm)
    radius = diameter_cm / 200
    relief = duct / 2 + gap
    if (
        min(radius, duct, length) <= 0
        or gap < 0
        or (target_m is not None and target_m < max(2 * radius, length))
    ):
        raise ValueError("Габарит не вмещает исходную ячейку или канал")
    arm = radius + relief if target_m is None else 0.5 * (sqrt(target_m**2 - length**2) - duct)
    if arm - relief < radius / sqrt(2) - 1e-10:
        raise ValueError("Зоны выемки пересекаются или не гарантирован зазор")
    depth = max(0.0, radius - arm + relief)
    if form == "flat":
        vol = pi * depth**2 * (radius - depth / 3)
        delta = -pi * depth**2
    elif form == "groove":
        vol, sub, extra = groove(radius, relief, arm)
        delta = extra - sub
    else:
        raise ValueError("Неизвестный вид выемки")
    gas = b.outer_volume - 4 * vol
    film = b.envelope_g + 4 * delta * b.film_g_m2
    equip = gas / b.outer_volume * b.lift_g * 0.855 - film
    return dict(
        base_cm=diameter_cm,
        form=form if depth > 1.0e-10 else "free",
        bound_cm=200 * max(radius, hypot(arm + duct / 2, length / 2)),
        width45_cm=200 * max(radius, (arm + duct / 2 + length / 2) / sqrt(2)),
        arm_cm=100 * arm,
        depth_cm=100 * depth,
        removed_l=4000 * vol,
        cell_l=gas * 1000,
        film_g=film,
        equipment_g=equip,
        margin_g=equip - 75.8,
    )


def compare():
    for diameter in (60, 64, 66, 68, 70):
        yield arrangement(diameter)
        for span in (0.80, 0.85, 0.90):
            for form in ("groove", "flat"):
                yield arrangement(diameter, span, form)


if __name__ == "__main__":
    p = ArgumentParser(description="Габарит и вырезы под воздушные каналы")
    p.add_argument("--out", type=Path, default=Path("output/dynamics"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_data(a.out, "layout", compare())
