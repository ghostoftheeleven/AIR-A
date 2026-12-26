"""Floor plan and simultaneous 6-axis control for straight and curved moves.

Conservative horizontal footprint from a convex hull of all eight petals.
Use analytic extrema over each arc. Empty room, one static cylindrical
reference, no automatic path planning or operation of actual hardware.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import atan2, ceil, cos, hypot, isfinite, pi, radians, sin
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from prototype.series import write_table

from . import added
from .authority import Demand, facets, profile_max
from .body import Circle, Inertia, damping
from .wrench import MASS, Split

ROOT = Path("output/bench/motion/room")


@lru_cache(maxsize=1)
def outline():
    v = added.full(added.octant(travel=0.01)).reshape(-1, 3)
    p = v[ConvexHull(v[:, :2]).vertices, :2]
    return p, float(v[:, 2].max())


@lru_cache(maxsize=6)
def inertia(case):
    return Inertia.example(case)


@dataclass(frozen=True)
class Move:
    kind: str = "arc"
    radius: float = 1.2
    arc: float = 90.0
    length: float = 0.6
    orientation: float = 0.0
    duration: float = 8.0
    ramp: float = 0.25
    hold: float = 0.03
    capacity: float = 0.15
    cd: float = 0.8
    height_cg: float = 0.05
    tilt: float = 20.0
    fraction: float = 1.0
    shell: str = "clear"

    def __post_init__(self):
        if self.kind not in ("arc", "shift") or self.shell not in (
            "clear",
            "wide",
            "solid",
        ):
            raise ValueError("Check path or shell")
        if not all(
            isfinite(x) for x in asdict(self).values() if not isinstance(x, str)
        ):
            raise ValueError("Nonfinite path")
        if (
            min(self.duration, self.length, self.ramp, self.capacity, self.tilt) <= 0
            or min(self.hold, self.height_cg, self.cd, self.fraction) < 0
            or not 0 < abs(self.arc) <= 360
            or self.radius < 0.6
            or (self.fraction > 1 or self.ramp > 0.5 or self.tilt >= 80)
        ):
            raise ValueError("Check path parameters")

    @property
    def distance(self):
        return (
            self.length
            if self.kind == "shift"
            else abs(radians(self.arc)) * self.radius
        )

    def basis(self):
        i = inertia(self.shell)
        if self.kind == "arc":
            d = Demand(
                Circle(i, self.radius, self.cd), height=self.height_cg, hold=self.hold
            )
            return d.basis(np.sign(self.arc)) * np.array(
                [abs(radians(self.arc)), radians(self.arc) ** 2]
            )
        # Body X and directed gaze fixed, translation only.
        a = np.array([i.mx, 0, 0, 0, -MASS * self.height_cg, 0])
        b = np.zeros(6)
        b[[0, 1, 5]] = damping().loads([1.0, 0.0, 0.0], self.cd)
        return np.stack((a * self.length, b * self.length**2), axis=-1)

    def geometry(self):
        p, h = outline()
        if self.kind == "arc":
            q = p + [0.0, self.radius]
            angle = abs(radians(self.arc)) * 0.5
        else:
            q = np.r_[
                p + [self.length / 2, self.radius], p + [-self.length / 2, self.radius]
            ]
            angle = 0.0
        return (
            q,
            radians(self.orientation) - angle,
            radians(self.orientation) + angle,
            h,
        )

    def effort(self):
        f = facets(Split(self.tilt, self.fraction))
        z = abs(f[:, 2]) * self.hold
        a, b = (f @ self.basis()).T
        u = 1.0 / (1.0 - self.ramp)
        peaks = profile_max(b * u * u, a * u / self.ramp)
        allowed = self.capacity - z
        veto = np.any((allowed < 0.0) | ((allowed <= 0.0) & (peaks > 1.0e-14)))
        times = np.sqrt(
            np.divide(peaks, allowed, out=np.zeros_like(peaks), where=allowed > 0)
        )
        return {
            "peak_mN": float((peaks / self.duration**2 + z).max() * 1000),
            "hover_mN": float(z.max() * 1000),
            "min_duration_s": None if veto else float(times.max()),
            "distance_m": self.distance,
            "speed_ms": self.distance * u / self.duration,
        }


@dataclass(frozen=True)
class Room:
    width: float = 4.0
    depth: float = 4.0
    reference: float = 0.30
    height: float = 2.6
    level: float = 1.45
    allowance: float = 0.20
    centered: bool = True

    def __post_init__(self):
        dims = asdict(self)
        if (
            any(not isfinite(x) or x < 0 for x in dims.values())
            or min(self.width, self.depth, self.height) <= 0
            or type(self.centered) is not bool
        ):
            raise ValueError("Check room")


def sector_max(x, y, left, right):
    # max x cos(t)+y sin(t) in the closed interval, including full periods
    t = atan2(y, x)
    if t + 2 * pi * ceil((left - t) / (2 * pi)) <= right:
        return hypot(x, y)
    return max(x * cos(left) + y * sin(left), x * cos(right) + y * sin(right))


def space(m, r=Room()):
    q, a, b, h = m.geometry()
    # World transform (x cos + y sin, -x sin + y cos), clockwise from up.
    walls = [
        max(
            r.reference,
            max(sector_max(i * x + j * y, i * y - j * x, a, b) for x, y in q),
        )
        for i, j in [(1, 0), (-1, 0), (0, 1), (0, -1)]
    ]
    right, left, top, bottom = walls
    w, d = (
        (2 * max(right, left), 2 * max(top, bottom))
        if r.centered
        else (right + left, top + bottom)
    )
    ox, oy = (0.0, 0.0) if r.centered else ((left - right) / 2, (bottom - top) / 2)
    inner = m.radius - float(outline()[0][:, 1].max()) - r.reference
    hgap = min(r.level - h, r.height - r.level - h)
    gap_x = (r.width - w) * 0.5
    gap_y = (r.depth - d) * 0.5
    return {
        "width_m": w + 2 * r.allowance,
        "depth_m": d + 2 * r.allowance,
        "gap_x_m": gap_x,
        "gap_y_m": gap_y,
        "gap_z_m": hgap,
        "reference_gap_m": inner,
        "offset_x_m": ox,
        "offset_y_m": oy,
        "meets_allowance": bool(
            min(gap_x, gap_y, hgap, inner) + 1.0e-10 >= r.allowance
        ),
    }


def report(m, r):
    return dict(**asdict(m), **asdict(r), **m.effort(), **space(m, r))


def presets():
    for length in (0.3, 0.6, 1.0):
        for duration in (2.0, 3.0, 4.0, 5.0, 8.0, 12.0):
            yield Move(kind="shift", length=length, duration=duration)
    for arc in (30.0, 60.0, 90.0, 180.0, 360.0):
        for duration in (2.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 45.0):
            yield Move(arc=arc, duration=duration)


def study(folder=ROOT):
    folder.mkdir(exist_ok=True, parents=True)
    write_table(
        folder / "gestures.csv",
        [report(m, Room(centered=c)) for m in presets() for c in (True, False)],
    )
    rows = []
    for base in (
        Move(kind="shift", duration=4.0),
        Move(),
        Move(arc=360, duration=30.0),
    ):
        for hold in (0.003, 0.01, 0.03):
            for shell in ("wide", "clear", "solid"):
                for cd in (0.55, 0.80, 1.1):
                    for cap in (0.025, 0.05, 0.1, 0.15, 0.25):
                        m = replace(base, hold=hold, shell=shell, cd=cd, capacity=cap)
                        rows.append(dict(**asdict(m), **m.effort()))
    write_table(folder / "sensitivity.csv", rows)


if __name__ == "__main__":
    study()
