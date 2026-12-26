"""In-plane registration bound from bolt clearance without assuming zero yaw.

Flat rigid selector and cassette. No certification of leakage, bolt strength,
normal compression, thermal warp, local sheet flexure or surface contact.
"""

import csv
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from math import asin, degrees, hypot, isfinite
from pathlib import Path

from prototype import layout as b

from .layout import GASKETS, INSET, ROOT, gasket, screen


@dataclass(frozen=True)
class Alignment:
    # All sizes in mm. Errors are per part. Bolt runs through four matching
    # holes of BOTH sheets. Washer clearance does not centre either piece.
    bolt_diameter: float = 3.0
    bore_diameter: float = b.HOLE
    bore_position: float = 0.0  # radial offset of one centre on each part
    edge_error: float = 0.0  # in-plane boundary error of each cut

    def limits(self, z, x=b.ACTIVE_W / 2):
        # A relative displacement at any registration point is bounded by D
        # from the triangle inequality. For opposite centres separated by 2R,
        # the difference of their displacements has length 4R |sin(theta/2)|.
        # Every point in the convex hull inherits the D bound by affinity.
        if (
            not all(isfinite(t) for t in asdict(self).values())
            or self.bolt_diameter <= 0
            or self.bore_diameter < self.bolt_diameter
            or self.bore_position < 0
            or self.edge_error < 0
            or not isfinite(x)
            or not isfinite(z)
            or min(x, z) < 0
        ):
            raise ValueError("Invalid registration")
        u, v = map(abs, b.AXES[0])
        d = self.bore_diameter - self.bolt_diameter + 2 * self.bore_position
        chord = d / hypot(u, v)
        if chord >= 1:
            raise ValueError("Requires a registered sheet")
        sine = chord * (1 - (chord / 2) ** 2) ** 0.5
        cosine_delta = 0.5 * chord**2
        excess = max(0.0, z + self.edge_error - v)
        xmax = x + self.edge_error
        if xmax > u:
            raise ValueError("outside registration hull in X")
        # On each row of two holes the displacement of its midpoint obeys
        # |f(0,±v)|² + u² c² <= D² by the parallelogram identity, with
        # c=2|sin(theta/2)|. Extrapolate in Z and apply Cauchy-Schwarz to
        # sqrt(D²-u²c²)+excess*c, then add X*(1-cos(theta)).
        dx = min(d + sine * excess, d * hypot(1.0, excess / u) + xmax * cosine_delta)
        # For Z the extremal corner leaves (u-X)|sin(theta)| of slack.
        # Outside the rectangle, a second-order term may eat that slack.
        half_tangent = (chord / 2) / (1 - (chord / 2) ** 2) ** 0.5
        dz = d + max(0.0, excess * half_tangent - (u - xmax)) * sine
        return {
            "max_hole_motion_mm": d,
            "max_yaw_deg": degrees(2 * asin(chord * 0.5)),
            "max_x_mm": dx,
            "max_z_mm": dz,
        }


def checks(code, fit=Alignment()):
    q = screen("Q" + code[1])
    signs = q.bank.signs
    target = {"P": 1, "M": -1, "N": 0}[code[-1]]
    active = [i for i, t in enumerate(signs) if not target or t == target]
    edges = gasket(code)
    hmax = max(
        abs(z)
        for i in range(len(signs))
        for k in range(q.profile.count)
        for z in q.slot(i, 0.0, k)
    )
    if q.bank.width / 2 + fit.edge_error > abs(b.AXES[0][0]):
        raise ValueError("outside registration hull in X")
    bounds = fit.limits(hmax)
    # To certify coverage, apply the displacement bounds to every point of
    # a nominal channel. Erode that channel for its own edge errors and erode
    # the window by its edge errors and pose uncertainty.
    xe = bounds["max_x_mm"] + fit.edge_error
    ze = bounds["max_z_mm"] + fit.edge_error
    area = 0.0
    trim = 0.0
    for i, (low, high) in zip(active, edges, strict=True):
        a, c = q.bank.intervals[i]
        width = max(
            0.0, min(c - fit.edge_error, high - xe) - max(a + fit.edge_error, low + xe)
        )
        height = 0.0
        for k in range(q.profile.count):
            z0, z1 = q.slot(i, 0.0, k)
            height += max(
                0.0,
                min(z1 - fit.edge_error, b.ACTIVE_H / 2 - ze)
                - max(z0 + fit.edge_error, -b.ACTIVE_H / 2 + ze),
            )
        area += height * width
        trim += (high - low) * q.profile.count * q.profile.gap
    # All inactive openings are separated from an active edge by at least
    # gauge+inset before tolerances. Sheet shape and internal leaks not tested.
    return dict(
        code=code,
        **asdict(fit),
        **bounds,
        min_wrong_lane_gap_mm=(q.bank.gauge + INSET - xe - fit.edge_error)
        if target
        else None,
        min_vertical_margin_mm=b.ACTIVE_H / 2 - hmax - ze - fit.edge_error,
        minimum_open_mm2=area,
        minimum_pct_nominal=100 * area / trim,
    )


SCENARIOS = {
    "ideal": Alignment(),
    "small": Alignment(2.95, 3.85, 0.05, 0.10),
    "loose": Alignment(2.9, 3.9, 0.15, 0.20),
}


def export(root):
    rows = [
        dict(scenario=name, **checks(code, fit))
        for name, fit in SCENARIOS.items()
        for code in GASKETS
    ]
    with (root / "registration.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--root", type=Path, default=ROOT)
    export(cli.parse_args().root)
