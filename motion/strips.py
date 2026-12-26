"""Mirrored outlet banks: exact strip moments, side-wall bounds and errors.

No identification of exit momentum with static installed thrust. Lengths in
millimetres on the plate, metres on the vehicle. Independent CFD is needed
to establish the incoming distribution, mixing and pressure losses.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, pi

import numpy as np
from scipy.optimize import root

from prototype.layout import ACTIVE_W, Sector

H = Sector().profile().gap
W = ACTIVE_W
NAMES = ("Q", "Q2", "Q3", "Q4", "Q5", "Q5-mid", "Q5-fd", "Q8")


def rect(width, gap=H):
    """Exact steady rectangular Poiseuille at fixed pressure gradient.
    Mean speed and momentum divided by infinite parallel-plate values.
    The latter uses the integral of u², not the square of mean speed.
    """
    if not min(width, gap) > 0 or not np.isfinite([width, gap]).all():
        raise ValueError("Check duct widths")
    n = np.arange(1, 256, 2, dtype=float)
    a = 0.5 * pi * n * width / gap
    t = np.tanh(a)
    mean = 1.0 - 192 / pi**5 * gap / width * np.sum(t / n**5)
    second = 960 / pi**6 * np.sum((1 + 0.5 * (1 - t * t) - 1.5 * t / a) / n**6)
    return mean, second


@lru_cache(maxsize=4)
def gauss(points):
    return np.polynomial.legendre.leggauss(points)


def flux_profile(x, width, gap=H):
    """Cross-gap integral of squared velocity at normalized span -1..1."""
    x = np.atleast_1d(x)
    if not np.isfinite(x).all() or max(abs(x)) > 1 or min(width, gap) <= 0:
        raise ValueError("Check duct coordinates")
    n = np.arange(1, 98, 2, dtype=float)[:, None]
    a = 0.5 * pi * n * width / gap
    ratio = (np.exp(-a * (1 - x)) + np.exp(-a * (1 + x))) / (1 + np.exp(-2 * a))
    return 960 / pi**6 * np.sum(((1 - ratio) / n**3) ** 2, axis=0)


@dataclass(frozen=True)
class Bank:
    # centers of the dividers from midspan. Signs: +1 for Q, -1 for mirrored Q.
    cuts: tuple[float, ...]
    signs: tuple[int, ...]
    gauge: float = 1.2
    width: float = W

    def __post_init__(self):
        if (
            len(self.cuts) + 1 != len(self.signs)
            or set(self.signs) - {1, -1}
            or not np.isfinite([*self.cuts, self.gauge, self.width]).all()
            or self.gauge < 0
            or min(self.widths) <= 0
        ):
            raise ValueError("Invalid lane layout")

    @property
    def intervals(self):
        c = np.array(self.cuts)
        return np.column_stack(
            [
                np.r_[-self.width / 2, c + self.gauge / 2],
                np.r_[c - self.gauge / 2, self.width / 2],
            ]
        )

    @property
    def widths(self):
        return np.diff(self.intervals, axis=1).ravel()

    @property
    def fraction(self):
        return self.widths.sum() / self.width

    def moments(self, degree=4, side=0.0, points=64):
        """Per-lane integral dx/2 of x^k times normalized momentum density.
        x is global normalized span. 0=flat profile, 1=developed straight duct.
        Values in between are a sensitivity interpolation only.
        """
        if degree < 0 or not 0 <= side <= 1:
            raise ValueError("Invalid order or scenario")
        edges = self.intervals * 2 / self.width
        exponents = np.arange(1, degree + 2)
        flat = (edges[:, 1, None] ** exponents - edges[:, 0, None] ** exponents) / (
            2 * exponents
        )
        if not side:
            return flat
        y, weights = gauss(points)
        fd = []
        for (lo, hi), width in zip(edges, self.widths, strict=True):
            x = 0.5 * (hi + lo + (hi - lo) * y)
            flux = flux_profile(y, width)
            fd.append(
                0.25
                * (hi - lo)
                * (np.vander(x, degree + 1, increasing=True).T @ (weights * flux))
            )
        return (1 - side) * flat + side * np.array(fd)

    def metrics(self, side=0.0, gradient=0.0, quadratic=0.0, cubic=0.0, degree=4):
        """Weights 1 + gradient*x + quadratic*P2(x) + cubic*P3(x)."""
        if degree < 4:
            raise ValueError("Need fourth moments")
        polynomial = np.array(
            [1 - 0.5 * quadratic, gradient - 1.5 * cubic, 1.5 * quadratic, 2.5 * cubic]
        )
        if not np.isfinite(polynomial).all():
            raise ValueError("Check profile coefficients")
        series = np.polynomial.Polynomial(polynomial)
        roots = series.deriv().roots()
        points = np.r_[
            -1.0,
            1.0,
            [z.real for z in roots if abs(z.real) <= 1 and abs(z.imag) < 1.0e-10],
        ]
        if np.min(series(points)) < -1.0e-12:
            raise ValueError("Negative profile")
        m = self.moments(degree, side)
        zeroth = m[:, :4] @ polynomial
        first = m[:, 1:5] @ polynomial
        total = zeroth.sum()
        return {
            "momentum_ratio": total,
            "flow_centre_mm": 0.5 * self.width * first.sum() / total,
            "signed_fraction": self.signs @ zeroth / total,
            "signed_arm_mm": 0.5 * self.width * (self.signs @ first) / total,
        }

    def shifted(self, errors):
        if len(errors) != len(self.cuts):
            raise ValueError("One offset per divider")
        return Bank(
            tuple(np.asarray(self.cuts) + errors), self.signs, self.gauge, self.width
        )


def alternating(cuts, gauge=1.2):
    return Bank(tuple(cuts), tuple((-1) ** j for j in range(len(cuts) + 1)), gauge)


@lru_cache(maxsize=64)
def strip_count(n, gauge=1.2, design_side=0.0):
    """n odd lanes. For zero separators, zeros of Chebyshev U_(n-1)
    make signed moments k=0..n-2 vanish. Repeat with finite dividers.
    """
    if n % 2 != 1 or n < 1 or n > 9 or not 0 <= design_side <= 1:
        raise ValueError("1,3,5,7 or 9 lanes and a side model 0..1 required")
    if n == 1:
        return alternating([], gauge)
    start = np.array([cos(j * pi / n) for j in range(n // 2, 0, -1)]) * W / 2

    def residual(cuts):
        q = alternating(np.r_[-cuts[::-1], cuts], gauge)
        return q.signs @ q.moments(n - 3, side=design_side)[:, ::2]

    fit = root(residual, start, tol=1.0e-11)
    if max(abs(residual(fit.x))) > 2.0e-10:
        raise ArithmeticError("Cannot balance signed moments")
    x = fit.x
    return alternating(np.r_[-x[::-1], x], gauge)


@lru_cache(maxsize=64)
def layout(name, gauge=1.2):
    if name == "Q":
        return strip_count(1, gauge)
    if name in ("Q3", "Q5", "Q5-mid", "Q5-fd", "Q7"):
        return strip_count(
            int(name[1]), gauge, {"Q5-mid": 0.5, "Q5-fd": 1.0}.get(name, 0.0)
        )
    if name in ("Q2", "Q4", "Q8", "Q16"):
        n = int(name[1:])
        # Equal clear widths. Binary parity signs cancel moments up to log2(n)-1.
        pitch = (W + gauge) / n
        cuts = (np.arange(1, n) - n / 2) * pitch
        signs = tuple((-1) ** i.bit_count() for i in range(n))
        return Bank(tuple(cuts), signs, gauge)
    raise ValueError(name)
