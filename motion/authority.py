"""Simultaneous altitude reserve and planar manoeuvre. SI units.

Every available branch can be throttled independently and without delay.
P is twice the capacity of a single branch. Torque demand is calculated about
the centre of buoyancy while holding the body level. The CG is h below that
point, no other static offsets. This is a conditional model, not a controller.
"""

from dataclasses import dataclass
from math import atan, cos, degrees, exp, expm1, hypot, isfinite, radians, sin, sqrt

import numpy as np
from scipy.optimize import minimize_scalar

from .body import Circle
from .force import Fixed, ends
from .timing import cumulative, envelope, join
from .wrench import CHI, MASS, PLANE, SX, SY, Split


@dataclass(frozen=True)
class Demand:
    circle: Circle
    mass: float = MASS
    height: float = 0.05
    hold: float = 0.030

    def __post_init__(self):
        if (
            not all(map(isfinite, (self.mass, self.height, self.hold)))
            or self.height < 0
            or self.hold < 0
            or self.mass <= 0
        ):
            raise ValueError("Check CG and reserve")

    def loads(self, omega, alpha=0.0, z=0.0):
        """Body axes X tangent, Y away from person, Z up. SI forces/moments.

        Physical acceleration is (R alpha, -R omega², az) for a level body.
        Include r_G x ma_G in the moment of the rigid body about buoyancy.
        The added-mass terms are already in Circle and centred on that point.
        The vertical envelope is total demanded force including any inertia,
        not a commanded acceleration and not necessarily a constant bias.
        """
        w, d, f = np.broadcast_arrays(omega, alpha, z)
        if not (np.isfinite(w).all() and np.isfinite(d).all() and np.isfinite(f).all()):
            raise ValueError("Finite speeds and requests required")
        out = np.zeros((*w.shape, 6))
        out[..., PLANE] = self.circle.forces(w, d)
        out[..., 2] = f
        k = self.mass * self.height * self.circle.radius
        out[..., 3] = -k * w**2
        out[..., 4] = -k * d
        return out

    def basis(self, sense=1):
        """A*positive path acceleration + B*speed² for +/- senses."""
        if sense not in (-1, 1):
            raise ValueError("Check circulation")
        return np.stack((self.loads(0.0, sense), self.loads(sense)), axis=-1)

    def grid(self, duration=12.0, arc=360.0, ramp=0.25, samples=401, steady=False):
        if steady:
            if duration <= 0 or abs(arc) != 360.0:
                raise ValueError("Specify a full lap")
            w = np.array([radians(arc) / duration])
            a = np.zeros_like(w)
        else:
            state = self.circle.motion(duration, angle=arc, ramp=ramp, samples=samples)
            w, a = state["omega"], state["alpha"]
        return self.loads(
            w[:, None], a[:, None], np.array([-self.hold, 0.0, self.hold])
        )


def independent_bases(side, fraction):
    """Twelve signed linear inequalities for a full wrench, before tilt.

    Horizontal solutions are h_i+b. Vertical ones are v_i+t*chi_i. Flip the
    sign of v on alternating sectors to obtain q_i=chi_i*v_i. Each branch
    then requires one of h_i/cos +/- q_i/sin plus an independent common bias.
    The smallest admissible maximum is the range of each signed vector.
    """
    dx, dy, arm = Fixed(side, fraction).column
    posx, posy = ends()[side][0]
    if min(abs(dx), abs(dy), abs(arm), abs(posx), abs(posy)) < 1.0e-9:
        raise ValueError("Degenerate geometry")
    h = np.zeros((4, 6))
    h[:, PLANE] = np.column_stack((SX / dx, SY / dy, CHI / arm)) * 0.25
    q = np.zeros_like(h)
    q[:, 2:5] = np.column_stack((CHI, SX / posy, -SY / posx)) * 0.25
    a, b = np.triu_indices(4, 1)
    return h[a] - h[b], q[a] - q[b]


def facets(layout):
    h, q = independent_bases(layout.side, layout.fraction)
    t = radians(layout.tilt)
    a, b = h / cos(t), q / sin(t)
    return np.vstack((a + b, a - b, -a + b, -a - b))


def level_bound(demand, layout):
    """Capacity constraints including any Z between -hold and +hold."""
    f = facets(layout)
    return f, abs(f[:, 2]) * demand.hold


def peak_wrench(layout, goals):
    values = np.asarray(goals)
    if values.ndim == 0 or values.shape[-1] != 6 or not np.isfinite(values).all():
        raise ValueError("Expected six components")
    return (values @ facets(layout).T).max(axis=-1)


def available_z(layout, planar, capacity):
    """Guaranteed bidirectional margin at each supplied zero-Z state in N.

    NaN where the horizontal/torque request alone exceeds the rating.
    Additional demands in pitch and roll are allowed and must be stated.
    """
    w = np.array(planar, dtype=float)
    if (
        not isfinite(capacity)
        or capacity < 0
        or w.ndim == 0
        or w.shape[-1] != 6
        or not np.isfinite(w).all()
        or np.any(w[..., 2] != 0.0)
    ):
        raise ValueError("Use zero-Z wrenches and a nonnegative rating")
    f = facets(layout)
    valid = abs(f[:, 2]) > 1.0e-12
    left = capacity - w @ f.T
    reserve = (left[..., valid] / abs(f[valid, 2])).min(axis=-1)
    return np.where(left.min(axis=-1) >= -1.0e-12, np.maximum(0.0, reserve), np.nan)


def profile_max(rate_term, acc_term):
    """Exact per-facet peak over the cubic roll-in, plateau and roll-out.

    Max A*x^4*(3-2x)^2 + 6*B*x*(1-x) on 0<=x<=1, A,B>=0 because
    the envelope includes each negated facet and acceleration has both signs.
    For B>0 the derivative has one zero in [1/2,1]: the positive term
    x³(3-2x)(1-x)/(2x-1) is strictly decreasing there.
    """
    a, b = np.broadcast_arrays(np.abs(rate_term), np.abs(acc_term))
    if not np.isfinite([a, b]).all():
        raise ValueError("Bad path coefficients")
    lo = np.full_like(a, 0.5, dtype=float)
    hi = np.ones_like(lo)
    for _ in range(47):
        m = (lo + hi) * 0.5
        slope = 2 * a * m**3 * (3 - 2 * m) * (1 - m) + b * (1 - 2 * m)
        lo = np.where(slope > 0, m, lo)
        hi = np.where(slope > 0, hi, m)
    t = np.where(b == 0, 1.0, 0.5 * (lo + hi))
    return a * (t**2 * (3 - 2 * t)) ** 2 + 6 * b * t * (1 - t)


def speed_profile(basis, angle=360.0, duration=12.0, ramp=0.25):
    if (
        not 0 < abs(angle) <= 360.0
        or not 0 <= ramp <= 0.5
        or not isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Choose a valid trajectory")
    omega = abs(radians(angle)) / (duration * (1 - ramp))
    a, b = np.asarray(basis).T
    return (
        np.abs(b) * omega**2
        if not ramp
        else profile_max(b * omega**2, a * omega / (ramp * duration))
    )


def peaks(demand, layout, duration=12.0, angle=360.0, ramp=0.25):
    f, z = level_bound(demand, layout)
    return speed_profile(f @ demand.basis(np.sign(angle)), angle, duration, ramp) + z


def cost(demand, layout, duration=12.0, angle=360.0, ramp=0.25):
    return float(max(peaks(demand, layout, duration, angle, ramp)))


def duration_for(demand, layout, capacity, angle=360.0, ramp=0.25):
    """Minimum duration in the time-scaled family. Infinite if no headroom."""
    if not isfinite(capacity) or capacity <= 0:
        raise ValueError("Check capacity")
    f, z = level_bound(demand, layout)
    if capacity <= max(z):
        return np.inf
    s = speed_profile(f @ demand.basis(np.sign(angle)), angle, 1.0, ramp)
    return sqrt(float(np.max(s / (capacity - z))))


def fastest(demand, layout, capacity, angle=360.0):
    """Rest-to-rest lower limit under instantaneous thrust redistribution.

    For fixed circulation and y=omega² each facet gives one half-space in
    (alpha,y). Normalize its RHS by subtracting its vertical reserve, then
    use the existing exact push / brake integrator.
    """
    if not (0 < abs(angle) <= 360.0 and isfinite(capacity) and capacity > 0):
        raise ValueError("Invalid motion or rating")
    f, z = level_bound(demand, layout)
    if capacity <= max(z):
        raise ValueError("Insufficient reserve")
    a, b = ((f @ demand.basis(np.sign(angle))) / (capacity - z)[:, None]).T
    limit = 1.0 / max(b)
    push = envelope(a, b, limit)
    brake = envelope(-a, b, limit)

    def distances(q):
        y = -limit * expm1(-q)
        tail = exp(-q)
        return cumulative(push, y, tail), cumulative(brake, y, tail)

    return join(abs(radians(angle)), limit, distances)


def reduced(demand, side=0, fraction=1.0, duration=12.0, angle=360.0, ramp=0.25):
    """Closed form only for CG in the buoyancy centre (height=0)."""
    if demand.height != 0.0:
        raise ValueError("CG offset requires six-component calculation")
    h, v = independent_bases(side, fraction)
    totals = speed_profile(h @ demand.basis(np.sign(angle)), angle, duration, ramp)
    active = abs(v[:, 2]) > 1.0e-8
    return float(max(totals[~active])), float(max(totals[active])), demand.hold * 0.5


def best_level(a, b, c):
    """Minimize max(A sec(t), B sec(t)+C csc(t)), all constants nonnegative."""
    if not np.isfinite([a, b, c]).all() or min(a, b, c) < 0:
        raise ValueError("Nonnegative finite loads expected")
    if c == 0.0:
        return 0.0, max(a, b)
    if max(a, b) == 0.0:
        return 90.0, c
    tan = min((c / b) ** (1 / 3) if b > 0 else np.inf, c / (a - b) if a > b else np.inf)
    return degrees(atan(tan)), hypot(1, tan) * max(a, b + c / tan)


def best_tilt(
    demand,
    side=0,
    fraction=1.0,
    duration=12.0,
    angle=360.0,
    ramp=0.25,
    bounds=(1.0, 55.0),
):
    """Convex in tilt. Optimize over a declared research interval in degrees."""
    if not 0 < bounds[0] < bounds[1] < 80:
        raise ValueError("Bad tilt interval")
    if demand.height == 0:
        a, b, c = reduced(demand, side, fraction, duration, angle, ramp)
        x = np.clip(best_level(a, b, c)[0], *bounds)
        return float(x), cost(demand, Split(x, fraction, side), duration, angle, ramp)
    h, q = independent_bases(side, fraction)
    m = demand.basis(np.sign(angle))
    aa, bb = h @ m, q @ m

    def objective(t):
        c, s = cos(radians(t)), sin(radians(t))
        clip = np.vstack((aa / c + bb / s, aa / c - bb / s))
        pc = (
            speed_profile(clip, angle, duration, ramp)
            + demand.hold * np.tile(abs(q[:, 2]), 2) / s
        )
        return float(np.max(pc))

    r = minimize_scalar(
        objective, bounds=bounds, method="bounded", options={"xatol": 1.0e-8}
    )
    return min([(x, objective(x)) for x in [r.x, *bounds]], key=lambda x: x[1])
