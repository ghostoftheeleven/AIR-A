"""Inertia, drag sensitivities and planar motion of the *decorative* skin.

Right-handed body frame. +X tangential/right, +Y aft/radially outward when
the eye looks toward the orbit centre, +Z up. Positive orbit angle below
uses clockwise motion from above. All input dimensions SI except labels.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import pi

import numpy as np

from research import shell as s
from research.shell_flow import projected_area

from . import added, sheet_study, sheets


@lru_cache(maxsize=1)
def area_x():
    return projected_area(90)


def yaw_budget(gas_fraction=0.0, payload_y=0.0, frame_rms=None):
    """Illustrative dry distribution at neutral buoyancy. No empty margin.

    Assume the remaining frame + joints are distributed over the skin.
    The gas rotation fraction is independent of its translational inertia.
    """
    if not 0 <= gas_fraction <= 1 or not 0 <= payload_y < 0.52:
        raise ValueError("Mass distribution")
    profile = s.balance(135, travel_mm=10)
    rcell = 0.3915
    volume = profile["filled_l"] * 0.001
    gas = s.RHO * volume - profile["net_g"] * 0.001
    sphere = (profile["cell_g"] * 0.001) * 2 / 3 * rcell**2
    panel = added.octant(travel=0.01)
    _, _, area, _ = added.geometry(panel)
    weights = sheets.rule(2)
    xy = (weights[0] @ panel)[:, :, :2]
    r2 = (np.sum(xy**2, axis=2) @ weights[1]) @ area / area.sum()
    skin = profile["skin_g"] * 0.001 * r2
    frame = profile["available_g"] - profile["skin_g"]
    joints = frame * 0.001 * (r2 if frame_rms is None else frame_rms**2)
    modules = 4 * 0.0107 * 0.675**2 * (s.MODULE[0] ** 2 + s.MODULE[1] ** 2)
    core = (0.028 + 0.005) * payload_y**2
    fill = 0.4 * gas_fraction * gas * sheets.RADIUS**2
    return {
        "gas_kg": gas,
        "dry_kg": profile["net_g"] * 0.001,
        "neutral_kg": s.RHO * volume,
        "left_for_joints_kg": frame * 0.001,
        "skin_r2_m2": r2,
        "film_I": sphere,
        "skin_I": skin,
        "frame_I": joints,
        "drives_I": modules,
        "payload_I": core,
        "mixture_I": fill,
        "total_I": sphere + skin + joints + modules + core + fill,
    }


@dataclass(frozen=True)
class Inertia:
    mx: float
    my: float
    mz: float
    yaw: float

    def __post_init__(self):
        if (
            not np.all(np.isfinite([self.mx, self.my, self.mz, self.yaw]))
            or min(self.mx, self.my, self.mz, self.yaw) <= 0
        ):
            raise ValueError("Need positive finite inertia")

    @classmethod
    def from_sheets(cls, both, hardware=None):
        """Neutral trim. The fictional air occupying the spherical cell has
        mass equal to the real gas plus the dry mass. For rotation the true
        ideal spherical cavity has no inviscid rotational inertia.
        """
        if hardware is None:
            hardware = yaw_budget()["total_I"]
        if len(both) != 6 or hardware < 0:
            raise ValueError("Check air and hardware")
        return cls(*map(float, both[:3]), float(both[5] + hardware))

    @classmethod
    def example(cls, kind="clear"):
        if kind == "sphere":
            b = yaw_budget()
            m = 1.5 * b["neutral_kg"]
            return cls(m, m, m, b["total_I"])
        if kind in ("solid", "clear", "wide"):
            return cls.from_sheets(
                sheet_study.select(
                    "clear" if kind == "wide" else kind,
                    travel=10.0 if kind == "wide" else 0.0,
                )
            )
        raise ValueError("Unknown state")

    def required(self, velocity, derivative):
        """Kirchhoff terms at the symmetry centre. Body derivatives as input."""
        u, v, w = np.moveaxis(np.asarray(velocity), -1, 0)
        ud, vd, wd = np.moveaxis(np.asarray(derivative), -1, 0)
        return np.stack(
            (
                self.mx * ud - self.my * v * w,
                self.my * vd + self.mx * u * w,
                self.yaw * wd + (self.my - self.mx) * u * v,
            ),
            axis=-1,
        )

    def energy(self, velocity):
        return 0.5 * np.sum(
            np.asarray(velocity) ** 2 * [self.mx, self.my, self.yaw], axis=-1
        )


class Damping:
    """Optional quadratic surrogate with distributed surface-normal loading.

    The fit uses ONLY a declared X drag coefficient, and a single value of X
    projected area. This enforces dissipation and symmetry, but does not fit
    or measure the drag moment, separation, surface shear or wake memory.
    """

    def __init__(self, triangles=None, area=None):
        self.area = area if area is not None else area_x()
        if triangles is None:
            triangles = added.octant()
        tri = added.full(triangles)
        _, normal, areas, _ = added.geometry(tri)
        vertices, w = sheets.rule(5)
        points = vertices @ tri
        arm = (
            points[:, :, 0] * normal[:, None, 1] - points[:, :, 1] * normal[:, None, 0]
        )
        self.J = np.column_stack(
            [np.repeat(normal[:, :2], len(w), axis=0), arm.ravel()]
        )
        self.weight = (areas[:, None] * w[None, :]).ravel()
        self.weight *= (
            0.5 * s.RHO * self.area / np.sum(self.weight * abs(self.J[:, 0]) ** 3)
        )

    def loads(self, velocity, cd=0.8):
        if not cd >= 0:
            raise ValueError("Invalid Cd")
        u = np.asarray(velocity)
        if u.shape[-1] != 3:
            raise ValueError("Need [u,v,r]")
        vn = u @ self.J.T
        return cd * ((vn * abs(vn) * self.weight) @ self.J)

    def orbit(self, radius=1.2, cd=0.8, mixing=1.0):
        """Resistance coefficient vector for unit clockwise rate in rad/s."""
        if radius <= 0 or cd < 0 or not 0 <= mixing <= 1:
            raise ValueError("Check scenario")
        lump = np.array([0.5 * s.RHO * cd * self.area * radius**2, 0.0, 0.0])
        local = self.loads([radius, 0.0, -1.0], cd)
        return (1.0 - mixing) * lump + mixing * local


@lru_cache(maxsize=1)
def damping():
    return Damping()


@dataclass(frozen=True)
class Circle:
    inertia: Inertia
    radius: float = 1.2
    cd: float = 0.8
    yaw_model: float = 1.0

    def __post_init__(self):
        if self.radius <= 0 or self.cd < 0 or not 0 <= self.yaw_model <= 1:
            raise ValueError("Bad orbit")

    def forces(self, omega, alpha=0.0):
        speed, dot = np.broadcast_arrays(omega, alpha)
        template = np.array([self.radius, 0.0, -1.0])
        target = self.inertia.required(
            speed[..., None] * template, dot[..., None] * template
        )
        return target + (speed * abs(speed))[..., None] * damping().orbit(
            self.radius, self.cd, self.yaw_model
        )

    def steady(self, period=12.0, direction=1):
        if period <= 0 or direction not in (-1, 1):
            raise ValueError("Bad period or direction")
        return self.forces(direction * 2 * pi / period)

    def motion(self, duration, angle=360.0, ramp=0.25, samples=1201):
        """Smooth start and stop. Positive and negative angles both supported."""
        if (
            duration <= 0
            or not -360.0 <= angle <= 360.0
            or not 0 < ramp <= 0.5
            or samples < 21
        ):
            raise ValueError("Invalid trajectory")
        # Sample each section independently to include all junctions.
        t = np.linspace(0, 1, samples)
        t = np.unique(np.r_[t, ramp, 1 - ramp])
        x = np.clip(np.minimum(t, 1 - t) / ramp, 0.0, 1.0)
        wmax = np.radians(angle) / (duration * (1 - ramp))
        w = wmax * x**2 * (3.0 - 2 * x)
        alpha = wmax * 6 * x * (1 - x) * np.sign(0.5 - t) / (duration * ramp)
        area = ramp * (x**3 - 0.5 * x**4) + np.maximum(0.0, np.minimum(t, 1 - t) - ramp)
        theta = wmax * duration * np.where(t <= 0.5, area, 1.0 - ramp - area)
        return {
            "time_s": t * duration,
            "theta": theta,
            "omega": w,
            "alpha": alpha,
            "speed": w * self.radius,
            "force": self.forces(w, alpha),
        }
