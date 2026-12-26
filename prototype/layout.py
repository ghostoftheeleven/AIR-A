"""Bench B1, in mm. One geometry supplies CAD, optics, jig and flow models.

The coordinate frame and shell come from geometry.py. s=+1 is the face,
s=-1 the flank. The fan axial centre is shifted along V by FAN_V. Both
port planes start at t=0 (outside of a cassette), with t positive inward.
"""
from dataclasses import dataclass
from math import atan2, degrees
from itertools import product
import numpy as np
from .geometry import End, Z
from .louver import Path

FAN_V = 7.
FAN_RADIUS = 59.5             # transition interface radius, not swept radius
OUTER_RADIUS = 62.7
ANGLE_OUTER = 26.            # degrees to +U corners of the rectangular end
ANGLE_INNER = 16.            # from negative U axis to opposite corners
FRAME = 120.
FAN_DEPTH = 25.              # without removable corner pads
GASKET = 1.                  # compressed, each side
PAD_W = 126.                 # 3 mm handling edge beyond the fan frame
BASE = FAN_DEPTH / 2 + GASKET
PLATE = 4.5
FROM_AXIS = BASE + PLATE
START = FROM_AXIS + 1.5
HOLE = 3.8
CORNERS = tuple(product((-52.5, 52.5), repeat=2))
BRACKET = ((-36., -74.), (36., -74.))
BRACKET_HOLE = 4.8
MOUNT_SPAN = 132.
PLATE_Z0 = -82.
PLATE_Z1 = 66.

SPACER = .5                  # compressed, at rear of cassette
SETBACK = 12.
FRAME_W = 212.
FRAME_H = 80.
ACTIVE_W = 183.2
ACTIVE_H = 75.2
HORN_W = FRAME_W             # sloping support up to both outside flanges
SCREW_RELIEF = 1.
SHIM = 1.6                   # only for M3x50 in the unmasked bench case
AXES = tuple(product((-100., 100.), (-20., 20.)))
FERRULE = 8.                 # rectangular flange holding side-loaded nuts
NUT_T0 = 3.
NUT_T1 = 6.
NUT_FLATS = 5.9
NUT_START = 96.35
MASK_HEIGHT = 96.
MASK_GAUGE = 2.
MASKS = (64.8, 84.8)
OFFSETS = {"face":18., "flank":-4.}
PALETTE = {
    "face": (233, 232, 224), "flank": (195, 207, 213), "screen": (38, 48, 62),
    "seal": (78, 93, 98), "mask": (223, 141, 45), "steel": (129, 145, 153),
    "brass": (202, 136, 53), "fan": (82, 91, 100), "void": (36, 44, 49),
    "stand": (72, 95, 117), "base": (180, 193, 205),
}


@dataclass(frozen=True)
class Sector:
    length: float = 40.
    rise: float = 9.2
    gap: float = 7.
    count: int = 8
    blade: float = 1.2

    def profile(self, kind="quartic"):
        return Path(kind=kind, length=self.length, rise=self.rise, gap=self.gap,
                    blade=self.blade, width=FRAME_W, height=FRAME_H,
                    sidewall=(FRAME_W-ACTIVE_W)/2, count=self.count)

    def port(self, side):
        return End(side, OFFSETS[side], SETBACK, FRAME_W, FRAME_H, self.length)

    @property
    def seal(self):
        return self.length+SPACER

    @property
    def transition(self):
        return self.seal+FERRULE

    def validate(self):
        p = self.profile()
        if p.optical_margin(.5) <= 0 or p.lip < 2:
            raise ValueError("Check optical margin and outer walls")
        if abs(p.opening(0)[0]) > ACTIVE_H / 2 -.4:
            raise ValueError("Check aperture against rear gasket")
        for side in OFFSETS:
            e=self.port(side)
            d=self.transition
            gap=np.dot(e.centre,e.normal)-d-OUTER_RADIUS*e.normal[0]-(FAN_V+e.sign*START)*e.normal[1]
            closest=min((e.corners(at=d)[:,1]-FAN_V)*e.sign)-START
            if gap<5 or closest<5 or min(e.margins)<2:
                raise ValueError(f"{side}: inadequate room for transition")
        return self


def port_rotation(e):
    """Rotate symmetric cassette (+Y points inward) to the mouth frame."""
    return degrees(atan2(-e.sign*e.span[1], -e.sign*e.span[0]))


def rect(e, t, w, h):
    """Top right -> top left -> bottom left -> bottom right in (h,z)."""
    return e.place(np.array([1.,-1.,-1.,1.])*w/2,t,np.array([1.,1.,-1.,-1.])*h/2)


def rim(e, rad, theta):
    a=np.radians(theta)
    return np.stack((rad*np.cos(a),np.full_like(a,FAN_V+e.sign*START),rad*np.sin(a)),axis=-1)


def angles(a=ANGLE_OUTER,z=ANGLE_INNER):
    return [a,180-z,180+z,360-a,360+a]
