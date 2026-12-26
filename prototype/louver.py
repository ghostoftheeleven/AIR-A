"""Section of a light-trap cassette. Same function for mesh, CAD and optics.

All geometry in millimetres. A channel at t has a clear opening [lo(t),hi(t)]
in vertical coordinates. The two sides of the cassette have identical ports.
"""
from dataclasses import dataclass
from math import cos, sin, pi
from typing import Optional


@dataclass(frozen=True)
class Path:
    kind: str = "cosine"
    length: float = 40.
    rise: float = 9.2
    gap: float = 7.
    blade: float = 1.2
    count: int = 8
    width: float = 188.
    height: float = 80.
    sidewall: float = 2.4
    tip: float = 0.

    def __post_init__(self):
        if self.kind not in ("straight","cosine","curve","quartic","vee","plateau","steer","pipe","arch","rounded","blend","accel"):
            raise ValueError(f"Unknown profile {self.kind}")
        if min(self.length,self.gap,self.blade,self.count,self.sidewall,self.clear_width)<=0:
            raise ValueError("Check geometry")
        if self.tip<0 or self.tip>=self.blade/2:
            raise ValueError("Tip fillet exceeds the material")
        if self.lip < 0:
            raise ValueError("No height for this stack of slats")

    @property
    def pitch(self):
        return self.gap+self.blade

    @property
    def clear_width(self):
        return self.width - 2*self.sidewall

    @property
    def open_mm2(self):
        return self.clear_width*self.gap*self.count

    @property
    def lip(self):
        return (self.height - (self.count*self.pitch-self.blade) - self.rise)/2

    def offset(self, x):
        """Vertical centreline displacement relative to both ends."""
        t = min(1.,max(0.,x/self.length))
        a = 2*min(t,1-t)
        if self.kind in ("straight","pipe"): return 0.
        if self.kind == "cosine":
            return self.rise*sin(pi*t)**2
        if self.kind == "curve":
            return self.rise*a*a*(3-2*a)
        if self.kind == "quartic":
            return self.rise*(4*t*(1-t))**2
        if self.kind == "arch":
            return self.rise*4*t*(1-t)
        if self.kind == "blend":
            q=4*t*(1-t)
            return self.rise*(.42*q+.58*q*q)
        if self.kind == "rounded":
            # Straight segment followed by a tangent parabola up to the crown.
            b=.55
            return self.rise*(a/(1-b/2) if a<=1-b else 1-(1-a)**2/(2*b-b*b))
        if self.kind == "accel":
            return self.rise*(2*a*a if a<.5 else 1-2*(1-a)**2)
        if self.kind == "vee":
            return self.rise*a
        if self.kind == "plateau":
            a = min(1.,a/.8)
            return self.rise*a*a*(3-2*a)
        if self.kind == "steer":
            return self.rise*(1-cos(pi*t))/2
        raise NotImplementedError

    def opening(self,x,channel=0):
        """Lower and upper edges of a single passage, centred in the cassette."""
        if channel<0 or channel>=self.count:
            raise ValueError("invalid passage index")
        z0= -.5*(self.count*self.pitch-self.blade+self.rise)+self.pitch*channel
        return z0+self.offset(x),z0+self.offset(x)+self.gap

    def optical_margin(self,error=0.):
        """Sufficient no-sight proof for every straight line, including oblique views.

        The outer and inner openings are aligned. Any line between them crosses
        the central plane at the arithmetic mean of the two heights. For a ray
        to stay in a passage this point must lie in its central interval. With
        an independent +/-error bound on each edge, the worst overlap grows
        by 2*error. Side leakage, reflections and gaps at joints are separate.
        """
        lower = self.opening(self.length/2)[0] - error
        ceiling = .5*(self.opening(0)[1]+self.opening(self.length)[1])+error
        return lower - ceiling
