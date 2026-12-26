"""Local coordinates and first-principles envelope checks for one AIR-A sector.

Lengths in millimetres. Global X right, Y aft, Z up. In the (+,+) sector,
local U points radially out, V points to the axial face (away from the flank).
The fan blows from +V to -V. A port is described in local coordinates by
mouth centre c, unit horizontal span h and outward unit normal n.
"""
from dataclasses import dataclass
from math import hypot
import numpy as np
from research import shell

R = 5 * shell.SPAN_CM
CENTRE = np.asarray(shell.MODULE)*R
ARM = float(np.linalg.norm(CENTRE))
U = CENTRE/ARM
V = np.array((-U[1],U[0],0.))
Z = np.array((0.,0.,1.))
LOCAL = np.column_stack((U,V,Z))

def to_local(xyz):
    return (np.asarray(xyz)-CENTRE) @ LOCAL

def to_global(uvz):
    return np.asarray(uvz) @ LOCAL.T + CENTRE

def original(key):
    return to_local(R*np.asarray(shell.vertices()[key]))

def reference_shell(travel=10.):
    """Nominal triangulated envelope. Stretch only slots, translate each half.

    The small socket recess at the centre of the model is far from the tested
    sector. It is carried with the corresponding half for a closed mesh.
    """
    corners=np.asarray([abc for _,*abc in shell.triangles()])*R
    corners[:,:,2]+=np.sign(corners[:,:,2])*travel
    return to_local(corners)

@dataclass(frozen=True)
class End:
    side: str
    shift: float   # displacement of the midpoint along the panel, from V-axis
    setback: float # external edge behind the skin measured along the normal
    width: float
    height: float
    depth: float

    @property
    def sign(self):
        if self.side not in ("face","flank"):
            raise ValueError(self.side)
        return 1 if self.side=="face" else -1

    @property
    def anchor(self):
        return original("H" if self.sign==1 else "E")*[1,1,0]

    @property
    def end(self):
        return original("U")*[1,1,0]

    @property
    def span(self):
        d=self.end-self.anchor
        return d/np.linalg.norm(d)

    @property
    def normal(self):
        return np.cross(Z,self.span)*self.sign

    @property
    def centre(self):
        return self.anchor + self.span*(self.shift-self.anchor[0]/self.span[0])-self.setback*self.normal

    def place(self,h,t,z):
        """t starts on the mouth and increases inward."""
        return (self.centre + np.asarray(h)[...,None]*self.span - np.asarray(t)[...,None]*self.normal + np.asarray(z)[...,None]*Z)

    def corners(self,at=None,inner=0):
        at=self.depth if at is None else at
        w=self.width/2-inner
        h=self.height/2-inner
        return self.place([-w,w,w,-w],at,[-h,-h,h,h])

    @property
    def margins(self):
        lo = -self.anchor[0]/self.span[0]+self.shift-self.width/2
        hi = self.end[0]/self.span[0]-self.shift-self.width/2
        return lo,hi

def axial_limit(uv,travel=10.):
    """First upper-surface Z over a collection of (u,v) points in the port.

    Intersect along +Z, assuming all (u,v,0) starting points within the cavity.
    Reports -inf outside. For final validation use solid intersection as well.
    """
    pts = np.atleast_2d(uv)[:,:2]
    best=np.full(len(pts),np.inf)
    for a,b,c in reference_shell(travel):
        if max(a[2],b[2],c[2])<=0:
            continue
        if not (np.all(np.maximum(np.maximum(a,b),c)[:2]>=pts.min(axis=0)) and
                np.all(np.minimum(np.minimum(a,b),c)[:2]<=pts.max(axis=0))):
            continue
        arr=np.column_stack(((b-a)[:2],(c-a)[:2]))
        if abs(np.linalg.det(arr))<1e-9:
            continue
        xy=(pts-a[:2])@np.linalg.inv(arr).T
        ix=(np.min(xy,axis=1)>=-1e-8)&(xy.sum(axis=1)<=1+1e-8)
        height=a[2]+xy[:,0]*(b[2]-a[2])+xy[:,1]*(c[2]-a[2])
        best[ix]=np.minimum(best[ix],height[ix])
    best[np.isinf(best)]=-np.inf
    return best

def explore(end,travel=10.,print_data=False):
    """Fast screening of a constant-section cassette and a ruled transition."""
    side=end.sign
    u0=np.linspace(-1,1,31)
    along=np.linspace(0,1,32)[:,None]
    hp=end.width/2;hz=end.height/2
    inner=end.place(u0*hp,end.depth,hz)
    duct=end.place(u0*hp,end.depth*along,hz)
    start=np.column_stack((u0*62,side*np.ones_like(u0)*18,np.ones_like(u0)*62))
    transition = start + (inner-start)*along[...,None]
    arr=np.vstack([duct.reshape(-1,3),transition.reshape(-1,3)])
    z=axial_limit(arr,travel)-arr[:,2]
    if print_data:
        print(end.side,"n",end.normal.round(3),"centre",end.centre.round(2),"in",inner[[0,-1]].round(1))
        print("min z",round(z.min(),3),"at",arr[z.argmin()].round(1),"edge",np.round(end.margins,2))
    return z.min(),(side*inner[:,1]).min()-18

if __name__=="__main__":
    for name in ("face","flank"):
        e=End(name,20 if name=="face" else 0,3,188,80,40)
        explore(e,print_data=True)
