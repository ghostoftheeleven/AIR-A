"""Conformal 2-D mesh of all eight passages, downstream lip and exterior air.

A structured quad mesh is extruded by 1 mm in the empty direction. X is
distance along the duct, positive to the room. Y here means installed Z.
All profile dimensions are nominal. There is no rotor, swirl or fan curve.
"""
from dataclasses import asdict,dataclass
from math import ceil
from pathlib import Path
import json
import numpy as np
from . import layout as b
from .cfd import foamfile


@dataclass(frozen=True)
class Array:
    kind:str="quartic"
    opening:float=84.8
    n:int=14
    speed:float=1.5
    outer:float=110.
    radius:float=127.
    entry:float=8.5
    flip:bool=False
    passes:float=6.
    frames:int=180
    max_co:float=.62
    scheme:str="linearUpwind"
    length:float=40.
    rise:float=9.2
    slot:float=7.
    count:int=8
    boundary:str="static"

    @property
    def profile(self):
        return b.Sector(length=self.length,rise=self.rise,gap=self.slot,count=self.count).profile(self.kind)

    def __post_init__(self):
        if self.opening not in (0.,*b.MASKS):raise ValueError("Invalid mask")
        if self.boundary not in ("static","total"):raise ValueError("Invalid room condition")
        if self.n<8 or self.radius<65 or min(self.speed,self.outer,self.entry,self.passes,self.max_co)<=0:
            raise ValueError("Invalid array settings")
        if min(self.profile.opening(0,0))<=-b.ACTIVE_H/2:
            raise ValueError("Hidden by plenum")

    @property
    def pitch(self):
        return self.slot/self.n

    @property
    def lip(self):
        return self.length+(b.SETBACK if self.opening else 0.)

    @property
    def feed_speed(self):
        return self.speed*self.slot*self.count/b.ACTIVE_H

    @property
    def duration(self):
        # A transit is based on the imposed slot speed. For the larger
        # exterior domain the disturbance can propagate at another rate.
        return self.passes*(self.entry+self.lip+self.outer)/1000/self.speed

    def throat(self):
        """Nodal levels and slices corresponding to each open channel."""
        profile=self.profile
        lower,upper=-b.ACTIVE_H/2,b.ACTIVE_H/2
        y=[lower];ranges=[]
        for i in range(self.count):
            lo,hi=profile.opening(0,i)
            count=max(1,round((lo-y[-1])/self.pitch))
            y.extend(np.linspace(y[-1],lo,count+1)[1:])
            a=len(y)-1
            y.extend(np.linspace(lo,hi,self.n+1)[1:])
            ranges.append((a,a+self.n))
        y.extend(np.linspace(y[-1],upper,max(1,round((upper-y[-1])/self.pitch))+1)[1:])
        if self.flip:
            y=[-q for q in reversed(y)]
            ranges=[(len(y)-1-hi,len(y)-1-lo) for lo,hi in ranges[::-1]]
        return np.array(y),ranges


def graded(length,ds,ratio):
    """Geometric progression with first cell close to ds."""
    if abs(ratio-1.)<1e-8:
        n=max(1,round(length/ds))
    else:
        n=max(2,round(length/ds*np.log(ratio)/(ratio-1.)))
    s=np.geomspace(1.,ratio,n)
    out=np.r_[0.,np.cumsum(s)*length/s.sum()]
    out[-1]=length
    return out


class Quads:
    def __init__(self,config):
        self.r=config
        self.ids={}
        self.cells=[]
        self.zone=[]
        self.extent={}
        self.stations={}

    def vertex(self,x,z):
        key=round(float(x),9),round(float(z),9)
        if key not in self.ids:self.ids[key]=len(self.ids)
        return self.ids[key]

    def patch(self,name,xx,yy):
        if len(yy.shape)==1:
            yy=np.broadcast_to(yy,(len(xx),len(yy)))
        if np.any(np.diff(xx)<=1.e-8) or np.any(np.diff(yy,axis=1)<=1e-8):
            raise ValueError(f"{name}: inverted cell")
        n0=len(self.cells)
        line=None
        for x,y in zip(xx,yy):
            top=[self.vertex(x,z) for z in y]
            if line is not None:
                self.cells.extend(zip(line[:-1],top[:-1],top[1:],line[1:]))
            line=top
        self.extent[name]=(n0,len(xx)-1,yy.shape[1]-1)
        self.zone.extend([name]*(len(self.cells)-n0))

    def build(self):
        r=self.r
        y,intervals=r.throat()
        self.patch("feed",np.linspace(-r.entry,0,max(3,round(r.entry/r.pitch))+1),y)
        nx=2*ceil(r.length/r.pitch*.45)
        xx=np.linspace(0,r.length,nx+1)
        dis=np.array([r.profile.offset(x) for x in xx])*(-1 if r.flip else 1)
        if abs(dis[0])+abs(dis[-1])>1.e-7:
            raise ValueError("Both endpoints must be at the level of the openings")
        for i,(lo,hi) in enumerate(intervals):
            self.patch(f"slot{i}",xx,dis[:,None]+y[None,lo:hi+1])
        self.stations={"feed_mm":-r.entry,"entrance_mm":0.,"edge_mm":r.length}
        ya=y
        if r.opening:
            w=.5*r.opening
            face=y*89./b.ACTIVE_H
            lower=int(np.argmin(abs(face+w)))
            upper=int(np.argmin(abs(face-w)))
            if lower==0 or upper==len(face)-1:raise ValueError("lip grid")
            # Move the nearest internal nodes onto the lip edges. Keep the two
            # exterior boundaries on the actual 89 mm high end of the flare.
            mapped=np.interp(face,[face[0],face[lower],face[upper],face[-1]],
                                  [-44.5,-w,w,44.5])
            start=r.length
            end=r.lip-b.MASK_GAUGE
            u=np.linspace(0,1,max(4,round((end-start)/r.pitch))+1)
            self.patch("flare",start+u*(end-start),y[None,:]+u[:,None]*(mapped-y)[None,:])
            ya=mapped[lower:upper+1]
            self.patch("lip",np.linspace(end,r.lip,max(3,round(b.MASK_GAUGE/r.pitch))+1),ya)
            self.stations.update(lip_in_mm=end,lip_out_mm=r.lip)
        a=graded(r.radius+ya[0],r.pitch,6.)
        d=graded(r.radius-ya[-1],r.pitch,6.)
        outside=np.r_[ya[0]-a[:0:-1],ya,ya[-1]+d[1:]]
        sx=r.lip+graded(r.outer,1.10*r.pitch,5.)
        self.patch("air",sx,outside)
        for t in (6.,12.,25.,55.,85.):
            if t<r.outer-1.:
                self.stations["air_"+str(int(t))+"_mm"]=float(sx[np.argmin(abs(sx-(r.lip+t)))])
        self.pts=np.array(list(self.ids.keys()))
        self.cells=np.array(self.cells,dtype=np.int32)
        self.connect()
        return self

    def connect(self):
        n=len(self.pts)
        edges={}
        paired=[]
        for owner,p in enumerate(self.cells.tolist()):
            for u,v in zip(p,p[1:]+p[:1]):
                twin=edges.pop((v,u),None)
                if twin is not None:
                    paired.append((twin,owner,v,u))
                else:
                    if (u,v) in edges:raise ValueError("Repeated half-edge")
                    edges[(u,v)]=owner
        paired.sort()
        internal=np.array(paired,dtype=np.int32)
        self.internal=len(paired)
        patches={key:[] for key in ("inlet","outlet","above","below","walls","sides")}
        def both(a,b,c):
            return abs(a-c)<1e-6 and abs(b-c)<1e-6
        for (u,v),owner in edges.items():
            (x,y),(X,Y)=self.pts[[u,v]]
            tag="walls"
            if both(x,X,-self.r.entry):tag="inlet"
            elif both(x,X,self.r.lip+self.r.outer):tag="outlet"
            elif both(y,Y,self.r.radius):tag="above"
            elif both(y,Y,-self.r.radius):tag="below"
            patches[tag].append((owner,-1,u,v))
        if not all(patches[k] for k in ("inlet","outlet","above","below","walls")):
            raise ValueError("Open boundary lost")
        tags=[]
        self.boundaries={}
        for key,rows in patches.items():
            if key=="sides":continue
            self.boundaries[key]=(self.internal+len(tags),len(rows))
            tags.extend(rows)
        table=np.vstack([internal,np.array(tags,dtype=np.int32)])
        self.owner=table[:,0];self.neighbour=internal[:,1]
        self.ab=table[:,2:]
        self.boundaries["sides"]=(len(self.ab),2*len(self.cells))
        self.owners_all=np.r_[self.owner,np.arange(len(self.cells),dtype=int),np.arange(len(self.cells),dtype=int)]
        self.allfaces=np.vstack([np.column_stack([self.ab,self.ab[:,::-1]+n]),
                                 self.cells[:,::-1],self.cells+n])
        x=self.pts[self.ab,0]
        self.sampling={key:np.where((abs(x[:,0]-at)<1e-6)&(abs(x[:,1]-at)<1e-6))[0]
                       for key,at in self.stations.items()}
        for key,rows in self.sampling.items():
            if key!="feed_mm":
                rows=rows[rows<self.internal]
            if not len(rows):raise ValueError("Missing station "+key)
            self.sampling[key]=rows[np.argsort(self.pts[self.ab[rows,0],1])]
        for key in ("entrance_mm","edge_mm"):
            if len(self.sampling[key])!=self.r.n*self.r.count:
                raise ValueError("Channel does not meet the adjacent plenum")
        nc=len(self.cells);nv=len(self.pts)
        if nv-len(self.ab)+nc!=1-(self.r.count-1):
            raise ValueError("Unexpected topology or nonconforming grid")

    def write(self,folder):
        folder=Path(folder)
        poly=folder/"constant"/"polyMesh"
        poly.mkdir(parents=True,exist_ok=True)
        def output(name,kind,count,lines):
            header=foamfile(name,kind)
            with (poly/name).open("w") as f:
                f.write(header+f"\n{count}\n(\n")
                for line in lines:f.write(line+"\n")
                f.write(")\n")
        output("points","vectorField",len(self.pts)*2,
               (f"({a*.001:.14g} {c*.001:.14g} {z})" for z in (0.,.001) for a,c in self.pts))
        output("faces","faceList",len(self.allfaces),
               (f"4({a} {c} {d} {e})" for a,c,d,e in self.allfaces.tolist()))
        output("owner","labelList",len(self.owners_all),map(str,self.owners_all.tolist()))
        output("neighbour","labelList",len(self.neighbour),map(str,self.neighbour.tolist()))
        def patches():
            for key,(first,count) in self.boundaries.items():
                typ={"walls":"wall","sides":"empty"}.get(key,"patch")
                yield f"{key}\n{{\n    type {typ};\n    nFaces {count};\n    startFace {first};\n}}"
        output("boundary","polyBoundaryMesh",len(self.boundaries),patches())
        np.savez_compressed(folder/"grid.npz",pts=self.pts,cells=self.cells,
                            edge=self.ab,owner=self.owner,neighbour=self.neighbour,
                            **self.sampling)
        metadata=dict(array=asdict(self.r),zones=self.extent,
                      stations=self.stations,patches=self.boundaries)
        (folder/"geometry.json").write_text(json.dumps(metadata,indent=2)+"\n")

