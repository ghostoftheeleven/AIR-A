"""Finite-span screen study. One Y period, half a lane in Z.

At the two Z reflection planes the next lane is its mirror in Z with the
SAME vertical bend. A divider exists only over the length of the blade.
These runs test side-wall sensitivity, not the shear layer that would
develop between opposed jets. Use the finite-array model for lip effects.
"""
from argparse import ArgumentParser
from dataclasses import asdict,dataclass
from math import ceil
from pathlib import Path
import json
import os
import subprocess
import tempfile
import numpy as np
from . import cfd,read_flow
from .series import write_table
from .layout import Sector
from .exclusive import study_lock


@dataclass(frozen=True)
class Lane:
    width:float=44.9
    wall:float=1.2
    n:int=12
    speed:float=1.5
    shape:str="quartic"
    layers:int=16
    ratio:float=.20
    frames:int=144
    passes:int=4

    def __post_init__(self):
        if min(self.width,self.n,self.speed,self.layers,self.ratio,self.frames,self.passes)<=0:
            raise ValueError("Positive lane parameters required")
        if self.wall<0 or not np.isfinite([self.width,self.wall,self.speed,self.ratio]).all():
            raise ValueError("Invalid divider")
        if self.wall==0 and self.ratio!=1:
            raise ValueError("Use uniform extrusion for the reference")
        if self.shape not in ("straight","quartic"):
            raise ValueError(self.shape)

    def config(self):
        # The face area includes the divider. The passage velocity is still
        # self.speed (based on net open area). Reuse the stock inlet U file.
        equivalent=self.speed*self.width/(self.width+self.wall)
        nominal=Sector().profile(self.shape)
        entry=25.
        exit=55.
        duration=self.passes*.001*(nominal.length+entry+exit)/self.speed
        return cfd.Run(nominal,speed=equivalent,resolution=self.n,entry=entry,exit=exit,
                        transient=True,duration=duration,write_interval=duration/self.frames,
                        step=.000055/self.speed)

    @property
    def dz(self):
        factor=self.ratio**(1/max(1,self.layers-1))
        a=factor**np.arange(self.layers)
        return self.width*.0005*a/a.sum()

    @property
    def half_flow(self):
        return self.width*.5e-6*self.speed*self.config().shape.gap


def dictionary(lane):
    run=lane.config()
    p=run.shape
    length,g,r=p.length,p.gap,.5*p.blade
    n,m,k=run.nx,run.ny,run.tip_n
    vertices={}
    blocks=[]
    groups={name:[] for name in ("inlet","outlet","lower","upper","walls","mid","outer")}
    def index(point):
        key=tuple(0 if abs(z)<1e-10 else round(z,10) for z in point)
        if key not in vertices:
            vertices[key]=len(vertices)
        return vertices[key]
    def add(a,b,y0,y1,Y0,Y1,z0,z1,nx,ny,nz,west,east,lo,hi,front,back,rx=1.,rz=1.):
        ids=[index((x,y,z)) for z in (z0,z1) for x,y in ((a,y0),(b,y1),(b,Y1),(a,Y0))]
        def face(key):
            return "("+" ".join(str(ids[int(j)]) for j in key)+")"
        blocks.append(f"hex {face('01234567')} ({nx} {ny} {nz}) simpleGrading ({rx} 1 {rz})")
        for group,ijk in ((west,"0473"),(east,"1265"),(lo,"0154"),(hi,"3762"),(front,"0321"),(back,"4567")):
            if group:
                groups[group].append(face(ijk))
    half=lane.width/2
    for x in range(n):
        a,b=x*length/n,(x+1)*length/n
        v,w=p.offset(a),p.offset(b)
        add(a,b,v,w,v+g,w+g,0.,half,1,m,lane.layers,None,None,"walls","walls","mid",
            "walls" if lane.wall else "outer",rz=lane.ratio)
    for inlet in (True,False):
        a,b=(-run.entry,0.) if inlet else (length,length+run.exit)
        rx=1/3 if inlet else 4.
        cells=ceil((b-a)*m/g*.57)
        for y0,y1,ny,lo,hi in ((-r,0.,k,"lower",None),(0.,g,m,None,None),(g,g+r,k,None,"upper")):
            end="walls" if ny==k else None
            west,east=("inlet",end) if inlet else (end,"outlet")
            add(a,b,y0,y0,y1,y1,0.,half,cells,ny,lane.layers,west,east,lo,hi,
                "mid",None if lane.wall else "outer",rx,lane.ratio)
            if lane.wall:
                west,east=("inlet","walls") if inlet else ("walls","outlet")
                add(a,b,y0,y0,y1,y1,half,half+lane.wall/2,cells,ny,k,west,east,
                    lo,hi,None,"outer",rx,1.)
    lines=[cfd.foamfile("blockMeshDict"),"scale 0.001;","vertices","("]
    lines.extend("    ("+" ".join(map(str,v))+")" for v in vertices)
    lines+= [");","blocks","("]+["    "+x for x in blocks]+[");","edges ();","boundary","("]
    types=dict(inlet="patch",outlet="patch",lower="cyclic; neighbourPatch upper",
               upper="cyclic; neighbourPatch lower",walls="wall",mid="symmetryPlane",outer="symmetryPlane")
    for key,items in groups.items():
        lines+=[f"    {key}","    {",f"        type {types[key]};","        faces","        ("]
        lines+=["            "+i for i in items]+["        );","    }"]
    return "\n".join(lines+[");","mergePatchPairs ();",""])


def setup(folder,lane):
    folder=Path(folder).resolve()
    if (folder/"log.run").exists():
        raise FileExistsError(folder)
    cfd.write_case(folder,lane.config())
    (folder/"system"/"blockMeshDict").write_text(dictionary(lane))
    (folder/"lane.json").write_text(json.dumps(asdict(lane),indent=2))
    for field in ("U","p"):
        path=folder/"0"/field
        raw=path.read_text()
        old="sides { type empty; }"
        if raw.count(old)!=1:
            raise ValueError("Unexpected empty-patch template")
        raw=raw.replace(old,"mid { type symmetryPlane; }\n    outer { type symmetryPlane; }")
        path.write_text(raw)
    for cmd,file in ((["blockMesh"],"log.mesh"),(["checkMesh"],"log.check")):
        with (folder/file).open("w") as f:
            status=subprocess.run(cmd,cwd=folder,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,"PWD":str(folder)})
        msg=(folder/file).read_text()
        if status.returncode or file=="log.check" and "Mesh OK" not in msg:
            raise ValueError(msg[-1300:])
    return folder


def start(folder,lane):
    folder=setup(folder,lane)
    with (folder/"log.run").open("w") as f:
        subprocess.run(["pimpleFoam","-noFunctionObjects"],cwd=folder,check=True,stdout=f,
              stderr=subprocess.STDOUT,env={**os.environ,"PWD":str(folder)})

def mesh_indices(folder,lane):
    """Identify the last internal x-face of each passage cell by connectivity."""
    poly=folder/"constant"/"polyMesh"
    own=read_flow.values((poly/"owner").read_text(),r"\n\s*\n").astype(int)
    adj=read_flow.values((poly/"neighbour").read_text(),r"\n\s*\n").astype(int)
    end=lane.config().nx*lane.layers*lane.n
    start=end-lane.layers*lane.n
    faces=np.flatnonzero((own[:len(adj)]>=start)&(own[:len(adj)]<end)&(adj>=end))
    faces=faces[np.argsort(own[faces])]
    if not np.array_equal(own[faces],np.arange(start,end)):
        raise ArithmeticError("Unexpected passage numbering")
    return faces,own[faces]


def summarize(folder,out,lane):
    name=folder.name
    cfg=lane.config()
    frames=read_flow.times(folder)
    if len(frames)!=lane.frames or abs(float(frames[-1].name)-cfg.duration)>1.e-7:
        raise RuntimeError(f"Incomplete {name}: {len(frames)}/{lane.frames}")
    owner=read_flow.owners(folder)
    faces,cells=mesh_indices(folder,lane)
    stats=[]
    stored=[]
    for i,frame in enumerate(frames):
        row=read_flow.observable(frame,owner,cfg)
        phi=read_flow.internal(frame,"phi")[faces]
        velocity=read_flow.internal(frame,"U")[cells]
        mom=cfd.RHO*phi[:,None]*velocity
        mx,my,mz=mom.sum(axis=0)
        row.update(through=float(phi.sum()),edge_x_N=float(mx),edge_vertical_N=float(my),
                edge_span_N=float(mz),edge_back=float(-np.minimum(0.,phi).sum()/lane.half_flow),
                edge_turn_deg=float(np.degrees(np.arctan2(my,mx))),
                actual_k=float(row["loss"]/(.5*cfd.RHO*lane.speed**2)))
        # read_flow's normalization used the nominal inlet including divider.
        row.pop("k")
        stats.append(row)
        if i>=lane.frames//2-1:
            stored.append(np.column_stack([phi,mom]).reshape(lane.layers,lane.n,4))
    write_table(out/(name+"_history.csv"),stats)
    def average(data):
        return (sum(data[1:-1])+.5*(data[0]+data[-1]))/(len(data)-1)
    def arr(key):
        return np.array([r[key] for r in stats[-len(stored):]])
    store=average(np.array(stored))
    z=lane.dz.cumsum()-.5*lane.dz
    if not np.allclose(store.sum((0,1)),[average(arr(k)) for k in ("through","edge_x_N","edge_vertical_N","edge_span_N")],atol=1.e-13):
        raise ArithmeticError("Incorrect lane integral")
    normal=store[:,:,1].sum(axis=1)
    vertical=store[:,:,2].sum(axis=1)
    mean_flux=store[:,:,0].sum(axis=1)
    span=np.array([np.degrees(np.arctan2(u,x)) for u,x in zip(vertical,normal,strict=True)])
    write_table(out/(name+"_span.csv"),[
        dict(z_mm=float(a*1000),dz_mm=float(d*1000),bulk_ms=float(q/(d*cfg.shape.gap*.001)),
             nx_per_m=float(x/d),vertical_per_m=float(y/d),turn_deg=float(t))
        for a,d,q,x,y,t in zip(z,lane.dz,mean_flux,normal,vertical,span,strict=True)])
    np.savez_compressed(out/(name+".npz"),times=[t["time"] for t in stats[-len(stored):]],
                      half_lane_z_m=z,dz_m=lane.dz,phi_and_momentum=stored)
    def drift(key):
        values=arr(key)
        mid=len(values)//2
        return average(values[mid:])-average(values[:mid+1])
    def err(key):
        return float(max(abs(np.array([s[key] for s in stats])/lane.half_flow-1.)))
    result=dict(case=name,**asdict(lane),duration=cfg.duration,measured_frames=len(stored),
        pressure_total_loss_Pa=average(arr("loss")),feed_static_Pa=average(arr("dp")),
        loss_k=average(arr("actual_k")),loss_drift_Pa=drift("loss"),
        edge_x_N_m=normal.sum()/(lane.width*.0005),edge_vertical_N_m=vertical.sum()/(lane.width*.0005),
        angle_deg=np.degrees(np.arctan2(vertical.sum(),normal.sum())),
        edge_drift_deg=drift("edge_turn_deg"),max_error=max(err(k) for k in ("inlet_q","through","outlet_q")),
        exit_back_frac=average(arr("edge_back")),outlet_back_frac=average(arr("outlet_inverted")))
    if result["max_error"]>1.e-5 or not np.isfinite([v for v in result.values() if isinstance(v,float)]).all():
        raise ArithmeticError(result)
    (out/(name+"_check.txt")).write_text((folder/"log.check").read_text())
    (out/(name+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def cases(group):
    if group=="controls":
        return [(shape+"_"+str(n),Lane(wall=0.,n=n,layers=3,ratio=1.,shape=shape))
                for n in (12,16) for shape in ("quartic","straight")]
    if group=="screen":
        return [("extrusion",Lane(wall=0.,n=14,layers=3,ratio=1.,frames=240)),
                ("quarter",Lane()),("edge",Lane(width=16.9,layers=10,ratio=.33)),
                ("eighth",Lane(width=21.85,layers=11,ratio=.27)),
                ("center",Lane(width=55.4,layers=18,ratio=.17)),
                ("wide",Lane(width=90.4,layers=22,ratio=.12)),
                ("plain",Lane(shape="straight"))]
    if group=="refine":
        return [("quarter",Lane(n=16,layers=23,ratio=.14)),
                ("edge",Lane(width=16.9,layers=15,n=16,ratio=.25)),
                ("eighth",Lane(width=21.85,layers=16,n=16,ratio=.22)),
                ("plain",Lane(n=16,layers=23,ratio=.14,shape="straight"))]
    raise ValueError(group)


def single_case(name,lane,work,out):
    saved=out/(name+".json")
    if saved.exists():
        result=json.loads(saved.read_text())
        if not all(result.get(k)==v for k,v in asdict(lane).items()):
            raise ValueError("Stored case differs")
        return result
    match=list(work.glob(name+"_*/"+name+"/log.run"))
    if len(match)>1:
        raise ValueError("Multiple working directories")
    if match:
        folder=match[0].parent
        if json.loads((folder/"lane.json").read_text())!=asdict(lane):
            raise ValueError("Resume mismatch")
        print("Resuming",name,flush=True)
        at=read_flow.times(folder)[-1].name
        cfd.continue_case(folder,lane.config())
        (out/(name+"_restart.txt")).write_text(at+"\n")
        return summarize(folder,out,lane)
    print("Starting",name,lane,flush=True)
    # Hold the temporary work folder until all numerical checks are complete.
    temp=Path(tempfile.mkdtemp(prefix=name+"_",dir=work))
    folder=temp/name
    start(folder,lane)
    result=summarize(folder,out,lane)
    import shutil
    shutil.rmtree(temp)
    return result


def main():
    p=ArgumentParser()
    p.add_argument("group",choices=["screen","refine","controls"])
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("output/bench/span"))
    opts=p.parse_args()
    work=opts.work/opts.group
    out=opts.out/opts.group
    with study_lock(work),study_lock(out):
        table=[]
        for name,lane in cases(opts.group):
            result=single_case(name,lane,work,out)
            print(name,"loss",result["pressure_total_loss_Pa"],"turn",result["angle_deg"],flush=True)
            table.append(result)
            write_table(out/"summary.csv",table)


if __name__=="__main__":
    main()

