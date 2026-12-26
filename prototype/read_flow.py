"""Read the ASCII fields from prototype.cfd and integrate the energy flux.

No OpenFOAM Python binding is needed. The pressure field is kinematic (m2/s2).
Only for the uniform-height empty-direction mesh and inlet boundary conditions
defined by cfd.py. The first pressure sample is at the adjacent cell centre.
"""
from pathlib import Path
import json
import re
from math import sqrt
import numpy as np
from .cfd import Run, RHO, NU
from .louver import Path as Profile


def fetch_run(folder):
    config=json.loads((Path(folder)/"parameters.json").read_text())
    config["shape"]=Profile(**config["shape"])
    return Run(**config)


def values(raw,header,components=1):
    """Read an OpenFOAM ASCII list with a count and parenthesis."""
    match=re.search(header+r"\s*(\d+)\s*\(",raw)
    if not match:
        raise ValueError(f"{header} not found")
    n=int(match.group(1))
    start=match.end()
    stop=raw.find("\n)",start)
    if stop<0:
        raise ValueError("Missing end of list")
    s=raw[start:stop]
    if components>1:
        s=s.replace('(',' ').replace(')',' ')
    arr=np.fromstring(s,sep=' ')
    if arr.size!=n*components:
        raise ValueError(f"Expected {n} x {components}, found {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ArithmeticError("Non-finite field")
    return arr if components==1 else arr.reshape(n,components)

def internal(folder,var):
    c=3 if var=="U" else 1
    return values((folder/var).read_text(),r"internalField\s+nonuniform\s+List<\w+>",c)

def patch_phi(raw,patch):
    s=raw.split("boundaryField",1)[1]
    sub=re.search(r"\b"+patch+r"\b\s*\{([^}]+)}",s,re.S).group(1)
    return values(sub,r"value\s+nonuniform\s+List<scalar>")

def owners(folder):
    poly=folder/"constant"/"polyMesh"
    raw=(poly/"boundary").read_text()
    data=values((poly/"owner").read_text(),r"\n\s*\n").astype(int)
    result={}
    for k in ("inlet","outlet"):
        text=re.search(r"\b"+k+r"\s*\{([^}]+)}",raw,re.S).group(1)
        n=int(re.search(r"nFaces\s+(\d+);",text).group(1))
        first=int(re.search(r"startFace\s+(\d+);",text).group(1))
        result[k]=data[first:first+n]
    return result

def channel_field(folder,var="U",run=None):
    """The first nx*ny cells are the successive blocks inside the louvers."""
    if run is None:run=fetch_run(folder.parent)
    nx,ny=run.nx,run.ny
    values=internal(folder,var)[:nx*ny]
    x=np.arange(nx+1)/nx*run.shape.length
    y0=np.array([run.shape.offset(i) for i in x])
    y=y0[:,None]+np.arange(ny+1)[None,:]*run.shape.gap/ny
    return x[:,None]+0*y,y,values.reshape(nx,ny,-1)

def observable(folder,owner=None,r=None):
    """Mass, energy and momentum over both sections of one passage."""
    if owner is None:owner=owners(folder.parent)
    if r is None:r=fetch_run(folder.parent)
    vel=internal(folder,'U')
    p=internal(folder,'p')
    phi=(folder/'phi').read_text()
    out={}
    for k in ("inlet","outlet"):
        idx=owner[k]
        flux=patch_phi(phi,k)*(-1 if k=="inlet" else 1)
        if len(flux)!=len(idx):raise ValueError(k)
        if k=="inlet":
            if r.periodic:
                u=flux*0+r.face_speed
            else:
                u=flux/(r.shape.gap*1e-6/r.ny)
            pressure=p[idx]
            v2=u**2
        else:
            pressure=flux*0
            uv=vel[idx]
            u=uv[:,0]
            v2=np.sum(uv**2,axis=1)
        q=flux.sum()
        out[k+"_inverted"]=float(-np.minimum(0.,flux).sum()/q)
        out[k+"_q"]=float(q)
        out[k+"_momentum"]=float(np.dot(flux,u)*RHO)
        out[k+"_static"]=float(RHO*np.dot(flux,pressure)/q)
        out[k+"_total"]=float(RHO*np.dot(flux,pressure+.5*v2)/q)
    out["balance"]=abs(out["outlet_q"]-out["inlet_q"])/out["inlet_q"]
    out["loss"]=out["inlet_total"]-out["outlet_total"]
    out["dp"]=out["inlet_static"]-out["outlet_static"]
    out["k"]=out["loss"]/(.5*RHO*r.speed**2)
    out["peak"]=float(np.sqrt(np.max(np.sum(vel**2,axis=1))))
    out["time"]=float(folder.name)
    return out


def times(folder):
    return sorted((p for p in Path(folder).iterdir() if p.is_dir()
                   and re.fullmatch(r"[0-9.Ee-]+",p.name) and float(p.name)>0
                   and (p/"phi").is_file()),key=lambda i:float(i.name))

def history(folder):
    where=times(folder)
    owner=owners(folder)
    run=fetch_run(folder)
    return [observable(t,owner,run) for t in where]

def report(folder, fraction=.5):
    cfg=fetch_run(folder)
    log=(folder/"log.run").read_text()
    ts=times(folder)
    if not ts:raise ValueError("No fields")
    if cfg.transient:
        ts=[t for t in ts if float(t.name)>=float(ts[-1].name)*(1-fraction)-1e-10]
    else:
        ts=[ts[-1]]
    ow=owners(folder)
    table=[observable(t,ow,cfg) for t in ts]
    vals=np.array([row["loss"] for row in table])
    p=cfg.shape
    coef=RHO*cfg.speed**2/2
    fields=dict(case=folder.name,shape=p.kind,gap=p.gap,rise=p.rise,length=p.length,
                model="transient" if cfg.transient else "steady",speed=cfg.speed,
                scheme=cfg.scheme,n=cfg.resolution,nx=cfg.nx,
                complete=('End' in log[-180:] and
                    (abs(float(ts[-1].name)-cfg.duration)<1e-7 if cfg.transient else "solution converged" in log)),
                Re=2*p.gap*.001*cfg.speed/NU,loss=float(np.mean(vals)),
                sd=float(np.std(vals)),k=float(np.mean(vals)/coef),samples=len(vals),
                drift=0. if len(vals)<2 else float(np.mean(vals[len(vals)//2:])-np.mean(vals[:len(vals)//2])),
                balance=max(row['balance'] for row in table),
                backflow=max(row["outlet_inverted"] for row in table),
                peak=max(row["peak"] for row in table), t=table[-1]["time"])
    if p.kind=="pipe":
        exact=12*NU*RHO*p.length*.001*cfg.speed/(p.gap*.001)**2
        fields['analytic']=exact
        fields['relative_error']=fields['loss']/exact-1.
    return fields

if __name__=="__main__":
    import sys
    for directory in sys.argv[1:]:
        item=report(Path(directory))
        print(" ".join(f"{key}={v:.6g}" if isinstance(v,float) else f"{key}={v}" for key,v in item.items()))
