"""Independent consistency checks for the compact AIR-A flow data."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import math
import numpy as np
from .cfd import RHO,NU
from .series import study


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as src:
        return list(csv.DictReader(src))


def close(a,b,abs_tol=1e-8,rel_tol=1e-7):
    if not math.isclose(float(a),float(b),rel_tol=rel_tol,abs_tol=abs_tol):
        raise ValueError(f"{a} not close to {b}")


def verify_case(root,summary,run):
    case=summary["case"]
    saved=json.loads((root/(case+".json")).read_text())
    for k,value in saved.items():
        if isinstance(value,str) or isinstance(value,bool):
            if summary[k]!=str(value):raise ValueError(f"{case}: {k}")
        else:
            close(summary[k],value)
    records=read_csv(root/(case+"_history.csv"))
    if not saved["complete"] or not records or saved["samples"]>len(records):
        raise ValueError(case)
    p=run.shape
    expected=run.speed*p.gap*1e-6
    close(saved["Re"],2*p.gap*.001*run.speed/NU)
    close(saved["speed"],run.speed)
    for row in records:
        close(row["inlet_q"],expected,abs_tol=1e-13)
        close(row["outlet_q"],expected,abs_tol=1e-12,rel_tol=1.e-6)
        close(float(row["inlet_total"])-float(row["outlet_total"]),row["loss"])
        close(float(row["loss"])*2/RHO/run.speed**2,row["k"],abs_tol=1.e-6)
    if run.transient:
        close(records[-1]["time"],run.duration)
        t=np.array([float(d["time"]) for d in records])
        if not np.all(np.diff(t)>0):raise ValueError(case+": time")
        if np.max(np.diff(t))>1.01*run.write_interval:raise ValueError(case+": missing data")
    region=records[-saved["samples"]:]
    loss=np.array([float(d["loss"]) for d in region])
    close(np.mean(loss),saved["loss"])
    close(np.std(loss),saved["sd"])
    if saved["balance"]>1e-6 or saved["loss"]<=0:
        raise ValueError(case+": dissipation or continuity")
    with np.load(root/(case+".npz"),allow_pickle=False) as dat:
        if not all(np.isfinite(v).all() for v in dat.values()):
            raise ValueError(case+": non-finite fields")
        if dat["mean_u"].shape!=(run.nx,run.ny,2) or dat["mean_p"].shape!=(run.nx,run.ny):
            raise ValueError(case+": field dimensions")
        xx=dat["x"][:,0];yy=dat["y"]
        if not np.allclose(yy[:,-1]-yy[:,0],p.gap):raise ValueError("gap")
        if not np.allclose(yy[:,0],[p.offset(x) for x in xx]):raise ValueError("geometry")
        if abs(dat["mean_u"][:,:,0].mean()/run.speed-1)>.04:
            raise ValueError(case+": mean velocity")
    return saved


def audit(group,base=Path("output/bench/cfd")):
    root=base/group
    cases=dict(study(group))
    if {k:asdict(v) for k,v in cases.items()}!=json.loads((root/"cases.json").read_text()):
        raise ValueError(group+": configuration")
    manifest=read_csv(root/"summary.csv")
    if [row["case"] for row in manifest]!=list(cases):
        raise ValueError(group+": manifest order")
    return [verify_case(root,row,cases[row["case"]]) for row in manifest]


if __name__=="__main__":
    import sys
    for name in sys.argv[1:] or ["check","profile","mesh","fit"]:
        rows=audit(name)
        print(f"{name}: {len(rows)} checked, max flux imbalance {max(i['balance'] for i in rows):.3g}")
