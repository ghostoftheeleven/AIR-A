"""Reproducible, resumable OpenFOAM studies. Work dir contains raw fields.

Run in an OpenFOAM v1912 shell. This only touches new subdirectories of
--work, plus the requested CSV/NPZ/JSON results. No hardware connections.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from itertools import product
from pathlib import Path
import csv
import json
import tempfile

import numpy as np
from .cfd import Run, execute
from .louver import Path as Profile
from .read_flow import report, times, channel_field, fetch_run, history

def unsteady(shape,speed=1.5,n=20,length=40.,rise=9.2,gap=7.,count=8,passes=4,
             snapshots=240,entry=25.,exit=55.,**more):
    p=Profile(kind=shape,length=length,gap=gap,rise=rise,count=count)
    transit=(length+entry+exit)/1000/speed
    return Run(p,speed=speed,resolution=n,transient=True,duration=passes*transit,
               step=.000055/speed,write_interval=passes*transit/snapshots,
               entry=entry,exit=exit,**more)

def study(key):
    if key=="check":
        return [(f"duct_{n}",Run(Profile("pipe"),resolution=n,steps=2500))
                for n in (12,24,48)]
    if key=="profile":
        return [(name,unsteady(name)) for name in
                ("straight","cosine","vee","blend","quartic","rounded","curve","arch","accel")]
    if key=="mesh":
        return [(f"{name}_{n}",unsteady(name,n=n))
                for n,name in product((14,28,36),("straight","quartic","cosine"))]
    if key=="fit":
        return [(f"{name}_{length}_{round(h*10)}",unsteady(name,length=length,rise=h))
                for name,length,h in product(("quartic","cosine","curve"),(36,42,45),(8.6,9.2))]
    if key=="fine":
        return [(f"{name}_{n}",unsteady(name,n=n))
                for n,name in [(48,"quartic"),(64,"quartic"),(48,"cosine"),
                               (48,"straight"),(64,"straight"),(64,"cosine")]]
    if key=="speed":
        return [(f"{name}_{i:03d}",unsteady(name,speed=i/100,n=28))
                for i,name in product((50,100,200,250,300,35,75,125,175,225,275),
                                      ("quartic","straight"))]
    if key=="sensitivity":
        settings={
            "slowstep":dict(max_co=.275),"long":dict(passes=8,snapshots=491),
            "plenum":dict(entry=50.,exit=110.,snapshots=419),
            "linear":dict(scheme="linear"),"limiter":dict(scheme="limitedLinearV"),
            "upwind":dict(scheme="upwind")}
        return [(f"{name}_{scenario}",unsteady(name,n=28,**params))
                for scenario,params in settings.items() for name in ("quartic","straight")]
    raise ValueError("Unknown group "+key)

def write_table(file,rows):
    with file.open("w",encoding="utf-8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        for row in rows:
            out.writerow({k:f"{v:.10g}" if isinstance(v,float) else v for k,v in row.items()})

def run_case(task,work,out,temporary=False,resume=False,turns=False):
    if resume:
        name,r=task
        if all((out/(name+t)).is_file() for t in (".json",".npz","_history.csv")):
            previous=json.loads((out/(name+".json")).read_text())
            if previous.get("complete"):
                print("Completed case found",name,flush=True)
                return previous
        candidates=list(work.glob(f"{name}_*/{name}/log.run"))
        if (work/name/"log.run").exists():candidates.append(work/name/"log.run")
        if len(candidates)>1:raise ValueError(f"Multiple saved raw cases for {name}")
        if candidates:
            from .cfd import continue_case
            home=candidates[0].parent
            print("Recovering",name,home,flush=True)
            if r.transient:
                at=times(home)[-1].name
                continue_case(home,r)
                (out/(name+"_restart.txt")).write_text(at+"\n")
            return run_case(task,home.parent,out,turns=turns)
    if temporary:
        # All full-size snapshots are written to a fresh, unique directory.
        # Preserve parameter sheets, integral histories and reduced fields.
        with tempfile.TemporaryDirectory(prefix=task[0]+"_",dir=work) as tmp:
            return run_case(task,Path(tmp),out,turns=turns)
    name,r=task
    home=work/name
    path=out/(name+".json")
    if (home/"log.run").exists():
        if fetch_run(home)!=r:
            raise ValueError(f"{name} has a different configuration")
    else:
        execute(home,r)
    result=report(home)
    if not result["complete"]:
        raise ValueError("Not converged or interrupted: "+str(home))
    hist=history(home)
    write_table(out/(name+"_history.csv"),hist)
    if r.transient:
        # Store only reduced fields inside a single light trap.
        dirs=times(home)
        chosen=dirs[-result["samples"]:]
    else:
        chosen=[times(home)[-1]]
    X,Y,_=channel_field(chosen[-1],"U",r)
    u=np.array([channel_field(d,"U",r)[2][:,:,:2] for d in chosen])
    p=np.array([channel_field(d,"p",r)[2][:,:,0] for d in chosen])
    np.savez_compressed(out/(name+".npz"),x=X,y=Y,mean_u=u.mean(axis=0),
                        std_u=u.std(axis=0),u=u[-1],mean_p=p.mean(axis=0),p=p[-1])
    if turns and r.transient:
        from .steering import raw
        direction,trace=raw(home)
        direction["group"]=out.name
        write_table(out/(name+"_angles.csv"),trace)
        (out/(name+"_angle.json")).write_text(json.dumps(direction,indent=2)+"\n")
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"{name} dp={result['loss']:.5f} Pa  k={result['k']:.4f}  "
          f"sigma={result['sd']:.4f}  drift={result['drift']:.5f}  "
          f"imbalance={result['balance']:.3g}",flush=True)
    return result

def batch(tasks,work,out,jobs,temporary=False,resume=False,turns=False):
    if not tasks or len({key for key,run in tasks})!=len(tasks):
        raise ValueError("Empty or duplicate cases")
    out.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    config={task:asdict(r) for task,r in tasks}
    path=out/"cases.json"
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError(f"{path} contains other settings, use a fresh output directory")
    path.write_text(json.dumps(config,indent=2)+"\n")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        fs={pool.submit(run_case,t,work,out,temporary,resume,turns):t[0] for t in tasks}
        results={}
        for f in as_completed(fs):
            name=fs[f]
            try:
                results[name]=f.result()
            except Exception as e:
                print(f"{name}: {type(e).__name__} {e}",flush=True)
        if results:
            ordered=[results[name] for name,_ in tasks if name in results]
            write_table(out/"summary.csv",ordered)
    if len(results)<len(tasks):
        raise RuntimeError("Failed cases: "+", ".join(name for name,_ in tasks if name not in results))

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("group")
    p.add_argument("--jobs",type=int,default=3)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("output/bench/cfd"))
    p.add_argument("--temporary",action="store_true",help="discard raw fields after postprocessing")
    p.add_argument("--resume",action="store_true",help="resume an interrupted group in an idle work directory")
    p.add_argument("--turns",action="store_true",help="integrate transverse and axial outlet momentum")
    a=p.parse_args()
    from .exclusive import study_lock
    with study_lock(a.work/a.group),study_lock(a.out/a.group):
        batch(study(a.group),a.work/a.group,a.out/a.group,a.jobs,a.temporary,a.resume,a.turns)
