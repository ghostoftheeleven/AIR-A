"""Momentum direction at the last channel cell and downstream of a periodic array.

For raw OpenFOAM fields integrate actual patch fluxes (including any local
backflow) over an integer number of *stored frames*. For archived NPZs alone
only the velocity-profile proxy is recoverable. The two are not equivalent.
"""
from pathlib import Path
from math import degrees,atan2
import argparse
import csv
import numpy as np
from .cfd import RHO
from .read_flow import owners, internal, patch_phi, times, fetch_run
from .series import write_table


def angle(v):
    return degrees(atan2(float(v[1]),float(v[0])))


def product_of_means(v):
    """Last cell-centre profile, no velocity correlations."""
    return angle((v[:,0,None]*v).sum(axis=0))


def raw(path):
    run=fetch_run(path)
    ts=times(path)
    if not run.transient or not ts or abs(float(ts[-1].name)-run.duration)>1e-7:
        raise ValueError(f"{path}: complete unsteady run required")
    ts=[d for d in ts if float(d.name)>=.5*run.duration-1.e-10]
    ix=owners(path)["outlet"]
    near=[];far=[];speeds=[];hist=[]
    for d in ts:
        u=internal(d,"U")
        q=patch_phi((d/"phi").read_text(),"outlet")
        vel=u[(run.nx-1)*run.ny:run.nx*run.ny,:2]
        flux=vel[:,0]*(run.shape.gap*1e-6/run.ny)
        at=(flux[:,None]*vel).sum(axis=0)*RHO
        downstream=(q[:,None]*u[ix,:2]).sum(axis=0)*RHO
        if not abs(q.sum()/(run.speed*run.shape.gap*1e-6)-1.)<2e-6:
            raise ValueError(f"{path}: continuity discrepancy")
        near.append(at);far.append(downstream);speeds.append(vel)
        hist.append(dict(time=float(d.name),edge_mx=at[0],edge_mz=at[1],
                         exit_mx=downstream[0],exit_mz=downstream[1],
                         exit_u=downstream[0]/(q.sum()*RHO),exit_w=downstream[1]/(q.sum()*RHO)))
    q0=run.speed*run.shape.gap*1e-6
    m=np.mean(far,axis=0)
    first,second=np.array_split(np.asarray(far),2)
    result=dict(group=path.parent.name,case=path.name,kind=run.shape.kind,
                n=run.ny,gap=run.shape.gap,length=run.shape.length,rise=run.shape.rise,
                speed=run.speed,plenum=run.exit,samples=len(ts),
                mean_edge_deg=product_of_means(np.mean(speeds,axis=0)),
                edge_momentum_deg=angle(np.mean(near,axis=0)),outlet_momentum_deg=angle(m),
                outlet_mx=m[0],outlet_mz=m[1],
                eff_u=m[0]/(q0*RHO),eff_w=m[1]/(q0*RHO),
                drift_deg=angle(second.mean(axis=0))-angle(first.mean(axis=0)),
                std_deg=float(np.std([angle(v) for v in far])))
    return result,hist


def evaluate(paths,out):
    out.mkdir(parents=True,exist_ok=True)
    records=[]
    for d in paths:
        result,trace=raw(d)
        records.append(result)
        write_table(out/(d.name+"_angles.csv"),trace)
        print(d.name,"edge, exit:",round(result["edge_momentum_deg"],2),
              round(result["outlet_momentum_deg"],2),"deg",flush=True)
    write_table(out/"turning.csv",records)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("folders",type=Path,nargs="+")
    arg=cli.parse_args()
    evaluate(arg.folders,arg.out)
