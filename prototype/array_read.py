"""Diagnostics of the eight-channel simulation, no assumed fan performance."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
from math import degrees,atan2
import numpy as np
from .array_mesh import Array
from .cfd import RHO
from .read_flow import times,internal,patch_phi,values
from .series import write_table


def orientation(data):
    return degrees(atan2(float(data[1]),float(data[0])))


def load(home):
    meta=json.loads((home/"geometry.json").read_text())
    with np.load(home/"grid.npz",allow_pickle=False) as data:
        grid={k:data[k] for k in data.files}
    return Array(**meta["array"]),meta,grid


def section(q,uv,p,area):
    net=q.sum()
    momentum=RHO*q@uv
    return dict(flow=float(net),back=float(-np.minimum(q,0).sum()/net),
                mx=float(momentum[0]),mz=float(momentum[1]),
                direction=orientation(momentum),normal_pressure=float(RHO*(p@area)),
                p0=float(RHO*q@(p+.5*(uv**2).sum(axis=1))/net),
                p_static=float(RHO*p@area/area.sum()))


def patch_value(raw,key,count,width=1):
    found=re.search(r"\b"+key+r"\s*\{([^}]+)}",raw.split("boundaryField",1)[1],re.S)
    if not found:raise ValueError("Missing patch "+key)
    patch=found.group(1)
    if re.search(r"\bvalue\s+uniform\s+",patch):
        body=re.search(r"\bvalue\s+uniform\s+([^;]+);",patch)[1]
        x=np.fromstring(body.replace("("," ").replace(")"," "),sep=" ")
        if x.size!=width:raise ValueError("Patch components")
        return np.full(count,x.item()) if width==1 else np.tile(x,(count,1))
    val=values(patch,r"\bvalue\s+nonuniform\s+List<\w+>",width)
    if len(val)!=count:raise ValueError("Patch face count")
    return val


def flow_row(folder,r,meta,grid):
    vel=internal(folder,"U")[:,:2]
    p=internal(folder,"p")
    raw=(folder/"phi").read_text()
    phi=values(raw,r"internalField\s+nonuniform\s+List<scalar>")
    patches={k:patch_phi(raw,k) for k in ("inlet","outlet","above","below")}
    owners=grid["owner"];adjacent=grid["neighbour"]
    if len(vel)!=len(grid["cells"]) or len(phi)!=len(adjacent):
        raise ValueError(f"{folder}: grid and field sizes differ")
    target=r.speed*r.count*r.slot*1.e-6
    balance=sum(q.sum() for q in patches.values())/target
    result=dict(time=float(folder.name),balance=balance)
    total=np.zeros(2)
    inflow=0.;energy_in=0.;energy_out=0.
    raw_u=(folder/"U").read_text()
    raw_p=(folder/"p").read_text()
    for key,q in patches.items():
        result[key+"_flow"]=float(q.sum())
        if key=="inlet":continue
        pos,size=meta["patches"][key]
        uv=patch_value(raw_u,key,size,3)[:,:2]
        ps=patch_value(raw_p,key,size)
        edge=grid["edge"][pos:pos+size]
        dxdy=(grid["pts"][edge[:,1]]-grid["pts"][edge[:,0]])*1.e-6
        outward=np.column_stack([dxdy[:,1],-dxdy[:,0]])
        total+=RHO*(q@uv+ps@outward)
        inflow-=np.minimum(q,0).sum()
        power=RHO*q*(ps+.5*np.sum(uv**2,axis=1))
        energy_in-=power[q<0].sum()
        energy_out+=power[q>0].sum()
    result["ambient_inflow_ratio"]=inflow/target
    result["ambient_input_Pa"]=energy_in/target
    result["ambient_output_Pa"]=energy_out/target
    result["outer_mx"],result["outer_mz"]=total
    result["outer_angle_est"]=orientation(total)
    for station in meta["stations"]:
        ids=grid[station]
        h=grid["pts"][grid["edge"][ids],1]
        dy=h[:,1]-h[:,0]
        area=abs(dy)*1e-6
        if station=="feed_mm":
            flux=-patches["inlet"][ids-meta["patches"]["inlet"][0]]
            pressure=p[owners[ids]]
            uv=np.zeros((len(ids),2));uv[:,0]=r.feed_speed
        else:
            flux=phi[ids]*np.sign(dy)
            a=owners[ids];d=adjacent[ids]
            # Linear interpolation along the duct at the shared station.
            # Cell x coordinates at each station are the midpoints of the
            # upstream and downstream cell extents. Use explicit distances.
            if station+"_weights" not in grid:
                x1=grid["pts"][grid["cells"][a],0].mean(axis=1)
                x2=grid["pts"][grid["cells"][d],0].mean(axis=1)
                grid[station+"_weights"]=(meta["stations"][station]-x1)/(x2-x1)
            w=grid[station+"_weights"]
            pressure=(1-w)*p[a]+w*p[d]
            uv=(1-w[:,None])*vel[a]+w[:,None]*vel[d]
        rec=section(flux,uv,pressure,area)
        label=station.removesuffix("_mm")
        for k,t in rec.items():result[label+"_"+k]=t
        if station=="edge_mm":
            for j in range(r.count):
                s=slice(j*r.n,(j+1)*r.n)
                for k,v in section(flux[s],uv[s],pressure[s],area[s]).items():
                    if k in ("flow","mx","mz","back"):
                        result[f"slot{j}_{k}"]=v
    result["loss_edge"]=result["feed_p0"]-result["edge_p0"]
    result["loss_lip"]=result["feed_p0"]-result[("lip_out" if r.opening else "edge")+"_p0"]
    result["max_speed"]=float(np.sqrt(np.sum(vel**2,axis=1).max()))
    return result,vel,p


def summarize(home,out):
    r,meta,grid=load(home)
    ts=times(home)
    if not ts or abs(float(ts[-1].name)-r.duration)>1.e-7 or "End" not in (home/"log.run").read_text()[-200:]:
        raise ValueError("Incomplete run")
    if len(ts)<r.frames-1:raise ValueError("Missing frames")
    history=[]
    su=np.zeros((len(grid["cells"]),2))
    sp=np.zeros(len(su))
    sq=np.zeros_like(su)
    for d in ts:
        row,u,p=flow_row(d,r,meta,grid)
        history.append(row)
        if row["time"]>=.5*r.duration-1.e-10:
            su+=u;sp+=p;sq+=u**2
    table=[row for row in history if row["time"]>=.5*r.duration-1.e-10]
    n=len(table)
    mean={k:float(np.mean([row[k] for row in table])) for k in table[0]}
    def angular(tag):
        mv=np.array([[row[f"{tag}_mx"],row[f"{tag}_mz"]] for row in table])
        left,right=np.array_split(mv,2)
        return orientation(mv.mean(axis=0)),orientation(right.mean(axis=0))-orientation(left.mean(axis=0))
    target=r.slot*r.count*1e-6*r.speed
    slots=[]
    for i in range(r.count):
        a=f"slot{i}"
        angle,drift=angular(a)
        slots.append(dict(slot=i+1,fraction=mean[a+"_flow"]/target,
                          flow_vs_uniform=mean[a+"_flow"]/target*r.count,
                          angle=angle,angle_drift=drift,backflow=mean[a+"_back"]))
    lip="lip_out" if r.opening else "edge"
    primary=["feed","entrance","edge",lip]
    imbalance=max(abs(row["balance"]) for row in table)
    flux_error=max(abs(row[t+"_flow"]/target-1) for t in primary for row in table)
    result=dict(case=home.name,shape=r.kind,n=r.n,speed=r.speed,opening=r.opening,flip=r.flip,
                cells=len(su),frames=len(ts),samples=n,time_s=ts[-1].name,
                loss_to_edge_Pa=mean["loss_edge"],loss_to_lip_Pa=mean["loss_lip"],
                feed_Pa=mean["feed_p0"],outlet_static_Pa=mean[lip+"_p_static"],
                feed_static_Pa=mean["feed_p_static"],lip_backflow=mean[lip+"_back"],
                low_flow=min(s["flow_vs_uniform"] for s in slots),
                high_flow=max(s["flow_vs_uniform"] for s in slots),
                edge_angle_deg=angular("edge")[0],lip_angle_deg=angular(lip)[0],
                angle_drift_deg=angular(lip)[1],air_25_angle_deg=angular("air_25")[0],
                lip_n_per_m=mean[lip+"_mx"]*1000,lip_vertical_n_per_m=mean[lip+"_mz"]*1000,
                lip_pressure_n_per_m=mean[lip+"_normal_pressure"]*1000,
                room_boundary=r.boundary,
                room_inflow_ratio=mean["ambient_inflow_ratio"],
                room_input_Pa=mean["ambient_input_Pa"],room_output_Pa=mean["ambient_output_Pa"],
                room_momentum_deg=angular("outer")[0],room_drift_deg=angular("outer")[1],
                flux_error=flux_error,global_error=imbalance)
    if max(flux_error,imbalance)>1e-4 or any(not np.isfinite(t) for t in mean.values()):
        raise ValueError("Bad mass balance or non-finite fields: "+str(result))
    out.mkdir(parents=True,exist_ok=True)
    name=home.name
    write_table(out/(name+"_history.csv"),history)
    write_table(out/(name+"_slots.csv"),slots)
    (out/(name+"_config.json")).write_text(json.dumps(meta,indent=2)+"\n")
    np.savez_compressed(out/(name+".npz"),x=grid["pts"],cells=grid["cells"],
                        mean_u=su/n,sd_u=np.sqrt(np.maximum(0.,sq/n-(su/n)**2)),
                        mean_p=sp/n*RHO,last_u=u,last_p=p*RHO)
    (out/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(f"{name} feed={result['feed_Pa']:.3f} Pa, loss={result['loss_to_lip_Pa']:.3f} Pa, "
          f"momentum {result['edge_angle_deg']:.2f} -> {result['lip_angle_deg']:.2f} degrees, "
          f"drift={result['angle_drift_deg']:.2f}, flux error={flux_error:.1e}",flush=True)
    return result


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    summarize(args.work,args.out)

