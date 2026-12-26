"""Energy and flow screening, never a noise or thrust measurement of AIR-A.

Curves and separate sound measurements provided by Cybenetics, see data/README.md.
A reference outlet area is required to convert fan static to total pressure.
Use three scenarios. The dispersed sector inlets, hub and swirl are not modelled.
"""
from pathlib import Path
import csv
import json
from itertools import product
from math import hypot,pi,sqrt,log10,cos,tan,radians
import numpy as np
from scipy.optimize import brentq
from .cfd import RHO
from .layout import Sector
from .allocator import Allocator,Ports,cruise
from .series import write_table

DATA=Path(__file__).with_name("data")
CFM=.3048**3/60.
WATER=9.80665
DISK=pi*.112**2/4
AREA=Sector().profile().open_mm2*1.e-6
MIX=AREA*8.2/7.
FRAME=188.*84.8e-6
AREAS={"disk_112":DISK,"annular_112_50":DISK-pi*.05**2/4,"square_120":.12**2}
MODELS={"Noctua NF-A12x25":"G1","Noctua NF-A12x25 G2":"G2"}


def reference(file):
    with (DATA/file).open(encoding="utf-8") as f:return list(csv.DictReader(f))


def points():
    groups={}
    for row in reference("cybenetics_pq.csv"):
        key=MODELS[row["model"]],int(row["setting_pct"])
        entry=[float(row[k]) for k in ("cfm","mmH2O","rpm","watts")]
        entry[0]*=CFM;entry[1]*=WATER
        groups.setdefault(key,[]).append(entry)
    for key,rows in groups.items():
        curve=np.array(rows)
        if len(curve)!=8 or np.any(np.diff(curve[:,0])<=0) or curve[0,0]!=0:
            raise ValueError(f"{key} invalid")
        yield key[0],key[1],curve


def excess_db(level,copies=4,background=25.):
    return 10*log10(1+copies*10**((level-background)/10))


def allowance(copies=4,background=25.,delta=1.):
    if copies<1 or delta<=0:raise ValueError("Invalid budget")
    return background+10*log10((10**(delta/10)-1)/copies)


def noise():
    """Equal propagation, uncorrelated sources only. Ignore installation."""
    out=[]
    for row in reference("cybenetics_freefield.csv"):
        level=float(row["SPL_dBA"])
        out.append(dict(model=MODELS[row["model"]],pwm=int(row["setting_pct"]),
                        rpm=int(row["rpm"]),separate_freefield_dBA=level,
                        near_6dBA_floor=level-6.<6.,
                        four_equal_increase_dB=excess_db(level),
                        four_equal_margin_dB=allowance()-level,
                        credit=row["credit"],source=row["report"]))
    return out


def pressure(q,curve,ref=DISK):
    if np.min(q)<-1.e-12 or np.max(q)>curve[-1,0]+1.e-12:
        raise ValueError("No extrapolation")
    static=np.interp(q,curve[:,0],curve[:,1])
    return static+.5*RHO*(q/ref)**2


def best_power(curve,ref=DISK):
    """Exact maximum of Q times piecewise-linear static + quadratic velocity head."""
    check=list(curve[:,0])
    c=.5*RHO/ref**2
    for (q0,p0), (q1,p1) in zip(curve[:,:2],curve[1:,:2]):
        a=(p1-p0)/(q1-q0)
        b=p0-a*q0
        # Power = c q^3 + a q^2 + b q.
        for value in np.roots([3*c,2*a,b]):
            if np.isreal(value) and q0<float(np.real(value))<q1:
                check.append(float(np.real(value)))
    q=np.array(check)
    power=q*pressure(q,curve,ref)
    j=int(np.argmax(power))
    if power[j]>np.interp(q[j],curve[:,0],curve[:,3]):raise ValueError("Energy balance")
    return float(power[j]),float(q[j])


def ideal(force,area=AREA):
    """Uniform free jet discharging to quiescent ambient, negligible inlet speed."""
    if force<0 or area<=0:raise ValueError("Invalid geometry")
    speed=sqrt(force/(RHO*area))
    return dict(jet_ms=speed,flow_cfm=speed*area/CFM,jet_power_W=.5*force*speed)


def ceiling(watts,area=AREA):
    if watts<0 or area<=0:raise ValueError("Invalid power or geometry")
    return (4*RHO*area*watts**2)**(1/3)


def energetics():
    out=[]
    for model,pwm,c in points():
        for title,ref in AREAS.items():
            power,q=best_power(c,ref)
            out.append(dict(model=model,pwm=pwm,area_assumed=title,
                            q_max_sample_cfm=c[-1,0]/CFM,p_at_last_Pa=c[-1,1],
                            p_zero_flow_Pa=c[0,1],pneumatic_max_W=power,q_at_peak_cfm=q/CFM,
                            rpm_at_min_q=c[0,2],rpm_at_max_q=c[-1,2],rpm_at_peak=np.interp(q,c[:,0],c[:,2]),
                            area_Q_mn=1000*ceiling(power),area_M848_mn=1000*ceiling(power,FRAME),
                            uniform_at_last_Q_mn=1000*RHO*c[-1,0]**2/AREA))
    return out


def needs():
    out=[]
    for beta in (0.,.6,1.):
        a=Allocator(Ports(),beta)
        for t,eta in product((8.,12.,16.,24.,32.),(0.,.5,1.)):
            record,vec=cruise(t,eta)
            res=a.solve(vec)
            out.append(dict(period_s=t,eta=eta,reverse=beta,
                            peak_mn=res.peak*1000,**ideal(res.peak),
                            jet_W_M848=ideal(res.peak,FRAME)["jet_power_W"],
                            total_jet_W=sum(ideal(u)["jet_power_W"] for u in abs(res.forces))))
    return out


def curves(base):
    """Piecewise-linear loss in Pa from N=28 time-average estimates."""
    table={}
    for kind in ("quartic","straight"):
        def load(path):return json.loads(path.read_text())
        rows=[load(base/"mesh"/(kind+"_28.json"))]
        rows.extend(load(p) for p in (base/"speed").glob(kind+"_???.json"))
        rows=sorted(rows,key=lambda a:a["speed"])
        if any(not (a["complete"] and a["n"]==28) for a in rows):
            raise ValueError("Unverified CFD data")
        x=np.array([row["speed"] for row in rows]);y=np.array([row["loss"] for row in rows])
        if len(x)!=12 or min(x)>.35 or max(x)<3 or np.min(np.diff(x))<=0:
            raise ValueError("Speed sweep incomplete")
        table[kind]=x,y
    return table


def roots(c,loss,area=AREA,tilt=0.,extra=0.,ref=DISK):
    """Intersections of available and illustrative required total pressure.

    Two identical periodic stacks in both directions. No 3-D transition model
    is implied by extra, a scenario coefficient referenced to slot speed.
    """
    u,dp=loss
    q_min=max(c[0,0],u[0]*AREA);q_max=min(c[-1,0],u[-1]*AREA)
    def residual(q):
        dyn=.5*RHO*(q/AREA)**2
        kinetic=.5*RHO*(q/(area*cos(radians(tilt))))**2
        return float(pressure(q,c,ref)-2*np.interp(q/AREA,u,dp)-extra*dyn-kinetic)
    if q_min>q_max:return []
    q_list=np.unique(np.r_[q_min,q_max,c[:,0],u*AREA])
    valid=q_list[(q_list>=q_min)&(q_list<=q_max)]
    all_roots=[]
    for a,d in zip(valid,valid[1:]):
        # A quadratic between each pair of breakpoints. Also check a possible
        # maximum or minimum to catch two crossings in a single interval.
        lo,mid,hi=residual(a),residual(.5*(a+d)),residual(d)
        curv=2*(hi+lo-2*mid)
        stops=[a,d]
        if abs(curv)>1e-12:
            peak=(curv+lo-hi)/(2*curv)
            if 0.<peak<1.:stops.insert(1,a+peak*(d-a))
        for left,right in zip(stops,stops[1:]):
            if residual(left)*residual(right)<=0:
                q=brentq(residual,left,right,xtol=1.e-14)
                if not all_roots or abs(q-all_roots[-1])>1.e-10:all_roots.append(q)
    return all_roots


def installed(base):
    data=curves(base);out=[]
    for model,pwm,c in points():
        for name,(u,dp) in data.items():
            for case,area,angle in (("slot",AREA,0.),("mixed",MIX,0.),("tilt",MIX,25.)):
                for K in (0.,.7,1.5,3.):
                    solutions=roots(c,(u,dp),area,angle,K)
                    if len(solutions)!=1:
                        raise ValueError(f"{model} {pwm} {name} {case} {K} has {len(solutions)} roots")
                    q=solutions[0]
                    force=RHO*q*q/area
                    out.append(dict(model=model,pwm=pwm,kind=name,case=case,tilt=angle,
                                    assumed_K=K,flow_cfm=q/CFM,velocity_ms=q/AREA,
                                    normal_mN=1000*force,vertical_mN=1000*force*tan(radians(angle)),
                                    p_total_Pa=pressure(q,c),
                                    p_static_Pa=np.interp(q,c[:,0],c[:,1]),
                                    two_losses_Pa=2*np.interp(q/AREA,u,dp),
                                    electric_W=np.interp(q,c[:,0],c[:,3])))
    return out


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("output/bench/dynamics"))
    parser.add_argument("--cfd",type=Path,default=Path("output/bench/cfd"))
    parser.add_argument("--installed",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for name,method in [("energy",energetics),("jet",needs),("sound",noise)]:
        write_table(args.out/(name+".csv"),method())
    if args.installed:write_table(args.out/"illustrative.csv",installed(args.cfd))

