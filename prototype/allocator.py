"""Conditional external-force requirements for the actual four-sector hull.

All internal forces in N, moments in N m. The fan itself is not a vectoring
actuator. Only the reaction of the entire assembled, installed sector would
serve as a capacity measurement. The test rotor cannot reverse electrically.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations,product
from math import atan2,cos,pi,sin,sqrt,tan,radians,degrees
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from . import geometry as g
from .layout import Sector,FAN_V
from .series import write_table
from research import shell_flow as flow

SIGNS=np.array([(1.,1.),(-1.,1.),(-1.,-1.),(1.,-1.)])
NAMES=("pp","mp","mm","pm")
PORTS=("flank","face")
C,S=g.U[1],g.U[0]


@lru_cache(None)
def side_area():
    return flow.projected_area(90)


def cruise(t=12.,eta=.5,cd=.8,r=1.2,added=0.,yaw=0.):
    if added<0:raise ValueError("Added mass must be nonnegative")
    s=flow.cruise(t,side_area(),eta,cd=cd,orbit_m=r)
    s["mass_kg"]+=added
    s["inward_mn"]+=1000*added*s["speed_ms"]**2/r
    s["combined_mn"]=float(np.hypot(s["drag_mn"],s["inward_mn"]))
    s["added_kg"]=added;s["radius_m"]=r
    return s,np.array([s["drag_mn"]/1000,-s["inward_mn"]/1000,yaw])


@dataclass(frozen=True)
class Ports:
    # 0 = expelled jet parallel to fan axis, 1 = normal to the skin.
    flank:float=1.
    face:float=1.
    through_centre:bool=False
    def sides(self):
        items=[]
        for key,fraction in zip(PORTS,(self.flank,self.face)):
            e=Sector().port(key)
            slope=e.sign*pi/2
            theta=slope+(atan2(e.normal[1],e.normal[0])-slope)*fraction
            reaction=-(g.LOCAL @ np.array([cos(theta),sin(theta),0.]))[:2]
            pos=([0.,FAN_V,0.] if self.through_centre else e.place(0,-e.setback,0.))
            position=g.to_global(pos)[:2]*.001
            items.append((position,reaction))
        return items

    def matrix(self):
        result=np.empty((4,2,3))
        for j,(r,d) in enumerate(self.sides()):
            pos=SIGNS*r
            direction=SIGNS*d
            result[:,j,:2]=direction
            result[:,j,2]=pos[:,0]*direction[:,1]-pos[:,1]*direction[:,0]
        return result


@dataclass(frozen=True)
class Solution:
    peak:float
    # Positive is out the flank; negative out the face, horizontal magnitude.
    forces:np.ndarray
    delivered:np.ndarray

    def inclined(self,ports,theta):
        """For illustration: prescribed signed pitch of *reaction* in degrees.
        theta is scalar or one angle per sector. No assumption of pitch control.
        """
        angles=np.broadcast_to(np.array(theta,dtype=float),4)
        if np.max(abs(angles))>=85:raise ValueError("Unsupported tilt")
        t=np.radians(angles)
        fz=abs(self.forces)*np.tan(t)
        pos=np.asarray([x[0] for x in ports.sides()])[(self.forces<0).astype(int)]*SIGNS
        moment=(pos[:,1]*fz).sum(),-(pos[:,0]*fz).sum()
        return dict(sum_z_mn=1000*fz.sum(),lift_g=1000*fz.sum()/9.80665,
                    peak_resultant_mn=1000*np.max(abs(self.forces)/np.cos(t)),
                    pitch_Nm=moment[0],roll_Nm=moment[1])


class Allocator:
    """Minimum peak horizontal rating with exclusive forward/reverse choices.

    For each of up to 16 sign patterns, solve W u = (X, Y, Mz) with u >= 0.
    W has three independent rows in the intended geometry. The minimum
    infinity norm on this line either hits a boundary u_i=0 or has two ties
    u_i=u_j at the peak. Candidate matrices therefore have four rows. Singular
    command families are handled separately with a generic linear programme.
    """
    def __init__(self,ports=Ports(),reverse=.6,forward=(0,0,0,0)):
        if not (0<=reverse<=1) or len(forward)!=4 or set(forward)-{0,1}:
            raise ValueError("Invalid polarity assignment")
        self.ports=ports
        self.reverse=reverse
        self.forward=np.asarray(forward,dtype=int)
        self.w=ports.matrix()
        self.modes=[]
        self.singular=[]
        self.maps=[];self.index=[]
        I=np.eye(4)
        for mask in product(range(2 if reverse>0 else 1),repeat=4):
            outlet=self.forward^np.asarray(mask,dtype=int)
            gain=np.where(mask,reverse,1.)
            W=self.w[range(4),outlet].T*gain
            idx=len(self.modes)
            self.modes.append((W,gain,outlet))
            if np.linalg.matrix_rank(W)<3:
                self.singular.append(idx)
                continue
            for cut in list(I)+[I[i]-I[j] for i,j in combinations(range(4),2)]:
                A=np.vstack((W,cut))
                if np.linalg.cond(A)>1.e9:continue
                self.maps.append(np.linalg.inv(A)[:,:3]);self.index.append(idx)
        self.maps=np.asarray(self.maps)
        self.index=np.asarray(self.index,dtype=int)

    def generic(self,request,modes=None):
        best=(float("inf"),None,None)
        for i in range(len(self.modes)) if modes is None else modes:
            W,gain,outlet=self.modes[i]
            solution=linprog([0.,0.,0.,0.,1.],A_ub=np.c_[np.eye(4),-np.ones(4)],
                             b_ub=np.zeros(4),A_eq=np.column_stack([W,np.zeros(3)]),
                             b_eq=request,bounds=(0,None),method="highs",
                             options={"primal_feasibility_tolerance":1.e-9,
                                      "dual_feasibility_tolerance":1.e-9})
            if solution.status==2:continue
            if not solution.success:raise RuntimeError(solution.message)
            if solution.fun<best[0]-1.e-11:
                best=(solution.fun,i,solution.x[:4])
        return best

    def solve(self,request,check=False):
        request=np.asarray(request,dtype=float)
        if request.shape!=(3,) or not np.isfinite(request).all():raise ValueError("Invalid request")
        best=(float("inf"),None,None)
        if self.maps.size:
            values=self.maps@request
            feasible=np.min(values,axis=1)>=-1.e-10
            costs=np.where(feasible,np.max(values,axis=1),np.inf)
            if np.any(feasible):
                val=np.min(costs)
                # Same rating: use the mode with smaller total equivalent force.
                i=np.argmin(np.where(costs<=val+1.e-11,values.sum(axis=1),np.inf))
                best=(costs[i],self.index[i],np.maximum(0.,values[i]))
        if self.singular:
            extra=self.generic(request,self.singular)
            if extra[0]<best[0]:best=extra
        peak,i,scaled=best
        if check:
            lp=self.generic(request)[0]
            if not np.isclose(peak,lp,rtol=1.e-7,atol=2.e-8):raise RuntimeError((peak,lp))
        if i is None:return Solution(np.inf,np.full(4,np.nan),np.full(3,np.nan))
        W,gain,outlet=self.modes[i]
        delivered=W@scaled
        if not np.allclose(delivered,request,atol=3e-9,rtol=1e-8):
            raise ArithmeticError("Force or moment balance failed")
        return Solution(float(peak),np.where(outlet,-gain,gain)*scaled,delivered)


def tangent_peak(d,i,beta):
    """Closed-form control for the special unshifted, collinear case."""
    return (abs(d)/C+abs(i)/S)/(2*(1+beta))


def compare():
    cases={
        "tangent":Ports(0,0,True),
        "axial_ports":Ports(0,0),
        "normal":Ports(),
        "half_turn":Ports(.5,.5),
        "flank_only_turn":Ports(1.,0.),
        "face_only_turn":Ports(0.,1.),
    }
    out=[]
    for (name,model),beta in product(cases.items(),(0.,.6,1.)):
        allocator=Allocator(model,beta)
        for period,eta in product((8.,12.,16.,24.,32.),(0.,.5,1.)):
            c,target=cruise(period,eta)
            result=allocator.solve(target,check=(period==12. and eta==.5))
            if name=="tangent":
                assert np.isclose(tangent_peak(*target[:2],beta),result.peak,atol=1e-8)
            out.append(dict(port_model=name,reverse=beta,**c,
                       forward_mn=1000*result.peak,backward_mn=1000*result.peak*beta,
                       **dict(zip((k+"_mn" for k in NAMES),1000*result.forces)),
                       err=max(abs(target-result.delivered))))
    return out


def scenario_grid():
    out=[]
    for beta in (0.,.6,1.):
        allocator=Allocator(Ports(),beta)
        for cd,eta,added,yaw in product((.35,.55,.8,1.10),(0.,.5,1.),(0.,.25),(-.05,0.,.05)):
            c,target=cruise(12.,eta,cd,added=added,yaw=yaw)
            sol=allocator.solve(target)
            out.append(dict(reverse=beta,**c,yaw_Nm=yaw,forward_mn=sol.peak*1000,
                            **dict(zip((k+"_mn" for k in NAMES),1000*sol.forces))))
    return out


def mixed_angles():
    rows=[]
    for a,c in product(np.linspace(0,1,11),repeat=2):
        model=Ports(float(a),float(c))
        alloc=Allocator(model,.6)
        for eta in (.0,.5,1.):
            _,target=cruise(12.,eta)
            sol=alloc.solve(target)
            rows.append(dict(flank=a,face=c,eta=eta,peak_mn=sol.peak*1000))
    return rows


def pitch_scenarios():
    out=[]
    for beta,period in product((.0,.6),(8.,12.,16.,24.)):
        model=Ports()
        command=Allocator(model,beta).solve(cruise(period)[1])
        for angle in (0.,5.,10.,15.,20.,25.,30.):
            for layout,pattern in (("up",np.ones(4)),("alternating",np.array([1,-1,1,-1])),
                                   ("outboard_up",SIGNS[:,1])):
                stats=command.inclined(model,angle*pattern)
                out.append(dict(reverse=beta,period_s=period,layout=layout,
                                pitch_deg=angle,horizontal_rating_mn=command.peak*1000,**stats))
    return out


def local_speeds():
    """Kinematics in still air only. Body translates +X with clockwise yaw."""
    rows=[];r=1.2
    for side in PORTS:
        e=Sector().port(side)
        normal=(g.LOCAL@e.normal)[:2]
        position=g.to_global(e.place(0.,-e.setback,0.))[:2]*.001
        for period in (8.,12.,16.,24.):
            w=2*pi/period
            for (sx,sy),name in zip(SIGNS,NAMES):
                p=position*[sx,sy]
                n=normal*[sx,sy]
                velocity=w*np.array([r+p[1],-p[0]])
                rows.append(dict(port=side,sector=name,period_s=period,x=p[0],y=p[1],
                                 body_ms=r*w,port_ms=np.linalg.norm(velocity),
                                 outward_air_ms=-velocity@n,
                                 cross_air_ms=velocity[0]*n[1]-velocity[1]*n[0]))
    return rows


def save(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for file,method in [("steady",compare),("sensitivity",scenario_grid),("angles",mixed_angles),
                        ("vertical",pitch_scenarios),("local",local_speeds)]:
        rows=method()
        write_table(folder/(file+".csv"),rows)
        print(file,len(rows))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--out",type=Path,default=Path("output/bench/dynamics"))
    save(cli.parse_args().out)

