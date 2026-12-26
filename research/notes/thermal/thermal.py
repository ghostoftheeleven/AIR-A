"""AIR-A thermal audit. Research-only, no device access. SI mass in mechanical bridge expressed in mg."""
from __future__ import annotations
from dataclasses import dataclass, replace
from functools import lru_cache
from math import pi, atan2, sqrt, hypot
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import root
from trim.pulses import ROOM, GAS, G, K_REF
from research import shell
from motion import exchange
from motion.apertures import Scenario

OUT = Path(__file__).resolve().parent
T, RHO, CP, SIG = ROOM.T, ROOM.rho, 1005., 5.670374419e-8
V_HE = GAS.volume()
SHELL_A, SHELL_V = shell.mesh_geometry()
A0, V0 = sum(SHELL_A.values())*.675**2, SHELL_V*.675**3
VA=V0-V_HE
D = (6*V_HE/pi)**(1/3)
AF=pi*D*D                 # effective envelope surface at 90%, unlike dry mass
AF_DRY=pi*.783**2
MG_PER_K=RHO*V_HE/T*1e6
RHO_G=GAS.mass/V_HE
K_A=.0241*(T/273.15)**.9
MU_A=1.458e-6*T**1.5/(T+110.4)
PR_A=.804-3.25e-4*T
MU_G=1.895e-5*(T/273.15)**.647
A_TOP=1.046117
A_FRONT=1.124847
QVEL={False:.02799437595,True:.2124952332}  # m3/s per m/s from exchange summary for unit z
MASS={False:1.215473154,True:.7395825782}
GAS_PRESSURE_SLOPE=-RHO*G

def save(name, rows):
    rows=list(rows)
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as h:
        f=csv.DictWriter(h,fieldnames=rows[0])
        f.writeheader()
        for row in rows:
            f.writerow({k:(round(v,10) if isinstance(v,float) else v) for k,v in row.items()})

@lru_cache(None)
def opening(relief=False,sub=12):
    case=Scenario("hidden_16",zones=("side","back"),hole_fraction=.16) if relief else Scenario("idle_0")
    # Upper positive octant times four for outflow, times eight for all openings
    x,n,a,_=exchange.probes(case,sub=sub)
    area=8*a.sum()
    nvol=8*x[:,2]@(n[:,2]*a)
    stack=4*np.sqrt(2*G*x[:,2]/T)@a # coefficient m3/s/sqrt(K) for Cd=1
    assert abs(area-(.3824640051 if relief else .1240298286))<1e-9
    return float(area),float(nvol),float(stack)

@dataclass(frozen=True)
class Case:
    name: str="zero"
    # Incoming step power. Set to zero for separate load tests.
    board: float=0.
    outboard: bool=False
    warm: float=0.             # attached board before trim on stand, seconds
    balanced: bool=True       # remove constant lift before release
    person_m: float=0.        # distance between body centre and person's plane
    person_K: float=6.1       # relative clothed surface temperature, at room=20°C
    person_width: float=.45
    person_height: float=1.5
    person_z: float=-.40
    person_sec: float=1.e6
    lamp_lx: float=0.
    direct_W: float=0.        # intercepted shortwave beam, not heat reaching gas
    walls_K: float=0.         # mean radiant T difference from original room
    air5_K: float=0.          # linear drift over 300 s, walls unchanged
    local_wind: float=0.      # localized vertical speed, separated from thermal sources
    plume_fraction: float=0.  # footprint fraction, not a velocity multiplier
    wind_sec: float=1.e6
    relief: bool=False
    # Longwave emissivity and transmittance of solid panels, adjacent film emissivity.
    eps_s: float=.65
    tau_s: float=.25
    eps_f: float=.08
    # Shortwave dimensionless absorptance and transmittance
    alpha_s: float=.20
    tau_sw: float=.30
    alpha_f: float=.12
    exposure: float=.857376
    cd_vent: float=.60
    background_ls: float=.3
    mix_z: float=.5
    vbase: float=.015
    scale_air: float=1.
    scale_gas: float=1.
    k_he_mix: float=.135
    film_gm2: float=27.6
    board_capacity: float=12.
    skin_scale: float=1.
    # Incremental non-propulsive heat left ONBOARD per ON command. Other energy exits.
    motor_on_w: float=0.
    motor_purge_ls: float=0.
    residual_mg: float=0.
    sensor_sd_m: float=.005
    measured_cell_w: float=0.  # only for validation

@lru_cache(None)
def effective(d,w,h,z):
    from view import human_area
    return human_area(d,w,h,z,order=6)

def person_flux(c):
    if c.person_m<=0:
        return 0.
    area=effective(c.person_m,c.person_width,c.person_height,c.person_z)
    return .95*SIG*((T+c.person_K)**4-T**4)*area

def shortwave(c):
    return c.direct_W+c.lamp_lx*A_TOP/323.

def radiosity(film,skin,trans,view,holes):
    """Linear network in blackbody exitance B=σT⁴. Three excitations.
    Receiver signs positive for heat absorbed, double-face external shell.
    Shortwave is a separate invocation with emission set to zero.
    """
    ef=film
    e=skin*(1-holes)
    t=trans*(1-holes)+holes
    r=1-t-e
    assert min(e,t,r,ef,1-ef,view,1-view)>=-1.e-12
    f=AF/A0
    q=1-f*ef
    k=1-view
    a=1-q*r
    b=-q*t
    d=-k*t
    h=1-k*r
    det=a*h-b*d
    def calc(Bf,Bs,Bw,P):
        rhs1=f*ef*Bf+q*e*Bs
        rhs2=view*Bw+P/A0+k*e*Bs
        Hi=(rhs1*h-rhs2*b)/det
        He=(rhs2*a-rhs1*d)/det
        Ji=e*Bs+t*He+r*Hi
        Jo=e*Bs+r*He+t*Hi
        Qf=AF*ef*(Ji-Bf)
        Qs=A0*e*(He+Hi-2*Bs)
        assert abs(Qf+Qs+view*A0*(Jo-Bw)-P)<2.e-10
        return Qf,Qs
    # Unit increments in skin or exterior wall emissive power, or beam power.
    fs=calc(0.,1.,0.,0.)[0]
    fw,sw=calc(0.,0.,1.,0.)
    bf,bs=calc(0.,0.,0.,1.)
    assert abs(calc(1.,0.,0.,0.)[1]-fs)<1.e-12
    assert max(abs(v) for v in calc(1.,1.,1.,0.))<1.e-12
    assert min(fs,fw,sw,bf,bs,1-bf-bs)>=-1.e-10
    return fs,fw,sw,bf,bs

def h_air(d,dT,speed):
    # NASA balloon handbook 5-41..45, used as scale outside the film.
    re=RHO*abs(speed)*d/MU_A
    ra=RHO**2*G*abs(dT)*d**3*PR_A/(T*MU_A**2)
    return (K_A/d)*(2+max(.45*ra**.25,.41*re**.55))

def h_gas(dT,k):
    pr=MU_G*(GAS.cp/GAS.mass)/k
    inside=.13*k*(RHO_G**2*G*abs(dT)*pr/(T*MU_G**2))**(1/3)
    mode=2*pi*pi*k/(3*D)  # first radial mode of a conductive sphere
    return max(mode,inside)

class Model:
    def __init__(self,c):
        self.c=c
        self.area,self.hole_z,self.stack=opening(c.relief)
        self.Askin=A0-self.area
        self.mz=MASS[c.relief]
        self.mass_perK=RHO*(VA-self.hole_z)/T*1e6
        self.gas_area=AF
        self.ir=radiosity(c.eps_f,c.eps_s,c.tau_s,c.exposure,self.area/A0)
        self.sw=radiosity(c.alpha_f,c.alpha_s,c.tau_sw,c.exposure,self.area/A0)
        self.q_person=person_flux(c)
        self.q_light=shortwave(c)
        self.room_B=SIG*((T+c.walls_K)**4-T**4)
        self.board_h=(.0045,.0015,0.,.054) if c.outboard else (.040,.010,.001,.009)
        # Heat capacities in J/K. Dry frame and equipment except active boards omitted.
        self.C=(float(GAS.cp),AF_DRY*c.film_gm2*.28*4.184,VA*RHO*CP,
                self.Askin*.010*1256*c.skin_scale,c.board_capacity)
        self.invC=tuple(1/v for v in self.C)
        self.conduct=QVEL[c.relief]

    def air(self,t):
        return self.c.air5_K*min(1.,max(t,0.)/300)

    def tilt(self,y,t):
        g,f,a,s,e=y
        amb=self.air(t)
        # first order in small theta. Gas expansion and cavity static pressure limit separate.
        return MG_PER_K*(g-amb),self.mass_perK*(a-amb)

    def flux(self,y,time,vel=0.,motor=0.,detail=False):
        """All temperatures are offsets (K) relative to 293.15 K."""
        c=self.c
        g,f,a,s,e=y
        amb=self.air(time)
        v=hypot(c.vbase,abs(vel))
        purge=max(0.,c.motor_purge_ls*motor)*.001
        vol=((c.background_ls*.001+purge)+c.cd_vent*self.stack*sqrt(abs(a-amb))+
             c.mix_z*self.conduct*abs(vel))
        # Area-lumped convective couplings. Positive qij = i warms j.
        fg=AF*h_gas(f-g,c.k_he_mix)*c.scale_gas*(f-g)
        af=AF*h_air(D,a-f,v)*c.scale_air*(a-f)
        sa=self.Askin*h_air(.50,s-a,v)*c.scale_air*(s-a)
        rs=self.Askin*h_air(.50,amb-s,v)*c.scale_air*(amb-s)
        ra=RHO*CP*vol*(amb-a)
        hA,hS,hF,hR=self.board_h
        ea,es,ef,re=hA*(e-a),hS*(e-s),hF*(e-f),hR*(amb-e)
        # Reciprocity-respecting two-band radiation. Longwave flux uses exact fourth power.
        bf=SIG*((T+f)**4-T**4)
        bs=SIG*((T+s)**4-T**4)
        fs,fw,sw,fp,sp=self.ir
        human=self.q_person if 0.<=time<c.person_sec else 0.
        lamp=self.q_light if time>=0. else 0.
        wall=self.room_B if time>=0. else 0.
        F_lw=fs*(bs-bf)+fw*(wall-bf)+fp*human
        S_lw=fs*(bf-bs)+sw*(wall-bs)+sp*human
        F_sw=self.sw[3]*lamp
        S_sw=self.sw[4]*lamp
        dpdt=GAS_PRESSURE_SLOPE*vel
        motorQ=c.motor_on_w*motor
        q=(fg+V_HE*dpdt+c.measured_cell_w,
           af-fg+ef+F_lw+F_sw,
           sa-af+ea+ra+VA*dpdt+motorQ,
           rs-sa+es+S_lw+S_sw,
           c.board+re-ea-es-ef)
        if detail:
            external=rs+ra+re+c.board+motorQ+c.measured_cell_w+V0*dpdt+F_lw+S_lw+F_sw+S_sw
            assert abs(sum(q)-external)<1e-11
            return q,dict(W_FG=fg,W_AF=af,W_SA=sa,W_RS=rs,W_RA=ra,W_EA=ea,W_ES=es,W_EF=ef,
                          W_RE=re,W_F_LW=F_lw,W_S_LW=S_lw,W_F_SW=F_sw,W_S_SW=S_sw,W_external=external,vent_Ls=vol*1e3)
        return q

    def add(self,y,q,h):
        return tuple(t+h*r*v for t,r,v in zip(y,q,self.invC))

    def step(self,y,t,h,vel=0.,motor=0.):
        ym=self.add(y,self.flux(y,t,vel,motor),.5*h)
        return self.add(y,self.flux(ym,t+.5*h,vel,motor),h),ym

    def static(self):
        s=root(lambda y:self.flux(y,0.),[0.,0.,0.,0.,self.c.board/.060],tol=1e-10)
        assert max(abs(i) for i in s.fun)<1.e-7, (s,self.c)
        return tuple(s.x.tolist())

    def initial(self):
        y=(0.,)*5
        if self.c.warm>0:
            n=max(1,round(self.c.warm/.2))
            h=self.c.warm/n
            for i in range(n):
                y=self.step(y,(i-n)*h,h)[0]
        return y
