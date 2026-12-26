"""Convex separation certificates for AIR-A. Coordinates in m."""
import math
import itertools
from pathlib import Path
import numpy as np
from numpy.linalg import norm
from scipy.optimize import minimize
import csv,sys
from dataclasses import dataclass
from research import shell as shell
from prototype import geometry as pg,layout as pl
from trim.gas import Room,Charge
import cradle as cr
OUT=Path(__file__).resolve().parent
CR=Path(cr.__file__).resolve().parent
LIFT=Charge.fill().state().lift/Charge.fill().volume()  # g/L
SKIN=18.
SEAMF=.008*(SKIN+2*20.)
W0=.3915
SCALE=.675
FILL=.9
N_GORE=12
VLOSS=FILL**(1/3)
nd,mb,B=cr.modes()
sides0=np.array([float(q['square_mm']) for q in csv.DictReader(open(CR/'sizes_light_cell.csv'))])
assert len(sides0)==len(mb)

def save(name,rows):
 rows=list(rows)
 with (OUT/(name+'.csv')).open('w',newline='',encoding='utf8') as h:
  writer=csv.DictWriter(h,fieldnames=rows[0])
  writer.writeheader()
  for r in rows:writer.writerow({k:(round(v,10) if isinstance(v,float) else v) for k,v in r.items()})

@dataclass
class Obstacle:
 name:str
 kind:str
 v:np.ndarray
 radius:float=0.
 role:str=""
 def nearest(self):
    if len(self.v)==2:
        a,b=self.v
        d=b-a
        return a+np.clip(-a@d/(d@d),0,1)*d
    # Euclidean projection on the convex hull, used only as a direction seed.
    v=self.v
    def f(x):return .5*np.sum((x@v)**2)
    sol=minimize(f,np.ones(len(v))/len(v),jac=lambda x:v@(x@v),method='SLSQP',
       bounds=[(0,1)]*len(v),constraints=dict(type='eq',fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x)),options={'maxiter':80,'ftol':1e-14})
    return sol.x@v

def shell_obs(lo=0.,hi=.010,all_octants=False):
 for i,(role,*abc) in enumerate(shell.triangles()):
    tri=np.array(abc)*SCALE
    if not all_octants and tri.mean(axis=0).min()<-1.e-9:continue
    t=[]
    for d in sorted({lo,hi}):
        v=tri.copy()
        v[:,2]+=np.sign(v[:,2])*d
        t.extend(v)
    yield Obstacle(f'{i}_{role}','shell',np.unique(np.array(t),axis=0),role=role)

def rods_obs(sides=sides0):
 for (a,b,k),side in zip(mb,sides):
    yield Obstacle(f'{a}_{b}','belt',np.array([nd[a],nd[b]]),side*.001/np.sqrt(2),k)
 for sx,sy in itertools.product([1,-1],repeat=2):
    for name,p,q,*_ in B:
        yield Obstacle(f'{sx}_{sy}_{name}','mount',np.array([cr.world(p,sx,sy),cr.world(q,sx,sy)]),.00035,'mount')

def equip(all_sectors=False):
 sec=pl.Sector()
 for sx,sy in itertools.product([1,-1],repeat=2):
    if not all_sectors and min(sx,sy)<0: continue
    def g(p):return pg.to_global(p)*np.array([sx,sy,1])*.001
    # conservative full port plus transitions, stand-only hardware deliberately omitted
    box=lambda xa,xb,ya,yb,za,zb: np.array(list(itertools.product([xa,xb],[ya,yb],[za,zb])))
    fanbox=box(-70.,70.,-60.,60.,-82.,82.)
    yield Obstacle(f'{sx}_{sy}_fan','engine',g(fanbox),role='140x120')
    for side in ['face','flank']:
        e=sec.port(side)
        v=np.vstack([pl.rect(e,t,pl.FRAME_W,pl.MASK_HEIGHT) for t in [-pl.SETBACK,sec.transition]])
        tu=box(-pl.OUTER_RADIUS,pl.OUTER_RADIUS,pl.FAN_V+e.sign*pl.BASE,
            pl.FAN_V+e.sign*pl.START,-pl.OUTER_RADIUS,pl.OUTER_RADIUS)
        yield Obstacle(f'{sx}_{sy}_{side}','engine',g(np.vstack((v,tu))),role='transition')
 # replaceable optical keep-out, see discussion. ±15 mm in X, ±15 mm Z, 8 mm deep.
 y0=shell.LENS*SCALE
 for sy in [1,-1]:
    if not all_sectors and sy==-1:continue
    corners=np.array(list(itertools.product([-.015,.015],[y0-.008,y0],[-.015,.015])))
    yield Obstacle(f'{sy}_optic','eye',corners*np.array([1,sy,1]),role='30x30x8')

def unit(v):
 return v/norm(v)

def certificate(o,support):
 """Any normalized n with min(n·v)-h(n)-radius positive proves separation.
 SLSQP is only a direction finder, final validity follows from explicit inequalities."""
 n0=unit(o.nearest())
 v=o.v
 def gap(n):return v@n-support(n)[0]
 g0=gap(n0).min()
 def grad(x):
    n=x[:3]
    h,du=support(n)
    return np.vstack([np.c_[v-du,-np.ones(len(v))],np.r_[-2*n,0.]])
 def func(x):
    n=x[:3]
    return np.r_[gap(n)-x[3],1-n@n]
 obj=minimize(lambda x:-x[3],np.r_[n0,g0],jac=lambda x:np.array([0.,0.,0.,-1.]),method='SLSQP',
              constraints=dict(type='ineq',fun=func,jac=grad),options={'maxiter':50,'ftol':1.e-12})
 normal=n0
 if norm(obj.x[:3])>.1:
    nn=unit(obj.x[:3])
    if gap(nn).min()>g0:normal=nn
 h,p=support(normal)
 lo=(v@normal).min()-h-o.radius
 # nearest pair upper bound via closest point to p on obstacle
 vs=Obstacle(o.name,o.kind,v-p)
 hi=norm(vs.nearest())-o.radius
 return dict(group=o.kind,role=o.role,tag=o.name,gap_mm=lo*1000,upper_mm=hi*1000,
            nx=normal[0],ny=normal[1],nz=normal[2],hx_mm=p[0]*1000,hy_mm=p[1]*1000,hz_mm=p[2]*1000,
            support_mm=h*1000,obstacle_mm=(v@normal).min()*1000,radius_mm=o.radius*1000)
def audit(shape,obs):
 return [certificate(o,shape.support) for o in obs]
def minima(rows):
 groups=sorted(set(r["group"] for r in rows))
 return {key:min((r for r in rows if r['group']==key),key=lambda p:p['gap_mm']) for key in groups}

@dataclass
class Barrel:
 R:float
 C:float
 lam:float
 def volume(self):return (4*np.pi/3)*self.R**2*self.C*(1+self.lam/5)
 def rho(self,s):
    return self.R*np.sqrt(np.maximum(0.,(1-s*s)*(1+self.lam*s*s)))
 def point(self,t):
    st,ct=np.sin(t),np.cos(t)
    R,C,l=self.R,self.C,self.lam
    v=np.sqrt(1+l*st*st)
    # t in [-pi/2,pi/2]
    return R*ct*v,C*st,R*(-st*v+l*st*ct**2/v),C*ct
 def support(self,n):
    nx,ny,nz=n
    xy=math.hypot(nx,ny)
    az=abs(nz)
    if xy<1.e-12:
        return az*self.C,np.array((0.,0.,self.C*np.sign(nz)))
    u0,u1=0.,1.
    l=self.lam
    for _ in range(55):
        u=(u0+u1)/2
        d=(az*self.C*math.sqrt(max(0.,(1-u*u)*(1+l*u*u)))-xy*self.R*u*(1-l+2*l*u*u))
        if d>0:u0=u
        else:u1=u
    # upper bound from monotone nonincreasing radial curve; better conditioned near poles
    rr=self.rho(u)
    projected=xy*self.rho(u0)+az*self.C*u1
    return projected,np.array((nx*rr/xy,ny*rr/xy,self.C*u*np.sign(nz)))
 def clone(self,f):return Barrel(self.R*f,self.C*f,self.lam)

@dataclass
class Nested:
 radii:tuple
 p:float
 q:float
 odd:int=1
 def volume(self):
    from math import gamma as ga
    p,q=self.p,self.q
    return 8*np.prod(self.radii)*ga(1+1/p)**2/ga(1+2/p)*ga(1+2/q)*ga(1+1/q)/ga(1+3/q)
 def support(self,n):
    odd=self.odd
    i,j=(odd+1)%3,(odd+2)%3
    a=self.radii
    x,y,z=[abs(a[t]*n[t]) for t in [i,j,odd]]
    u,v=self.p/(self.p-1),self.q/(self.q-1)
    w=(x**u+y**u)**(1/u)
    h=(w**v+z**v)**(1/v)
    point=np.zeros(3)
    if h>0:
        point[odd]=a[odd]*np.sign(n[odd])*(z/h)**(v-1)
        if w>0:
            t=(w/h)**(v-1)
            point[i]=a[i]*np.sign(n[i])*(x/w)**(u-1)*t
            point[j]=a[j]*np.sign(n[j])*(y/w)**(u-1)*t
    return h,point
 def clone(self,f):return Nested(tuple(f*r for r in self.radii),self.p,self.q,self.odd)

if __name__=='__main__':
 for d in [0.,-.010]:
    obs=[*shell_obs(lo=d),*rods_obs(),*equip()]
    for k in [Nested((W0,)*3,2,2),Barrel(.390,.404,.30),Nested((.39,.39,.406),2.5,1.92,1)]:
        res=audit(k,obs)
        print('lo',d,k,round(k.volume()*1000,2),{a:(v['tag'],round(v['gap_mm'],3)) for a,v in minima(res).items()})
