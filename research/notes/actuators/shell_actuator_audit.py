"""AIR-A four-sector static horizontal force and yaw-moment allocation audit.

Run with python3 -B shell_actuator_audit.py in its own /tmp directory.
All reported capacities refer to useful external horizontal reaction of a whole
assembled sector, not rotor thrust.  The old propulsion.Ring requires 90-degree
spacing; this rectangular array does not have that property.

MKS units except CSV columns ending in _mn, angles in degrees.  Order ++, -+,
--, +- refers to the signs of (x,y).  Force to sustain motion along +X,
looking toward -Y, is (+D,-I).  Net commanded yaw moment is taken as zero:
no angular acceleration, no body rotation drag nor other yaw disturbance.
This is a sizing case, not a model of motor dynamics or acoustic performance.
"""
from math import hypot,pi,atan2,cos,sin,degrees,radians
from itertools import product
from functools import lru_cache
from pathlib import Path
import csv
import numpy as np
from scipy.optimize import linprog

# Snapshot of research/shell.py and research/shell_flow.py, read on 2026-12-26.
RHO=1.2041288413240518
AREA=1.0839696182476728  # side projection, nominal closed grille
HALF=0.675
VCELL=.90*(4*pi/3)*(.58*HALF)**3
VHULL=2.0260143274279647*HALF**3
A,B=.710*HALF,.490*HALF
L=hypot(A,B)
C,S=B/L,A/L
PHI=degrees(atan2(A,B))
CORNERS=((1,1),(-1,1),(-1,-1),(1,-1))
FLANK=0
FACE=1
PERIODS=(8.,12.,16.,24.)
FRACTIONS=(0.,.5,1.)
RATIOS=(0.,.6,1.)
SOURCE=Path(__file__).resolve().parent

def depth(u,v):
    return .81-1.35*u-(.81/.565-1.35)*v
E=np.array([.632,0.])*HALF
H=np.array([.422,depth(.048,.422)])*HALF
U=np.array([1.,depth(.048,1.)])*HALF
M=np.array([A,B])
# Outward normal to E-U is (+cos θs, -sin θs) in quadrant (++). H-U has
# normal (-cos θf, +sin θf). The body receives the opposite net reaction.
THETA=(degrees(atan2(U[0]-E[0],U[1]-E[1])),
       degrees(atan2(U[0]-H[0],U[1]-H[1])))
# θf>90 degrees, so the X component of flank and face *reactions* has the
# same sign. A normal-flow reverse run cannot be modeled by a sign flip.

def port(which,place):
    p=(E,H)[which]
    if place=='module':return M
    if place=='midpoint':return .5*(p+U)
    if place!='intercept':raise ValueError(place)
    # intersection with the actual mechanical tangent through the fan centre
    k=np.dot(M-p,M)/np.dot(U-p,M)
    assert 0<=k<=1
    return p+k*(U-p)

def targets(t,eta,cd=.8,R=1.2,ma=0.0):
    assert 0<=eta<=1 and t>0 and R>0 and cd>=0 and ma>=0
    m=RHO*(VCELL+eta*(VHULL-VCELL))+ma
    v=2*pi*R/t
    return (.5*RHO*AREA*cd*v*v, m*v*v/R)

def analytic(d,i,beta,phi=PHI):
    # positive thrust is the reaction of a jet exhausting at the flank.
    # Collinear reverse thrust points in exactly the opposite direction.
    c,s=cos(radians(phi)),sin(radians(phi))
    assert 0<=beta<=1 and min(c,s)>1e-8
    cap=(abs(d)/c+abs(i)/s)/(2*(1+beta))
    cmd=[.5*(1-beta)*cap-.25*(sx*d/c+sy*i/s) for sx,sy in CORNERS]
    return cap,np.array(cmd)

def wrench(sx,sy,which,delta_flank,delta_face,place):
    # delta angles relative to the tangent. Each is set independently.
    phi=radians(PHI+(delta_flank,delta_face)[which])
    sig=(1,-1)[which]
    fx,fy=sig*(-sx*cos(phi)),sig*sy*sin(phi)
    x,y=port(which,place)
    return (fx,fy,sx*x*fy-sy*y*fx)

@lru_cache(None)
def geom(delta_flank,delta_face,place):
    return np.array([[wrench(sx,sy,j,delta_flank,delta_face,place)
                       for j in (FLANK,FACE)] for sx,sy in CORNERS])

def solve(d,i,beta,delta_flank=0.,delta_face=0.,place='module',
          forward=(0,)*4,mz=0.):
    """Enumerate mutually exclusive outlet choices, then solve 16 small LPs.
    Nonnegative physical force t_i and design capacity cap are in N.
    LP is min cap, W t = [D,-I,Mz], 0 <= t_i <= (1 or beta) * cap.
    """
    assert 0<=beta<=1
    gs=geom(delta_flank,delta_face,place)
    target=np.array([d,-i,mz])
    best=None
    for reverse in product(range(1+(beta>0)),repeat=4):
        outlets=[x^y for x,y in zip(forward,reverse)]
        gain=np.where(reverse,beta,1.)
        W=gs[range(4),outlets,:].T
        res=linprog([0,0,0,0,1],A_ub=np.c_[np.eye(4),-gain],b_ub=np.zeros(4),
                    A_eq=np.c_[W,np.zeros(3)],b_eq=target,bounds=(0,None),method='highs')
        if res.status==2:continue
        if not res.success:raise RuntimeError(res.message)
        val=res.fun; t=res.x[:4]; signed=t*np.where(reverse,-1.,1.)
        assert max(abs(W@t-target))<2e-8
        assert min(t)>-1e-8 and max(t-gain*val)<2e-8
        if best is None or val<best[0]-1e-10:
            best=(val,signed,outlets,W@t)
    if best is None:return float('inf'),np.full(4,np.nan),[],np.full(3,np.nan)
    return best

def normal(eta,beta,frac=1.,place='intercept',forward=FLANK,t=12.):
    delta=[frac*(a-PHI) for a in THETA]
    return solve(*targets(t,eta),beta,*delta,place,(forward,)*4)

def save(filename,rows):
    with open(SOURCE/filename,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

def run():
    print('coordinates m',A,B,L,'tangent angle',PHI,'normal angles',THETA)
    print('Vgas,Vhull',VCELL,VHULL,'m0,m1',RHO*VCELL,RHO*VHULL)
    print('exit points, effective moment arms for nominal and normal exits')
    for j in (FLANK,FACE):
        for place in ('module','intercept','midpoint'):
            print(j,place,port(j,place),wrench(1,1,j,0,0,place)[2],
                  wrench(1,1,j,THETA[0]-PHI,THETA[1]-PHI,place)[2])
    rows=[]
    for t,h,beta in product(PERIODS,FRACTIONS,RATIOS):
        d,i=targets(t,h)
        cap,cmd=analytic(d,i,beta)
        test=solve(d,i,beta)
        assert abs(cap-test[0])<1e-8 and max(abs(cmd-test[1]))<1e-8
        assert max(abs(geom(0.,0.,'module')[:,0,:].T@cmd-[d,-i,0]))<1e-9
        rows.append(dict(T_s=t,entrained=h,beta=beta,D_mn=d*1e3,I_mn=i*1e3,
            total_mn=hypot(d,i)*1e3,peak_mn=cap*1e3,rev_capacity_mn=beta*cap*1e3,
            **dict(zip(['pp_mn','mp_mn','mm_mn','pm_mn'],cmd*1e3))))
    save('tangent.csv',rows)
    print('all 36 tangent cases verified by LP, exact solution and force/moment closure')
    rows=[]
    for place,forward,frac,h,beta in product(('intercept','module','midpoint'),(FLANK,FACE),(0.,.5,1.),FRACTIONS,RATIOS):
        cap,cmd,out,closure=normal(h,beta,frac,place,forward)
        if not frac and place!='midpoint':
            assert abs(cap-analytic(*targets(12,h),beta)[0])<1e-8
        rows.append(dict(T_s=12,entrained=h,beta=beta,place=place,
            forward=('flank','face')[forward],fraction_to_normal=frac,
            peak_mn=cap*1e3,rev_capacity_mn=beta*cap*1e3,
            **dict(zip(['pp_mn','mp_mn','mm_mn','pm_mn'],cmd*1e3))))
    save('exit_angle.csv',rows)
    for label,first in [('flank',FLANK),('face',FACE)]:
        for place in ('intercept','module','midpoint'):
            for h in FRACTIONS:
                q=[r for r in rows if r['forward']==label and r['place']==place and
                   r['fraction_to_normal']==1. and r['entrained']==h]
                print('normals 12s',label,place,h,
                      ' '.join('%6.1f'%r['peak_mn'] for r in q))
    # Tests showing why the chirality of the fans cannot be ignored.
    d,i=targets(12,.5)
    print('all four positive axes point counter-clockwise, beta=0,0.6,1:')
    print([solve(d,i,b,forward=(0,1,0,1))[0]*1e3 for b in RATIOS])

if __name__=='__main__':run()
