from geometry_fit import *
from scipy.integrate import quad
from scipy.optimize import brentq

@dataclass
class Shoulder:
 R:float
 C:float
 lam:float    # fraction high power
 k:float      # high power, ≥ 2
 def volume(self):
    return 2*math.pi*self.R**2*self.C*(2./3.+self.lam*(1./3.-1./(self.k+1)))
 def u(self,s):
    return (1-self.lam)*(1-s*s)+self.lam*(1-np.abs(s)**self.k)
 def rho(self,s): return self.R*np.sqrt(np.maximum(0.,self.u(s)))
 def point(self,t):
    s=np.sin(t); co=np.cos(t)
    rr=self.rho(s)
    dr=-self.R**2*((1-self.lam)*s+.5*self.lam*self.k*s*np.abs(s)**(self.k-2))*co/rr
    return rr,self.C*s,dr,self.C*co
 def support(self,n):
    nx,ny,nz=n
    xy=math.hypot(nx,ny)
    az=abs(nz)
    if xy<1.e-13:
        return az*self.C,np.array((0.,0.,self.C*np.sign(nz)))
    u0,u1=0.,1.
    l,k=self.lam,self.k
    for _ in range(54):
        u=(u0+u1)/2
        w=(1-l)*(1-u*u)+l*(1-u**k)
        d=az*self.C*math.sqrt(max(0.,w))-xy*self.R*((1-l)*u+.5*l*k*u**(k-1))
        if d>0:u0=u
        else:u1=u
    # Monotone interval supports upper bounding both factors.
    rr=self.rho(u)
    h=xy*self.rho(u0)+az*self.C*u1
    return h,np.array((nx*rr/xy,ny*rr/xy,self.C*u*np.sign(nz)))
 def vector_support(self,n):
    xy=norm(n[:,:2],axis=1)
    az=np.abs(n[:,2])
    l,k=self.lam,self.k
    a,b=np.zeros(len(xy)),np.ones(len(xy))
    for _ in range(32):
        u=(a+b)/2
        cmp=az*self.C*np.sqrt(self.u(u))>xy*self.R*((1-l)*u+.5*l*k*u**(k-1))
        a=np.where(cmp,u,a)
        b=np.where(cmp,b,u)
    return xy*self.rho(u)+az*self.C*u
 def clone(self,f):
    return Shoulder(self.R*f,self.C*f,self.lam,self.k)
 def curvature(self,s):
    # meridian/circumferential curvature ratio, finite poles by limit.
    l,k=self.lam,self.k
    w=self.u(s)
    L=(1-l)*s+.5*l*k*s**(k-1)
    M=1-l+.5*l*k*(k-1)*s**(k-2)
    return (w*M+L*L)/((self.C/self.R)**2*w+L*L)

def volume_l(shape):return 1000*shape.volume()
def ag(s,t):
    r,z,rp,zp=s.point(t)
    return math.hypot(rp,zp)
def integral(fn,a=-math.pi/2,b=math.pi/2):
    return quad(fn,a,b,epsabs=5.e-12,epsrel=1.e-11)[0]
def properties(s,N=N_GORE):
    def surface(t):
        r,z,rp,zp=s.point(t)
        return math.tau*r*math.hypot(rp,zp)
    def mer(t):
        return ag(s,t)
    def edge(t):
        r,z,rp,zp=s.point(t)
        return math.hypot(rp*math.sqrt(1.+math.pi**2/N**2),zp)
    area=integral(surface)
    L=integral(mer)
    E=integral(edge)
    max_width=math.tau*s.R/N
    return dict(vol_L=volume_l(s),area_m2=area,meridian_m=L,gore_max_mm=max_width*1000,
        edge_m=E,total_seam_m=N*E,edge_excess_pct=(E/L-1)*100,film_g=area*SKIN,lap_g=.008*SKIN*E*N,
        adhesive_g=2*.008*20*E*N,cell_g=area*SKIN+N*E*SEAMF+5,
        lift_g=volume_l(s)*FILL*LIFT,after_cell_g=volume_l(s)*FILL*LIFT-area*SKIN-N*E*SEAMF-5,
        peak_curv_ratio=max(s.curvature(np.linspace(.0,1.,5001))))
def cap(s,W=1.75,A=.403,h=.095,N=20):
    def slope(t):
        rr,z,rp,zp=s.point(t)
        return zp*(A-rr)-rp*(h-z)
    t=brentq(slope,0.,math.pi/2-1.e-6)
    rr,z,rp,zp=s.point(t)
    tangent=math.hypot(A-rr,z-h)
    length=integral(lambda a:ag(s,a),t)+tangent
    area=integral(lambda a:math.tau*s.point(a)[0]*ag(s,a),t)
    cot=(A-rr)/(z-h)
    return dict(cap_r=rr,cap_z=z,cap_tangent_m=tangent,length_m=length,
        cap_m2=area,cup_g=area*1.10*10+20*.020*max(.20,tangent+.025)*10,
        cot=cot,V_N=W/N,H_N=W/N*cot,T_N=W/N*math.hypot(1,cot),proj_load_Pa=W/(math.pi*rr**2))

def vectors(s,n):
 if isinstance(s,Nested):
    odd=s.odd;i,j=(odd+1)%3,(odd+2)%3
    a=np.abs(n*np.array(s.radii)[None,:])
    u,v=s.p/(s.p-1),s.q/(s.q-1)
    return ((a[:,i]**u+a[:,j]**u)**(v/u)+a[:,odd]**v)**(1/v)
 return s.vector_support(n)

def optimize(mode='xz',shell_min=.010,rod_min=.004,lo=0.,monotone=False,Nit=8,use_belt=True,k=4):
    buf=dict(shell=shell_min,belt=rod_min,mount=.005 if shell_min else 0.,engine=.015 if shell_min else 0.,eye=.020 if shell_min else 0.)
    allobs=[*shell_obs(lo=lo),*equip()]
    if use_belt:allobs+=[*rods_obs()]
    obs=[]
    seen=set()
    for item in allobs:
        # Each radial, sign-symmetric support only needs a unique representative.
        p=item.nearest()
        if norm(p)-item.radius>.485: continue
        if item.kind=='belt' and item.role not in ['cross','post','rimU','rimD','spoke','rimM']:continue
        key=(tuple((np.abs(p)*1.e5).round().astype(int)),item.radius)
        if (key,item.role) in seen:continue
        obs.append(item)
        seen.add((key,item.role))
    n=np.array([unit(o.nearest())for o in obs])
    def rhs():
        return np.array([(o.v@v).min()-o.radius-buf[o.kind]for o,v in zip(obs,n)])
    if mode=='barrel':
        fun=lambda x:Shoulder(*x,k)
        x0=[.389,.394,.12]
        bounds=[(.34,.462),(.35,.44),(0.,.999999)]
    elif mode=='ellipsoid':
        fun=lambda x:Nested(tuple(x),2.,2.,1)
        x0=[.389,.389,.40]
        bounds=[(.30,.46)]*3
    elif mode=='superZ':
        fun=lambda x:Nested((x[0],x[0],x[1]),2.,x[2],2)
        x0=[.39,.40,2.]
        bounds=[(.35,.46),(.33,.46),(1.1,6.)]
    else:
        odd={'xz':1,'yz':0,'xy':2}[mode]
        fun=lambda x:Nested(tuple(x[:3]),x[3],x[4],odd)
        x0=[.389,.389,.40,2.,2.]
        bounds=[(.29,.46)]*3+[(1.25,6.),(1.25,6.)]
    for it in range(Nit):
        h=rhs()
        def constraints(x):
            obj=fun(x)
            g=h-vectors(obj,n)
            if monotone and mode=='barrel':
                g=np.r_[g,(1.90-obj.curvature(np.linspace(.0,1.,80)))]
            return g
        res=minimize(lambda x:-fun(x).volume(),x0,bounds=bounds,
                   constraints=dict(type='ineq',fun=constraints),method='SLSQP',
                   options={'ftol':1.e-11,'maxiter':70})
        s=fun(res.x)
        assert min(constraints(res.x))>-2.e-7,(mode,res)
        if norm(np.array(res.x)-np.array(x0))<3.e-7:break
        x0=res.x
        dt=constraints(res.x)[:len(obs)]
        for j,o in enumerate(obs):
            if dt[j]>.006:continue
            r=certificate(o,s.support)
            n[j]=np.array([r[t] for t in ['nx','ny','nz']])
    return s

if __name__=='__main__':
 for lo,ds,db in [(0.,.010,.004),(-.010,.008,.004),(0.,0.,0.)]:
    print('range',lo,ds,db,flush=True)
    for m in ['xz','yz','xy','ellipsoid','superZ',4,6,8,10,16,24]:
        s=optimize(mode=m if type(m)==str else 'barrel',shell_min=ds,rod_min=db,lo=lo,k=m)
        r=properties(s) if isinstance(s,Shoulder) else None
        print(m,round(volume_l(s),2),s if not isinstance(s,Nested) else np.round([*s.radii,s.p,s.q],6),
          (round(r['peak_curv_ratio'],3),round(r['after_cell_g'],2)) if r else '',flush=True)
