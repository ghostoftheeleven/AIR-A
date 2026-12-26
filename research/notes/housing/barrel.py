"""Independent lightweight stationary shroud surrogate. mm, N, MPa, radians.
Q4 in-plane panels on a cylindrical grid, curvature by slope differences along
generators and circumferences. Zero Poisson coupling, no torsional bending.
No contact, adhesive creep, imperfections or certification. See README.md.
"""
from loads import *
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu,eigsh,LinearOperator

@dataclass
class Model:
    n:int=72
    nz:int=12
    R:float=69.82
    th:float=.2
    E:float=1883.4
    ratio:float=.015
    srat:float=.037
    ring_radial:float=1.4
    ring_axial:float=4.0
    center_radial:float=1.2
    center_axial:float=3.
    mid:bool=True
    lips:bool=False
    extra:bool=False
    pad_t:float=-25.
    pad_r:float=10.5
    offset:float=40
    phi:float=0
    spoke_d:float=.50
    upgrade:bool=False
    sh_mass:float=2.4
    system:float=10.7
    core_t:float=-11.
    thrust_t:float=-6.
    ecarbon:float=140000.
    ring_eff:float=1.
    brace:int=0
    brace_d:float=.50
    brace_mod:float=1.
    cap_d:float=0.
    cap_eff:float=.6
    support_t:float=52.
    flex_tube:str='aligned'
    transitions:bool=False
    trans_m:float=2.0
    aperture_tension:float=.55
    prop_rad:float=63.50
    def index(self,y,a):
        j=int(np.argmin(abs(self.z-y)))
        i=int(np.argmin(abs((self.a-a+pi)%(2*pi)-pi)))
        assert abs(self.z[j]-y)<1e-5 and abs((self.a[i]-a+pi)%(2*pi)-pi)<1e-5
        return j*self.na+i
    def hoop(self,y):
        if self.lips and abs(abs(y)-60)<1e-7: return .8,2.
        if abs(abs(y)-52)<1e-7: return self.ring_radial,self.ring_axial
        if self.mid and abs(y)<1e-7: return self.center_radial,self.center_axial
        if self.extra and abs(abs(y)-26)<1e-7: return .8,2.
        return 0.,0.
    def mesh(self):
        a=list(np.arange(self.n)*360./self.n)+[225.,242.,254.,135.]
        self.spokes=[]
        for j in range(3):
            v=self.phi+j*120
            pp=np.array([self.pad_r*cos(radians(v)),self.pad_t,self.pad_r*sin(radians(v))])
            for ss in [-1,1]:
                aa=(v+ss*self.offset)%360
                a.append(aa)
                self.spokes.append((pp,aa))
        if self.brace:a.extend(list(np.arange(self.brace)*360/self.brace))
        self.a=np.deg2rad(np.array(sorted(set(np.round(a,8)))))
        self.na=len(self.a)
        self.z=np.array(sorted(set(np.round(np.r_[-60.,60.,np.linspace(-52,52,self.nz+1),-26.,26.],7))))
        self.nn=len(self.z)*self.na
        self.p=np.array([[self.R*cos(a0),y,self.R*sin(a0)] for y in self.z for a0 in self.a])
        self.v=np.c_[np.cos(self.a),np.zeros(self.na),np.sin(self.a)]
        self.ids=int(3*self.nn+(4 if self.brace else 0))
        self.total=self.ids+6
        self.arr=[];self.geom=[];self.resp=[];self.legs=[]
    def block(self,ids,sub,water=False):
        ids=np.array(ids,dtype=int)
        (self.geom if water else self.arr).append((np.repeat(ids,len(ids)),np.tile(ids,len(ids)),np.asarray(sub).ravel()))
    def matrix(self,water=False):
        i,j,b=map(np.concatenate,zip(*(self.geom if water else self.arr)))
        return coo_matrix((b,(i,j)),shape=(self.total,self.total)).tocsc()
    def axial(self,pos,d,e,dr):
        # pos: 3D position or None for anchored. pad rigid body at t=-25
        dist=norm(d)
        dh=d/dist
        h=(dh if pos is None else np.r_[dh,-dh,-np.cross(pos-np.array([0,self.pad_t,0]),dh)])
        dof=list(range(3*e,3*e+3))+([] if pos is None else list(range(self.ids,self.total)))
        A,I=rod(*dr)
        k=self.ecarbon*A/dist
        self.block(dof,k*np.outer(h,h))
        row=np.zeros(self.total); row[dof]=k*h
        self.legs.append((row,pi*pi*self.ecarbon*I/dist**2,dist))
    def build(self):
        self.mesh()
        self.F=np.zeros((self.total,24)) # gravity, +/- thrust y,z, torque y, dp, half dp, cos,sin, FX, t-separated
        self.rim=[]
        E=self.E
        na=self.na
        ey=np.array([0.,1.,0.])
        ring_mass=0
        rho=100*1e-6 # g/mm3
        M=np.zeros((self.nn,))
        pidx=lambda k:np.arange(3*k,3*k+3)
        for j,y in enumerate(self.z):
            dh1=(y-self.z[j-1] if j>0 else 0.)
            dh2=(self.z[j+1]-y if j<len(self.z)-1 else 0.)
            height=.5*(dh1+dh2)
            rr,bb=self.hoop(y)
            ring_mass+=2*pi*(self.R-.5*self.th-.5*rr)*rr*bb*rho
            for i,alpha in enumerate(self.a):
                im=(i-1)%na
                ip=(i+1)%na
                n=j*na+i
                m=j*na+im
                f=j*na+ip
                a=self.p[n]; b=self.p[f]
                length=norm(b-a)
                q=(b-a)/length
                s=norm(a-self.p[m])
                dl=.5*(length+s)
                n0=self.v[i]
                nplus=(self.v[i]+self.v[ip]);nplus/=norm(nplus)
                nminus=(self.v[im]+self.v[i]);nminus/=norm(nminus)
                M[n]+=dl*height*self.th*rho+dl*rr*bb*rho
                # pressure load 1 Pa, projected strip normal, no end caps
                for col,mult in enumerate([1.,np.sign(y),cos(alpha),sin(alpha),cos(2*alpha),sin(2*alpha)],4):
                    self.F[pidx(n),col]=mult*1e-6*dl*height*n0
                # bounding pressure: each half-cylinder split into quadrants, sampled pressure per node.
                for ss,wt in ([(0,1)] if y<0 else [(1,1)] if y>0 else [(0,.5),(1,.5)]):
                    sector=alpha*2/pi
                    sectors=[(int(sector)%4,1)]
                    if abs(sector-round(sector))<1e-8:
                        sectors=[(int(round(sector))%4,.5),((int(round(sector))-1)%4,.5)]
                    for k0,wm in sectors:
                        self.F[pidx(n),16+ss*4+k0]+=wt*wm*1e-6*dl*height*n0
                # hoop membrane and curvature. Ring at same computational radius, neglect radial offset.
                capA=rod(self.cap_d)[0] if abs(abs(y)-52)<1e-7 else 0.
                if rr>0:
                    u=np.r_[q,-q]
                    self.block(np.r_[pidx(n),pidx(f)],(self.ring_eff*E*bb*rr+2*capA*self.ecarbon*self.cap_eff)/length*np.outer(u,u))
                u=np.r_[nminus/s,-nplus/length-nminus/s,nplus/length]
                B=E/12*(self.ratio*height*self.th**3+self.ring_eff*bb*rr**3)+2*capA*self.ecarbon*self.cap_eff*(.5*(rr-self.cap_d))**2
                self.block(np.r_[pidx(m),pidx(n),pidx(f)],B/dl*np.outer(u,u))
                # Geometric stiffness proxy for a uniform 1 Pa external pressure with N_theta=p R.
                um=np.r_[nplus,-nplus]
                self.block(np.r_[pidx(n),pidx(f)],1e-6*self.R*height/length*np.outer(um,um),True)
                if j>0 and j+1<len(self.z):
                    u=np.r_[n0/dh1,-n0*(1/dh1+1/dh2),n0/dh2]
                    self.block(np.r_[pidx(n-na),pidx(n),pidx(n+na)],E*dl*self.th**3/(12*height)*np.outer(u,u))
                if dh2==0:continue
                # Q4: order [0,0], [1,0], [1,1], [0,1]. Gauss 2x2.
                ids=np.r_[pidx(n),pidx(f),pidx(f+na),pidx(n+na)]
                ki=np.zeros((12,12))
                for u,v in product([.5-.5/sqrt(3),.5+.5/sqrt(3)],repeat=2):
                    dxi=np.array([v-1,1-v,v,-v])/length
                    deta=np.array([u-1,-u,u,1-u])/dh2
                    ex=(dxi[:,None]*q).ravel()
                    ey1=(deta[:,None]*ey).ravel()
                    exy=(dxi[:,None]*ey+deta[:,None]*q).ravel()
                    ki+=E*self.th*length*dh2*.25*(self.ratio*np.outer(ex,ex)+np.outer(ey1,ey1)+self.srat*np.outer(exy,exy))
                self.block(ids,ki)
        self.ring_mass=ring_mass
        self.shell_mass=2*pi*self.R*120*self.th*rho
        self.F[2:3*self.nn:3,0]=-M*self.sh_mass/M.sum()*.00980665
        # first six external cradle rods
        for j,(P,Q) in enumerate(zip(pin,end)):
            idx=self.index(Q[1],atan2(Q[2],Q[0]))
            self.rim.append(idx)
            self.axial(None,self.p[idx]-P,idx, (1.,.5) if ((self.upgrade==1 and j in (0,3)) or (self.upgrade==2 and j in (0,1,3,4)) or self.upgrade==3) else (.70,.30))
        # six motor support rods ending at a common rigid pad
        for p,phi in self.spokes:
            idx=self.index(-52.,radians(phi))
            at=self.p[idx].copy()
            at[[0,2]]*=(self.R-self.ring_radial-.5*self.th)/self.R
            self.axial(p,at-p,idx,(self.spoke_d,0.))
        if self.brace:
            for m,t0 in enumerate([-52,52]):
                for a0 in np.arange(self.brace)*2*pi/self.brace:
                    ix=self.index(t0,a0)
                    ids0=np.r_[ix*3,ix*3+2,self.nn*3+2*m,self.nn*3+2*m+1].astype(int)
                    B=np.array([cos(a0),sin(a0),-cos(a0),-sin(a0)])
                    kk=self.ecarbon*rod(self.brace_d)[0]*self.brace_mod/self.R
                    self.block(ids0,kk*np.outer(B,B))
                    row=np.zeros(self.total)
                    row[ids0]=kk*B
                    self.legs.append((row,pi**2*self.ecarbon*rod(self.brace_d)[1]/self.R**2,self.R))
        self.F[-4,0]=-(self.system-self.sh_mass)*.00980665
        self.F[-3,0]=(self.core_t-self.pad_t)*self.F[-4,0]
        self.F[-5,1]=1
        self.F[-4,2]=1
        self.F[-3,2]=self.thrust_t-self.pad_t
        self.F[-2,3]=1
        self.F[-6,10]=1
        self.F[-1,10]=-(self.thrust_t-self.pad_t)
        for j,y in enumerate([-52.,52.]):
            k=np.argmin(abs(self.z-y))
            self.F[3*na*k+1:3*na*(k+1):3,11+j]=1/na
        if self.transitions:
            from diaphragm import battens
            # pressure-free tension column 13 and pressure per Pa for either end
            for h in range(2):
                base,low,up,Ffix,*_=battens(h,0,T=self.aperture_tension)
                Fchange=battens(h,1,T=self.aperture_tension)[3]-Ffix
                Fgravity=np.array([0,0,-self.trans_m*.00980665/(4*len(low))])
                for anchor,force,increment in zip(low,Ffix,Fchange):
                    # distribute exactly to the two adjacent rim nodes by angle.
                    # tiny moment difference from the polygon; tracked in verify script.
                    phi=atan2(anchor[2],anchor[0])%(2*pi)
                    ib=int(np.searchsorted(self.a,phi))%na
                    ia=(ib-1)%na
                    q=((phi-self.a[ia])%(2*pi))/((self.a[ib]-self.a[ia])%(2*pi))
                    if q>1+1e-7: raise ValueError(q)
                    for ii,wt in [(ia,1-q),(ib,q)]:
                        k=self.index(anchor[1],self.a[ii])
                        self.F[3*k:3*k+3,13]+=force*wt
                        self.F[3*k:3*k+3,14+h]+=increment*wt
                        self.F[3*k:3*k+3,0]+=Fgravity*wt
        self.K=self.matrix()
        self.LU=splu(self.K)
        self.D=self.LU.solve(self.F)
        self.error=np.max(abs(self.K@self.D-self.F))
        assert self.error<5e-6
        self.pcrit=np.array([i[1]for i in self.legs])
        self.reactions=np.array([i[0]@self.D for i in self.legs])
        self.lengths=np.array([i[2]for i in self.legs])
        self.radial=[]
        self.checkidx=[]
        # residual gap, skin or hoop to moving axis at any axial station
        for j,y in enumerate(self.z):
            if abs(y)>26+1e-4:continue
            rr,bb=self.hoop(y)
            axis_app=self.D[-6:-3]+(y-self.pad_t)*np.vstack([-self.D[-1],np.zeros(24),self.D[-3]])
            datum=self.D[3*na*j:3*na*(j+1)].reshape(na,3,-1)
            dr=-np.sum((datum-axis_app[None,:,:])*self.v[:,:,None],axis=1)
            self.radial.append((self.R-.5*self.th-rr-self.prop_rad,dr))
            self.checkidx.extend([(y,degrees(a)) for a in self.a])
        self.dr=np.concatenate([x[1] for x in self.radial],axis=0)
        self.base=np.repeat([x[0]for x in self.radial],na)
        return self
    def p_buck(self):
        # Max G/K leads to approximate external pressure eigenvalue.
        G=self.matrix(True)
        op=LinearOperator(self.K.shape,matvec=lambda v:self.LU.solve(v))
        vals,V=eigsh(G,k=2,M=self.K,Minv=op,which='LA',tol=2e-5,v0=np.random.default_rng(4).normal(size=self.total))
        return float(1/np.max(vals))
    def summary(self,X):
        X=np.array(X)
        legs=self.reactions@X.T
        closing=self.dr@X.T
        margin=self.base[:,None]-closing
        u=self.D[-6:-3]@X.T
        om=self.D[-3:]@X.T
        rotor=u+(self.thrust_t-self.pad_t)*np.vstack([-om[2],np.zeros_like(om[2]),om[0]])
        cidx,widx=np.unravel_index(np.argmin(margin),margin.shape)
        util=-legs/self.pcrit[:,None]
        return dict(max_leg_N=float(-np.min(legs[:6])),cradle_util=float(np.max(util[:6])),
                brace_util=float(np.max(util[12:])) if self.brace else 0.,max_spoke_N=float(-np.min(legs[6:12])),spoke_util=float(np.max(util[6:12])),
                max_spoke_tens_N=float(np.max(legs[6:12])),moving_center_mm=float(np.max(norm(rotor,axis=0))),
                max_slope_deg=float(degrees(np.max(norm(om[[0,2]],axis=0)))),
                peak_wall_inward_mm=float(np.max(closing)),min_gap_mm=float(np.min(margin)),
                gap_at_t_mm=self.checkidx[cidx][0],gap_at_degrees=self.checkidx[cidx][1],
                max_center_axial_mm=float(np.max(abs(rotor[1]))),
                max_center_lateral_mm=float(np.max(norm(rotor[[0,2]],axis=0))),
                peak_tip_axial_mm=float(np.max(abs(rotor[1])+self.prop_rad*norm(om[[0,2]],axis=0))))
def basis(t=30,q=1,p=2.5,angles=(-30,0,30),which=('half','all'),bias=0,axial=0,mult=1):
    X=[]
    for i,j,k,s,name in product([-1,1],[-1,1],angles,[-1,1],which):
        v=np.zeros(24)
        v[:4]=[mult,i*t*cos(radians(k))*.001,t*sin(radians(k))*.001,j*q]
        v[{'all':4,'half':5,'cos':6,'sin':7,'cos2':8,'sin2':9}[name]]=s*p
        v[10]=bias*.001
        v[13]=1
        v[14]=v[4]+v[5]
        v[15]=v[4]-v[5]
        v[11]=s*axial
        v[12]=-s*axial
        X.append(v)
    return np.array(X)
if __name__=='__main__':
    m=Model().build()
    print(m.total,m.error,m.ring_mass,m.shell_mass)
    print('spokes Pcr',m.pcrit)
    print("Pcr proxy",m.p_buck())
    for x in [basis(0,0,0),basis(),basis(100,4,10),basis(100,4,10,which=('cos','sin')),basis(0,0,10,which=('cos2','sin2'))]:
        print(m.summary(x))
