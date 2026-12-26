"""Outer bounds via axisymmetric supporting lines, or via a prescribed concentric core.
These are mathematical inequalities for each stated class, not solved free membrane models."""
import math, numpy as np
from numpy.linalg import norm
import geometry_fit as g

def belt_limit(j=0.,rod=True):
    dims=g.sides0
    exact=[]
    for (a,b,k),width in zip(g.mb,dims):
        if k!='cross':continue
        R=norm((g.nd[a]+g.nd[b])*.5)
        exact.append(R-(width*.001/math.sqrt(2) if rod else 0)-j)
    return min(exact)

def upper_rot(lo=0.,gs=0.,gb=0.,rod=True,bins=12000):
    # Profiles r(z)=r(-z) nonincreasing and concave between poles.
    R=belt_limit(gb,rod)
    P=g.shell.vertices()
    a,b,c=[np.array(P[k])*.675 for k in ('N','S','I')]
    for p in (a,b,c):p[2]+=lo
    H=a[2]-gs
    k=(a[2]-b[2])/b[0]
    zbreak=b[2]-gs
    # shell edge I-S yields r + s z <= inf (r_i + s z_i) - gs sqrt(1+s²).
    # bound over each slope interval using sampled upper majorant at its upper endpoint.
    zedge=np.linspace(c[2],b[2],801)
    edge=c+np.linspace(0,1,len(zedge))[:,None]*(b-c)
    redge=norm(edge[:,:2],axis=1)
    def integral(h,s):
        # analytic integral of square of clipped piecewise-linear radius
        cut=[0.,H,zbreak]
        if s>0: cut+=[(h-R)/s,h/s]
        if 1/k!=s: cut+=[(H/k-h)/(1/k-s)]
        cut+=[H-k*R]
        cut=sorted({min(H,max(0.,x))for x in cut})
        v=0.
        for y,z in zip(cut,cut[1:]):
            def radial(u):
                return max(0.,min(R,h-s*u,(H-u)/k if y>=zbreak else math.inf))
            r0,r1=radial(y),radial(z)
            v+=(z-y)*(r0*r0+r0*r1+r1*r1)/3
        return 2*math.pi*v
    sMax=5.
    ds=sMax/bins
    sl=np.arange(bins)*ds
    up=sl+ds
    intercept=np.array([np.min(redge+x*zedge) for x in up])-gs*np.sqrt(1.+sl*sl)
    sol=[integral(h,s) for h,s in zip(intercept,sl)]
    # Larger slope or separation by a horizontal plane implies zmax bounded by I.
    end=2*math.pi*R**2*(c[2]+redge[0]/sMax)
    assert end<max(sol)
    return dict(travel_low_mm=lo*1000,shell_mm=gs*1.e3,bar_buffer_mm=gb*1000,
        use_rod_capsules=rod,intervals=bins,z_cap_m=H,r_belt_m=R,
        upper_L=1000*max(sol),slope_lower=sl[int(np.argmax(sol))],slope_step=ds,tail_L=end*1.e3)

def rays_bound(core=.38,n=72,d=14):
    # Convex K contains centred ball of radius core, no further symmetry assumed.
    # Each obstacle point q can be separated by a support plane inclined no further
    # than acos(core/|q|) from q. Unit sphere tiles padded by maximum geodesic radius.
    P=[]
    for o in g.shell_obs(0,0):
        a,b,c=o.v
        for i in range(d+1):
            for j in range(d+1-i):
                P.append(a+(b-a)*i/d+(c-a)*j/d)
    # equatorial midpoints of cross braces mirrored in all X/Y quadrants
    raw=[(g.nd[a]+g.nd[b])*.5 for a,b,k in g.mb if k=='cross']
    for q in raw:
        if np.min(q[:2])>0:
            for sx in [-1,1]:
                for sy in [-1,1]:
                    assert min(norm(q*[sx,sy,1]-p)for p in raw)<1.e-9
            P.append(q)
    P=np.unique(np.round(P,12),axis=0)
    rad=norm(P,axis=1)
    keep=rad<.565
    P,rad=P[keep],rad[keep]
    assert np.min(rad)>core
    P=P/rad[:,None]
    beta=np.arccos(core/rad)
    dth=.5*math.pi/n
    side=(np.arange(n)+.5)*dth
    total=0.;largest=0.;smallest=1.
    for t in side:
        # Spherical line element, using worst case sin(theta) in tile.
        delta=.5*dth*math.sqrt(1.+math.sin(t+.5*dth)**2)
        w=np.stack([np.cos(side)*math.sin(t),np.sin(side)*math.sin(t),np.full(n,math.cos(t))],axis=1)
        best=(np.arccos(np.clip(w@P.T,-1.,1.))+beta).min(axis=1)+delta
        assert np.max(best)<math.pi/2
        limit=core/np.cos(best)
        total+=8./3.*dth*(math.cos(t-.5*dth)-math.cos(t+.5*dth))*sum(limit**3)
        largest=max(largest,max(limit))
        smallest=min(smallest,min(limit))
    return dict(core_mm=core*1000,n=n,tri_d=d,obstacles=len(P),radius_largest_mm=largest*1000,radius_smallest_mm=smallest*1000,
                upper_L=1000*min(total,g.shell.mesh_geometry()[1]*.675**3))

def gainbound(row):
    # universal lower bound on bare mass via isoperimetric inequality, plus common 5g fittings.
    v=row['upper_L']
    aa=(36*math.pi*(v*.001)**2)**(1/3)
    return dict(**row,lift_g=g.LIFT*.90*v,min_film_at_V_g=aa*18,after_bare_film_and_5g_upper_g=g.LIFT*.90*v-aa*18-5)

if __name__=='__main__':
 rows=[]
 for lo in [0.,-.010]:
    for gs,gb,rod in [(0.,0.,False),(0.,0.,True),(.010,.004,True),(.008,.004,True),(.012,.005,True)]:
        rec=gainbound(upper_rot(lo,gs,gb,rod))
        print(lo,gs,gb,rod,'rot, upper L',round(rec['upper_L'],3),flush=True)
        rows.append(rec)
 g.save('upper_rot',rows)
 rows=[]
 for core in [.35,.38,.39]:
    vv=gainbound(rays_bound(core))
    print('core',vv,flush=True)
    rows.append(vv)
 g.save('upper_convex',rows)
