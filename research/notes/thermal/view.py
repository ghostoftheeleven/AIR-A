"""Silhouette projection of nominal AIR-A shell, incl. apertures before diffuse redistribution.
All ray intersections via triangle intervals. External receiver is a Lambertian plane rectangle.
"""
import math
import numpy as np
from functools import lru_cache
from research.shell import triangles

TRI=.675*np.array([xyz for role,*xyz in triangles()])
P=TRI.reshape(-1,3)
IND=np.arange(P.shape[0]).reshape(-1,3)
@lru_cache(None)
def gauss(n):
    return np.polynomial.legendre.leggauss(n)

def silhouette(uv,perspective=True,order=3):
    # Split width at projected vertices. At each u, unite triangle spans in v.
    x,y=uv.T
    edges=np.stack([IND,IND[:,[1,2,0]]],axis=-1).reshape(-1,2)
    i,j=edges.T
    # Include all edges to avoid missing a triangle at a vertical segment.
    fi=x[j]-x[i]
    lo=np.minimum(x[i],x[j])
    hi=np.maximum(x[i],x[j])
    slopes=(y[j]-y[i])/np.where(fi==0,1.,fi)
    intercept=y[i]-slopes*x[i]
    cuts=np.unique(np.round(x,13))
    whole=0.
    nn,ww=gauss(order)
    for a,b in zip(cuts[:-1],cuts[1:]):
        mid=(a+b)*.5
        ids=np.nonzero((lo<mid)&(hi>mid))[0]
        if not len(ids):
            continue
        assert len(ids)%2==0 and np.all(np.diff((ids//3).reshape(-1,2),axis=1)==0)
        s=slopes[ids].reshape(-1,2)
        t=intercept[ids].reshape(-1,2)
        for p,w in zip(nn,ww):
            u=mid+(b-a)*.5*p
            v=u*s+t
            lower=np.minimum(v[:,0],v[:,1])
            upper=np.maximum(v[:,0],v[:,1])
            sort=np.argsort(lower)
            lower=lower[sort]
            upper=np.maximum.accumulate(upper[sort])
            # Remove covered parts of each successive interval.
            lower[1:]=np.maximum(lower[1:],upper[:-1])
            if perspective:
                z=1+u*u
                d=math.sqrt(z)
                def F(vv):
                    return .5/z*(vv/(z+vv*vv)+np.arctan(vv/d)/d)
                segment=(F(upper)-F(lower)).sum()
            else:
                segment=(upper-lower).sum()
            whole+=.5*(b-a)*w*segment
    return whole

def human_area(d,w=.45,h=1.5,centre_z=-.40,order=5,sub=2):
    xx,xw=gauss(order)
    zz,zw=gauss(order*2)
    out=0.
    assert np.min(d+P[:,1])>0
    for s,i in zip(xx,xw):
        for t,j in zip(zz,zw):
            uv=(P[:,[0,2]]-np.array([.5*w*s,.5*h*t+centre_z]))/(d+P[:,1,None])
            out+=i*j*silhouette(uv,True,sub)
    return out*w*h/(4*math.pi)
def exposed(n=5):
    x,w=gauss(n)
    total=0.
    for i,s in zip(x,w):
        phi=(i+1)*math.pi/4
        cp,sp=math.cos(phi),math.sin(phi)
        for j,t in zip(x,w):
            mu=(j+1)*.5
            basis=np.array([[-sp,cp,0.],[-cp*mu,-sp*mu,math.sqrt(1-mu*mu)]])
            total+=s*t*silhouette(P@basis.T,False,2)
    return total*.25

if __name__=='__main__':
    print('Top and front',silhouette(P[:,[0,1]],False),silhouette(P[:,[0,2]],False),flush=True)
    for n in [4,6]:
        print('exposure',n,exposed(n)*4/5.5070808433,flush=True)
        for d in [.9,1.2,2.]:
            print('effective m2',n,d,human_area(d,order=n),flush=True)
    print('horizontal centres',human_area(1.2,centre_z=0.,order=5),flush=True)
