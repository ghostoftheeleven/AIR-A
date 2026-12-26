import numpy as np
import geometry_fit as g
from math import pi
from numpy.linalg import norm

def rlow_at(z,lo=0.,rbelt=1.e5):
    # More robust lower radius from every real edge and interior contour in the vertical plane.
    rlo=np.full(len(z),np.inf)
    tags=np.full(len(z),'',dtype='<U30')
    for tri in g.shell_obs(lo=lo,hi=lo):
        t=tri.v
        edge=[]
        for k in range(3):
            a,b=t[k],t[(k+1)%3]
            if a[2]==b[2]:continue
            s=(z-a[2])/(b[2]-a[2])
            p=a+s[:,None]*(b-a)
            edge.append((p,(s>=-1e-12)&(s<=1+1e-12)))
        for i,(a,amask) in enumerate(edge):
            for b,bmask in edge[:i]:
                delta=b[:,:2]-a[:,:2]
                den=(delta**2).sum(1)
                u=(-(a[:,:2]*delta).sum(1)/np.maximum(den,1e-15)).clip(0.,1.)
                rad=norm(a[:,:2]+u[:,None]*delta,axis=1)
                mask=amask&bmask&(rad<rlo)
                rlo[mask]=rad[mask]
                tags[mask]=tri.name
    tags[rlo>rbelt]='Belt'
    rlo=np.minimum(rlo,rbelt)
    return rlo,tags

if __name__=='__main__':
 z=np.linspace(0.,.4266,10001)
 for lo in [0.,-.010]:
    zz=z[z<=z[-1]+lo]
    r,tag=rlow_at(zz,lo,.395352)
    print('Unimodal upper Riemann bound L',2*pi*np.sum(np.diff(zz)*np.minimum.accumulate(r)[:-1]**2)*1000)
    if lo==0:
        for i in np.arange(0,10001,400):
            a=zz[i]
            s=min(1.,a/.406)
            print(round(a*1000,2),round(r[i]*1000,2),tag[i],round(g.Barrel(.390,.406,.27).rho(s)*1e3,1))
