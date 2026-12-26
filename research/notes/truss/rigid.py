from geom import *
import numpy as np
def dist(a,b,c=(0,0,0)):
    ab=sub(b,a);ac=sub(c,a)
    t=min(1.,max(0.,dot(ab,ac)/dot(ab,ab)))
    return norm(sub(ac,[v*t for v in ab]))*.675
def stat(e):
    idx=dict((p,k*3)for k,p in enumerate(sorted(set(a for x,y in e for a in [x,y]))))
    C=np.zeros([len(e),len(idx)*3])
    for i,(a,b) in enumerate(e):
        d=np.asarray(sub(a,b));u=d/np.linalg.norm(d)
        C[i,idx[a]:idx[a]+3]=u
        C[i,idx[b]:idx[b]+3]=-u
    s=np.linalg.svd(C,compute_uv=False)
    r=sum(s>1e-10)
    print(len(idx),len(e),r,'Mechanisms',len(idx)*3-6-r,'stress',len(e)-r,'min',round(s[r-1],5), 'length',sum(norm(sub(*p))*.675 for p in e), 'degree',Counter(Counter(p for pair in e for p in pair).values()))
if __name__=='__main__':
    stat(list(normals))
    for key in 'kihpPH':
        extra=sorted(set(tuple(sorted((pts['o'],pts[key])))for _,pts in octants()))
        print(key,len(extra),'gaps,mm',min(dist(*e) for e in extra)*1000-.58*675, 'rodlen',norm(sub(*extra[0]))*.675)
        stat(list(normals)+extra)
    e={p for p in normals if 'o' not in {ident[v] for v in p}}
    from math import atan2
    for sign in [-1,1]:
        p=sorted([p for p in ident if ident[p] in 'mndt' and p[1]*sign>0],key=lambda p:atan2(p[2],p[0]))
        for a in p[2:-1]: e.add(tuple(sorted((p[0],a))))
    stat(e)
