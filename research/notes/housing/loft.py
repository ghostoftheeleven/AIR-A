"""Ruled transitions to rectangular screen from each end collar. SI outputs as labelled."""
from ports import *
import sys
sys.path.insert(0,'/home/speedy/develop/AIR-A')
from research import shell as sh
def loft(j=0,N=96):
    rect=ports(j)
    a,b=norm(rect[1]-rect[0]),norm(rect[2]-rect[1])
    length=2*(a+b)
    offsets=[0,b*.5,b*.5+a,b*1.5+a,b*1.5+2*a,length]
    corners=np.vstack([[(rect[1]+rect[2])*.5],rect[[2,3,0,1]],[(rect[1]+rect[2])*.5]])
    pos=np.array(sorted(set(np.round(np.r_[offsets,np.linspace(0,length,N+1)],8))))
    out=np.column_stack([np.interp(pos,offsets,col) for col in corners.T])
    alpha=2*pi*pos/length
    ring=np.column_stack([np.cos(alpha)*70,np.full(len(pos),60*(1-2*j)),np.sin(alpha)*70])
    return pos,ring,out

def area2(P):
    return .5*norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1)

def mesh(j=0,N=96,segments=4):
    pos,ring,out=loft(j,N)
    p=ring[:,None,:]+(out-ring)[:,None,:]*np.linspace(0,1,segments+1)[None,:,None]
    F=[]
    for i in range(len(p)-1):
        for k in range(segments):
            F+=[[p[i,k],p[i+1,k],p[i+1,k+1]],[p[i,k],p[i+1,k+1],p[i,k+1]]]
    return p,np.array(F)

def section(j):
    rect=ports(j)
    A=norm(rect[1]-rect[0])*74
    A1=pi*70**2
    center=rect.mean(axis=0)
    # outer normal of rectangle
    normal=Qworld@np.r_[-line(j)[-1],0]
    axis=np.array([0.,(1-2*j),0.])
    F=(A1*axis-normal*A)*1e-6
    M=-np.cross(center,normal*A)*1e-6
    return F,M,A,normal
def shell():
    t=[];names=[]
    for name,a,b,c in sh.triangles():
        tri=np.array([a,b,c])*675
        if np.max(tri[:,0])<200 or np.max(tri[:,1])<-1:continue
        tri[:,2]+=np.sign(tri[:,2])*10
        t.append((tri-Pc)@Qworld.T)
        names.append(name)
    return np.array(t),names
def rods():
    out=[]
    for line0 in csv.DictReader((WD.parent/'air-a-cradle'/'full_geometry.csv').open()):
        a,b=[local(np.array([float(line0[p+'_'+x+'_m'])*1000 for x in 'xyz']))for p in 'AB']
        if max(a[0],b[0])<-250:continue
        out.append((line0['label'],a,b,float(line0['dimension_mm'])*(.5 if 'DPP' in line0['material'] else .5*sqrt(2))))
    return out
def neartri(T,p):
    a,b,c=T;v=b-a;w=c-a
    n=np.cross(v,w);nn=n@n
    ap=p-a
    u=ap@np.cross(w,n)/nn
    vv=ap@np.cross(n,v)/nn
    valid=(u>=0)&(vv>=0)&(u+vv<=1)
    dist=np.where(valid,abs(ap@n)/sqrt(nn),np.inf)
    for p0,p1 in [(a,b),(b,c),(c,a)]:
        d=p1-p0
        L=(p-p0)@d/(d@d)
        dvec=p-p0-np.clip(L[:,None],0,1)*d
        dist=np.minimum(dist,np.sqrt(np.sum(dvec*dvec,axis=1)))
    k=np.argmin(dist)
    return float(dist[k]),k
def near_rod(p):
    results=[]
    for nm,a,b,r in rods():
        d=b-a
        L=(p-a)@d/(d@d)
        dvec=p-a-np.clip(L[:,None],0,1)*d
        ds=np.sqrt(np.sum(dvec*dvec,axis=1))
        k=np.argmin(ds)
        results.append((float(ds[k]-r),nm,k))
    return sorted(results)
def analysis(j,N=128,k=24):
    P,T=mesh(j,N,k)
    pts=P.reshape(-1,3)
    F,M,A,normal=section(j)
    area=area2(T).sum()/1e6
    source,base,mouth=loft(j,N)
    overlap=(abs(mouth[:,1])<60)
    inward=np.sum((mouth-base)[:,[0,2]]*base[:,[0,2]],axis=1)/70
    tri,names=shell()
    val,surf,indx=min((neartri(t,pts)[0],nm,ix)for ix,(t,nm) in enumerate(zip(tri,names)))
    rodsg=near_rod(pts)
    min_sphere=norm(pts@Qworld+Pc,axis=1).min()-391.5
    length=norm(mouth-base,axis=1)
    print('area',area,'min outward radial derivative',min(inward[overlap]),'generator min max',min(length),max(length))
    print('Force N/Pa',F,'torque N.mm/Pa',M,'A mm2',A,'norm',normal)
    print('near shell',val,surf,'near rods',rodsg[:3],'near gas',min_sphere)
    print('closest rod',pts[rodsg[0][-1]])
    return P
if __name__=='__main__':
    from scipy.spatial import cKDTree
    A=analysis(0)
    B=analysis(1)
    D,I=cKDTree(A.reshape(-1,3)).query(B.reshape(-1,3))
    print("Inter-loft distance",min(D))
