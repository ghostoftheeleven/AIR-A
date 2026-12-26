"""AIR-A cradle support estimates. Python, NumPy and SciPy. Reads research.shell from supplied path."""

from math import acos, asin, atan2, atanh, cos, degrees, hypot, pi, radians, sin, sqrt, tan
from scipy.optimize import brentq, linprog
from scipy.linalg import null_space

from itertools import product

from pathlib import Path

import sys,csv

import numpy as np

from numpy.linalg import norm,svd,solve

sys.path.insert(0,str(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path('/home/speedy/develop/AIR-A')))

from research import shell as sh

from research.flight_limits import G

scale=sh.SPAN_CM/200

r0=sh.GAS[0]*scale

r=r0*.9**(1/3)

R=scale*hypot(*sh.MODULE[:2])

C=np.array([R,0.,0.])

theta=atan2(sh.MODULE[1],sh.MODULE[0])

M=.0107

mass=sh.balance()

W=(mass['net_g']-mass['cell_g'])*G/1000

Wlight=(mass['net_g']-(mass['cell_m2']*18+5))*G/1000

V=mass['filled_l']*.001

rho_diff=.95*sh.G_PER_L

fan=.070

def world(P,sgnx=1,sgny=1):
    x,y,z=P
    return np.array([sgnx*(x*cos(theta)-y*sin(theta)),sgny*(x*sin(theta)+y*cos(theta)),z])

def line_dist(a,b,c=np.zeros(3)):
    ab=b-a;s=min(1.,max(0.,float((c-a)@ab/(ab@ab))))
    return norm(c-a-s*ab)

def seg_dist(a,b,c,d):
    u=b-a;v=d-c;w=c-a
    n=np.cross(u,v);s=n@n
    if s>1e-18:
        t=np.cross(w,v)@n/s;f=np.cross(w,u)@n/s
        if 0<=t<=1 and 0<=f<=1:return abs(n@w)/sqrt(s)
    return min(line_dist(a,b,c),line_dist(a,b,d),line_dist(c,d,a),line_dist(c,d,b))

tri=np.array([np.array([a,b,c])*scale for _,a,b,c in sh.triangles()])

def hit(a,b):
    M0=tri[:,0,:]
    e=tri[:,1,:]-M0;f=tri[:,2,:]-M0
    n=np.cross(e,f);w=b-a;delta=a-M0
    den=-n@w
    den[np.abs(den)<1e-12]=np.nan
    u=np.sum(np.cross(w,f)*delta,axis=1)/den
    v=np.cross(delta,e)@w/den
    t=np.sum(np.cross(delta,e)*f,axis=1)/den
    ok=(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1e-9)&(t>1e-8)&(t<1-1e-8)
    return int(ok.sum())

def inside(a):return hit(a,np.array([2.781,-3.393,8.593]))%2==1

def checkmember(a,b):
    return inside((a+b)/2)and hit(a,b)==0

def bars(A=.403,h=.095,beta=radians(9),u1=45,u2=(62,74),y=.052,y2=.052):
    out=[]
    for S,Z in product([-1,1],repeat=2):
        P=np.array([A*cos(beta),S*A*sin(beta),Z*h])
        for x in ([1,-1] if Z==-1 else [1]):
            u=radians(u1 if x==1 else u2[(S+1)//2])
            Q=C+np.array([-fan*cos(u),S*x*(y if x==1 else y2),Z*fan*sin(u)])
            n=(P-Q)/norm(P-Q)
            name=('D' if Z<0 else 'U')+('A' if S<0 else 'B')+('s' if x==1 else 'x')
            out.append((name,P,Q,n,np.r_[n,np.cross(Q-C,n)/fan],norm(P-Q)))
    return out

def calc(B,thrust=.030,torque=.001):
    E=np.array([row[4]for row in B]).T
    L=np.array([row[-1]for row in B])
    sv=svd(E,compute_uv=False)
    assert sv[-1]>1e-6
    ref=np.array([[0.,thrust*cos(v)*s,-M*G+thrust*sin(v),0,tau/fan,0.]for s in [-1,1]for v in np.linspace(-pi/6,pi/6,61)for tau in (-torque,torque)] + [[0.,0.,-M*G,0.,0.,0.]])
    f=solve(E,-ref.T)
    assert np.max(np.abs(E@f+ref.T))<1e-9
    pcr=pi*pi*.140*pi*(.70**4-.30**4)/64/L**2
    return f,pcr,sv

def make_belt(phi=theta,A=.403,h=.095,beta=radians(9),Am=.405,sg=1,count=20):
  angles0=[8*radians(1),phi-beta,phi+beta,radians(62),radians(81)]
  if count==16:angles0=[0,theta-beta,theta+beta,(theta+beta+pi*.5)*.5,pi*.5]
  if count==24:angles0=[radians(0),radians(12.8),phi-beta,phi+beta,radians(59),radians(74.5),radians(90)]
  ang=sorted({round((pi*(i%2)+(-1)**(i//2)*u)%(2*pi),12) for i in range(4) for u in angles0})
  N=len(ang)
  assert N==count
  nodes={}
  members=[]
  for i,t in enumerate(ang):
    k=(i+1)%N; v=ang[k] if i<N-1 else 2*pi+ang[k]
    for z,n,r1,t1 in ((h,'U',A,t),(-h,'D',A,t),(0.,'M',Am,.5*(t+v))):
        nodes[n+str(i)]=np.array([r1*cos(t1),r1*sin(t1),z])
        members.append((n+str(i),n+str(k),'rim'+n))
    for n in ('U','D'):
        for j in i,k:
            members.append((n+str(j),'M'+str(i),'spoke'))
    members.append(('U'+str(i),'D'+str(i),'post'))
    if sg:
        if sg==1 or sg==2 and i%2==0:members.append(('U'+str(i),'D'+str(k),'cross'))
        else:members.append(('U'+str(k),'D'+str(i),'cross'))
  return nodes,members

def assess_belt(nodes,members,details=False):
    index={k:j*3 for j,k in enumerate(nodes)}
    T=np.zeros((len(members),3*len(nodes)))
    lblock={};lmax={}
    for idx,(an,bn,kind) in enumerate(members):
        a,b=nodes[an],nodes[bn]
        u=(a-b)/norm(a-b)
        T[idx,index[an]:index[an]+3]=u;T[idx,index[bn]:index[bn]+3]=-u
        lblock[kind]=lblock.get(kind,0)+norm(b-a)
        lmax[kind]=max(lmax.get(kind,0),norm(b-a))
    val=svd(T,compute_uv=False);rank=int(sum(val>1e-10))
    gaps=min((line_dist(nodes[a],nodes[b])-r0,k) for a,b,k in members)
    if details:
        print('lengths',lblock,'max',lmax)
        print('inside all',all(checkmember(nodes[a],nodes[b])for a,b,_ in members))
        print('dist exterior',min((sh.point_triangle_distance(p,x,y,z),n)for n,p in nodes.items()for x,y,z in tri))
        for k in lblock:
            print(k,round(min(line_dist(nodes[a],nodes[b])-r0 for a,b,kk in members if kk==k)*1000,2))
    return np.round([rank,len(nodes)*3-6-rank,val[rank-1],gaps[0]*1000,sum(lblock.values())],6)

def cradle(r=r,W=W,A=.403,h=.095,n=20):
    D=hypot(A,h)
    theta=atan2(A,h)-acos(r/D)
    rho=r*sin(theta)
    z=r*cos(theta)
    tangent=sqrt(D*D-r*r)
    cap=2*pi*r*r*(1-cos(theta))
    projected=pi*rho**2
    V=W/n
    H=V/tan(theta)
    T=V/sin(theta)
    L=r*theta+tangent
    p=W/projected
    p0_req=p-rho_diff*G*r*2/3*(1-cos(theta)**3)/sin(theta)**2
    return dict(r=r,D=D,angle_deg=degrees(theta),rho=rho,z=z,tangent=tangent,cap=cap,proj=projected,V=V,H=H,T=T,L=L,p=p,p0_req=p0_req)

def geomer(A=.403,h=.095,beta=radians(9),Am=.405,sg=1):
    nodes,members=make_belt(A=A,h=h,beta=beta,Am=Am,sg=sg)
    B=bars(A,h,beta)
    return nodes,members,B

def loads(nodes,B,W=W,uniform=0.5):
    F={i:np.zeros(3) for i in nodes};fm,pc,sv=calc(B,0.,0.)
    n=len(nodes)//3
    for s,t in product([-1,1],repeat=2):
        for (name,a,b,d,v,l),f in zip(B,fm[:,-1]):
            dist,node=min((norm(world(a,s,t)-pt),k)for k,pt in nodes.items())
            assert dist<1e-6
            F[node]-=f*world(d,s,t)
    rem=W-4*M*G
    for i,p in nodes.items():
        L=norm(p[:2]); u=np.r_[p[:2]/L,0.]
        if i[0]=='U':
            c=cradle(A=L,h=p[2],n=n,W=W)
            F[i]+=np.array([0.,0.,c['V']-uniform*rem/n])-c['H']*u
        elif i[0]=='D':
            F[i][2]-=(1-uniform)*rem/n
    assert norm(sum(F.values()))<1e-9
    assert norm(sum(np.cross(nodes[i],f) for i,f in F.items()))<1.e-9
    return F

types={'d028':(.1,.140*pi*.28**4/64),'d05':(.27,.140*pi*.5**4/64),'t07':(.4,.140*pi*(.7**4-.3**4)/64),'t1':(.8,.140*pi*(1-.5**4)/64),'t15':(2,.140*pi*(1.5**4-.7**4)/64)}

for v in (1.,1.25,1.5,1.75,2.,2.25,2.5,3.):
    types['wood'+str(v)]=(.10*v*v,.0018834*v**4/12)

def forces(nodes,members,F,allow='t07',show=False):
    ids={k:i*3 for i,k in enumerate(nodes)}
    E=np.zeros((3*len(nodes),len(members)))
    L=np.zeros(len(members))
    for j,(a,b,k) in enumerate(members):
        d=nodes[b]-nodes[a]
        L[j]=norm(d); u=d/L[j]
        E[ids[a]:ids[a]+3,j]=u; E[ids[b]:ids[b]+3,j]=-u
    load=np.hstack([F[k]for k in nodes])
    x,*_=np.linalg.lstsq(E,-load,rcond=None)
    ns=null_space(E)
    if isinstance(allow,str):allow=[allow]*len(members)
    limit=np.array([types[t][1]*pi**2/l**2 for t,l in zip(allow,L)])
    fit=linprog([0]*ns.shape[1]+[1],A_ub=np.column_stack([-ns,-limit]),b_ub=x,bounds=[(None,None)]*ns.shape[1]+[(0,None)],method='highs',options={'presolve':True})
    assert fit.success
    f=x+ns@fit.x[:-1]
    assert norm(E@f+load)<1e-6
    kind=np.array([k for a,b,k in members])
    if show:
        for k in ('rimU','rimD','rimM','spoke','post','cross'):
            m=kind==k
            print(k,'peak compression,peak tension,comp/Pcr',round(-min(f[m]),3),round(max(f[m]),3),round(max(-f[m]/limit[m]),3))
    return f,L,limit,fit.fun,sum(types[t][0]*l for t,l in zip(allow,L)),kind

def modes(A=.403,h=.095,beta=radians(9),sg=1,Rs=(.416,.460,.467,.430,.415,.425)):
  # Am sampled from sectors ordered by min absolute 0..90 degree 
  nd,mb,B=geomer(A,h,beta,.405,sg)
  for k,p in nd.items():
    if k[0]!='M':continue
    t=degrees(atan2(abs(p[1]),abs(p[0])))
    rr=Rs[min(range(6),key=lambda j:abs(t-[0,17,34.6,53,71.5,90][j]))]
    nd[k]=p*rr/norm(p)
  return nd,mb,B

def options():
    return dict(A=.403,h=.095,beta=radians(9),sg=1,Rs=(.416,.46,.467,.430,.415,.425))

def axial_test(nd,mb,B,show=False):
    f,L,c,r,w,kind=forces(nd,mb,loads(nd,B),'t07',show=show)
    f2,L2,c2,r2,w2,kind2=forces(nd,mb,loads(nd,B),'wood2.0')
    if show:
        print('limit ratio, mass, length',r,w,sum(L),'balsa',r2)
        for k in sorted(set(kind)):
            print(k,'L',round(sum(L[kind==k]),4))
    return r,w

def shellverts(points):
    # Nearest distance to each triangle, vector version of sh.point_triangle_distance
    a=tri[:,0,:]; b=tri[:,1,:]; c=tri[:,2,:]; u=b-a;v=c-a
    dot=lambda a,b:np.sum(a*b,axis=-1)
    n=np.cross(u,v);sqn=dot(n,n)
    p=np.array(points)[:,None,:]
    w=p-a
    j=dot(np.cross(w,v),n)/sqn;k=dot(np.cross(u,w),n)/sqn
    valid=(j>=0.)&(k>=0.)&(j+k<=1.)
    result=np.where(valid,np.abs(dot(n,w))/np.sqrt(sqn),np.inf)
    for x,y in [(a,b),(b,c),(c,a)]:
        u=y-x
        t=(dot(p-x,u)/dot(u,u)).clip(0.,1.)
        s=p-x-t[:,:,None]*u
        result=np.minimum(result,np.sqrt(dot(s,s)))
    return np.min(result,axis=1)

def members_geom(segments):
    S1=np.array([v[1]for v in segments])
    S2=np.array([v[2]for v in segments])
    U=S2-S1; D=norm(U,axis=1)
    # 20 equal intervals per segment. Subtract half of step for a rigorous lower bound.
    ns=32
    pts=np.concatenate([np.linspace(a,b,ns+1)for a,b in zip(S1,S2)])
    samples=np.concatenate([shellverts(pts[i:i+100])for i in range(0,len(pts),100)]).reshape((-1,ns+1)).min(axis=1)
    low=samples-.5*D/ns
    return samples,low

def list_segments(nd,mb,B):
    out=[]
    for i,(a,b,k) in enumerate(mb):out.append((a+'-'+b,nd[a],nd[b],k))
    for sx,sy in product([-1,1],repeat=2):
        for n,u,v,d,_,l in B:out.append((f'{sx}{sy}'+n,world(u,sx,sy),world(v,sx,sy),'mount'))
    return out

def dist_airway(segments):
    results=[]
    for name,a,b,k in segments:
        a0=np.array([a[0]*cos(theta)+a[1]*sin(theta)-R,a[2]])
        b0=np.array([b[0]*cos(theta)+b[1]*sin(theta)-R,b[2]])
        disk_gap=line_dist(a0,b0,np.zeros(2))-sh.DISK/2
        if k=='mount' and (min(a[0],b[0])<0 or min(a[1],b[1])<0):continue
        results.append((disk_gap,name))
    return sorted(results)

def rodsep(segs):
    best=[]
    for i,(name,a,b,_)in enumerate(segs):
        for nm,c,d,_ in segs[:i]:
            if min(norm(a-c),norm(b-c),norm(a-d),norm(b-d))<1e-6:continue
            if norm(.5*(a+b)-(c+d)*.5)>.5*(norm(b-a)+norm(d-c))+.030:continue
            best.append((seg_dist(a,b,c,d),name,nm))
    return sorted(best)

def static_problem(nd,mb,F):
    index={k:i*3 for i,k in enumerate(nd)}
    E=np.zeros((3*len(nd),len(mb)));L=np.zeros(len(mb))
    for i,(a,b,k) in enumerate(mb):
        d=nd[b]-nd[a];l=norm(d);L[i]=l
        E[index[a]:index[a]+3,i]=d/l
        E[index[b]:index[b]+3,i]=-d/l
    b=np.hstack([F[k] for k in nd])
    f,*_=np.linalg.lstsq(E,-b,rcond=None);N=null_space(E)
    return N,L,f,E,b

def loads_case(nodes,B,W=W,uniform=.5,mode='uniform',thrust=0.,drive_tau=0.,vert_deg=0.,radius=r):
    F={i:np.zeros(3) for i in nodes}
    n=len(nodes)//3
    A=norm(nodes['U0'][:2]);h=nodes['U0'][2]
    E=np.array([row[4]for row in B]).T
    for s,t in product([-1,1],repeat=2):
        v=radians(vert_deg)*s*t
        f=solve(E,-np.array([0.,thrust*cos(v),abs(thrust)*sin(v)-M*G,0.,drive_tau/fan,0.]))
        for (name,a,b,d,_,l),fx in zip(B,f):
            dist,node=min((norm(world(a,s,t)-pt),k)for k,pt in nodes.items()if k[0]==('U'if name[0]=='U'else'D'))
            assert dist<1e-6
            F[node]-=fx*world(d,s,t)
    rem=W-4*M*G
    c=cradle(A=A,h=h,n=n,W=W,r=radius)
    if mode=='uniform':q=np.ones(n)
    elif mode.startswith('wave'):q=1.+.2*np.cos(np.arange(n)*pi*2*int(mode[4:])/n)
    elif mode.startswith('lose'):
        q=np.ones(n)
        a=int(mode[4:])
        q[a]=q[a+n//2]=0.
    else:raise ValueError(mode)
    q/=q.mean()
    for i,p in nodes.items():
        L=norm(p[:2]);u=np.r_[p[:2]/L,0.]
        if i[0]=='U':
            j=int(i[1:])
            F[i]+=np.array([0.,0.,c['V']*q[j]-uniform*rem/n])-c['H']*u*q[j]
        elif i[0]=='D':
            F[i][2]-=(1-uniform)*rem/n
    assert norm(sum(F.values()))<1e-9
    assert norm(sum(np.cross(nodes[i],f) for i,f in F.items()))<1.e-9
    return np.hstack([F[k] for k in nodes])

def tests(nd,mb,B,W=W,mild_only=False):
    F=loads(nd,B,W)
    N,L,f,E,b=static_problem(nd,mb,F)
    options={'static':{}}
    options.update({f'dist{t}':{'uniform':t}for t in [0.,1.]})
    options.update({f'wave{n}':{'mode':'wave'+str(n)}for n in [2,4,6,8,10]})
    options.update({f'r{j}':{'radius':j}for j in [.373,.386]})
    options.update({f'T{t}Q{u}v{v}':{'thrust':t*.03,'drive_tau':u*.001,'vert_deg':v}for t,u,v in product([-1,1],[-1,1],[-30.,0.,30.])})
    if not mild_only:options.update({f'lose{i}':{'mode':f'lose{i}'}for i in range(10)})
    rhs=np.column_stack([loads_case(nd,B,W,**case)for case in options.values()])
    f=np.linalg.lstsq(E,-rhs,rcond=None)[0]
    assert norm(E@f+rhs)<1.e-7
    return N,L,f,E,rhs,list(options)

def internal(data,sides):
    N,L,f,E,rhs,desc=data
    D=L/sides**2
    n=f-N@solve(N.T@(D[:,None]*N),N.T@(D[:,None]*f))
    assert norm(E@n+rhs)<1.e-7
    return n

def size_over_tests(data,level=2.,grid=(1.5,1.75,2.,2.25,2.5,2.75,3.,3.25,3.5,4.)):
    N,L,f,E,rhs,desc=data
    sides=np.full(len(L),grid[0])
    for j in range(25):
        n=internal(data,sides)
        demand=np.max(-n,axis=1)
        required=(np.maximum(demand,0)*L**2*12*level/(pi*pi*.0018834))**.25
        upd=np.array([next(s for s in grid if s>=need) for need in required])
        upd=np.maximum(upd,sides)
        if np.array_equal(upd,sides):break
        sides=upd
    ratios=-n*L[:,None]**2*12/(pi*pi*.0018834*sides[:,None]**4)
    return sides,n,ratios

def write(name,columns,rows):
    with open(Path(__file__).with_name(name+'.csv'),'w',newline='') as f:
        wr=csv.writer(f);wr.writerow(columns.split())
        wr.writerows([[round(float(v),8)if isinstance(v,(float,np.floating)) else v for v in row]for row in rows])

def relative_shape(z):
    a=sqrt(r**3/z)
    if abs(z-a)<1e-10:return 4*pi*r**2
    if z>a:
        q=sqrt(1-(a/z)**2)
        return 2*pi*a*a*(1+z/(a*q)*asin(q))
    q=sqrt(1-(z/a)**2)
    return 2*pi*a*a*(1+(z/a)**2*atanh(q)/q)

def shade(segments,diameters,A0=.0324,face='front'):
    # Conservative overlap sum over strip projections toward each of the two slot sides.
    n=np.array([cos(theta),sin(theta),0.]); t=np.array([-sin(theta),cos(theta),0.])
    q=sh.vertices(); edge='H' if face=='front' else 'E';direction=1 if face=='front' else -1
    lo=scale*(n@q[edge]);hi=scale*(n@q['U'])
    total=0.; count=0
    for (name,p,b,k),width in zip(segments,diameters):
        v=b-p; a=0.;c=1.
        for st,d,l,h in [(p@n,v@n,lo-width/2,hi+width/2),(p[2],v[2],-A0-width/2,A0+width/2),(direction*(p@t),direction*(v@t),-width/2,10.)]:
            if abs(d)<1.e-11:
                if not l<=st<=h:c=-1;break
            else:
                u0,u1=sorted([(l-st)/d,(h-st)/d]);a=max(a,u0);c=min(c,u1)
        if a>=c:continue
        count+=1
        length=(c-a)*hypot(v@n,v[2])
        total+=width*length+pi*width**2/4
    return face,A0*2*1000,lo*1e3,hi*1e3,count,total*1e4,total/(2*A0*(hi-lo)),total/(pi*sh.DISK**2*.25)

def main():
    nd,mb,B=modes(**options());data=tests(nd,mb,B)
    N,L,_,E,rhs,desc=data
    sides,n,ratio=size_over_tests(data,2.,(1.5,2.,2.5,3.,3.5,4.))
    grid_weight=L*sides**2*.1
    pcr=pi**2*.0018834*sides**4/(12*L**2)
    print('kinematics',assess_belt(nd,mb),'test count',len(desc))
    u=np.linalg.lstsq(E.T,-n*L[:,None]/sides[:,None]**2/2179.3,rcond=None)[0]
    cnorm=norm(u.reshape(len(nd),3,len(desc)),axis=1)
    f,pc,sv=calc(B,.030,.001)
    fs,pcs,_=calc(B,.100,.001)
    segs=list_segments(nd,mb,B)
    gaps,low=members_geom(segs)
    wbars=np.r_[sides*sqrt(2)*.001,np.full(len(segs)-len(mb),.00070)]
    print('gap to shell centerline mm',min(gaps)*1e3,'rigorous lower bound corrected per rod',min(low-wbars/2)*1e3)
    print('min cell corrected',min(line_dist(a,b)-r0-.5*w for (name,a,b,k),w in zip(segs,wbars))*1000)
    print('min closed air gap',dist_airway(segs)[:1],'rods',rodsep(segs)[:1])
    assert all(checkmember(a,b) for _,a,b,_ in segs)
    assert min(low-wbars/2)>0
    print('mass ring',sum(grid_weight),'mount',4*sum(v[-1] for v in B)*.4)
    print('body baseline cell',mass['cell_g'],'lift W',W,'thin wall W',Wlight)
    print('ratio nominal,peak',ratio[:,0].max(),ratio.max(),'disp mm static peak',cnorm[:,0].max()*1e3,cnorm.max()*1e3)
    print('condition mount min singular, pcr ratio',sv[-1],max(-f.min(axis=1)/pc))
    print('optical slot obstruction along tangential rays')
    shades=[shade(segs,wbars,z,face)for z in (.0324,.0424)for face in ('front','side')]
    for row in shades:print(row)
    write('shadow','slot height_mm near_mm far_mm bars projected_cm2 fraction_slot fraction_disk',shades)
    write('nodes','node x_m y_m z_m loadX_N loadY_N loadZ_N',[[k,*p,*rhs[3*i:3*i+3,0]] for i,(k,p)in enumerate(nd.items())])
    write('members','nodeA nodeB type length_m square_mm mass_g F_static_N min_F_N max_F_N Pcr_N max_compression_over_Pcr min_shell_mm min_gas_mm',[[a,b,k,L[i],sides[i],grid_weight[i],n[i,0],n[i].min(),n[i].max(),pcr[i],ratio[i].max(),(low[i]-wbars[i]/2)*1e3,(line_dist(nd[a],nd[b])-r0-wbars[i]/2)*1000]for i,(a,b,k)in enumerate(mb)])
    write('cases','scenario peak_compression_N peak_tension_N peak_compression_over_Pcr max_linear_displacement_mm',[[name,-n[:,j].min(),n[:,j].max(),ratio[:,j].max(),cnorm[:,j].max()*1e3]for j,name in enumerate(desc)])
    write('mount','name anchorX_m anchorY_m anchorZ_m rimX_m rimY_m rimZ_m length_m mass_g F_static_N lo30_N hi30_N lo100_N hi100_N Pcr_N',[[name,*world(a),*world(b),l,l*.4,f[j,-1],f[j].min(),f[j].max(),fs[j].min(),fs[j].max(),pc[j]]for j,(name,a,b,_,_,l)in enumerate(B)])
    write('full_geometry','label A_x_m A_y_m A_z_m B_x_m B_y_m B_z_m material dimension_mm',[[nm,*a,*b,('DPP 0.70/0.30'if k=='mount'else 'balsa 100'),(.70 if k=='mount'else sides[j])]for j,(nm,a,b,k)in enumerate(segs)])
    cap=cradle();print('cap',cap)
    aspect=[]
    for z in [r,.416,brentq(lambda z:relative_shape(z)-mass['cell_m2'],r+.01,.85),.338,brentq(lambda z:relative_shape(z)-mass['cell_m2'],.2,r-.01)]:
        aspect.append((z,sqrt(r**3/z),relative_shape(z),mass['cell_m2']-relative_shape(z)))
    print('shape',aspect)
    write('shape','vertical_semiaxis_m radial_semiaxis_m area_m2 surplus_cell_area_m2',aspect)
    rows=[]
    for tc,pkpa in [(15,103),(20,101.325),(28,98),(30,97)]:
        rr=r*((tc+273.15)/293.15*101.325/pkpa)**(1/3)
        z0=brentq(lambda z:cradle(rr,h=.095-z)['L']-cap['L'],-.05,.05)
        c=cradle(rr,h=.095-z0)
        actual_gap=min((line_dist(a,b,np.array([0.,0.,z0]))-rr-.5*w)for (nm,a,b,k),w in zip(segs,wbars))
        rows.append((tc,pkpa,4*pi*rr**3/3*1000,rr*1000,cradle(rr)['L']*1000,z0*1000,c['rho']*1000,c['p'],actual_gap*1000))
    print('thermal',rows)
    write('thermal','temp_C ambient_kPa volume_L radius_mm L_centered_mm z_shift_mm contact_radius_mm equiv_Pa concentric_model_gap_after_shift_mm',rows)
    print('cap + hem, 20 web strips 20mm x 200mm, 10% hem',cap['cap']*1.1*10+.020*.2*20*10)
    print('counts degree',dict((d,sum((sum(nod in (a,b) for a,b,k in mb)==d)for nod in nd))for d in range(4,10)))
    print('other source checks, med dens',r,r0,4*pi*r*r,mass['cell_m2']/(4*pi*r*r)-1,rho_diff*G*2*r)
    uniform=tests(nd,mb,B)
    n_const=internal(uniform,np.ones(len(L)))
    print('equal sections static ratios',[float(max(-n_const[:,0]*L**2/(pi*pi*types[k][1])))for k in ('t07','wood2.0')])
    print('r405 cylinder unshaped ratio',axial_test(*geomer()))
    print('load Wlight at constant design')
    data2=tests(nd,mb,B,W=Wlight)
    n2=internal(data2,sides)
    print('Wlight peak ratio',max(-n2.min(axis=1)/pcr))
    sides2,n3,ratio3=size_over_tests(data2,2.,(1.5,2.,2.5,3.,3.5,4.))
    print('Wlight adjusted mass',sum(sides2**2*.10*L),'ratio',ratio3.max())
    write('sizes_light_cell','nodeA nodeB type length_m square_mm mass_g F_static_N min_F_N max_F_N Pcr_N max_compression_over_Pcr',[[a,b,k,L[i],sides2[i],L[i]*sides2[i]**2*.10,n3[i,0],n3[i].min(),n3[i].max(),pi**2*.0018834*sides2[i]**4/(12*L[i]**2),ratio3[i].max()]for i,(a,b,k)in enumerate(mb)])

if __name__=='__main__':main()
