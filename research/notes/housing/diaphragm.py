"""Batten-supported soft transition on both sides of one module.
Developed quadrilateral strips are geometric surfaces, not cut-ready patterns.
Forces at the rims are predictions for independent fixed-end geometry.
"""
from loft import *
from scipy.spatial import cKDTree

def ports_grid(side,m=10):
    rect=ports(side)
    edges=[m,2,m,2]
    lens=norm(np.roll(rect,-1,axis=0)-rect,axis=1)
    mouth=[]
    points=[]
    for k,nn in enumerate(edges):
        for i in range(nn):
            mouth.append(rect[k]+(rect[(k+1)%4]-rect[k])*i/nn)
            points.append(sum(lens[:k])+i/nn*lens[k])
    ang=2*pi*(np.array(points)-lens[0]-.5*lens[1])/lens.sum()
    rim=np.c_[70*np.cos(ang),np.full(len(ang),60*(1-2*side)),70*np.sin(ang)]
    return rim,np.array(mouth)

def crossm(a):return np.cross(np.tile(np.eye(3),(1,1)),a)
def battens(side,dp,T=.55,diameter=3.5,wall=.20,E=1883.4,m=10,subdiv=36):
    lo,hi=ports_grid(side,m=m)
    na=len(lo)
    height=norm(hi-lo,axis=1)
    s=np.linspace(0,1,subdiv+1)
    xyz=lo[:,None]+s[None,:,None]*(hi-lo)[:,None]
    aft=np.roll(xyz,-1,axis=0)
    centers=.5*(xyz[:,:-1]+xyz[:,1:])
    midpoint=.5*(s[:-1]+s[1:])
    seg=xyz[:,1:]-xyz[:,:-1]
    circum=np.roll(centers,-1,axis=0)-centers
    spacing=norm(circum,axis=2)
    across=circum/spacing[:,:,None]
    axis=.5*(np.roll(seg,-1,axis=0)+seg)
    # Perimeter orientation increasing angle in x,z; +t transit needs cross(t,tangent)
    avec=(1-2*side)*np.cross(axis,circum)
    area=norm(avec,axis=2)
    normal=avec/area[:,:,None]
    # equivalent transverse tension pair, equal/opposite along each strip diagonal section
    pairs=T*.001*norm(axis,axis=2)[:,:,None]*across
    press=dp*1e-6*avec
    load=pairs-np.roll(pairs,1,axis=0)+.5*(press+np.roll(press,1,axis=0))
    rear=np.einsum('ptj,t->pj',load,midpoint)
    nose=load.sum(axis=1)-rear
    A,I=rod(diameter,diameter-2*wall)
    EI=E*I
    shaft=(hi-lo)/height[:,None]
    ax=np.einsum('pti,pi->pt',load,shaft)
    transverse=load-ax[:,:,None]*shaft[:,None]
    # simple support deflection for each transverse point force
    st=np.minimum(s[:,None],midpoint[None,:])
    k=1-np.maximum(s[:,None],midpoint[None,:])
    inf=st*k/6*(1-k*k-st*st)
    d=np.einsum('tb,pbj->ptj',inf,transverse)*height[:,None,None]**3/EI
    disp=norm(d,axis=2)
    # Axial force maximum including equal distributed restraint
    f0=np.sum(ax*(1-midpoint),axis=1)
    fs=np.column_stack([f0,f0[:,None]-np.cumsum(ax,axis=1)])
    absN=np.max(abs(fs),axis=1)
    euler=pi*pi*EI/height**2
    # w in mm for local unsupported strip between two adjacent battens
    ws=abs(dp)*spacing**2/(8000*T)
    maxerr=ws+.5*(disp[:,:-1]+disp[:,1:])
    maxerr=np.maximum(maxerr,ws+.5*(np.roll(disp,1,axis=0)[:,:-1]+np.roll(disp,1,axis=0)[:,1:]))
    totalF=nose.sum(axis=0)+rear.sum(axis=0)
    totalM=np.cross(lo,nose).sum(axis=0)+np.cross(hi,rear).sum(axis=0)
    expectedF,expectedM,*_=section(side)
    # closed-curve pressure comparison against polygon, not circle
    diffF=totalF-expectedF*dp
    diffM=totalM-expectedM*dp
    delta=norm(diffF);mm=norm(diffM)
    sign_ok=delta<.0035*abs(dp)/10+1e-9 and mm<.0045*abs(dp)/10+1e-9
    if not sign_ok: raise AssertionError((delta,mm,expectedF*dp,totalF,expectedM*dp,totalM))
    out=dict(side=['HU','EU'][side],dp=dp,T=T,OD=diameter,wall=wall,n=na,
        max_pitch_mm=spacing.max(),length_min_mm=height.min(),length_max_mm=height.max(),
        rib_total_m=height.sum()/1000,skin_m2=area.sum()/1e6,
        m_balsa_g=A*height.sum()*.0001,max_bow_mm=disp.max(),strip_bow_mm=ws.max(),
        combined_mm=maxerr.max(),peak_axial_N=absN.max(),buckling_ratio=max(absN/euler),
        collar_peak_N=norm(nose,axis=1).max(),port_peak_N=norm(rear,axis=1).max())
    for key,arr in [('collar',nose),('slot',rear)]:
        for i,l in enumerate('rtz'):
            out[key+'_F'+l+'_N']=arr[:,i].sum()
            out[key+'_M'+l+'_Nmm']=np.cross((lo if key=='collar' else hi),arr)[:,i].sum()
    out['net_F_N']=norm(totalF)
    out['net_M_Nmm']=norm(totalM)
    return out,lo,hi,nose,rear,xyz,d,ws,normal
if __name__=='__main__':
    for j in range(2):
        for pressure in [-10,0,10]:
            print(battens(j,pressure)[0])
