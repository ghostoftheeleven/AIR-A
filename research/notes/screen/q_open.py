"""Small independent check of 2-D B1 with eight openings between a rigid duct and a baffled half-space. Acoustic plane wave only.
No flow, FSI, thermal or viscous losses. Time dependence exp(-i omega t).
Coordinates x, u=(y-y0(x))/h + 0.5. Rigid walls, weak Neumann formulation.
Modal Galerkin in u with M+1 ortho cosines; P2 elements along x.
Exterior cosine modes 0..N and exact exterior radiation impedance.
"""
import numpy as np
from pathlib import Path
import csv
from scipy.special import hankel1
from functools import lru_cache

def nodes(n):
    a,w=np.polynomial.legendre.leggauss(n)
    return .5+.5*a,w*.5

def basis(u,M):
    m=np.arange(M+1)
    v=np.pi*u[...,None]
    return np.concatenate((np.cos(v*m)*np.sqrt(1.+(m>0)), np.sqrt(2)*np.cos(.5*v), np.sqrt(2)*np.sin(.5*v)),axis=-1)

@lru_cache(maxsize=6)
def correlator(M,n):
    # Correlation integrals on the aperture, 0<z<1, with z=t^4
    # for the logarithmic singularity of Hankel_0 at zero.
    t,w=nodes(n)
    z=t**4
    gw=w*4*t**3
    u=(1-z)[:,None]*t
    A=basis(u+z[:,None],M)
    B=basis(u,M)
    C=A.transpose(0,2,1)@(B*w[None,:,None])
    return z,C*(gw*(1-z))[:,None,None]
def baffled(k,h,p,count,M,change,nrad=52):
    # Radiation of a rigid infinite 2-D baffle into a homogeneous half-space
    # for normal velocity rho*c*u_n: p = k/2 integral H0^(1)(k*|y-y'|) v(y') dy'.
    z,C=correlator(M,nrad)
    blocks=[]
    for d in range(count):
        w1=hankel1(0,k*np.abs(d*p+h*z))
        w2=hankel1(0,k*np.abs(d*p-h*z))
        R=np.einsum('q,qij->ij',w1,C)+np.einsum('q,qij->ji',w2,C)
        blocks.append(.5*k*h*change.T@R@change)
    B=np.block([[blocks[i-j] if i>=j else blocks[j-i].T for j in range(count)] for i in range(count)])
    # Independent angular integration for active radiation impedance.
    t,w=nodes(nrad)
    theta=np.pi*.5*t
    d=(np.arange(count)[:,None]*p+h*t).ravel()
    J=np.exp(-1j*k*np.sin(theta[:,None])*d[None,:]).reshape(nrad,count,nrad)@((w[:,None]*basis(t,M))@change)
    J=J.reshape(nrad,-1)
    X=.5*k*h*(J.conj().T@(w[:,None]*J)).real
    diff=np.max(np.abs(X-B.real))
    assert diff<1e-8,diff
    return B,X,diff

def ports(f,M=12,N=192,ne=48,h=.007,p=.0082,L=.040,c=343.,a=.0092,enrich=True,H=.0752,count=8,lip=.0008,nrad=52):
    k=2*np.pi*f/c
    empty=count==1 and h==H and lip==0 and a==0
    assert 0<h<=p and 0<k*p<2*np.pi and 0<k*L<(2 if empty else 1)*np.pi
    assert k*H<(2 if empty else 1)*np.pi and 0<=lip and H>=lip+(count-1)*p+h-1e-12
    # In a centred empty duct an incident even wave does not excite the odd mode.
    if empty:assert abs(k*H-np.pi)>1e-8
    b=h/H
    n=np.arange(N+1)[:,None]
    m=np.arange(M+1)[None,:]
    w=np.sqrt(1+(m>0).astype(float))
    def E(r):return np.sinc(r)*np.exp(-1j*np.pi*r)
    J=.5*w*(E(n*b*.5-.5*m)+E(n*b*.5+.5*m))
    q=np.sqrt(1-(np.pi*n/(k*H))**2+0j)
    # integral of phi_i phi'_j and phi'_i phi'_j, ' = partial_y
    def parity_int(r):return 2.*(r%2)/np.where(r==0,1,r)
    C=-w.T*w*m/(2*h)*(parity_int(m+m.T)+parity_int(m-m.T))
    D=np.diag((m[0]*np.pi/h)**2)
    if enrich:
        # Add two boundary modes with independent nonzero end derivatives.
        # The original cosines all have zero derivative at both ends in u.
        # Reorthogonalize to obtain well scaled coefficient matrices.
        u,gw=np.polynomial.legendre.leggauss(max(48,3*M+8))
        u=(.5+.5*u)[:,None]
        v=np.pi*u*m
        wgt=(gw[:,None]/2)**.5
        V=np.hstack((w*np.cos(v), np.sqrt(2)*np.cos(.5*np.pi*u), np.sqrt(2)*np.sin(.5*np.pi*u)))
        Vd=np.hstack((-w*m*np.sin(v), -np.sin(.5*np.pi*u)/np.sqrt(2), np.cos(.5*np.pi*u)/np.sqrt(2)))*np.pi/h
        R=np.linalg.qr(wgt*V,mode='r')
        change=np.linalg.solve(R,np.diag(np.sign(np.diag(R))))
        V=wgt*V@change
        Vd=wgt*Vd@change
        J=np.hstack((J, (E(n*b*.5-.25)+E(n*b*.5+.25))/np.sqrt(2), (E(n*b*.5-.25)-E(n*b*.5+.25))/(1j*np.sqrt(2))))@change
        M+=2
        assert np.max(np.abs(V.T@V-np.eye(M+1)))<2e-9
        C=V.T@Vd
        D=Vd.T@Vd
    offsets=lip+np.arange(count)[None,:]*p
    phase=np.exp(-1j*np.pi*n*offsets/H)*np.sqrt(1+(n>0).astype(float))
    J=np.real((phase[:,:,None]*J[:,None,:]).reshape(N+1,-1))
    B=b*J.T@(J/q)
    Binv=np.linalg.inv(B)
    I=np.eye(M+1)
    # element shape, derivatives and exact polynomial integration
    z,gw=np.polynomial.legendre.leggauss(6)
    dx=L/ne
    gw*=dx/2
    u=(np.arange(ne)[:,None]+.5*(1+z))/ne
    s=32*a/L*u*(1-u)*(1-2*u)
    S=np.array([.5*z*(z-1),1-z*z,.5*z*(z+1)])
    Sd=np.array([z-.5,-2*z,z+.5])*(2/dx)
    A0=(Sd*gw)@Sd.T-(S*gw)@S.T*k*k
    A1=np.einsum('aq,bq,eq->eab',Sd,S,s*gw)
    A2=np.einsum('aq,bq,eq->eab',S,S,(1+s*s)*gw)
    KK=(np.kron(A0,I)-np.kron(A1,C)-np.kron(A1.transpose(0,2,1),C.T)+np.kron(A2,D))
    # Condense midpoints, then common interior ends to get a two-port map
    o=M+1
    e=np.r_[0:o,2*o:3*o]
    Ks=KK[:,e,:][:,:,e]-KK[:,e,o:2*o] @ np.linalg.solve(KK[:,o:2*o,o:2*o],KK[:,o:2*o,:][:,:,e])
    G=Ks[0].copy()
    for K in Ks[1:]:
        P=np.vstack((G[:o,o:],K[o:,:o]))
        R=np.hstack((G[o:,:o],K[:o,o:]))
        diff=P@np.linalg.solve(G[o:,o:]+K[:o,:o], R)
        G[:o,o:]=0
        G[o:,:o]=0
        G[o:,o:]=K[o:,o:]
        G-=diff
    # V=(rho*c)u_n, outward normal on each slit port.
    # On apertures P=2 Inc + B V, and G P = i k V
    assert enrich
    Br,Xr,diff=baffled(k,h,p,count,M-2,change,nrad)
    X=np.kron(np.eye(2),Binv)
    X[o*count:,o*count:]=np.linalg.inv(Br)
    G=np.block([[np.kron(np.eye(count),G[i*o:(i+1)*o,j*o:(j+1)*o]) for j in (0,1)] for i in (0,1)])
    Inc=np.zeros(2*o*count)
    Inc[0:o*count:o]=1
    P=np.linalg.solve(G-1j*k*X,-2j*k*X@Inc)
    V=X@(P-2*Inc)
    r=1+b*Inc.T@V
    W=V[o*count:]
    transmitted=b*np.real(W.conj().T@(Xr@W))
    err=abs(abs(r)**2+transmitted-1)
    assert max(err,diff)<1e-8,(err,diff)
    return -10*np.log10(transmitted),r,transmitted,max(err,diff)

if __name__=='__main__':
    # Independent test, https://doi.org/10.3390/math14173129 Table 4 eta=0.
    xx,rr,tt,err=ports(3/(2*np.pi),24,192,96,h=2,p=2,L=2,c=1,a=0,H=2,count=1,lip=0,nrad=108)
    print("Rigid reference |r|^2, radiated fraction",abs(rr)**2,tt)
    assert abs(tt-.998346)<3e-6 and abs(tt-.998344)<3e-6
    f0=[100,120,150,180,200,250,300,350,400,460,500,700,800,900,1000,1250,1400,1500,1750,1950,1980,2000]
    with Path('Q_open.csv').open('w',newline='') as fd:
        wr=csv.writer(fd)
        wr.writerow('Hz bare_loss_dB S_loss_dB Q_loss_dB Q_minus_S_dB Q_minus_bare_dB bare_radfrac S_radfrac Q_radfrac QminusS_refinement_dB energy_or_radiation_residual Q_minus_S_fixed_avg_p_dB Q_minus_S_fixed_avg_v_dB s_r_re s_r_im q_r_re q_r_im'.split())
        for f in f0:
            x,r,qrad,err=ports(f,8,768,64)
            x0,_,_,_=ports(f,4,384,32,nrad=40)
            y,rs,srad,err2=ports(f,8,768,64,a=0)
            y0,_,_,_=ports(f,4,384,32,a=0,nrad=40)
            z,_,brad,err3=ports(f,14,128,64,h=.0752,p=.0752,count=1,lip=0,a=0,nrad=72)
            # Hypothetical monopole pressure/velocity normalizations at the inlet
            # x=0, for the mean (propagating) component only. Not steady flow.
            fixed_pressure=x-y+20*np.log10(abs((1+r)/(1+rs)))
            fixed_velocity=x-y+20*np.log10(abs((1-r)/(1-rs)))
            wr.writerow([f,*[round(float(val),9) for val in (z,y,x,x-y,x-z,brad,srad,qrad,x-y-x0+y0)],f'{max(err,err2,err3):.3e}',*[round(float(z),9) for z in (fixed_pressure,fixed_velocity,rs.real,rs.imag,r.real,r.imag)]])
