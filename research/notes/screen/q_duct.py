"""Small independent check of 2-D B1 with eight openings between two rigid ducts. Acoustic plane wave only.
No flow, FSI, thermal or viscous losses. Time dependence exp(-i omega t).
Coordinates x, u=(y-y0(x))/h + 0.5. Rigid walls, weak Neumann formulation.
Modal Galerkin in u with M+1 ortho cosines; P2 elements along x.
Exterior cosine modes 0..N and exact exterior radiation impedance.
"""
import numpy as np
from pathlib import Path
import csv
from s_periodic import mode_match

def ports(f,M=12,N=192,ne=48,h=.007,p=.0082,L=.040,c=343.,a=.0092,enrich=True,H=.0752,count=8,lip=.0008):
    k=2*np.pi*f/c
    assert 0<h<=p and 0<k*p<2*np.pi and 0<k*L<np.pi
    assert k*H<np.pi and 0<=lip and H>=lip+(count-1)*p+h-1e-12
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
    X=np.kron(np.eye(2),Binv)
    G=np.block([[np.kron(np.eye(count),G[i*o:(i+1)*o,j*o:(j+1)*o]) for j in (0,1)] for i in (0,1)])
    Inc=np.zeros((2*o*count,2))
    Inc[0:o*count:o,0]=Inc[o*count::o,1]=1
    P=np.linalg.solve(G-1j*k*X,-2j*k*X@Inc)
    V=X@(P-2*Inc)
    scat=np.eye(2)+b*Inc.T@V
    err=np.max(np.abs(scat.conj().T@scat-np.eye(2)))
    rec=abs(scat[0,1]-scat[1,0])
    sym=abs(scat[0,0]-scat[1,1])
    assert max(err,rec,sym)<1e-8,(err,rec,sym)
    r,t=scat[:,0]
    return -20*np.log10(abs(t)),r,t,max(err,rec,sym)

if __name__=='__main__':
    from q_mixed import ports as periodic
    f0=[100,150,300,500,1000,1400,1600,1700,1800,1900,1940,1960,1970,1975,1980,1985,1990,1995,2000,2005,2010]
    with Path('Q_duct.csv').open('w',newline='') as fd:
        wr=csv.writer(fd)
        wr.writerow('Hz S_TL_dB Q_TL_dB Q_minus_S_dB Q_dTL_refine_dB S_dTL_refine_dB S_centered_TL_dB unitarity_recip_sym_max'.split())
        for f in f0:
            x,r,t,err=ports(f,8,768,64)
            x0,_,_,_=ports(f,4,384,32)
            y,_,_,err2=ports(f,8,768,64,a=0)
            y0,_,_,_=ports(f,4,384,32,a=0)
            center,_,_,_=ports(f,4,384,32,a=0,lip=.0054)
            wr.writerow([f,*[round(float(val),8) for val in (y,x,x-y,x-x0,y-y0,center)],f'{max(err,err2):.3e}'])
            if f in (100,500,2000):
                # Straight, mirror-symmetric 1/2-ribs at the end walls reproduce a periodic screen.
                test,r0,t0,_=ports(f,6,384,48,H=.0656,lip=.0006,a=0)
                ref,ra,ta,_=periodic(f,6,24,48,a=0)
                assert max(abs(r0-ra),abs(t0-ta),abs(test-ref))<1e-9
