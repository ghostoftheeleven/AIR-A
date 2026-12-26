"""Small independent check of 2-D B1 periodic screen. Acoustic plane wave only.
No flow, FSI, thermal or viscous losses. Time dependence exp(-i omega t).
Coordinates x, u=(y-y0(x))/h + 0.5. Rigid walls, weak Neumann formulation.
Modal Galerkin in u with M+1 ortho cosines; P2 elements along x.
Exterior Fourier modes -N..N and exact exterior radiation impedance.
"""
import numpy as np
from pathlib import Path
import csv
from s_periodic import mode_match

def ports(f,M=12,N=192,ne=48,h=.007,p=.0082,L=.040,c=343.,a=.0092,enrich=True):
    k=2*np.pi*f/c
    assert 0<h<=p and 0<k*p<2*np.pi and 0<k*L<np.pi
    b=h/p
    n=np.arange(-N,N+1)[:,None]
    m=np.arange(M+1)[None,:]
    w=np.sqrt(1+(m>0).astype(float))
    def E(r):return np.sinc(r)*np.exp(-1j*np.pi*r)
    J=.5*w*(E(n*b-.5*m)+E(n*b+.5*m))
    q=np.sqrt(1-(2*np.pi*n/(k*p))**2+0j)
    # integral of phi_i phi'_j and phi'_i phi'_j, ' = partial_y
    def H(r):return 2.*(r%2)/np.where(r==0,1,r)
    C=-w.T*w*m/(2*h)*(H(m+m.T)+H(m-m.T))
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
        J=np.hstack((J, (E(n*b-.25)+E(n*b+.25))/np.sqrt(2), (E(n*b-.25)-E(n*b+.25))/(1j*np.sqrt(2))))@change
        M+=2
        assert np.max(np.abs(V.T@V-np.eye(M+1)))<2e-9
        C=V.T@Vd
        D=Vd.T@Vd
    B=b*J.conj().T@(J/q)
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
    Inc=np.zeros((2*o,2))
    Inc[0,0]=Inc[o,1]=1
    P=np.linalg.solve(G-1j*k*X,-2j*k*X@Inc)
    V=X@(P-2*Inc)
    scat=np.eye(2)+b*V[[0,o]]
    err=np.max(np.abs(scat.conj().T@scat-np.eye(2)))
    rec=abs(scat[0,1]-scat[1,0])
    sym=abs(scat[0,0]-scat[1,1])
    assert max(err,rec,sym)<1e-8,(err,rec,sym)
    r,t=scat[:,0]
    return -20*np.log10(abs(t)),r,t,max(err,rec,sym)

if __name__=='__main__':
    f0=[100,120,150,180,200,250,300,350,400,460,500,700,800,1000,1250,1400,1500,1750,2000]
    with Path('Q_mixed.csv').open('w',newline='') as fd:
        wr=csv.writer(fd)
        wr.writerow('Hz S_TL_dB Q_TL_dB Q_minus_S_dB R_re R_im T_re T_im T_plusphase_rad Q_delta_TL_mixed8_12_dB S_absTLerror_dB unitarity_recip_sym_max'.split())
        for f in f0:
            x,r,t,err=ports(f,12,256,96)
            x0,_,_,_=ports(f,8,128,48)
            test,r0,t0,_=ports(f,12,256,96,a=0)
            ref,ra,ta=mode_match(f,40,512)
            assert abs(test-ref)<5e-6,(test,ref)
            assert max(abs(r0-ra),abs(t0-ta))<2e-5
            assert abs(x-x0)<1e-5
            wr.writerow([f,*[round(float(val),10) for val in (ref,x,x-ref,r.real,r.imag,t.real,t.imag,np.angle(t),x-x0,abs(test-ref))],f'{err:.3e}'])
            if f in (100,150,300,500,1000,2000):print(f, round(ref,7),round(x,7),round(x-x0,9),round(np.angle(t),7),f'{err:.3e}')
    for f in (500,2000):
        print('Convergence',f)
        for m,n,d in [(2,32,8),(4,64,16),(8,128,32),(16,256,64),(16,512,64),(16,256,128),(24,384,96)]:
            print(m,n,d,round(ports(f,m,n,d)[0],9))
