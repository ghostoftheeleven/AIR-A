"""Independent normal-incidence, lossless mode match for a straight slit screen only.
Two identical half-spaces, infinite 1-D grating, rigid through-slits.
B1 S geometry, no outer frame. Time convention exp(-i omega t).
"""
import csv
from pathlib import Path
import numpy as np
from check import ideal
def mode_match(f,M=10,N=128,h=.007,p=.0082,L=.040,c=343.0):
    # n and m count *even* cosine modes, including the plane wave at 0.
    k=2*np.pi*f/c
    assert 0<h<=p and 0<k*p<2*np.pi and 0<k*L<np.pi
    a=h/p
    n=np.arange(N+1)[:,None]
    m=np.arange(M+1)[None,:]
    integ=.5*(np.sinc(n*a-m)+np.sinc(n*a+m))
    J=integ*np.sqrt((1+(n>0).astype(float))*(1+(m>0).astype(float)))
    qout=np.sqrt(1-(2*np.pi*n/(p*k))**2+0j)
    B=a*J.T@(J/qout)
    # Left/right slit pressures (p_L,-p_R) for velocities both in +x
    # (C D;D C). The evanescent terms use stable exponentials.
    w=np.sqrt((2*np.pi*m.ravel()[1:]/(h*k))**2-1)
    x=k*w*L
    C=np.r_[1j/np.tan(k*L),-1j/(w*np.tanh(x))]
    D=np.r_[-1j/np.sin(k*L), 1j*2*np.exp(-x)/(w*(1-np.exp(-2*x)))]
    inc=np.zeros(M+1)
    inc[0]=1
    vp=np.linalg.solve(B+np.diag(C+D),inc)
    vm=np.linalg.solve(B+np.diag(C-D),inc)
    vl=vp+vm
    vr=vp-vm
    r=1-a*vl[0]
    t=a*vr[0]
    assert abs(abs(r)**2+abs(t)**2-1)<5e-12
    return -20*np.log10(abs(t)),r,t
if __name__=='__main__':
    f0=[100,120,150,180,200,250,300,350,400,460,500,700,800,1000,1250,1400,1500,1750,2000]
    with Path('S_periodic.csv').open('w',newline='') as fd:
        wr=csv.writer(fd)
        wr.writerow('Hz S_simple_TL_dB S_periodic_TL_dB R_re R_im T_re T_im T_plusphase_rad delta_TL_10_vs_20_dB'.split())
        for f in f0:
            x,r,t=mode_match(f,20,256)
            x0,_,_=mode_match(f,10,128)
            test,r0,t0=mode_match(f,0,0)
            assert abs(test-ideal(f))<5e-12
            test,r0,t0=mode_match(f,p=.007)
            assert abs(t0-np.exp(1j*2*np.pi*f*.040/343))<5e-12
            wr.writerow([f,*[round(float(val),10) for val in (ideal(f),x,r.real,r.imag,t.real,t.imag,np.angle(t),x-x0)]])
            if f in (100,150,300,500,1000,2000):print(f, round(ideal(f),7),round(x,7),round(x-x0,9),round(np.angle(t),7))
    for f in (500,2000):
        print('Convergence',f)
        for m,n in [(0,0),(0,64),(4,64),(10,128),(20,256),(40,512)]:
            print(m,n,round(mode_match(f,m,n)[0],9))
