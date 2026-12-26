"""Counterexample to deriving sound from the mean force. Point compact on-axis source only."""
from fin import *
from math import sin,cos,radians
from cmath import exp

def source(a=radians(20),f=5.,R=.2,b=.1,CD=1.28,ratio=.1,r=1.,n=3600):
    # Wing direction held fixed acoustically, changes of thrust projected onto that direction.
    x=[2*pi*j/n for j in range(n)]
    fpk=rho*CD*b*R*(2*pi*f*R*a)**2/6
    fadd=pi*rho*b**2*R/4*R/2*(2*pi*f)**2*a
    dry=[fpk*cos(q)*abs(cos(q))*(1 if cos(q)>0 else ratio)*cos(a*sin(q)) for q in x]
    fluid=[-fadd*sin(q)*cos(a*sin(q)) for q in x]
    dc=math.fsum(dry)/n
    for h in range(1,25):
        F=math.sqrt(2)*sum((A+B)*exp(-1j*h*q) for q,A,B in zip(x,dry,fluid))/n
        L=db(abs(F*dip(f*h,r)))
        kD=2*pi*h*f*math.hypot(R,b)/c
        yield dict(h=h,f_Hz=f*h,one_wing_DC_mN=dc*1000,one_wing_force_rms_mN=abs(F)*1000,kD_diagonal=kD,
                   L_unweighted_per_wing_dB_ref20uPa=L,
                   L_weighted_per_wing_dBA_20Hz_and_up_if_kD_le_03=L+weight(f*h) if 20<=f*h and kD<=.3 else '')

if __name__=='__main__':
    from voice import single
    rows=list(source())
    assert abs(rows[0]['one_wing_DC_mN']*2-single()['total_T_conditional_mN'])<1.e-8
    assert all(abs(a['one_wing_force_rms_mN']-b['one_wing_force_rms_mN'])<1.e-6 for a,b in zip(rows,source(n=1800)))
    save('harmonics',rows)
    print('OK: fundamental force (RMS, one wing, mN)',rows[0]['one_wing_force_rms_mN'])
