"""AIR-A, hypothetical resonant drive. This is a sizing check, not measured force or sound."""
from math import sin,cos,pi,radians,sqrt,fsum,hypot
from fin import case, save,rho
CD=1.28
# continuous force, center force constant, DC resistance, moving/total kg,
# digitised continuous-force values at x=(-3.2,-1.6,0,+1.6,+3.2) mm.
MOTORS={
   'M13':(.86,.69,1.9,.0054,.013,(.82,.86,.86,.78,.60)),
   'M16':(1.80,1.4,2.7,.007,.019,(1.5,1.73,1.74,1.55,1.23)),
   'M10':(.28,.29,1.9,.0025,.0063,(.25,.278,.27,.243,.18)),
   'H2W':(.53,2.58,9.6,.007,.019,(.53,)*5)
}
def loc(x,values):
    t=max(0.,min(4.,2+x/.0016))
    i=min(3,int(t))
    return values[i]+(t-i)*(values[i+1]-values[i])

def single(R=.2,b=.1,angle=20,f=5.,ell=.0082,N=2,ratio=.1,air=1.,actual=1.,detune=0.,gain=1.,steps=3600,motor="M13",extra_J=0.,opposite=False):
    a=radians(angle)
    w=2*pi*f
    Fi,Ki,Rw,m,mt,curve=MOTORS[motor]
    z=case(motor,N,R,b,R*sin(a),f,air)
    I=z['I_s_kgm2']+z['I_air_kgm2']+extra_J
    k=(I+m*ell*ell)*w*w*(1+detune)
    Itrue=z['I_s_kgm2']+actual*z['I_air_kgm2']+extra_J
    drag0=z['drag_peak_mNm_CD1']*CD*.001
    vtip=R*a*w
    dFmax=rho*b*R*vtip**2*CD/6
    T,F,P,V,Ie=[],[],[],[],[]
    for i in range(steps):
        s=2*pi*i/steps
        q=a*sin(s)
        dq=a*w*cos(s)
        ddq=-q*w*w
        x1=ell*cos(q)
        x2=-ell*sin(q)
        dx=x1*dq
        ddx=x1*ddq+x2*dq*dq
        g=cos(s)*abs(cos(s))*(1 if dq>0 else ratio)
        load=drag0*g
        torque=Itrue*ddq+k*q+load
        F.append(torque/x1+m*ddx)
        T.append(dFmax*g*cos(q)*N)
        P.append(load*dq)
        x=(-1 if opposite else 1)*ell*sin(q)
        Kloc=gain*Ki*loc(x,curve)/Fi
        Ie.append(F[-1]/Kloc)
        V.append(Ie[-1]*Rw+Kloc*dx)
    rms=lambda x:sqrt(fsum(z*z for z in x)/steps)
    peak=lambda x:max(map(abs,x))
    return dict(motor=motor,delta_J_kgm2=extra_J,N=N,R_mm=R*1e3,b_mm=b*1e3,angle=angle,f=f,ell_mm=ell*1e3,
                amplitude_mm=R*sin(a)*1e3,ratio=ratio,
                true_added_mass_scale=actual,relative_k_error=detune,relative_Ki=gain,
                M_without_aux_inc_reinforcement_g=N*(mt*1e3+z['panel_g']+extra_J*3000/R**2),travel_total_mm=ell*sin(a)*2000,
                lateral_excursion_mm=ell*(1-cos(a))*1000,edge_peak_m_s=vtip,
                total_T_conditional_mN=fsum(T)*1000/steps,force_amp_scale_mN=N*dFmax*1e3,
                k_required_mNm_per_rad=k*1000,root_peak_spring_mNm=k*a*1e3,
                peak_drag_mNm=drag0*1e3,F_peak_N=peak(F),F_rms_N=rms(F),I_peak_A=peak(Ie),I_rms_A=rms(Ie),
                coil_RI_plus_Bemf_peak_V=peak(V),Cu_loss_W=Rw*rms(Ie)**2,
                aero_power_W=fsum(P)/steps,peak_over_continuous=peak(Ie)*Ki/Fi,reverse_mount=opposite)

def tests():
    for case_extra in (2*.0024*.2**3/3,):
        for ratio in (.1,.25,.5,1.):
            for detune in (-.1,0.,.1):
                yield single(ratio=ratio,extra_J=case_extra,detune=detune)

    for f,a,l in [(5.,20,.0082),(3.,40,.00435),(2.5,40,.00435)]:
        for ratio in (.1,.25,.5,1.):
            yield single(f=f,angle=a,ell=l,ratio=ratio)
    for tag,n,f,a,l in [('M10',4,3.5,20,.0082),('M16',2,3.,40,.00435),('M16',2,5.,30,.0058),('M16',2,5.6,30,.0058),('H2W',2,5.,20,.0082),('M13',2,4.2,25,.0066)]:
        for opp in (False,True):
            yield single(f=f,angle=a,ell=l,motor=tag,N=n,opposite=opp)
    for detune in (-.20,-.10,-.05,-.02,.02,.05,.1,.20):
        yield single(detune=detune)
    for actual in (0.,.5,.7,.8,.9,1.1,1.25):
        yield single(actual=actual)
    for gain in (.85,.75):
        yield single(gain=gain)

if __name__=='__main__':
    z=single()
    assert abs(single(ratio=1.)['total_T_conditional_mN'])<1e-10
    assert abs(single(steps=720)['total_T_conditional_mN']-z['total_T_conditional_mN'])<1e-8
    assert z['travel_total_mm']<6.4 and 10<z['total_T_conditional_mN']<11
    assert z['peak_over_continuous']<1.0 and z['Cu_loss_W']<3.
    save('voice',tests())
    print('OK',z)
