"""AIR-A bench screens. Free-air pressure and inertia models, not SPL or flight measurements.
Python 3.9+, no packages. Rebuild all derived CSV files with python3 fin.py.
"""
import csv
import cmath
import math
from pathlib import Path

pi = math.pi
rho, c, pref = 1.204, 343., 20e-6
DEST = Path(__file__).resolve().parent

def save(name, rows):
    rows = list(rows)
    with (DEST / (name + '.csv')).open('w', newline='', encoding='utf8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.8g') if isinstance(v,float) else v for k,v in row.items()})

def db(p):
    return 20*math.log10(p/pref)

def gain(f):
    a,b,c1,d=20.598997,107.65265,737.86223,12194.217
    return f**4/((f*f+a*a)*math.hypot(f,b)*math.hypot(f,c1)*(f*f+d*d))

def weight(f):
    if not 20<=f<=20000: raise ValueError('In-band screen only')
    return 20*math.log10(gain(f)/gain(1000))

def allowed(bg=25.,delta=1.):
    return bg+10*math.log10(10**(delta/10)-1.)

def dip(f,r):
    kr = 2*pi*f*r/c
    return (1+1j*kr)*cmath.exp(-1j*kr)/(4*pi*r*r)

def single_tones():
    for f in (3,5,10,15,20,30,50,63,80,100,125,200,250,300,500,1000,2000,4000,8000):
        w=2*pi*f
        for r in (0.5,1.,2.):
            response = abs(dip(f,r))
            pa=pref*10**((allowed()-weight(f))/20) if f>=20 else None
            yield dict(f_Hz=f,r_m=r,kr=w*r/c,kD_200mm=w*.2/c,Dmax_at_kD03_mm=.3*c/w*1e3,
                       dBZ_per_1mN_rms=db(response*.001),A_dB=weight(f) if pa else '',
                       tone_allowance_Pa_rms=pa if pa else '',
                       equivalent_mN_rms=pa/response*1000 if pa else '',
                       eq_net_monopole_mm3_rms=pa*4*pi*r/(rho*w*w)*1.e9 if pa else '')

def click():
    # Use measured pressure AFTER A filtering. Valid for separate full events with additive energies only.
    for f in (3.,5.,10.,15.):
        for N in (1,2,4):
            rate=2*f*N
            for fraction in (1.,.5,.1):
                sel=allowed()+10*math.log10(fraction/rate)
                yield dict(rate_Hz=f,wings=N,combined_nonoverlap_events_per_s=rate,energy_fraction=fraction,
                           max_event_SEL_dBA=sel,if_all_energy_in_1ms_Leq_dBA=sel+30,
                           max_integrated_pA2_Pa2s=pref*pref*10**(sel/10))

def panel(R,b):
    # 1 mm perimeter, 0.5 mm interior grid, 50 mm pitch. Skin and seams, kg/m^2.
    ns, nc = round(R/.05), round(b/.05)
    seam_skin=.0068+.005
    big,small=.0012,.00036
    m=R*b*seam_skin + big*(2*R+2*b) + small*((nc-1)*R+(ns-1)*b)
    I=R*b*seam_skin*R**2/3 + big*(2*R**3/3+b*R**2)
    I+=small*((nc-1)*R**3/3+b*sum((R*i/ns)**2 for i in range(1,ns)))
    return m,I

def case(tag,N,R,b,amp,f,frac_air=1.):
    # 'amp' is the edge displacement from neutral in m. Uniform rectangular plate.
    theta=math.asin(amp/R)
    w=2*pi*f
    m,Is=panel(R,b)
    u=R*theta*w
    area=N*R*b
    ref=rho*area*u**2/12
    ma=frac_air*pi*rho*b**2*R/4
    Ia=ma*R**2/3
    Isum=Is+Ia
    intrq=Isum*w*w*theta
    dragtrq=2*ref/N*.75*R
    # Peak if M = M_a sin(t) + M_d cos(t)|cos(t)|, not their simple sum.
    peak=intrq if intrq>=2*dragtrq else dragtrq+intrq**2/(4*dragtrq)
    v=area*R*theta/2
    rate=area*u/2
    omega=w*theta
    return dict(case=tag,N=N,R_mm=R*1000,b_mm=b*1000,amp_mm=amp*1000,f_Hz=f,fluid_fraction=frac_air,
                theta_deg=math.degrees(theta),tip_peak_m_s=u,
                same_amp_if_pure_translation_scale_mN=rho*area*(w*amp)**2/4*1000,mean_scale_C1_total_mN=1000*ref,C_needed_10=.01/ref,C_needed_30=.03/ref,C_needed_100=.100/ref,
                f_needed_10_C1_Hz=f*math.sqrt(.01/ref),f_needed_30_C1_Hz=f*math.sqrt(.03/ref),
                f_needed_100_C1_Hz=f*math.sqrt(.1/ref),
                panel_g=1000*m,gas_equiv_g=1000*ma,I_s_kgm2=Is,I_air_kgm2=Ia,
                k_for_res_mNm_rad=1e3*Isum*w*w,inertia_peak_mNm=intrq*1000,
                inertia_peak_only_fluid_mNm=1e3*Ia*w*w*theta,
                inertial_fluid_force_peak_mN=ma*R*w*w*theta*500,
                drag_peak_mNm_CD1=1000*dragtrq,need_peak_no_spring_mNm_CD1=1000*peak,
                aerodynamic_power_per_wing_mW_CD1=1e3*4/(3*pi)*dragtrq*omega,
                active_plus_M13_g=N*(13+1000*m),active_plus_PM1105_g=N*(12+1000*m),active_plus_H2W_g=N*(19+1000*m),
                all_sweeping_Vpk_L=v*1000,all_sweeping_Qpk_L_s=rate*1000,
                routed_via_5mm_seam_speed_m_s=rate/(N*.005*(2*R+b)),
                power_in_perfect_motor_10mNm_bound_mW_all=1000*N*4*theta*f*.010)

def series():
    yield from (case('swing',2,.2,.1,.2*math.sin(math.radians(40)),f,a)
                for f in (2.,3.,4.,5.) for a in (1.,.5,0.))
    for tag,N,R,b in [('2big',2,.3,.2),('4small',4,.2,.1),('2big_longhinge',2,.2,.3),('4small_longhinge',4,.1,.2)]:
        for amp in (.01,.02):
            f30=case(tag,N,R,b,amp,1.)['f_needed_30_C1_Hz']
            for f in (3.,5.,10.,f30):
                for a in (1.,.5,0.):
                    yield case(tag,N,R,b,amp,f,a)

def membranes():
    for a,b in ((.3,.2),(.2,.1),(.1,.1),(.05,.05)):
        for s in (.0068,.010,.0175):
            for T in (.1,.25,.5,1.,2.):
                k=pi*math.hypot(1/a,1/b)
                w0=k*math.sqrt(T/s)
                w=w0
                for _ in range(15):
                    mA=2*rho/math.sqrt(k*k-(w/c)**2)
                    w=k*math.sqrt(T/(s+mA))
                yield dict(a_mm=1000*a,b_mm=1000*b,m_areal_g_m2=s*1.e3,T_N_m=T,mode_11_vac_Hz=w0/(2*pi),
                           mode_11_in_air_screen_Hz=w/(2*pi),added_air_g_m2=mA*1000)

def cancellation():
    # Exact pressure per unit complex force at +a and -a, opposing along x.
    a=.4
    for f in (3,5,20,50,100,200,500,1000):
        for r in (1.,1.5,2.,5.,10.):
            near=dip(f,r-a)
            far=dip(f,r+a)
            ratio=abs(near-far)/(abs(near)+abs(far))
            yield dict(f_Hz=f,ear_from_center_m=r,kd_800mm=2*pi*f*.8/c,
                       pressure_relative_to_sum_abs=ratio,dB_relative_to_sum_abs=20*math.log10(ratio),
                       dBZ_if_1mN_each_opposed=db(abs(near-far)*.001))

def source_reconstruction():
    # 2014 Fig 6 line readings, NOT direct simultaneous measurements.
    for skin,f,L,q in [('B',7,51.5,20.5),('A',8,64.7,18.15),('B',8,53.8,16.9),
                       ('A',9,67.,15.7),('B',9,55.,14.55)]:
        yield dict(skin=skin,f_Hz=f,L_dBA=L,q_graph=q,F_inferred_mN=9.80665*L/q,
                   reading_low_mN=9.80665*(L-.6)/(q+.5),reading_high_mN=9.80665*(L+.6)/(q-.5))

if __name__=='__main__':
    assert abs(weight(1000))<1e-10 and abs(weight(100)+19.14)<.05
    assert abs(allowed()-19.132)<.003
    assert abs(abs(dip(0,1))*4*pi-1)<1e-12
    assert abs(panel(.2,.1)[0]*1e3-1.136)<1e-8
    for z in series():
        assert abs(z['mean_scale_C1_total_mN']*z['C_needed_30']-30)<1e-10
        assert z['need_peak_no_spring_mNm_CD1']>=max(z['inertia_peak_mNm'],z['drag_peak_mNm_CD1'])-1.e-12
    for name,fn in (('tones',single_tones),('clicks',click),('panels',series),('membrane',membranes),
                    ('cancellation',cancellation),('Lu2014_estimates',source_reconstruction)):
        save(name,fn())
    print(f'OK: total budget {allowed():.3f} dBA, two independent {allowed()-10*math.log10(2):.3f} dBA')
