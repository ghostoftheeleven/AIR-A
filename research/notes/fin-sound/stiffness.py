"""Two perimeter spars with an ideal clamp. Sensitivity only. No torsion or FSI eigenproblem."""
from voice import single
from fin import panel,save,rho
from math import pi,radians,sqrt

def trial(tag,R,b,N,ang,f,tubes=0,E=25e9,motor="M13",ell=.0082):
    # Translation normal to a thin plate. Modal screening assumes uniform beam line mass.
    m0,J0=panel(R,b)
    dm=tubes*(.0036-.0012)*R
    Jx=dm*R*R/3
    EI=E*pi/64*((2-tubes)*.001**4+tubes*(.002**4-.001**4))
    ma=pi*rho*b*b*R/4
    mb=m0+dm
    W=2*pi*f
    a=radians(ang)
    Fbend=1.875104**2/(2*pi*R**2)*sqrt(EI*R/(mb+ma))
    qD=.5*rho*b*1.28*(W*R*a)**2
    qA=(mb+ma)*W*W*a
    z=single(R=R,b=b,angle=ang,f=f,ell=ell,N=N,motor=motor,extra_J=Jx)
    k=z['k_required_mNm_per_rad']*.001
    d=.0006
    L=2*79.3e9*pi*d**4/(32*k)
    S=16*k*a/(2*pi*d**3)
    m_wire=2*7850*pi*d*d*L/4
    short=R<=.2 and ang>10
    return dict(case=tag,tubes=tubes,E_GPa=E/1.e9,EI_Nm2=EI,panel_g=mb*1000,air_g=ma*1000,
        I_frame_kgm2=J0+Jx,mode_bend_in_air_Hz=Fbend,
        deflection_static_drag_peak_mm=1000*13*qD*R**4/(180*EI),
        deflection_static_inertial_peak_mm=1000*11*qA*R**4/(120*EI),
        torsion_target_mNm_per_rad=k*1000,root_peak_inertia_mNm=k*a*1000,
        wire_free_mm_each=1000*L if short else '',wire_mass_both_g=1000*m_wire if short else '',
        wire_tau_peak_MPa=S*1e-6 if short else '',
        total_mass_inc_actuator_wires_g=z['M_without_aux_inc_reinforcement_g']+1000*N*m_wire if short else '',
        peak_force_per_actuator_N=z['F_peak_N'] if short else '')

if __name__=='__main__':
    from math import asin,degrees
    rows=[]
    for case in (('target',.2,.1,2,20,5),('large',.3,.2,2,degrees(asin(.02/.3)),5),('small',.2,.1,4,degrees(asin(.02/.2)),5)):
        for tubes in (0,1,2):
            for E in (20e9,25e9,30e9):
                rows.append(trial(*case,tubes=tubes,E=E))
    assert rows[7]['EI_Nm2']/rows[1]['EI_Nm2']>14.99
    assert rows[7]['mode_bend_in_air_Hz']>15
    save('stiffness',rows)
    print('OK',rows[7])
