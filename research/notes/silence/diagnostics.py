"""Derived sensitivity, pressure and energy budgets. Calculation only."""
from resonator import *
if __name__=='__main__':
    p=[]
    for d in [26,34]:
        for t in [23,36,50]:
            pel=2*PET[t][1]*(t*.001/d)**3/(1-POISSON**2)
            p.append(dict(d_mm=d,t_um=t,ideal_ring_pressure_Pa=pel))
    save('pressure',p)
    L=tune(300,**BASE)
    q=peak(L,300,**BASE)
    totals=[]
    for share in [.25,.5,.75,1.]:
        totals.append(dict(energy_fraction=share,net_dB=-10*np.log10(1-share+share*q['Tpow'])))
    save('budget',totals)
    dL=(peak(L+1,300,**BASE)['fpeak_Hz']-peak(L-1,300,**BASE)['fpeak_Hz'])/2.
    q2=peak(L,900,**BASE)
    tab=dict(next_resonance=q2,slope_Hz_mm=dL,delta_over_r=corr(.013,S_REF),
       whistle_equivalent_mean_m_s={str(St):300*.0282962/St for St in [.4,.7]},
       free_flow_mean_fan_m_s=102.1/3600/S_FAN,
       free_flow_mean_exit_m_s=102.1/3600/S_EXIT,
       fan_pmax_Pa=2.34*9.80665,half_mass_after_frame_g=13.3-mass(L,**BASE)['total_g']*4)
    Path('derived.json').write_text(json.dumps(tab,indent=2)+'\n')
