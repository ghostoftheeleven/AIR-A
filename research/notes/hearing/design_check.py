#!/usr/bin/env python3
"""Analytic/acoustic and exact 2IFC sensitivity examples. All numbers synthetic."""
from __future__ import annotations
from itertools import product
from math import log10, sqrt, pi, cos, exp
import json
import numpy as np
from scipy.stats import beta, binom

def lin(x): return 10**(x/10)
def db(x): return 10*log10(x) if x > 0 else None
def add(*args): return db(sum(lin(i) for i in args))
def db_sub(a,b): return db(lin(a)-lin(b))

def upper_bound(k, n, alpha=.05):
    return 1.0 if k == n else float(beta.ppf(1-alpha, k+1, n-k))

def exact(n, threshold=2/3, alpha=.05):
    # Key interval is iid fair. Sensitivity independent of interval, iid listener.
    k=np.arange(n+1)
    tops=beta.isf(alpha,k+1,n-k)
    tops[n]=1
    backwards=binom.cdf(k,n,.5)<=alpha
    detected=binom.sf(k-1,n,.5)<=alpha
    below=(tops<threshold)&~backwards&~detected
    admissible=(2*binom.cdf(np.minimum(k,n-k),n,.5)>alpha)
    # Given K=i, X counts correct trials with key=1, Y counts errors with key=1.
    # X~Bin(i,.5) and Y~Bin(n-i,.5), independent; key1=X+Y, response1=X+n-i-Y.
    both=np.zeros(n+1)
    for i in np.flatnonzero(below):
        x=np.arange(i+1)[:,None]
        y=np.arange(n-i+1)[None,:]
        both[i]=(binom.pmf(x,i,.5)*binom.pmf(y,n-i,.5)*
                 admissible[x+y]*admissible[x+n-i-y]).sum()
    def span(mask):
        z=k[mask]
        return list(map(int,z[[0,-1]])) if len(z) else None
    out=dict(trials=n,threshold=threshold,reversal=span(backwards),
        support=span(below),unresolved=span(~(backwards|detected|below)),
        detectable=span(detected),bias_ok_counts=span(admissible),
        upper_at_chance=float(tops[n//2]), rates={})
    for p in (.5,.55,.6,2/3,.75):
        mass=binom.pmf(k,n,p)
        out['rates'][f"{p:.5f}"]={'support':float(mass[below].sum()),
          'support_after_bias':float(mass @ both),'detectable':float(mass[detected].sum())}
    return out

def listening():
    result=[exact(n) for n in (40,80,120,160,240,400)]
    for n in (160,200,240,280,320):
        result.append(exact(n,threshold=.60))
    return result

def sector():
    count,room,limit=4,25.,1.
    all_src=room+db(lin(limit)-1)
    cap=all_src-db(count)
    away=14
    coherent_cap=all_src-2*db(count)
    def profile(e):
        offmax=cap-db(lin(6+3*e)-lin(-e))
        def whole_rawmax(f=6.5):
            # measured OFF, not room corrected for instrumentation
            raw=db(1+(lin(limit)-1)*(1-lin(f-room+e)))-2*e
            return dict(max_observed_delta=raw,
                  equiv_uncorrected_device_dBA=(room+db(lin(raw)-1) if raw>0 else None))
        return dict(e_dB=e,whole_at_F6_5=whole_rawmax(),whole_at_F14=whole_rawmax(14),
              cap_and_contrast_off_max_dBA=offmax,
              off_point_contrast_only=cap-db(lin(6+2*e)-1),
              room_if_Fminus1_66=db_sub(offmax,-1.66),
              room_if_F5_5=db_sub(offmax,5.5),room_if_F6_5=db_sub(offmax,6.5))
    def accepted(B,e=.2):
        lo=B+6+2*e
        hi=add(cap,B-e)-e
        return dict(off=B,on_min=lo,on_max=hi,nonempty=hi>=lo,
               source_nom_min=db_sub(lo,B),source_nom_max=db_sub(hi,B))
    return dict(room=room,limit=limit,total=all_src,sector=cap,
       sector_14other=db_sub(all_src,away)-db(count),
       coherent_cap=coherent_cap,
       nominal_delta_single=add(room,cap)-room,
       off_max_10=cap-db(lin(10)-1),
       profiles=[profile(e) for e in (0,.1,.2,.3,.4,.5)],
       possible_at_e0_2=[accepted(B) for B in (5.3,6.5,7.,7.5,8.,8.37)],
       fixed_source_rise_by_room=[{'off':b,'rise':add(b,all_src)-b} for b in (15,20,22,24,25,26,30)],
       four=[{'rho':r, 'gain':db(4+12*r), 'level':cap+db(4+12*r),
            'rise':add(room,cap+db(4+12*r))-room} for r in (0,.25,.5,1)],
       simultaneous_tone_fraction=[{'fraction':q,'cap_per_sector':all_src-db(4+12*q)}
                                   for q in (0,.01,.1,.25,.5,1)])
def chain():
    vcal=20e-6*10**(94/20)*1.1
    daq=20*log10(4.3e-6/(1.1*20e-6))
    mic=-2
    ein=.775*10**(-127/20)
    pret=20*log10(ein/(.025*20e-6))
    return {'GRAS_NI':dict(daq_db_flat=daq,daq_dBA_worst=daq+1.28,combined=add(mic,daq+1.28),
            cal_peak=sqrt(2)*vcal,cal_margin=20*log10(3.16/(sqrt(2)*vcal))),
            'NT1_2i2':dict(ein_V=ein,preamp_dBA=pret,combined=add(4,pret),
                            combined_if_2dB_lower_sensitivity=add(4,pret+2))}
def transients():
    def pulse(t, level, room=25., length=120.):
        return dict(level_on_device_only=level,duration=t,SEL_device=level+db(t),
            rise_during=add(room,level)-room,rise_120=add(room,level+db(t/length))-room,
            rise_125ms_rect=add(room,level+db(min(1,t/.125)))-room,
            rise_fast_ideal=add(room,level+db(1-exp(-t/.125)))-room)
    def beat(t,delta=1.5):
        sinc=abs(float(np.sinc(t*delta)))
        return dict(T=t,delta_Hz=delta,worst_dB_over_independent=db(1+sinc),
                    best_dB_over_independent=db(1-sinc))
    return dict(bursts=[pulse(t,l) for (t,l) in ((1,35),(.25,35),(.02,45),(1,40))],
                beats=[beat(t) for t in (.125,.25,1,4,120)])

def room_geometry():
    c=343.
    size=(4.5,3.5,2.6)
    modes=[(c*.5*sqrt(sum((n/L)**2 for n,L in zip(ns,size))),ns)
           for ns in product(range(10),repeat=3) if any(ns)]
    modes=sorted(modes)
    def near(t):
        m=min(modes,key=lambda v:abs(v[0]-t))
        return dict(BPF=t,mode=m[1],frequency=m[0],delta=m[0]-t)
    def geometry(r,theta,f,arm=.4):
        # Relative to 1 omni point source alone at 1 m, no room, phase at sources equal.
        d=[sqrt(r*r+arm*arm-2*r*arm*cos((theta-i*90)*pi/180)) for i in range(4)]
        phases=2*pi*f*np.array(d)/c
        gain=abs((np.exp(-1j*phases)/d).sum())**2
        return dict(receiver_radius_m=r,angle_deg=theta,frequency_Hz=f,d_m=d,
          independent=db(sum(1/v**2 for v in d)),equal_source_phase=db(gain),
          in_phase_at_receiver_bound=db(sum(1/v for v in d)**2))
    return dict(room_m=size,modes_below_100Hz=[x for x in modes if x[0]<100],
          closest=[near(f) for f in (75,100,150,180,200,225)],
          one_echo_R_effective_0_8_dB=[20*log10(1-.8),20*log10(1+.8)],
          freefield=[geometry(r,theta,f) for r in (1.,1.5) for theta in (0,45)
                     for f in (75,150,180,225,1000)])
def generate():
    return {'kind':'ILLUSTRATIVE CALCULATIONS ONLY / NO MEASUREMENTS',
           'sector':sector(),'chain':chain(),'transients':transients(),
           'room_geometry':room_geometry(),'listening':listening()}
if __name__=='__main__':
    print(json.dumps(generate(),indent=2,allow_nan=False))
