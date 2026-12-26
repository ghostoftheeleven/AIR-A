"""Parameter perturbations, closure and controller benchmark. No measurements."""
import itertools
from audit import *
from scipy.integrate import solve_ivp

def controls(cases_ref):
    # Seed 0 in control.csv, rerun with four alternative pseudo-random range noise streams.
    out=[]
    for c in cases_ref:
        if c.name not in {'board1','board1_out','person120','mixed','stable_plus10','LED300','air05','mixed_windows'}:
            continue
        for chi in (0.,1.):
            for seed in (1,2,3,4):
                out.append(run(c,chi,seed=seed))
    save('noise',out)
    def cast(s):
        try:return float(s)
        except:return s
    with open(OUT/'control.csv') as hh:
        out.extend({k:cast(v) for k,v in ro.items()} for ro in csv.DictReader(hh))
    summary=[]
    for c in cases_ref:
        for chi in [0.,1.]:
            rows=[r for r in out if r['case']==c.name and r['chi']==chi]
            d=dict(case=c.name,chi=chi,n=len(rows))
            for col in ['starts','first_start_s','cmd_pct','peak_cm','median_low_s','low_pct']:
                seq=[r[col] for r in rows]
                d[col+'_min']=min(seq)
                d[col+'_median']=float(np.median(seq))
                d[col+'_max']=max(seq)
            summary.append(d)
    save('noise_summary',summary)

def sensitivity(cs):
    out=[]
    perturb={'ref':{},'shiny film':{'eps_f':.03},'polymer side':{'eps_f':.63},'thin AIR':{'film_gm2':18.},
             'translucent':{'eps_s':.25,'tau_s':.65},'opaque':{'eps_s':.90,'tau_s':0.},
             'slow mixing':{'scale_air':.55,'scale_gas':.60,'vbase':.004,'cd_vent':.30,'background_ls':.05},
             'quick mixing':{'scale_air':1.65,'scale_gas':1.40,'vbase':.04,'cd_vent':.70,'background_ls':2.},
             'light skin':{'skin_scale':.7},'frame coupled':{'skin_scale':1.5},
             'reflective visible':{'alpha_s':.08,'tau_sw':.12,'alpha_f':.08},
             'absorbing visible':{'alpha_s':.45,'tau_sw':.35,'alpha_f':.30},
             'board small':{'board_capacity':6.},'board large':{'board_capacity':22.},
             'poor mixed gas k':{'k_he_mix':.115},'pure He k':{'k_he_mix':.151},
             'window vents':{'relief':True},'thermal exit':{'outboard':True},
             'slow+shiny':{'eps_f':.03,'scale_air':.55,'scale_gas':.60,'vbase':.004,'cd_vent':.3,'background_ls':.05},
             'fast+polymer':{'eps_f':.63,'scale_air':1.65,'scale_gas':1.4,'vbase':.04,'cd_vent':.70,'background_ls':2.}}
    for c in cs:
        if c.name not in {'board1','LED300','person120','mixed','walls03','air05'}:continue
        for tag,opt in perturb.items():
            rec=fixed(replace(c,**opt),h=.5)
            out.append(dict(change=tag,**rec))
        if c.person_m:
            for add in [Case('low'),Case('high')]:
                cfg={'person_K':4.,'person_width':.36} if add.name=='low' else {'person_K':10.,'person_width':.50}
                out.append(dict(change='source '+add.name,**fixed(replace(c,**cfg),h=.5)))
    save('sensitivity',out)
    for key,bunch in itertools.groupby(out,key=lambda x:x['case']):
        rows=list(bunch)
        print(key,'bounds',[(k,round(min(r[k] for r in rows),2),round(max(r[k] for r in rows),2)) for k in ('mg_He_300','mg_both_300')],flush=True)

def long_cases():
    rows=[]
    for c in [Case('board1',board=1.),Case('mixed',board=1.,lamp_lx=300.,person_m=1.20)]:
        for chi in [0.,1.]:
            rows.append(run(c,chi,seconds=900))
    save('long900',rows)

def checks(cs):
    # Brute geometric and steady zero tests, including radiative reciprocity.
    assert abs(MG_PER_K-925.486)<.001 and abs(VA-.39687676)<1e-7
    assert abs(V0-.6230943751)<1.e-9
    assert abs(Model(Case()).flux((0.,)*5,10)[0])<1.e-12
    for c in cs:
        m=Model(c)
        for y in [(.01,.03,.02,.01,11.),(-.15,.02,-.2,.01,5.)]:
            q,z=m.flux(y,25.,vel=.022,motor=1.,detail=True)
            assert abs(sum(q)-z['W_external'])<1.e-10
    # Compare with DOP853 for the tethered thermal network.
    rows=[]
    for c in cs:
        if c.name not in {'board1','LED300','person120','mixed','air05','walls03','mixed_windows'}: continue
        m=Model(c)
        def rhs(t,y):
            q=m.flux(y,t)
            return np.array(q)*m.invC
        z=solve_ivp(rhs,(0,300.),m.initial(),method='DOP853',atol=1e-12,rtol=1.e-10)
        assert z.success
        a,b=m.tilt(z.y[:,-1],300)
        res=fixed(c)
        assert abs(res['mg_He_300']-a)<.001 and abs(res['mg_air_300']-b)<.001
        rows.append(dict(case=c.name,closure_J=res['closure_J'],gas_error_mg=res['mg_He_300']-a,
                         air_error_mg=res['mg_air_300']-b))
    save('verification',rows)
    rows=[]
    for c in [Case('weight100',residual_mg=100),Case('mixed',board=1,lamp_lx=300.,person_m=1.20)]:
        for chi in [0.,1.]:
            for n in [1,4]:
                r=run(c,chi,sub=n)
                rows.append(dict(sub=n,**r))
    save('stepcheck',rows)
    ref=experiment(Plant(excess_g=.100),Guard(),steps=4,policy=Guarded).metrics(.03)
    print('Original H1 with native integrator only',ref,flush=True)
if __name__=='__main__':
    cs=cases()
    checks(cs)
    sensitivity(cs)
    long_cases()
    controls(cs)
