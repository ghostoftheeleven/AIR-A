"""Re-evaluate equilibrium and strut loads of external crib for each candidate.
No modifications to reference script. Reads /tmp/air-a-cradle/cradle.py only."""
from shape_fit import *
G=cr.G
GRID=(1.5,2.,2.5,3.,3.5,4.)
SHAPES={'S':Shoulder(.3915,.3915,0.,4),
        'E':Shoulder(.390,.412,0.,4),
        'A':Shoulder(.390,.410,.120,12),
        'B':Shoulder(.389,.403,.120,16)}
WEATHER=[(20.,101.325),(15.,103.),(28.,98.),(30.,97.)]
REFERENCE=properties(SHAPES['S'])

def weather(s,W):
    contact=cap(s.clone(VLOSS),W)
    extension=0. if s==SHAPES["S"] else .009
    out=[]
    for tc,pk in WEATHER:
        f=(FILL*(tc+273.15)/293.15*101.325/pk)**(1/3)
        ss=s.clone(f)
        # Fixed fabric length to top nodes supplied by upper support
        def fn(z):return cap(ss,W,h=.095-z)['length_m']-contact['length_m']-extension
        z=brentq(fn,-.055,.055)
        cc=cap(ss,W,h=.095-z)
        # Equivalent tangent angle for the spherical directional load routine.
        e=(.403+.095*cc['cot'])/math.hypot(1.,cc['cot'])
        test=cr.cradle(r=e,W=W)
        assert abs(test['H']-cc['H_N'])<1.e-10
        out.append(dict(temp_C=tc,abs_kPa=pk,extension_mm=extension*1.e3,scale=f,fill=f**3,
            gas_L=volume_l(ss),equiv_sphere_r_mm=(volume_l(ss)*.001*3/(4*math.pi))**(1/3)*1000,
            centre_shift_m=z,equiv_radius_m=e,**cc))
    return out

def stresses(s):
    props=properties(s)
    W=props['after_cell_g']*G/1.e3
    cases=weather(s,W)
    columns=[]
    labels=[]
    for state in cases:
        e=state['equiv_radius_m']
        options={'static':{},'low':{'uniform':0.},'high':{'uniform':1.}}
        options.update({f'wave{n}':{'mode':'wave'+str(n)}for n in [2,4,6,8,10]})
        options.update({f'T{t}Q{u}v{v}':{'thrust':t*.03,'drive_tau':u*.001,'vert_deg':v}for t,u,v in itertools.product([-1,1],[-1,1],[-30.,0.,30.])})
        options.update({f'lose{i}':{'mode':f'lose{i}'}for i in range(10)})
        for case,extra in options.items():
            labels.append(str(state['temp_C'])+'_'+case)
            columns.append(cr.loads_case(nd,B,W,radius=e,**extra))
    assert len(columns)==120
    rhs=np.column_stack(columns)
    N,L,_,E,_=cr.static_problem(nd,mb,cr.loads(nd,B,W))
    f=np.linalg.lstsq(E,-rhs,rcond=None)[0]
    assert norm(E@f+rhs)<1.e-7
    data=N,L,f,E,rhs,labels
    sides,nn,ratio=cr.size_over_tests(data,2.,GRID)
    old=cr.internal(data,sides0)
    oldratio=-old*L[:,None]**2*12/(math.pi**2*.0018834*sides0[:,None]**4)
    u=np.linalg.lstsq(E.T,-nn*L[:,None]/sides[:,None]**2/2179.3,rcond=None)[0]
    peak=norm(u.reshape(len(nd),3,len(labels)),axis=1)
    summary=dict(test_count=len(labels),min_side_mm=sides.min(),max_side_mm=sides.max(),
           delta_sizes=int(np.count_nonzero(sides-sides0)),belt_g=.10*sum(L*sides**2),
           max_deflect_mm=peak.max()*1e3,max_static_deflect_mm=peak[:,0].max()*1e3,
           peak_over_pcr=ratio.max(),original_sizes_peak_over_pcr=oldratio.max(),
           static_over_pcr=ratio[:,0].max(),reaction_N=W)
    return sides,cases,summary

def fabric(s,n=40,w=.010):
    contact=weather(s,1.75)[0]
    # New strips start on the cap at nominal contact latitude.
    t=math.asin(contact['cap_z']/(s.C*VLOSS))
    half=integral(lambda a:ag(s,a),-math.pi/2,t)
    rr=[s.rho(u)for u in [.45,.16,-.16,-.45,-.70,-.88]]
    loops=math.tau*sum(rr)
    weight=(half*n+loops)*w*10*1.1
    joins=n*(len(rr)+2)
    join_mass=joins*.010
    return dict(retaining_strips=n,width_mm=w*1.e3,strip_length_m=half,hoops_m=loops,
       joints=joins,joins_g=join_mass,web_g=weight,reinforcement_g=weight+join_mass+.20,
       unsupported_chord_mm=2000*s.R*math.sin(math.pi/n),
       nominal_arc_relief_mm=s.R*1000*(1-math.cos(math.pi/n)))

def support_budget(s):
    sides,cases,frame=stresses(s)
    p=properties(s)
    cup=cases[0]
    a=fabric(s)
    sparse=fabric(s,20,.012)
    extra_pp=1.10*10*p['area_m2']+.8-cup['cup_g'] # whole jacket including 10%, replaces cap
    fan_mount=4*sum(v[-1] for v in B)*.4
    misc=fan_mount+60*.0744+24*.0372+cup['cup_g']+2.4+.8
    eq=frame['belt_g']+misc
    keep=s is not SHAPES['S']
    return sides,cases,dict(**p,**frame,**a,fan_mount_g=fan_mount,cup_g=cup['cup_g'],support_core_g=eq,
        dry_available_noextra_g=p['after_cell_g']-eq,
        dry_available_sparse_g=p['after_cell_g']-eq-(sparse['reinforcement_g'] if keep else 0.),
        dry_available_restrained_g=p['after_cell_g']-eq-(a['reinforcement_g'] if keep else 0.),
        dry_available_fullcover_g=p['after_cell_g']-eq-(extra_pp if keep else 0.),
        delta_sparse_g=sparse['reinforcement_g'] if keep else 0.,
        delta_fullcover_g=extra_pp if keep else 0.)

def run():
 summaries=[];scenarios=[];sizes=[]
 for name,s in SHAPES.items():
    sides,states,row=support_budget(s)
    if name=='S':reference=row
    d={k.replace('dry_available_','gain_'):row[k]-reference[k]for k in row if k.startswith('dry_available_')}
    summaries.append(dict(name=name,R_m=s.R,C_m=s.C,lam=s.lam,k=s.k,**row,**d))
    for obj in states:scenarios.append(dict(name=name,**obj))
    for member,w in zip(mb,sides):
        sizes.append(dict(name=name,nodeA=member[0],nodeB=member[1],role=member[2],square_mm=w))
    print(name,'mass',*[round(row[k],3) for k in ['lift_g','cell_g','support_core_g','cup_g','belt_g','reinforcement_g','max_deflect_mm','peak_over_pcr']])
    print('deltas',d)
    print('centers',[(round(r['scale'],4),round(r['centre_shift_m']*1e3,2),round(r['cap_r']*1e3,1)) for r in states])
 save('supports',summaries)
 save('weather',scenarios)
 save('sizes',sizes)
if __name__=='__main__':run()
