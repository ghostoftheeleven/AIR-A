"""Thermal network from thermal.py + stock H1 Guarded, no hardware or network."""
from thermal import *
from trim.pulses import lag, Trace, Plant, experiment
from trim.guarded import Guard,Guarded

def run(c,chi=0.,seconds=300,seed=0,enable=True,sub=1,exit_m=.4,keep=False):
    m=Model(c)
    h1=Guard()
    ctl=Guarded(h1)
    dt=h1.dt
    n=round(seconds/dt)
    rng=np.random.default_rng(seed)
    noise=rng.normal(0.,c.sensor_sd_m,n)
    missed=rng.random(n)<.02
    z=v=f=0.
    y=m.initial()
    g0,a0=m.tilt(y,0)
    trim=(g0+chi*a0)*c.balanced
    q=[0.,0.]
    h=dt/sub
    r,i,j=lag(h,.25)
    trace=np.empty((n+1,4))
    trace[0]=(z,v,y[0],f)
    commands=np.zeros(n)
    first10=np.nan
    records=[]
    def acc(zz,vv,yy,time,active):
        mg_gas,mg_air=m.tilt(yy,time)
        bias=mg_gas+chi*mg_air-trim+c.residual_mg
        ref=c.local_wind if time<c.wind_sec else 0.
        a=c.plume_fraction
        drag=.8*K_REF*((1-a)*vv*abs(vv)+a*(vv-ref)*abs(vv-ref))
        return (G*1.e-6*bias+active-drag)/m.mz
    for k in range(n):
        t=k*dt
        if keep and k%10==0:
            gas,air=m.tilt(y,t)
            records.append(dict(t_s=t,z_m=z,v_ms=v,f_N=f,dTg_K=y[0]-m.air(t),dTf_K=y[1]-m.air(t),
                                dTa_K=y[2]-m.air(t),dTs_K=y[3]-m.air(t),dTe_K=y[4]-m.air(t),
                                gas_mg=gas,air_limit_mg=air,bias_mg=gas+chi*air-trim+c.residual_mg))
        u=ctl.step(None if missed[k] else z+noise[k]) if enable else 0.
        commands[k]=u
        q.append(u)
        active=q.pop(0)
        motor=abs(active)/h1.force
        for ii in range(sub):
            ti=t+ii*h
            # Same H1 impulse kernel for lag as trim.pulses.integrate.
            diff=f-active
            a0step=acc(z,v,y,ti,active)
            vm=v+a0step*(.5*h)+diff*lag(.5*h,.25)[1]/m.mz
            yn,ym=m.step(y,ti,h,vm,motor)
            am=acc(z,vm,ym,ti+.5*h,active)
            zn=z+v*h+.5*h*h*am+diff*j/m.mz
            vn=v+h*am+diff*i/m.mz
            y,z,v,f=yn,zn,vn,active+diff*r
        trace[k+1]=(z,v,y[0]-m.air(t+dt),f)
        if abs(z)>=.10 and np.isnan(first10):
            first10=t+dt
        if abs(z)>exit_m:
            n=k+1
            break
    tm=np.arange(n+1)*dt
    tr=Trace(tm,trace[:n+1],None,None,commands[:n],abs(z)>exit_m)
    res=tr.metrics(h1.force)
    on=commands[:n]!=0
    idx=np.flatnonzero(on)
    gas,air=m.tilt(y,tm[-1])
    res.update(case=c.name,chi=chi,seed=seed,initial_trim_mg=trim,final_gas_mg=gas,final_air_limit_mg=air,
               final_bias_mg=gas+chi*air-trim+c.residual_mg,first_10cm_s=first10,
               first_start_s=(idx[0]*dt if len(idx) else np.nan),
               min_abs_cmd_for_final_bias_pct=abs(gas+chi*air-trim+c.residual_mg)*1.e-6*G/h1.force*100)
    if keep:
        save(c.name+'_chi'+str(int(chi))+'_trace',records)
    return res

def fixed(c,h=.2,full=False):
    m=Model(c)
    y=m.initial()
    g0,a0=m.tilt(y,0.)
    initial=y
    out=dict(case=c.name,gas0_mg=g0,air0_mg=a0,frontal_person_W=m.q_person,intercept_light_W=m.q_light,
             long_f=m.ir[3],long_s=m.ir[4],sw_f=m.sw[3],sw_s=m.sw[4])
    checkpoints=[30,60,120,180,300,600,900]
    errmax=0.
    ext=0.
    max_fg=min_fg=0.
    time=0.
    for end in checkpoints:
        for k in range(round((end-time)/h)):
            y,ym=m.step(y,time,h)
            q,d=m.flux(ym,time+h/2,detail=True)
            max_fg=max(max_fg,d['W_FG'])
            min_fg=min(min_fg,d['W_FG'])
            ext+=h*d['W_external']
            errmax=max(errmax,abs(ext-sum(u*(v-w) for u,v,w in zip(m.C,y,initial))))
            time+=h
        time=float(end)
        gg,aa=m.tilt(y,time)
        out.update({f'mg_He_{end}':gg-g0,f'mg_air_{end}':aa-a0,
                    f'mg_both_{end}':gg+aa-g0-a0,f'Tg_vs_room_K_{end}':y[0]-m.air(time),
                    f'Ta_vs_room_K_{end}':y[2]-m.air(time)})
        if end==300:
            out.update(Tfilm_K_above_20=y[1],Tskin_K_above_20=y[3],Telec_K_above_20=y[4],
                       gas_heat_J_300=m.C[0]*(y[0]-initial[0]),gas_W_avg_300=m.C[0]*(y[0]-initial[0])/300,
                       max_to_gas_W_300=max_fg,min_to_gas_W_300=min_fg,
                       air_exchange_Ls_300=m.flux(y,time,detail=True)[1]['vent_Ls'])
    if errmax>1e-7:
        raise ArithmeticError(errmax)
    out['closure_J']=errmax
    # Asymptote uses final forcing. For an air ramp change air(0) to air(300).
    hold_time=1.e7 if c.person_sec<1.e6 else 300.
    y_eq=root(lambda x:m.flux(x,hold_time),y,tol=1.e-9)
    if np.linalg.norm(y_eq.fun)>1e-7:
        raise ArithmeticError(y_eq)
    eq_g,eq_a=m.tilt(y_eq.x,hold_time)
    out.update(mg_He_eq=eq_g-g0,mg_air_eq=eq_a-a0,mg_both_eq=eq_g+eq_a-g0-a0)
    return out

def cooling(c):
    m=Model(c)
    y=(.1,0.,0.,0.,0.)
    times=[]
    for i in range(9000):
        y,ym=m.step(y,i*.2,.2)
        if i+1 in [50,150,300,600,1200,2400,4500]:
            times.append((i+1,y[0]))
        if y[0]<=.1/np.e:break
    return dict(case=c.name,gas_1e_s=(i+1)*.2)

def cases():
    return [
        Case('zero'), Case('weight100',residual_mg=100),
        Case('webcam070',board=.7), Case('board1',board=1.),Case('board2',board=2.),
        Case('board1_out',board=1.,outboard=True),Case('board1_windows',board=1.,relief=True),
        Case('board1_warm',board=1.,warm=600.), Case('board1_hot',board=1.,warm=900.),
        Case('board1_hot_out',board=1.,warm=900.,outboard=True),
        Case('LED300',lamp_lx=300.), Case('beam10',direct_W=10.), Case('beam50',direct_W=50.),
        Case('walls03',walls_K=.3),Case('walls10',walls_K=1.0),Case('coolwalls',walls_K=-.5),
        Case('air05',air5_K=.50),Case('person120',person_m=1.20),Case('person200',person_m=2.),
        Case('person120_60s',person_m=1.20,person_sec=60.),Case('person090',person_m=.90),
        Case('local_plume',local_wind=.2,plume_fraction=.05),
        Case('local_plume10',local_wind=.2,plume_fraction=.10),
        Case('local_plume60s',local_wind=.2,plume_fraction=.05,wind_sec=60.),
        Case('mixed',board=1.,person_m=1.20,lamp_lx=300.),
        Case('mixed_purge',board=1.,person_m=1.20,lamp_lx=300.,motor_on_w=2.,motor_purge_ls=5.),
        Case('mixed_windows',board=1.,person_m=1.20,lamp_lx=300.,relief=True),
        Case('stable_plus10',board=1.,warm=900.,outboard=True,residual_mg=10.),
        Case('stable_plus50',board=1.,warm=900.,outboard=True,residual_mg=50.),
        Case('stable_out',board=1.,person_m=1.20,lamp_lx=300.,warm=900.,outboard=True),
    ]

def summaries():
    cs=cases()
    save('geometry',[dict(relief=b,A0=A0,V0=V0,Afilm=AF,Vfilm=V_HE,airvol=VA,
                 opening_m2=opening(b)[0],z_n_m3=opening(b)[1],stack_Ls_sqrtK=600*opening(b)[2],
                 air_mg_K=Model(Case(relief=b)).mass_perK,mz=MASS[b],he_mg_K=MG_PER_K)
                    for b in [0,1]])
    save('cooling',[cooling(c) for c in [Case('ref'),Case('altfilm',film_gm2=18.),
                         Case('hiEm',eps_f=.63),Case('loConv',scale_gas=.6,scale_air=.6),
                         Case('hiConv',scale_gas=1.7,scale_air=1.7),Case('windows',relief=True)]])
    save('fixed',[fixed(c) for c in cs])
    out=[]
    for c in cs:
        for chi in [0.,1.]:
            passive=run(c,chi,enable=False,exit_m=.10000001)
            m=run(c,chi,keep=c.name in ['board1','mixed','person120'])
            m.update(passive10_s=passive['first_10cm_s'])
            out.append(m)
    save('control',out)
    # Substitution check against original H1 before thermal interactions.
    for mg in [0.,100.]:
        old=experiment(Plant(excess_g=mg*.001),Guard(),policy=Guarded).metrics(.03)
        new=run(Case('test',residual_mg=mg),chi=0.)
        print("Reference",mg,[(k,round(old[k],4),round(new[k],4)) for k in ['peak_cm','starts','cmd_pct','median_low_s']])
    print('Done.')
if __name__=='__main__':
    summaries()
