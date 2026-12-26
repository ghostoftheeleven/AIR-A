"""Re-read all normal vectors from disk, then check inequalities in original coordinates."""
from certify import *
def reread(name):
    return list(csv.DictReader(open(OUT/(name+'.csv'))))
def check():
 sizes=reread('sizes')
 summary=reread('supports')
 table={x['name']:x for x in summary}
 ref=table['S']
 rows=[];stable=[]
 basebelt=sum(float(q['mass_g']) for q in csv.DictReader(open(CR/'sizes_light_cell.csv')))
 for name,s in SHAPES.items():
    sec=np.array([float(q['square_mm']) for q in sizes if q['name']==name])
    assert len(sec)==180
    f,z,_=change_length(s,float(table[name]['reaction_N']),0. if name=='S' else .009,slices=48)
    for lo,t in [(0.,'normal'),(-.010,'extra_inward')]:
        obs=[*shell_obs(lo=lo,all_octants=True),*rods_obs(sec),*equip(True),*ring_nodes()]
        docs=reread('proof_'+name+'_'+t)
        assert len(docs)==len(obs)==518
        worst=0.;min_slack=1.e5
        for o,q in zip(obs,docs):
            assert o.name==q['tag'] and o.kind==q['group']
            n=unit(np.array([float(q[x]) for x in ('nx','ny','nz')]))
            h,u=s.support(n)
            ma=(o.v@n).min()-o.radius
            g0=1.e3*(ma-h)
            gz=1.e3*min(ma-f[1:]*h-n[2]*np.maximum(np.sign(n[2])*z[1:],np.sign(n[2])*z[:-1])*np.sign(n[2]))
            err=max(abs(g0-float(q['gap_mm'])),abs(gz-float(q['thermal_lower_mm'])))
            worst=max(worst,err)
            min_slack=min(min_slack,min(g0,gz))
        assert worst<.00001 and min_slack>0
        rows.append(dict(name=name,mode=t,objects=len(docs),min_static_and_scaled_mm=min_slack,
                         max_gap_discrepancy_mm=worst))
    m=table[name]
    old_adj=basebelt-float(m['belt_g'])
    ref_adj=basebelt-float(ref['belt_g'])
    gain=float(m['gain_restrained_g'])-old_adj+ref_adj
    p=support_budget(s)[1]
    support=float(m['support_core_g'])+old_adj
    rr=audit(s,rods_obs(sides0))
    stable.append(dict(name=name,original_belt_g=basebelt,old_belt_cell_gap_mm=minima(rr)['belt']['gap_mm'],
        support_core_fixed_belt_g=support,old_belt_peak_pcr=float(m['original_sizes_peak_over_pcr']),
        gain_fixed_belt_restrained_g=gain,
        nominal_to_full_area_cap_diff_g=11*(max(k['cap_m2']for k in p)-p[0]['cap_m2'])))
 save('verify_normals',rows);save('fixed_belt',stable)
def mass_ceiling():
    rows=[]
    for q in reread('upper_rot'):
        v=float(q['upper_L'])*.001
        r=min(math.sqrt(2)*(v/(4*math.pi))**(1/3),float(q['r_belt_m']))
        h=v/(math.tau*r*r)
        m=2*math.hypot(r,h)*N_GORE*SEAMF
        ma=float(q['after_bare_film_and_5g_upper_g'])
        rows.append(dict(**{k:q[k]for k in list(q)[:4]},V_upper_L=v*1000,min_lap_and_glue_g_at_bound=m,upper_after_5g_bare_film_and_seams_g=ma-m,
        delta_before_support_g=ma-m-REFERENCE['after_cell_g']))
    save('upper_mass',rows)
if __name__=='__main__':check();mass_ceiling()
