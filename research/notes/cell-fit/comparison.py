"""Additional geometry regressions and roll budget. Not a manufacturing template."""
from certify import *
def plane_test():
 rows=[]
 front=list(csv.DictReader(open(OUT/'proof_A_normal.csv')))
 for i,(role,*abc) in enumerate(shell.triangles()):
    tri=np.array(abc)*SCALE
    a,b,c=tri
    n=unit(np.cross(b-a,c-a))
    support=SHAPES['A'].support(n)[0]
    tag=f'{i}_{role}'
    rows.append(dict(idx=i,tag=tag,role=role,signed_plane_center_mm=n@a*1000,
       plane_gap_a_mm=(n@a-support)*1000,triangle_center_mm=1000*shell.point_triangle_distance((0,0,0),*tri),
       triangle_gap_a_mm=float(front[i]['gap_mm'])))
    assert tag==front[i]['tag']
 save('planes',rows)
 for x in rows[215:217]: print(x)
 print('negative signed, plane incompatible',sum(x['signed_plane_center_mm']<0 for x in rows),sum(x['plane_gap_a_mm']<0 for x in rows))
 out=[]
 for role in sorted(set(q['role'] for q in rows)):
    group=[q for q in rows if q['role']==role]
    out.append(dict(role=role,count=len(group),**{k:min(q[k] for q in group) for k in list(rows[0])[3:]}))
 save('by_role',out)
def packaging():
 arr=[]
 for name,s in SHAPES.items():
    p=properties(s)
    seam=p['total_seam_m']
    extra_seam=.008*seam
    lane=p['gore_max_mm']+8*math.hypot(1,math.pi/12)+4
    arr.append(dict(name=name,lane_estimate_mm=lane,width_two_lanes_mm=2*lane+5+20,
      length_6rows_mm=(p['meridian_m']+.020)*6*1000+5*5+20,
      area_film_coated_once=extra_seam,dry_added_1mm_seam_g=seam*(18+2*20)*.001,
      limit_film_50_gsm=(50-5-40*extra_seam)/(p['area_m2']+extra_seam),film_19gsm_g=p['cell_g']+p['area_m2']+extra_seam,
      upper_bound_recoverable_at_finest_1_L=FILL*LIFT,
      lost_gain_1pp_fill_g=.01*volume_l(s)*LIFT,
      surplus_relative_area_at_90_pct=100*(1/VLOSS**2-1),surplus_film_area_m2=p['area_m2']*(1-VLOSS**2)))
 save('roll',arr)
def families():
 reference=[*shell_obs(all_octants=True),*rods_obs(),*ring_nodes(),*equip(True)]
 shapes={'elli':Nested((.3928,.3910,.4138),2.,2.,2),
       'superZ':Nested((.3913,.3913,.4130),2.,2.11,2),
       'nested':Nested((.3929,.3925,.4089),1.6535,2.6200,2),
       'high':Shoulder(.39125,.411,.105,16)}
 rows=[]
 for name,s in shapes.items():
    c=audit(s,reference)
    print(name,volume_l(s),[(k,round(x['gap_mm'],4))for k,x in minima(c).items()],flush=True)
    save('geo_'+name,c)
    rows.append(dict(model=name,V_L=volume_l(s),**{k+'_mm':x['gap_mm'] for k,x in minima(c).items()}))
 save('families',rows)
if __name__=='__main__':
 plane_test();packaging();families()
