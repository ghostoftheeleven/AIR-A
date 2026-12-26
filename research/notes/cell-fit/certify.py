from verify import *
def ring_nodes():
    for key,p in nd.items():
        yield Obstacle(key,'node',np.array([p]),.003,role='joint')
def do(name,s):
    sides,stuff,p=support_budget(s)
    W=p['reaction_N']
    R=[*rods_obs(sides),*equip(True),*ring_nodes()]
    rigid=audit(s,R)
    f,z,states=change_length(s,W,0. if name=='S' else .009,slices=48)
    assert max(abs(r['z_mm']*.001-o['centre_shift_m']) for r,o in zip(states,stuff))<1e-6
    out=[]
    for lower,role in [(0.,'normal'),(-.010,'extra_inward')]:
        obs=[*shell_obs(lo=lower,all_octants=True)]
        # All eight octants & 240 triangles, plus 60 ball joints, 204 rods and 14 hardware masks.
        rows=dynamic(audit(s,obs)+rigid,f,z)
        save('proof_'+name+'_'+role,rows)
        k=brief(name,rows,role)
        k['joint_mm']=min(x['gap_mm']for x in rows if x['group']=='node')
        k['joint_dynamic_mm']=min(x['thermal_lower_mm']for x in rows if x['group']=='node')
        k['front_glass_mm']=min(x['gap_mm']for x in rows if x['role']=='glass')
        k['nearest_item_duality_error_mm']=max(v['upper_mm']-v['gap_mm']for v in minima(rows).values())
        k['clearance_including_2mm_alignment_0_3mm_web_deflection_mm']=min(k[j] for j in ('dynamic_shell_mm','dynamic_belt_mm','dynamic_mount_mm','dynamic_engine_mm','dynamic_eye_mm','joint_dynamic_mm'))-p['max_deflect_mm']-2-.3
        out.append(k)
        print(name,role,[round(k[t],2)for t in ('shell_mm','belt_mm','mount_mm','engine_mm','eye_mm','joint_mm','dynamic_shell_mm','dynamic_belt_mm','clearance_including_2mm_alignment_0_3mm_web_deflection_mm')],flush=True)
    return out
if __name__=='__main__':
 o=[]
 for name,s in SHAPES.items():
    o.extend(do(name,s))
 save('clearances',o)
