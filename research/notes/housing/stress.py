from barrel import *
from diaphragm import battens
def env(R,t=100,q=4,p=10,quad=True,steady=True,lt=1):
    # elementwise scalar upper bound. Use rectangular overbound for nozzle thrust and lateral vector.
    assert R.shape[-1]==24
    nom=R[...,0]+lt*R[...,13]
    halfwidth=(abs(R[...,1])+.5*abs(R[...,2]))*t*.001+abs(R[...,3])*q
    halfwidth+=p*(np.sum(abs(R[...,14:16]),axis=-1)+(np.sum(abs(R[...,16:]),axis=-1) if quad else abs(R[...,5])))
    return nom+halfwidth
def mag(R,**kw):
    return np.maximum(env(R,**kw),env(-R,**kw))
def summary(m,**kw):
    over=env(-m.reactions,**kw)
    post=over/m.pcrit
    clip=np.argmax(post[:6])
    disp=m.D[-6:-3]
    rot=m.D[-3:]
    u=disp+(m.thrust_t-m.pad_t)*np.vstack([-rot[2],np.zeros(24),rot[0]])
    motion=mag(u,**kw)
    scale=norm(mag(rot[[0,2]],**kw))
    inward=env(m.dr,**kw)
    fog=m.base-inward
    k=np.argmin(fog)
    skin=norm(mag(m.D[:3*m.nn].reshape(m.nn,3,-1),**kw),axis=1)
    return dict(cradle_N=max(over[:6]),cradle_util=post[clip],rod=names[clip],
                spoke_N=max(over[6:12]),spoke_util=max(post[6:12]),
                spoke_tension_N=max(env(m.reactions[6:12],**kw)),angle_deg=degrees(scale),
                center_mm=norm(motion),lateral_mm=norm(motion[[0,2]]),
                tip_axial_mm=motion[1]+m.prop_rad*scale,wall_closure_mm=max(inward),
                gap_mm=fog[k],cyl_tilt_correction_mm=m.prop_rad*(1/cos(scale)-1) if scale<1.3 else None,
                t0=m.checkidx[k][0],phi=m.checkidx[k][1],
                skin_move_mm=max(skin),max_skin_node_t_mm=m.p[np.argmax(skin),1])
def main_model(**kwargs):
    settings=dict(n=72,nz=12,ring_radial=4,ring_axial=2,cap_d=.28,cap_eff=.6,
                  ring_eff=.6,transitions=True,upgrade=2,sh_mass=3.,trans_m=2.0)
    settings.update(kwargs)
    return Model(**settings).build()
if __name__=='__main__':
 for upgrade in [0,1,2,3]:
    m=main_model(n=48,nz=8,upgrade=upgrade)
    print("up",upgrade,"mass",m.ring_mass)
    for load in [dict(t=0,q=0,p=0),dict(t=30,q=1,p=2.5,quad=False),dict(t=100,q=4,p=10,quad=False),dict(t=100,q=4,p=10,quad=True)]:
        print([round(v,3) if not isinstance(v,str) else v for v in summary(m,**load).values()])
    print('legs ratio',np.round(env(-m.reactions)/m.pcrit,3))
