"""Read-only dimensional check for a fixed branch using the current B1 geometry."""
from geo import *
import json
from hashlib import sha256

def mm(x):return np.round(np.asarray(x,float),4).tolist()

def min_axis_distance(tri):
    # Triangle distance to infinite local Z line, via projection onto XY.
    a=tri[:,:,:2]; b=np.roll(a,-1,axis=1); q=b-a
    f=np.clip(-np.sum(a*q,axis=-1)/np.maximum((q*q).sum(axis=-1),1e-15),0,1)
    d=np.linalg.norm(a+q*f[:,:,None],axis=-1).min(axis=1)
    h=(a[:,:,0]*b[:,:,1]-a[:,:,1]*b[:,:,0])
    d[((h>0).all(axis=1))|((h<0).all(axis=1))]=0.
    return d

def surface_cut(tri,uv):
    # Intersect lines parallel to the branch with the projected B1 triangles.
    a=tri[:,0];x=tri[:,1]-a;y=tri[:,2]-a
    det=x[:,0]*y[:,1]-x[:,1]*y[:,0]
    ix=np.abs(det)>1e-10
    a,x,y,det=a[ix],x[ix],y[ix],det[ix]
    out=np.full((len(uv),2),np.nan)
    for start in range(0,len(uv),32):
        u=uv[start:start+32]
        d=u[:,None,:2]-a[None,:,:2]
        ax=(d[:,:,0]*y[:,1]-d[:,:,1]*y[:,0])/det
        ay=(x[:,0]*d[:,:,1]-x[:,1]*d[:,:,0])/det
        interior=(ax>=-1e-8)&(ay>=-1e-8)&(ax+ay<=1+1e-8)
        ii,jj=np.where(interior)
        pos=a[jj,2]+ax[ii,jj]*x[jj,2]+ay[ii,jj]*y[jj,2]
        out[ii+start,(det[jj]>0).astype(int)]=pos
    return out

def capsule_clearance(P,d,axial,R,travel=0):
    shell=g.reference_shell(travel)
    obj=tr.Trimesh(shell.reshape(-1,3),np.arange(len(shell)*3).reshape(-1,3),process=False)
    xyz=P+d[None,:]*axial[:,None]
    _,dist,_=tr.proximity.closest_point_naive(obj,xyz)
    # True clearance is bounded by nearest sampled centre minus radius and half spacing.
    return min(dist)-R-.5*np.diff(axial).max()

def clip_triangles(tri,at):
    # Half-space clipping to s >= at, fan triangulate resulting polygons.
    above=tri[:,:,2]>=at
    result=list(tri[above.all(axis=1)])
    for t in tri[above.any(axis=1)&(~above.all(axis=1))]:
        poly=[]
        for a,b0 in zip(t,np.roll(t,-1,axis=0)):
            if a[2]>=at:poly.append(a)
            if (a[2]>=at)!=(b0[2]>=at):poly.append(a+(b0-a)*((at-a[2])/(b0[2]-a[2])))
        for j in range(1,len(poly)-1):result.append(np.array([poly[0],poly[j],poly[j+1]]))
    return np.asarray(result)

def evaluate(B,uv=(-73.,-71.),tilt=tuple(-.58*end.span[:2]),length=267.775,r=13.,envelope=15.):
    z=pointset(B,np.array([uv]))[0]
    P=np.r_[uv,z[0]]
    d=np.r_[tilt,np.sqrt(1.-np.dot(tilt,tilt))]
    h=np.cross([0.,1.,0.],d);h/=np.linalg.norm(h)
    v=np.cross(d,h);mat=np.stack((h,v,d),axis=1)
    loc=(B.triangles-P)@mat
    root_R=min(envelope,15.)
    radial=min_axis_distance(loc)
    near=(loc[:,:,2].max(axis=1)>-24)&(radial<root_R+.1)
    after=clip_triangles(loc[(radial<envelope+10)&(loc[:,:,2].max(axis=1)>24)],24.)
    min_side=float(min_axis_distance(after).min()) if len(after)>0 else 1.e9
    assert min_side>envelope
    after_margin=min(min_side-envelope,10.)
    tri=loc[near]
    th=np.arange(144)*np.pi/72
    vxy=np.column_stack((np.cos(th),np.sin(th)))
    xys=np.vstack(([0.,0.],vxy*r*.5,vxy*r,vxy*root_R))
    hits=surface_cut(tri,xys)
    points=np.column_stack((xys,hits[:,0]))@mat.T+P
    assert np.isfinite(hits).all()
    # t >= 48.5 in adapter, below this lie cassette and rear gasket.
    signed=(end.centre-points)@end.normal
    # Full vertical range for sign-conservative analytic bounds on walls and screw tools.
    q0=float(tri[:,:,2].min());q1=float(tri[:,:,2].max())
    line=np.linspace(-16.,length+2.,330)
    order=np.vstack((P+d*line[0],P+d*line[-1]))
    projections=(end.centre-order)@end.normal
    margin=projections.min()-envelope*np.sqrt(1.-(d@end.normal)**2)-sector.transition
    C=np.array((-g.ARM,0.,0.))
    k=np.clip((C-P)@d,line[0],line[-1])
    gas=np.linalg.norm(C-P-d*k)-(.58*g.R+envelope)
    tools=[]
    for x,w in b.CORNERS:
        # Conservative extra clearance of capsule to the four full-length tool lines.
        ab=np.array([x,w])-P[[0,2]]
        j=d[[0,2]];kk=np.clip(ab@j/(j@j),line[0],line[-1])
        tools.append(np.linalg.norm(ab-kk*j)-envelope-4.75)
    for t in (0,10):
        for loc in order:
            vec=g.reference_shell(t)-loc
            aa,bb,cc=np.moveaxis(vec/np.linalg.norm(vec,axis=-1,keepdims=True),1,0)
            dot=lambda a,b:(a*b).sum(axis=1)
            winding=np.arctan2(dot(np.cross(aa,bb),cc),1+dot(aa,bb)+dot(bb,cc)+dot(cc,aa)).sum()/(2*np.pi)
            assert abs(abs(winding)-1)<1e-7,winding
    assert q0>-16. and q1<20. and min(tools)>0 and margin>0 and gas>0,(q0,q1,min(tools),margin,gas)
    assert np.min(g.to_global(order)[:,:2],axis=0).min()>envelope
    return dict(port_mm=mm(P),axis=mm(d),length_tested_mm=length,tip_mm=mm(P+length*d),bore_mm=2*r,envelope_mm=2*envelope,root_envelope_mm=2*root_R,radial_gap_after_s24_mm=mm(after_margin),
                flange_max_v_mm=mm(order[:,1].max()+envelope),shaft_clearance_mm=mm(min(tools)),
                upper_wall_ray_count=len(xys),upper_wall_sminmax_mm=mm([hits.min(axis=0),hits.max(axis=0)]),
                wall_thickness_parallel_mm=mm([(hits[:,1]-hits[:,0]).min(),(hits[:,1]-hits[:,0]).max()]),
                aperture_span_uv_mm=mm(np.ptp(points[-288:-144,:2],axis=0)),
                all_intersected_B_triangles_s_minmax_mm=mm([q0,q1]),all_B_triangles_count=int(near.sum()),
                rim_margin_mm=mm(signed.min()-sector.transition),rim_envelope_margin_mm=mm(margin),
                gas_margin_bound_mm=mm(gas),skin_closed_bound_mm=mm(capsule_clearance(P,d,line,envelope,0)),
                skin_open_bound_mm=mm(capsule_clearance(P,d,line,envelope,10)),
                global_x_y_min_after_envelope_mm=mm(np.min(g.to_global(order)[:,:2],axis=0)-envelope))



if __name__=='__main__':
    from resonator import tune,BASE
    B=meshB()
    qws={str(f):evaluate(B,length=tune(f,**BASE)) for f in (250,300,600)}
    # All stepped options fit inside conservative long neck + body envelope.
    larger=evaluate(B,length=280.,r=9.5,envelope=19.)
    for obj in list(qws.values())+[larger]:
        assert min(obj['skin_closed_bound_mm'],obj['skin_open_bound_mm'])>0
    hashes={str(f):sha256((root/f).read_bytes()).hexdigest() for f in (
        'prototype/layout.py','prototype/geometry.py','prototype/manufacture.py',
        'research/shell.py','output/bench/mechanical/stl/B.stl')}
    result=dict(quarter_wave_Hz=qws,stepped_family_envelope=larger,source_hashes=hashes)
    Path('geometry.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Confirmed shell clearances for',list(qws.keys()),'and stepped envelope.')
