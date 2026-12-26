"""Diverging combs shielding the cylindrical volume of each embedded fan."""
from screen import *
def targets(j,axial=60,radius=70):
    targets=[]
    for t in (-axial,axial):
        for rr in (-radius,radius):
            pt=sub(sub(C,mul(r,-rr)),mul(axis,-t))
            targets.append(tuple(dot(sub(pt,A[j]),i) for i in [E[j],N[j]]))
    return targets

def dist(p,a,b):
    v=sub(b,a)
    z=min(1,max(0,dot(sub(p,a),v)/dot(v,v)))
    return hypot(*sub(sub(p,a),mul(v,z)))

def fanplan(j,st,w,d,nn,split,M,ht=74,axial=20,radius=66,nbr=True):
    """Side L along lower u, R toward upper u. Distinct central blades meet at nose."""
    tt=targets(j,axial,radius)
    if nbr:
        for y,t in targets(j,axial,radius):
            target=sub(sub(A[j],mul(E[j],-y)),mul(N[j],-t))
            tgt=(target[0],-target[1]) if j==0 else (-target[0],target[1])
            tt.append(tuple(dot(sub(tgt,A[j]),i) for i in [E[j],N[j]]))
    pos=[st+i*w/nn for i in range(nn+1)]
    ext=[]
    for idx,(i0,i1) in enumerate([(0,split),(split,nn)]):
        positions=pos[i0:i1+1]
        for k,u in enumerate(positions):
            if (idx==0 and k==0) or (idx==1 and k==len(positions)-1): v=u
            elif idx==0:
                b=positions[k-1]
                v=min(u,min(b+d*(ut-b)/xt for ut,xt in tt)-M)
            else:
                b=positions[k+1]
                v=max(u,max(b+d*(ut-b)/xt for ut,xt in tt)+M)
            ext.append(((u,0),(v,d),idx))
    if nbr:
        ext[0]=(ext[0][0],(min(st,ext[1][1][0]-w/nn),d),0)
        ext[-1]=(ext[-1][0],(max(st+w,ext[-2][1][0]+w/nn),d),1)
    throats=[]
    margins=[]
    for (a,b,ix),(c,e,iy) in zip(ext,ext[1:]):
        if ix!=iy: continue
        if e[0]<=b[0]: return None
        throats.append(min(dist(a,c,e),dist(b,c,e),dist(c,a,b),dist(e,a,b)))
        if ix==0: mar=min(a[0]+d*(ut-a[0])/xt for ut,xt in tt)-e[0]
        else: mar=b[0]-max(c[0]+d*(ut-c[0])/xt for ut,xt in tt)
        margins.append(mar)
    lens=[hypot(*sub(a,b)) for a,b,_ in ext]
    flow=sum(throats)
    area=(flow-.02*nn)*ht
    return dict(j=j,st=st,lo=ext[0][1][0],hi=ext[-1][1][0],w=w,d=d,nn=nn,split=split,M=M,ht=ht,pitch=w/nn,dev=sum(lens),min_margin=min(margins),min_throat=min(throats),
                max_turn=degrees(acos(d/max(lens))),th_area=area/100,proj_ratio=area*proj[j]/Adisk,
                Vmax_mps=Q*1e6/area,ext=ext,throats=throats)
def projected_target(j,rx,ry,axial=20,radius=66):
    pts=[]
    for y,t in targets(j,axial,radius):
        target=sub(sub(A[j],mul(E[j],-y)),mul(N[j],-t))
        tgt=(target[0]*rx,target[1]*ry)
        pts.append(tuple(dot(sub(tgt,A[j]),i) for i in [E[j],N[j]]))
    return pts

def check_fan(x,delta_depth,err):
    j=x['j']
    depth=x['d']
    start=delta_depth
    end=depth-delta_depth
    def section(y,z,h): return y+(z-y)*h/depth
    mins=[]
    for rx,ry in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        tt=projected_target(j,rx,ry)
        if max(xt for _,xt in tt)<0:
            mins.append(dict(j=j,rx=rx,ry=ry,erosion_mm=delta_depth,err_mm=err,reason='outside',mask_margin_mm='',tube_margin_mm=''))
            continue
        assert min(xt for _,xt in tt)>depth
        margin=[]
        for (a,b,ix),(c,e,iy) in zip(x['ext'],x['ext'][1:]):
            if ix!=iy: continue
            u0=section(a[0],b[0],start)-err
            u1=section(c[0],e[0],start)+err
            v0=section(a[0],b[0],end)-err
            v1=section(c[0],e[0],end)+err
            near=min(u0+(end-start)*(u-u0)/(t-start) for u,t in tt)
            far=max(u1+(end-start)*(u-u1)/(t-start) for u,t in tt)
            margin.append(max(near-v1,v0-far))
        tube=''
        if rx==ry==-1:
            # diagonal rotor behind an opaque shell r=70 between t=-60 and +60.
            # Every ray to r<=66 and |t|<=20 from radial coordinate R must satisfy
            # R <= 70 + max(0, |t| - 60)*(66+70)/(60-20) at the source.
            rlist=[]; tlist=[]
            for u in [x['st']-3,x['st']+x['w']+3]:
                for k in [0,1]:
                    at=sub(sub(A[j],mul(E[j],-u)),mul(N[j],-k))
                    at=sub(mul(at,-1),C)
                    rlist.append(dot(at,r))
                    tlist.append(abs(dot(at,axis)))
            assert max(rlist)<0
            tube=min(abs(v) for v in rlist)-70-max(0,max(tlist)-60)*(66+70)/40
        mins.append(dict(j=j,rx=rx,ry=ry,erosion_mm=delta_depth,err_mm=err,
                    reason='housing' if tube!='' else 'slats',mask_margin_mm=min(margin),tube_margin_mm=tube))
    return mins

def build_plans():
    return [fanplan(0,20,320,20,26,16,4,ht=73),fanplan(1,100,350,20,20,13,4,ht=73)]

def fanmass(plans,film=9,wood=100,wall=.2,paper=14,bond=1,post_gpm=.4,nguides=2):
    # upper and lower lips of the stationary frame, each has a balsa board laid
    # across the 20 mm depth; one longitudinal 4.8 mm tube at half depth.
    length=4*sum(x["hi"]-x["lo"] for x in plans)/1000
    d=.020
    strips=4*sum(x['dev'] for x in plans)/1000
    strip_area=strips*.078
    fill=4*sum((W[i]-x['w'])*H for i,x in enumerate(plans))/1e6
    # front edge and sealed rear lip. 2mm cover of central seam.
    skin=(strip_area+fill+length*.0108*2+8*.002*.074)*1.02
    cap=2*length*d*(wall/1000)*wood*1000
    rail=2*length*balsa_tube(4.8,wall,wood)
    web=nguides*length*d*paper
    count=4*sum(ceil((x['hi']-x['lo'])/65)+1 for x in plans)
    post=count*.0848*post_gpm
    tabs=count*2*.005
    line=(nguides+2)*strips+length*9+8*.0848*5
    glue=bond*(line*.016*1.145+.40)
    mass=skin*film+cap+rail+web+post+tabs+glue
    return dict(film_gsm=film,wood_kg_m3=wood,wall_mm=wall,paper_gsm=paper,bond_factor=bond,
        post_gpm=post_gpm,guides=nguides,frame_length_m=length,strip_developed_m=strips,
        strip_area_m2=strip_area,all_black_m2=skin,black_g=skin*film,balsa_plates_g=cap,
        balsa_rail_g=rail,paper_webs_g=web,standoffs=count,standoffs_g=post,tabs_g=tabs,bond_m=line,glue_g=glue,
        total_g=mass,increment_g=mass-allA*coat,add_if_housing_transparent_g=4*2*pi*.07*.12*film,
        remaining_light_frame_g=13.2639181+20+(27.6-18)*1.9260759-24.12-mass+allA*coat)

def report():
    plans=build_plans()
    strips=[]
    rows=[]
    for plan in plans:
        j=plan['j']
        assert plan['lo']>0 and W[j]-plan['hi']>plan['d']/tan(chi/2)
        nposts=ceil((plan['hi']-plan['lo'])/65)+1
        for i,((u,_),(v,x),idx) in enumerate(plan['ext']):
            strips.append(dict(face=['HU','EU'][j],no=i+1,bank=idx,start_mm=u,end_mm=v,
                turn_inward_deg=degrees(atan((v-u)/x)),width_mm=hypot(x,v-u),height_with_tabs_mm=78))
        row={k:v for k,v in plan.items() if k not in ['ext','throats']}
        # screening proxy only. Charge one square 0.7mm post blockage per strut.
        row.update(posts=nposts,ratio_if_posts_exposed=plan['proj_ratio']-nposts*.7*plan['ht']*proj[j]/Adisk,
            air_speed_mps=Q*1e6/(plan['th_area']*100-nposts*.7*plan['ht']),
            nearest_housing_mm=geometry()[j]['shell_to_housing_plane_mm']-plan['d'])
        rows.append(row)
    write('fan_slats.csv',strips)
    write('fan_geometry.csv',rows)
    tests=[k for p in plans for d,e in [(0,0),(.4,.8),(.6,.95),(.9,1.2)] for k in check_fan(p,d,e)]
    write('fan_optics.csv',tests)
    write('fan_mass.csv',[fanmass(plans,*v) for v in [(9,100,.2,14,1,.4,2),(9,100,.2,14,1,.4,1),(7.5,80,.2,14,.7,.225,2),(10.5,130,.25,18,1.8,.4,2)]])
    for p in plans:
        print(p['j'],p['proj_ratio'],p['min_margin'])
    print('nominal mass',fanmass(plans)['total_g'])
if __name__=='__main__':report()
