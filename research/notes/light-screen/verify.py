"""Independent checks with explicit units and nonideal stationary guide loads."""
from fan import *
from itertools import product

def pressure_mechanical():
    Ecarbon=140e9
    EIpost=Ecarbon*pi/64*(.7**4-.3**4)*1e-12
    Irail=pi/64*(4.8**4-4.4**4)*1e-12
    EIrail=Ewood*Irail
    Pcr=pi**2*EIpost/.0848**2
    print("Pcr single, EI rail",Pcr,EIrail)
    rows=[]
    posts=[]
    for plan in build_plans():
        # Local force on each bay from individual blades using their centroid.
        coords=([10,66,127.5,185.5,236.5,296,354],[79.5,144.5,201,266,329.5,394.5,451])[plan['j']]
        pitch=max(v-u for u,v in zip(coords,coords[1:]))
        for xx in coords:
            sep=min(dist((xx,10),a,b) for a,b,_ in plan['ext'])
            assert sep>2.40 and pitch<=65
            posts.append(dict(face=['HU','EU'][plan['j']],u_mm=xx,depth_mm=10,clearance_mm=sep-.35))
        print('spacing',pitch,'post centers',coords)
        ma=[0.]*6
        for a,b,_ in plan['ext']:
            sect=(a[0]+b[0])/2
            ma[min(5,max(0,sum(1 for xx in coords if sect>=xx)-1))]+=hypot(*sub(a,b))/1000
        print('worst dev per bay',max(ma),'minimum strut clearance',
              min(dist((xp,10),a,b) for xp in coords for a,b,_ in plan['ext']))
        for guides,dp in product([0,1,2],(1,2.5,5,10)):
            L=74/(guides+1)
            w,elastic,Ts=tension(dp,L,2.0)
            slack50=tension(dp,L,0,.05/1000)[1]
            # screening force scale; all thrust on a single member is illustrative.
            Fpeak=max(ma)*2
            Fel=max(ma)*Ts
            v=pitch/1000
            defl=Fpeak*v**3/(48*EIrail)*1000
            deflEl=Fel*v**3/(48*EIrail)*1000
            rows.append(dict(face=['HU','EU'][plan['j']],guides=guides,dp_Pa=dp,span_mm=L,
                        constant_T_sag_mm=w,elastic_sag_mm=elastic,elastic_T_N_m=Ts,zero_T_slack50um_sag_mm=slack50,
                        per_edge_constant_N=plan['dev']*.002,per_edge_elastic_N=plan['dev']*Ts/1000,
                        worst_bay_centroid_N=Fpeak,worst_bay_elastic_center_N=Fel,center_beam_constant_mm=defl,
                        center_beam_elastic_mm=deflEl,Euler_pinned_post_N=Pcr,
                        f_string_constant_Hz=1/(2*L/1000)*sqrt(2/.009)))
    write('fan_sag.csv',rows)
    write('fan_posts.csv',posts)

def room():
    plans=build_plans()
    rows=[]
    for p0 in plans:
        for az in range(-80,81):
            open_width=0.
            q=p0['d']*tan(radians(az))
            for (a,b,ix),(c,e,iy) in zip(p0['ext'],p0['ext'][1:]):
                if ix!=iy: continue
                open_width+=max(0,min(c[0],e[0]-q)-max(a[0],b[0]-q))
            for el in (0,15,30,45,60):
                ht=max(0,1-3*abs(p0['d']*tan(radians(el))/cos(radians(az)))/74)
                rows.append(dict(face=['HU','EU'][p0['j']],azimuth_deg=az,elevation_deg=el,
                    open_fraction_behind_screen=open_width/p0['w']*ht))
    write('fan_angles.csv',rows)
    for ff in ['HU','EU']:
        print(ff,[(r['azimuth_deg'],round(r["open_fraction_behind_screen"],3)) for r in rows if r['face']==ff and r['azimuth_deg']%15==0 and r['elevation_deg']==0])
    qair=[]
    for p0 in plans:
        th=p0['th_area']*100-7*.7*73
        qair.append(.5*rho*(Q*1e6/th)**2)
    print('paired q',qair,sum(qair),sum(k/l**2 for k,l in zip(qair,proj)))

def independently_sweep():
    # Numerical sweep complements the analytical endpoint-extremum proof.
    checked=0
    for x in build_plans():
        j=x['j']
        assert all(a['tube_margin_mm']>0 if a['reason']=='housing' else a['reason']=='outside' or a['mask_margin_mm']>0 for a in check_fan(x,.6,.95))
        for rx,ry in ((1,1),(1,-1),(-1,1)):
            for yy in [-66,-44,-22,0,22,44,66]:
                for xx in [-20,-10,0,10,20]:
                    projg=[(u+yy*v+xx*w)*s for u,v,w,s in zip(C,r,axis,(rx,ry))]
                    source=dot(sub(projg,A[j]),E[j])
                    depth=dot(sub(projg,A[j]),N[j])
                    if depth<0: continue
                    for (a,b,m),(c,e,n) in zip(x['ext'],x['ext'][1:]):
                        if m!=n:continue
                        # Inverse perspective used here, forward in fan.check_fan
                        left=(b[0]*depth-source*x['d'])/(depth-x['d'])
                        right=(e[0]*depth-source*x['d'])/(depth-x['d'])
                        assert max(left,a[0])>min(right,c[0])
                        checked+=1
    print('inverse projection tests',checked)

if __name__=='__main__':
    pressure_mechanical()
    room()
    independently_sweep()
