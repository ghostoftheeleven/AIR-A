"""AIR-A. Independent light louvers, planar masks, pre-tension estimates.
Python 3.10+ standard library only. Does not load or write the project.
Dimensions in mm, N, Pa, g unless table header states otherwise.
"""
from math import atan2,atan,acos,cos,sin,tan,hypot,pi,degrees,radians,sqrt,ceil
import csv
from pathlib import Path

BASEDIR=Path(__file__).resolve().parent
def write(filename, rows):
    with (BASEDIR/filename).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            w.writerow({key:round(v,7) if isinstance(v,float) else v for key,v in row.items()})

def dot(a,b): return sum(i*j for i,j in zip(a,b))
def mul(a,b): return tuple(i*b for i in a)
def sub(a,b): return tuple(i-j for i,j in zip(a,b))
def unit(a): return mul(a,1/hypot(*a))
# Geometry from research/shell.py on 2026-12-26. Frozen constants avoid external writes.
C=(.710*675,.490*675)
r=unit(C)
axis=(-r[1],r[0])
H=84.8
z=lambda k:(.81-1.35*.048-(.81/.565-1.35)*k)*675
A=[(.422*675,z(.422)),(.632*675,0)]
U=(675,z(1))
W=[hypot(*sub(U,x)) for x in A]
E=[unit(sub(U,x)) for x in A]
N=[(-e[1]*s,e[0]*s) for e,s in zip(E,(-1,1))]
chi=acos(dot(*E))
proj=[abs(dot(e,r)) for e in E]
Adisk=pi*63.5**2
D=24.0
Dc=D+2
p=8.75
a=11.75
n=8
pitchrows=40
f=.28
s=2*hypot(D/2,a)
ct=D/s
angle=degrees(acos(ct))
err=.35
N0=2.0
rho=1.2
F=0.030
Q=sqrt(F*(Adisk/1e6)/(2*rho))
wide=(330,450)
equal=(330,300)
coat=10
rho_wood=100
Ewood=(.0235*rho_wood-.4666)*1e9
allA=4*sum(W)*H/1e6
def geometry():
    rows=[]
    for case,widths in [('wide',wide),('equal',equal)]:
        for j,lb in enumerate(['HU','EU']):
            w=widths[j]
            start=10 if case=="wide" or j==0 else 105
            uid=W[j]-start-w
            c=dot(sub(C,A[j]),N[j])-70*abs(dot(N[j],r))-60*abs(dot(N[j],axis))
            u_required=Dc/tan(chi/2)
            x0=dot(sub(C,A[j]),r)/proj[j]
            gas=hypot(*sub(sub(A[j],mul(E[j],-(start-6.5))),mul(N[j],-Dc)))-391.5
            rows.append(dict(case=case,edge=lb,width_mm=W[j],active_mm=w,open_from_mm=start,
                to_U_mm=uid,trim_to_U_min_mm=u_required,trim_to_U_with_post_mm=uid-6.5,
                midaxis_location_mm=x0,cos_projection=proj[j],angle_deg=degrees(acos(proj[j])),
                shell_to_housing_plane_mm=c,cassette_to_housing_plane_mm=c-Dc,
                cassette_to_gas_mm=gas,closed_height_fits=False))
            assert uid-6.5>u_required and (start<x0<start+w) and c>Dc and gas>0
    return rows

def balsa_tube(d,t=.2,rho=100):
    # mm² × kg/m³ → g/m
    return pi*(d-t)*t*rho/1000

def mass(case,widths,kind='V',film=9,wood=100,t=.2,paper=14,glue=1.0):
    # one sheet for all infill. book seams and mating edges separately.
    L=4*sum(widths)/1000
    nports=8
    nweb=sum(4*(w//30-1) for w in widths)
    cap=4*sum((u-v)*H for u,v in zip(W,widths))/1e6
    # n+1 spread strips incl. dead top & bottom, 3mm turns each end
    developed=(n+1)*s if kind=='V' else 3*(H-2*pitchrows*f)
    face=(L+2*.003*nports)*developed/1000
    seals=(2*L*(H-n*p)/1000 if kind=='V' else 0.0)
    web_area=nweb*H*Dc/1e6
    # 2% allowances for fitted overlays on end gaps and fixed rails
    black_area=(face+cap+seals)*1.02
    ends=2*nports
    # Two 5.5mm upper rails, one 7 mm lower, two vertical 6 mm pillars per end.
    rails=(L+2*.0065*nports)*(balsa_tube(7,t,wood)+2*balsa_tube(5.5,t,wood))
    posts=ends*2*H/1000*balsa_tube(6,t,wood)
    end_plates=ends*H*Dc*t*wood/1e6
    # two longitudinal ribs on side edges of each cross-web, 10mm termination each
    stays=nweb*2*(H+20)*.011/1000
    # Equivalent bond length through blade/web and end flanges, tube closures,
    # two thread seams per web, front/back top and bottom skirts, perimeter
    # of blank end covers and auxiliary joints charged separately.
    seams=(nweb+ends)*developed/1000
    seams+=3*(L+2*.0065*nports)+2*ends*H/1000
    seams+=nweb*2*H/1000+(4 if kind=='V' else 6)*L
    seams+=2*(4*sum(W)/1000-L)+4*nports*H/1000
    glued=glue*(seams*.016*1.145+.45) # mm² × m → ml
    # holding tabs: 3 per station, 0.005g per tab; end plates at 2 sides included
    tabs=3*sum(4*(ceil(w/120)+1) for w in widths)*.005
    total=film*black_area+paper*web_area+rails+posts+end_plates+stays+glued+tabs
    return dict(case=case,profile=kind,film_gsm=film,wood_kg_m3=wood,wall_mm=t,
                paper_gsm=paper,bond_factor=glue,active_m=L,webs=nweb,blades_m2=face,
                end_fills_m2=cap,edge_seals_m2=seals,black_m2=black_area,
                black_g=film*black_area,webs_g=paper*web_area,rails_g=rails,
                posts_g=posts,wood_cheeks_g=end_plates,stays_g=stays,
                adhesive_length_m=seams,adhesive_g=glued,tabs_g=tabs,
                gross_g=total,already_skin10_g=allA*coat,net_g=total-allA*coat,
                remaining_heavy_outer_frame_g=13.2639181+20-23.72-total+allA*coat,
                remaining_light_outer_frame_g=13.2639181+20+(27.6-18)*1.9260759-24.12-total+allA*coat)

def vertical_los_v(az,el,dev=0):
    slope=tan(radians(el))/cos(radians(az))
    q=slope*D
    # maximum surviving vertical interval of launch positions in one undivided cell
    limits=[0,a-q/2,-q]
    return max(0.,p+2*dev-(max(limits)-min(limits)))

def window_intervals(center,period,gap):
    return [(center+period*i-gap/2,center+period*i+gap/2) for i in range(-30,31)]

def mask_visible(az,el,zshift=0,xshift=0,kind='triple'):
    slope=tan(radians(el))/cos(radians(az))
    # vertical rays over periodic cells. Exact interval clipping, finite height omitted.
    gap=pitchrows*f
    h0=(-gap/2,gap/2)
    stack=[h0]
    planes=([(D,pitchrows/2,pitchrows,gap)] if kind=='double'
            else [(D/2+xshift,pitchrows/4+zshift,pitchrows/2,gap/2),
                  (D,0,pitchrows,gap)])
    for x,c,period,g in planes:
        centre=(c-x*slope)%period
        candidates=window_intervals(centre,period,g)
        stack=[(max(v,y),min(w,z)) for v,w in stack for y,z in candidates if min(w,z)>max(v,y)]
    return sum(w-v for v,w in stack)

def tension(ps,mm,pre,slack=0):
    L=mm/1000
    et=4.5e-6*5e9
    const=ps*L**2/(8*pre) if pre>0 else 0
    lo,hi=0.0,L
    for _ in range(100):
        j=(lo+hi)/2
        T=max(0.,pre+et*((8/3)*(j/L)**2-slack/L))
        if 8*j*T/L**2<ps: lo=j
        else: hi=j
    return const*1000,j*1000,T

def sag():
    rows=[]
    for length in [30,45,60,330,450]:
        for ps in [1,2.5,5,10]:
            for n0 in ([N0,1,.5] if length==30 else [N0]):
                fl,el,nn=tension(ps,length,n0)
                loose=tension(ps,length,0,.05/1000)[1]
                rows.append(dict(span_mm=length,load_Pa=ps,T0_N_m=n0,
                    constant_N_bow_mm=fl if fl<.15*length else None,
                    V_conservative_margin_mm=a-p-2*(err+fl/ct) if fl<.15*length else None,
                    elastic_fixed_mm=el,elastic_N_m=nn,elastic_slack_50um_mm=loose,
                    axial_force_constant_N=n0*(n+1)*s/1000,
                    axial_force_elastic_N=nn*(n+1)*s/1000))
    return rows

def beam():
    rows=[]
    for OD in [5.5,6,7]:
        for span in [84.8,120,330,450]:
            L=span/1000
            EI=Ewood*pi/64*(OD**4-(OD-.4)**4)*1e-12
            buck=pi**2*EI/L**2
            # normal load transferred to one member, half of uniform screen Δp,
            # independent of the hypothetical test pressure acting on a single slat
            q=10*H/2000
            wc=5*q*L**4/(384*EI)*1000
            rows.append(dict(tube_OD_mm=OD,wall_mm=.2,span_mm=span,
                       EI_Nm2=EI,Euler_pinned_N=buck,
                       distributed_N_m=q,simple_uniform_deflection_mm=wc))
    return rows

def area(widths,prof,idx):
    # nominal bonded web and fillet allowance 0.4 mm per rib
    w=widths[idx]
    width=(w-(w//30-1)*.4)
    h_throat=n*(p*ct-.01) if prof=='V' else 2*pitchrows*f
    throat=width*h_throat
    return throat,throat*proj[idx]

def flow():
    areas,rows=[],[]
    for tag,ww in [('wide',wide),('equal',equal)]:
        for kind in ['V','3']:
            for idx,name in enumerate(['HU','EU']):
                th,pr=area(ww,kind,idx)
                areas.append(dict(case=tag,profile=kind,edge=name,throat_cm2=th/100,projected_cm2=pr/100,
                    fraction_of_full_slot=th/(W[idx]*H),ratio_disk_normal=th/Adisk,ratio_disk_axial=pr/Adisk,
                    velocity_throat_mps=Q*1e6/th,velocity_axial_mps=Q*1e6/pr))
            for k in [.5,1.,2.,4.,8.]:
                for qq in [.005,.010,Q,.015,.020]:
                    for jp,jname in [(0,'physical'),(1,'axial')]:
                        vf,vs=(qq*1e6/area(ww,kind,i)[jp] for i in [0,1])
                        qpair=.5*rho*(vf**2+vs**2)
                        rows.append(dict(case=tag,profile=kind,reference=jname,Q_lps=qq*1000,
                            coefficient_each=k,qsum_Pa=qpair,pressure_pair_Pa=k*qpair,
                            disk_pressure_for_30mN_Pa=F*1e6/Adisk,
                            k_matching_30mN_scale=F*1e6/Adisk/qpair))
    return areas,rows

def main():
    G=geometry()
    write('geometry.csv',G)
    mass_rows=[mass(c,ww,kind,*v) for c,ww in [('wide',wide),('equal',equal)] for kind in ['V','3']
               for v in [(9,100,.2,14,1),(7.5,80,.2,14,.7),(10.5,130,.25,18,1.8),(14,100,.2,14,1),(35,100,.2,14,1)]]
    write('mass.csv',mass_rows)
    write('sag.csv',sag())
    write('supports.csv',beam())
    flow_area,flow_sens=flow()
    write('area.csv',flow_area)
    write('pressure.csv',flow_sens)
    opt=[]
    for az in [0,26.3,39.4,45,60,75]:
        for el in sorted([*range(-80,81,1),degrees(atan(pitchrows/(2*D)*cos(radians(az))))]):
            win=vertical_los_v(az,el)
            two=mask_visible(az,el,kind='double')
            three=mask_visible(az,el)
            tol=vertical_los_v(az,el,.35+.5625/ct)
            assert win==0 and tol==0 and three<1e-9
            opt.append(dict(azimuth_deg=az,elevation_deg=el,V_direct=win/p,V_direct_bound_10Pa=tol/p,
                    two_direct=two/pitchrows,three_direct=three/pitchrows,
                    three_moved_mm1_direct=mask_visible(az,el,0,1)/pitchrows))
    write('optics.csv',opt)
    print(f'area={allA:.6f} m², angle={angle:.4f}°, ribbon={s:.4f} mm, corner={Dc/tan(chi/2):.4f} mm, throat={p*ct-.01:.4f}mm, flow={Q*1000:.5f} l/s')
    print('as-built midpoint moved 1mm, minimum angle with direct leakage (periodic, unbounded height)')
    for az in [0,26.3,39.4,45,60,75]:
        print(az,min([o["elevation_deg"] for o in opt if o["elevation_deg"]>=0 and o["azimuth_deg"]==az and o["three_moved_mm1_direct"]>1e-6],default='none'))
    for row in mass_rows:
        if row['film_gsm']==9: print(row['case'],row['profile'],round(row['gross_g'],2),round(row['net_g'],2))
if __name__=='__main__':
    main()
