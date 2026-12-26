"""AIR-A. Предварительная оценка оболочки, без рецептуры производства и заправки.
Входные данные и допущения см. в README.md. Зависимостей вне Python 3 нет.
"""
import math as m
import csv
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
DIAMETER, FRACTION, X_HE = 0.783, 0.90, 0.95
PRESSURE, TEMPERATURE = 101325, 293.15
R = 8.31446261815324  # J/mol/K
DRHO = PRESSURE * (0.02896546 - 0.004002602) / (R * TEMPERATURE)  # kg/m3 == g/L
FILMS = {"LIGHT": (18, 400), "INDOOR": (17, 4000), "OUTDOOR": (33, 2000),
         "MEDIUM": (34, 200), "HEAVY_low": (56, 200), "HEAVY_high": (70, 200)}

def write_csv(name, data):
    rows = list(data)
    with (HERE / (name + ".csv")).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k,v in row.items()})

@lru_cache(None)
def edge_factor(n):
    # Half-width y(x)=pi*r/n*sin(x/r), x in [0,pi*r].
    # Simpson integration E/L = integral_0^pi sqrt(1+(pi/n*cos t)^2) dt/pi
    intervals=2048
    return sum((1 if j in [0,intervals] else (4 if j%2 else 2)) *
               m.hypot(1, m.pi/n*m.cos(m.pi*j/intervals))
               for j in range(intervals+1))/(3*intervals)

def geometry(d=DIAMETER, fraction=FRACTION, xhe=X_HE):
    area=m.pi*d*d
    full_L=m.pi*d**3/6*1000
    gas_L=full_L*fraction
    return dict(d_m=d, area_m2=area, nominal_L=full_L, fraction=fraction,
                gas_L=gas_L, he_mol_frac=xhe, d_if_sphere_m=d*fraction**(1/3),
                lift_g=gas_L*xhe*DRHO)

def mass(n=12, b=8, mu=20, sigma=18, misc=5, layers=1, d=DIAMETER):
    # b mm effective seam width. layers = extra widths of film, not glue.
    L=m.pi*d/2
    seam_m=n*L*edge_factor(n)
    a=seam_m*b/1000
    film=m.pi*d*d*sigma
    strip=a*layers*sigma
    glue=2*a*mu
    dry=film+strip+glue+misc
    return dict(d_m=d,n=n,lap_mm=b,dry_per_face_gm2=mu,film_gm2=sigma,extra_widths=layers,
                meridian_m=L,edge_m=L*edge_factor(n),edge_extra_pct=(edge_factor(n)-1)*100,
                all_seams_m=seam_m,interface_m2=a,base_g=film,extra_film_g=strip,glue_g=glue,
                misc_g=misc,dry_g=dry,margin_to_50_g=50-dry,net_g=geometry(d)['lift_g']-dry,
                max_mu_at50=(50-film-strip-misc)/(2*a),
                max_sigma_at50=(50-glue-misc)/(m.pi*d*d+a*layers),
                max_b_mm_at50=1000*(50-film-misc)/(seam_m*(sigma*layers+2*mu)))

def packing(n=12, b=8, d=DIAMETER, stagger=False, roll_mm=600, layers=1):
    # Conservative rectangular bounds, or offset alternate lanes by half the row pitch.
    # Side/end reserves on roll 10 mm, axial reserve 10 mm per end of panel.
    # 2 mm at each lateral edge as trimming stock, 5 mm horizontal/vertical separation.
    L=m.pi*d/2*1000
    w=m.pi*d*1000/n
    extra=b*layers*m.hypot(1,m.pi/n)+4
    pitch=max((w+extra+5)/2, w/m.sqrt(2)+extra+5) if stagger else w+extra+5
    across=m.floor((roll_mm-20-w-extra)/pitch)+1
    assert across>=1
    used_width=20+w+extra+(across-1)*pitch
    axial_pitch=L+20+5
    def run(count):
        # staggered rows start with one full panel in each even lane
        return 20 + max(((count-1-j)//across+1+(j%2)*.5*stagger)*axial_pitch-5
                        for j in range(min(count,across)))
    per_two=max(npart for npart in range(1,n+1) if run(npart)<=2000)
    return dict(n=n,lap_mm=b,roll_width_mm=roll_mm,stagger=int(stagger),panel_width_mm=w,
                blank_width_mm=w+extra,lanes=across,lane_pitch_mm=pitch,width_required_mm=used_width,
                length_required_m=run(n)/1000,rolls_2m=m.ceil(n/per_two),fits_10m=int(run(n)<=10000))

def barrier(name, xhe=X_HE):
    sigma,k = FILMS[name]
    dp_mpa=PRESSURE*1e-6*xhe
    area=geometry()['area_m2']
    q=area*k*dp_mpa
    return dict(grade=name,film_gm2=sigma,base_g=area*sigma,he_mol_frac=xhe,
                transmission_ml_m2_d_MPa=k,dpHe_MPa=dp_mpa,
                film_He_ml_d=q,lift_equiv_g_d=q/1000*DRHO)

if __name__=='__main__':
    write_csv('geometry', (geometry(d,f,x) for d in [0.783,0.773,0.765,0.750]
                           for f in [0.90,1.] for x in [0.95,1.]))
    write_csv('barrier',(barrier(name,x) for name in FILMS for x in [0.95,1.]))
    write_csv('seams',(mass(n,b,mu,sigma,5,layers,d) for d in [0.783,0.773,0.765]
                        for n in [8,10,12,14,16] for layers in [1,2] for b in [5,8,9,10,12]
                        for mu in [10,20,25] for sigma in [18,18.9]))
    write_csv('packing',(packing(n,b,stagger=s,roll_mm=w) for n in [8,10,12,14,16]
                          for b in [8,10] for s in [False,True] for w in [600,580]))
    assert 1.92<geometry()['area_m2']<1.93 and 226<geometry()['gas_L']<227
    assert 74<barrier('LIGHT')['film_He_ml_d']<75
    assert 46<mass()['dry_g']<47 and mass(12,9,25,18.9)['dry_g']>50
    print("Delta rho (g/L)",DRHO)
    for d in [0.783,0.773,0.765]:
        print("Body",geometry(d),"dry",mass(d=d)['dry_g'],"net",mass(d=d)['net_g'])
    for n in [8,10,12,14,16]:
        print('N',n,'lap',*[round(mass(n)[k],4) for k in ['all_seams_m','edge_extra_pct','base_g','extra_film_g','glue_g','dry_g','max_mu_at50','max_sigma_at50','max_b_mm_at50']])
        print('N',n,'cases',*[round(mass(n,b,mu,sigma,5,l)['dry_g'],3) for b,mu,sigma,l in [(8,10,18,1),(8,20,18,2),(9,25,18.9,1),(10,20,18,1),(12,20,18,1)]])
        for s in [False,True]:
            print('layout',s,*[round(packing(n,stagger=s)[k],3) for k in ['panel_width_mm','blank_width_mm','lanes','width_required_mm','length_required_m','rolls_2m']])
    write_csv('checks', (
        dict(n=n, dry_g=mass(n)['dry_g'], max_valve_and_patches_at_50_g=mass(n)['margin_to_50_g']+5,
             gram_per_extra_mm=mass(n,9)['dry_g']-mass(n,8)['dry_g'],
             max_total_loss_g_day=loss,max_equiv_He_ml_day=loss/DRHO*1000,
             left_per_m_if_other_loss_zero_ml_d_m=(loss/DRHO*1000-barrier('LIGHT')['film_He_ml_d'])/mass(n)['all_seams_m'])
         for n in [10,12] for loss in [0.2,0.5,1.0]))
    write_csv('nasa', (
        dict(fraction_ultimate=f,coefficient_cc_mm_cm2_sec_cmHg=k,thickness_mm=0.0127,
             permeance_ml_m2_d_MPa=k*750.061683*86400*1e4/0.0127)
        for f,k in [(0,7.13e-11),(.20,20.3e-11)]))
