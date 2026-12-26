"""Passive acoustic branch, air at 20 C. exp(+j omega t). SI inside.
Toy model of matched 1-D port, not an installed SPL/fan/flight prediction.
"""
import math, csv, json
from pathlib import Path
import numpy as np
from scipy.special import jve,jv,iv
from scipy.optimize import brentq,minimize_scalar
pi=np.pi
RHO=1.204
C=343.
VISC=1.85e-5
GAMMA=1.4
PRANDTL=.71
POISSON=.38
S_REF=pi*.127**2/4
S_FAN=pi*.119**2/4
S_EXIT=.1832*.0752
# Manufacturer's PET area yield (m^2/kg), MD nominal tensile modulus (Pa)
PET={23:(30.667,3150e6),36:(19.869,3240e6),50:(14.255,3445e6),
     125:(5.652,4025e6),250:(2.822,3125e6),300:(2.359,3000e6),350:(2.015,3100e6)}
BASE=dict(d=26,film=36,cap=350,edge="clamp",eta=.02,extra=2.,S=S_REF)
def corr(r,S):
    xi=r/np.sqrt(S/pi)
    return .8216-.0644*xi-.694*xi**2 if xi<=.4 else .9326-.6196*xi
def fluid(f,r,film,eta=.02,c=C,visc=True):
    # Stinson's complex-density and thermal-compliance representation, plus
    # a quasi-static compliant tube wall (Korteweg). Enabled individually.
    w=2*pi*np.asarray(f)
    z=r*np.sqrt(-1j*RHO*w/VISC)
    F=lambda x: 2*jve(1,x)/(x*jve(0,x)) if visc else 0.
    dens=RHO/(1-F(z))
    comp=(1+(GAMMA-1)*F(np.sqrt(PRANDTL)*z))/(RHO*c*c)
    if film:
        comp+=2*r/(PET[film][1]*(1+1j*eta)*film*1e-6)
    return w*np.sqrt(dens*comp),np.sqrt(dens/comp)
def plate(f,r,t,edge,eta):
    # Exact average normal displacement/pressure in thin, initially flat,
    # homogeneous, isotropic circular plate under uniform oscillatory pressure.
    # D laplace^2 w - mu omega^2 w=p. Ignore outside air loading and leakage.
    if not t or edge=='rigid':return 0.
    w=2*pi*np.asarray(f)
    mu=1/PET[t][0]
    D=PET[t][1]*(1+1j*eta)*(t*1.e-6)**3/(12*(1-POISSON**2))
    x=(mu*w*w/D)**.25*r
    J0,J1,I0,I1=jv(0,x),jv(1,x),iv(0,x),iv(1,x)
    if edge=="clamp": A,B=-J1,I1 # slope=0 at radius
    elif edge=="pin":A,B=-J0+(1-POISSON)*J1/x,I0-(1-POISSON)*I1/x # moment=0
    else:raise ValueError(edge)
    return ((B*J1-A*I1)*2./(x*(J0*B-I0*A))-1)/(mu*w*w)
def Zin(f,L,d=26,film=36,cap=350,edge='clamp',eta=.02,extra=2.,S=S_REF,c=C,
        delta=None,visc=True):
    """Tube bore d and axial length L in mm. Z is per bore velocity, Pa s/m."""
    r=.0005*d
    w=2*pi*np.asarray(f)
    k,zc=fluid(f,r,film,eta,c,visc)
    x=k*.001*L
    y=1j*w*plate(f,r,cap,edge,eta)
    z=zc*(np.cos(x)+1j*zc*y*np.sin(x))/(zc*y*np.cos(x)+1j*np.sin(x))
    return z+extra+1j*w*RHO*r*(corr(r,S) if delta is None else delta)
def calculate(f,L,**kw):
    z=Zin(f,L,**kw)
    phi=pi*(.0005*kw.get('d',26))**2/kw.get('S',S_REF)
    b=phi*RHO*kw.get('c',C)/2.
    t=z/(z+b)
    ref=-b/(z+b)
    tau=np.abs(t)**2
    reflected=np.abs(ref)**2
    lost=2*b*np.real(z)/(np.abs(z+b)**2)
    assert np.all(lost>=-1e-9) and np.max(abs(lost+tau+reflected-1))<1e-10
    return -10*np.log10(tau),z,tau,reflected,lost
def tune(f,**kw):
    l=1000*kw.get('c',C)/(4*f)
    return brentq(lambda L:np.imag(Zin(f,L,**kw)),.58*l,1.18*l)
def peak(L,f0,**kw):
    def tl(f):return float(calculate(f,L,**kw)[0])
    opt=minimize_scalar(lambda f:-tl(f),bounds=(.86*f0,1.14*f0),method='bounded')
    fp=opt.x
    tp,z,t,r,a=calculate(fp,L,**kw)
    if tp>3 and tl(.80*f0)<3 and tl(1.20*f0)<3:
        f1=brentq(lambda f:tl(f)-3,.80*f0,fp)
        f2=brentq(lambda f:tl(f)-3,fp,1.20*f0)
    else:f1=f2=0.
    return dict(L_mm=L,fpeak_Hz=fp,peak_TL_dB=tp,fLo3_Hz=f1,fHi3_Hz=f2,width3_Hz=f2-f1,
        ReZ_pas_per_m=np.real(z),Tpow=t,Rpow=r,otherpower=a,TL_at_target_dB=tl(f0),
        TL_minus5pc_dB=tl(.95*f0),TL_plus5pc_dB=tl(1.05*f0))
def mass(L,d=26,film=36,cap=350,**unused):
    # Areas in mm², yields in m²/kg, allowance in g.
    circ=pi*d
    lap=2.5
    Y=lambda t:1e-3/PET[t][0]
    rings=math.ceil(L/65)-1
    root=(circ+lap)*12
    brim=(circ+lap)*6
    bands=(circ+lap)*2*rings
    glued=lap*L+root+brim+bands
    ad=.060*1.012/1000 # g/mm²
    m=dict(tube_g=(circ+lap)*L*Y(film),cap_g=pi*d*d/4*Y(cap),root_wrap_g=root*Y(125),
           rim_wrap_g=brim*Y(125),bands_g=bands*Y(125),adhesive_g=glued*ad,
           mount_extra_allowance_g=.20)
    return dict(L_mm=L,d_mm=d,skin_um=film,cap_um=cap,total_g=sum(m.values()),**m)
def hr_cal():
    # Mullally & Kennedy 2025, Fig.3 approximate individual peak readings,
    # recover equivalent net resistive part in a point-shunt model.
    for f0,fl,TL,d,l in [(250,256,8.7,11,25.5),(300,309,11.,12,18.8),(350,358,10.9,11,14)]:
        b=4*pi*(d*.0005)**2/S_REF*RHO*C/2
        R=lambda x:b/(10**(x/20)-1)
        rs=4*.0083*np.sqrt(fl)*(1+l/d)
        yield dict(label_Hz=f0,rough_fpeak_Hz=fl,TL_dB=TL,bore_mm=d,length_mm=l,
                   R_equiv_pa_s_m=R(TL),R_lower_if_TLplus05dB=R(TL+.5),R_upper_if_TLminus05dB=R(TL-.5),
                   R_orifice_only=rs,not_explained_by_orifice=R(TL)-rs)
def save(name,rows):
    rows=list(rows)
    with Path(name+'.csv').open('w',newline='') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0].keys());wr.writeheader()
        for row in rows:
            wr.writerow({k:(round(float(v),7) if isinstance(v,(int,float,np.floating)) else v) for k,v in row.items()})
def test():
    r=.013;t=350
    D=PET[t][1]*(t*1e-6)**3/(12*(1-POISSON**2))
    assert abs(plate(20,r,t,'clamp',0).real/(r**4/(192*D))-1)<.001
    k,zc=fluid(300,r,0)
    goates=np.sqrt(VISC*np.pi*300/RHO)*(1+(GAMMA-1)/np.sqrt(PRANDTL))/(r*C)
    assert abs(-k.imag/goates-1)<.02
    assert abs(Zin(300,1e3*C/1200,film=0,cap=0,visc=False,extra=0.,delta=0))<1e-9
    f=300
    z=Zin(f,tune(f,**BASE),**BASE)
    assert abs(z.imag)<1e-8 and z.real>0
    assert abs(calculate(f,200,film=0,cap=0,visc=False,extra=0.,delta=0)[4])<1e-12
if __name__=='__main__':
    test()
    save('analogue',hr_cal())
    scenarios={'base':{},'no_extra':{'extra':0},'edge_only':{'extra':.575},'extra_5':{'extra':5},
        'extra_10':{'extra':10},'extra_20':{'extra':20},'structural_loss_0':{'eta':0},
        'structural_loss_008':{'eta':.08},'cap_pinned':{'edge':'pin'},'rigid_cap':{'edge':'rigid'},
        'fully_rigid_walls':{'film':0,'edge':'rigid'},'actual_fan_area':{'S':S_FAN},
        'exit_area':{'S':S_EXIT},'junction_04a':{'delta':.4},'junction_10a':{'delta':1},
        'cooler':{'c':337},'warmer':{'c':349}}
    L=tune(300,**BASE)
    save('sensitivity',[dict(label=l,**peak(L,300,**(BASE|k))) for l,k in scenarios.items()])
    save('vessel',[mass(tune(300,**(BASE|k)),**(BASE|k)) for k in ({'film':23},{},{'film':50},{'d':22},{'d':30})])
    rows=[]
    for f in [100,150,200,225,240,250,270,300,400,500,600,750,900,1000]:
        l=tune(f,**BASE)
        p=peak(l,f,**BASE)
        rows.append(dict(f_target_Hz=f,**p,mass_g=mass(l,**BASE)['total_g']))
    save('tuning',rows)
    save('spectra',[dict(f_Hz=f,**{'TL_'+str(i)+'_dB':calculate(f,L,**(BASE|{'extra':i}))[0] for i in [0,2,5,10,20]}) for f in range(100,1001)])
    print('checks passed, 300 Hz',peak(L,300,**BASE))
