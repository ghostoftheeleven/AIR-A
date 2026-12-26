"""One additional diameter change for low frequency tuning, same SI convention."""
from resonator import *
from scipy.special import jn_zeros,j1,j0
from functools import lru_cache

@lru_cache(maxsize=8)
def step_inner(ratio,n=128):
    """Added length in units of small radius. Rayleigh uniform-piston
    approximation projecting on evanescent modes of the larger tube."""
    roots=jn_zeros(1,n)
    proj=2*j1(roots*ratio)/(roots*ratio*j0(roots))
    return ratio*np.sum(proj**2/roots)
def impedance(f,dneck,Lneck,dcav,Lcav,skin=36,cap=350,eta=.02,extra=2.,outer=None,S=S_REF,edge='clamp'):
    r=.0005*dneck; R=.0005*dcav; w=2*pi*f; ratio=r/R
    assert 0<ratio<1
    k,z=fluid(f,r,skin,eta)
    kc,zc=fluid(f,R,skin,eta)
    x=k*.001*Lneck; xc=kc*.001*Lcav
    end=1j*w*plate(f,R,cap,edge,eta)
    cavity=zc*(np.cos(xc)+1j*zc*end*np.sin(xc))/(zc*end*np.cos(xc)+1j*np.sin(xc))
    # The annular shoulder is assumed rigid. Check cap compliance separately.
    load=cavity*ratio**2+1j*w*RHO*r*step_inner(ratio)
    n=z*(load*np.cos(x)+1j*z*np.sin(x))/(z*np.cos(x)+1j*load*np.sin(x))
    return n+extra+1j*w*RHO*r*(corr(r,S) if outer is None else outer)
def TL(f,**kw):
    z=impedance(f,**kw)
    phi=pi*(kw['dneck']*.0005)**2/kw.get('S',S_REF)
    assert np.real(z)>0
    return 20*np.log10(abs(1+RHO*C*phi/(2*z)))
def evaluate(f,dn,D,l,**kw):
    params=dict(dneck=dn,dcav=D,Lcav=l,**kw)
    L=brentq(lambda x:np.imag(impedance(f,Lneck=x,**params)),5.,.22*C*1e3/f)
    params['Lneck']=L
    def tl(freq):return TL(freq,**params)
    p=minimize_scalar(lambda ff:-tl(ff),bounds=(.87*f,1.13*f),method='bounded')
    if -p.fun>=3:
        lo=brentq(lambda ff:tl(ff)-3,.7*f,p.x)
        hi=brentq(lambda ff:tl(ff)-3,p.x,1.3*f)
    else:lo=hi=0.
    # chamber + skin/neck including same root, hoops & cap as straight bore design.
    m=mass(l,d=D)
    n=mass(L,d=dn)
    # Remove larger-bore root wrap + glue, additional neck end cuff @ adapter.
    bond_per_area=.060*1.012/1000
    root_overcount=m['root_wrap_g']+(pi*D+2.5)*12*bond_per_area
    shoulder=pi/4*(D*D-dn*dn)*1e-3/PET[350][0]
    weight=m['total_g']+n['total_g']-root_overcount-n['cap_g']-n['mount_extra_allowance_g']+shoulder
    return dict(freq_Hz=f,dneck_mm=dn,Lneck_mm=L,dcav_mm=D,Lcav_mm=l,total_length_mm=l+L,
                volume_mL=l*pi*D**2/4000,TL_max_dB=-p.fun,TL3_width_Hz=hi-lo,
                TL_extra5_dB=TL(f,**(params|dict(extra=5))),TL_extra10_dB=TL(f,**(params|dict(extra=10))),
                TL_cap_pinned_at_target=TL(f,**(params|dict(edge='pin'))),
                mass_g=weight,reactance_zero_f_pinned=brentq(lambda ff:np.imag(impedance(ff,**(params|dict(edge='pin')))),.6*f,1.05*f))
def check():
    assert abs(step_inner(.04,256)-.8488)<.07
    # Goates et al., tables 1 and 3 (cylindrical resonator A, rigid).
    kw=dict(dneck=40.25,Lneck=187,dcav=95.2,Lcav=147.6,skin=0,cap=0,eta=0,
            extra=0.,outer=.85,S=pi*.0508**2)
    first=brentq(lambda f:np.imag(impedance(f,**kw)),102,155)
    second=brentq(lambda f:np.imag(impedance(f,**kw)),700,850)
    assert abs(first/124-1)<.025 and abs(second/799-1)<.05
    print('Reference A, measured 124/799; computed',first,second)
if __name__=='__main__':
    check()
    rows=[]
    for f,d,D,l in [(100,9,32,160),(125,11,32,160),(150,14,34,155),(180,16,34,150),(200,18,34,150),(225,18,34,135),(250,19,34,120),(300,14,34,115)]:
        rows.append(evaluate(f,d,D,l))
    save('stepped',rows)
