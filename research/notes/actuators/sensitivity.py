"""Extra crosschecks of the rectangular-sector allocation. Run Python with -B."""
from shell_actuator_audit import *
from math import atan
normal_delta=tuple(theta-PHI for theta in THETA)
rows=[]
for h in FRACTIONS:
    D,I=targets(12,h)
    phi_opt=degrees(atan((I/D)**(1/3)))
    cap,cmd=analytic(D,I,.6)
    # Keep commands from ideal collinear jets, but apply actual angle and arm.
    wr=geom(*normal_delta,'intercept')
    net=wr[range(4),(cmd<0).astype(int),:].T@abs(cmd)
    print('eta',h,'goal',np.round(np.array([D,-I,0])*1e3,3),
          'if applied to normal ports',np.round(net*1e3,3))
    for phi in [PHI-10,PHI,PHI+10,phi_opt,45.]:
        # hypothetical pair of exactly antiparallel force directions
        # whose common line passes through the fan centre.
        B0,_=analytic(D,I,.6,phi)
        check=solve(D,I,.6,phi-PHI,phi-PHI,'module')
        assert abs(B0-check[0])<1e-9
        rows.append(dict(T_s=12,entrained=h,beta=.6,phi_deg=phi,
                        optimum_phi_deg=phi_opt,peak_mn=1e3*B0))
    for h1 in [0,.25,.5,.75,1.]:
        print('fraction towards normal',h1,'flank/face',
              *[round(normal(h,.6,h1,forward=j)[0]*1e3,1) for j in (0,1)])
    print('yaw relative to nominal, T=12 s, beta=.6')
    for mz in [-30,-15,0,15,30]:
        u1=solve(D,I,.6,mz=mz/1000)
        u2=solve(D,I,.6,*normal_delta,'intercept',mz=mz/1000)
        print('command [mNm] and thrust [mN]',mz,round(1000*u1[0],2),round(1000*u2[0],2))
save('collinear_cant.csv',rows)
# A rotated through-axis can clip the H end of the face slot.
for deg in [37.146472,43.061669,45.,46.720531,PHI,65.388858]:
    n=np.array([sin(radians(deg)),cos(radians(deg))])
    tangent=np.array([-n[1],n[0]])
    print('azimuth',deg)
    for name,p in [('face',H),('flank',E)]:
        along=np.dot(U-p,n)
        k=np.dot(M-p,n)/along
        hit=p+k*(U-p)
        reach=abs(np.dot(hit-M,tangent))
        print(name,'k,reach (m),margin to edge (m),width (m),free ratios 64.8/84.8 mm',
              np.round([k,reach,min(k,1-k)*along,along,
                        along*.65*.0648/(pi*.0635**2),along*.65*.0848/(pi*.0635**2)],4))
