"""Lightweight 1D sanity checks only. No validation of installed fan SPL."""
import math as m, cmath, csv
from pathlib import Path
c=343.;nu=1.50e-5;pr=0.71;g=1.4;h=.007;p=.0082;L=.040;a=.0092
def shape(n,name):
 for i in range(n):
  t=(i+.5)/n
  yp=(32*a/L)*t*(1-t)*(1-2*t) if name=='Q' else 0.
  v=(1+yp*yp)**.5
  yield L/n*v,h/v
def zeta(h,f):
 omega=2*m.pi*f
 u=cmath.sqrt(1j*omega/nu)*h/2
 v=u*m.sqrt(pr)
 rho=1/(1-cmath.tanh(u)/u)
 C=1+(g-1)*cmath.tanh(v)/v
 return (cmath.sqrt(rho/C),omega/c*cmath.sqrt(rho*C))
def tm(f,prof,loss,n=100):
 A=B=C=D=0.;A=D=1.
 for ds,hs in shape(n,prof):
  zr,k=zeta(hs,f) if loss else (1.,2*m.pi*f/c)
  z=zr*p/hs
  x=cmath.cos(k*ds);y=1j*cmath.sin(k*ds)
  A,B,C,D=A*x+B*y/z,A*y*z+B*x,C*x+D*y/z,C*y*z+D*x
 t=2/(A+B+C+D); r=(A+B-C-D)/(A+B+C+D)
 assert abs(A*D-B*C-1)<1e-10
 assert abs(t)**2+abs(r)**2<=1+1e-10
 if not loss: assert abs(abs(t)**2+abs(r)**2-1)<1e-10
 return -20*m.log10(abs(t)),abs(r),-cmath.phase(t)
def ideal(f,phi=h/p):
 return 10*m.log10(1+(1/phi-phi)**2/4*m.sin(2*m.pi*f/c*L)**2)
def main():
 print('center length mm',sum(v for v,_ in shape(1000,'Q'))*1e3,'min approx normal gap mm',min(w for _,w in shape(1000,'Q'))*1e3)
 print('max straight lossless reflection TL',10*m.log10(1+(p/h-h/p)**2/4))
 with Path('sanity.csv').open('w',newline='') as f:
  w=csv.writer(f)
  w.writerow('Hz straight_ideal_dB straight_thermo_dB Q_local1D_ideal_dB Q_local1D_thermo_dB straight_thermo_propagation_only_dB Q_local1D_thermo_propagation_only_dB'.split())
  for hz in (100,120,150,180,200,250,300,350,400,460,500,700,800,1000,1250,1400,1500,1750,2000):
   assert abs(ideal(hz)-tm(hz,'S',False)[0])<1e-10
   vals=[tm(hz,kind,los)[0] for kind in ['S','Q'] for los in (False,True)]
   for kind in ('S','Q'):vals.append(sum(-zeta(hh,hz)[1].imag*dl for dl,hh in shape(100,kind))*20/m.log(10))
   w.writerow([hz,*[round(val,7) for val in vals]])
   if hz in [100,150,300,500,1000,2000]:print(hz,*[round(val,5) for val in vals])
if __name__=='__main__':main()
