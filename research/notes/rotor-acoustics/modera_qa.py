from pathlib import Path
import csv,io,zipfile,numpy as np
from math import pi
from scipy.signal import welch
p0=20e-6
def db(p2):return 10*np.log10(p2/p0**2)
def A(f):
 b,c,d,e=20.598997,107.65265,737.86223,12194.217
 x=f*f
 ra=(e**2*x*x)/((x+b*b)*np.sqrt((x+c*c)*(x+d*d))*(x+e*e))
 return 10**.2*ra**2
def load(f):
 sections=f.read_text().split('\n    58\n')
 assert sections[0].strip().startswith('-1\n   164\n         1Meter (newton)')
 rows=[]
 for s in sections[1:7]:
  bits=s.split('    -1\n')[0].split('\n',11)
  assert bits[7].strip().startswith('17 ') and bits[8].strip().startswith('15 ')
  n=int(bits[6].split()[1])
  fs=1/float(bits[6].split()[4])
  y=np.fromstring(bits[11],sep=' ')
  assert len(y)==n
  rows.append(y)
 return np.array(rows),fs,bits[2]
def fft(y,fs):
 y=y-y.mean(axis=1)[:,None]
 n=y.shape[1]
 p2=np.abs(np.fft.rfft(y)/n)**2
 p2[:,1:-1]*=2.
 hz=np.fft.rfftfreq(n,d=1/fs)
 assert np.allclose((y*y).mean(axis=1),p2.sum(axis=1),rtol=1e-8,atol=1e-14)
 return hz,p2
def calc(y,fs):
 hz,p2=fft(y,fs)
 zw=(hz>=20)&(hz<=20000)
 a=A(hz)*zw
 f2,psd=welch(y,fs=fs,nperseg=32768,noverlap=16384,window='hann',detrend='constant')
 a2=A(f2)*((f2>=20)&(f2<=20000))
 lz=db(p2@zw)
 la=db(p2@a)
 lawelch=db((f2[1]-f2[0])*(psd@a2))
 return lz,la,lawelch,hz,p2*a
def row_of(fn):
 parts=fn.stem.split('_')
 yaw=parts[1][3:-3]
 z=zipfile.ZipFile('forces.zip')
 forcefn=f'forces/yaw+{yaw}_forces.csv'
 v=list(csv.reader(io.StringIO(z.read(forcefn).decode())))
 idx,row=next((i,row) for i,row in enumerate(v,1) if row[:4]==parts[2:])
 return int(yaw),float(parts[2]),float(row[6]),idx,forcefn
if __name__=='__main__':
 with Path('sample/modera_11in.csv').open('w',newline='') as out:
  w=csv.writer(out)
  w.writerow('uff timestamp forces_csv line yaw_deg all_throttle Fz_N mic elev_deg fs_Hz n duration_s est_LZeq_dB_20_20k est_LAeq_dB_20_20k welch_A_check_dB'.split())
  for f in sorted(Path('modera').glob('*uff')):
   yaw,th,Fz,idx,fname=row_of(f)
   y,fs,dt=load(f)
   z,a,aw,hz,ps=calc(y,fs)
   print(yaw,dt,th,round(Fz,4),'Z',np.round(z,1),'A',np.round(a,1),'chk max',round(max(abs(aw-a)),2))
   print('major peaks A',np.round(hz[np.argsort(ps.mean(axis=0))[-6:]],1))
   for i,elev in enumerate([-60,-30,0,30,60,90]):
    w.writerow([f.name,dt,fname,idx,yaw,th,Fz,i+1,elev,round(fs,3),len(y[i]),round(len(y[i])/fs,5),round(z[i],4),round(a[i],4),round(aw[i],4)])
