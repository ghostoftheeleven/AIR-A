"""Digitize the five points per line in Fig. 6 through the vector axes."""
from pathlib import Path
import csv,re,xml.etree.ElementTree as ET,numpy as np
z=[a for a in ET.parse('waseda6.svg').iter() if a.tag.endswith('path') and a.get('stroke')]
def path(el):
 m=np.array(list(map(float,el.get('transform')[7:-1].split(','))))
 a,b,c,d,e,f=m
 return np.array([[a*float(x)+c*float(y)+e,b*float(x)+d*float(y)+f] for x,y in re.findall(r'(?:M|L) ([-+0-9.e]+) ([-+0-9.e]+)',el.get('d'))])
grid=path(z[0])
origin=grid[0]
ds=np.linalg.norm(grid-origin,axis=1)
# First 8 radial line segments reach the outer 90 dB ring. The five internal rings are labelled 40...80 dB in the figure.
step=np.median(ds[1:16:2])/6
assert np.max(abs(ds[16:]/step-np.round(ds[16:]/step)))<0.001
assert set(np.round(ds[16:]/step))=={1,2,3,4,5}
def series(i):
 xy=path(z[i])[::-1]-origin
 phi=np.rad2deg(np.arctan2(abs(xy[:,0]),xy[:,1]))
 assert np.max(abs(phi-np.arange(0,181,45)))<0.04
 return np.round(30+10*np.linalg.norm(xy,axis=1)/step,2)
mc,mca,bl,bla=(series(i) for i in (2,3,4,5))
print('mean unweighted reduction',np.mean(mc-bl))
print('A reductions',mca-bla)
with Path('sample/saitou_6045.csv').open('w',newline='') as fw:
 w=csv.writer(fw)
 w.writerow('angle_deg_from_below distance_from_center_m hovering_props buoyancy_deficit_approx_gf total_support_from_deficit_approx_mN nominal_per_prop_symmetric_mN rpm SPL_system_dB A_SPL_system_dB room_SPL_dB room_A_SPL_dB ref_multirotor_SPL_dB ref_multirotor_A_SPL_dB'.split())
 for i in range(5):
  w.writerow([i*45,2,2,5,49.03,24.52,'',bl[i],bla[i],34.9,17.1,mc[i],mca[i]])
