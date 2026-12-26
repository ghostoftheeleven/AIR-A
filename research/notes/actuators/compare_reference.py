"""Read-only regression against the actual AIR-A geometry and shell motion rules."""
import sys
sys.dont_write_bytecode=True
from shell_actuator_audit import *
sys.path.insert(0,sys.argv[1] if len(sys.argv)>1 else '/home/speedy/develop/AIR-A')
from research import shell as s, shell_flow as f
area=f.projected_area(90)
assert abs(area-AREA)<1e-12
assert abs(float(s.balance()['filled_l'])/1000-VCELL)<1e-12
assert abs(s.ENCLOSED*(s.SPAN_CM/200)**3-VHULL)<1e-12
assert np.allclose(np.array(s.MODULE[:2])*(s.SPAN_CM/200),M)
for key,pos in zip('EHU',(E,H,U)):assert np.allclose(np.array(s.vertices()[key][:2])*(s.SPAN_CM/200),pos)
print('Rho, area, cell, hull',RHO,AREA,VCELL,VHULL)
assert RHO==s.RHO
max_diff=0.
for t,h in product(PERIODS,FRACTIONS):
    d,i=targets(t,h)
    row=f.cruise(t,area,h)
    max_diff=max(max_diff,abs(row['drag_mn']-1e3*d),abs(row['inward_mn']-1e3*i))
assert max_diff<1e-8
print('All 12 baseline shell_flow.cruise cases matched, max force difference [mN]', max_diff)
