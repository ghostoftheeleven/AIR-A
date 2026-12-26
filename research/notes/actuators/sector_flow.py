"""Ballistic velocity of each module through the room, not induced flow.
The shell moves along +X facing -Y. Yaw is -2pi/T. Room air velocity
relative to the sector is the negative of the components below if one
neglects body interference, jet entrainment and induced external flow.
"""
from shell_actuator_audit import *
rows=[]
for T,sy in product(PERIODS,(1,-1)):
    v=2*pi*1.2/T
    vX=v*(1+sy*B/1.2)
    vY=-v*A/1.2 # right module (sx=+1)
    axial=-C*vX+sy*S*vY
    transverse=S*vX+sy*C*vY
    assert abs(axial+v*(C+sy*L/1.2))<1e-11
    assert abs(transverse-v*S)<1e-11
    rows.append(dict(T_s=T,module=('outboard' if sy>0 else 'inboard'),v_body=v,
                     v_sector=hypot(vX,vY),v_abs_axial=abs(axial),
                     v_abs_across=abs(transverse),v_x=vX,v_y_right=vY))
save('sector_flow.csv',rows)
for r in rows:print(r['T_s'],r['module'],*[f"{r[k]:.3f}" for k in ('v_body','v_sector','v_abs_axial','v_abs_across')])
