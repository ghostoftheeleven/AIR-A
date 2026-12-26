"""Discrete angular sensitivity check, excluding extra external added mass."""
from mixed import *
from itertools import product
import numpy as np
if __name__=='__main__':
    rows=[]
    grid = np.linspace(0,1,16)
    for eta in FRACTIONS:
        points=[]
        for f,g in product(grid,repeat=2):
            cap=direct_vertex(eta,.6,0,f,g)
            points.append((cap,f,g))
            rows.append(dict(T_s=12,eta=eta,beta=.6,forward='flank',flank_to_normal=f,face_to_normal=g,peak_mn=1e3*cap))
        print(eta,'min,max',min(points),max(points))
        for val,f,g in [min(points),max(points)]:
            check=solve(*targets(12,eta),.6,(THETA[0]-PHI)*f,(THETA[1]-PHI)*g,
                                   'intercept',(0,)*4)[0]
            assert abs(check-val)<1e-8
    save('angle_grid.csv',rows)
