"""Asymmetric exits. A flank may be tangential while the face is normal."""
from shell_actuator_audit import *
from itertools import combinations
import numpy as np

def direct_vertex(eta,beta,forward,fd,rd):
    # A second proof of the LP via all vertices of its two-dimensional
    # feasible sheet; rows have only three equality constraints in five
    # unknowns (four nonnegative forward-equivalent efforts and a capacity).
    d,i=targets(12,eta)
    best=float('inf')
    for mask in product(range(1+int(beta>0)),repeat=4):
        outlets=[forward^x for x in mask]
        W=geom((THETA[0]-PHI)*fd,(THETA[1]-PHI)*rd,'intercept')[range(4),outlets,:].T
        W*=np.where(mask,beta,1.)
        mat=np.zeros((5,5));mat[:3,:4]=W
        for u,v in combinations(range(4),2):
            for hi1,hi2 in ((1,0),(0,1),(1,1)):
                mat[3:,:]=0.;mat[3,u]=1;mat[4,v]=1
                mat[3,4]=-hi1;mat[4,4]=-hi2
                try:x=np.linalg.solve(mat,np.array([d,-i,0.,0.,0.]))
                except np.linalg.LinAlgError:continue
                if min(x)>=-1e-9 and max(x[:4])<=x[4]+1e-9:
                    best=min(best,x[4])
    return best

if __name__=='__main__':
    rows=[]
    for eta,beta,forward,fd,rd in product(FRACTIONS,RATIOS,(0,1),(0,1),(0,1)):
        cap,cmd,out,closure=solve(*targets(12,eta),beta,(THETA[0]-PHI)*fd,(THETA[1]-PHI)*rd,
                                   'intercept',(forward,)*4)
        verify=direct_vertex(eta,beta,forward,fd,rd)
        assert abs(cap-verify)<1e-8,(cap,verify,eta,beta,forward,fd,rd)
        rows.append(dict(T_s=12,entrained=eta,beta=beta,forward=('flank','face')[forward],
                         flank_normal=fd,face_normal=rd,peak_mn=cap*1e3,
                         rev_capacity_mn=beta*cap*1e3,
                         **dict(zip(['pp_mn','mp_mn','mm_mn','pm_mn'],cmd*1e3))))
    save('mixed.csv',rows)
    print('72 LP/matrix vertex crosschecks passed')
    for r in rows:
        if r['forward']=='flank' and r['beta']==.6:
            print(r['entrained'],r['flank_normal'],r['face_normal'],round(r['peak_mn'],2))
