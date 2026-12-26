from rigid import *
from math import atan2
from ribscheck import checks
e={p for p in normals if 'o' not in {ident[v] for v in p}}
ex=[]
for sign in [-1,1]:
    p=sorted([p for p in ident if ident[p] in 'mndt' and p[1]*sign>0],key=lambda p:atan2(p[2],p[0]))
    for a in p[2:-1]: e.add(tuple(sorted((p[0],a))))
    if sign<0: print("fan",[(ident[x],x) for x in p])
for x in 'mndt':
 for y in 'kihp HP':
    if y==' ': continue
    extra=set(tuple(sorted((pts[x],pts[y])))for _,pts in octants())
    if e&extra: continue
    a,b=sorted(extra)[0]
    hit=checks((a,b))
    gap=(dist(a,b)-.58*.675)*1000
    if gap<5 or any(t>0 and t<1 for t,name in hit) :continue
    from numpy.linalg import matrix_rank
    print(x+y,len(extra),round(norm(sub(a,b))*.675*1000,2),round(gap,2), hit,end=' | ')
    stat(e|extra)
