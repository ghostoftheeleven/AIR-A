from itertools import product
from math import pi,cos,radians,sqrt,hypot
from collections import Counter,defaultdict
import sys
source=open(sys.argv[1]).read()
exec(source[source.index('RIM = '):source.index('RHO = ')])
exec(source[source.index('def sub('):source.index('def mesh_geometry(')])
ident=dict((loc,key) for _,pts in octants() for key,loc in pts.items())
normals=defaultdict(list)
for _, a, b, c in triangles():
    normal = cross(sub(b,a),sub(c,a))
    for u, v in ((a, b), (b, c), (c, a)):
        normals[tuple(sorted((u,v)))].append(normal)
def ed(thres):
    return [ (u,v,norm(sub(u,v))*.675) for (u,v),(n,m) in normals.items() if dot(n,m)<cos(radians(thres))*norm(n)*norm(m)]
if __name__=='__main__':
    for t in (1,10,20,30,35,45):
        li=ed(t)
        deg=Counter(e for a,b,l in li for e in [a,b])
        counts=Counter((''.join(sorted([ident[a],ident[b]])),round(l,5))for a,b,l in li)
        print(t,len(deg),sum(l for a,b,l in li),len(li),Counter(deg.values()), '3n-6=',3*len(deg)-6,'count >320',sum(l>.32 for a,b,l in li),'lt100',sum(l<.1 for a,b,l in li))
        if t==10 or t==35:
            for (k,l),c in sorted(counts.items(), key=lambda e: -e[0][1]): print(k,l,c,round(l*c,4))
        for lbreak in (.20,.25,.3,.35,.4,.45,.5):
            print(lbreak,round(sum(l for a,b,l in li if l>lbreak),3),end='; ')
        print()
