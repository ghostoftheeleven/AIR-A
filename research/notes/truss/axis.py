from glass import *
def segment_distance(e1,e2):
    a,b=e1;c,d=e2;u=sub(b,a);v=sub(d,c);w=sub(c,a)
    n=cross(u,v);s=dot(n,n)
    if s>1e-16:
        t1=dot(cross(w,v),n)/s;t2=dot(cross(w,u),n)/s
        if 0.<=t1<=1. and 0.<=t2<=1.: return abs(dot(n,w))/sqrt(s)*.675
    return min(dist(a,b,c),dist(a,b,d),dist(c,d,a),dist(c,d,b))
first={p for p in normals if 'o' not in {ident[v] for v in p}}
for keys in [('mi','np','ti'), ('mi','np','tk'),('mi','np','th'),('oi',)]:
    curr=first.copy() if len(keys)>1 else set(normals)
    extra=set(tuple(sorted((pts[x],pts[y])))for x,y in keys for _,pts in octants());curr|=extra
    print('Candidate',keys)
    for key in keys:
        segment=tuple(sorted(vertices()[x]for x in key))
        print(key,'L',norm(sub(*segment))*.675,'gap',dist(*segment)-.58*.675,'far',min(segment_distance(segment,p) for p in curr if not(set(segment)&set(p))),'min-clearance',min(dist(*segment,(0,.65018,0)),.3))
    print('mass semi',sum((.8 if l>.5 else .4 if l>.3 else .27)*l for l in [norm(sub(*p))*.675 for p in curr]),'mass 0.27',.27*sum(norm(sub(*p))*.675 for p in curr), 'mass 0.10 + .27 + .4 + .8',sum((.8 if l>.5 else .4 if l>.3 else .27 if l>.16 else .1)*l for l in [norm(sub(*p))*.675 for p in curr]))
    print('summin',sorted({(round(segment_distance(p,q),5),''.join(ident[x]for x in p),''.join(ident[x]for x in q))for p in extra for q in curr if not set(p)&set(q)})[:5])
