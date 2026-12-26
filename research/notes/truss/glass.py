from ribscheck import *
def inside(e):
    a,b=e
    c=tuple((i+j)*.5 for i,j in zip(a,b))
    return len(checks([c,(3.,2.,10.)]))%2==1
def glasscombos():
    import itertools
    first={p for p in normals if 'o' not in {ident[v] for v in p}}
    combos={}
    for x in 'mndt':
        for y in 'kihpHP':
            extra=set(tuple(sorted((pts[x],pts[y])))for _,pts in octants())
            if first&extra: continue
            a,b=sorted(extra)[0]
            hit=checks((a,b))
            gap=(dist(a,b)-.58*.675)*1000
            if gap<5 or any(t>0 and t<1 for t,name in hit) or not inside((a,b)):continue
            combos[x+y]=extra
    k=list(combos)
    print("allowed",k)
    for x,y,z in itertools.combinations(k,3):
        if x[0]!='m' or (len(set(x[0]+y[0]+z[0]))<3):continue
        out=first|combos[x]|combos[y]|combos[z]
        print((x,y,z),end=' ')
        stat(out)
if __name__=='__main__':
    for key in ('oi','ok','oh','mH','mi','mp','mP'):
        print(key,inside([vertices()[c]for c in key]))
    glasscombos()
