from rigid import *
def checks(e):
    A,B=e
    d=sub(B,A);hit=[]
    for name,a,b,c in triangles():
        e1,e2=sub(b,a),sub(c,a)
        p=cross(d,e2); det=dot(e1,p)
        if abs(det)<1e-10: continue
        ab=sub(A,a); u=dot(ab,p)/det;q=cross(ab,e1);v=dot(d,q)/det;t=dot(e2,q)/det
        if u> -1e-8 and v> -1e-8 and u+v<1+1e-8 and t>=-1e-8 and t<1.0+1e-8:
            hit.append((round(t,4),name))
    return sorted(set(hit))
if __name__=='__main__':
    for k in 'ikpH':
        a=vertices()['o'];b=vertices()[k]
        print(k,checks((a,b)),(dist(a,b,MODULE)-hypot(DUCT,LENGTH)/2)*1000)
    from math import atan2
    for drop in ['mo','ot','omno','otno','odmo','odnotm']:
        e={p for p in normals if not ('o' in {ident[v] for v in p} and all(ident[v]in drop for v in p))}
        ex=set(tuple(sorted((pts['o'],pts['i'])))for _,pts in octants())
        print('drop',drop)
        stat(e|ex)
