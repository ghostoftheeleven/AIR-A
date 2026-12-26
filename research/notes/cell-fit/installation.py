"""Checks on cradle-to-shell travel and reserved front optic."""
from certify import *

def minkowski_lower(v,w):
    x=(v[:,None,:]-w[None,:,:]).reshape(-1,3)
    # convex support solve, SLSQP seed at direction of shortest vertex
    n0=unit(x[norm(x,axis=1).argmin()])
    def c(q):
        return np.r_[x@q[:3]-q[3],1-q[:3]@q[:3]]
    def j(q):
        return np.vstack([np.c_[x,-np.ones(len(x))],np.r_[-2*q[:3],0.]])
    r=minimize(lambda q:-q[3], np.r_[n0,(x@n0).min()],jac=lambda q:np.array([0.,0.,0.,-1.]),
               method='SLSQP',constraints=dict(type='ineq',fun=c,jac=j),options=dict(ftol=1e-11,maxiter=80))
    n=unit(r.x[:3]) if norm(r.x[:3])>.01 else n0
    return max(0.,(x@n).min()),norm(x,axis=1).min()

def clip(a,b,pruning=.020):
    # Euclidean distance between the enclosing axis-aligned boxes is a lower bound.
    rows=[]
    A=np.array([p.v.min(0) for p in b]);B=np.array([p.v.max(0)for p in b])
    w=np.array([p.radius for p in b])
    for x in a:
        d=norm(np.maximum(0.,np.maximum(A-x.v.max(0),x.v.min(0)-B)),axis=1)-w-x.radius
        ids=np.where(d<pruning)[0]
        for i in ids:
            y=b[i]
            low,up=minkowski_lower(x.v,y.v)
            rows.append(dict(kind=x.kind,rod=x.name,against=y.name,
                lower_mm=(low-x.radius-y.radius)*1000,upper_mm=(up-x.radius-y.radius)*1000))
    return rows

def belt(clearance):
    sides=set()
    sizes=np.zeros(len(mb))
    for name,k in SHAPES.items():
        arr=np.array([float(x['square_mm'])for x in csv.DictReader(open(OUT/'sizes.csv')) if x['name']==name])
        sizes=np.maximum(sizes,arr)
    rods=list(rods_obs(sizes))+list(ring_nodes())
    e=[x for x in equip(True)if x.kind=='eye']
    sections=list(shell_obs(lo=clearance,all_octants=True))
    rows=clip(rods,sections,.010)
    eye=clip(rods,e,.019)
    engine=[x for x in equip(True) if x.kind=='engine']
    unmounted=[x for x in rods if x.kind!='mount']
    clearance_engine=clip(unmounted,engine,.050)
    return rows,eye,clearance_engine
def tangents(s,end=.003):
    # Project entire family of straight tape centrelines from upper cap to anchors.
    # For all contacts at assumed states; thickness here is an explicit reserve.
    row=weather(s,properties(s)['after_cell_g']*.00980665)
    for node,p in nd.items():
        if not node.startswith("U"):continue
        n=p[:2]/norm(p[:2])
        tangent=np.r_[-n[1],n[0],0.]
        points=[p+end*tangent,p-end*tangent]
        # Over the fixed-tape trajectory r(contact) increases and z(contact) decreases.
        # Use their bounding rectangle to capture the entire interval.
        states=[min(row,key=lambda q:q['scale']),max(row,key=lambda q:q['scale'])]
        for c,d in itertools.product(states,states):
            x=np.r_[n*c['cap_r'],d['cap_z']+d['centre_shift_m']]
            points.extend((x-.010*tangent,x+.010*tangent))
        yield Obstacle(node,'web',np.array(points),.0003,'strap_20mm_taper')
if __name__=='__main__':
 for low,desc in [(0.,'normal'),(-.010,'extra_inward')]:
    q,e,l=belt(low)
    if l:print('engine vs belt/node',min(l,key=lambda x:x['lower_mm']),flush=True); save('frame_engine_'+desc,l)
    else:print('engine vs belt and nodes >50mm')
    for name,r in [('belt',q),('optics',e)]:
        save('frame_'+name+'_'+desc,r)
        for kind in ['belt','mount','node']:
            found=[x for x in r if x['kind']==kind]
            print(desc,name,kind,min(found,key=lambda x:x['lower_mm']) if found else 'above search limit',flush=True)
    sections=list(shell_obs(lo=low,all_octants=True))
    for name in ['A','B']:
        t=clip(list(tangents(SHAPES[name])),sections,.022)
        z=clip(list(tangents(SHAPES[name],.010)),sections,.022)
        print('constant width',name,desc,min(z,key=lambda x:x['lower_mm']),flush=True)
        if len(t):
            save('top_tapes_'+name+'_'+desc,t)
            print('straps',name,desc,min(t,key=lambda x:x['lower_mm']),flush=True)
        else:print('straps',name,desc,'gap>22 mm')
