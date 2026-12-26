"""Audit every as-modeled face and obstacle for centered and shifted volumes."""
from suspension import *

def change_length(s,W,plus=.0,slices=36):
    C0=cap(s.clone(VLOSS),W)['length_m']+plus
    c=weather(s,W)
    fm,fM=min(i['scale'] for i in c),max(i['scale'] for i in c)
    def state(f):
        k=s.clone(f)
        def fn(z):return cap(k,W,h=.095-z)['length_m']-C0
        z=brentq(fn,-.065,.065)
        v=cap(k,W,h=.095-z)
        return z,v
    # Replaces z at each of the four anchor conditions
    rows=[]
    for o in c:
        z,v=state(o['scale'])
        rows.append(dict(**{k:o[k] for k in ('temp_C','abs_kPa','scale','fill','gas_L')},
                        extension_mm=plus*1000,z_mm=z*1000,**v))
    f=np.linspace(fm,fM,slices+1)
    z=np.array([state(t)[0]for t in f])
    assert np.all(np.diff(z)<0)
    return f,z,rows

def dynamic(rows,f,z):
    out=[]
    for q in rows:
        nz=q['nz']
        zup=z[:-1] if nz>=0. else z[1:]
        gap=q['obstacle_mm']-q['radius_mm']-f[1:]*q['support_mm']-1.e3*nz*zup
        j=np.argmin(gap)
        out.append(dict(**q,thermal_lower_mm=gap[j],f_hi=f[j+1],z_used_mm=1.e3*zup[j]))
    return out

def brief(name,r,series):
    keys=['shell','belt','mount','engine','eye']
    def best(key,col):
        q=min((x for x in r if x['group']==key),key=lambda t:t[col])
        return (q[col],q['tag'])
    a={key:best(key,'gap_mm') for key in keys}
    d={key:best(key,'thermal_lower_mm') for key in keys}
    return dict(name=name,series=series,**{k+'_mm':a[k][0] for k in keys},
        **{k+'_item':a[k][1] for k in keys},
        **{'dynamic_'+k+'_mm':d[k][0] for k in keys},**{'dynamic_'+k+'_item':d[k][1] for k in keys})

def tightest(name,s,lower=-.010,extension=.0):
    W=properties(s)['after_cell_g']*cr.G*1.e-3
    f,z,rs=change_length(s,W,extension,slices=12)
    # Rotational symmetry: first octant and mirror directions z.
    rr=audit(s,shell_obs(lo=lower))
    other=[dict(q,nz=-q['nz'],hz_mm=-q['hz_mm']) for q in rr]
    a=dynamic(rr+other,f,z)
    return [(i['temp_C'],round(i['z_mm'],1))for i in rs],min(i['thermal_lower_mm'] for i in a)

if __name__=='__main__':
 for name in ['A','B']:
    s=SHAPES[name]
    for plus in [0.,.004,.007,.009,.011]:
        a,b=tightest(name,s,0.,plus)
        _,d=tightest(name,s,-.010,plus)
        print(name,plus,a,round(b,3),round(d,3),flush=True)
