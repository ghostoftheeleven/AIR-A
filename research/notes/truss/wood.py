from glass import *
first={p for p in normals if 'o' not in {ident[v] for v in p}}
extra=set(tuple(sorted((pts[x],pts[y])))for x,y in ['mi','np','tk'] for _,pts in octants());curr=first|extra
def check(case,F=0.04,density=100):
    E=.0235*density-.4666
    props={'d28':(.10,.140*pi*.28**4/64),'d5':(.27,.140*pi*.5**4/64),'t7':(.40,.140*pi*(.7**4-.3**4)/64),'t1':(.80,.140*pi*(1-.5**4)/64)}
    for v in [1,1.25,1.5,1.75,2,2.25,2.5,3]:
        props[str(v)]=(v**2*density*.001,E*.001*v**4/12)
    lens=Counter(); counts=Counter(); ps=[];mass=0
    for a,b in curr:
        l=norm(sub(a,b))*.675
        m,p,shape=min((props[c][0],pi**2*props[c][1]/l**2,c)for c in case if pi**2*props[c][1]/l**2>=F)
        mass+=l*m;ps.append(p);lens[shape]+=l;counts[shape]+=1
    print(F,'m',round(mass,3),'Pmin',round(min(ps),4),'count',counts,'lens',{k:round(l,5)for k,l in lens.items()})
for ll in [['d28','1.5','2','2.5','3'],['1','1.5','2','2.5','3'],['d28','1.25','1.5','1.75','2','2.25','2.5','3']]:
    for force in [.04,.05,.06,.07,.08,.10]:
        check(ll,force)
