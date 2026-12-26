from glass import *
first={p for p in normals if 'o' not in {ident[v] for v in p}}
for keys in [('mi','np','ti'), ('mi','np','tk'),('mi','np','th'),('oi',)]:
    curr=first.copy() if len(keys)>1 else set(normals)
    extra=set(tuple(sorted((pts[x],pts[y])))for x,y in keys for _,pts in octants());curr|=extra
    print('Candidate',keys)
    nb=Counter(x for pair in curr for x in pair)
    print('rule-1 joints',.0372*sum(1+(d>=6) for d in nb.values()),'rule-2 joints',.0372*sum(1+(d>6)+(d>10) for d in nb.values()),'rule-3 joints',.0372*sum(1+(d>=6)+(d>=10) for d in nb.values()))
    for thresh in [(.108,.33),(.11,.32),(.13,.4),(.15,.45)]:
        m=[];pc=[];counts=Counter();lens=Counter()
        for a,b in curr:
            l=norm(sub(a,b))*.675
            D,d,md=(.28,0,.10) if l<=thresh[0] else (.5,0,.27) if l<=thresh[1] else (.7,.3,.4)
            counts[D]+=1; lens[D]+=l
            m.append(md*l)
            I=pi*(D**4-d**4)/64
            pc.append(pi**2*140*I/l**2)
        print(thresh,round(sum(m),3),round(min(pc),3),counts,lens)
