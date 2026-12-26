from loads import *
sysdir=WD.parent/'air-a-light-screen'
H0=np.array([284.85,479.18847345])
E0=np.array([426.6,0.])
U=np.array([675,446.56088496])
def line(side):
    A=[H0,E0][side]
    e=(U-A)/norm(U-A)
    n=(np.array([-e[1],e[0]]))*[-1,1][side]
    return A,e,n
def coor(j,st,d,z=0):
    A,e,n=line(j)
    return local(np.r_[A+e*st+n*d,z])
def ports(j):
    u,v=[(8.1805569,356.0206303),(72.2530874,460.1822848)][j]
    return np.array([coor(j,y,20,z) for y,z in [(u,-37),(v,-37),(v,37),(u,37)]])
if __name__=='__main__':
    for j in [0,1]:
        print(j,ports(j))
        print('at front',coor(j,[20,100][j],0),coor(j,[340,450][j],0))
        print("edges",end)
    print("U",local(np.r_[U,0]))
