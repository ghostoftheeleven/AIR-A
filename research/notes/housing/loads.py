"""Force and motion bases. Units N mm g MPa."""
import csv
from pathlib import Path
import numpy as np
from math import pi,sqrt,cos,sin,tan,radians,degrees,atan2
from itertools import product
from numpy.linalg import norm
from dataclasses import dataclass
WD=Path(__file__).resolve().parent
data=list(csv.DictReader((WD.parent/'air-a-cradle'/'mount.csv').open()))
theta=atan2(.49,.71)
Qworld=np.array([[cos(theta),sin(theta),0],[-sin(theta),cos(theta),0],[0,0,1.]])
Pc=np.array([.710,.490,0.])*675
def local(x):return Qworld@(x-Pc)
def world(x):return Qworld.T@x+Pc
def pfrom(row,label):return local(np.array([float(row[label+col+'_m'])*1000 for col in 'XYZ']))
pin=np.array([pfrom(i,'anchor') for i in data])
end=np.array([pfrom(i,'rim') for i in data])
names=[i['name']for i in data]
def rod(od,id=0):
    return pi/4*(od**2-id**2),pi/64*(od**4-id**4)
def statics(pin=pin,end=end,dims=None):
    if dims is None:dims=[(.70,.30)]*6
    lengths=norm(pin-end,axis=1)
    D=(pin-end)/lengths[:,None]
    G=np.hstack((D,np.cross(end,D))).T
    pcrit=np.array([pi**2*140000*rod(*d)[1]/L**2 for d,L in zip(dims,lengths)])
    return np.linalg.inv(G),pcrit
def scenarios(m,T=30,q=1,dy=-8,with_side=False):
    out=[]
    for ax,ay,t in product([-1,1],[-1,1],np.arange(-30.,31.,1.)):
        v=radians(t)
        out.append(np.array([0,ax*T*cos(v)*.001,-m*.00980665+T*sin(v)*.001,-dy*m*.00980665,ay*q,0.]))
    return np.array(out)
if __name__=='__main__':
    invG,PC=statics()
    print('anchors',pin,'\nends',end)
    print("pcr",PC)
    for m,t,q in product([10.7,13.3],[0,30,100],[1,4]):
        W=scenarios(m,t,q)
        RR=-W@invG.T
        print(m,t,q,'max',np.round(-RR.min(axis=0),4),'util',np.round(-RR.min(axis=0)/PC,3))
