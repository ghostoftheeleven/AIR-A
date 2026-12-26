import csv
from pathlib import Path
base='https://m-selig.ae.illinois.edu/props/volume-2/'
rho=1.20
with open('sample/uiuc_static.csv','w',newline='') as out:
 w=csv.writer(out)
 w.writerow('design D_mm rho_ref_kgm3 data_line RPM CT CP T_ref_mN P_shaft_ref_W acoustics url geometry'.split())
 for key,Dmm in [('gwsdd_4.5x3',114.3),('gwsdd_5x3',127),('ef_130x70',130),('da4022_5x3.75',127)]:
  src=next(Path('uiuc').glob(key+'_static_*.txt'))
  for i,line in enumerate(src.read_text().splitlines()[1:],2):
   if not line.strip():continue
   rpm,ct,cp=map(float,line.split())
   d=Dmm*0.001
   n=rpm/60
   T=1000*ct*rho*n*n*d**4
   P=cp*rho*n**3*d**5
   if 500<=rpm<=4000 and 5<=T<=200:
    w.writerow([key,Dmm,rho,i,rpm,ct,cp,round(T,4),round(P,6),'not_measured',base+'data/'+src.name,base+'plots/'+key+'_geom.png'])
    print(key,rpm,round(T,2),round(P,3))
