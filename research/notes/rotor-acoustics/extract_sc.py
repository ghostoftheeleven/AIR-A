from owlxlsx import src, sheet
from pathlib import Path
from statistics import mean,stdev
import csv, math
sample=Path('sample')
sample.mkdir(exist_ok=True)
def open_csv(name,headers):
 f=(sample/name).open('w',newline='')
 w=csv.writer(f)
 w.writerow(headers.split())
 return w
def fig(pattern):
 return sheet(next(src.glob(pattern)))
g=9.80665
a=fig('Fig-2/Fig-2b*.xlsx')
b=fig('Fig-S2/Fig-s2b*.xlsx')
c=fig('Fig-2/Fig-2e*.xlsx')
d=fig('Fig-3/*.xlsx')
s=open_csv('wei_fig2.csv','design thrust_gf thrust_mN fig2b_near_row fig2b_far_row figS2b_row fig2b_near_cols figS2b_cols near01_OASPL_dB near01_SD_dB far5_OASPL_dB far5_SD_dB far5_A_dB far5_A_SD_dB aerodyn_2e_thrust_col aerodyn_2e_row_i gf_i RPM_i W_i aerodyn_2e_row_j gf_j RPM_j W_j RPM_interpolated_separate_test W_interpolated_separate_test')
ck=open_csv('wei_check2d.csv','design F_gf r_m trial source_2b_cell source_2b_dB reconstructed_100_to_2k_dB reconstructed_100_to_20k_dB frequency_step_Hz')
for label,cols,cols2,t,r,p in [
 ('3D-SC','OPQ','MNO','A','C','D'),('B1','CDE','ABC','G','I','J'),('B2','FGH','DEF','M','O','P'),('B3','IJK','GHI','S','U','V'),('B4','LMN','JKL','Y','AA','AB')]:
 rows=[(i,row[t],row[r],row[p]) for i,row in c.items() if i>=3 and t in row]
 for k in [4,5,6]:
  F=a[k]['A']
  assert F==a[k+10]['A']
  vals=[[z[col] for col in x] for z,x in [(a[k],cols),(a[k+10],cols),(b[k-1],cols2)]]
  i=max((row for row in rows if row[1]<F),key=lambda row:row[1])
  j=min((row for row in rows if row[1]>=F),key=lambda row:row[1])
  w=(F-i[1])/(j[1]-i[1])
  num=lambda ind: i[ind]*(1-w)+j[ind]*w
  s.writerow([label,int(F),round(g*F,5),k,k+10,k-1,cols,cols2,*[round(y,5) for arr in vals for y in [mean(arr),stdev(arr)]],t,*i,*j,round(num(2),2),round(num(3),6)])
  if label in ['3D-SC','B3','B4']: print(label,int(F),round(num(2)),round(num(3),3),[round(mean(arr),2) for arr in vals])
 fname=next(src.glob('Fig-2/Fig-2d*/near-15g/'+label.replace('-','')+'*.txt'))
 spec=[tuple(float(v) for v in line.split()[:2]) for line in fname.read_text(errors='replace').splitlines() if line.strip() and not line.startswith('*')]
 def OASPL(f_high):return 10*math.log10(sum(10**(L/10) for f,L in spec if 100<=f<=f_high))
 Loriginal=a[5][cols[1]]
 print('p2',label,Loriginal, OASPL(2000),OASPL(20000))
 assert abs(OASPL(2e4)-Loriginal)<0.02
 ck.writerow([label,15,0.1,'p2',cols[1]+'5',round(Loriginal,5),round(OASPL(2000),5),round(OASPL(20000),5),0.36621094])
s3=open_csv('wei_fig3.csv','row amplitude_in wavelength_in RPM thrust_gf thrust_mN OASPL_dB distance_m background_dB')
for i,r in list(d.items())[2:]:
 s3.writerow([i,r['A'],r['B'],int(r['C']),round(r['D'],6),round(g*r['D'],5),round(r['E'],5),'',''])
