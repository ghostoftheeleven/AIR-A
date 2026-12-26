from sato import *
import csv
with open('sample/sato_75mm.csv','w',newline='') as out:
 w=csv.writer(out)
 w.writerow('configuration blades_top blades_bottom thrust_gf_pair thrust_mN_pair BPF_top_report_Hz BPF_bottom_report_Hz approx_rpm_top approx_rpm_bottom interaction_Hz interaction_dB_at_015m approx_A_015m_dB approx_A_03m_dB approx_A_background_dB estimate_band_min_Hz estimate_band_max_Hz angle_deg figs'.split())
 for top,fnum,p,ix,pa,gfig,bpf,it in [
   (3,16,173,0,273,3,[(223,213),(281,266)],[(434,66.),(531,68.2)]),
   (4,18,174,0,276,9,[(282,217),(334,258)],[(1678,37.6),(2053,43.8)]),
   (5,20,174,6,279,15,[(335,217),(398,258)],[(2053,38.),(2511,41.8)])]:
  v=[extract(x)[0] for x in plots(p)[ix:ix+3]]
  q=[extract(x)[0] for x in plots(pa)[:3]]
  assert abs(v[1]-q[0])<.01 and abs(v[2]-q[2])<.01
  for j,F in enumerate([8,12]):
   ft,fb=bpf[j]
   w.writerow([f'9000-{top}',top,3,F,round(F*9.80665,5),ft,fb,round(60*ft/top),round(60*fb/3),*it[j],round(v[j],2),round(q[1],2) if j==1 else '',round(v[2],2),100,17783,0,f'9-{fnum}'+(f', G-{gfig}' if j==1 else '')])
