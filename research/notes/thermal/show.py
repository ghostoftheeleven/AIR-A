import csv
s=list(csv.DictReader(open("fixed.csv")))
try: ct=list(csv.DictReader(open("control.csv")))
except:ct=[]
print('case,mg_He_60,mg_He300,airlimit300,mgHe_eq,mgboth_eq,Q_Havg_300W,peakQW,   H1 ONLY chi=0 / chi=1: drift_10cm/first/starts/median_low/on/peak')
for i,r in enumerate(s):
 print(f"{r['case']:18}", *[round(float(r[k]),3) for k in ['mg_He_60','mg_He_300','mg_air_300','mg_He_eq','mg_both_eq','gas_W_avg_300','max_to_gas_W_300']],end='  ')
 for a in ct[2*i:2*(i+1)]:
    print(*[round(float(a[k]),1) for k in ['passive10_s','first_start_s','starts','median_low_s','cmd_pct','peak_cm']],end=' | ')
 print()
