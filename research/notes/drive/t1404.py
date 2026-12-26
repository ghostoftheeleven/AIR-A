"""Replicate the summary from public Tyto Robotics data. Offline replay uses the standard library.

Run python t1404.py in the supplied folder for an offline replay or use
--fetch with the requests package to refresh the archived HTML. Source tables are third-party test runs
uploaded to the Tyto database rather than tests by Tyto or T-Motor.

The cited power is electrical input for the logged rig. No tare or ESC power
is subtracted. CSV data are used for the nominal supply point in each report.
RPM refers to rotation_speed as published by the author. No further pole-pair
scaling is attempted. Interpolations are explicitly flagged and never extrapolate.
"""
from pathlib import Path
import csv, json, re, html, math, argparse


ROOT=Path(__file__).resolve().parent
CASES=[
  ('3ze6','tmotor-f1404-3800kv-with-gemfan-g-4024',102.3,2,1.60),
  ('kxd6','tmotor-f1404-3800kv-with-gemfan-h-4525x3',114.8,3,2.22),
  ('yrjg','tmotor-f1404-3800kv-with-gemfan-lr-5126',129.9,2,2.60),
]
SITES=[
  'https://www.t-hobby.com/products/f1404-micro-fpv-brushless-motor',
  'https://www.gemfanhobby.com/lr-4024-pc-2-blade.html',
  'https://www.gemfanhobby.com/4525-hurricane-pc-3-blade-t-mount.html',
  'https://www.gemfanhobby.com/lr-5126-pc-2-blade-t-mount.html',
  'https://www.buzzardmodels.com/XR-7A-Micro-Brushless-7-amp-ESC-1-2S-126-Gram_p_1365.html',
  'https://flywoo.net/products/goku-versatile-f405-2s-12a-aio-w-build-in-elrs-2-4g-rx-mpu6000',
  'https://cdn.rcbenchmark.com/landing_pages/Manuals/Series%201520%20Datasheet.pdf',
]
URL_BASE='https://database.tytorobotics.com/tests/'
MOTOR_G=9.34
ESC_SINGLE_G=1.26
FC_4CH_G=4.10
GF=0.00980665

def parse(url,refresh):
    path=ROOT/(url.replace('/','~')+'.html')
    if refresh or not path.exists():
        import requests
        response=requests.get(url,timeout=30)
        response.raise_for_status()
        content=response.content
        if b'<benchmark-data-table' not in content:
            raise ValueError('No result table found in %s'%url)
        path.write_bytes(content)
    raw=path.read_text('utf-8')
    if any(needle not in raw for needle in ['Sean Kovacs','Series 1520','2023-04-26']):
        raise ValueError('Unexpected author, upload date or stand in '+url)
    table=json.loads(html.unescape(re.search(r":data='(\{.*?\})'",raw)[1]))
    fields=['throttle','rotation_speed','thrust','voltage','current','epower']
    expected_units=['µs','rpm','kgf','V','A','W']
    for k,unit in zip(fields,expected_units):
        if unit not in table[k]['title']:raise ValueError((k,table[k]['title']))
    rows=list(zip(*(table[k]['values'] for k in fields),strict=True))
    points=[]
    for pwm,rpm,kgf,v,a,w in rows:
        assert 0<=rpm<50000 and abs(w-v*a)<0.0001
        if rpm>0:
            points.append((kgf*1000*GF,pwm,rpm,v,a,w))
    return points

def between(measured,target):
    for p,q in zip(measured,measured[1:]):
        if p[0]<=target<=q[0]:
            t=(target-p[0])/(q[0]-p[0])
            return tuple(a+(b-a)*t for a,b in zip(p,q))
    raise ValueError('Target out of range: %s'%target)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    args=parser.parse_args()
    out=ROOT/'f1404_comparison.csv'
    targets=(.20,.25,.36,.57)
    pending=out.with_suffix('.new')
    with pending.open('w',newline='') as file:
        dst=csv.writer(file)
        dst.writerow(['test_id','type','dia_mm','blades','F_N','command_us','rpm','voltage_V','current_A','electrical_input_W','calculated_tip_m_s','calculated_bpf_Hz','est_total_XR7A_g','est_total_Goku_share_g','source'])
        for case,slug,mm,blades,prop_g in CASES:
            url=URL_BASE+case+'/'+slug
            profiles=parse(url,args.fetch)
            print(case, url,'points',len(profiles))
            for kind,rows in [('published',profiles),('linear interpolation',[between(profiles,t) for t in targets])]:
                for row in rows:
                    force,pwm,rpm,v,a,w=row
                    tip=math.pi*mm/1000*rpm/60
                    bpf=blades*rpm/60
                    m=MOTOR_G+prop_g
                    dst.writerow([case,kind,mm,blades,*row,tip,bpf,m+ESC_SINGLE_G,m+FC_4CH_G/4,url])
                    if kind!='published':
                        print(f'  {kind}, {force:.2f} N: {rpm:.0f} rpm, {w:.2f} W, {tip:.1f} m/s, {bpf:.1f} Hz')
    pending.replace(out)
    print('CSV:',out)

if __name__=='__main__':
    main()
