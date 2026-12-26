#!/usr/bin/env python3
"""Independent review of calibrated benchtest.spectrum artifacts. No sound card or WAV access.
No automatic audibility or compliance decision. Input is mean-square per FFT bin.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np

P0 = 20e-6
TRACKS=('before','on','after')

def db(x):
    return 10.*math.log10(x) if x>0 and math.isfinite(x) else None

def ratio(a,b):
    return db(a/b) if b>0 else None

def a_power(f):
    """Square of A transfer magnitude normalized to 1 kHz; Rimell et al. (2015) p.22."""
    def h(v):
        v=np.asarray(v,dtype=float)
        return v**4/((v*v+20.598997**2)*np.hypot(v,107.65265)*np.hypot(v,737.86223)*
                    (v*v+12194.217**2))
    return (h(f)/h(1000.))**2

def p1(f):
    """Low-level fit ECMA-418-1 (2024) Table 1 for 20..14000 Hz."""
    if not 20<=f<14000:
        return None
    if f<305:
        center,sigma,poly=167.5,87.3212,[1.415532,-2.451068,1.498869,-6.983224,8.621226]
    elif f<2230:
        center,sigma,poly=1157.5,488.582,[.397994,-.891839,-.815138,-1.221319,-7.600754]
    else:
        center,sigma,poly=7250.,3033.25,[1.584978,-2.766599,-6.906192,10.138553,-3.149339]
    return float(np.polyval(poly,(f-center)/sigma))

def edges(fc):
    width=25+75*(1+1.4*(fc/1e3)**2)**.69
    center=fc if fc<=500 else math.hypot(fc,width/2)
    return center-width/2,center+width/2

def integ(v,df,lo,hi):
    """Integrate already binned one-sided mean squares, fractional border bins."""
    if not 0<lo<hi<=(len(v)-1)*df+1e-8:
        raise ValueError('Invalid integration bounds')
    a=max(0,int(math.floor(lo/df-.5)))
    b=min(len(v),int(math.ceil(hi/df+.5))+1)
    f=np.arange(a,b)*df
    w=np.clip(np.minimum(f+df/2,hi)-np.maximum(f-df/2,lo),0,df)/df
    return float(np.dot(v[a:b],w))

def raw_pr(v,df,fc):
    """Review only. ECMA-418-1 single primary tone, adjacent + middle raw ratio."""
    if not 89.1<=fc<11200:
        return None
    l,h=edges(fc)
    if fc<=1600:
        a=20 if fc<171.4 else -149.5+1.001*fc-.000069*fc**2
        b=149.5+1.035*fc+.000077*fc**2
    else:
        a=6.8+.806*fc-.0000082*fc**2
        b=3.3+1.215*fc+.0000216*fc**2
    if b>(len(v)-1)*df:
        return None
    low=integ(v,df,a,l)
    if fc<=171.4:
        low*=100/(l-a)
    return ratio(integ(v,df,l,h),.5*(low+integ(v,df,h,b)))

def load_case(folder):
    folder=Path(folder)
    meta=json.loads((folder/'analysis.json').read_text(encoding='utf8'))
    scale=meta.get('pa_per_unit')
    if not isinstance(scale,(float,int)) or not math.isfinite(scale) or scale<=0:
        raise ValueError('Need a valid calibration in Pa/unit; do not infer dB SPL from dBFS')
    if meta.get('flat_recording_assumed') is not True:
        raise ValueError('Unweighted pressure recording required')
    rate=meta['rate_Hz']; step=meta['bin_Hz']
    if not (32000<=rate<=192000 and .2499<=step<=2.0002):
        raise ValueError('Check fs and bin spacing')
    rpm=meta['rpm']; blades=meta['blades']
    if not (math.isfinite(rpm) and rpm>0 and blades>=1 and int(blades)==blades
            and math.isclose(meta['blade_pass_Hz'],rpm*blades/60,rel_tol=1e-8)):
        raise ValueError('Check tachometer and number of blades')
    for key in ('duration_s','windows','peak_sample'):
        if len(meta[key])!=3 or any(not math.isfinite(x) or x<=0 for x in meta[key]):
            raise ValueError('Unexpected '+key)
    with np.load(folder/'spectra.npz',allow_pickle=False) as data:
        freq=data['frequency_Hz']
        n=1+round(.5*rate/step)
        if (freq.shape!=(n,) or not np.allclose(freq,np.arange(n)*step,rtol=0,atol=1e-7)
                or not math.isclose(freq[-1],.5*rate,abs_tol=1e-7)):
            raise ValueError('Invalid frequency grid')
        values={}
        for key in TRACKS+('on_sd',):
            arr=data[key]
            if (arr.shape!=freq.shape or not np.issubdtype(arr.dtype,np.floating)
              or not np.isfinite(arr).all() or (arr<0).any()
              or (key!='on_sd' and arr.sum()<=0)):
                raise ValueError('Bad mean-square spectrum or standard deviation: '+key)
            values[key]=arr*(scale/P0)**2
            if not np.isfinite(values[key]).all():
                raise ValueError('Check scaling')
    return meta,freq,values

def inspect(folder,manual=(),orders=10,rpm_half_span=0.,include_peaks=True):
    if (not 0<=orders<=500 or not math.isfinite(rpm_half_span) or rpm_half_span<0):
        raise ValueError('Invalid order count or rpm half-range')
    folder=Path(folder)
    meta,freq,v=load_case(folder)
    df=meta['bin_Hz']; bpf=meta['blade_pass_Hz']
    hi=min(20000.,float(freq[-1]))
    w=a_power(freq)
    broadband={key:db(integ(v[key]*w,df,20.,hi)) for key in TRACKS}
    if any(x is None for x in broadband.values()):
        raise ValueError('No useful audio band')
    global_notes=['No pass/fail. Screen only; check original recordings, OFF follow-up, room and listener.',
            'No background or hardware floor was subtracted. Check the instrument floor separately in each band.',
            'FFT estimates assume a flat, fixed gain channel and are not a sound level meter.']
    if max(meta['peak_sample'])>=.99:
        global_notes.append('Check clipping manually: measured peak reached 99% of full scale.')
    if min(meta['duration_s'])<120:
        global_notes.append('One or more inputs shorter than 120 s. Not a benchtest steady trial by themselves.')
    if min(meta['duration_s'])!=max(meta['duration_s']):
        global_notes.append('Unequal recording lengths. Check mapping to trial windows.')
    marks={}
    def insert(f,kind,half=0):
        if not math.isfinite(f) or not 20<=f<min(14000,hi):
            raise ValueError('Manual and candidate frequencies must be 20 to <14000 Hz')
        idx=round(f/df)
        item=marks.setdefault(idx,{'origins':[], 'half':0.})
        item['origins'].append((kind,f))
        item['half']=max(item['half'],half)
    for i in range(1,orders+1):
        f=bpf*i
        if 20<=f<14000:
            insert(f,'BPFx'+str(i),rpm_half_span*meta['blades']*i/60.)
    for f in manual:
        insert(f,'manual')
    if include_peaks:
        path=folder/'peaks.csv'
        rows=[]
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
        if len(rows)!=meta.get('candidates',0):
            raise ValueError('Mismatch between peaks.csv and analysis.json')
        for row in rows:
            insert(float(row['peak_Hz']),'candidate')
    rows=[]
    marked_hz=np.asarray([freq[i] for i in sorted(marks)], dtype=float)
    for idx,m in sorted(marks.items()):
        f=float(freq[idx]); flags=[]
        width=2+math.ceil(m['half']/df)
        lo=(idx-width-.5)*df; upper=(idx+width+.5)*df
        row={'bin_Hz':f,'requested':m['origins'],'n_bins':2*width+1,
             'lo_Hz':lo,'hi_Hz':upper,'effects_to_review':flags}
        rows.append(row)
        if lo<=0 or upper>=freq[-1] or f<20 or f>=14000:
            flags.append('outside_supported_grid')
            continue
        if lo<20: flags.append('band_extends_below_20Hz')
        linebins=slice(idx-width,idx+width+1)
        line={k:float(v[k][linebins].sum()) for k in TRACKS}
        before,on,after=(line[k] for k in TRACKS)
        if df>=.01*f: flags.append('spacing_not_below_1percent')
        if df>.0025*f: flags.append('spacing_above_0.25percent')
        contrast=ratio(on,max(before,after))
        if not before or not after or contrast is None or contrast<6.:
            flags.append('weak_or_invalid_ON_OFF_contrast')
        if contrast is not None and contrast>=6 and before and after:
            flags.append('ON_excess_in_this_band')
        i_peak=int(np.argmax(v['on'][linebins]))+idx-width
        if abs(i_peak-idx)==width: flags.append('strongest_bin_at_edge')
        l,h=edges(f)
        ref=p1(f)
        pr=raw_pr(v['on'],df,f)
        pr_target=(9+10*max(0.,math.log10(1000/f))) if pr is not None else None
        if pr is None: flags.append('PR_not_available')
        elif pr>=pr_target: flags.append('elevated_raw_PR')
        row.update(bins_dBSPL={k:db(value) for k,value in line.items()},
             highest_bin_Hz=float(freq[i_peak]),before_after_dB=ratio(before,after),
             contrast_dB=contrast,PR_dB=pr,PR_criterion_dB=pr_target,
             P1_dBSPL=ref,P1_plus10_dBSPL=ref+10,critical_Hz=[l,h])
        if l<20 or h>freq[-1] or not l<=lo<upper<=h:
            flags.append('no_complete_critical_band')
            continue
        q=(upper-lo)/(h-l)
        if q>.15:
            flags.append('band_more_than_15percent_of_critical')
            continue
        # One isolated line over locally white noise. NOT a standardized TNR.
        mask=(integ(v['on'],df,l,h)-on)/(1-q)
        if mask<=0:
            flags.append('missing_local_mask')
            continue
        excess=on-q*mask
        tonal=db(excess)
        tmr=ratio(excess,mask)
        row.update(local_flat_noise_est_dBSPL=db(mask),one_line_est_dBSPL=tonal,
                   approx_tone_minus_mask_dB=tmr)
        if tmr is not None and tmr>=-6 and tonal>=ref:
            flags.append('check_masking_by_listening')
        # Other candidates are hints only. They may be the same drifting/sideband line.
        a=marked_hz.searchsorted(l,side='right')
        b=marked_hz.searchsorted(h,side='left')
        if b>a+1:
            row['neighbor_count']=int(b-a-1)
            row['nearby_Hz_first_10']=[round(float(x),4) for x in marked_hz[a:min(a+11,b)] if x!=f][:10]
            flags.append('multiple_targets_or_peaks_in_band')
    return dict(kind='SCREEN ONLY',notes=global_notes,metadata=meta,
             fft_A_band_Hz=[20.,hi],fft_A_band_dB=broadband,
             fft_A_delta_vs_louder_off_dB=broadband['on']-max(broadband['before'],broadband['after']),
             rpm_half_span=rpm_half_span,review=rows)
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('folder',type=Path,help='Output folder of benchtest.spectrum')
    arg.add_argument('--tone',type=float,action='append',default=[])
    arg.add_argument('--orders',type=int,default=10)
    arg.add_argument('--rpm-half-span',type=float,default=0.)
    arg.add_argument('--no-peaks',action='store_true')
    args=arg.parse_args()
    print(json.dumps(inspect(args.folder,args.tone,args.orders,args.rpm_half_span,
                             not args.no_peaks),indent=2,allow_nan=False))
