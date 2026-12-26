#!/usr/bin/env python3
"""Synthetic-only fixture and cross-checks. Provide --project for optional read-only integration."""
import sys
sys.dont_write_bytecode=True
import argparse, csv, json, math, tempfile, wave, itertools
from pathlib import Path
import numpy as np
from scipy.stats import binom
import design_check as design
import spectrum_check as spec

def approx(x,y,tol=1e-8):
    if not abs(x-y) <= tol:
        raise AssertionError((x,y,tol))

def fixture(path, hz=1000, spl=7., dt=1.):
    """Synthetic idealized mean-square spectra, no recording and no electronics."""
    path.mkdir()
    fs=48000; length=int(fs*dt); freq=np.arange(length//2+1)/dt
    df=1./dt; scale=2.
    gain=spec.a_power(freq)
    noise=np.ones_like(freq)
    noise[0]=noise[-1]=0.
    noise*=design.lin(25)/spec.integ(noise*gain,df,20,20000)
    tone=noise.copy()
    idx=round(hz/df)
    assert abs(idx*df-hz)<1.e-9
    tone[idx-1:idx+2]+=design.lin(spl)*np.array([1,4,1])/6.
    amp=(spec.P0/scale)**2
    np.savez_compressed(path/'spectra.npz',frequency_Hz=freq,before=noise*amp,
                        after=noise*amp,on=tone*amp,on_sd=np.zeros_like(tone))
    meta={'rate_Hz':fs,'used_channel':1,'bin_Hz':df,'duration_s':[120.]*3,
        'windows':[int(240/dt)-1]*3,'peak_sample':[.001]*3,'flat_recording_assumed':True,
        'rpm':1500 if hz==1000 else 500,'blades':8 if hz==1000 else 9,
        'blade_pass_Hz':200. if hz==1000 else 75.,'pa_per_unit':scale,'candidates':1,
        'note':'SYNTHETIC ONLY. Idealized white background plus one bin-centred Hann line. '
        'No physical measurements. Time statistics, peaks and counts are dummy values.'}
    (path/'analysis.json').write_text(json.dumps(meta,indent=2)+'\n')
    (path/'peaks.csv').write_text('peak_Hz\n'+str(hz)+'\n')

def one(report,f):
    return next(v for v in report['review'] if v['bin_Hz']==f)

def independent(tmp):
    # A curve, IEC nominal points to ordinary rounding.
    for i,db in ((-5,-39.4),(-4,-26.2),(-3,-16.1),(0,0),(1,1.2),(2,1.),(3,-1.1)):
        hz=1000*10**(.3*i)
        approx(spec.db(spec.a_power(hz)),db,.08)
    assert spec.db(spec.a_power(np.arange(20000)).max())<1.28
    result=design.generate()
    profiles=result['sector']['profiles']
    for x in profiles:
        e=x['e_dB']; cap=result['sector']['sector']; b=x['cap_and_contrast_off_max_dBA']
        approx(design.db_sub(b+6+3*e,b-e),cap)
    a=tmp/'white'
    fixture(a)
    report=spec.inspect(a,orders=5)
    row=one(report,1000)
    approx(report['fft_A_band_dB']['on'],design.add(25,7),1e-6)
    approx(row['one_line_est_dBSPL'],7.)
    assert row['PR_dB']<9 and 'check_masking_by_listening' in row['effects_to_review']
    b=tmp/'quarter'
    fixture(b,dt=4.)
    ref=one(spec.inspect(b),1000)
    approx(ref['one_line_est_dBSPL'],row['one_line_est_dBSPL'])
    approx(ref['approx_tone_minus_mask_dB'],row['approx_tone_minus_mask_dB'],1e-6)
    c=tmp/'low'
    fixture(c,hz=75,spl=28)
    low=one(spec.inspect(c),75)
    assert low['PR_dB'] is None and 'spacing_not_below_1percent' in low['effects_to_review']
    # Band expansion when RPM is not steady must not be interpreted as a single tone.
    uncertain=one(spec.inspect(b,rpm_half_span=30),1000)
    assert 'band_more_than_15percent_of_critical' in uncertain['effects_to_review']
    # Reject missing calibration.
    m=json.loads((c/'analysis.json').read_text())
    m['pa_per_unit']=None
    (c/'analysis.json').write_text(json.dumps(m))
    try: spec.inspect(c)
    except ValueError as err: assert 'Pa/unit' in str(err)
    else: raise AssertionError('uncalibrated input accepted')
    # Exact enumeration check of joint bias filter with a small toy experiment.
    n=7
    test=design.exact(n,threshold=.9,alpha=.2)
    ys=tuple(itertools.product((1,2),repeat=n))
    valid=0
    ok=[(binom.sf(k-1,n,.5)>.2 and binom.cdf(k,n,.5)>.2 and
                binom.cdf(k,n,.9)<.2) for k in range(n+1)]
    center=[2*binom.cdf(min(i,n-i),n,.5)>.2 for i in range(n+1)]
    for key in ys:
        for response in ys:
            k=sum(i==j for i,j in zip(key,response))
            if not ok[k]: continue
            if not (center[key.count(1)] and center[response.count(1)]): continue
            valid+=1
    approx(valid/len(ys)**2,test['rates']['0.50000']['support_after_bias'])
    return dict(kind='SYNTHETIC CHECKS, NO PHYSICAL MEASUREMENTS', idealized_1kHz=report,low75=low)

def integration(project,tmp):
    sys.path.insert(0,str(Path(project).resolve()))
    from benchtest import sound, listening, spectrum
    d=design.sector()
    assert Path(sound.__file__).resolve().is_relative_to(Path(project).resolve())
    b=sound.budget()
    approx(b['one_dBA'],d['sector'])
    approx(b['measured_off_max_6dB'],d['profiles'][0]['cap_and_contrast_off_max_dBA'])
    for profile in d['profiles'][1:]:
        B=profile['cap_and_contrast_off_max_dBA']; e=profile['e_dB']
        est=sound.bracket(B,B,[B+6+2*e]*2,e,-2)
        approx(est['source_high_dBA'],b['one_dBA'])
        T=25+profile['whole_at_F6_5']['max_observed_delta']
        approx(sound.bracket(25.,25.,[T,T],e,6.5)['room_rise_upper_dB'],1.)
    for n in (40,80,120):
        ref=design.exact(n)
        cov=listening.design(n)
        assert ref['support']==cov['range_to_support_limit']
        approx(ref['rates']['0.50000']['support'],cov['support_if_guessing'])
        approx(ref['rates']['0.60000']['support'],cov['support_if_60pct'])
        approx(ref['rates']['0.75000']['detectable'],cov['detectable_if_75pct'])
        for k in range(n+1):
            ev=listening.evaluate(k,n)
            approx(ev['upper_one_sided'],design.upper_bound(k,n),1e-11)
            for key,tag in [('reversal','check_reversal'),('support','below_chosen_threshold'),
                           ('detectable','detectable'),('unresolved','unresolved')]:
                if ref[key] and ref[key][0]<=k<=ref[key][1]:
                    assert ev['flag']==tag
    # Real serialization path. Numerical pressure generated inside this temporary directory.
    fs=48000; length=fs*10; t=np.arange(length,dtype=float)/fs
    rng=np.random.default_rng(924510)
    scale=2.; f=1000.
    # Total white band expected = 25 dBA for 20..20k, plus a 7 dB SPL tone in ON.
    A=spec.a_power(np.arange(24001))
    std=spec.P0*math.sqrt(design.lin(25.)*24000/spec.integ(A,1.,20.,20000.))
    wav=[]
    for j in range(3):
        x=rng.normal(0.,std,length)
        if j==1: x+=math.sqrt(2.*design.lin(7.))*spec.P0*np.sin(2*np.pi*f*t)
        y=np.rint(x/scale*2**31).astype('<i4')
        wav.append(tmp/f'synthetic{j}.wav')
        with wave.open(str(wav[-1]),'wb') as out:
            out.setparams((1,4,fs,length,'NONE','not compressed')); out.writeframes(y.tobytes())
    dest=tmp/'serialized'
    spectrum.run(*wav,1500,8,dest,seconds=1.,pa_per_unit=scale)
    report=spec.inspect(dest,orders=5)
    match=one(report,1000)
    assert 'candidate' in [i[0] for i in match['requested']]
    approx(match['one_line_est_dBSPL'],7.,.4)
    with (dest/'peaks.csv').open(encoding='utf-8-sig') as f:
        line=next(r for r in csv.DictReader(f) if float(r['peak_Hz'])==1000.)
        approx(match['PR_dB'],float(line['raw_PR_dB']))
        approx(match['bins_dBSPL']['on'],float(line['bins_dB_SPL']))
    return {'status':'passed numeric budget formulas, 243 binomial decisions, WAV to NPZ to review',
            'synthetic_real_serialization':match, 'fft_A_band_dB': report['fft_A_band_dB']}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path)
    p.add_argument('--example',type=Path,help='Save idealized synthetic fixture in a new folder')
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as name:
        tmp=Path(name)
        out=independent(tmp)
        if args.project: out['integration']=integration(args.project,tmp)
    if args.example: fixture(args.example)
    print(json.dumps(out,allow_nan=False,indent=2))
