# -*- coding: utf-8 -*-
"""Predeclared exploratory PSD features by actual physical electrodes.
Requires the V19.1 per-stage ADC QC result. Rejected channels get no PSD.
POWER COUNTS**2: microvolt calibration is not asserted.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scipy.signal import welch, detrend
from scipy.integrate import trapezoid

BANDS={'theta':(4,8),'alpha':(8,13),'beta':(13,30)}
TOTAL=(1,40)


def collect_features(raw, qc_report, physical_channels, fs=250):
    raw=np.asarray(raw)
    rows=[]
    names=list(physical_channels)
    for item in qc_report.get('stages',[]):
        stage_decision=item['qc']['decision']
        if not item.get('analyze',False):continue
        a=int(item['start_frame']);b=int(item['end_frame'])
        segment=raw[a:b]
        if len(segment)<max(fs*8,2*fs):continue
        if len(segment.shape)!=2 or segment.shape[1]!=16:continue
        stage_code=str(item.get('code') or '')
        channel_qc={x['channel_index']:x for x in item['qc'].get('channels',[])}
        for ch,name in enumerate(names):
            if channel_qc.get(ch,{}).get('decision')=='REJECT':continue
            x=detrend(segment[:,ch].astype(np.float64),type='linear')
            f,psd=welch(x,fs=fs,nperseg=min(len(x),fs*4),noverlap=min(len(x)//2,fs*2))
            total_mask=(f>=TOTAL[0])&(f<TOTAL[1]);total=float(trapezoid(psd[total_mask],f[total_mask]))
            if not np.isfinite(total) or total<=1e-20:continue
            out=dict(phase=stage_code,channel_index=ch,physical_electrode=name,
                     stage_qc=stage_decision,channel_qc=channel_qc[ch]['decision'],
                     frames=len(segment),power_unit='ADC_counts_squared_not_uV2',
                     relative_power_denominator='1to40_Hz')
            for band,(lo,hi) in BANDS.items():
                mask=(f>=lo)&(f<hi)
                ab=float(trapezoid(psd[mask],f[mask]))
                out[band+'_power_counts2']=ab
                out[band+'_relative_power']=ab/total
            out['theta_beta_ratio']=out['theta_power_counts2']/max(1e-20,out['beta_power_counts2'])
            rows.append(out)
    # Contrasts are defined only when both phases were not rejected at the
    # whole-stage level: do not cherry pick a good channel from a bad run.
    good={r['phase']:r['stage_qc'] in ('PASS','WARN') for r in rows}
    contrasts=[]
    candidates=[('digit_active_minus_passive','FOCUS','PASSIVE_DIGITS'),
                ('digit_active_minus_relax','FOCUS','RELAX')]
    def phase_feat(code,ch,attr):
        v=[z[attr] for z in rows if z['phase']==code and z['physical_electrode']==ch]
        return v[0] if len(v)==1 else None
    for label,active,control in candidates:
        if not (good.get(active,False) and good.get(control,False)):
            contrasts.append({'contrast':label,'valid_for_exploration':False,'reason':'QC_FAILED_OR_PHASE_MISSING'});continue
        for ch,band in [('Fz','theta'),('O1','alpha'),('O2','alpha')]:
            metric=band+'_relative_power'
            va=phase_feat(active,ch,metric);vc=phase_feat(control,ch,metric)
            if va is None or vc is None:continue
            contrasts.append({'contrast':label,'physical_electrode':ch,'metric':metric,
                              'active':va,'control':vc,'delta_fraction':va-vc,
                              'delta_percentage_points':100*(va-vc),'valid_for_exploration':True,
                              'interpretation':'Task-associated exploratory contrast; NOT proof of attention.'})
    return {'schema':'v191_declared_features_v1',
            'warnings':['ADC counts power not calibrated to uV2',
                        'No EOG/EMG removal, notch, physical display-onset confirmation or clinical validation',
                        'Features from rejected channels excluded; contrasts require nonrejected whole-stage QC'],
            'features':rows,'contrasts':contrasts}


def write_features(folder,features):
    folder=Path(folder)
    (folder/'research_features_v191.json').write_text(json.dumps(features,ensure_ascii=False,indent=2,default=float),encoding='utf8')
    data=features['features']
    if data:
        fields=list(data[0])
        with (folder/'research_features_v191.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    (folder/'research_contrasts_v191.json').write_text(json.dumps(features['contrasts'],ensure_ascii=False,indent=2),encoding='utf8')
