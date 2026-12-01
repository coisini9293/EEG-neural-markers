# -*- coding: utf-8 -*-
"""Nonclinical engineering artifact/QC annotations for 16x24-bit EEG.
Thresholds are configurable screening defaults, NOT medical validation.
No raw ADC samples are modified. Never call the summary a validated neuromarker.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

ADC_RAIL = 2 ** 23
QC_SETTINGS = {
    'rail_fraction': 0.95,
    'reject_fraction_per_channel_per_stage': 0.01,
    'warn_fraction_per_channel_per_stage': 0.001,
    'critical_rail_streak_s': 2.0,
    'reject_flatline_identical_fraction': 0.98,
    'min_analyzable_stage_s': 8.0,
}


def _longest_run(mask):
    if not len(mask): return 0
    boundaries = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return int(np.max(boundaries[1::2] - boundaries[::2])) if len(boundaries) else 0


def stage_qc(data, fs=250, channels=None, settings=None):
    cfg = {**QC_SETTINGS, **(settings or {})}
    arr=np.asarray(data)
    if arr.ndim != 2 or arr.shape[1] != 16:
        raise ValueError('Expected N x 16 signed ADC raw sample array')
    n=len(arr)
    names=channels or [f'CH{i}' for i in range(16)]
    if n == 0:
        return {'decision':'REJECT', 'frames':0, 'duration_s':0,
                'reason':['NO_RAW_EEG'], 'bad_channels':[], 'channels':[],
                'thresholds':cfg}
    near=np.abs(arr.astype(np.int64)) >= int(ADC_RAIL*cfg['rail_fraction'])
    bad=[]; rows=[]; severity='PASS'; reasons=[]
    for ch in range(16):
        mask=near[:,ch]
        frac=float(mask.mean())
        streak=_longest_run(mask)/float(fs)
        const_frac=float(np.mean(np.diff(arr[:,ch].astype(np.int64))==0)) if n>=2 else None
        decision=('REJECT' if frac >= cfg['reject_fraction_per_channel_per_stage'] or streak >= cfg['critical_rail_streak_s']
                         or (const_frac is not None and const_frac >= cfg['reject_flatline_identical_fraction'])
            else 'WARN' if frac >= cfg['warn_fraction_per_channel_per_stage'] else 'PASS')
        if decision=='REJECT': severity='REJECT'; bad.append(ch)
        elif decision=='WARN' and severity=='PASS': severity='WARN'
        rows.append({'channel_index':ch,'physical_channel':names[ch],
                'near_rail_fraction':round(frac,6),
                'longest_near_rail_s':round(streak,3),
                'consecutive_identical_fraction':round(const_frac,6) if const_frac is not None else None,
                'decision':decision})
    if (n / float(fs)) < cfg['min_analyzable_stage_s']:
        severity='REJECT'; reasons.append('TOO_SHORT_FOR_STAGE_QC')
    if bad: reasons.append('ADC_RAIL_STREAK_OR_FLATLINE')
    if not reasons and severity=='WARN': reasons.append('RAIL_WARNING')
    # CHECKS are deliberately limited to ADC rail/flatline and duration.
    # Human EEG artifacts and 50/60-Hz contamination require further review.
    return {'decision':severity,'frames':n,'duration_s':round(n/float(fs),3),
            'reason':reasons,'bad_channels':bad,'channels':rows,'thresholds':cfg,
            'interpretation':'Engineering rail/duration check only; not proof of valid human EEG.'}


def evaluate_session(data, events, fs=250, channels=None, settings=None):
    events=events or []
    output=[]
    for e in events:
        s=max(0, int(e.get('start_frame') or 0))
        end=e.get('end_frame')
        stop=min(len(data), int(end) if end is not None else len(data))
        if stop<s:stop=s
        item=stage_qc(data[s:stop],fs,channels,settings)
        output.append({'code':e.get('code'),'model_label':e.get('model_label'),
                       'analyze':bool(e.get('analyze',False)),
                       'start_frame':s,'end_frame':stop,'qc':item})
    tasks=[e for e in output if e['analyze']]
    if not tasks: decision='NOT_EVALUABLE'
    elif any(e['qc']['decision']=='REJECT' for e in tasks):decision='REJECT'
    elif any(e['qc']['decision']=='WARN' for e in tasks):decision='WARN'
    else:decision='ENGINEERING_PASS'
    # A PASS here is not permission to claim neurological or clinical validity.
    return {'schema_version':'eeg_v191_session_qc_v1',
            'overall_engineering_decision':decision,
            'total_frames':int(len(data)),
            'fs_hz':fs,
            'analyzable_stage_count':len(tasks),
            'rejected_stages':[e['code'] for e in tasks if e['qc']['decision']=='REJECT'],
            'quality_scope':'ADC-rail/duration engineering screen; no comprehensive EEG artifact or electrical safety check',
            'stages':output}


def write_qc_files(folder, report):
    folder=Path(folder)
    (folder/'session_qc_v191.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    fields=['code','analyze','decision','channel_index','physical_channel',
            'near_rail_fraction','longest_near_rail_s','consecutive_identical_fraction']
    with (folder/'session_qc_channels_v191.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for st in report['stages']:
            for ch in st['qc']['channels']:
                w.writerow({**{'code':st['code'],'analyze':st['analyze'],'decision':ch['decision']},
                            **ch})
