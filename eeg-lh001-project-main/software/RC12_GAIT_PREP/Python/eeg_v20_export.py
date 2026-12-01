"""Offline work only: no Tk calls, no sockets, no live mutable app objects."""
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import json
import os
import traceback
import zipfile
import numpy as np
from eeg_v191_qc import evaluate_session, write_qc_files
from eeg_v191_features import collect_features, write_features
from eeg_v20_transport import CHANNELS, FS
from eeg_link_review import transport_phase_review

def write_json(path, data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
    os.replace(tmp,path)

def decode52(path):
    raw=np.fromfile(path,dtype=np.uint8)
    if len(raw)%52:raise ValueError('raw_eeg.bin尾帧不完整')
    rows=raw.reshape(-1,52)
    if len(rows) and not np.all((rows[:,0]==171)&(rows[:,1]==205)&(rows[:,50]==220)&(rows[:,51]==186)):
        raise ValueError('raw_eeg.bin帧边界损坏')
    b=rows[:,2:50].reshape(-1,16,3).astype(np.int32)
    v=b[:,:,0]|b[:,:,1]<<8|b[:,:,2]<<16
    return (v ^ (1<<23))-(1<<23)

def timing_report(folder, n, simulated=False):
    folder=Path(folder)
    if simulated:
        return dict(decision='SIMULATION_ONLY',spectral_timing_usable=True,fs_hz=FS,frames=n),np.arange(n)/FS
    dtype=np.dtype({'names':['seq','start','end','flags','code'],
        'formats':['<u4','<u8','<u8','<u4',('<i4',(16,))],
        'offsets':[4,8,16,24,64],'itemsize':132})
    file=folder/'raw_eg23.bin'
    if not file.exists() or file.stat().st_size%132:raise ValueError('缺少完整原始EG23帧')
    r=np.fromfile(file,dtype=dtype)
    if len(r)!=n:raise ValueError('两个原始文件帧数不一致')
    rec=json.loads((folder/'transport_record.json').read_text(encoding='utf-8'))
    dt=np.diff(r['start'].astype(np.int64))/1e6
    step=(np.diff(r['seq'].astype(np.int64)) & 0xffffffff)
    gaps=int(np.sum(np.maximum(0,step-1)))
    fps=(n-1)/(float(r['start'][-1]-r['start'][0])/1e6) if n>1 and r['start'][-1]>r['start'][0] else 0
    period=1/FS
    p99=float(np.percentile(dt,99)) if len(dt) else None
    overruns=float(np.mean((r['flags']&1)!=0)) if n else 1
    # Variable receive delay also matters: no lost frames does not imply that
    # PC task markers align with recently acquired EEG. This estimate includes
    # clock drift and is deliberately not called calibrated one-way latency.
    with (folder/'sample_timestamps.csv').open(encoding='utf-8',newline='') as fp:
        rows=csv.reader(fp);next(rows)
        arrivals=np.fromiter((int(row[4])/1000 for row in rows),dtype=np.float64)
    if len(arrivals)!=n:raise ValueError('接收时间记录与原始帧数不同')
    offset=arrivals-r['start'].astype(np.float64)
    excess=(offset-offset.min())/1000 if n else np.array([])
    excess_max=float(excess.max()) if n else None
    tests={'has_data':n>=FS*2,'target_rate_within_1pct':abs(fps-FS)<=FS*.01,
        'zero_missing_frames':bool(np.all(step==1)),'monotonic_time':bool(np.all(dt>0)),
        'interval_p99_within_10pct':p99 is not None and p99<=period*1.1,
        'scan_overrun_le_0_1pct':overruns<=.001,
        'no_prior_conversion_failure':not bool(np.any(r['flags']&8)),
        'receiver_counters_clean':not any(rec.get('counter_delta',{}).values()),
        'disk_clean':not rec.get('error') and rec.get('written_frames')==n,
        'relative_receive_delay_le_100ms':excess_max is not None and excess_max<=100,
        'raw_views_equal':bool(np.array_equal(r['code'],decode52(folder/'raw_eeg.bin')))}
    good=all(tests.values())
    report=dict(decision='PASS' if good else 'REJECT',spectral_timing_usable=good,
        fs_hz=FS,received_hz=fps,frames=n,sequence_gaps=gaps,p99_interval_ms=p99*1000 if p99 else None,
        scan_overrun_fraction=overruns,checks=tests,
        max_relative_receive_delay_ms=excess_max,
        receive_delay_note='Excess over minimum host-arrival minus device-start offset; includes clock drift, not calibrated absolute latency.',
        rld_drive_enabled=rec.get('status_before',{}).get('rld_drive_enabled'),
        gain=rec.get('status_before',{}).get('afe_pga_gain'),
        limitation='Device timing is audited; host stimulus dispatch is not physical onset or clock synchronization.')
    t=(r['start'].astype(np.int64)-int(r['start'][0]))/1e6 if n else np.array([])
    return report,t

def archive(folder):
    folder=Path(folder);dst=Path(str(folder)+'.zip');tmp=Path(str(dst)+'.tmp')
    files=[p for p in sorted(folder.rglob('*')) if p.is_file() and not p.name.endswith('.tmp') and p.name!='session_manifest.json']
    write_json(folder/'session_manifest.json',dict(files=[dict(name=str(p.relative_to(folder)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]))
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in files+[folder/'session_manifest.json']:z.write(p,p.relative_to(folder))
    os.replace(tmp,dst);return str(dst)

def export_session(job):
    progress=job.get('progress',lambda stage:None)
    progress('封存原始帧与时间戳')
    folder=Path(job['folder']);plugin=job['plugin'];events=job['events'];sim=job['source']=='SIMULATED'
    (folder/'DATA_SOURCE.txt').write_text(job['source']+'\n'+
        ('模拟数据，不是实际脑电。' if sim else '离体设备记录，不是人体研究数据。' if job['source']=='DEVICE_BENCH' else '实际设备记录，质量与硬件验收须另行核实。')+
        '\n以本文件和metadata/host_summary的来源字段为准；旧插件的REAL字样只区分是否由软件生成。\n',encoding='utf-8')
    recinfo=job['recorder'].stop_recording()
    if sim:job['recorder'].stop()
    progress('核对原始帧和实际采样率')
    data=decode52(folder/'raw_eeg.bin');n=len(data)
    timing,t=timing_report(folder,n,sim);write_json(folder/'transport_qc.json',timing)
    review=transport_phase_review(folder,events) if not sim else {'affected_phases':[], 'windows':[]}
    write_json(folder/'transport_phase_review.json',review)
    affected=set(review['affected_phases'])
    channels=list(job.get('channels') or CHANNELS)
    meta_path=folder/'metadata.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        channels=list(meta.get('actual_channel_names') or meta.get('physical_channels') or meta.get('channels') or channels)
        if len(channels)!=16 or len(set(channels))!=16:raise ValueError('会话通道映射无效')
        meta.update(source=job['source'],verified_source_mode=job['source'],nominal_fs_hz=FS,
            measured_fs_hz=timing.get('received_hz'),fs_hz_semantics='nominal target; see measured_fs_hz and actual per-frame timestamps',
            human_safety_clearance_from_software=False)
        write_json(meta_path,meta)
    # ADC duration screens use actual rate; the 250 Hz timing gate stays unchanged.
    actual_fs=FS if sim else timing.get('received_hz') or FS
    qc=evaluate_session(data,events,actual_fs,channels)
    qc['qc_duration_rate_hz']=actual_fs;write_qc_files(folder,qc)
    progress('保存阶段标签和刺激记录')
    stimulus_checks=[]
    for e in events:
        expected=[x for x in e.get('timeline',[]) if x.get('payload',{}).get('stim_index') is not None]
        if not expected:continue
        seen=[x for x in job['presentation'] if x.get('phase_code')==e.get('code') and x.get('stim_index') is not None]
        expected_ids=[x['payload']['stim_index'] for x in expected]
        actual_ids=[x['stim_index'] for x in seen]
        late=max((x.get('dispatch_lateness_ms') or 0 for x in seen),default=0)
        stimulus_checks.append(dict(phase=e['code'],expected=len(expected_ids),presented=len(actual_ids),
            ordered_ids_match=expected_ids==actual_ids,max_dispatch_lateness_ms=late,
            usable=expected_ids==actual_ids and late<=100))
    stimulus_ok=all(x['usable'] for x in stimulus_checks)
    write_json(folder/'stimulus_qc.json',dict(checks=stimulus_checks,software_dispatch_usable=stimulus_ok,
        physical_onset_verified=False,missing_expected_timelines=not bool(stimulus_checks)))
    valid=not affected and timing['spectral_timing_usable'] and qc['overall_engineering_decision'] not in ('REJECT','NOT_EVALUABLE') and stimulus_ok
    phase=np.full(n,'UNLABELED',dtype=object);label=np.full(n,'exclude',dtype=object)
    for e in events:
        a=max(0,int(e.get('start_frame',0)));b=min(n,int(e.get('end_frame') if e.get('end_frame') is not None else n))
        phase[a:b]=e['code'];label[a:b]=e.get('model_label',e['code']) if e.get('analyze') and e['code'] not in affected else 'exclude'
    with (folder/'labeled_eeg.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(['sample_index','device_frame_time_s','phase','model_label']+[f'CH{i}_{x}' for i,x in enumerate(channels)])
        for i,row in enumerate(data):w.writerow([i,f'{t[i]:.6f}',phase[i],label[i],*map(int,row)])
    result={};error=''
    progress('核算任务结果')
    # CPT analyzer exports behavior only; preserve it even when EEG is rejected.
    behavior_only=plugin['info']['id'].startswith('music_attention')
    if (valid or behavior_only) and not job['aborted']:
        try:
            if valid:write_features(folder,collect_features(data,qc,channels,FS))
            ctx=SimpleNamespace(session_dir=folder,base_dir=folder.parent,fs=FS,channel_names=channels,
                is_simulation=sim,app=SimpleNamespace(extra_markers=job['markers'],presentation_log=job['presentation']))
            fn=getattr(plugin['module'],'analyze',None)
            if fn:result=fn(ctx,data,events,FS,channels) or {}
        except Exception:
            error=traceback.format_exc();(folder/'analysis_error.txt').write_text(error,encoding='utf-8')
    status=('ABORTED' if job['aborted'] else 'RECORD_ERROR' if recinfo.get('error') else
            'ANALYSIS_FAILED' if error else 'COMPLETED' if valid else 'COMPLETED_QC_REJECTED')
    summary=dict(platform='V20',plugin=plugin['info'],data_source=job['source'],status=status,channels=channels,
        reason=job['reason'],frames=n,duration_s=float(t[-1]+1/actual_fs) if n else 0,
        transport=timing,adc_qc=qc['overall_engineering_decision'],plugin_result=result,
        stimulus_dispatch_usable=stimulus_ok,
        record_error=recinfo.get('error',''),analysis_error=error,
        spectral_analysis='COMPUTED' if valid and not job['aborted'] and not error else 'SKIPPED',
        human_safety_clearance_from_software=False,
        record_integrity='PASS' if not recinfo.get('error') and recinfo.get('written_frames',n)==n else 'ERROR',
        sample_rate_requirement='PASS' if timing.get('checks',{}).get('target_rate_within_1pct') else 'SIMULATION' if sim else 'NOT_MET',
        transport_affected_phases=sorted(affected),
        behavioral_logs='Saved independently in behavior_runtime.json; missing responses are not fabricated')
    write_json(folder/'host_summary.json',summary)
    progress('压缩ZIP（原始数据已经封存）')
    return dict(summary=summary,zip=archive(folder),folder=str(folder))
