"""Independent CRC, real-timestamp rate and sequence-locked artifact audit."""
from pathlib import Path
import csv,json,html,zlib
import numpy as np
from scipy.signal import detrend,welch
from eeg_timing_control import same_config,PROFILES
from eeg_rate_acceptance import evaluate

CHANNELS=['Fp1','F3','F7','C3','T7','P3','O1','Fz','Fp2','F4','F8','C4','T8','P4','O2','Cz']
DTYPE=np.dtype({'names':['magic','seq','start','end','flags','offset','code','crc'],
 'formats':['S4','<u4','<u8','<u8','<u4',('<u4',8),('<i4',16),'<u4'],
 'offsets':[0,4,8,16,24,32,64,128],'itemsize':132})

def read_raw(path):
    raw=Path(path).read_bytes()
    if not raw or len(raw)%132:raise ValueError('原始帧为空或有不完整尾帧')
    r=np.frombuffer(raw,dtype=DTYPE)
    if not np.all(r['magic']==b'EG23'):raise ValueError('原始帧头损坏')
    if any(zlib.crc32(raw[i:i+128])&0xffffffff!=int(r['crc'][i//132]) for i in range(0,len(raw),132)):
        raise ValueError('原始文件 CRC 校验失败')
    if np.any(r['end']<r['start']) or np.any((r['code']<-(1<<23))|(r['code']>=(1<<23))):
        raise ValueError('原始帧字段越界')
    return r

def fold_cycles(r,period,gain):
    """Raw codes, no interpolation. Only complete consecutive cycles, remove each cycle's linear drift."""
    seq=r['seq'].astype(np.int64);codes=r['code'].astype(float)*2.5e6/(gain*8388607)
    blocks=[];jumps=[];intervals=[]
    for j in np.flatnonzero(seq%period==0):
        if j+period>len(seq) or j==0:continue
        if not np.all((np.diff(seq[j-1:j+period])&0xffffffff)==1):continue
        blocks.append(detrend(codes[j:j+period],axis=0,type='linear'))
        jumps.append(codes[j]-codes[j-1]);intervals.append(int(r['start'][j])-int(r['start'][j-1]))
    if len(blocks)<20:return dict(period_frames=period,cycles=len(blocks),usable=False,reason='少于20个完整周期')
    mean=np.mean(blocks,axis=0);median=np.median(blocks,axis=0)
    return dict(period_frames=period,cycles=len(blocks),usable=True,
      mean_waveform_uv=mean.tolist(),median_waveform_uv=median.tolist(),
      mean_ptp_uv=np.ptp(mean,axis=0).tolist(),median_ptp_uv=np.ptp(median,axis=0).tolist(),
      median_ptp_across_channels_uv=float(np.median(np.ptp(median,axis=0))),
      boundary_step_median_uv=np.median(jumps,axis=0).tolist(),
      boundary_interval_median_us=float(np.median(intervals)),
      note='按序号折叠的探索性指标；周期内去线性漂移；不能独立证明硬件根因或生理信号保真。')

def stage_analysis(r,item,transport):
    out={k:item[k] for k in ('name','profile','seconds','start_us','end_us')}
    rr=r[(r['start']>=item['start_us'])&(r['start']<item['end_us'])]
    issues=[];before=item['before'];after=item.get('after',{})
    if len(rr)<1024:return dict(out,issues=['有效完整样本不足1024帧'],rate_pass=False)
    seq=rr['seq'].astype(np.int64);times=rr['start'].astype(np.int64);dt=np.diff(times)
    steps=np.diff(seq)&0xffffffff
    backwards=int(np.sum((steps>0x80000000)|(dt<=0)));duplicates=int(np.sum(steps==0))
    gaps=int(np.sum(steps[(steps>1)&(steps<0x80000000)]-1))
    hz=(len(rr)-1)*1e6/(times[-1]-times[0]) if times[-1]>times[0] else 0.
    flags=rr['flags'];near=np.sum(np.abs(rr['code'].astype(np.int64))>=.95*8388607,axis=0)
    states=dict(on=int(np.sum((flags&16)!=0)),off=int(np.sum((flags&16)==0)),fault=int(np.sum((flags&32)!=0)))
    if not same_config(before,after):issues.append('启动编号或固定采集配置变化/缺失')
    if before.get('timing_profile')!=item['profile'] or after.get('timing_profile')!=item['profile']:
        issues.append('段前后调度模式不符')
    if before.get('timing_applied_id')!=after.get('timing_applied_id') or before.get('timing_client_token')!=after.get('timing_client_token'):
        issues.append('阶段内有其他调度请求')
    if np.any(((flags>>8)&3)!=item['profile']):issues.append('逐帧调度模式混入其他模式')
    if gaps or backwards or duplicates:issues.append('本段存在缺帧、重复或时间倒退')
    if states['on'] or states['fault'] or np.any(flags&8):issues.append('出现 RLD 开启/故障或此前转换失败标志')
    if times[0]-item['start_us']>100000 or item['end_us']-times[-1]>100000:issues.append('阶段边界覆盖不完整')
    if any(transport.get(k,0) for k in ('crc_errors','resync_bytes','invalid_frames')) or transport.get('error'):
        issues.append('整段传输出现异常，分段效果不作归因')
    mini=dict(frames=len(rr),finish_reason='DURATION' if 'after' in item else 'ABORTED',error='',
       near_rail_counts=near.tolist(),sequence_gaps=gaps,duplicates=duplicates,backwards=backwards,
       segments=[dict(first_us=int(times[0]),last_us=int(times[-1]),device_hz=float(hz))])
    rate=evaluate(mini,[dict(status=before),dict(status=after)],dt.tolist(),states,item['seconds'])
    overrun=float(np.mean((flags&1)!=0))
    if overrun>.001:rate['reasons'].append('超过4ms扫描预算的帧比例大于0.1%')
    rate['pass_rate_and_transport']=not rate['reasons'] and not issues
    out.update(frames=len(rr),device_hz=float(hz),issues=issues,rate_pass=rate['pass_rate_and_transport'],rate=rate,
      scan_overrun_fraction=overrun,scan_mean_us=float(np.mean(rr['end']-rr['start'])),
      frame_interval_p99_us=float(np.percentile(dt,99)),
      after_yield_frames=int(np.sum((flags&1024)!=0)),near_rail_fraction=(near/len(rr)).tolist())
    stable=not issues and np.all(dt>0) and np.max(dt)<2.5*np.median(dt) and np.max(near/len(rr))<=.001
    out['artifact_analysis_usable']=bool(stable)
    if not stable:
        out['artifact_note']='完整性/时序缺口/饱和条件不足，仍保留原始数据；不比较干扰强弱。';return out
    trimmed=rr[(rr['start']>=times[0]+2_000_000)&(rr['start']<=times[-1]-2_000_000)]
    out['folds']={str(period):fold_cycles(trimmed,period,before['afe_pga_gain']) for period in (64,128)}
    # Real per-slot timestamps, temporary interpolation for exploratory spectrum only.
    t=trimmed['start'].astype(float);t=(t-t[0])/1e6;off=trimmed['offset']/1e6
    if np.any(np.diff(t[:,None]+off,axis=0)<=0):
        out['artifact_analysis_usable']=False;out['artifact_note']='槽位时间戳不递增';return out
    grid=np.arange(float(np.max(off[0])),float(np.min(t[-1]+off[-1])),1/hz)
    scale=2.5e6/(before['afe_pga_gain']*8388607)
    y=np.column_stack([np.interp(grid,t+off[:,ch%8],trimmed['code'][:,ch]*scale) for ch in range(16)])
    freq,psd=welch(y,fs=hz,nperseg=min(round(hz*4),len(y)),window='hann',detrend='constant',axis=0)
    out['frequency_hz']=freq.tolist();out['median_psd_uv2_per_hz']=np.median(psd,axis=1).tolist()
    out['nominal_voltage_note']='标称2.5V/PGA换算，未外部标定；无陷波、无重新参考；原始码未改变。'
    return out

def write_summary(folder,stages,transport,outcome):
    folder=Path(folder);rows=[]
    if (folder/'raw_eg23.bin').exists() and (folder/'raw_eg23.bin').stat().st_size:
        r=read_raw(folder/'raw_eg23.bin')
        for item in stages:
            if 'start_us' in item:rows.append(stage_analysis(r,item,transport))
    # A2 is a repeatability check, not an independent subject.
    baseline_drift=None;comparable=False
    if len(rows)==4 and all(x.get('artifact_analysis_usable') for x in rows):
        folds=[x['folds']['128'] for x in (rows[0],rows[3])]
        if all(x['usable'] for x in folds):
            a,b=[x['median_ptp_across_channels_uv'] for x in folds]
            if a>0 and b>0:baseline_drift=20*float(np.log10(b/a));comparable=abs(baseline_drift)<=3
    result=dict(schema='RC12_TIMING_DIAGNOSTIC_V1',outcome=outcome,transport=transport,stages=rows,
        baseline_fold_amplitude_drift_db=baseline_drift,baseline_repeatability_within_3db=comparable,
        complete=bool(outcome.get('complete') and len(rows)==4 and outcome.get('restored') and not transport.get('error')),
        physiological_validation=False,notice='本报告区分完整性、真实采样率、重复干扰。没有人体脑电有效性自动PASS；不根据单一指标自动选最快配置。')
    (folder/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['RC12 采样调度与周期干扰对照',
      f"场景：{outcome.get('source')}；四段完成：{outcome.get('complete',False)}；已恢复起始模式：{outcome.get('restored',False)}",
      f"RLD关闭确认：{outcome.get('off_confirmed',False)}；错误：{outcome.get('error','')}",
      '所有速率来自真实设备时间戳。固定增益、SPI、MUX等待与ADC配置；本次只改变调度。','']
    table=[]
    for x in rows:
        hz=x.get('device_hz');fold=x.get('folds',{}).get('128',{});fold64=x.get('folds',{}).get('64',{})
        v128=fold.get('median_ptp_across_channels_uv');v64=fold64.get('median_ptp_across_channels_uv')
        vals=[x['name'],PROFILES[x['profile']],f'{hz:.3f}' if hz else '—', '通过' if x['rate_pass'] else '未通过',
              f'{v128:.2f}' if v128 is not None else '不可用',f'{v64:.2f}' if v64 is not None else '不可用', '; '.join(x['issues'])]
        table.append(vals);lines.append(' | '.join(vals))
        lines.extend(x.get('rate',{}).get('reasons',[]))
    lines+=['','表列：阶段 | 模式 | Hz | 249–251Hz与链路验收 | 128帧重复波峰峰值μV | 64帧重复波峰峰值μV | 问题',
      '重复波指标：每周期去线性漂移，按序号对齐取中位波形，再取16通道峰峰值中位数；不是全频噪声或脑电幅度。',
      f'首尾128帧基线幅度漂移：{baseline_drift} dB；≤3dB筛查：{comparable}。',
      '若干扰从128帧周期移动到64帧周期，且首尾基线稳定，支持调度相关性；仍需结合固定输入、频谱、幅度与原始波形确认。',
      'NOTIFY没有主动128/64帧暂停；若重复干扰下降，不等于已经达到250Hz或完成模拟信号保真验证。',
      '若首尾基线漂移、丢帧、饱和、配置变化，不能把阶段差异全归因于调度。',
      'RLD全程关闭，本次不评价RLD开关效果。真人静坐记录不用于判断Alpha、专注或运动意图。',
      '按停止按钮或通信中断时仍保留已经收到的原始数据；只将完整阶段纳入比较。']
    (folder/'结果说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    with (folder/'阶段汇总.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(['阶段','模式','真实Hz','速率链路','128帧重复波μV','64帧重复波μV','问题']);w.writerows(table)
    def plot(series,title):
        if not series:return ''
        # Small standalone SVG plotted from numerical results, no image dependencies.
        ys=[v for _,_,data in series for _,v in data];xs=[v for _,_,data in series for v,_ in data]
        lo,hi=min(ys),max(ys);hi=max(hi,lo+1e-9);xl,xh=min(xs),max(xs);xh=max(xh,xl+1)
        parts=[f'<h2>{html.escape(title)}</h2><svg viewBox="0 0 960 320" role="img"><rect x="0" y="0" width="960" height="320" fill="white"/>']
        for v in np.linspace(lo,hi,5):
            y=265-(v-lo)/(hi-lo)*230;parts.append(f'<path d="M65,{y:.2f} H930" stroke="#ddd"/><text x="60" y="{y:.2f}" text-anchor="end">{v:.1f}</text>')
        for v in np.linspace(xl,xh,6):parts.append(f'<text x="{65+(v-xl)/(xh-xl)*865:.2f}" y="290" text-anchor="middle">{v:.1f}</text>')
        for j,(name,color,data) in enumerate(series):
            points=' '.join(f'{65+(x-xl)/(xh-xl)*865:.2f},{265-(y-lo)/(hi-lo)*230:.2f}' for x,y in data)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5"/><text x="{65+j*215}" y="20" fill="{color}">{html.escape(name)}</text>')
        return ''.join(parts)+'</svg>'
    colors=['#526b7b','#ce703c','#298b69','#7d60a4'];spectra=[];foldseries=[]
    for x,c in zip(rows,colors):
        if 'frequency_hz' in x:
            spectra.append((x['name'],c,[(f,10*np.log10(max(p,1e-15))) for f,p in zip(x['frequency_hz'],x['median_psd_uv2_per_hz']) if 1<=f<=80]))
        ff=x.get('folds',{}).get('128',{})
        if ff.get('usable'):foldseries.append((x['name'],c,list(enumerate(np.median(ff['median_waveform_uv'],axis=1)))))
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RC12 调度测试报告</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 20px;color:#243645}svg{width:100%}svg text{font:12px sans-serif}p{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}</style><h1>RC12 调度与周期干扰对照</h1>'
    page+='<table><tr>'+''.join('<th>'+s+'</th>' for s in ['阶段','模式','Hz','速率链路','128帧μV','64帧μV','问题'])+'</tr>'
    page+=''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in table)+'</table>'
    page+=plot(spectra,'真实频率 Hz / 16通道中位功率谱 dB（标称μV²/Hz，无陷波）')
    page+=plot(foldseries,'序号模128 / 各通道中位折叠波形再跨通道取中位（μV）')
    page+=''.join('<p>'+html.escape(line)+'</p>' for line in lines)+'</html>'
    (folder/'report.html').write_text(page,encoding='utf-8')
    return result
