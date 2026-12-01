"""Raw-frame audit for RLD repeats, separated by acquisition profile."""
from pathlib import Path
import csv,html,json
import numpy as np
from scipy.signal import welch
from eeg_timing_analysis import read_raw,fold_cycles,CHANNELS
from eeg_timing_control import same_config,PROFILES
from eeg_rld_control import DEVICE_ERROR_KEYS
from eeg_rld_auto import summarize
from eeg_rate_acceptance import evaluate
from eeg_rld_analysis import psd_svg


def spectra(r,gain,mains):
    t=r['start'].astype(np.int64);dt=np.diff(t)
    if np.any(dt<=0) or np.max(dt)>2.5*np.median(dt):
        raise ValueError('时间倒退或长间隔，不跨缺口计算频谱')
    hz=(len(r)-1)*1e6/(t[-1]-t[0])
    if not 150<=hz<=300:raise ValueError('实际采样率超出150–300Hz分析范围')
    scale=2.5e6/(gain*8388607);channels=[];powers=[]
    for ch in range(16):
        times=(t-t[0]+r['offset'][:,ch%8].astype(np.int64))/1e6
        if np.any(np.diff(times)<=0):raise ValueError('槽位时标不递增')
        x=r['code'][:,ch].astype(float);grid=np.arange(times[0],times[-1],1/hz)
        y=np.interp(grid,times,x*scale)
        f,p=welch(y,fs=hz,nperseg=min(round(4*hz),len(y)),detrend='constant',scaling='density')
        df=f[1]-f[0]
        def band(lo,hi):return float(p[(f>=lo)&(f<=hi)].sum()*df)
        peak=band(mains-1,mains+1)
        neighbors=(band(mains-5,mains-3)+band(mains+3,mains+5))/2
        contrast=float(10*np.log10(peak/neighbors)) if peak>0 and neighbors>0 else None
        channels.append(dict(channel=ch,electrode=CHANNELS[ch],mean_uv_nominal=float(x.mean()*scale),
            std_uv_nominal=float(y.std()),peak_to_peak_uv_nominal=float(np.ptp(y)),
            near_rail_fraction=float(np.mean(np.abs(x)>=.95*8388607)),
            exact_rail_fraction=float(np.mean((x==8388607)|(x==-8388608))),
            mains_50_power_uv2=band(49,51),mains_60_power_uv2=band(59,61),
            band_1_40_power_uv2=band(1,40),tone_power_uv2=None,
            mains_to_neighbor_db=contrast,raw_code_std=float(x.std())))
        powers.append(p)
    return dict(device_hz=float(hz),max_interval_over_median=float(np.max(dt)/np.median(dt)),
        channels=channels,psd_frequency_hz=f.tolist(),median_psd_uv2_per_hz=np.median(powers,axis=0).tolist(),
        voltage_scale='nominal VREF=2.5V; no notch; not externally calibrated')


def audit_stage(r,item,transport,mains):
    rr=r[(r['start']>=item['start_us'])&(r['start']<item['end_us'])]
    out=dict(item,frame_count=len(rr),issues=[]);issues=out['issues']
    before=item['before'];after=item.get('after',{})
    if not same_config(before,after):issues.append('配置或启动编号改变，或缺少段末读回')
    for k in ('timing_applied_id','timing_client_token','control_applied_id','control_client_token'):
        if k not in before or before.get(k)!=after.get(k):issues.append('段内控制命令被改变或缺失：'+k)
    if any(k not in before or k not in after or before[k]!=after[k] for k in DEVICE_ERROR_KEYS):
        issues.append('设备错误计数增加或缺失')
    for s in (before,after):
        if s.get('timing_profile')!=item['profile'] or s.get('timing_requested_id')!=s.get('timing_applied_id'):
            issues.append('调度模式读回不符')
        if (s.get('rld_drive_enabled') is not item['rld_on'] or s.get('rld_requested_on') is not item['rld_on']
                or s.get('rld_fault') or s.get('rld_head_readback',-1)&15!=(5 if item['rld_on'] else 1)
                or s.get('control_requested_id')!=s.get('control_applied_id')):
            issues.append('RLD状态读回不符')
    if any(transport.get(k,0) for k in ('crc_errors','resync_bytes','invalid_frames','sequence_gaps','duplicates','backwards')) or transport.get('error'):
        issues.append('整段传输出现异常，不作完整实验效果归因')
    if len(rr)<1024:
        issues.append('有效帧不足1024');return out
    t=rr['start'].astype(np.int64);dt=np.diff(t);steps=np.diff(rr['seq'].astype(np.int64))&0xffffffff
    if np.any(steps!=1) or np.any(dt<=0):issues.append('帧序号或时间不连续')
    if t[0]-item['start_us']>100000 or item['end_us']-t[-1]>100000:issues.append('分析窗口覆盖不完整')
    if np.any(((rr['flags']>>8)&3)!=item['profile']):issues.append('逐帧采样模式混入其他模式')
    if np.any(((rr['flags']&16)!=0)!=item['rld_on']) or np.any(rr['flags']&40):
        issues.append('逐帧RLD状态不符、故障或转换失败')
    if np.any(rr['offset'].astype(np.uint64)>((rr['end']-rr['start'])[:,None])):
        issues.append('槽位时间越过本帧结束时间')
    hz=(len(rr)-1)*1e6/(t[-1]-t[0]) if t[-1]>t[0] else 0
    out.update(device_span_s=float((t[-1]-t[0])/1e6),device_hz=float(hz),
        scan_overrun_fraction=float(np.mean((rr['flags']&1)!=0)))
    mini=dict(frames=len(rr),finish_reason='DURATION' if 'after' in item else 'ABORTED',error='',
        segments=[dict(first_us=int(t[0]),last_us=int(t[-1]),device_hz=float(hz))])
    counts=dict(on=int(np.sum((rr['flags']&16)!=0)),off=int(np.sum((rr['flags']&16)==0)),fault=int(np.sum((rr['flags']&32)!=0)))
    rate=evaluate(mini,[dict(status=before),dict(status=after)],dt.tolist(),counts,item['seconds'])
    if out['scan_overrun_fraction']>.001:rate['reasons'].append('超过4ms扫描预算的帧比例大于0.1%')
    rate['pass_rate_and_transport']=not rate['reasons'] and not issues;out['rate']=rate
    try:
        out['analysis']=spectra(rr,before['afe_pga_gain'],mains)
        # A disconnected flat input must never count as successful noise reduction.
        if any(c['raw_code_std']<1 for c in out['analysis']['channels']):issues.append('存在近乎平直的通道，不能视为有效降噪')
        out['folds']={str(p):fold_cycles(rr,p,before['afe_pga_gain']) for p in (64,128)}
    except ValueError as ex:issues.append(str(ex))
    return out


def report(folder,stages,transport,outcome,mains,profiles=(0,2)):
    folder=Path(folder);rows=[];raw_error=''
    try:
        r=read_raw(folder/'raw_eg23.bin')
        rows=[audit_stage(r,s,transport,mains) for s in stages]
    except (OSError,ValueError) as ex:raw_error=str(ex)
    complete=bool(outcome.get('complete') and outcome.get('off_confirmed') and outcome.get('restored')
                  and not transport.get('error') and not raw_error and len(rows)==len(profiles)*21
                  and all('after' in x for x in rows))
    blocks=[]
    for profile in profiles:
        selected=[x for x in rows if x['profile']==profile]
        # Keep segments in their original order. A missing analysis invalidates the block;
        # never bridge two non-adjacent OFF windows around another ON window.
        usable=len(selected)==21 and all('analysis' in x for x in selected)
        summary=summarize(selected if usable else [],mains,complete and usable)
        summary['verdict']=summary['verdict'].replace('本次离体负载和环境下','本次所声明场景和固定调度条件下')
        if summary['decision']=='BENEFIT_REPRODUCED':
            summary['verdict']='工频功率下降在重复对照中出现；须同时检查宽带功率、周期干扰和信号保真，不能据此直接默认开启。'
        prominent=[]
        for x in selected:
            if not x['rld_on'] and 'analysis' in x:
                c=[v['mains_to_neighbor_db'] for v in x['analysis']['channels']]
                prominent.append(sum(v is not None and v>=3 for v in c))
        clear_line=bool(prominent and min(prominent)>=12)
        if summary['decision']=='BENEFIT_REPRODUCED' and not clear_line:
            summary['decision']='LOW_MAINS_BASELINE'
            summary['verdict']='开关功率差重复出现，但OFF基准的工频峰不够清晰，工频抑制收益仍需复核。'
        blocks.append(dict(profile=profile,name=PROFILES[profile],summary=summary,
            clear_mains_baseline=clear_line,off_clear_mains_channel_counts=prominent))
    result=dict(schema='RC12_RLD_TWO_PROFILES_V1',complete=complete,outcome=outcome,transport=transport,
        source=outcome['source'],channels=CHANNELS,mains_hz=mains,raw_error=raw_error,stages=rows,blocks=blocks,
        physiological_validation=False,hardware_test_by_author=False,
        baseline_line_screen='每个OFF段至少12路：工频±1Hz功率相对两侧等带宽邻带平均值≥3dB；仅探索性可辨识度筛查',
        caveat='重复轮次共享相邻OFF窗口，不能当作独立被试。两种调度按固定顺序测试，跨组差异可能含时间/佩戴漂移。')
    lines=['RLD完整重复对照：原调度与逐次中断等待各10轮',
        f"场景：{outcome['source']}；流程完整：{complete}；完成段数：{sum('after' in x for x in rows)}/42",
        f"结束RLD关闭读回：{outcome.get('off_confirmed',False)}；恢复起始调度：{outcome.get('restored',False)}",
        '错误：'+outcome.get('error','')+' '+raw_error,
        '实测Hz来自原始设备时标；原始数据不补帧、不陷波、不重采样。频谱计算临时使用每通道时间轴插值。',
        '每组21段：OFF/ON交替，以OFF开始并结束；每段稳定10秒、分析20秒；组间OFF休息30秒。']
    for b in blocks:
        c=b['summary'];items=[x for x in rows if x['profile']==b['profile'] and 'device_hz' in x]
        lines.extend(['',b['name']+'：'+c['verdict'],
            f"有效{c['valid_rounds']}/10轮，改善{c['improved_rounds']}轮，恶化{c['worsened_rounds']}轮；重复改善{c['stable_improvement_channels']}/16路。",
            'OFF基准工频峰清晰：'+str(b['clear_mains_baseline'])])
        if items:lines.append(f"真实采样率 {min(x['device_hz'] for x in items):.3f}–{max(x['device_hz'] for x in items):.3f}Hz；249–251Hz及链路通过 {sum(x.get('rate',{}).get('pass_rate_and_transport',False) for x in items)}/{len(items)}段。")
    lines.extend(['','每轮ON必须相对前后两个OFF都下降至少3dB，且OFF漂移不超过3dB；整组至少8轮、12通道重复支持才报告重复收益。',
        '屏蔽环境工频已很低时，未见明显收益不等于RLD损坏或无效。低基准、小比例差值不能单独支持开启。',
        '同时查看1–40Hz功率及64/128帧周期折叠幅度；全频功率一起下降不能自动解释为脑电变好。',
        '本次没有已知输入信号保真测试，也没有睁闭眼重复验证；工程流程完成不等于已证实Alpha或运动意图。',
        result['caveat'],'','阶段明细：'])
    table=[]
    def fmt(v):return '—' if v is None else f'{v:.3f}'
    for x in rows:
        ch=x.get('analysis',{}).get('channels',[])
        med=lambda k:float(np.median([c[k] for c in ch])) if ch else None
        vals=[PROFILES[x['profile']],str(x['segment']),'ON' if x['rld_on'] else 'OFF',fmt(x.get('device_hz')),
            '通过' if x.get('rate',{}).get('pass_rate_and_transport') else '未通过',fmt(med(f'mains_{mains}_power_uv2')),
            fmt(med('band_1_40_power_uv2')),fmt(x.get('folds',{}).get('128',{}).get('median_ptp_across_channels_uv')),
            '; '.join(x['issues'])]
        table.append(vals);lines.append(' | '.join(vals))
    header=['调度','段','RLD','真实Hz','速率链路','工频功率μV²','1–40Hz功率μV²','128帧折叠μV','问题']
    with (folder/'阶段汇总.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(header);w.writerows(table)
    (folder/'结果说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    (folder/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    body='<h1>RLD完整重复对照</h1>'+''.join('<p>'+html.escape(s)+'</p>' for s in lines[:lines.index('阶段明细：')])
    body+='<table><tr>'+''.join('<th>'+v+'</th>' for v in header)+'</tr>'
    body+=''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in table)+'</table>'
    for b in blocks:
        selected=[x for x in rows if x['profile']==b['profile']]
        for i in range(1,len(selected)-1,2):
            group=dict(zip(('OFF1','ON','OFF2'),selected[i-1:i+2]))
            body+=f"<h2>{b['name']} 第{(i+1)//2}轮：无陷波功率谱</h2>"+psd_svg(group)
    (folder/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RLD重复对照</title><style>body{font:16px/1.65 system-ui;max-width:1200px;margin:30px auto;padding:0 20px;color:#243645}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:7px}svg{max-width:100%;width:1000px}p{overflow-wrap:anywhere}</style>'+body+'</html>',encoding='utf-8')
    return result
