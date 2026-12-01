"""Raw, timestamp-based exploratory RLD comparison. No notch or human validity claim."""
from pathlib import Path
import csv,json,math,html

def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding='utf-8')

def spectral_metrics(samples, gain=24, tone_hz=None):
    import numpy as np
    from scipy.signal import welch
    if len(samples) < 1024:
        raise ValueError('有效样本不足1024帧，无法计算可靠频谱。')
    start = np.array([f[2] for f in samples], dtype=np.float64)
    intervals = np.diff(start)
    if np.any(intervals <= 0):
        raise ValueError('设备时间戳重复或倒退。')
    fs = (len(start)-1)*1e6/(start[-1]-start[0])
    median = float(np.median(intervals))
    max_gap_ratio = float(np.max(intervals)/median)
    if max_gap_ratio > 2.5:
        raise ValueError('存在长时间采样缺口，不跨缺口插值计算效果。')
    if not 150 <= fs <= 300:
        raise ValueError(f'实测采样率 {fs:.2f}Hz 超出本工具分析范围。')
    if tone_hz is not None and (tone_hz <= 1 or tone_hz + 1 >= fs/2):
        raise ValueError('固定测试信号频率超出可分析范围。')
    codes = np.array([f[15:31] for f in samples], dtype=np.float64)
    offsets = np.array([f[7:15] for f in samples], dtype=np.float64)
    uv_per_code = 2.5e6/(gain*8388607)  # nominal VREF=2.5 V, not a calibrated voltage
    channels, spectra = [], []
    for ch in range(16):
        times = (start-start[0]+offsets[:, ch % 8])/1e6
        if np.any(np.diff(times) <= 0):
            raise ValueError(f'CH{ch} 槽位时间戳不递增。')
        grid = np.arange(times[0], times[-1], 1/fs)
        values = np.interp(grid, times, codes[:, ch]*uv_per_code)
        freq, psd = welch(values, fs=fs, window='hann', nperseg=min(round(fs*4), len(values)),
                          noverlap=None, detrend='constant', scaling='density')
        df = float(freq[1]-freq[0])
        def band(low, high):
            mask = (freq >= low) & (freq <= high)
            return float(np.sum(psd[mask])*df)
        item = dict(channel=ch, mean_uv_nominal=float(np.mean(codes[:, ch])*uv_per_code),
                    std_uv_nominal=float(np.std(values)),
                    peak_to_peak_uv_nominal=float(np.ptp(values)),
                    near_rail_fraction=float(np.mean(np.abs(codes[:, ch]) >= .95*8388607)),
                    exact_rail_fraction=float(np.mean((codes[:, ch] == -8388608) | (codes[:, ch] == 8388607))),
                    mains_50_power_uv2=band(49, 51), mains_60_power_uv2=band(59, 61),
                    band_1_40_power_uv2=band(1, 40),
                    tone_power_uv2=band(tone_hz-1, tone_hz+1) if tone_hz else None)
        channels.append(item)
        spectra.append(psd)
    return dict(device_hz=float(fs), max_interval_over_median=max_gap_ratio,
                channels=channels, psd_frequency_hz=freq.tolist(),
                median_psd_uv2_per_hz=np.median(spectra, axis=0).tolist(),
                voltage_scale='nominal VREF 2.5V; no notch; no per-channel calibration')

def power_db(numerator, denominator):
    if numerator is None or denominator is None or numerator <= 0 or denominator <= 0:
        return None
    return 10*math.log10(numerator/denominator)

def compare_stages(stages, mains_hz=50, improvement_db=3., drift_db=3., tone_hz=None):
    import statistics
    rows = []
    stage_issues = [f'{name}: {issue}' for name, item in stages.items() for issue in item.get('issues', [])]
    if set(stages) != {'OFF1', 'ON', 'OFF2'}:
        return dict(verdict='无法判断：三阶段没有全部完成。', rows=[], stage_issues=stage_issues)
    key = f'mains_{mains_hz}_power_uv2'
    for ch in range(16):
        a, b, c = [stages[name]['analysis']['channels'][ch] for name in ('OFF1', 'ON', 'OFF2')]
        drift = power_db(c[key], a[key])
        reduction1, reduction2 = power_db(a[key], b[key]), power_db(c[key], b[key])
        reasons = list(stage_issues)
        if drift is None or reduction1 is None or reduction2 is None:
            reasons.append('工频功率为零或无法计算比值。')
        elif abs(drift) > drift_db:
            reasons.append('两次 OFF 工频基准漂移过大。')
        if any(x['near_rail_fraction'] > .001 for x in (a, b, c)):
            reasons.append('某阶段近满量程超过0.1%。')
        tone_delta = None
        if tone_hz:
            tone_drift = power_db(c['tone_power_uv2'], a['tone_power_uv2'])
            tone_delta = power_db(b['tone_power_uv2'], (a['tone_power_uv2']+c['tone_power_uv2'])/2)
            if tone_drift is None or abs(tone_drift)>drift_db:
                reasons.append('固定测试信号的两次 OFF 基准不稳定。')
            if tone_delta is None or abs(tone_delta)>1:
                reasons.append('固定测试信号功率变化超过1dB，不能解释为单纯去干扰。')
        comparable = not reasons
        improved = comparable and min(reduction1, reduction2) >= improvement_db
        increased = comparable and max(reduction1, reduction2) <= -improvement_db
        label = '无法判断' if not comparable else '工频下降' if improved else '工频上升' if increased else '变化未达到筛查阈值'
        rows.append(dict(channel=ch, off1_power_uv2=a[key], on_power_uv2=b[key], off2_power_uv2=c[key],
                         reduction_vs_off1_db=reduction1, reduction_vs_off2_db=reduction2,
                         off2_vs_off1_db=drift, tone_on_vs_off_db=tone_delta,
                         near_rail_pct=[100*x['near_rail_fraction'] for x in (a,b,c)],
                         comparable=comparable, improved=improved, increased=increased,
                         result=label, reasons=reasons))
    good = [x for x in rows if x['comparable']]
    improved_count = sum(x['improved'] for x in rows)
    if stage_issues or len(good)<12:
        verdict = '无法给出整板结论：数据质量或 OFF 基准稳定性不足。'
    elif improved_count>=12:
        verdict = '本次离体条件下，至少12/16通道支持工频干扰下降。'
    else:
        verdict = '本次离体条件下，没有观察到覆盖至少12/16通道的稳定工频改善。'
    if tone_hz is None:
        verdict += ' 未提供固定测试信号，信号保真度尚未验证。'
    else:
        verdict += ' 固定频带功率只作为筛查，不能替代波形保真验证。'
    return dict(verdict=verdict, comparable_channels=len(good), improved_channels=improved_count,
                median_reduction_db=statistics.median([min(x['reduction_vs_off1_db'], x['reduction_vs_off2_db']) for x in good]) if good else None,
                rows=rows, stage_issues=stage_issues,
                thresholds=dict(improvement_db=improvement_db, off_drift_db=drift_db,
                                maximum_near_rail_fraction=.001, tone_change_db=1,
                                required_channels=12),
                notice='阈值为本工具预先设置的探索性筛查规则，不是厂家验收标准或人体安全结论。')

def fmt(value):
    return '—' if value is None else f'{value:.2f}'

def psd_svg(stages):
    series = []
    for name, color in [('OFF1','#526579'), ('ON','#b44819'), ('OFF2','#239178')]:
        item = stages.get(name, {}).get('analysis')
        if not item:
            continue
        data = [(f, 10*math.log10(max(p,1e-20))) for f,p in zip(item['psd_frequency_hz'], item['median_psd_uv2_per_hz']) if 1<=f<=90]
        series.append((name, color, data))
    if not series:
        return ''
    low = math.floor(min(y for _,_,data in series for _,y in data)/10)*10
    high = math.ceil(max(y for _,_,data in series for _,y in data)/10)*10
    high = max(high, low+10)
    parts=['<svg viewBox="0 0 900 320" role="img" aria-label="三阶段16通道中位功率谱">']
    for f in (10,30,50,60,90):
        x=60+f/90*800
        parts.append(f'<path d="M{x:.1f},20 V270" stroke="#ddd"/><text x="{x:.1f}" y="292" text-anchor="middle">{f}Hz</text>')
    for y in range(low,high+1,10):
        sy=270-(y-low)/(high-low)*245
        parts.append(f'<text x="52" y="{sy:.1f}" text-anchor="end">{y}</text>')
    for name,color,data in series:
        points=' '.join(f'{60+f/90*800:.1f},{270-(y-low)/(high-low)*245:.1f}' for f,y in data)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.4"/>')
    parts.append('<text x="60" y="315">纵轴：dB，相对于 1 μV²/Hz（标称换算）；OFF1 灰蓝，ON 橙，OFF2 绿色</text></svg>')
    return ''.join(parts)

def write_report(folder, report):
    comparison, stages = report.get('comparison', {}), report['stages']
    lines=['RLD 效果离体对照报告', comparison.get('verdict','实验未完成，无法判断。'),
           report.get('error',''),
           '配置广播到两颗芯片；未验证单颗驱动状态、输出稳定性或人体电气安全。',
           '使用设备时间戳与每槽位偏移计算频谱；无工频陷波；电压为标称换算。',
           f"工频选择：{report['mains_hz']}Hz；固定测试信号：{report['tone_hz']}Hz（None 表示未提供）。",
           '探索性阈值：两次OFF漂移≤3dB；ON相对两次OFF均下降≥3dB；近满量程≤0.1%；整板需至少12通道。']
    for name,item in stages.items():
        lines.append(f"{name}: {item.get('frame_count',0)}帧，设备覆盖{item.get('device_span_s',0):.2f}秒，实测{item.get('analysis',{}).get('device_hz',0):.3f}Hz")
        lines.extend(item.get('issues',[]))
    rows=comparison.get('rows',[])
    headers=['通道','OFF1功率μV²','ON功率μV²','OFF2功率μV²','下降vsOFF1 dB','下降vsOFF2 dB','OFF漂移dB','近满量程% OFF1/ON/OFF2','固定信号变化dB','结果','原因']
    table=[]
    for r in rows:
        table.append([f"CH{r['channel']}",fmt(r['off1_power_uv2']),fmt(r['on_power_uv2']),fmt(r['off2_power_uv2']),
                      fmt(r['reduction_vs_off1_db']),fmt(r['reduction_vs_off2_db']),fmt(r['off2_vs_off1_db']),
                      '/'.join(fmt(x) for x in r['near_rail_pct']),fmt(r['tone_on_vs_off_db']),r['result'],'; '.join(r['reasons'])])
    with (folder/'channel_comparison.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.writer(fp);writer.writerow(headers);writer.writerows(table)
    lines += ['', '\t'.join(headers), *['\t'.join(row) for row in table]]
    (folder/'结果说明.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
    body=''.join('<p>'+html.escape(line)+'</p>' for line in lines[:7] if line)
    th=''.join('<th>'+html.escape(x)+'</th>' for x in headers)
    tr=''.join('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in row)+'</tr>' for row in table)
    issues=''.join('<p>'+html.escape(x)+'</p>' for x in lines[7:7+sum(1+len(v.get('issues',[])) for v in stages.values())])
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RLD效果对照</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 20px;color:#243443}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #ddd;padding:8px;text-align:right}th{background:#edf3f4}svg{width:100%;max-width:1000px}svg text{font:12px sans-serif}</style><h1>RLD 效果离体对照</h1>'+body+issues+psd_svg(stages)+'<div style="overflow:auto"><table><thead><tr>'+th+'</tr></thead><tbody>'+tr+'</tbody></table></div></html>'
    (folder/'report.html').write_text(page,encoding='utf-8')
    save_json(folder/'report.json',report)
