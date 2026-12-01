"""Two saved raw windows, explicit ON/OFF direction, and a plain Chinese result.

This module observes data only. It never issues an RLD control command.
"""
from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
import statistics
import zipfile

from eeg_rld_analysis import save_json,spectral_metrics,power_db
from eeg_rld_control import CONFIG_KEYS,DEVICE_ERROR_KEYS,eligible_window


def compare_pair(baseline,current,mains):
    """Compare ON with OFF regardless of which was saved first; no causal claim."""
    if mains not in (50,60):raise ValueError('工频应为50或60Hz。')
    if baseline['rld_on']==current['rld_on']:raise ValueError('两段RLD状态相同，不能作为开启/关闭对照。')
    off,on=(current,baseline) if baseline['rld_on'] else (baseline,current)
    key=f'mains_{mains}_power_uv2';rows=[]
    issues=list(dict.fromkeys(baseline.get('issues',[])+current.get('issues',[])))
    for a,b in zip(off['analysis']['channels'],on['analysis']['channels']):
        reasons=list(issues)
        reduction=power_db(a[key],b[key])
        if min(a[key],b[key])<=1e-12 or reduction is None:
            reasons.append('工频功率过低或为零，不能可靠计算比值。')
        if max(a['near_rail_fraction'],b['near_rail_fraction'])>.001:
            reasons.append('某段近满量程超过0.1%。')
        good=not reasons
        rows.append(dict(channel=a['channel'],off_power_uv2=a[key],on_power_uv2=b[key],
                         on_vs_off_power_reduction_db=reduction,
                         on_vs_off_power_reduction_pct=100*(1-b[key]/a[key]) if a[key]>0 else None,
                         off_near_rail_pct=100*a['near_rail_fraction'],on_near_rail_pct=100*b['near_rail_fraction'],
                         comparable=good,improved=good and reduction>=3,worsened=good and reduction<=-3,
                         result='无法比较' if not good else '开启时工频下降' if reduction>=3 else
                                '开启时工频上升' if reduction<=-3 else '变化未达到3dB',reasons=reasons))
    good=[r for r in rows if r['comparable']]
    improved=sum(r['improved'] for r in rows);worsened=sum(r['worsened'] for r in rows)
    ratio=statistics.median(r['on_power_uv2']/r['off_power_uv2'] for r in good) if good else None
    if len(good)<12:verdict='可比通道不足12路，暂时无法判断整板变化。'
    elif improved>=12:verdict=f'本次两段数据中，多数通道在RLD开启时的{mains}Hz工频功率较低。'
    elif worsened>=12:verdict=f'本次两段数据中，多数通道在RLD开启时的{mains}Hz工频功率较高，未观察到改善。'
    else:verdict='本次两段数据中，没有观察到覆盖至少12路的明显工频下降。'
    return dict(verdict=verdict,mains_hz=mains,comparable_channels=len(good),improved_channels=improved,
                worsened_channels=worsened,unchanged_channels=len(good)-improved-worsened,
                median_on_off_power_ratio=ratio,
                median_power_reduction_db=power_db(1,ratio) if ratio is not None else None,
                median_power_reduction_pct=100*(1-ratio) if ratio is not None else None,
                rows=rows,issues=issues,thresholds=dict(change_db=3,maximum_near_rail_fraction=.001,required_channels=12))


def text_result(baseline,current,comparison):
    mode=lambda item:'开启' if item['rld_on'] else '关闭'
    lines=[f"保存基准：RLD{mode(baseline)}，{baseline['device_span_s']:.2f}秒。",
           f"当前数据：RLD{mode(current)}，{current['device_span_s']:.2f}秒。",
           '结论：'+comparison['verdict']]
    pct=comparison['median_power_reduction_pct'];db=comparison['median_power_reduction_db']
    if pct is not None:
        direction='下降' if pct>=0 else '上升'
        lines.append(f"开启相对关闭：{comparison['mains_hz']}Hz功率{direction}{abs(pct):.1f}%（{abs(db):.2f}dB，按可比通道功率比中位数）。")
    lines.append(f"可比{comparison['comparable_channels']}/16路：下降≥3dB {comparison['improved_channels']}路；"
                 f"上升≥3dB {comparison['worsened_channels']}路；变化较小{comparison['unchanged_channels']}路。")
    off,on=(current,baseline) if baseline['rld_on'] else (baseline,current)
    rail=lambda item:max(c['near_rail_fraction'] for c in item['analysis']['channels'])*100
    lines.append(f'近满量程最高占比：关闭{rail(off):.2f}%，开启{rail(on):.2f}%。')
    rms=lambda item:statistics.median(c['std_uv_nominal'] for c in item['analysis']['channels'])
    lines.append(f'去直流RMS中位数：关闭{rms(off):.2f}µV，开启{rms(on):.2f}µV（只作辅助，不用于认定脑电有效）。')
    lines.append(f"实际采样率：基准{baseline['analysis']['device_hz']:.2f}Hz，当前{current['analysis']['device_hz']:.2f}Hz。")
    if comparison['issues']:lines.append('无法可靠判断的原因：'+'；'.join(comparison['issues']))
    lines.append('两段比较未验证重复性或基准漂移，不能仅凭功率下降认定RLD抗干扰成功或有效信号保真。')
    return '\n'.join(lines)


class PairComparison:
    def __init__(self,root):
        self.root=Path(root);self.folder=None;self.baseline=None;self.latest_result=None

    @staticmethod
    def _snapshot(stream,status,isolated,source=None):
        source=source or ('DEVICE_BENCH' if isolated else 'UNSPECIFIED')
        if stream.recording_status().get('active'):raise ValueError('先停止其他任务并保存，再保存对照窗口。')
        snap=stream.snapshot()
        if not snap.get('connected') or snap.get('age_s',999)>1:raise ValueError('没有新设备帧，不能保存旧缓存。')
        if type(status.get('rld_drive_enabled')) is not bool:raise ValueError('设备没有可靠的RLD开关状态。')
        if status.get('rld_requested_on') is not status['rld_drive_enabled']:raise ValueError('RLD目标状态与读回不同，等待切换完成。')
        entries=eligible_window(stream.rld_window(),status)
        frames=[x[1] for x in entries]
        item=dict(rld_on=status['rld_drive_enabled'],frame_count=len(frames),
                  device_span_s=(frames[-1][2]-frames[0][2])/1e6,
                  device_first_us=frames[0][2],device_last_us=frames[-1][2],
                  analysis=spectral_metrics(frames,status['afe_pga_gain'],tone_hz=None),
                  config={k:status.get(k) for k in CONFIG_KEYS},connection_id=stream.connection_id,
                  status_at_capture=dict(status),counters=stream.counters(),
                  device_counters={k:status.get(k,0) for k in DEVICE_ERROR_KEYS},issues=[],
                  operator_declared_isolated=bool(isolated),physical_connection_detected_by_software=False,
                  source=source,data_source=source+'_RLD_PAIR_OBSERVATION')
        return entries,item

    @staticmethod
    def _save(folder,entries,item):
        folder.mkdir(parents=True,exist_ok=False)
        with (folder/'raw_eg23.bin').open('wb') as fp:
            for raw,_,_ in entries:fp.write(raw)
        with (folder/'timestamps.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.writer(fp);w.writerow(['sequence','device_start_us','device_end_us','flags','host_monotonic_ns']+[f'offset{i}_us' for i in range(8)])
            for _,f,arrival in entries:w.writerow([f[1],f[2],f[3],f[4],arrival,*f[7:15]])
        save_json(folder/'analysis.json',item)

    def save_baseline(self,stream,status,mains,isolated=False,source=None):
        if mains not in (50,60):raise ValueError('工频应为50或60Hz。')
        entries,item=self._snapshot(stream,status,isolated,source)
        folder=self.root/('RLD_PAIR_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self._save(folder/'BASELINE',entries,item)
        item['mains_hz']=mains;save_json(folder/'baseline.json',item)
        self.folder=folder;self.baseline=item;self.latest_result=None
        mode='开启' if item['rld_on'] else '关闭'
        text=f'已保存基准：RLD{mode}，{item["frame_count"]}帧，{item["device_span_s"]:.2f}秒。\n状态改变并稳定约10秒后，点“与当前数据对比”。基准不会自动更新。'
        return dict(pair_action='baseline',text=text,folder=str(folder))

    def compare_current(self,stream,status,mains,isolated=False,source=None):
        baseline=self.baseline
        if baseline is None:raise ValueError('请先点“保存当前为基准”。')
        if mains!=baseline['mains_hz']:raise ValueError('工频选择已改变，请重新保存基准。')
        # Reject a changed connection/config before expensive analysis or file creation.
        if stream.connection_id!=baseline['connection_id'] or {k:status.get(k) for k in CONFIG_KEYS}!=baseline['config']:
            raise ValueError('连接、设备重启标识或采集配置已变化，请重新保存基准。')
        if status.get('rld_drive_enabled')==baseline['rld_on']:
            mode='开启' if baseline['rld_on'] else '关闭'
            raise ValueError(f'基准和当前都是RLD{mode}，没有形成开/关对照。')
        entries,current=self._snapshot(stream,status,isolated,source)
        if current['operator_declared_isolated']!=baseline['operator_declared_isolated'] or current['source']!=baseline['source']:
            raise ValueError('电极连接场景声明已改变，请重新保存基准。')
        if current['device_first_us']<=baseline['device_last_us']:raise ValueError('当前窗口与基准重叠，请等待完整的新窗口。')
        if abs(current['device_span_s']-baseline['device_span_s'])>.1:raise ValueError('两段窗口长度不一致，请等待完整的约5秒窗口。')
        if abs(current['analysis']['device_hz']/baseline['analysis']['device_hz']-1)>.02:
            current['issues'].append('两段实际采样率变化超过2%。')
        if any(current['counters'][k]!=v for k,v in baseline['counters'].items()):
            current['issues'].append('保存基准后传输错误计数变化。')
        if any(current['device_counters'][k]!=v for k,v in baseline['device_counters'].items()):
            current['issues'].append('保存基准后设备采集/传输错误计数变化。')
        comparison=compare_pair(baseline,current,mains);text=text_result(baseline,current,comparison)
        folder=self.folder/('CURRENT_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self._save(folder,entries,current)
        report=dict(schema='RC8_RLD_PAIR_TEXT_V1',baseline=baseline,current=current,comparison=comparison,
                    text=text,controls_changed_by_comparison=False,hardware_safety_verified=False)
        save_json(folder/'report.json',report);(folder/'结果说明.txt').write_text(text,encoding='utf-8-sig')
        columns=['channel','off_power_uv2','on_power_uv2','on_vs_off_power_reduction_db','on_vs_off_power_reduction_pct',
                 'off_near_rail_pct','on_near_rail_pct','comparable','result','reasons']
        with (folder/'channel_comparison.csv').open('w',encoding='utf-8-sig',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=columns,extrasaction='ignore');w.writeheader()
            for row in comparison['rows']:w.writerow(dict(row,reasons='；'.join(row['reasons'])))
        # Latest result is convenient to open; each earlier comparison keeps its own folder.
        (self.folder/'结果说明.txt').write_text(text,encoding='utf-8-sig')
        dest=self.folder.with_suffix('.zip')
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as archive:
            for path in self.folder.rglob('*'):
                if path.is_file():archive.write(path,path.relative_to(self.folder.parent))
        self.latest_result=folder/'结果说明.txt'
        return dict(pair_action='compare',text=text,folder=str(folder),zip=str(dest))
