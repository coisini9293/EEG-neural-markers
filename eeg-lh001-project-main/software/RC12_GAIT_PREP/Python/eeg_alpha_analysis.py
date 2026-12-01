"""Fixed-channel, real-time-stamp exploratory eyes-open/closed Alpha review.

Raw frames are never changed. Interpolation and linear detrending occur only in
an analysis copy of a 4-second epoch. QC rules are operational, not diagnostic.
"""
from pathlib import Path
import base64
import html
import json
import math

import numpy as np
from scipy.signal import detrend, welch

from eeg_timing_analysis import CHANNELS, read_raw
from eeg_timing_control import FIXED_KEYS
from eeg_rld_control import DEVICE_ERROR_KEYS


VERSION = 'RC12_ALPHA_ANALYSIS_V1'
NAMES = ['EO0', 'EC1', 'EO1', 'EC2', 'EO2', 'EC3', 'EO3']
PRIMARY = 'O2'
SECONDARY = ['P3', 'P4']
REVIEW = ['O1', 'T7']
QC = dict(epoch_seconds=4, expected_epochs_per_stage=7, minimum_clean_epochs=5,
          near_rail_fraction_of_full_scale=.95, maximum_step_uv=100.,
          maximum_detrended_p99_p01_uv=200., maximum_band_1_40_rms_uv=75.,
          minimum_raw_code_std=1., maximum_interval_over_median=2.5,
          minimum_hz=150., maximum_hz=300.)
NOTICE = ('阈值是本程序在本次分析前固定的操作性筛查规则，不是临床诊断或厂家验收标准；'
          '未按结果调整阈值。电压按VREF=2.5V和记录增益作标称换算。')


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _unique(items):
    return list(dict.fromkeys(items))


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(median=None, q25=None, q75=None, minimum=None, maximum=None)
    return dict(median=float(np.median(values)), q25=float(np.percentile(values, 25)),
                q75=float(np.percentile(values, 75)), minimum=float(values.min()),
                maximum=float(values.max()))


def _status_issues(protocol):
    issues = []
    initial, final = protocol.get('device_initial', {}), protocol.get('device_final', {})
    if not initial or not final:
        issues.append('缺少设备初始或结束状态读回')
    for key in FIXED_KEYS:
        if key not in initial or key not in final or initial[key] != final[key]:
            issues.append('固定配置读回缺失或改变：' + key)
    for label, status in [('初始', initial), ('结束', final)]:
        if status.get('timing_profile') != 2:
            issues.append(label + '设备未读回NOTIFY模式')
        if status.get('afe_pga_gain') != protocol.get('gain'):
            issues.append(label + '设备增益与协议不符')
        if status.get('rld_drive_enabled') is not False or status.get('rld_requested_on') is not False:
            issues.append(label + 'RLD未确认关闭')
        if status.get('rld_fault') is not False or status.get('rld_head_readback', -1) & 15 != 1:
            issues.append(label + 'RLD故障或关闭读回不符')
        if status.get('control_requested_id') != status.get('control_applied_id'):
            issues.append(label + 'RLD控制未完成')
        if status.get('timing_requested_id') != status.get('timing_applied_id'):
            issues.append(label + '调度控制未完成')
        if status.get('test_pattern') != 0 or not status.get('startup_config_ok') or not status.get('acquisition_enabled'):
            issues.append(label + '正常采集配置未确认')
    for key in DEVICE_ERROR_KEYS:
        if key not in initial or key not in final or initial[key] != final[key]:
            issues.append('设备错误计数缺失或改变：' + key)
    return issues


def _raw_audit(raw, expected_profile):
    times = raw['start'].astype(np.int64)
    delta = np.diff(times)
    seq_delta = np.diff(raw['seq'].astype(np.int64)) & 0xffffffff
    codes = raw['code'].astype(np.int64)
    flags = raw['flags']
    issues = []
    gaps = int(np.sum(seq_delta[(seq_delta > 1) & (seq_delta < 0x80000000)] - 1))
    duplicates = int(np.count_nonzero(seq_delta == 0))
    reverse = int(np.count_nonzero(seq_delta >= 0x80000000))
    if gaps or duplicates or reverse:
        issues.append('原始帧存在缺帧、重复或序号倒退')
    if len(delta) == 0 or np.any(delta <= 0):
        issues.append('原始设备时标不递增或样本不足')
    mode_bad = int(np.count_nonzero(((flags >> 8) & 3) != expected_profile))
    on = int(np.count_nonzero(flags & 16))
    faults = int(np.count_nonzero(flags & 32))
    adc = int(np.count_nonzero(flags & 8))
    if mode_bad:
        issues.append('原始帧混入其他采集调度模式')
    if on or faults:
        issues.append('原始帧存在RLD开启或故障')
    if adc:
        issues.append('原始帧存在ADC转换失败标志')
    duration = (raw['end'] - raw['start']).astype(np.uint64)
    invalid_offset = int(np.count_nonzero(np.any(raw['offset'].astype(np.uint64) > duration[:, None], axis=1)))
    if invalid_offset:
        issues.append('槽位时标超出所在帧')
    if len(raw) > 1 and np.any(np.diff(times[:, None] + raw['offset'].astype(np.int64), axis=0) <= 0):
        issues.append('通道槽位时标不递增')
    near = np.count_nonzero(np.abs(codes) >= .95 * 8388607, axis=0)
    exact = np.count_nonzero((codes == 8388607) | (codes == -8388608), axis=0)
    hz = (len(raw) - 1) * 1e6 / (times[-1] - times[0]) if len(raw) > 1 and times[-1] > times[0] else None
    if hz is None or not QC['minimum_hz'] <= hz <= QC['maximum_hz']:
        issues.append('实测采样率超出本工具分析范围')
    positive_delta = delta[delta > 0]
    interval_median = float(np.median(positive_delta)) if len(positive_delta) else None
    return dict(frame_count=len(raw), device_span_s=float((times[-1] - times[0]) / 1e6),
                device_hz=float(hz) if hz is not None else None, sequence_gaps=gaps,
                duplicates=duplicates, sequence_backwards=reverse,
                nonincreasing_timestamps=int(np.count_nonzero(delta <= 0)),
                profile_mismatch_frames=mode_bad, rld_on_frames=on, rld_fault_frames=faults,
                adc_failure_frames=adc, invalid_offset_frames=invalid_offset,
                interval_median_us=interval_median,
                interval_max_us=int(np.max(delta)) if len(delta) else None,
                long_interval_count=int(np.count_nonzero(delta > 2.5 * interval_median)) if interval_median else 0,
                scan_overrun_fraction=float(np.mean((flags & 1) != 0)),
                near_rail_counts=near.tolist(), exact_rail_counts=exact.tolist(), issues=issues)


def _epoch(raw, begin, end, gain, epoch_index):
    rr = raw[(raw['start'] >= begin) & (raw['start'] < end)]
    issues = []
    row = dict(index=epoch_index, start_us=int(begin), end_us=int(end), frame_count=len(rr), issues=issues, channels=[])
    if len(rr) < 2:
        issues.append('4秒窗覆盖不足')
        return row
    t = rr['start'].astype(np.int64)
    dt = np.diff(t)
    hz = (len(rr) - 1) * 1e6 / (t[-1] - t[0]) if t[-1] > t[0] else 0
    if t[0] - begin > 25000 or end - t[-1] > 25000:
        issues.append('4秒窗边缘覆盖不足')
    if np.any(dt <= 0) or np.max(dt) > QC['maximum_interval_over_median'] * np.median(dt):
        issues.append('4秒窗设备时间不连续或存在长间隔')
    if np.any((np.diff(rr['seq'].astype(np.int64)) & 0xffffffff) != 1):
        issues.append('4秒窗序号不连续')
    if not QC['minimum_hz'] <= hz <= QC['maximum_hz']:
        issues.append('4秒窗真实采样率越界')
    if np.any(((rr['flags'] >> 8) & 3) != 2) or np.any(rr['flags'] & (16 | 32 | 8)):
        issues.append('4秒窗采集状态不符')
    row['device_hz'] = float(hz)
    if issues:
        return row
    scale = 2.5e6 / (gain * 8388607)
    for ch, electrode in enumerate(CHANNELS):
        code = rr['code'][:, ch].astype(np.int64)
        channel_issues = []
        near = int(np.count_nonzero(np.abs(code) >= .95 * 8388607))
        exact = int(np.count_nonzero((code == 8388607) | (code == -8388608)))
        if near:
            channel_issues.append('原始近轨或饱和')
        if float(np.std(code)) < QC['minimum_raw_code_std']:
            channel_issues.append('通道近乎平直')
        uv = code.astype(float) * scale
        step = float(np.max(np.abs(np.diff(uv))))
        if step > QC['maximum_step_uv']:
            channel_issues.append('相邻样本跳变超过100µV')
        times = (t - t[0] + rr['offset'][:, ch % 8].astype(np.int64)) / 1e6
        if np.any(np.diff(times) <= 0):
            channel_issues.append('通道时标不递增')
            row['channels'].append(dict(channel=ch, electrode=electrode, clean=False, issues=channel_issues,
                                        near_rail_count=near, exact_rail_count=exact))
            continue
        grid = np.arange(times[0], times[-1], 1 / hz)
        values = detrend(np.interp(grid, times, uv), type='linear')
        robust_ptp = float(np.percentile(values, 99) - np.percentile(values, 1))
        if robust_ptp > QC['maximum_detrended_p99_p01_uv']:
            channel_issues.append('去线性漂移后1%–99%幅差超过200µV')
        # The whole 4-second epoch is one Hann periodogram. Across-epoch median
        # aggregation is explicit; no overlapping epochs or unreported rejection.
        freq, psd = welch(values, fs=hz, window='hann', nperseg=len(values), noverlap=0,
                          detrend=False, scaling='density')
        df = float(freq[1] - freq[0])
        def band(lo, hi):
            return float(np.sum(psd[(freq >= lo) & (freq < hi)]) * df)
        alpha, wide = band(8, 13), band(1, 40)
        rms = math.sqrt(wide)
        if rms > QC['maximum_band_1_40_rms_uv']:
            channel_issues.append('1–40Hz RMS超过75µV')
        metric = dict(channel=ch, electrode=electrode, clean=not channel_issues, issues=channel_issues,
                      near_rail_count=near, exact_rail_count=exact, raw_mean_uv=float(uv.mean()),
                      maximum_step_uv=step, detrended_p99_p01_uv=robust_ptp,
                      alpha_8_13_power_uv2=alpha, band_1_40_power_uv2=wide, band_1_40_rms_uv=rms,
                      theta_4_7_power_uv2=band(4, 7), beta_15_25_power_uv2=band(15, 25),
                      alpha_fraction_1_40=alpha / wide if wide > 0 else None)
        # Preserve all channel epoch QC; only predeclared electrodes need PSDs.
        if electrode in [PRIMARY, *SECONDARY]:
            metric['psd_frequency_hz'] = freq.tolist()
            metric['psd_uv2_per_hz'] = psd.tolist()
        row['channels'].append(metric)
    return row


def _stage(raw, item, gain):
    begin, end = int(item['analysis_start_us']), int(item['analysis_end_us'])
    subset = raw[(raw['start'] >= begin) & (raw['start'] < end)]
    issues = []
    seconds = (end - begin) / 1e6
    if seconds != 30:
        issues.append('分析时长不是预设30秒')
    if len(subset) < 2 or int(subset['start'][0]) - begin > 25000 or end - int(subset['start'][-1]) > 25000:
        issues.append('阶段原始数据覆盖不完整')
    if item.get('complete') is not True:
        issues.append('阶段未记录完成')
    epochs = [_epoch(raw, begin + i * 4000000, begin + (i + 1) * 4000000, gain, i)
              for i in range(min(7, max(0, int(seconds // 4))))]
    summaries = []
    for ch, electrode in enumerate(CHANNELS):
        selected = [e['channels'][ch] for e in epochs if len(e['channels']) == 16]
        clean = [e for e in selected if e['clean']]
        summary = dict(channel=ch, electrode=electrode, clean_epochs=len(clean), total_epochs=len(epochs),
                       usable=len(clean) >= QC['minimum_clean_epochs'] and not issues,
                       rejected_epochs=[e['index'] for e in epochs
                                        if len(e['channels']) != 16 or not e['channels'][ch]['clean']],
                       issues=_unique([issue for e in selected for issue in e['issues']] +
                                      [issue for e in epochs for issue in e['issues']]))
        for key in ['alpha_8_13_power_uv2', 'band_1_40_power_uv2', 'theta_4_7_power_uv2',
                    'beta_15_25_power_uv2', 'alpha_fraction_1_40']:
            summary[key] = _stats([e[key] for e in clean if e[key] is not None])
        if clean and electrode in [PRIMARY, *SECONDARY]:
            grid = np.arange(0, 40.0001, .25)
            powers = [np.interp(grid, e['psd_frequency_hz'], e['psd_uv2_per_hz']) for e in clean]
            summary['psd_frequency_hz'] = grid.tolist()
            summary['median_psd_uv2_per_hz'] = np.median(powers, axis=0).tolist()
            peak_band = (grid >= 8) & (grid < 13)
            summary['alpha_peak_hz'] = float(grid[peak_band][np.argmax(np.median(powers, axis=0)[peak_band])])
        summaries.append(summary)
    t = subset['start'].astype(np.int64)
    hz = (len(t) - 1) * 1e6 / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else None
    codes = subset['code'].astype(np.int64)
    return dict(name=item.get('name'), condition=item.get('condition'), index=item.get('index'),
                analysis_start_us=begin, analysis_end_us=end, analysis_seconds=seconds,
                omitted_tail_seconds=max(0., seconds - len(epochs) * 4), frame_count=len(subset),
                device_hz=float(hz) if hz is not None else None, issues=issues,
                near_rail_counts=np.count_nonzero(np.abs(codes) >= .95 * 8388607, axis=0).tolist(),
                exact_rail_counts=np.count_nonzero((codes == 8388607) | (codes == -8388608), axis=0).tolist(),
                epochs=epochs, channels=summaries)


def _comparisons(stages):
    by_name = {s['name']: s for s in stages}
    comparisons = []
    for round_index in range(1, 4):
        names = [f'EO{round_index-1}', f'EC{round_index}', f'EO{round_index}']
        if not all(n in by_name for n in names):
            continue
        triplet = [by_name[n] for n in names]
        channels = []
        for electrode in [PRIMARY, *SECONDARY]:
            ch = CHANNELS.index(electrode)
            cc = [s['channels'][ch] for s in triplet]
            item = dict(electrode=electrode, usable=all(c['usable'] for c in cc),
                        clean_epochs=[c['clean_epochs'] for c in cc])
            if item['usable']:
                for key, label in [('alpha_8_13_power_uv2', 'alpha'), ('band_1_40_power_uv2', 'broadband'),
                                   ('theta_4_7_power_uv2', 'theta'), ('beta_15_25_power_uv2', 'beta')]:
                    vals = [c[key]['median'] for c in cc]
                    if all(v is not None and v > 0 for v in vals):
                        baseline = math.sqrt(vals[0] * vals[2])
                        item[label + '_power_uv2'] = vals
                        item[label + '_ec_over_eo_geomean'] = vals[1] / baseline
                        item[label + '_change_db'] = 10 * math.log10(vals[1] / baseline)
                        item[label + '_eo_drift_db'] = 10 * math.log10(vals[2] / vals[0])
                    else:
                        item['usable'] = False
                if item['usable']:
                    item['alpha_relative_to_neighbor_change_db'] = (item['alpha_change_db'] -
                        (item['theta_change_db'] + item['beta_change_db']) / 2)
                    item['alpha_fraction_1_40'] = [c['alpha_fraction_1_40']['median'] for c in cc]
            channels.append(item)
        comparisons.append(dict(round=round_index, stage_names=names, channels=channels))
    return comparisons


def _decide(result, protocol):
    if not protocol.get('complete'):
        return dict(code='INCOMPLETE', text='本次未完整完成，保留已录数据；不能作三次重复睁闭眼结论。')
    if protocol.get('formal_protocol') is not True or protocol.get('trial_only'):
        return dict(code='TRIAL_ONLY', text='本次是试运行或非正式时长，仅核对程序与采集；不作生理响应结论。')
    if result['capture_issues'] or result['protocol_issues']:
        return dict(code='INVALID_CAPTURE', text='配置、完整性或协议核对未通过，本次不足以判断睁闭眼响应。')
    main = [c for r in result['comparisons'] for c in r['channels'] if c['electrode'] == PRIMARY]
    if len(main) != 3 or not all(c['usable'] for c in main):
        return dict(code='INSUFFICIENT_CLEAN_PRIMARY', text='O2主通道在所需阶段的合格4秒窗不足，暂不能判断重复Alpha变化。')
    ratios = [c['alpha_ec_over_eo_geomean'] for c in main]
    count = sum(r > 1 for r in ratios)
    if count == 3:
        code = 'REPEATED_EC_INCREASE'
        text = 'O2闭眼期8–13Hz功率在三次对照中均高于相邻睁眼基准，观察到重复增强方向。'
    elif count == 0:
        code = 'NO_EC_INCREASE'
        text = 'O2三次闭眼均未高于相邻睁眼8–13Hz基准，本次未观察到闭眼增强方向。'
    else:
        code = 'MIXED_DIRECTION'
        text = f'O2仅{count}/3次闭眼高于相邻睁眼8–13Hz基准，方向未完整重复。'
    return dict(code=code, text=text, positive_rounds=count, ratios=ratios,
                median_ratio=float(np.median(ratios)),
                next_step=('这份重复响应可以作为进入具体脑电任务设计的依据之一；先结合邻带变化和支持通道复核。'
                           if count == 3 else '先结合合格窗和频谱复核本次响应，再决定具体任务设计。'),
                caution='只描述本次单人重复方向，不是统计显著性、诊断结果或脑电保真已通过的判定。'
                        '同时查看增强幅度、前后EO漂移、邻频带变化和P3/P4。')


def analyze(folder):
    """Write alpha_analysis.json, report.txt and self-contained report.html."""
    folder = Path(folder)
    result = dict(version=VERSION, primary_channel=PRIMARY, secondary_channels=SECONDARY,
                  review_channels=REVIEW, channels=CHANNELS, qc_rules=dict(QC),
                  qc_notice=NOTICE, capture_issues=[], protocol_issues=[], stages=[], comparisons=[],
                  thresholds_changed_after_observation=False, no_common_average_reference=True,
                  no_notch=True, physiological_source_independently_confirmed=False,
                  spectrum_figure='alpha_spectra.png',
                  spectrum_method='每通道原始设备时标；分析副本按真实速率插值、4秒线性去漂移；'
                                  'Hann窗Welch（每4秒窗单段），合格窗逐频点中位。各频带为左闭右开。')
    try:
        protocol = _read_json(folder / 'protocol.json')
    except (OSError, ValueError) as ex:
        protocol = {}
        result['protocol_issues'].append('无法读取协议：' + str(ex))
    result['complete'] = bool(protocol.get('complete'))
    result['stop_reason'] = protocol.get('stop_reason', '')
    result['formal_protocol'] = bool(protocol.get('formal_protocol'))
    if protocol.get('version', protocol.get('schema')) != 'RC12_ALPHA_V1':
        result['protocol_issues'].append('协议版本不符')
    if protocol.get('expected_profile') != 2 or protocol.get('gain') != 12:
        result['protocol_issues'].append('预设模式或增益不符：本协议要求NOTIFY和增益12')
    if protocol.get('channels') != CHANNELS:
        result['protocol_issues'].append('广域16通道映射不符或缺失')
    if protocol.get('formal_protocol') and (protocol.get('settle_seconds'), protocol.get('transition_seconds'),
                                          protocol.get('segment_seconds')) != (15, 5, 30):
        result['protocol_issues'].append('正式流程必须为初始15秒、每段过渡5秒、分析30秒')
    for key, expected in [('primary_channel', PRIMARY), ('secondary_channels', SECONDARY), ('review_channels', REVIEW)]:
        if protocol.get(key) != expected:
            result['protocol_issues'].append('预先指定的电极配置不符：' + key)
    items = protocol.get('stages', [])
    if [s.get('name') for s in items] != NAMES:
        result['protocol_issues'].append('七段顺序或数量不完整')
    last_end = None
    valid_items = []
    for i, item in enumerate(items):
        try:
            start, end = int(item['analysis_start_us']), int(item['analysis_end_us'])
            if end <= start or (last_end is not None and start < last_end):
                raise ValueError('阶段时标重叠或逆序')
            previous_end = last_end
            last_end = end
            if item.get('index') != i or item.get('condition') != ('EO' if i % 2 == 0 else 'EC'):
                raise ValueError('阶段条件或编号不符')
            if protocol.get('formal_protocol') and not item.get('cue_wall_time'):
                raise ValueError('正式阶段缺少提示时刻')
            # Do not infer a stable gain or device identity merely from the raw
            # timing/RLD flags. Audit the controller's stage boundary readbacks.
            if protocol.get('formal_protocol'):
                anchor = int(item['transition_anchor_us'])
                if start - anchor != 5_000_000:
                    raise ValueError('提示后过渡排除时长不是5秒')
                if anchor < int(item['before']['uptime_us']) or anchor < int(item['first_observed_after_cue_us']):
                    raise ValueError('过渡起点早于提示后设备读回')
                if anchor < int(item['cue_device_anchor_us']):
                    raise ValueError('过渡起点早于提示前设备锚点')
                if previous_end is not None and anchor < previous_end:
                    raise ValueError('提示过渡与上一正式窗口重叠')
                if i == 0 and anchor - int(protocol['recording_data_start_us']) < 15_000_000:
                    raise ValueError('初始安静等待不足15秒')
                boundary_protocol = dict(gain=protocol.get('gain'), device_initial=item.get('before', {}),
                                         device_final=item.get('after', {}))
                for issue in _status_issues(boundary_protocol):
                    result['protocol_issues'].append(str(item.get('name')) + '阶段读回：' + issue)
                initial = protocol.get('device_initial', {})
                for key in FIXED_KEYS:
                    if item.get('before', {}).get(key) != initial.get(key):
                        result['protocol_issues'].append(str(item.get('name')) + '阶段与起始配置不同：' + key)
            valid_items.append(item)
        except (ValueError, KeyError, TypeError) as ex:
            result['protocol_issues'].append('阶段无效：' + str(item.get('name')) + '；' + str(ex))
    result['capture_issues'].extend(_status_issues(protocol))
    transport_path = folder / 'capture' / 'transport.json'
    try:
        transport = _read_json(transport_path)
        result['transport'] = transport
        for key in ['crc_errors', 'resync_bytes', 'invalid_frames', 'sequence_gaps', 'duplicates', 'backwards']:
            if key not in transport or transport[key]:
                result['capture_issues'].append('接收完整性计数缺失或非零：' + key)
        if transport.get('error'):
            result['capture_issues'].append('采集接收错误：' + str(transport['error']))
    except (OSError, ValueError) as ex:
        result['capture_issues'].append('缺少可核对的接收报告：' + str(ex))
    try:
        raw = read_raw(folder / 'capture' / 'raw_eg23.bin')
        if result.get('transport', {}).get('frames') != len(raw):
            result['capture_issues'].append('接收报告帧数与原始文件不一致或缺失')
        result['raw_audit'] = _raw_audit(raw, 2)
        result['capture_issues'].extend(result['raw_audit']['issues'])
        if protocol.get('gain') == 12:
            result['stages'] = [_stage(raw, item, 12) for item in valid_items]
            for stage in result['stages']:
                result['protocol_issues'].extend(stage['name'] + '：' + issue for issue in stage['issues'])
            result['comparisons'] = _comparisons(result['stages'])
    except (OSError, ValueError, TypeError) as ex:
        result['capture_issues'].append('原始数据无法完整解析：' + str(ex))
    result['capture_issues'] = _unique(result['capture_issues'])
    result['protocol_issues'] = _unique(result['protocol_issues'])
    result['decision'] = _decide(result, protocol)
    result['interpretation_limits'] = [
        'O2是预先指定的主通道，P3/P4仅作支持；不在看过数据后挑选最好看的通道。',
        'O1/T7保留原始数据和全部QC，不与其他通道平均；它们的异常不自动否决合格O2，但应单独复核。',
        '每段30秒取7个完整4秒窗，末2秒不用于频谱；每通道每段至少5个合格窗。无共同平均参考或工频陷波。',
        '使用8–13Hz固定频带，不寻找最有利的个体频带；低频/高频同步升高时不能解释成特异Alpha增强。',
        '相邻比较共享睁眼段，三轮不是三名被试；未进行统计显著性检验。',
        '真实采样率约228Hz本身不否决此项验证；扫描超4ms仅表示未达到250Hz扫描预算。',
        '未记录眼动/肌电或外部已知信号，本实验不能单独证明神经来源、信号保真或正式任务效果。']
    (folder / 'alpha_analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    _write_reports(folder, result)
    return result


def _fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def _plot_spectra(folder, result):
    """Standard standalone scientific figure, also embedded in the HTML."""
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    families = [name for name in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Arial Unicode MS']
                if name in available]
    style = {'font.family': families + ['DejaVu Sans'], 'axes.unicode_minus': False,
             'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}
    palette = {'EO0': '#9ac1cc', 'EO1': '#5e9db0', 'EO2': '#26758e', 'EO3': '#074761',
               'EC1': '#edaa65', 'EC2': '#d76730', 'EC3': '#9c2e20'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, layout='constrained')
        fig.suptitle('固定通道的睁闭眼功率谱｜合格4秒窗的逐频点中位数', fontsize=15)
        for ax, electrode in zip(axes, [PRIMARY, *SECONDARY]):
            ax.axvspan(8, 13, color='#f6d78b', alpha=.28, label='8–13 Hz')
            count = 0
            for stage in result['stages']:
                c = stage['channels'][CHANNELS.index(electrode)]
                if 'median_psd_uv2_per_hz' not in c:
                    continue
                f = np.asarray(c['psd_frequency_hz'])
                psd = np.asarray(c['median_psd_uv2_per_hz'])
                valid = (f >= 1) & (f <= 30)
                # Display conversion only; stored and integrated powers stay linear.
                db = 10 * np.log10(np.maximum(psd[valid], 1e-15))
                closed = stage['condition'] == 'EC'
                label = '{} {}（{}/{}窗）'.format(stage['name'], '闭眼' if closed else '睁眼',
                                                 c['clean_epochs'], c['total_epochs'])
                ax.plot(f[valid], db, color=palette.get(stage['name'], '#555555'),
                        linestyle='-' if closed else '--', linewidth=1.35, label=label)
                count += 1
            ax.set_title(electrode + ('｜主通道' if electrode == PRIMARY else '｜支持通道'), loc='left', fontsize=12)
            ax.set_ylabel('功率谱密度\ndB re 1 µV²/Hz')
            ax.grid(alpha=.2)
            ax.set_xlim(1, 30)
            ax.set_xticks([1, 4, 8, 10, 13, 20, 25, 30])
            if count:
                ax.legend(loc='upper right', ncols=2, fontsize=8, framealpha=.9)
            else:
                ax.text(.5, .5, '没有合格窗可展示', ha='center', va='center', transform=ax.transAxes)
        axes[-1].set_xlabel('频率（Hz）')
        fig.supxlabel('显示值为10 log10(PSD)；未达到5个合格窗的曲线仅供探索查看。无共同平均参考、无陷波。', fontsize=9)
        path = Path(folder) / 'alpha_spectra.png'
        fig.savefig(path, dpi=150, facecolor='white')
        plt.close(fig)
    return '<img class="spectrum" alt="O2、P3、P4各段无陷波功率谱" src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii') + '">'


def _write_reports(folder, result):
    decision = result['decision']
    lines = ['固定配置睁闭眼 Alpha 验证', decision['text'], decision.get('caution', ''),
             '结论代码：' + decision['code'],
             '实测采样率：' + _fmt(result.get('raw_audit', {}).get('device_hz'), 3) + ' Hz（由设备时标计算）',
             '预设：主通道O2；支持P3/P4；O1/T7单独复核；RLD关闭、NOTIFY模式、增益12。实际状态见核验。', NOTICE,
             '预设窗筛查：近轨任何样本；跳变>100µV；线性去趋势后1%–99%幅差>200µV；1–40Hz RMS>75µV；代码标准差<1。',
             '每段至少5/7个合格4秒窗；未达要求的对照不用于结论。']
    problems = result['capture_issues'] + result['protocol_issues']
    if problems:
        lines += ['数据或协议问题：', *problems]
    if decision.get('next_step'):
        lines += [decision['next_step']]
    lines += ['', '闭眼相对相邻睁眼几何均值：']
    comparison_rows = []
    for r in result['comparisons']:
        for c in r['channels']:
            vals = [str(r['round']), c['electrode'], '可比较' if c['usable'] else '合格窗不足',
                    _fmt(c.get('alpha_ec_over_eo_geomean')), _fmt(c.get('alpha_change_db')),
                    _fmt(c.get('alpha_eo_drift_db')), _fmt(c.get('alpha_relative_to_neighbor_change_db')),
                    '/'.join(str(v) for v in c['clean_epochs'])]
            comparison_rows.append(vals)
            lines.append(' | '.join(vals))
    lines += ['', '列：轮次 | 通道 | 状态 | 8–13Hz倍数 | 变化dB | 后EO/前EO漂移dB | Alpha相对邻带变化dB | EO/EC/EO合格窗',
              '', '全部通道的各段合格窗数：']
    qc_rows = []
    for ch, electrode in enumerate(CHANNELS):
        vals = [electrode] + [f'{s["channels"][ch]["clean_epochs"]}/{s["channels"][ch]["total_epochs"]}' for s in result['stages']]
        raw = result.get('raw_audit', {})
        vals += [str(raw.get('near_rail_counts', [0] * 16)[ch]), str(raw.get('exact_rail_counts', [0] * 16)[ch])]
        qc_rows.append(vals)
        lines.append(' | '.join(vals))
    lines += ['', '上述近轨/饱和计数涵盖全录音，包括提示和过渡期；所有16通道窗剔除原因见alpha_analysis.json。',
              '', *result['interpretation_limits']]
    (folder / 'report.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    def table(headers, rows):
        return '<table><thead><tr>' + ''.join('<th>' + html.escape(str(x)) + '</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows) + '</tbody></table>'
    body = '<h1>固定配置睁闭眼 Alpha 验证</h1><p class="lead">' + html.escape(decision['text']) + '</p>'
    body += ''.join('<p>' + html.escape(x) + '</p>' for x in lines[2:9] if x)
    if decision.get('next_step'):
        body += '<p>' + html.escape(decision['next_step']) + '</p>'
    if problems:
        body += '<h2>数据或协议问题</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in problems) + '</ul>'
    body += '<h2>三次配对比较</h2><p>Alpha相对邻带变化=8–13Hz变化减去4–7Hz与15–25Hz变化的平均dB；仅作频带特异性描述，无通过阈值。</p>'
    body += table(['轮次', '通道', '状态', 'Alpha倍数', '变化dB', 'EO漂移dB', '相对邻带dB', '合格窗 EO/EC/EO'], comparison_rows)
    body += '<h2>各段合格窗与全程饱和</h2>' + table(['通道', *[s['name'] for s in result['stages']], '全程近轨帧', '全程精确轨帧'], qc_rows)
    body += '<p>全程计数包括提示和过渡期。各通道剔除原因、实际时标、每窗功率和保留数据均在alpha_analysis.json中。</p>'
    body += '<h2>固定通道的无陷波功率谱</h2>' + _plot_spectra(folder, result)
    body += '<h2>解释边界</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in result['interpretation_limits']) + '</ul>'
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Alpha验证结果</title><style>body{font:16px/1.65 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#243846}.lead{padding:18px;background:#eef5f4;font-size:20px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid #ccd6dc;padding:7px;text-align:center}th{background:#eef3f6}img.spectrum{width:100%;max-width:1100px;height:auto}p,li{overflow-wrap:anywhere}</style>' + body + '</html>'
    (folder / 'report.html').write_text(page, encoding='utf-8')
