"""Frozen, per-electrode RC12 gait-preparation audit; never edits raw records.

The result is a single-person, cued, offline spectral comparison. No movement
prediction, Parkinson diagnosis, clinical benefit or model success is inferred.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import uuid

import numpy as np
from scipy.signal import detrend, welch

from eeg_alpha_analysis import _raw_audit, _status_issues
from eeg_timing_analysis import read_raw
from eeg_timing_control import FIXED_KEYS
from eeg_rld_control import DEVICE_ERROR_KEYS
from eeg_gaitprep_protocol import MAPPINGS

VERSION = '1.1.0'
LABELS = ('quiet_stand', 'prepare_step')
ROLES = ('practice', 'development', 'daily_calibration', 'locked_test')
ELECTRODES = ('Cz', 'C3', 'C4')
REVIEW_FIELDS = ('index', 'decision', 'task_compliance', 'early_movement',
                 'eye_head_jaw_motion', 'signal_issue', 'reviewer', 'notes')
REVIEW_CHOICES = {
    'decision': ('unreviewed', 'keep', 'exclude'),
    'task_compliance': ('unknown', 'yes', 'no'),
    'early_movement': ('unknown', 'not_observed', 'observed'),
    'eye_head_jaw_motion': ('unknown', 'not_observed', 'observed'),
    'signal_issue': ('unknown', 'no_concern', 'concern'),
}
TRANSPORT_KEYS = ('crc_errors', 'resync_bytes', 'invalid_frames', 'sequence_gaps',
                  'duplicates', 'backwards')
ANALYSIS_CONFIG = {
    'version': VERSION, 'task': 'GAIT', 'primary_electrode': 'Cz',
    'support_electrodes': ['C3', 'C4'], 'primary_band': 'beta',
    'bands_hz_left_closed_right_open': {'beta': [13., 30.], 'mu': [8., 13.]},
    'baseline_window_s': [.5, 2.5], 'preparation_window_s': [1., 3.],
    'spectrum': 'per_channel_actual_slot_time; analysis_copy_interpolation_at_measured_rate; linear_detrend; single_Hann_periodogram',
    'filter': 'no_notch_no_bandpass_no_common_average; no_samples_outside_each_window',
    'power_unit': 'nominal_uV_squared', 'reference_voltage_v': 2.5,
    'reference_voltage_basis': 'nominal_not_independently_calibrated',
    'qc': {'near_rail_fraction_full_scale': .95, 'maximum_step_uv': 100.,
           'maximum_detrended_p99_p01_uv': 200., 'maximum_band_1_40_rms_uv': 75.,
           'minimum_raw_code_std': 1., 'maximum_interval_over_median': 2.5,
           'minimum_hz': 150., 'maximum_hz': 300., 'maximum_edge_gap_us': 25000,
           'maximum_unchanged_fraction': .98},
    'statistics': 'per_role_condition_descriptives; no_automatic_significance_or_electrode_selection',
    'source_scope': 'one_person_repeated_days_cued_preparation_not_clinical_or_continuous_prediction',
}
LIMITS = [
    '真实Cz的13–30Hz Beta为主指标，8–13Hz Mu为补充；C3/C4独立辅助，不事后挑选最显著通道。',
    '两秒窗分别按真实通道槽位时标处理；只在分析副本插值，不补原始缺帧，也不声称硬件达到250Hz。',
    '电压按记录实际增益与标称2.5V换算，尚未完成独立绝对幅值标定。',
    '负dB表示功率下降；必须比较准备与静站的基线校正结果，下降本身不证明运动准备的神经来源。',
    '人工未知不能视为无动作或无肌电；ADC和幅度筛查不能排除全部伪迹，未录EMG不等于已排除EMG。',
    '提示时标尚未经光电/硬件触发标定，不能用于毫秒级EEG领先足部结论。',
    '结果只描述单人有提示任务，不证明冻结步态诊断、临床疗效、神经身份指纹或实时闭环收益。',
    '校准、开发和测试分别汇总；同一天的试次不是独立受试者。不得按结果删去不理想的日期。',
]


def config_hash():
    return hashlib.sha256(json.dumps(ANALYSIS_CONFIG, ensure_ascii=False,
                                    sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _json(path):
    value = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('JSON顶层必须是对象')
    return value


def _save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _unique(items):
    return list(dict.fromkeys(items))


def _csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def _stats(values):
    v = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    return dict(n=len(v), mean=float(np.mean(v)) if len(v) else None,
                median=float(np.median(v)) if len(v) else None,
                q25=float(np.percentile(v, 25)) if len(v) else None,
                q75=float(np.percentile(v, 75)) if len(v) else None)


def blank_review(index):
    return dict(index=index, decision='unreviewed', task_compliance='unknown',
                early_movement='unknown', eye_head_jaw_motion='unknown',
                signal_issue='unknown', reviewer='', notes='')


def _reviews(trials, path):
    """An override is explicit and audited; missing entries remain unknown."""
    ids = {t['index'] for t in trials}
    reviews = {}
    for trial in trials:
        row = blank_review(trial['index'])
        embedded = trial.get('review', {})
        if not isinstance(embedded, dict) or set(embedded) - set(REVIEW_FIELDS):
            raise ValueError('逐轮review字段不合法')
        row.update(embedded)
        if row['index'] != trial['index']:
            raise ValueError('逐轮review编号与试次不符')
        reviews[trial['index']] = row
    if path is not None:
        with Path(path).open(encoding='utf-8-sig', newline='') as fp:
            reader = csv.DictReader(fp)
            if reader.fieldnames is None or len(reader.fieldnames) != len(REVIEW_FIELDS) or set(reader.fieldnames) != set(REVIEW_FIELDS):
                raise ValueError('复核CSV必须具有规定的全部字段，不能添加预测标签或遗漏复核字段')
            override, seen = {}, set()
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError('复核CSV列数不一致')
                index = int(row['index'])
                if str(index) != row['index'].strip() or index not in ids or index in seen:
                    raise ValueError('复核CSV编号未知、重复或不是整数')
                seen.add(index)
                override[index] = dict(row, index=index)
            if seen != ids:
                raise ValueError('复核CSV编号集合与本会话不完全一致，不能将另一会话的复核表套用')
            reviews = override
    for row in reviews.values():
        for key, options in REVIEW_CHOICES.items():
            if row.get(key) not in options:
                raise ValueError('复核字段取值不合法：' + key)
        if not isinstance(row['reviewer'], str) or not isinstance(row['notes'], str):
            raise ValueError('复核者和备注必须是文字')
    return reviews


def _manual_issues(review):
    expected = dict(decision='keep', task_compliance='yes', early_movement='not_observed',
                    eye_head_jaw_motion='not_observed', signal_issue='no_concern')
    issues = ['人工复核：' + k + '=' + review[k] for k, v in expected.items() if review[k] != v]
    if not review['reviewer'].strip():
        issues.append('人工复核者未填写')
    return issues


def _status_audit(protocol, trials):
    issues = []
    initial = protocol.get('device_initial')
    initial = initial if isinstance(initial, dict) else {}
    samples = [('initial', initial), ('final', protocol.get('device_final', {})),
               ('last_capture_status', protocol.get('last_capture_status', {}))]
    history = protocol.get('status_samples')
    if not isinstance(history, list) or not history:
        issues.append('缺少采集中状态采样记录')
    else:
        for i, row in enumerate(history):
            samples.append(('status_samples_' + str(i), row.get('status', {}) if isinstance(row, dict) else {}))
        for trial in trials:
            for phase in ('BASELINE', 'PREPARATION'):
                positions = {row.get('position') for row in history if isinstance(row, dict)
                             and row.get('trial_index') == trial['index'] and row.get('phase') == phase}
                if not {'before', 'after_display', 'end'}.issubset(positions):
                    issues.append('trial_{}：{}阶段状态覆盖不完整'.format(trial['index'], phase))
    for trial in trials:
        for name in ('device_before', 'device_after'):
            samples.append(('trial_' + str(trial['index']) + '_' + name, trial.get(name, {})))
    for label, status in samples:
        if not isinstance(status, dict) or not status:
            issues.append(label + '：设备状态缺失')
            continue
        try:
            found = _status_issues(dict(gain=protocol.get('gain'), device_initial=initial, device_final=status))
        except (TypeError, ValueError) as ex:
            found = ['设备状态字段无效：' + str(ex)]
        issues.extend(label + '：' + issue for issue in found)
        for key in ('control_requested_id', 'control_applied_id', 'timing_requested_id', 'timing_applied_id'):
            if type(status.get(key)) is not int:
                issues.append(label + '：控制编号缺失或无效：' + key)
        if 'RC12' not in str(status.get('fw_revision', '')):
            issues.append(label + '：未核实RC12固件')
    return _unique(issues)


def _validate(protocol):
    issues, valid, seen = [], [], set()
    from eeg_gaitprep_protocol import SUPPORTED_PROTOCOLS, rest_signature, DISPLAY_REVISION
    if protocol.get('version') not in SUPPORTED_PROTOCOLS or protocol.get('task') != 'GAIT':
        issues.append('不是本版GAIT起步协议，不自动套用于旧运动想象或其他任务')
    if protocol.get('version') == '1.2.0':
        try:
            schedule=rest_signature(protocol)
            if schedule['display_revision'] != DISPLAY_REVISION or protocol.get('randomization_block_trials') != 4:
                issues.append('本版画面版本或随机平衡分组记录不符')
        except ValueError:
            issues.append('坐休间隔缺失或非法')
    if protocol.get('gain') != 12 or protocol.get('expected_profile') != 2:
        issues.append('当前新实验要求增益12与NOTIFY/profile2')
    if protocol.get('analysis_config') != ANALYSIS_CONFIG or protocol.get('analysis_config_sha256') != config_hash():
        issues.append('预先冻结分析配置或校验值缺失/不符')
    channels = protocol.get('channels')
    if not isinstance(channels, list) or len(channels) != 16 or not all(isinstance(x, str) and x for x in channels) or len(set(channels)) != 16 or not set(ELECTRODES).issubset(channels):
        issues.append('实际16路映射缺失、重复或缺少预设中央电极')
        channels = []
    mapping = MAPPINGS.get(protocol.get('mapping_id'))
    if mapping is None or channels != mapping['channels']:
        issues.append('实际接线映射标识与保存的硬件通道顺序不符或未知')
    if protocol.get('side') not in ('left', 'right'):
        issues.append('先迈脚侧别未明确记录')
    if not str(protocol.get('subject_id', '')).strip():
        issues.append('受试者编号缺失')
    try:
        datetime.strptime(protocol.get('date', ''), '%Y-%m-%d')
    except (ValueError, TypeError):
        issues.append('真实采集日期缺失或格式错误')
    ref = protocol.get('reference', {})
    if not isinstance(ref, dict) or not str(ref.get('reference_location', '')).strip() or not str(ref.get('rld_location', '')).strip() or ref.get('rld_active') is not False:
        issues.append('实际参考/驱动电极位置或RLD OFF记录不完整')
    source_trials = protocol.get('trials', [])
    if not isinstance(source_trials, list):
        issues.append('trials不是列表')
        source_trials = []
    if protocol.get('version') == '1.2.0' and protocol.get('complete') is True:
        from eeg_gaitprep_protocol import rest_interval
        try:
            cadence=rest_interval(protocol.get('rest_every_trials'))
            rests=[c for c in protocol.get('cues',[]) if c.get('name')=='SEATED_REST']
            if len(rests)!=max(0,(len(source_trials)-1)//cadence) or any(c.get('seconds')!=60 for c in rests):
                issues.append('实际坐休事件与预定间隔/60秒时长不符')
        except (ValueError,TypeError,AttributeError):
            issues.append('坐休事件或配置无效')
    last_end = -1
    for position, source in enumerate(source_trials):
        try:
            if not isinstance(source, dict):
                raise ValueError('试次不是对象')
            t = dict(source)
            if type(t.get('index')) is not int or t['index'] < 0 or t['index'] in seen:
                raise ValueError('试次编号不是唯一非负整数')
            seen.add(t['index'])
            if t.get('label') not in LABELS or t.get('role') not in ROLES:
                raise ValueError('条件或用途标签无效')
            if type(t.get('block')) is not int or type(t.get('complete')) is not bool:
                raise ValueError('块编号或完成标记无效')
            # Keep planned/incomplete trials for review matching and honest counts.
            # Missing timing prevents arithmetic, rather than dropping these rows.
            t['_timing_valid'] = False
            valid.append(t)
            keys = ('baseline_start_us', 'baseline_end_us', 'preparation_start_us', 'preparation_end_us', 'go_start_us', 'go_end_us')
            if not all(type(t.get(k)) is int and t[k] >= 0 for k in keys):
                raise ValueError('设备事件时标缺失或无效')
            b0, b1, p0, p1, g0, g1 = [t[k] for k in keys]
            if b1 - b0 != 3_000_000 or p1 - p0 not in (4_000_000, 5_000_000, 6_000_000) or g1 - g0 != 3_000_000:
                raise ValueError('基线/准备/执行时长与固定协议不符')
            if not (b0 >= last_end and b1 + 2_000_000 <= p0 and p1 <= g0):
                raise ValueError('试次重叠、提示过短或阶段顺序错误')
            last_end = g1
            t['_timing_valid'] = True
        except (ValueError, TypeError, KeyError) as ex:
            issues.append('试次条目{}：{}'.format(position, ex))
    mode, purpose = protocol.get('mode'), protocol.get('purpose')
    if mode == 'short':
        if len(valid) != 8 or any(t['role'] != 'practice' for t in valid):
            issues.append('短版须8轮且全部为practice，不得计为正式测试')
    elif mode == 'formal' and purpose in ('development', 'validation'):
        expected = (['development'] * 32 if purpose == 'development' else ['daily_calibration'] * 8 + ['locked_test'] * 24)
        if [t['role'] for t in valid] != expected:
            issues.append('正式用途角色不符：开发32轮，验证必须先8校准后24锁定测试')
    else:
        issues.append('模式或会话用途未知')
    for role in ROLES:
        counts = Counter(t['label'] for t in valid if t['role'] == role)
        if counts and counts['quiet_stand'] != counts['prepare_step']:
            issues.append(role + '两条件数量不平衡')
    for block in sorted({t['block'] for t in valid}):
        block_trials = [t for t in valid if t['block'] == block]
        if len({t['role'] for t in block_trials}) != 1 or Counter(t['label'] for t in block_trials)['quiet_stand'] != len(block_trials) / 2:
            issues.append('块{}用途混合或两条件不平衡'.format(block))
    return channels, valid, _unique(issues)


def _actual_gain(trial, protocol):
    local = [trial.get(k, {}).get('afe_pga_gain') for k in ('device_before', 'device_after')
             if isinstance(trial.get(k, {}), dict)]
    if len(local) == 2 and all(type(v) is int and v > 0 for v in local) and len(set(local)) == 1:
        return local[0], 'trial_boundary_readbacks'
    values = [protocol.get(k, {}).get('afe_pga_gain') for k in ('device_initial', 'device_final', 'last_capture_status')
              if isinstance(protocol.get(k, {}), dict)]
    if len(values) == 3 and all(type(v) is int and v > 0 for v in values) and len(set(values)) == 1 and not any(type(v) is int and v != values[0] for v in local):
        return values[0], 'session_readbacks_only_local_status_missing'
    return None, 'actual_gain_unknown_or_conflicting'


def _window(raw, begin, end, ch, gain):
    """Use this electrode's actual slot times and no samples outside the window."""
    out = dict(begin_us=begin, end_us=end, channel=ch, actual_gain=gain, issues=[], powers={})
    all_times = raw['start'].astype(np.int64) + raw['offset'][:, ch % 8].astype(np.int64)
    selection = (all_times >= begin) & (all_times < end)
    rr, times = raw[selection], all_times[selection]
    out['samples'] = len(rr)
    issues = out['issues']
    if len(rr) < 8:
        issues.append('窗内样本不足')
        return out
    dt = np.diff(times)
    hz = (len(times) - 1) * 1e6 / (times[-1] - times[0]) if times[-1] > times[0] else None
    out['actual_hz'] = float(hz) if hz else None
    qc = ANALYSIS_CONFIG['qc']
    if times[0] - begin > qc['maximum_edge_gap_us'] or end - times[-1] > qc['maximum_edge_gap_us']:
        issues.append('分析窗边缘覆盖不足')
    if np.any(dt <= 0) or np.max(dt) > qc['maximum_interval_over_median'] * np.median(dt):
        issues.append('通道实际时标不连续或长间隙')
    if np.any((np.diff(rr['seq'].astype(np.int64)) & 0xffffffff) != 1):
        issues.append('分析窗内序号不连续')
    if hz is None or not qc['minimum_hz'] <= hz <= qc['maximum_hz']:
        issues.append('实际采样率超出固定分析范围')
    if np.any(((rr['flags'] >> 8) & 3) != 2) or np.any(rr['flags'] & (2 | 4 | 8 | 16 | 32)):
        issues.append('分析窗逐帧采集状态异常')
    code = rr['code'][:, ch].astype(np.int64)
    out['near_rail_count'] = int(np.count_nonzero(np.abs(code) >= qc['near_rail_fraction_full_scale'] * 8388607))
    out['raw_code_std'] = float(np.std(code))
    out['unchanged_fraction'] = float(np.mean(np.diff(code) == 0))
    if out['near_rail_count']:
        issues.append('原始码近轨或饱和')
    if out['raw_code_std'] < qc['minimum_raw_code_std'] or out['unchanged_fraction'] > qc['maximum_unchanged_fraction']:
        issues.append('通道近乎平直')
    if gain is None:
        issues.append('实际增益未核实，不能换算微伏功率')
        return out
    uv = code.astype(float) * (ANALYSIS_CONFIG['reference_voltage_v'] * 1e6 / (gain * 8388607))
    out['maximum_step_uv'] = float(np.max(np.abs(np.diff(uv))))
    if out['maximum_step_uv'] > qc['maximum_step_uv']:
        issues.append('相邻样本跳变超过100µV')
    if hz is None or hz <= 80 or np.any(dt <= 0):
        return out
    # Interpolate only between retained samples, never across a phase boundary.
    relative = (times - times[0]).astype(float) / 1e6
    grid = np.arange(0., relative[-1] + 1e-10, 1. / hz)
    values = detrend(np.interp(grid, relative, uv), type='linear')
    out['detrended_p99_p01_uv'] = float(np.percentile(values, 99) - np.percentile(values, 1))
    if out['detrended_p99_p01_uv'] > qc['maximum_detrended_p99_p01_uv']:
        issues.append('去趋势1%–99%幅差超过200µV')
    freq, psd = welch(values, fs=hz, window='hann', nperseg=len(values), noverlap=0,
                      detrend=False, scaling='density')
    df = float(freq[1] - freq[0])
    def power(lo, hi):
        return float(np.sum(psd[(freq >= lo) & (freq < hi)]) * df)
    out['band_1_40_rms_uv'] = math.sqrt(power(1, 40))
    if out['band_1_40_rms_uv'] > qc['maximum_band_1_40_rms_uv']:
        issues.append('1–40Hz RMS超过75µV')
    out['powers'] = {band: power(*bounds) for band, bounds in ANALYSIS_CONFIG['bands_hz_left_closed_right_open'].items()}
    if any(v <= 0 or not math.isfinite(v) for v in out['powers'].values()):
        issues.append('固定频带功率非正或无效')
    out['issues'] = _unique(issues)
    return out


def _summary(rows):
    summaries, contrasts = [], []
    for role in ROLES:
        if not any(r['role'] == role for r in rows):
            continue
        for electrode in ELECTRODES:
            for label in LABELS:
                candidates = [r for r in rows if (r['role'], r['electrode'], r['instruction_label']) == (role, electrode, label)]
                included = [r for r in candidates if r['research_included']]
                for band in ('beta', 'mu'):
                    d = dict(role=role, electrode=electrode, instruction_label=label, band=band,
                             recorded_trials=len(candidates), included_trials=len(included))
                    d.update({k + '_db': v for k, v in _stats([r[band + '_db'] for r in included]).items() if k != 'n'})
                    summaries.append(d)
            for band in ('beta', 'mu'):
                q, p = [next(s for s in summaries if (s['role'], s['electrode'], s['instruction_label'], s['band']) == (role, electrode, label, band)) for label in LABELS]
                contrasts.append(dict(role=role, electrode=electrode, band=band,
                    quiet_trials=q['included_trials'], prepare_trials=p['included_trials'],
                    prepare_minus_quiet_mean_db=p['mean_db'] - q['mean_db'] if p['mean_db'] is not None and q['mean_db'] is not None else None,
                    prepare_minus_quiet_median_db=p['median_db'] - q['median_db'] if p['median_db'] is not None and q['median_db'] is not None else None,
                    significance_tested=False))
    return summaries, contrasts


def _new_output(base):
    out = Path(base) / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '_' + uuid.uuid4().hex[:6])
    out.mkdir(parents=True, exist_ok=False)
    return out


def analyze(folder, review_path=None):
    """Read a session and append an immutable, versioned analysis directory.

    A malformed review override raises ValueError. Capture/config failures instead
    create a failed-closed report retaining any numerically calculable metrics.
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError('请选择包含protocol.json的会话文件夹')
    capture_issues = []
    try:
        protocol = _json(folder / 'protocol.json')
    except (OSError, ValueError) as ex:
        protocol = {}
        capture_issues.append('协议无法读取：' + str(ex))
    channels, trials, protocol_issues = _validate(protocol)
    review_file = Path(review_path).expanduser().resolve() if review_path is not None else folder / 'trial_reviews.csv'
    review_file = review_file if review_file.exists() else None
    if review_path is not None and review_file is None:
        raise ValueError('指定的复核CSV不存在')
    reviews = _reviews(trials, review_file)
    capture_issues += _status_audit(protocol, trials)
    transport = protocol.get('transport')
    try:
        disk_transport = _json(folder / 'capture/transport.json')
        if isinstance(transport, dict):
            for key in (*TRANSPORT_KEYS, 'frames'):
                if transport.get(key) != disk_transport.get(key):
                    capture_issues.append('协议与磁盘接收报告不一致：' + key)
        else:
            transport = disk_transport
    except (OSError, ValueError) as ex:
        capture_issues.append('磁盘接收报告缺失/无效：' + str(ex))
    if not isinstance(transport, dict):
        transport = {}
    for key in TRANSPORT_KEYS:
        if type(transport.get(key)) is not int or transport[key] != 0:
            capture_issues.append('接收计数缺失或非零：' + key)
    if transport.get('error'):
        capture_issues.append('接收错误：' + str(transport['error']))
    raw, raw_audit, crc_verified = None, {}, False
    try:
        raw = read_raw(folder / 'capture/raw_eg23.bin')
        crc_verified = True
        raw_audit = _raw_audit(raw, 2)
        capture_issues.extend(raw_audit['issues'])
        if np.any(raw['flags'] & (2 | 4)):
            capture_issues.append('原始帧扫描方向/首转换丢弃配置不符')
        if raw_audit['long_interval_count']:
            capture_issues.append('全段存在超过中位帧间隔2.5倍的时间间隙')
        if transport.get('frames') != len(raw):
            capture_issues.append('接收帧数与原始文件不一致或缺失')
    except (OSError, ValueError, TypeError) as ex:
        capture_issues.append('原始EG23/CRC核验失败：' + str(ex))
    capture_issues, protocol_issues = _unique(capture_issues), _unique(protocol_issues)
    global_issues = capture_issues + protocol_issues
    source = protocol.get('source', 'UNKNOWN')
    source_issues = [] if source in ('HUMAN_VALIDATION', 'REAL_EEG') else ['非真人或未知来源，仅作软件验证']
    complete = protocol.get('complete') is True
    rows, audits = [], []
    for trial in trials:
        gain, gain_basis = _actual_gain(trial, protocol)
        review = reviews[trial['index']]
        manual = _manual_issues(review)
        for electrode in ELECTRODES:
            channel = channels.index(electrode) if electrode in channels else None
            base, prep = {}, {}
            if raw is not None and channel is not None and trial['_timing_valid']:
                base = _window(raw, trial['baseline_start_us'] + 500000, trial['baseline_start_us'] + 2500000, channel, gain)
                prep = _window(raw, trial['preparation_start_us'] + 1000000, trial['preparation_start_us'] + 3000000, channel, gain)
            automatic = list(global_issues)
            automatic += ['基线：' + x for x in base.get('issues', ['无法计算基线窗'])]
            automatic += ['准备：' + x for x in prep.get('issues', ['无法计算准备窗'])]
            if not trial['complete']:
                automatic.append('试次未完成')
            if not complete:
                automatic.append('会话未完整完成；局部数值仅留作审计')
            if gain != 12:
                automatic.append('实际增益不是本协议要求的12或未知')
            if gain_basis != 'trial_boundary_readbacks':
                automatic.append('本轮增益缺少独立前后读回')
            for key in ('operator_marks', 'observer_marks'):
                if trial.get(key):
                    automatic.append('观察员已记录本轮动作/信号问题，保留标记并排除')
            row = dict(index=trial['index'], block=trial['block'], role=trial['role'],
                instruction_label=trial['label'], electrode=electrode, hardware_channel_zero_based=channel,
                hardware_number_one_based=channel + 1 if channel is not None else None,
                source=source, subject_id=protocol.get('subject_id'), date=protocol.get('date'),
                side=protocol.get('side'), actual_gain=gain, gain_basis=gain_basis,
                actual_reference=protocol.get('reference'), power_unit='nominal_uV_squared',
                baseline_actual_hz=base.get('actual_hz'), preparation_actual_hz=prep.get('actual_hz'))
            for band in ('beta', 'mu'):
                b, p = base.get('powers', {}).get(band), prep.get('powers', {}).get(band)
                db = 10 * math.log10(p / b) if b and p and b > 0 and p > 0 else None
                row.update({band + '_baseline_power_uv2': b, band + '_preparation_power_uv2': p, band + '_db': db})
                if db is None or not math.isfinite(db):
                    automatic.append(band + '功率比无法计算')
            automatic = _unique(automatic)
            all_issues = _unique(automatic + manual + source_issues + (['练习轮不纳入研究'] if trial['role'] == 'practice' else []))
            row.update(automatic_qc_pass=not automatic, manual_review_pass=not manual,
                research_included=not all_issues, exclusion_reasons='；'.join(all_issues),
                automatic_exclusion_reasons='；'.join(automatic), manual_exclusion_reasons='；'.join(manual),
                review=review, analysis_version=VERSION, analysis_config_sha256=config_hash())
            rows.append(row)
            audits.append(dict(index=trial['index'], electrode=electrode, baseline=base, preparation=prep))
    summaries, contrasts = _summary(rows)
    included = sum(r['research_included'] for r in rows if r['electrode'] == 'Cz')
    if global_issues or not complete:
        status = 'INVALID_OR_INCOMPLETE_CAPTURE'
    elif source_issues:
        status = 'SOFTWARE_OR_UNKNOWN_SOURCE'
    elif not included:
        status = 'PENDING_REVIEW_OR_INSUFFICIENT_CLEAN_DATA'
    else:
        status = 'DESCRIPTIVE_RESULTS_ONLY'
    result = dict(schema='RC12_GAIT_ANALYSIS_V1_1', version=VERSION,
        analysis_config=ANALYSIS_CONFIG, analysis_config_sha256=config_hash(),
        subject_id=protocol.get('subject_id'), date=protocol.get('date'), side=protocol.get('side'),
        source=source, mode=protocol.get('mode'), purpose=protocol.get('purpose'),
        protocol_version=protocol.get('version'), acquisition_schedule={k:protocol.get(k) for k in ('rest_every_trials','display_revision','instruction_revision')},
        channels=channels, mapping_id=protocol.get('mapping_id'), reference=protocol.get('reference'),
        complete=complete, raw_crc_verified=crc_verified, raw_audit=raw_audit,
        capture_issues=capture_issues, protocol_issues=protocol_issues,
        decision=dict(code=status, primary_included_trials=included, physiological_success_assumed=False,
                      classification_computed=False, temporal_lead_claim=False),
        trial_metrics=rows, condition_summary=summaries, condition_contrasts=contrasts,
        interpretation_limits=LIMITS)
    out = _new_output(folder / 'analysis')
    result.update(output_dir=str(out), report_path=str(out / 'report.html'))
    originals = {}
    for name in ('protocol.json', 'capture/raw_eg23.bin', 'capture/transport.json', 'trial_reviews.csv'):
        p = folder / name
        if p.is_file():
            originals[name] = dict(sha256=_sha(p), bytes=p.stat().st_size)
    provenance = dict(original_folder=str(folder), original_files=originals,
        review_source=str(review_file) if review_file else 'protocol_embedded_or_unknown',
        review_sha256=_sha(review_file) if review_file else None,
        analysis_program_sha256=_sha(__file__), analysis_config_sha256=config_hash(),
        created_utc=datetime.now(timezone.utc).isoformat(), original_files_modified=False)
    _save(out / 'gaitprep_analysis.json', result)
    _save(out / 'provenance.json', provenance)
    _save(out / 'window_audit.json', audits)
    _csv(out / 'trial_reviews_EDITABLE.csv', reviews.values(), REVIEW_FIELDS)
    _csv(out / 'trial_neural_metrics.csv', rows, [k for k in rows[0] if k not in ('review', 'actual_reference')] if rows else ['index'])
    _csv(out / 'condition_summary.csv', summaries, summaries[0].keys() if summaries else ['role'])
    _csv(out / 'condition_contrast.csv', contrasts, contrasts[0].keys() if contrasts else ['role'])
    _report(out, result)
    files = ('gaitprep_analysis.json', 'provenance.json', 'window_audit.json', 'trial_neural_metrics.csv', 'condition_summary.csv', 'condition_contrast.csv', 'report.txt', 'report.html')
    _save(out / 'manifest.json', dict(version=VERSION, files={name: _sha(out / name) for name in files}))
    return result


def _report(out, result):
    lines = ['起步准备脑电独立分析', '结果状态：' + result['decision']['code'],
             '受试者={}；真实日期={}；Cz纳入{}轮。'.format(result['subject_id'], result['date'], result['decision']['primary_included_trials']),
             '每轮先求10log10(准备/静站任务功率÷提示前基线功率)，再按用途和条件汇总。',
             '校准轮与锁定测试轮分别报告，不自动计算分类准确率或显著性。', '', '完整性/协议问题：']
    lines += result['capture_issues'] + result['protocol_issues'] or ['未检出上述问题，但不等于无伪迹或产生神经效应。']
    lines += ['', '用途 | 通道 | 频带 | 静站纳入 | 准备纳入 | 准备−静站平均dB']
    for row in result['condition_contrasts']:
        lines.append(' | '.join(str(row[k]) for k in ('role', 'electrode', 'band', 'quiet_trials', 'prepare_trials', 'prepare_minus_quiet_mean_db')))
    lines += ['', '解释边界：', *LIMITS, '', '逐轮纳入和排除原因见trial_neural_metrics.csv；人工复核填trial_reviews_EDITABLE.csv后重新分析，原结果保留。']
    text = '\n'.join(lines)
    (out / 'report.txt').write_text(text, encoding='utf-8-sig')
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>起步准备脑电分析</title><style>body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;max-width:1100px;margin:32px auto;padding:16px;color:#183445}pre{white-space:pre-wrap;overflow-wrap:anywhere}h1{font-size:25px}</style><h1>起步准备脑电分析</h1><pre>' + html.escape(text) + '</pre></html>'
    (out / 'report.html').write_text(page, encoding='utf-8')


def aggregate(folders, output):
    """Describe independent dates and roles; no classifier is silently trained."""
    loaded, hashes, identities = [], set(), set()
    for source in folders:
        path = Path(source).expanduser().resolve()
        if not (path / 'gaitprep_analysis.json').is_file():
            path = Path(analyze(path)['output_dir'])
        manifest = _json(path / 'manifest.json')
        if manifest.get('version') != VERSION:
            raise ValueError('分析版本不同')
        for name, digest in manifest.get('files', {}).items():
            file = (path / name).resolve()
            if path not in file.parents or not file.is_file() or _sha(file) != digest:
                raise ValueError('分析结果缺失或被修改，请重新分析')
        if not {'gaitprep_analysis.json', 'provenance.json', 'trial_neural_metrics.csv'}.issubset(manifest.get('files', {})):
            raise ValueError('结果校验清单不完整')
        result, provenance = _json(path / 'gaitprep_analysis.json'), _json(path / 'provenance.json')
        if result.get('analysis_config_sha256') != config_hash():
            raise ValueError('跨日分析配置不一致')
        if result.get('source') not in ('HUMAN_VALIDATION', 'REAL_EEG'):
            raise ValueError('模拟或未知来源不能进入真人跨日汇总')
        raw_hash = provenance.get('original_files', {}).get('capture/raw_eg23.bin', {}).get('sha256')
        if not raw_hash or raw_hash in hashes:
            raise ValueError('原始数据hash缺失或重复导入同一会话')
        hashes.add(raw_hash)
        identity = {k: result.get(k) for k in ('subject_id', 'side', 'channels', 'reference', 'mapping_id', 'protocol_version', 'acquisition_schedule')}
        identities.add(json.dumps(identity, sort_keys=True, ensure_ascii=False))
        try:
            datetime.strptime(result.get('date', ''), '%Y-%m-%d')
        except (ValueError, TypeError) as ex:
            raise ValueError('跨日汇总需要真实采集日期') from ex
        loaded.append((path, result, provenance))
    if not loaded or len(identities) != 1:
        raise ValueError('必须使用相同受试者、侧别、映射、参考、休息/画面协议；不同条件请分开分析')
    output = Path(output).expanduser().resolve()
    for path, _, provenance in loaded:
        original = Path(provenance['original_folder']).resolve()
        if output == original or original in output.parents or output == path or path in output.parents:
            raise ValueError('跨日输出必须位于所有原始会话和结果目录之外')
    daily = []
    dates = sorted({r['date'] for _, r, _ in loaded})
    pending = []
    roles_by_day = {}
    for day in dates:
        day_results = [r for _, r, _ in loaded if r['date'] == day]
        rows = [row for r in day_results for row in r['trial_metrics']]
        roles = {row['role'] for row in rows}
        roles_by_day[day] = roles
        if 'development' in roles and 'locked_test' in roles:
            pending.append(day + '同时存在开发和测试，不能称为独立测试日期')
        _, comparisons = _summary(rows)
        daily += [dict(c, date=day) for c in comparisons]
        if any(r['capture_issues'] or r['protocol_issues'] or not r['complete'] for r in day_results):
            pending.append(day + '存在不完整或配置/协议异常会话；保留日期但不自动恢复纳入')
    development = [day for day in dates if 'development' in roles_by_day[day]]
    test = [day for day in dates if 'locked_test' in roles_by_day[day]]
    if len(development) < 2 or len(test) < 2:
        pending.append('少于2个开发日期或2个后续独立测试日期；正式研究计划建议2+6')
    if development and test and max(development) >= min(test):
        pending.append('测试日期未全部晚于开发日期')
    out = _new_output(output)
    result = dict(version=VERSION, subject_id=loaded[0][1]['subject_id'], subject_count=1,
        analysis_config_sha256=config_hash(), dates=dates, daily_contrasts=daily,
        pending_reasons=_unique(pending), classification_computed=False,
        calibration_benefit_estimated=False, independent_test_valid=not pending,
        note='本入口只提供逐日逐用途描述；校准收益须冻结模型后对相同locked_test试次比较，尚未计算。',
        output_dir=str(out), report_path=str(out / 'crossday_report.txt'),
        inputs=[dict(path=str(path), manifest_sha256=_sha(path / 'manifest.json')) for path, _, _ in loaded])
    _save(out / 'crossday_analysis.json', result)
    _csv(out / 'daily_contrasts.csv', daily, daily[0].keys() if daily else ['date'])
    lines = ['单人跨日脑电描述性汇总', result['note'], '受试者始终为1；日期=' + ', '.join(dates), *result['pending_reasons'],
             '逐日、逐用途和条件差值见daily_contrasts.csv。未执行显著性检验、未输出分类成功。']
    (out / 'crossday_report.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='RC12起步准备独立分析；不修改原始文件')
    parser.add_argument('folder', nargs='?')
    parser.add_argument('--review')
    parser.add_argument('--aggregate', nargs='+', metavar='RESULT_FOLDER')
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    if args.aggregate:
        if not args.output:
            parser.error('--aggregate必须指定--output')
        result = aggregate(args.aggregate, args.output)
    else:
        if not args.folder:
            parser.error('请提供会话文件夹')
        result = analyze(args.folder, args.review)
    print(json.dumps({'output_dir': result['output_dir'], 'report_path': result['report_path'],
                      'decision': result.get('decision')}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
