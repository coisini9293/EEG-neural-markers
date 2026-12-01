"""Read-only signal screening using the fixed Alpha 4-second QC rules.

This module never controls the device, changes gain, or rewrites raw samples.
``raw`` must be the DTYPE array returned by the CRC-validating ``read_raw``;
live tuples must already have passed Receiver's parser and frame guard. Frame
flags are checked here, but boot ID, actual gain, register readback and command
IDs require the controller's HTTP status guard. Passing is signal screening,
not proof of physiological origin or motor-imagery classification accuracy.
"""
import math

import numpy as np

from eeg_alpha_analysis import QC, _epoch, _raw_audit
from eeg_timing_analysis import CHANNELS, DTYPE


REQUIRED_MI = ('C3', 'C4', 'Cz')
REQUIRED_ALPHA = ('O2',)
WINDOW_US = int(QC['epoch_seconds'] * 1_000_000)
SCREEN_US = 30_000_000
FULL_SCALE_CODE = 8388607


def _unique(values):
    return list(dict.fromkeys(values))


def _check_input(raw, gain):
    if not isinstance(raw, np.ndarray) or raw.ndim != 1 or raw.dtype != DTYPE:
        raise ValueError('raw 必须是一维 EG23 DTYPE 数组。')
    if not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
        raise ValueError('gain 必须为已由设备状态确认的有限正数。')


def _audit(raw, begin, end):
    """Full requested interval, including the two seconds outside epoch QC."""
    if not len(raw):
        return dict(frame_count=0, device_hz=None, issues=['区间内没有有效原始帧'])
    audit = _raw_audit(raw, expected_profile=2)
    issues = list(audit['issues'])
    if not np.all(raw['magic'] == b'EG23'):
        issues.append('原始帧头不符')
    if np.any(raw['end'] < raw['start']):
        issues.append('扫描结束时标早于开始时标')
    if np.any((raw['code'] < -(1 << 23)) | (raw['code'] >= (1 << 23))):
        issues.append('原始ADC码超出24位范围')
    if np.any(raw['flags'] & (2 | 4)):
        issues.append('扫描顺序或首转换丢弃配置不符')
    if int(raw['start'][0]) - begin > 25000 or end - int(raw['start'][-1]) > 25000:
        issues.append('完整区间边缘覆盖不足')
    if audit.get('long_interval_count'):
        issues.append('完整区间存在超过中位间隔2.5倍的断续')
    audit['issues'] = _unique(issues)
    audit['crc_validation'] = 'caller_read_raw_or_Receiver_parser_required'
    audit['device_status_validation'] = 'controller_HTTP_guard_required'
    return audit


def _rows(raw, epochs, gain, minimum_clean, global_issues):
    scale_uv = 2.5e6 / (gain * FULL_SCALE_CODE)
    rows = []
    for ch, electrode in enumerate(CHANNELS):
        code = raw['code'][:, ch].astype(np.int64)
        uv = code.astype(float) * scale_uv
        near = int(np.count_nonzero(np.abs(code) >= QC['near_rail_fraction_of_full_scale'] * FULL_SCALE_CODE))
        exact = int(np.count_nonzero((code == FULL_SCALE_CODE) | (code == -(1 << 23))))
        metrics = [e['channels'][ch] for e in epochs if len(e['channels']) == len(CHANNELS)]
        clean = sum(bool(m.get('clean')) for m in metrics)
        rms = [m['band_1_40_rms_uv'] for m in metrics if m.get('band_1_40_rms_uv') is not None]
        issues = [s for m in metrics for s in m.get('issues', [])]
        issues += [s for e in epochs for s in e.get('issues', [])]
        blocking = list(global_issues)
        if near:
            blocking.append('完整区间原始近轨或饱和')
        if clean < minimum_clean:
            blocking.append(f'合格4秒窗不足：{clean}/{len(epochs)}，至少需要{minimum_clean}窗')
        issues.extend(blocking)
        peak = float(np.max(np.abs(code)) / FULL_SCALE_CODE) if len(code) else None
        rows.append(dict(
            channel=ch, electrode=electrode, clean_windows=int(clean), total_windows=len(epochs),
            usable=not blocking, dc_median_mv=float(np.median(uv) / 1000) if len(uv) else None,
            peak_fraction=peak, peak_percent=100 * peak if peak is not None else None,
            max_abs_mv=float(np.max(np.abs(uv)) / 1000) if len(uv) else None,
            full_scale_mv=2500 / gain, near_rail_count=near, exact_rail_count=exact,
            rms_uv=float(np.median(rms)) if rms else None,
            rms_uv_max=float(max(rms)) if rms else None,
            step_uv=float(np.max(np.abs(np.diff(uv)))) if len(uv) > 1 else None,
            issues=_unique(issues), blocking_issues=_unique(blocking)))
    return rows


def _screen(raw, begin, end, gain, count, minimum_clean, extra_issues=()):
    selected = raw[(raw['start'] >= begin) & (raw['start'] < end)]
    audit = _audit(selected, begin, end)
    issues = _unique([*extra_issues, *audit['issues']])
    # Avoid running interpolation/PSD on structurally impossible sample fields.
    bad_fields = bool(len(selected) and (
        np.any(selected['end'] < selected['start']) or
        np.any((selected['code'] < -(1 << 23)) | (selected['code'] >= (1 << 23)))))
    epochs = []
    for index in range(count):
        start = begin + index * WINDOW_US
        if bad_fields:
            epoch = dict(index=index, start_us=start, end_us=start + WINDOW_US,
                         frame_count=0, channels=[], issues=['原始帧字段越界，未作频谱计算'])
        else:
            epoch = _epoch(selected, start, start + WINDOW_US, gain, index)
        # Screening keeps QC metrics, not the unrelated Alpha PSD arrays.
        for channel in epoch['channels']:
            channel.pop('psd_frequency_hz', None)
            channel.pop('psd_uv2_per_hz', None)
        epochs.append(epoch)
    rows = _rows(selected, epochs, gain, minimum_clean, issues)
    return dict(
        purpose='screening_not_physiology', begin_us=int(begin), end_us=int(end),
        requested_seconds=(end - begin) / 1e6, gain=gain,
        channels=rows, issues=issues, audit=audit, epochs=epochs,
        qc=dict(QC), required_mi_channels=list(REQUIRED_MI), required_alpha_channels=list(REQUIRED_ALPHA),
        minimum_clean_windows=minimum_clean, total_windows=count,
        analyzed_epoch_seconds=count * QC['epoch_seconds'],
        omitted_tail_seconds=max(0., (end - begin) / 1e6 - count * QC['epoch_seconds']),
        tail_policy='尾段不计4秒窗RMS；仍计原始DC、量程、最大跳变、时序及逐帧状态',
        rms_summary='所有可计算4秒窗RMS的中位数；含未通过通道QC的窗',
        status_scope='逐帧NOTIFY、RLD OFF、无转换失败、正向扫描且不丢弃首转换；HTTP状态另由控制器核验')


def summarize(raw, begin_us, end_us, gain=12):
    """Screen exactly 30 seconds: seven 4-s epochs plus an audited 2-s tail.

Each target electrode needs >=5/7 clean epochs and no near-rail sample anywhere
in the full 30 s. A bad non-target channel is reported without vetoing other
targets. ``issues`` on a channel may describe its allowed rejected epochs;
``blocking_issues`` and ``usable`` determine the actual screening decision.
"""
    _check_input(raw, gain)
    begin, end = int(begin_us), int(end_us)
    extra = []
    if end - begin != SCREEN_US:
        extra.append('正式短预检必须连续30秒；当前区间长度不符')
    result = _screen(raw, begin, end, gain, QC['expected_epochs_per_stage'], QC['minimum_clean_epochs'], extra)
    by_name = {r['electrode']: r for r in result['channels']}
    result['mi_ready'] = not result['issues'] and all(by_name[c]['usable'] for c in REQUIRED_MI)
    result['alpha_ready'] = not result['issues'] and all(by_name[c]['usable'] for c in REQUIRED_ALPHA)
    result['recommendation'] = (
        '运动想象目标通道通过本次短预检；可进入预定任务验证，尚不能据此宣告生理来源或分类有效。'
        if result['mi_ready'] else
        '先复核C3、C4、Cz未通过项目和采集完整性；调整接触后重做30秒预检。')
    return result


def live_metrics(frames, gain=12):
    """Latest fully observed 4 s of already parsed Receiver frame tuples.

The newest frame is an end-boundary witness; no future timestamp or samples
are synthesized. A four-second display cannot pass the 30-second readiness
gate, so mi_ready/alpha_ready are always False in this live-only result.
"""
    raw = np.zeros(len(frames), dtype=DTYPE)
    for index, frame in enumerate(frames):
        if len(frame) != 32:
            raise ValueError('实时输入须为Receiver的32字段EG23帧元组。')
        raw['magic'][index] = frame[0]
        raw['seq'][index] = frame[1]
        raw['start'][index] = frame[2]
        raw['end'][index] = frame[3]
        raw['flags'][index] = frame[4]
        raw['offset'][index] = frame[7:15]
        raw['code'][index] = frame[15:31]
        raw['crc'][index] = frame[31]
    _check_input(raw, gain)
    end = int(raw['start'][-1]) if len(raw) else 0
    begin = end - WINDOW_US
    extra = []
    if len(raw) < 2 or end - int(raw['start'][0]) < WINDOW_US:
        extra.append('正在积累完整4秒实时窗口')
    result = _screen(raw, begin, end, gain, 1, 1, extra)
    result.update(window_ready=not result['issues'], live_only=True, mi_ready=False, alpha_ready=False)
    result['recommendation'] = '实时4秒窗口仅供接触调整；须完成30秒预检后判定可用。'
    return result
