"""Predeclared, paired-window exploratory left/right motor-imagery review.

The retained raw EG23 stream is never edited. This module shares the Alpha
window QC and real-slot-timestamp spectrum implementation. It estimates band
power changes, not classification accuracy, neural provenance, or clinical
readiness. Practice trials never enter the formal summaries.
"""
from pathlib import Path
from collections import Counter
import html
import json
import math

import numpy as np

from eeg_alpha_analysis import QC, _epoch, _raw_audit, _status_issues
from eeg_timing_analysis import CHANNELS, read_raw


VERSION = 'RC12_MI_PILOT_ANALYSIS_V1'
LABELS = ('LEFT', 'RIGHT')
PRIMARY = ('C3', 'C4')
SUPPORT = ('Cz',)
BANDS = {'mu_8_13': 'alpha_8_13_power_uv2', 'beta_15_25': 'beta_15_25_power_uv2'}
EXPECTED_PER_CLASS = 20
MINIMUM_PAIRED_PER_CLASS = 14
TRANSPORT_KEYS = ('crc_errors', 'resync_bytes', 'invalid_frames', 'sequence_gaps',
                  'duplicates', 'backwards')
NOTICE = ('本程序是运动想象预实验的操作性数据筛查；每类至少14/20个C3与C4共同合格试次，'
          '仅表示达到预设可分析数据量，不表示发现运动想象生理效应、分类成功或通过临床验收。')
TIMING_LIMIT = ('事件使用电脑提示与设备时标关联，尚未通过光电二极管/硬件触发测量实际呈现延迟。'
                '仅用于秒级频带功率探索；不能据此声称毫秒级事件相关电位或运动起始潜伏期准确。'
                '多路扫描存在槽位时间差，不能当作16路严格同时采样。')


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('JSON顶层必须为对象')
    return value


def _unique(items):
    return list(dict.fromkeys(items))


def _stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, median=None, q25=None, q75=None)
    return dict(n=len(values), median=float(np.median(values)),
                q25=float(np.percentile(values, 25)), q75=float(np.percentile(values, 75)))


def _power_change(baseline, imagery):
    """No epsilon is injected into zero-power baselines to manufacture ratios."""
    result = dict(baseline_power_uv2=baseline, imagery_power_uv2=imagery,
                  valid=False, percent_change=None, log_ratio=None, change_db=None)
    if baseline is None or imagery is None:
        result['reason'] = '缺少频带功率'
    elif not (math.isfinite(baseline) and math.isfinite(imagery)):
        result['reason'] = '频带功率不是有限数值'
    elif baseline <= 0 or imagery <= 0:
        result['reason'] = '频带功率非正，不能计算对数比值'
    else:
        log_ratio = math.log(imagery) - math.log(baseline)
        # Raw ADC range bounds make overflow implausible, but never export NaN.
        try:
            percent = 100 * math.expm1(log_ratio)
        except OverflowError:
            percent = float('inf')
        if not math.isfinite(percent):
            result['reason'] = '功率比值超出有限数值范围'
        else:
            result.update(valid=True, percent_change=percent, log_ratio=log_ratio,
                          change_db=10 * log_ratio / math.log(10))
    return result


def _trial(raw, item):
    baseline = _epoch(raw, item['baseline_start_us'], item['baseline_end_us'], 12, 0)
    imagery = _epoch(raw, item['imagery_start_us'], item['imagery_end_us'], 12, 1)
    result = {key: item[key] for key in ('index', 'label', 'practice', 'block', 'complete',
              'baseline_start_us', 'baseline_end_us', 'imagery_start_us', 'imagery_end_us')}
    result['operator_marked'] = item.get('operator_marked', False)
    result['operator_marks'] = item.get('operator_marks', [])
    result.update(baseline=baseline, imagery=imagery, channels=[], shared_primary_clean=False)
    before = {c['electrode']: c for c in baseline['channels']}
    after = {c['electrode']: c for c in imagery['channels']}
    for electrode in CHANNELS:
        b, a = before.get(electrode, {}), after.get(electrode, {})
        issues = list(baseline['issues']) + list(imagery['issues'])
        issues += ['基线：' + v for v in b.get('issues', [])]
        issues += ['想象：' + v for v in a.get('issues', [])]
        if not b or not a:
            issues.append('基线或想象窗缺少通道指标')
        if not item['complete']:
            issues.append('试次未完成')
        paired_qc_clean = bool(item['complete'] and b.get('clean') and a.get('clean') and not issues)
        if result['operator_marked']:
            issues.append('观察员标记本试次动作或干扰，预先约定排除')
        paired_clean = paired_qc_clean and not result['operator_marked']
        bands = {}
        for band, key in BANDS.items():
            metric = _power_change(b.get(key), a.get(key))
            metric['included'] = bool(paired_clean and metric['valid'])
            bands[band] = metric
        ratio_valid = all(band['valid'] for band in bands.values())
        if paired_clean and not ratio_valid:
            issues.append('固定频带功率不足以形成有效比值')
        result['channels'].append(dict(electrode=electrode, paired_qc_clean=paired_qc_clean,
                                      paired_clean=bool(paired_clean and ratio_valid),
                                      issues=_unique(issues), bands=bands))
    by_name = {c['electrode']: c for c in result['channels']}
    result['shared_primary_clean'] = all(by_name[c]['paired_clean'] for c in PRIMARY)
    result['included_in_formal_comparison'] = bool(not item['practice'] and
                                                 result['shared_primary_clean'])
    return result


def _summarize(trials, blocks):
    summaries = []
    for label in LABELS:
        for electrode in (*PRIMARY, *SUPPORT):
            for block in [None, *blocks]:
                candidates = [t for t in trials if not t['practice'] and t['label'] == label
                              and (block is None or t['block'] == block)]
                shared = [t for t in candidates if t['shared_primary_clean']]
                metrics = [next(c for c in t['channels'] if c['electrode'] == electrode)
                           for t in shared]
                metrics = [c for c in metrics if c['paired_clean']]
                band_rows = {}
                for band in BANDS:
                    band_rows[band] = {key: _stats([c['bands'][band][key] for c in metrics])
                                      for key in ('baseline_power_uv2', 'imagery_power_uv2',
                                                  'percent_change', 'log_ratio', 'change_db')}
                summaries.append(dict(label=label, electrode=electrode, block=block,
                                      recorded_trials=len(candidates),
                                      shared_primary_clean_trials=len(shared),
                                      channel_paired_trials=len(metrics), bands=band_rows))
    return summaries


def _repeatability(summaries, blocks):
    rows = []
    for label in LABELS:
        for electrode in (*PRIMARY, *SUPPORT):
            for band in BANDS:
                selected = [next((s for s in summaries if s['label'] == label and
                                 s['electrode'] == electrode and s['block'] == block), None)
                            for block in blocks]
                medians = [s['bands'][band]['change_db']['median'] if s else None for s in selected]
                counts = [s['channel_paired_trials'] if s else 0 for s in selected]
                if len(medians) != 2 or any(v is None for v in medians):
                    direction = '不足两块可描述数据'
                elif all(v < 0 for v in medians):
                    direction = '两块中位数均下降'
                elif all(v > 0 for v in medians):
                    direction = '两块中位数均上升'
                elif all(v == 0 for v in medians):
                    direction = '两块中位数均为零'
                else:
                    direction = '两块方向不同或含零'
                rows.append(dict(label=label, electrode=electrode, band=band, blocks=blocks,
                                 paired_counts=counts, median_change_db=medians,
                                 descriptive_direction=direction,
                                 confirmatory_evidence=False))
    return rows


def _validate_trials(protocol, issues):
    trials = protocol.get('trials', [])
    if not isinstance(trials, list):
        issues.append('trials字段不是列表')
        return [], []
    valid, seen, last_end = [], set(), None
    for number, source in enumerate(trials):
        try:
            if not isinstance(source, dict):
                raise ValueError('试次不是对象')
            item = dict(source)
            if type(item.get('index')) is not int or item['index'] < 0 or item['index'] in seen:
                raise ValueError('试次编号不是唯一非负整数')
            seen.add(item['index'])
            if item.get('label') not in LABELS or type(item.get('practice')) is not bool:
                raise ValueError('任务类别或练习标记无效')
            if type(item.get('block')) is not int or type(item.get('complete')) is not bool:
                raise ValueError('分块编号或完成标记无效')
            if type(item.get('operator_marked', False)) is not bool:
                raise ValueError('观察员排除标记不是布尔值')
            if not isinstance(item.get('operator_marks', []), list):
                raise ValueError('观察员备注不是列表')
            keys = ('baseline_start_us', 'baseline_end_us', 'imagery_start_us', 'imagery_end_us')
            if not all(type(item.get(k)) is int and item[k] >= 0 for k in keys):
                raise ValueError('设备事件时标缺失或不是非负整数')
            b0, b1, m0, m1 = [item[k] for k in keys]
            if b1 - b0 != 4_000_000 or m1 - m0 != 4_000_000:
                raise ValueError('基线和想象分析窗必须各为4秒')
            if m0 - b1 < 1_000_000:
                raise ValueError('想象分析窗前未排除至少1秒提示过渡')
            if last_end is not None and b0 < last_end:
                raise ValueError('试次分析时标重叠或倒退')
            last_end = m1
            valid.append(item)
        except (ValueError, TypeError, KeyError) as ex:
            issues.append('试次条目{}无效：{}'.format(number, ex))
    formal = [t for t in valid if not t['practice']]
    practice = [t for t in valid if t['practice']]
    blocks = sorted({t['block'] for t in formal})
    if len(formal) != 40 or Counter(t['label'] for t in formal) != {'LEFT': 20, 'RIGHT': 20}:
        issues.append('正式试次未达到左右各20、总计40的预设方案')
    if len(blocks) != 2 or any(Counter(t['label'] for t in formal if t['block'] == block)
                              != {'LEFT': 10, 'RIGHT': 10} for block in blocks):
        issues.append('正式试次不是两块、每块左右各10次')
    if len(practice) != 4:
        issues.append('练习试次数量不是4次（练习始终不纳入正式汇总）')
    if any(not t['complete'] for t in valid):
        issues.append('存在未完成试次')
    return valid, blocks


def _transport_audit(folder, protocol, result):
    embedded = protocol.get('transport')
    disk = None
    if (folder / 'capture' / 'transport.json').exists():
        try:
            disk = _read_json(folder / 'capture' / 'transport.json')
        except (OSError, ValueError) as ex:
            result['capture_issues'].append('接收报告无法读取：' + str(ex))
    transport = embedded if isinstance(embedded, dict) else disk
    if not isinstance(transport, dict):
        result['capture_issues'].append('缺少可核对的接收完整性报告')
        return
    result['transport'] = transport
    for key in TRANSPORT_KEYS:
        if type(transport.get(key)) is not int or transport[key] != 0:
            result['capture_issues'].append('接收完整性计数缺失或非零：' + key)
    if transport.get('error'):
        result['capture_issues'].append('采集接收错误：' + str(transport['error']))
    if isinstance(embedded, dict) and disk is not None:
        for key in (*TRANSPORT_KEYS, 'frames'):
            if embedded.get(key) != disk.get(key):
                result['capture_issues'].append('协议与接收报告不一致：' + key)


def _decide(result):
    if not result['complete']:
        code, text = 'INCOMPLETE', '本次是未完成记录，仅保留试次质量与探索性数值，不能标为数据量达标。'
    elif result['capture_issues'] or result['protocol_issues']:
        code, text = 'INVALID_CAPTURE', '采集完整性、配置或协议核验存在问题；不据此作左右手任务效应结论。'
    elif not all(v >= MINIMUM_PAIRED_PER_CLASS for v in result['shared_clean_counts'].values()):
        code, text = 'INSUFFICIENT_CLEAN_TRIALS', '左右类至少一类不足14个C3/C4共同合格试次，未达到预设可分析数据量。'
    else:
        code, text = 'OPERATIONAL_MINIMUM_MET', '达到预设可分析数据量：两类均至少14/20个C3/C4共同合格试次；这不表示运动想象效应或分类已验证。'
    return dict(code=code, text=text, operational_minimum_met=code == 'OPERATIONAL_MINIMUM_MET',
                physiological_effect_confirmed=False, classification_validated=False,
                next_step=('复核两块方向、幅度及可见运动记录，保留相同协议后跨时段重复；本结果不支持报告分类准确率。'
                           if code == 'OPERATIONAL_MINIMUM_MET' else
                           '先根据通道与试次QC定位问题；保留现有数据，不通过放宽阈值或挑选效应大的试次补足数量。'))


def analyze(folder):
    """Return analysis dict and write mi_analysis.json, report.txt/report.html.

    Expected input: protocol.json, capture/raw_eg23.bin; transport can be saved
    in protocol.transport, capture/transport.json, or both (then cross-checked).
    Malformed/truncated raw data produces a failure report, never a success.
    """
    folder = Path(folder)
    result = dict(version=VERSION, channels=list(CHANNELS), primary_channels=list(PRIMARY),
                  support_channels=list(SUPPORT), expected_trials_per_class=EXPECTED_PER_CLASS,
                  minimum_shared_clean_trials_per_class=MINIMUM_PAIRED_PER_CLASS,
                  qc_rules=dict(QC), qc_notice=NOTICE, capture_issues=[], protocol_issues=[],
                  trials=[], summaries=[], block_repeatability=[], shared_clean_counts={k: 0 for k in LABELS},
                  complete=False, no_common_average_reference=True, no_notch=True,
                  thresholds_changed_after_observation=False, emg_recorded=False,
                  physiological_source_independently_confirmed=False,
                  timing_limitation=TIMING_LIMIT,
                  spectrum_method='每试次基线与想象各4秒；每通道使用真实槽位设备时标，在分析副本插值、'
                  '线性去趋势并做单段Hann功率谱。频带左闭右开：[8,13)、[15,25)Hz。',
                  change_definition='百分比=100×(想象功率/基线功率−1)；log_ratio=ln(想象功率/基线功率)；'
                  'change_db=10log10(想象功率/基线功率)。先逐试次求变化，再取中位数。')
    try:
        protocol = _read_json(folder / 'protocol.json')
    except (OSError, ValueError) as ex:
        protocol = {}
        result['protocol_issues'].append('协议无法读取：' + str(ex))
    result['complete'] = protocol.get('complete') is True
    result['stop_reason'] = protocol.get('stop_reason', '')
    result['protocol_timing_limitation'] = protocol.get('timing_limitation', '')
    result['prechecks'] = protocol.get('prechecks', {})
    result['operator_observations'] = protocol.get('operator_observations', [])
    if protocol.get('gain') != 12 or protocol.get('expected_profile') != 2:
        result['protocol_issues'].append('协议必须固定为12倍增益、NOTIFY模式2')
    if protocol.get('channels') != CHANNELS:
        result['protocol_issues'].append('广域16通道映射缺失或不符')
    valid, blocks = _validate_trials(protocol, result['protocol_issues'])
    result['blocks'] = blocks
    result['formal_trials_recorded'] = sum(not t['practice'] for t in valid)
    result['practice_trials_recorded'] = sum(t['practice'] for t in valid)
    result['operator_excluded_formal_trials'] = sum(not t['practice'] and t.get('operator_marked', False)
                                                   for t in valid)
    try:
        result['capture_issues'].extend(_status_issues(protocol))
    except (ValueError, TypeError, AttributeError) as ex:
        result['capture_issues'].append('设备初末状态字段无效：' + str(ex))
    _transport_audit(folder, protocol, result)
    try:
        raw = read_raw(folder / 'capture' / 'raw_eg23.bin')
        result['raw_crc_verified'] = True
        result['raw_audit'] = _raw_audit(raw, 2)
        result['capture_issues'].extend(result['raw_audit']['issues'])
        if result.get('transport', {}).get('frames') != len(raw):
            result['capture_issues'].append('接收报告帧数与原始文件不一致或缺失')
        if result['raw_audit']['long_interval_count']:
            result['capture_issues'].append('全段存在超过中位帧间隔2.5倍的时间间隔')
        if protocol.get('gain') == 12:
            result['trials'] = [_trial(raw, item) for item in valid]
            result['shared_clean_counts'] = {
                label: sum(t['included_in_formal_comparison'] and t['label'] == label for t in result['trials'])
                for label in LABELS}
            result['summaries'] = _summarize(result['trials'], blocks)
            result['block_repeatability'] = _repeatability(result['summaries'], blocks)
    except (OSError, ValueError, TypeError, IndexError, FloatingPointError) as ex:
        result['raw_crc_verified'] = result.get('raw_crc_verified', False)
        result['capture_issues'].append('原始数据无法完整解析或分析：' + str(ex))
    result['capture_issues'] = _unique(result['capture_issues'])
    result['protocol_issues'] = _unique(result['protocol_issues'])
    result['decision'] = _decide(result)
    result['summary_inference_eligible'] = bool(result['complete'] and
                                              not result['capture_issues'] and not result['protocol_issues'])
    result['interpretation_limits'] = [
        NOTICE,
        '正式主比较固定使用C3/C4共同合格的同一批试次；Cz在这批试次中还需自身合格，因此其数量可能更少。',
        '全部16通道和练习试次保留QC，但练习不纳入正式汇总；不根据功率变化方向选择试次或改选通道。',
        '负的功率变化可与ERD方向相容，正值可与ERS方向相容；仅凭方向不能证明神经来源或运动意图识别成功。',
        '8–13Hz中央频段变化不是后部Alpha的自动替代证明；15–25Hz变化也可能受肌肉活动影响。',
        '未测量独立EMG，不能声称已排除或去除肌电；安静的外观不能排除细微肌肉收缩。',
        '观察员标记动作/干扰的试次保留原始数据与自动QC，但不纳入配对比较；人工观察不等于独立EMG测量。',
        '两块的方向仅为描述性重复性，不是两个独立被试，也没有进行显著性检验或分类验证。',
        '中断、配置或完整性问题时仍展示已保存窗口，但这些数值不能当作完整方案达标证据。',
        '近轨、跳变、幅差、RMS规则为预先固定的操作性筛查；原始电压按标称2.5V及增益12换算，未做外部幅值标定。',
        TIMING_LIMIT]
    # Validate serialization before publishing either report. allow_nan=False
    # protects all saved metrics from silently exporting undefined ratios.
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (folder / 'mi_analysis.json').write_text(encoded, encoding='utf-8')
    _write_reports(folder, result)
    return result


def _fmt(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def _write_reports(folder, result):
    lines = ['左右手运动想象预实验｜固定通道与配对窗口分析', result['decision']['text'],
             '结论代码：' + result['decision']['code'],
             '实测采样率：' + _fmt(result.get('raw_audit', {}).get('device_hz'), 3) + ' Hz',
             '已解析正式试次：{}；练习：{}（不纳入正式汇总）'.format(
                 result['formal_trials_recorded'], result['practice_trials_recorded']),
             'C3/C4共同合格：左手 {}/20，右手 {}/20；预设门槛每类14个。'.format(
                 result['shared_clean_counts']['LEFT'], result['shared_clean_counts']['RIGHT']),
             '预设配置：12倍增益、NOTIFY、RLD关闭；耳夹REF，AFz为RLD电极；实际状态见核验，身体接线须由操作者核对。',
             '未测量EMG，不计算分类准确率。', NOTICE, result['spectrum_method'], result['change_definition']]
    lines.append('观察员标记排除的正式试次：{}；标记不替代肌电测量。'.format(
        result['operator_excluded_formal_trials']))
    audit = result.get('raw_audit', {})
    audit_lines = [
        '全段原始数据核验：帧数={}；CRC校验={}；缺帧={}；重复={}；序号倒退={}。'.format(
            audit.get('frame_count', '未取得'), '已核对' if result.get('raw_crc_verified') else '未通过',
            audit.get('sequence_gaps', '未知'), audit.get('duplicates', '未知'),
            audit.get('sequence_backwards', '未知')),
        '模式不符帧={}；RLD开启帧={}；RLD故障帧={}；ADC转换失败帧={}。'.format(
            audit.get('profile_mismatch_frames', '未知'), audit.get('rld_on_frames', '未知'),
            audit.get('rld_fault_frames', '未知'), audit.get('adc_failure_frames', '未知')),
        '固定窗QC：近轨≥95%量程；跳变>100µV；去线性趋势后1%–99%幅差>200µV；'
        '1–40Hz RMS>75µV；原始码标准差<1；基线和想象窗均需通过。']
    lines.extend(audit_lines)
    problems = result['capture_issues'] + result['protocol_issues']
    if problems:
        lines += ['', '需复核的问题：', *problems]
    lines += ['', result['decision']['next_step'], '', '固定通道频带功率变化（逐试次变化的中位数）：',
              '类别 | 通道 | 分块 | 合格数 | 频带 | 百分比变化中位数 | dB变化中位数']
    summary_rows = []
    for row in result['summaries']:
        for band, metric in row['bands'].items():
            cells = [row['label'], row['electrode'], '全部' if row['block'] is None else str(row['block']),
                     str(row['channel_paired_trials']), band,
                     _fmt(metric['percent_change']['median']) + '%', _fmt(metric['change_db']['median'])]
            summary_rows.append(cells)
            lines.append(' | '.join(cells))
    lines += ['', '两块方向（描述性，不作自动生理通过判据）：']
    for row in result['block_repeatability']:
        lines.append('{} {} {}：{}；每块n={}，中位dB={}'.format(
            row['label'], row['electrode'], row['band'], row['descriptive_direction'],
            row['paired_counts'], [_fmt(v) for v in row['median_change_db']]))
    lines += ['', '试次QC：编号 | 类别 | 练习 | 分块 | C3/C4共同合格 | 各通道拒绝原因']
    trial_rows = []
    for trial in result['trials']:
        reasons = '; '.join(c['electrode'] + ': ' + '、'.join(c['issues'])
                            for c in trial['channels'] if not c['paired_clean']) or '所有通道配对窗合格'
        cells = [str(trial['index']), trial['label'], '练习' if trial['practice'] else '正式',
                 str(trial['block']), '是' if trial['shared_primary_clean'] else '否', reasons]
        trial_rows.append(cells)
        lines.append(' | '.join(cells))
    lines += ['', '解释边界：', *result['interpretation_limits'],
              '', '完整逐通道QC、基线/想象功率、百分比与自然对数比值见mi_analysis.json。']
    (folder / 'report.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    def table(headers, rows):
        return '<table><thead><tr>' + ''.join('<th>' + html.escape(v) + '</th>' for v in headers) + \
               '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>'
               for v in row) + '</tr>' for row in rows) + '</tbody></table>'
    content = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>运动想象预实验分析</title>'
    content += '<meta name="viewport" content="width=device-width,initial-scale=1"><style>'
    content += ('body{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#172c3a;background:#f6f8fa;'
                'max-width:1180px;margin:auto;padding:24px;line-height:1.65}h1{font-size:25px}'
                'table{border-collapse:collapse;width:100%;background:white;margin:16px 0;font-size:14px}'
                'td,th{border:1px solid #d9e1e6;padding:8px;text-align:left;vertical-align:top}'
                'th{background:#e8eef3}.notice{background:#fff0d6;padding:15px;border-radius:8px}'
                'pre{white-space:pre-wrap;overflow-wrap:anywhere}.scroll{overflow:auto}</style><body>')
    content += '<h1>左右手运动想象预实验</h1><p class="notice">' + html.escape(result['decision']['text']) + '</p>'
    content += '<pre>' + html.escape('\n'.join(lines[2:11])) + '</pre>'
    content += '<pre>' + html.escape('\n'.join(audit_lines)) + '</pre>'
    content += '<p>观察员标记排除的正式试次：{}；人工观察不等于肌电测量。</p>'.format(
        result['operator_excluded_formal_trials'])
    if problems:
        content += '<h2>完整性与协议问题</h2><ul>' + ''.join('<li>' + html.escape(v) + '</li>'
                                                                           for v in problems) + '</ul>'
    content += '<p>' + html.escape(result['decision']['next_step']) + '</p><h2>固定通道功率变化</h2>'
    content += '<p>所有主比较采用C3/C4共同合格试次；Cz还需自身合格。负值不自动证明ERD的神经来源。</p>'
    content += '<div class="scroll">' + table(['类别', '通道', '分块', '合格数', '频带Hz', '变化中位数', '变化dB'], summary_rows) + '</div>'
    content += '<h2>两块方向：仅描述</h2><ul>' + ''.join(
        '<li>' + html.escape('{} / {} / {}：{}；n={}；dB={}'.format(
            r['label'], r['electrode'], r['band'], r['descriptive_direction'],
            r['paired_counts'], [_fmt(v) for v in r['median_change_db']])) + '</li>'
        for r in result['block_repeatability']) + '</ul>'
    content += '<h2>全部试次质量记录</h2><div class="scroll">' + table(
        ['编号', '类别', '类型', '块', 'C3/C4共同合格', '通道拒绝原因'], trial_rows) + '</div>'
    content += '<h2>解释边界</h2><ul>' + ''.join('<li>' + html.escape(v) + '</li>'
                                               for v in result['interpretation_limits']) + '</ul>'
    content += '<p>完整数值保存在同目录mi_analysis.json，原始数据未被分析过程修改。</p></body></html>'
    (folder / 'report.html').write_text(content, encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='离线分析已保存的RC12左右手运动想象预实验')
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    analysis = analyze(args.folder)
    print(analysis['decision']['text'])
