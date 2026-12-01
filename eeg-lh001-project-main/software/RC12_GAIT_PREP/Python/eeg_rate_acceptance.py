"""Engineering acceptance from real EG23 timestamps; never resample or infer EEG quality."""
from statistics import mean

ERROR_KEYS=('scan_timeouts','edge_errors','ring_overflow','tcp_errors','send_timeout_count','send_fatal_count')

def evaluate(report, statuses, intervals, rld_counts, requested_seconds):
    valid=[x for x in statuses if 'status' in x and x.get('label')!='AFTER_CLOSE']
    a=valid[0]['status'] if valid else {}; b=valid[-1]['status'] if valid else {}
    stable=len(valid)>=2 and a.get('boot_id') is not None and a.get('boot_id')==b.get('boot_id')
    dt=(b.get('uptime_us',0)-a.get('uptime_us',0))/1e6
    produced=(b.get('complete_frames',0)-a.get('complete_frames',0))/dt if stable and dt>0 else None
    deltas={k:b[k]-a[k] for k in ERROR_KEYS if k in a and k in b} if stable else {}
    timing={}; n=b.get('timing_complete_frames',0)-a.get('timing_complete_frames',0)
    if stable and n>0:
        for key in ('scan','conversion','mux','read','wake','other'):
            name='timing_'+key+'_sum_us'
            if name in a and name in b:timing[key]=(b[name]-a[name])/n
    seg=report.get('segments',[])
    hz=seg[0].get('device_hz') if len(seg)==1 else None
    span=(seg[0]['last_us']-seg[0]['first_us'])/1e6 if len(seg)==1 else 0
    reasons=[]
    if report.get('finish_reason')!='DURATION' or report.get('error'):reasons.append('记录中止或出现异常，不能作为完整时长验收。')
    if span<max(5,requested_seconds*.9):reasons.append('设备有效时间覆盖不足90%。')
    if hz is None or not 249<=hz<=251:reasons.append('收到的真实设备时标帧率未达到249～251Hz。')
    if produced is None or not 249<=produced<=251:reasons.append('设备累计完整扫描率未确认达到249～251Hz。')
    if not stable:reasons.append('缺少同一次启动的起止状态。')
    # A timed capture may stop halfway through the next TCP frame. Preserve that
    # tail in wire_received.bin; it is not evidence of a lost complete frame.
    if any(report.get(k,0) for k in ('sequence_gaps','duplicates','backwards','crc_errors','resync_bytes','invalid_frames')):
        reasons.append('存在缺帧、重复、时间倒退或传输完整性问题。')
    if len(deltas)!=len(ERROR_KEYS) or any(v!=0 for v in deltas.values()):reasons.append('设备错误计数增加或必要状态字段缺失。')
    ordered=sorted(intervals);p99=ordered[int((len(ordered)-1)*.99)] if ordered else None
    if p99 is None or p99>5000 or max(ordered,default=0)>20000:reasons.append('采样间隔抖动超出本次工程验收范围。')
    if rld_counts.get('fault',0) or (rld_counts.get('on',0) and rld_counts.get('off',0)):
        reasons.append('采集期间RLD状态变化或出现故障，本段不作稳定配置验收。')
    near=report.get('near_rail_counts',[]);frames=max(1,report.get('frames',0))
    return dict(schema='RC9_RATE_ACCEPTANCE_V1',pass_rate_and_transport=not reasons,reasons=reasons,
                received_device_hz=hz,produced_device_hz=produced,device_span_s=span,
                interval_p99_us=p99,interval_max_us=max(ordered,default=0),
                interval_mean_us=mean(ordered) if ordered else None,error_counter_deltas=deltas,
                timing_us_per_frame=timing,rld_frames=rld_counts,
                near_rail_fraction=[v/frames for v in near],
                capture_boundary_tail_bytes=report.get('trailing_bytes',0),
                thresholds=dict(hz_min=249,hz_max=251,interval_p99_us_max=5000,interval_max_us_max=20000),
                scope='工程速率与传输验收；不代表脑电质量、模拟输入保真或人体电气安全验收')

def text_result(result):
    lines=['采样率与链路验收：'+('通过' if result['pass_rate_and_transport'] else '未通过'),
           '收到帧设备时标速率：'+str(result['received_device_hz'])+' Hz',
           '设备实际完整扫描率：'+str(result['produced_device_hz'])+' Hz',
           '采样间隔P99：'+str(result['interval_p99_us'])+' µs；最大：'+str(result['interval_max_us'])+' µs',
           'RLD逐帧状态：'+str(result['rld_frames'])]
    timing=result['timing_us_per_frame']
    if timing:lines.append('每帧耗时µs（扫描/转换/MUX/读取/唤醒/其他）：'+str(timing))
    lines.extend(result['reasons']);lines.append(result['scope'])
    return '\n'.join(lines)
