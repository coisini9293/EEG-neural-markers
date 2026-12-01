"""RC12 timing-only control, no ADC register changes or RLD ON operation."""
import secrets,time
from eeg_http import request,TRANSIENT_ERRORS,event

REVISION='20261108_RC12_TIMING_DIAG_V1'
PROFILES={0:'POLL_128',1:'POLL_64',2:'NOTIFY'}
FIXED_KEYS=('boot_id','fw_revision','afe_pga_gain','target_hz','mux_settle_us','spi_hz',
            'register_spi_hz','reverse_scan','discard_first','test_pattern','config1_dr','modclk_divider','single_shot')

def validate(s):
    if s.get('fw_revision')!=REVISION or s.get('timing_control_version')!=1:
        raise ValueError('请先刷入完整包内 RC12 固件；当前版本没有本次调度对照功能。')
    if not s.get('startup_config_ok') or not s.get('acquisition_enabled'):
        raise ValueError('设备启动检查或采集任务未通过。')
    if s.get('test_pattern')!=0:raise ValueError('本入口要求正常外部输入配置。')
    if s.get('rld_drive_enabled') is not False or s.get('rld_requested_on') is not False or s.get('rld_fault'):
        raise ValueError('调度对照要求 RLD 关闭且没有故障。')
    if s.get('control_requested_id')!=s.get('control_applied_id'):
        raise ValueError('RLD 操作尚未结束。')
    if s.get('timing_profile') not in PROFILES:raise ValueError('设备返回未知调度配置。')
    return s

def same_config(a,b):
    return all(k in a and k in b and a[k]==b[k] for k in FIXED_KEYS)

def apply_profile(host,profile,port=80):
    if type(profile) is not int or profile not in PROFILES:raise ValueError('未知调度模式')
    before=validate(request(host,port));token=secrets.randbelow(2147483646)+1
    route=f'/timing/profile?value={profile}&client_token={token}'
    rid=None
    try:
        reply=request(host,port,route,'POST');rid=reply.get('request_id')
        if type(rid) is not int or rid<=0:raise ValueError('没有有效命令编号')
    except TRANSIENT_ERRORS:
        event('TIMING_POST_REPLY_LOST',client_token=token,profile=profile)
    deadline=time.monotonic()+6
    while time.monotonic()<deadline:
        s=validate(request(host,port))
        if not same_config(before,s):raise ValueError('切换期间设备重启或其他采集配置改变')
        if s.get('timing_client_token')!=token:
            # If the reply was lost, the command may not have reached the device.
            if rid is not None:raise ValueError('调度命令被其他请求取代')
            time.sleep(.08);continue
        if rid is None:rid=s.get('timing_requested_id')
        if type(rid) is not int or rid<=0:raise ValueError('无效调度命令状态')
        if s.get('timing_requested_id')!=rid:raise ValueError('调度命令编号发生变化')
        if s.get('timing_applied_id')==rid:
            if s.get('timing_profile')!=profile or s.get('timing_requested_profile')!=profile:
                raise ValueError('实际调度模式与请求不一致')
            return s
        time.sleep(.08)
    raise TimeoutError('未确认调度命令；不重复发送、不假定执行成功。')
