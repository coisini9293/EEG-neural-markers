"""RC12 managed plugin：实验B · 相同试听历史上的前瞻预测。平台嵌入界面并管理其生命周期。

科学协议版本：技术规定 V1.1（见 eeg_expb_protocol.PROTOCOL_ID）；
界面/实现版本：见下方 version。两者分开记录（AGENTS.md）。
"""
PLUGIN_API = 1
PLUGIN_INFO = {
    'id': 'expb_forward_prediction_rc12',
    'name': '实验B｜前瞻预测（相同试听历史）',
    'display_short': '实验B 前瞻预测',
    'version': '0.1.0',
    'released_at_beijing': '2026-12-01',
    'release_id': 'RC12_EXPB_0.1.0_20261201',
    'layout': '广域脑电',
    'supported_layouts': ['广域脑电', '运动意图'],
    'required_channels': [],
    'execution_mode': 'managed_panel_v1',
    'description': ('平台内完成 2×2 音乐条件的校准(R1–R6)与验收(A1–A4)：每轮 游戏诱导→听前STAI-6→EEG基线→锁定预测→'
                    '60秒音乐/静默→听后STAI-6→揭示计分。冻结清单未全部冻结时只能试运行；继承实际接线与佩戴确认。'),
}


def create_panel(parent, host_context, **callbacks):
    from EEG_ExpB_Forward import create_panel as make_panel
    return make_panel(parent, host_context, **callbacks)


def build_protocol(fast_mode=False):
    # Fail closed if someone imports only this file into an older platform.
    raise RuntimeError('此插件需要RC12统一平台整包，请使用整包中的EEG_PLATFORM_V20_CAPTURE.py。')
