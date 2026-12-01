"""RC12 managed plugin：实验C · 新曲收益与闭环迭代。平台嵌入界面并管理其生命周期。

科学协议版本：技术规定 V1.0（见 eeg_expc_protocol.PROTOCOL_ID）；
界面/实现版本：见下方 version。两者分开记录（AGENTS.md）。
"""
PLUGIN_API = 1
PLUGIN_INFO = {
    'id': 'expc_closed_loop_rc12',
    'name': '实验C｜新曲收益与闭环迭代',
    'display_short': '实验C 闭环迭代',
    'version': '0.1.0',
    'released_at_beijing': '2026-12-01',
    'release_id': 'RC12_EXPC_0.1.0_20261201',
    'layout': '广域脑电',
    'supported_layouts': ['广域脑电', '运动意图'],
    'required_channels': [],
    'execution_mode': 'managed_panel_v1',
    'description': ('平台内完成 C0(导入实验B交接包或现场共同校准) → C1(同历史V0/V1/V2拉丁方平衡冻结推荐) → '
                    'C2(V1/V2历史隔离探索+冻结验收)：每轮 3分钟诱发→听前STAI-S→基线→刺激前定曲核验→60秒刺激→听后STAI-S→揭示。'
                    '冻结清单未全冻结或曲库不足时拒绝正式运行；继承实际接线与佩戴确认。'),
}


def create_panel(parent, host_context, **callbacks):
    from EEG_ExpC_ClosedLoop import create_panel as make_panel
    return make_panel(parent, host_context, **callbacks)


def build_protocol(fast_mode=False):
    # Fail closed if someone imports only this file into an older platform.
    raise RuntimeError('此插件需要RC12统一平台整包，请使用整包中的EEG_PLATFORM_V20_CAPTURE.py。')
