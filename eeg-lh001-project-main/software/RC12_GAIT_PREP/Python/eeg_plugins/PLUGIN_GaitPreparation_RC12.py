"""RC12 managed plugin. The platform embeds the UI and owns its lifecycle."""
PLUGIN_API = 1
PLUGIN_INFO = {
    'id': 'gait_preparation_rc12',
    'name': '起步准备｜迈步 / 静站',
    'display_short': '起步准备（本项目）',
    'version': '1.4.0',
    'released_at_beijing': '2026-11-12',
    'release_id': 'RC12_UNIFIED_1.4.0_20261112',
    'layout': '广域脑电',
    'supported_layouts': ['广域脑电', '运动意图'],
    'required_channels': ['Cz', 'C3', 'C4'],
    'execution_mode': 'managed_panel_v1',
    'description': '平台内完成35秒质控、起步准备/静站、逐轮复核与跨日分析。短版8轮；正式32轮。继承实际接线，不自动切帽。',
}


def create_panel(parent, host_context, **callbacks):
    from EEG_Gait_Preparation import create_panel as make_panel
    return make_panel(parent, host_context, **callbacks)


def build_protocol(fast_mode=False):
    # Fail closed if someone imports only this file into an older platform.
    raise RuntimeError('此插件需要RC12统一平台1.4.0整包，请使用整包中的EEG_PLATFORM_V20_CAPTURE.py。')
