"""In-process plugin panels with exclusive, reversible transport ownership.

The legacy scheduler remains for API1/2 plugins. Managed plugins use a real
registry entry and share the platform window, identity and wear confirmations.
They cannot share the board's single TCP stream with the preview receiver.
"""
from pathlib import Path
import hashlib
import json
import tkinter as tk
from tkinter import ttk, messagebox

ROOT = Path(__file__).resolve().parent
MANAGED_MODE = 'managed_panel_v1'
GAIT_ID = 'gait_preparation_rc12'


def is_managed(plugin):
    return bool(plugin and plugin['info'].get('execution_mode') == MANAGED_MODE)


def physical_context(app):
    from EEG_PLATFORM_V19_1_RESEARCH import TASKS
    from eeg_gaitprep_protocol import MAPPINGS
    names = list(TASKS[app.selected_task]['channels'])
    mapping = next((k for k, v in MAPPINGS.items() if list(v['channels']) == names), None)
    if not mapping:
        raise ValueError('当前接线表与本实验的硬件通道映射不一致，请核对实际接线。')
    return dict(subject_id=app.subject_id.get().strip(), host=app.stream.host,
                mapping_id=mapping, channels=names, reference_site='',
                wiring_confirmed=bool(app.ref_confirm_var.get() and app.rld_confirm_var.get()),
                wear_key=app._current_wear_key(),
                wear_checks=[bool(v.get()) for v in getattr(app, 'wear_checks', [])],
                platform_version='RC12_UNIFIED_1.4.0',
                reference_connection='ear clip -> REF; cap AFz/GND -> RLD')


class ManagedPluginMixin:
    def __init__(self):
        self._managed_panel = None
        self._managed_plugin_busy = False
        self._managed_transport_owned = False
        self._managed_building = False
        self._managed_page = False
        self._managed_rebuild_pending = False
        super().__init__()
        self.plugin_selected = next((p for p in self.plugin_files if p['info']['id'] == GAIT_ID), self.plugin_selected)
        self.title('脑电 RC12 统一实验平台｜1.4.0｜2026-11-12')
        menu = tk.Menu(self)
        engineering = tk.Menu(menu, tearoff=False)
        engineering.add_command(label='RLD工程诊断（独立工具）', command=self.open_rld_engineering)
        menu.add_cascade(label='工程工具', menu=engineering)
        self.config(menu=menu)

    def _dispose_managed_panel(self):
        panel = self._managed_panel
        if panel is not None:
            if not panel.can_close():
                return False
            panel.close_panel()
            self._managed_panel = None
        return True

    def clear_body(self):
        if not self._dispose_managed_panel():
            raise RuntimeError('实验尚未保存结束，不能销毁实验页面。')
        self._managed_page = False
        return super().clear_body()

    def show_plugin_page(self):
        if self._managed_plugin_busy:
            return self._notice('请先停止并保存当前实验。')
        if not is_managed(getattr(self, 'plugin_selected', None)):
            return super().show_plugin_page()
        self.clear_body()
        self.set_step(5)
        self.current_page = 'plugins'
        self._managed_page = True
        root = ttk.Frame(self.body, padding=(14, 8))
        root.pack(fill='both', expand=True)
        row = ttk.Frame(root)
        row.pack(fill='x')
        ttk.Label(row, text='实验插件', font=('Microsoft YaHei', 14, 'bold')).pack(side='left')
        self.plugin_combo = ttk.Combobox(row, state='readonly', width=54, textvariable=self.plugin_name_var)
        self.plugin_combo.pack(side='left', padx=10, fill='x', expand=True)
        self.plugin_combo['values'] = [self._v191_release_label(p) for p in self.plugin_files]
        self.plugin_combo.current(self.plugin_files.index(self.plugin_selected))
        self.plugin_combo.bind('<<ComboboxSelected>>', self.plugin_selected_changed)
        ttk.Button(row, text='刷新插件', command=self.scan_plugin_files).pack(side='left', padx=3)
        ttk.Button(row, text='插件管理', command=self.open_plugin_manager).pack(side='left', padx=3)
        self.plugin_meta_label = ttk.Label(root, wraplength=1040, justify='left')
        self.plugin_meta_label.pack(fill='x', pady=5)
        info = self.plugin_selected['info']
        self.plugin_meta_label.configure(text=f"{info['name']}  |  v{info['version']}  |  更新：{info['released_at_beijing']}\n"
            '继承平台的匿名编号、实际接线和佩戴确认；耳夹REF、AFz接RLD。研究任务和复核均在本页完成。')
        self._managed_panel = self.plugin_selected['module'].create_panel(
            root, physical_context(self), on_acquire=self._managed_acquire,
            on_release=self._managed_release, on_busy=self._managed_set_busy,
            get_host_context=lambda: physical_context(self))
        self._managed_panel.pack(fill='both', expand=True)

    def _schedule_plugin_page(self):
        if self._managed_rebuild_pending:
            return
        self._managed_rebuild_pending = True
        def rebuild():
            self._managed_rebuild_pending = False
            if self.current_page == 'plugins' and not self._managed_plugin_busy:
                self.show_plugin_page()
        self.after_idle(rebuild)

    def plugin_selected_changed(self, event=None):
        if self._managed_plugin_busy:
            combo = getattr(self, 'plugin_combo', None)
            if combo is not None and combo.winfo_exists():
                combo.current(self.plugin_files.index(self.plugin_selected))
            return
        previous = getattr(self, 'plugin_selected', None)
        result = super().plugin_selected_changed(event)
        chosen = getattr(self, 'plugin_selected', None)
        if getattr(self, 'current_page', '') == 'plugins' and previous is not chosen:
            if self._managed_page or is_managed(chosen):
                self._schedule_plugin_page()
        return result

    def scan_plugin_files(self):
        if self._managed_plugin_busy:
            return self.plugin_files
        result = super().scan_plugin_files()
        if self._managed_page:
            self._schedule_plugin_page()
        return result

    def _managed_set_busy(self, busy):
        self._managed_plugin_busy = bool(busy)
        # Reuse all legacy navigation/recording locks, without its scheduler.
        self.plugin_running = bool(busy or self._managed_transport_owned)
        combo = getattr(self, 'plugin_combo', None)
        if combo is not None and combo.winfo_exists():
            combo.configure(state='disabled' if busy else 'readonly')

    def _managed_acquire(self):
        if self._managed_transport_owned:
            raise RuntimeError('上次设备连接交接尚未结束，请等待。')
        if self._busy or self._connecting or self.preflight_active:
            raise RuntimeError('请等待其他记录或连接操作结束。')
        if self._rld_engineering_active:
            raise RuntimeError('请先关闭独立的RLD工程诊断窗口，再开始正式实验。')
        rec = self.stream.recording_status()
        if rec.get('active') or rec.get('finishing') or self.stream.rld_tap is not None:
            raise RuntimeError('已有原始数据正在记录或保存，请先结束。')
        if self.plugin_sim_var.get() or self.bench_var.get():
            raise ValueError('本入口用于真人记录；请退出平台模拟/离体模式。软件画面演练使用本页的演练按钮。')
        context = physical_context(self)
        if not context['wiring_confirmed']:
            raise ValueError('请在平台第4步完成实际REF/RLD接线确认；本页直接继承该结果。')
        if not context['wear_checks'] or not all(context['wear_checks']):
            raise ValueError('请先在平台第3步完成佩戴确认，再进入实验。')
        p = self.plugin_selected
        entry = json.loads((ROOT/'PLUGIN_RELEASE_MANIFEST.json').read_text(encoding='utf-8'))['plugins'][p['path'].name]
        if hashlib.sha256(p['path'].read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('实验插件文件发生变化，请重新解压完整程序。')
        control = self._rld_controller
        if control.snapshot()['busy'] or self._rld_inflight:
            raise RuntimeError('设备控制仍在进行，请稍后再开始。')
        self._managed_restore_connection = bool(self.stream.snapshot().get('connected'))
        self._managed_transport_owned = True
        # Stop the polling thread too: no outstanding HTTP request may overlap
        # the experiment's bracketed event timestamps/configuration changes.
        control.bind(None)
        control.stop()
        control.thread.join(timeout=4)
        if control.thread.is_alive():
            raise RuntimeError('后台设备读回尚未退出，请稍后再试。')
        try:
            self.stream.stop(wait=True)
            probe = getattr(self.stream, 'probe_thread', None)
            if probe is not None:
                probe.join(timeout=4)
                if probe.is_alive():
                    raise RuntimeError('旧连接的状态查询尚未结束，请等待后重试。')
        except Exception:
            self._managed_release()
            raise
        self.conn_text.set('实验记录器接管；连接与信号质量见本页')
        self.record_text.set('起步准备：记录/保存中')

    def _managed_release(self):
        if not self._managed_transport_owned:
            return
        # Rollback can arrive before preview.stop (e.g. control join timeout).
        # Never replace the object until *all* old socket/HTTP owners exit.
        old = self.stream
        old.stop()
        workers = [self._rld_controller.thread, getattr(old, 'thread', None),
                   getattr(old, 'probe_thread', None)]
        if any(worker is not None and worker.is_alive() for worker in workers):
            self.plugin_running = True
            self.record_text.set('等待旧连接退出；原始结果保持不变')
            self.after(100, self._managed_release)
            return
        from eeg_rld_control import RldController
        from eeg_v20_transport import EEGStream, StatusCache
        self.stream = EEGStream(host=old.host, port=old.port, status_port=old.status_port)
        self.poller = StatusCache()
        self._rld_controller = RldController()
        self._rld_bound_connection = None
        self._managed_transport_owned = False
        self.plugin_running = self._managed_plugin_busy
        if self._managed_restore_connection:
            self.stream.start()
        self.record_text.set('起步准备：已停止；结果见实验页')

    def refresh_ui(self):
        if self._managed_transport_owned:
            self.conn_text.set('实验记录器接管；状态与原始记录见实验页')
            self.record_text.set('起步准备：记录/保存中')
            self.after(250, self.refresh_ui)
            return
        return super().refresh_ui()

    def _health_tick(self):
        if self._managed_transport_owned:
            return
        return super()._health_tick()

    def start_plugin_protocol(self):
        if is_managed(self.plugin_selected):
            if self._managed_panel is None:
                self.show_plugin_page()
            return self._managed_panel.start('GAIT')
        return super().start_plugin_protocol()

    def abort_plugin_protocol(self):
        if self._managed_panel is not None:
            return self._managed_panel.stop()
        return super().abort_plugin_protocol()

    def plugin_finish(self, aborted=False, reason=''):
        if self._managed_plugin_busy:
            self._managed_panel.stop()
            self._notice('已请求停止；保存完成后可以继续操作。')
            return
        if self._managed_transport_owned:
            return self._notice('请等待旧设备连接退出；不会启动旧版实验导出。')
        return super().plugin_finish(aborted, reason)

    def connect_device(self):
        if self._managed_plugin_busy or self._managed_transport_owned:
            return self._notice('实验正在记录或保存，结束后再重连。')
        return super().connect_device()

    def on_close(self):
        if self._managed_transport_owned and not self._managed_plugin_busy:
            return self._notice('设备连接仍在交接，请稍候再关闭。')
        if self._managed_plugin_busy:
            self._managed_panel.stop()
            return self._notice('已请求停止并保存；完成后再关闭平台。')
        if self._dispose_managed_panel():
            return super().on_close()
