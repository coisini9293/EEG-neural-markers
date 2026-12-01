"""Real unified Tk host integration; each GUI lifetime gets a fresh process."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'Python'))


class _HostCases(unittest.TestCase):
    __test__ = False

    def setUp(self):
        import EEG_PLATFORM_V20_CAPTURE as host
        self.host = host
        self.net = mock.patch.object(host.EEGStream, 'start')
        self.net_mock = self.net.start()
        self.info = mock.patch('tkinter.messagebox.showinfo')
        self.info.start()
        self.app = host.EEGPlatformV20()
        self.app.withdraw()
        self.errors = []
        self.app.report_callback_exception = lambda *args: self.errors.append(args)

    def settle(self):
        for _ in range(4):
            self.app.update()

    def tearDown(self):
        self.app._managed_plugin_busy = False
        self.app.plugin_running = False
        if self.app._managed_panel is not None:
            self.app._managed_panel.run_state['busy'] = False
        self.app._dispose_managed_panel()
        self.app._rld_controller.stop()
        self.app._rld_controller.thread.join(4)
        self.app.stream.stop(wait=True)
        for timer in self.app.tk.call('after', 'info'):
            self.app.tk.call('after', 'cancel', timer)
        self.app.destroy()
        self.net.stop()
        self.info.stop()
        self.assertFalse(self.errors, self.errors)

    def select(self, pid):
        chosen = next(i for i,p in enumerate(self.app.plugin_files) if p['info']['id'] == pid)
        self.app.plugin_combo.current(chosen)
        self.app.plugin_combo.event_generate('<<ComboboxSelected>>')
        self.settle()

    def confirm(self):
        self.app.subject_id.set('P001')
        self.app.ref_confirm_var.set(True)
        self.app.rld_confirm_var.set(True)
        for variable in self.app.wear_checks:
            variable.set(True)

    def test_laptop_actual_host_leaves_main_settings_visible(self):
        self.confirm();self.app.attributes('-alpha',0)
        self.app.geometry('1366x768+0+0');self.app.deiconify()
        self.app.show_plugin_page();self.settle()
        page=self.app._managed_panel.main_settings_page
        self.assertGreaterEqual(page.winfo_height(),270)
        for w in page.winfo_children():
            self.assertTrue(w.winfo_ismapped())
            self.assertLessEqual(w.winfo_rooty()+w.winfo_height(),page.winfo_rooty()+page.winfo_height())
            self.assertLessEqual(w.winfo_rootx()+w.winfo_width(),page.winfo_rootx()+page.winfo_width())

    def test_registry_default_empty_subject_and_version(self):
        self.assertEqual(len(self.app.plugin_files), 10)  # 含实验B与实验C托管插件
        pids = [p['info']['id'] for p in self.app.plugin_files]
        self.assertIn('expb_forward_prediction_rc12', pids)
        self.assertIn('expc_closed_loop_rc12', pids)
        self.assertEqual(self.app.plugin_selected['info']['id'], 'gait_preparation_rc12')
        self.assertEqual(self.app.subject_id.get(), '')
        self.app.show_plugin_page()
        self.settle()
        self.assertIsNotNone(self.app._managed_panel)
        self.assertEqual(self.app._managed_panel.settings_vars['subject_id'].get(), '')
        self.assertIn('1.4.0', self.app.plugin_combo.get())
        self.assertIn('11-12', self.app.plugin_combo.get())
        self.assertEqual(self.app._managed_panel.winfo_toplevel(), self.app)

    def test_switch_legacy_and_gait_closes_old_panel(self):
        self.confirm()
        self.app.show_plugin_page()
        first = self.app._managed_panel
        self.select('alpha_validation')
        self.assertFalse(first.winfo_exists())
        self.assertIsNone(self.app._managed_panel)
        self.assertEqual(self.app.plugin_selected['info']['id'], 'alpha_validation')
        self.select('gait_preparation_rc12')
        self.assertTrue(self.app._managed_page)
        self.assertIsNotNone(self.app._managed_panel)
        self.assertIsNot(self.app._managed_panel, first)
        # Other experiments are still the same API modules, not placeholders.
        alpha = next(p for p in self.app.plugin_files if p['info']['id'] == 'alpha_validation')
        self.assertGreater(len(alpha['module'].build_protocol(fast_mode=True)), 0)

    def test_expb_plugin_embeds_inherits_identity_and_hands_over_transport(self):
        """实验B：选中后嵌入平台页、继承匿名编号/接线，acquire 通过插件SHA256校验，release 后恢复预览。"""
        self.confirm()
        self.app.show_plugin_page()
        self.select('expb_forward_prediction_rc12')
        self.settle()
        panel = self.app._managed_panel
        self.assertIsNotNone(panel)
        self.assertEqual(panel.settings_vars['subject_id'].get(), 'P001')
        self.assertEqual(panel.settings_vars['mapping_id'].get(), 'wide16_v1')
        self.assertEqual(panel.winfo_toplevel(), self.app)
        old = self.app.stream
        old.connected = True
        self.app._managed_set_busy(True)
        self.app._managed_acquire()                       # 同时校验 PLUGIN_RELEASE_MANIFEST 中的 sha256
        self.assertTrue(self.app._managed_transport_owned)
        self.app._managed_release()
        self.app._managed_set_busy(False)
        self.assertIsNot(self.app.stream, old)
        self.assertFalse(self.app._managed_transport_owned)

    def test_expc_plugin_embeds_inherits_identity_and_hands_over_transport(self):
        """实验C：选中后嵌入平台页、继承匿名编号/接线、1366x768可见性、acquire 通过插件SHA256校验并归还。"""
        self.confirm()
        self.app.attributes('-alpha', 0)
        self.app.geometry('1366x768+0+0')
        self.app.deiconify()
        self.app.show_plugin_page()
        self.select('expc_closed_loop_rc12')
        self.settle()
        panel = self.app._managed_panel
        self.assertIsNotNone(panel)
        self.assertEqual(panel.settings_vars['subject_id'].get(), 'P001')
        self.assertEqual(panel.settings_vars['mapping_id'].get(), 'wide16_v1')
        self.assertEqual(panel.winfo_toplevel(), self.app)
        page = panel.main_settings_page
        self.assertGreaterEqual(page.winfo_height(), 250)
        for w in page.winfo_children():
            self.assertTrue(w.winfo_ismapped())
            self.assertLessEqual(w.winfo_rooty() + w.winfo_height(), page.winfo_rooty() + page.winfo_height())
            self.assertLessEqual(w.winfo_rootx() + w.winfo_width(), page.winfo_rootx() + page.winfo_width())
        old = self.app.stream
        old.connected = True
        self.app._managed_set_busy(True)
        self.app._managed_acquire()
        self.assertTrue(self.app._managed_transport_owned)
        self.app._managed_release()
        self.app._managed_set_busy(False)
        self.assertIsNot(self.app.stream, old)
        self.assertFalse(self.app._managed_transport_owned)

    def test_physical_mapping_is_inherited_and_not_auto_changed(self):
        from eeg_managed_plugins import physical_context
        self.confirm()
        self.app.show_plugin_page()
        self.assertEqual(physical_context(self.app)['mapping_id'], 'wide16_v1')
        self.assertEqual(physical_context(self.app)['channels'][15], 'Cz')
        self.app.on_step_clicked(0)
        self.app.choose_task('运动意图')
        self.app.show_plugin_page()
        self.assertEqual(physical_context(self.app)['mapping_id'], 'motor16_gaitprep_v1')
        self.assertEqual(physical_context(self.app)['channels'][2], 'Cz')
        self.assertFalse(self.app.ref_confirm_var.get())
        self.assertFalse(self.app._managed_panel.confirmed_var.get())

    def test_transport_is_exclusive_and_restores_fresh_preview(self):
        self.confirm()
        self.app.show_plugin_page()
        old = self.app.stream
        old.connected = True
        self.app._managed_set_busy(True)
        self.app._managed_acquire()
        self.assertTrue(self.app._managed_transport_owned)
        self.assertTrue(old.stop_event.is_set())
        self.assertFalse(self.app._rld_controller.thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, '交接'):
            self.app._managed_acquire()
        self.app._managed_release()
        self.app._managed_set_busy(False)
        self.assertIsNot(self.app.stream, old)
        self.assertFalse(self.app._managed_transport_owned)
        self.assertFalse(self.app.plugin_running)
        self.assertTrue(self.app._rld_controller.thread.is_alive())
        self.net_mock.assert_called()

    def test_capture_guards_keep_identity_and_source(self):
        self.app.subject_id.set('P001')
        self.app.show_plugin_page()
        with self.assertRaisesRegex(ValueError, '接线确认'):
            self.app._managed_acquire()
        self.confirm()
        self.app.plugin_sim_var.set(True)
        with self.assertRaisesRegex(ValueError, '模拟'):
            self.app._managed_acquire()
        self.app.plugin_sim_var.set(False)
        self.app._rld_engineering_active = True
        with self.assertRaisesRegex(RuntimeError, '工程诊断'):
            self.app._managed_acquire()
        self.app._rld_engineering_active = False
        self.assertFalse(self.app._managed_transport_owned)

    def test_failed_handoff_waits_for_old_receiver_and_probe(self):
        self.confirm()
        self.app.show_plugin_page()
        old = self.app.stream
        self.app._rld_controller.stop()
        self.app._rld_controller.thread.join(4)
        live = mock.Mock()
        live.is_alive.return_value = True
        old.probe_thread = live
        self.app._managed_transport_owned = True
        self.app._managed_restore_connection = True
        self.app._managed_release()
        self.assertIs(self.app.stream, old)
        self.assertTrue(old.stop_event.is_set())
        self.assertTrue(self.app._managed_transport_owned)
        self.assertTrue(self.app.plugin_running)
        self.app.connect_device()
        self.app.plugin_finish(True, 'TEST_HANDOFF')
        self.assertFalse(self.app._connecting)
        self.assertIs(self.app.stream, old)
        live.is_alive.return_value = False
        self.app._managed_release()
        self.assertIsNot(self.app.stream, old)
        self.assertFalse(self.app._managed_transport_owned)

    def test_navigation_and_close_request_stop_without_destroying(self):
        self.confirm()
        self.app.show_plugin_page()
        panel = self.app._managed_panel
        panel.run_state['busy'] = True
        self.app._managed_set_busy(True)
        self.app.on_step_clicked(3)
        self.assertTrue(panel.winfo_exists())
        self.assertEqual(self.app.current_page, 'plugins')
        self.app.on_close()
        self.assertTrue(self.app.winfo_exists())
        self.assertTrue(panel.winfo_exists())
        self.assertFalse(panel.can_close())
        self.assertEqual(str(self.app.plugin_combo.cget('state')), 'disabled')
        panel.run_state['busy'] = False
        self.app._managed_set_busy(False)


CASES = tuple(name for name in vars(_HostCases) if name.startswith('test_'))


class UnifiedPlatformTests(unittest.TestCase):
    pass


def wrapper(name):
    def run(self):
        with tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, MPLCONFIGDIR=cache)
            result = subprocess.run([sys.executable, '-X', 'utf8', __file__, '--case', name],
                capture_output=True, text=True, encoding='utf-8', timeout=60, env=env,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertEqual(result.returncode, 0, result.stdout+'\n'+result.stderr)
    return run


for case in CASES:
    setattr(UnifiedPlatformTests, case, wrapper(case))


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromTestCase(UnifiedPlatformTests)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--case':
        result = unittest.TextTestRunner().run(unittest.TestSuite([_HostCases(sys.argv[2])]))
        raise SystemExit(not result.wasSuccessful())
    unittest.main()
