"""Fresh-process Tk checks of formal/engineering separation; no hardware or HTTP."""
from pathlib import Path
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Python'))
import eeg_rld_ui as ui


def descendants(widget):
    children = widget.winfo_children()
    return children + [item for child in children for item in descendants(child)]


class FakeStream:
    def __init__(self):
        self.status = dict(fw_revision='20261108_RC12_TIMING_DIAG_V1',
                           rld_control_protocol='RLD_CONTROL_V1', boot_id='synthetic-ui',
                           rld_drive_enabled=False, rld_requested_on=False,
                           rld_head_readback=1)
        self.connection_id = 'synthetic-ui'

    def snapshot(self):
        return dict(connected=True, age_s=0)

    def recording_status(self):
        return dict(active=False)


class FakeController:
    """No worker, network requests, capture files, or inferred hardware results."""
    def __init__(self):
        self.events = queue.Queue()
        self.stream = None
        self.bindings = []
        self.commands = []
        self.busy = False
        self.allowed = True
        self.stopped = False
        self.state = dict(FakeStream().status)

    def bind(self, stream):
        self.bindings.append(stream)
        self.stream = stream

    def snapshot(self):
        return dict(state=dict(self.state), age=0, error='', busy=self.busy)

    def submit(self, action, **kwargs):
        self.commands.append((action, kwargs))

    def formal_allowed(self, stream):
        return self.allowed

    def stop(self):
        self.stopped = True


class FakeHost(tk.Tk):
    def __init__(self):
        super().__init__()
        self.withdraw()
        self.attributes('-alpha', 0)
        self.stream = FakeStream()
        self.current_page = 'quality'
        self.plugin_running = self.preflight_active = False
        self._busy = self._connecting = False
        self._managed_plugin_busy = self._managed_transport_owned = False
        self.notices = []
        self.super_quality_calls = 0

    def _notice(self, text):
        self.notices.append(text)

    def _v191_check_device_human_mode(self):
        return True

    def refresh_quality(self, snap, status):
        self.super_quality_calls += 1

    def _close_now(self):
        self.destroy()


class TestHost(ui.RLDControlMixin, FakeHost):
    __test__ = False


class _FreshTkCase(unittest.TestCase):
    __test__ = False

    def setUp(self):
        self.control_patch = mock.patch.object(ui, 'RldController', FakeController)
        self.control_patch.start()
        self.app = TestHost()
        self.panel = ttk.Frame(self.app)
        self.panel.pack()

    def tearDown(self):
        try:
            for timer in self.app.tk.call('after', 'info'):
                # Preserve child callback ownership while canceling scheduling.
                self.app.tk.call('after', 'cancel', timer)
            self.app.destroy()
        except tk.TclError:
            pass
        self.control_patch.stop()

    def open_engineering(self):
        constructor = tk.Toplevel
        def hidden(*args, **kwargs):
            win = constructor(*args, **kwargs)
            win.withdraw()
            win.attributes('-alpha', 0)
            return win
        with mock.patch.object(ui.tk, 'Toplevel', hidden):
            self.assertTrue(self.app.open_rld_engineering())
        return self.app._rld_engineering_window

    def test_formal_stage_has_no_engineering_controls_but_keeps_guards(self):
        self.app.build_rld_controls(self.panel)
        self.assertEqual(descendants(self.panel), [])
        self.assertIsNotNone(self.app._rld_controller)
        self.assertIn('RC12', self.app.title())
        self.assertNotIn('RC11', self.app.title())
        self.assertFalse(self.app._rld_fixed.get())
        self.assertTrue(self.app._v191_check_device_human_mode())
        self.app._rld_controller.allowed = False
        self.assertFalse(self.app._v191_check_device_human_mode())
        self.app.refresh_quality({}, {})
        self.assertEqual(self.app.super_quality_calls, 1)

    def test_hidden_engineering_actions_cannot_be_invoked_in_formal_flow(self):
        self.app._rld_isolated.set(True)
        self.app._rld_command('on')
        self.app._rld_capture('OFF1')
        self.app._rld_pair_capture('baseline')
        self.app._rld_auto_start()
        self.assertEqual(self.app._rld_controller.commands, [])
        self.assertFalse(self.app._rld_context_ready())
        self.assertTrue(any('工程诊断' in x for x in self.app.notices))
        self.app._rld_command('off')
        self.assertEqual([x[0] for x in self.app._rld_controller.commands], ['off'])

    def test_explicit_engineering_window_is_separate_and_closes_cleanly(self):
        win = self.open_engineering()
        self.assertEqual(win.master, self.app)
        buttons = [w.cget('text') for w in descendants(win) if isinstance(w, ttk.Button)]
        self.assertIn('开启RLD', buttons)
        self.assertIn('开始10轮自动对照', buttons)
        self.assertIn('结束工程诊断并确认RLD关闭', buttons)
        self.assertEqual(descendants(self.panel), [])
        self.assertFalse(self.app._v191_check_device_human_mode())
        self.app._rld_isolated.set(True)
        self.app._rld_fixed.set(True)
        self.assertTrue(self.app._rld_context_ready())
        self.assertTrue(self.app._rld_close_engineering())
        self.assertFalse(win.winfo_exists())
        self.assertFalse(self.app._rld_engineering_active)
        self.assertFalse(self.app._rld_isolated.get())
        self.assertFalse(self.app._rld_fixed.get())
        self.assertTrue(self.app._v191_check_device_human_mode())

    def test_closing_engineering_waits_for_off_confirmation(self):
        win = self.open_engineering()
        control = self.app._rld_controller
        control.allowed = False
        control.state['rld_drive_enabled'] = True
        control.state['rld_requested_on'] = True
        self.assertFalse(self.app._rld_close_engineering())
        self.assertTrue(win.winfo_exists())
        self.assertEqual(control.commands[-1][0], 'off')
        self.assertFalse(self.app._v191_check_device_human_mode())
        control.allowed = True
        control.state.update(rld_drive_enabled=False, rld_requested_on=False)
        control.events.put(('off', dict(control.state), None))
        self.app._rld_tick()
        self.assertFalse(self.app._rld_engineering_active)
        self.assertFalse(win.winfo_exists())
        self.assertTrue(self.app._v191_check_device_human_mode())

    def test_pending_on_finishes_before_close_sends_off(self):
        self.open_engineering()
        control = self.app._rld_controller
        control.busy = True
        self.app._rld_inflight = True
        self.assertFalse(self.app._rld_close_engineering())
        self.assertEqual(control.commands, [])
        control.busy = False
        control.allowed = False
        control.state.update(rld_drive_enabled=True, rld_requested_on=True)
        control.events.put(('on', dict(control.state), None))
        self.app._rld_tick()
        self.assertTrue(self.app._rld_engineering_active)
        self.assertEqual([x[0] for x in control.commands], ['off'])

    def test_managed_capture_excludes_engineering_and_stops_tick_rebinding(self):
        self.app._managed_plugin_busy = True
        self.assertTrue(self.app._rld_normal_recording())
        self.assertFalse(self.app.open_rld_engineering())
        self.assertIsNone(self.app._rld_engineering_window)
        control = self.app._rld_controller
        control.events.put(('poll', dict(control.state), None))
        self.app._managed_transport_owned = True
        self.app._rld_tick()
        self.assertEqual(control.bindings, [])
        self.assertEqual(control.events.qsize(), 1)
        self.assertEqual(control.commands, [])
        self.app._managed_transport_owned = False
        self.app._managed_plugin_busy = False
        self.app._rld_tick()
        self.assertEqual(control.bindings, [self.app.stream])
        self.assertEqual(control.events.qsize(), 0)

    def test_unacknowledged_active_rld_is_still_turned_off_without_engineering_ui(self):
        control = self.app._rld_controller
        control.state.update(rld_drive_enabled=True, rld_requested_on=True)
        self.app._rld_tick()
        self.assertEqual([x[0] for x in control.commands], ['off'])

    def test_closing_root_stops_controller(self):
        control = self.app._rld_controller
        self.app._rld_finish_close()
        self.assertTrue(control.stopped)


CASES = tuple(name for name in vars(_FreshTkCase) if name.startswith('test_'))


class FormalRldUiTests(unittest.TestCase):
    def _run_case(self, case):
        completed = subprocess.run(
            [sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), '--case', case],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        self.assertEqual(completed.returncode, 0,
                         f'{case}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}')


def _wrapper(case):
    def check(self):
        self._run_case(case)
    check.__name__ = case
    return check


for _case in CASES:
    setattr(FormalRldUiTests, _case, _wrapper(_case))


def load_tests(loader, tests, pattern):
    return loader.loadTestsFromTestCase(FormalRldUiTests)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--case':
        if sys.argv[2] not in CASES:
            raise SystemExit('Unknown GUI case')
        result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([_FreshTkCase(sys.argv[2])]))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    unittest.main()
