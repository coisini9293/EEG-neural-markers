"""Embedded lifecycle tests in isolated Tk processes; no hardware or raw EEG."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Python'))
import EEG_Gait_Preparation as gait


def descendants(widget):
    return [item for child in widget.winfo_children() for item in [child]+descendants(child)]


class _EmbeddedCases(unittest.TestCase):
    __test__=False

    def setUp(self):
        self.app=tk.Tk();self.app.withdraw();self.app.attributes('-alpha',0)
        self.app.geometry('900x460+0+0')
        self.container=ttk.Frame(self.app);self.container.pack(fill='both',expand=True)
        self.context=dict(subject_id='P001',host='192.168.4.1',mapping_id='wide16_v1',reference_site='left ear',
            wiring_confirmed=True,channels=list(gait.MAPPINGS['wide16_v1']['channels']),wear_key='P001-wide16',
            platform_version='RC12_UNIFIED_1.4.0',plugin_release='1.4.0')
        self.calls=[];self.messages=[];self.panels=[];self.main_thread=threading.get_ident()
        self.message_patch=mock.patch('tkinter.messagebox.showerror',side_effect=lambda *a,**k:self.messages.append(a))
        self.message_patch.start()

    def tearDown(self):
        for panel in self.panels:
            if not panel.run_state['closed']:
                panel.stop()
                self.pump_until(panel.can_close)
                panel.close_panel()
        for timer in self.app.tk.call('after','info'):self.app.after_cancel(timer)
        self.message_patch.stop();self.app.destroy()

    def panel(self,**overrides):
        callbacks=dict(on_acquire=lambda:self.calls.append(('acquire',threading.get_ident())),
            on_release=lambda:self.calls.append(('release',threading.get_ident())),
            on_busy=lambda busy:self.calls.append(('busy',busy)),get_host_context=lambda:self.context)
        callbacks.update(overrides)
        with mock.patch.object(tk,'Tk',side_effect=AssertionError('embedded panel created another Tk root')):
            panel=gait.create_panel(self.container,self.context,**callbacks)
        self.panels.append(panel);panel.pack(fill='both',expand=True)
        return panel

    def hide_windows(self):
        for window in self.app.winfo_children():
            if isinstance(window,tk.Toplevel):window.attributes('-alpha',0)

    def pump_until(self,predicate,timeout=3):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.hide_windows();self.app.update()
            if predicate():return
            time.sleep(.01)
        self.fail('GUI lifecycle condition did not complete within the test timeout')

    def test_one_root_inherited_confirmation_and_task_specific_settings(self):
        panel=self.panel()
        self.assertTrue(panel.confirmed_var.get())
        self.assertFalse(panel.understood_var.get())
        self.assertEqual(panel.settings_vars['mapping_id'].get(),'wide16_v1')
        for key in ('subject_id','host','reference_site'):
            entry=next(w for w in panel.controls if isinstance(w,ttk.Entry)
                       and str(w.cget('textvariable'))==str(panel.settings_vars[key]))
            self.assertIn('disabled',entry.state())
        confirmation=next(w for w in panel.controls if isinstance(w,ttk.Checkbutton)
                          and str(w.cget('variable'))==str(panel.confirmed_var))
        self.assertIn('disabled',confirmation.state())
        self.assertIn('已继承平台',confirmation.cget('text'))
        panel.settings_vars['day_id'].set('D03');panel.settings_vars['side'].set('left')
        panel.settings_vars['mode'].set('formal');panel.settings_vars['purpose'].set('validation')
        self.assertEqual(panel.settings_vars['subject_id'].get(),'P001')
        self.assertEqual(panel.settings_vars['side'].get(),'left')
        self.assertTrue(panel.can_close())

    def test_missing_identity_not_fabricated_and_ear_side_can_be_supplemented(self):
        self.context.update(subject_id='',reference_site='',wiring_confirmed=False)
        panel=self.panel()
        self.assertEqual(panel.settings_vars['subject_id'].get(),'')
        self.assertEqual(panel.settings_vars['reference_site'].get(),'')
        self.assertFalse(panel.confirmed_var.get())
        ear=next(w for w in panel.controls if isinstance(w,ttk.Entry)
                 and str(w.cget('textvariable'))==str(panel.settings_vars['reference_site']))
        self.assertNotIn('disabled',ear.state())
        panel.settings_vars['reference_site'].set('right ear')
        panel.understood_var.set(True)
        with mock.patch.object(gait,'run_capture',side_effect=AssertionError('invalid identity reached capture')):
            panel.start('QC')
        self.assertTrue(self.messages)
        self.assertEqual(self.calls,[])
        self.assertTrue(panel.can_close())

    def test_stop_blocks_close_and_releases_only_after_worker_save(self):
        panel=self.panel();panel.understood_var.set(True)
        started=threading.Event();saved=threading.Event();captured=[]
        def fake_capture(kind,settings,parent,stop,*args,**kwargs):
            captured.append(deepcopy(settings));started.set()
            while not stop.wait(.01):pass
            saved.set()
            return dict(folder=str(parent),zip=None,protocol=dict(complete=False),result=None)
        with mock.patch.object(gait,'run_capture',fake_capture):
            panel.start('QC');self.assertTrue(started.wait(2))
            self.assertFalse(panel.can_close());self.assertFalse(panel.close_panel())
            self.assertTrue(panel.run_state['transport_owned'])
            self.assertEqual(self.calls,[('busy',True),('acquire',self.main_thread)])
            panel.stop();self.pump_until(panel.can_close)
        self.assertTrue(saved.is_set())
        self.assertEqual(self.calls,[('busy',True),('acquire',self.main_thread),('release',self.main_thread),('busy',False)])
        self.assertEqual(captured[0]['host_context_snapshot'],self.context)
        self.assertEqual(captured[0]['plugin_ui_version'],'1.4.0')
        self.assertTrue(captured[0]['platform_confirmation_inherited'])
        self.assertEqual(captured[0]['ear_site_source'],'platform')
        self.assertTrue(panel.close_panel());self.assertIsNone(panel.run_state['pump_id'])
        self.assertFalse(any(isinstance(w,tk.Toplevel) for w in self.app.winfo_children()))

    def test_context_change_and_local_rewrite_rejected_before_acquire(self):
        panel=self.panel();panel.understood_var.set(True)
        self.context['subject_id']='P002'
        panel.start('QC')
        self.assertTrue(self.messages);self.assertEqual(self.calls,[])
        self.context['subject_id']='P001';self.messages.clear()
        panel.settings_vars['mapping_id'].set('motor16_gaitprep_v1')
        panel.start('QC')
        self.assertTrue(self.messages);self.assertEqual(self.calls,[])

    def test_acquire_and_worker_failures_restore_host_ownership(self):
        def failed_acquire():
            self.calls.append(('acquire_failed',self.main_thread))
            raise RuntimeError('injected partial handoff failure')
        panel=self.panel(on_acquire=failed_acquire);panel.understood_var.set(True)
        panel.start('QC')
        self.assertTrue(panel.can_close());self.assertFalse(panel.run_state['transport_owned'])
        self.assertEqual(self.calls,[('busy',True),('acquire_failed',self.main_thread),('release',self.main_thread),('busy',False)])
        self.assertTrue(self.messages);panel.close_panel();self.calls.clear()
        another=self.panel();another.understood_var.set(True)
        with mock.patch.object(gait,'run_capture',side_effect=RuntimeError('injected worker failure')):
            another.start('QC');self.pump_until(another.can_close)
        self.assertFalse(another.run_state['transport_owned'])
        self.assertEqual(self.calls,[('busy',True),('acquire',self.main_thread),('release',self.main_thread),('busy',False)])

    def test_successful_qc_and_task_have_separate_handoffs_and_saved_context(self):
        self.context['reference_site']=''
        panel=self.panel();panel.understood_var.set(True);panel.settings_vars['reference_site'].set('right ear')
        calls=[]
        with tempfile.TemporaryDirectory(prefix='gait_ui_mock_') as directory:
            fake_zip=Path(directory)/'SOFTWARE_TEST_NOT_EEG.zip';fake_zip.write_bytes(b'UI MOCK ONLY')
            def fake_capture(kind,settings,parent,stop,*args,**kwargs):
                calls.append((kind,deepcopy(settings),kwargs.get('prechecks')))
                return dict(folder=directory,zip=str(fake_zip),protocol=dict(complete=True,source='SOFTWARE_TEST'),
                    result=dict(gait_ready=True,gain=12) if kind=='QC' else {})
            with mock.patch.object(gait,'run_capture',fake_capture):
                panel.start('QC');self.pump_until(panel.can_close)
                self.assertTrue(panel.run_state['qc']['result']['gait_ready'])
                panel.start('GAIT');self.pump_until(panel.can_close)
        self.assertEqual([c[0] for c in calls],['QC','GAIT'])
        self.assertEqual(calls[1][1]['reference_site'],'right ear')
        self.assertEqual(calls[1][1]['ear_site_source'],'supplemented_in_plugin')
        self.assertTrue(calls[1][2]['gait_ready'])
        self.assertEqual(self.calls,[('busy',True),('acquire',self.main_thread),('release',self.main_thread),('busy',False)]*2)

    def test_small_embedded_view_keeps_stop_control_visible(self):
        panel=self.panel();self.app.deiconify()
        self.pump_until(lambda:panel.winfo_height()>100)
        button=next(w for w in descendants(panel) if isinstance(w,ttk.Button) and w.cget('text')=='停止并保存')
        self.assertTrue(button.winfo_ismapped())
        self.assertLessEqual(button.winfo_rooty()+button.winfo_height(),panel.winfo_rooty()+panel.winfo_height())

    def test_compact_main_page_requires_no_scroll_at_900x460(self):
        self.context['reference_site']=''
        panel=self.panel();self.app.deiconify();self.app.update()
        page=panel.main_settings_page
        self.assertGreater(page.winfo_height(),260)
        for widget in page.winfo_children():
            self.assertTrue(widget.winfo_ismapped())
            self.assertLessEqual(widget.winfo_rooty()+widget.winfo_height(),page.winfo_rooty()+page.winfo_height())
            self.assertLessEqual(widget.winfo_rootx()+widget.winfo_width(),page.winfo_rootx()+page.winfo_width())
        self.assertFalse(any(isinstance(w,tk.Canvas) for w in descendants(page)))

    def test_fullscreen_keyboard_gate_and_analysis_screen_hide_controls(self):
        from types import SimpleNamespace
        panel=self.panel();panel.understood_var.set(True)
        confirmed=[]
        def fake_capture(kind,settings,parent,stop,emit,display,gate,**kwargs):
            def monitor():
                if stop.is_set():raise InterruptedError('test stopped')
            confirmed.append(gate('STAND_READY',dict(index=0,label='quiet_stand'),monitor))
            display('BASELINE',3,dict(index=0,label='quiet_stand'))
            while not stop.wait(.01):pass
            return dict(folder=str(parent),zip=None,protocol=dict(complete=False),result=None)
        with mock.patch.object(gait,'run_capture',fake_capture):
            panel.start('QC');self.pump_until(lambda:panel.run_state['gate'] is not None)
            screen=panel.run_state['screen'];screen.attributes('-fullscreen',True)
            panel.key_gate.clock=lambda:time.monotonic()+1
            key=SimpleNamespace(keysym='space')
            panel.run_state['key_press'](key);panel.run_state['key_release'](key)
            self.pump_until(lambda:panel.run_state['title'].cget('text')=='+' and bool(confirmed))
            self.assertTrue(screen.attributes('-fullscreen'))
            self.assertEqual(confirmed[0]['confirmation_method'],'keyboard_space')
            self.assertFalse(panel.run_state['footer'].winfo_manager())
            label=panel.run_state['title']
            self.assertAlmostEqual(label.winfo_y()+label.winfo_height()/2,screen.winfo_height()/2,delta=2)
            panel.run_state['key_press'](key);panel.run_state['key_release'](key)
            self.app.update();self.assertIsNone(panel.run_state['gate'])
            self.assertFalse(panel.can_close())  # Key cannot skip the timed stage.
            panel.stop();self.pump_until(panel.can_close)


CASES=tuple(name for name in vars(_EmbeddedCases) if name.startswith('test_'))


class EmbeddedPanelTests(unittest.TestCase):
    def _run_case(self,name):
        result=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--case',name],
            cwd=Path(__file__).resolve().parent,capture_output=True,text=True,encoding='utf-8',errors='replace',
            timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.assertEqual(result.returncode,0,f'{name}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}')


def _wrapper(name):
    def check(self):self._run_case(name)
    check.__name__=name
    return check


for _name in CASES:setattr(EmbeddedPanelTests,_name,_wrapper(_name))


def load_tests(loader,tests,pattern):return loader.loadTestsFromTestCase(EmbeddedPanelTests)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--case':
        if sys.argv[2] not in CASES:raise SystemExit('Unknown embedded test case')
        result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([_EmbeddedCases(sys.argv[2])]))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    unittest.main()
