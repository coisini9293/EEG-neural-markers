"""Unified host -> registered plugin -> real capture orchestration -> save.

Only the board transport and elapsed waiting are simulated. Actual Tk display
acknowledgements, host receiver ownership, the protocol/capture body, QC,
neural analysis and archives execute. Temporary fixtures are not human EEG.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import tkinter as tk
from tkinter import ttk
import unittest
from unittest import mock
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Python'))


def descendants(widget):
    return [item for child in widget.winfo_children() for item in [child]+descendants(child)]


class FastWait:
    """Keep the actual UI stop event, skip only wall-clock sleep in core waits."""
    def __init__(self,event):self.event=event
    def is_set(self):return self.event.is_set()
    def set(self):self.event.set()
    def wait(self,seconds):return self.event.is_set()


class _UnifiedCaptureCase(unittest.TestCase):
    __test__=False

    def test_registered_plugin_qc_short_capture_save_and_restore(self):
        import EEG_PLATFORM_V20_CAPTURE as host
        import EEG_Gait_Preparation as gait
        from test_bridge_capture import MockBoard
        from eeg_timing_analysis import read_raw

        board=MockBoard();errors=[];dialogs=[];captured=[];receiver_instances=[];gate_names=[]
        app=None
        original_capture=gait.run_capture

        def receiver_factory(*args,**kwargs):
            receiver=board.receiver_factory(*args,**kwargs)
            receiver_instances.append(receiver)
            real_close=receiver.close
            def close():
                real_close()
                receiver.report.update(resync_bytes=0,invalid_frames=0)
                gait.save(receiver.folder/'transport.json',receiver.report)
            receiver.close=close
            return receiver

        with tempfile.TemporaryDirectory(prefix='software_e2e_NOT_HUMAN_') as directory:
            result_root=Path(directory)/'temporary_sessions'
            def redirect_capture(kind,settings,parent,stop,emit,display,gate,**kwargs):
                # This wrapper changes only destination, test provenance and
                # sleeps. The real capture/QC/analysis/archiving body executes.
                settings=dict(settings,software_test_fixture=True,note='SOFTWARE END-TO-END TEST; NOT HUMAN EEG')
                output=original_capture(kind,settings,result_root,FastWait(stop),emit,display,gate,**kwargs)
                captured.append((kind,output))
                return output

            with mock.patch.object(host.EEGStream,'start') as network_start, \
                 mock.patch('socket.create_connection',side_effect=AssertionError('test attempted real network')), \
                 mock.patch('tkinter.messagebox.showerror',side_effect=lambda *a,**k:dialogs.append(a)), \
                 mock.patch('tkinter.messagebox.showinfo'), \
                 mock.patch.multiple(gait,request=board.request,apply_command=board.command,
                     apply_profile=board.profile,Receiver=receiver_factory,run_capture=redirect_capture):
                try:
                    app=host.EEGPlatformV20();app.withdraw();app.attributes('-alpha',0)
                    app.report_callback_exception=lambda *args:errors.append(args)
                    app.subject_id.set('P001');app.ref_confirm_var.set(True);app.rld_confirm_var.set(True)
                    for variable in app.wear_checks:variable.set(True)
                    app.plugin_sim_var.set(False);app.bench_var.set(False)
                    # Select the genuine module found by the actual registry.
                    registered=next(p for p in app.plugin_files if p['info']['id']=='gait_preparation_rc12')
                    self.assertEqual(registered['info']['version'],'1.4.0')
                    self.assertEqual(registered['path'].name,'PLUGIN_GaitPreparation_RC12.py')
                    app.plugin_selected=registered;app.show_plugin_page()
                    panel=app._managed_panel
                    self.assertIs(panel.winfo_toplevel(),app)
                    panel.settings_vars['reference_site'].set('left ear')
                    panel.settings_vars['day_id'].set('SOFTWARE_TEST_DAY')
                    panel.settings_vars['mode'].set('short')
                    panel.settings_vars['purpose'].set('development')
                    panel.understood_var.set(True)
                    self.assertTrue(panel.confirmed_var.get())

                    def pump_saved(count,timeout=50):
                        deadline=time.monotonic()+timeout
                        while time.monotonic()<deadline:
                            for win in app.winfo_children():
                                if isinstance(win,tk.Toplevel):win.attributes('-alpha',0)
                            app.update()
                            payload=panel.run_state['gate']
                            if payload is not None:
                                gate_names.append(payload['name'])
                                button=next(w for w in descendants(panel) if isinstance(w,ttk.Button)
                                            and w.cget('text')=='已站稳，继续（或全屏空格）')
                                self.assertNotIn('disabled',button.state())
                                button.invoke()
                            if len(captured)>=count and panel.can_close() and not app._managed_transport_owned:
                                return
                            if errors or dialogs:self.fail(f'UI callback/error dialog: {errors!r} / {dialogs!r}')
                            time.sleep(.005)
                        self.fail('Unified GUI acquisition did not save/restore in time')

                    old_preview=app.stream;old_preview.connected=True
                    first_controller=app._rld_controller
                    panel.start('QC')
                    self.assertTrue(app._managed_transport_owned)
                    self.assertFalse(first_controller.thread.is_alive())
                    self.assertTrue(old_preview.stop_event.is_set())
                    pump_saved(1)
                    qc=captured[0][1]
                    self.assertEqual(captured[0][0],'QC')
                    self.assertTrue(qc['protocol']['complete'],qc['protocol']['error'])
                    self.assertTrue(qc['result']['gait_ready'],qc['result'])
                    self.assertIsNot(app.stream,old_preview)
                    self.assertFalse(app._managed_plugin_busy)
                    self.assertFalse(app.plugin_running)
                    self.assertTrue(app._rld_controller.thread.is_alive())

                    restored_preview=app.stream;restored_preview.connected=True
                    restored_controller=app._rld_controller
                    # Use the host's registered-plugin start method, not a
                    # dedicated standalone launcher or mocked capture body.
                    app.start_plugin_protocol()
                    self.assertTrue(app._managed_transport_owned)
                    self.assertTrue(restored_preview.stop_event.is_set())
                    self.assertFalse(restored_controller.thread.is_alive())
                    pump_saved(2)
                    kind,out=captured[1];protocol=out['protocol'];folder=Path(out['folder'])
                    self.assertEqual(kind,'GAIT')
                    self.assertTrue(protocol['complete'],protocol['error'])
                    self.assertEqual(len(protocol['trials']),8)
                    self.assertTrue(all(t['complete'] and t['role']=='practice' for t in protocol['trials']))
                    self.assertEqual(protocol['version'],'1.2.0')
                    self.assertEqual(protocol['plugin_ui_version'],'1.4.0')
                    self.assertEqual(protocol['host_context_snapshot']['platform_version'],'RC12_UNIFIED_1.4.0')
                    self.assertTrue(protocol['host_context_snapshot']['wiring_confirmed'])
                    self.assertEqual(protocol['host_context_snapshot']['subject_id'],'P001')
                    self.assertEqual(protocol['mapping_id'],'wide16_v1')
                    self.assertEqual(protocol['channels'][15],'Cz')
                    self.assertEqual(protocol['reference']['reference_location'],'left ear')
                    self.assertEqual(protocol['ear_site_source'],'supplemented_in_plugin')
                    self.assertTrue(protocol['software_test_fixture'])
                    self.assertEqual(protocol['planned_minimum_seconds'],160)
                    self.assertEqual(gate_names.count('STAND_READY'),1)
                    self.assertEqual(gate_names.count('RESET_READY'),7)
                    self.assertEqual(gate_names[-1],'END_SAFE')
                    for cue in protocol['cues']:
                        self.assertGreater(cue['display_ack']['host_render_ack_ns'],0)
                        self.assertFalse(cue['display_ack']['physical_screen_onset_measured'])
                        self.assertGreaterEqual(cue['analysis_start_us'],cue['device_after_us'])
                    for trial in protocol['trials']:
                        self.assertEqual(trial['baseline_end_us']-trial['baseline_start_us'],3_000_000)
                        self.assertGreater(trial['preparation_start_us'],trial['baseline_end_us'])
                    raw_file=folder/'capture/raw_eg23.bin'
                    self.assertTrue(raw_file.is_file());self.assertGreater(raw_file.stat().st_size,0)
                    raw=read_raw(raw_file)
                    self.assertEqual(len(raw),protocol['transport']['frames'])
                    self.assertTrue((folder/'events.csv').is_file())
                    self.assertTrue((folder/'source_snapshot/EEG_Gait_Preparation.py').is_file())
                    self.assertEqual(hashlib.sha256((folder/'source_snapshot/EEG_Gait_Preparation.py').read_bytes()).hexdigest(),
                                     hashlib.sha256(Path(gait.__file__).read_bytes()).hexdigest())
                    self.assertTrue(Path(out['zip']).is_file())
                    with zipfile.ZipFile(out['zip']) as archive:
                        names=archive.namelist()
                        self.assertTrue(any(n.endswith('/capture/raw_eg23.bin') for n in names))
                        self.assertTrue(any(n.endswith('/protocol.json') for n in names))
                    self.assertIsNotNone(out['result'],protocol.get('analysis_error'))
                    self.assertFalse(out['result']['capture_issues'],out['result']['capture_issues'])
                    self.assertFalse(out['result']['protocol_issues'],out['result']['protocol_issues'])
                    self.assertEqual(out['result']['decision']['primary_included_trials'],0)
                    self.assertTrue(all(receiver.closed for receiver in receiver_instances))
                    self.assertEqual(board.commands,['off','off','off','off'])
                    self.assertEqual(board.profiles,[2,2])
                    self.assertIsNot(app.stream,restored_preview)
                    self.assertFalse(app._managed_transport_owned)
                    self.assertFalse(app._managed_plugin_busy)
                    self.assertFalse(app.plugin_running)
                    self.assertTrue(app._rld_controller.thread.is_alive())
                    self.assertGreaterEqual(network_start.call_count,2)
                    self.assertFalse(errors,errors);self.assertFalse(dialogs,dialogs)
                finally:
                    if app is not None:
                        if app._managed_panel is not None and not app._managed_panel.can_close():
                            app._managed_panel.stop()
                            deadline=time.monotonic()+5
                            while not app._managed_panel.can_close() and time.monotonic()<deadline:
                                app.update();time.sleep(.01)
                        if app._managed_panel is not None and app._managed_panel.can_close():app._dispose_managed_panel()
                        app._rld_controller.stop();app._rld_controller.thread.join(4)
                        app.stream.stop(wait=True)
                        for timer in app.tk.call('after','info'):app.after_cancel(timer)
                        app.destroy()


class UnifiedCaptureTests(unittest.TestCase):
    def test_registered_plugin_qc_short_capture_save_and_restore(self):
        with tempfile.TemporaryDirectory(prefix='mpl_unified_test_') as cache:
            result=subprocess.run([sys.executable,'-X','utf8',str(Path(__file__).resolve()),'--case'],
                cwd=Path(__file__).resolve().parent,capture_output=True,text=True,encoding='utf-8',errors='replace',
                timeout=120,env=dict(os.environ,MPLCONFIGDIR=cache),creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)


def load_tests(loader,tests,pattern):return loader.loadTestsFromTestCase(UnifiedCaptureTests)


if __name__=='__main__':
    if sys.argv[1:]==['--case']:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([
            _UnifiedCaptureCase('test_registered_plugin_qc_short_capture_save_and_restore')]))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    unittest.main()
