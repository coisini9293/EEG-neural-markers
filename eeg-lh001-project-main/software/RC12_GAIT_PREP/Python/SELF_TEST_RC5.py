"""RC5: socket EOF, save recovery, destroyed widgets, confirmation cache."""
import unittest,tempfile,queue,time,socket,threading,json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch,Mock
import tkinter as tk
from eeg_v20_ui_support import route_wheel
from eeg_v20_transport import EEGStream,FRAME
from EEG_PLATFORM_V20_CAPTURE import EEGPlatformV20 as App,LegacyEEGPlatformV20 as LegacyApp
from SELF_TEST_V20 import STATUS,frame
class RC5Tests(unittest.TestCase):
 def test_destroyed_canvas(self):
  c=Mock();c.winfo_exists.return_value=False
  self.assertIsNone(route_wheel(c,NS(widget=c,delta=120)));c.yview_scroll.assert_not_called()
 def test_unrelated_page(self):
  c=Mock();c.winfo_exists.return_value=True
  self.assertIsNone(route_wheel(c,NS(widget=NS(master=None),delta=120)));c.yview_scroll.assert_not_called()
 def test_scroll_and_destruction_race(self):
  c=Mock();c.winfo_exists.return_value=True
  self.assertEqual(route_wheel(c,NS(widget=NS(master=c),delta=120)),'break');c.yview_scroll.assert_called_with(-3,'units')
  c.yview_scroll.side_effect=tk.TclError('invalid command name');self.assertIsNone(route_wheel(c,NS(widget=c,delta=-120)))
 def test_completion_exception_not_sticky(self):
  with tempfile.TemporaryDirectory() as d:
   q=queue.Queue();q.put(('export',{},None,d))
   f=NS(after=Mock(),_poll_jobs=Mock(),_connect_results=queue.Queue(),_jobs=q,_busy=True,_retry_job=1,_export_complete=Mock(side_effect=ValueError('injected callback')),_notice=Mock(),_reconnect_after_save=False)
   App._poll_jobs(f);self.assertFalse(f._busy);f.after.assert_called_once();self.assertTrue((Path(d)/'post_save_ui_error.txt').exists())
 def test_disk_error_retry(self):
  with tempfile.TemporaryDirectory() as d:
   q=queue.Queue();q.put(('export',None,'injected disk error',d))
   f=NS(after=Mock(),_poll_jobs=Mock(),_connect_results=queue.Queue(),_jobs=q,_busy=True,_retry_job=('export','fn'),_notice=Mock())
   App._poll_jobs(f);self.assertFalse(f._busy);self.assertIsNotNone(f._retry_job)
   f._background=Mock();App.retry_save(f);f._background.assert_called_once_with('export','fn')
 def test_link_loss_auto_seals(self):
  f=NS(_busy=False,stream=NS(snapshot=lambda:{'connected':False,'error':'TCP EOF'},recording_status=lambda:{'active':True}),plugin_running=False,preflight_active=False,stop_and_export_session=Mock(),_notice=Mock(),_connecting=False,conn_text=Mock())
  App._health_tick(f);f.stop_and_export_session.assert_called_once()
 def test_confirmation_cache(self):
  subject=['PTEST'];f=NS(stream=NS(snapshot=lambda:dict(connected=True)),bench_var=NS(get=lambda:False),poller=NS(get=lambda:(STATUS,'')),_validation_ack=None,subject_id=NS(get=lambda:subject[0]),ref_confirm_var=NS(get=lambda:True),rld_confirm_var=NS(get=lambda:True))
  with patch('EEG_PLATFORM_V20_CAPTURE.messagebox.askyesno',return_value=True) as ask:
   self.assertTrue(LegacyApp._v191_check_device_human_mode(f));self.assertTrue(LegacyApp._v191_check_device_human_mode(f));self.assertEqual(ask.call_count,1)
   subject[0]='POTHER';LegacyApp._v191_check_device_human_mode(f);self.assertEqual(ask.call_count,2)
   f.stream=NS(snapshot=lambda:dict(connected=True));LegacyApp._v191_check_device_human_mode(f);self.assertEqual(ask.call_count,3)
 def test_finish_idempotence_restart_guard(self):
  with tempfile.TemporaryDirectory() as d:
   s=EEGStream();s.connected=True;s.status=STATUS;s.start_recording(Path(d)/'raw_eeg.bin')
   with self.assertRaises(RuntimeError):s.start()
   b=frame(0);s.accept(b,FRAME.unpack(b),1000000000);r=s.record;reports=[]
   ts=[threading.Thread(target=lambda:reports.append(r.finish())) for _ in range(2)]
   for t in ts:t.start()
   for t in ts:t.join(5)
   self.assertEqual(len(reports),2);self.assertEqual(reports[0],reports[1]);s.stop_recording();self.assertFalse(s.recording_status()['finishing'])
 def test_destroyed_plugin_controls_are_skipped(self):
  import EEG_PLATFORM_V19_1_RESEARCH as base
  c=Mock();c.winfo_exists.return_value=False
  f=NS(ball_combo=c,v16_protocol_label=c)
  for cls in vars(base).values():
   if isinstance(cls,type):
    for name in ('_refresh_ball_controls','_update_v16_protocol_hint'):
     if name in cls.__dict__:cls.__dict__[name](f)
  c.configure.assert_not_called();c.config.assert_not_called()
 def test_music_direct_ratings_saved_once(self):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);(folder/'host_summary.json').write_text('{}')
   f=NS(_feedback_force=False,_archive_session=Mock())
   run=dict(condition='A',session_number=1,rating_events=[dict(phase=p,rating=v) for p,v in zip(
    ['TRANS_RATE_PLEASANT','TRANS_RATE_FAMILIAR','TRANS_RATE_AROUSAL'],[5,5,1])])
   plugin=dict(info=dict(id='music_attention_cpt_v3'),module=NS(RUN=run))
   App._feedback_dialog(f,folder,plugin);App._feedback_dialog(f,folder,plugin)
   data=json.loads((folder/'participant_feedback.json').read_text())
   self.assertEqual(data['answers'],dict(pleasantness=5,familiarity=5,arousal=1))
   self.assertEqual(data['source'],'PARTICIPANT_IN_TASK_KEYS');f._archive_session.assert_called_once()
 def test_socket_eof_record_and_drain(self):
  server=socket.socket();server.bind(('127.0.0.1',0));server.listen(1);go=threading.Event()
  def feed():
   c,_=server.accept();c.sendall(frame(0));go.wait(3)
   for i in range(1,101):c.sendall(frame(i));time.sleep(.001)
   c.close();server.close()
  th=threading.Thread(target=feed);th.start()
  with tempfile.TemporaryDirectory() as d,patch('eeg_v20_transport.get_status',return_value=STATUS):
   s=EEGStream(host='127.0.0.1',port=server.getsockname()[1]);s.start();until=time.monotonic()+3
   while s.total_frames<1 and time.monotonic()<until:time.sleep(.005)
   s.start_recording(Path(d)/'raw_eeg.bin');go.set();th.join(4);s.thread.join(4)
   self.assertFalse(s.connected);self.assertTrue(s.error);self.assertTrue(s.recording_status()['active'])
   info=s.stop_recording();s.stop(wait=True);self.assertEqual(info['written_frames'],100);self.assertFalse(s.recording_status()['active'])
   rec=json.loads((Path(d)/'transport_record.json').read_text(encoding='utf-8'));self.assertEqual(rec['connection_end']['state'],'DISCONNECTED')
if __name__=='__main__':unittest.main(verbosity=2)
