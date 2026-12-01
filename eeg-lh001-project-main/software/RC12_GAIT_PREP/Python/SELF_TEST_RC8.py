"""Synthetic tests only. Never saves simulated recordings into research sessions."""
import json
import tempfile
import threading
import time
import socket
import unittest
from pathlib import Path
from unittest.mock import patch
from eeg_v20_transport import EEGStream,FRAME,check_device
from eeg_link_review import transport_phase_review
from SELF_TEST_V20 import STATUS,frame,recorded

class RC8Tests(unittest.TestCase):
    def test_rc8_accepted(self):
        self.assertEqual(check_device(dict(STATUS,fw_revision='20261022_RC8_LINKFIX'))['target_hz'],250)
    def test_3sec_no_longer_closes(self):
        s=EEGStream();s.connected=True;s.arrival=time.monotonic()-3.2
        with patch.object(s,'probe_status'):s.check_stall()
        self.assertTrue(s.connected);self.assertEqual(s.link_state,'STALLED');self.assertFalse(s.error)
    def test_hard_timeout_and_recovery(self):
        s=EEGStream();s.arrival=time.monotonic()-11
        with patch.object(s,'probe_status'),self.assertRaises(TimeoutError):s.check_stall()
        s.arrival=time.monotonic()-4;s.stall_active=True
        b=frame(0);s.accept(b,FRAME.unpack(b),time.perf_counter_ns())
        self.assertFalse(s.stall_active);self.assertEqual(s.link_state,'RECOVERED')
    def test_real_socket_silence_recovery(self):
        # Actual localhost TCP, real 3.3 s silence; same connection must survive.
        server=socket.socket();server.bind(('127.0.0.1',0));server.listen();port=server.getsockname()[1]
        def sender():
            c,_=server.accept()
            with c:
                c.sendall(frame(0));time.sleep(3.3);c.sendall(frame(1));time.sleep(.15)
            server.close()
        t=threading.Thread(target=sender);t.start()
        s=EEGStream('127.0.0.1',port)
        with patch('eeg_v20_transport.get_status',return_value=dict(STATUS,boot_id=12)):
            s.start();s.thread.join(6);t.join(1)
            if s.probe_thread:s.probe_thread.join(2)
        self.assertFalse(s.thread.is_alive());self.assertEqual(s.total_frames,2)
        self.assertTrue(any(e['state']=='RECOVERED' for e in s.connection_events))
        self.assertIn('TCP连接已关闭',s.error)
    def test_end_diagnostics_saved(self):
        with tempfile.TemporaryDirectory() as d:
            s=EEGStream();s.connected=True;s.status=dict(STATUS,boot_id=12)
            s.start_recording(Path(d)/'raw_eeg.bin')
            with patch('eeg_v20_transport.get_status',return_value=dict(STATUS,boot_id=13,reset_reason='BROWNOUT')):
                s.probe_status('TEST_ONLY');info=s.stop_recording()
            record=json.loads((Path(d)/'transport_record.json').read_text())
            self.assertTrue(record['connection_end']['fault_status_snapshots'][0]['boot_changed'])
    def test_uncertain_mi_cue_excludes_entire_trial(self):
        with tempfile.TemporaryDirectory() as d:
            recorded(d,1000)
            p=Path(d)/'sample_timestamps.csv'
            import csv
            with p.open() as f:rows=list(csv.reader(f))
            # first fixture sample arrives at 2 s; frame 100 is at 2.4 s
            rows[101][4]=str(int(rows[101][4])+400_000_000)
            with p.open('w',newline='') as f:csv.writer(f).writerows(rows)
            events=[dict(code='B01_T01_CUE',start_mono_ns=2_300_000_000,end_mono_ns=2_900_000_000),
                dict(code='B01_T01_MI',start_mono_ns=3_000_000_000,end_mono_ns=3_500_000_000),
                dict(code='B01_T02_MI',start_mono_ns=4_000_000_000,end_mono_ns=5_000_000_000)]
            r=transport_phase_review(d,events)
            self.assertIn('B01_T01_MI',r['affected_phases']);self.assertNotIn('B01_T02_MI',r['affected_phases'])
    def test_clean_record_not_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            recorded(d,1000)
            r=transport_phase_review(d,[dict(code='OK',start_mono_ns=2_000_000_000,end_mono_ns=6_000_000_000)])
            self.assertEqual(r['affected_phases'],[])
    def test_all_seven_plugins_import(self):
        from EEG_PLATFORM_V20_CAPTURE import verified_plugin
        root=Path(__file__).parent;ids=set()
        for p in (root/'eeg_plugins').glob('PLUGIN_*.py'):ids.add(verified_plugin(p)['info']['id'])
        self.assertEqual(len(ids),7);self.assertIn('ankle_mi_v1',ids)

if __name__=='__main__':unittest.main(verbosity=2)
