"""Hardware-free regression. Synthetic records are temporary; never research EEG."""
import importlib.util
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib
import numpy as np
from eeg_v20_transport import Parser,FRAME,EEGStream,Recorder,legacy_frame,check_device,CHANNELS,FS
from eeg_v20_export import timing_report,decode52,export_session

ROOT=Path(__file__).resolve().parent
STATUS=dict(fw_id='EEG_LH001_V24_CAPTURE',startup_config_ok=True,acquisition_enabled=True,
            target_hz=250,fw_revision='20261019_RC4',human_validation_recording_supported=True,hardware_safety_verified=False,afe_pga_gain=24,human_use_allowed=False,rld_drive_enabled=False)

def frame(i,t=None,values=None,flags=0):
    t=1000000+i*4000 if t is None else t
    values=values or list(range(-8,8))
    b=FRAME.pack(b'EG23',i&0xffffffff,t,t+3650,flags,0,0,*[400+x*450 for x in range(8)],*values,0)
    return b[:128]+struct.pack('<I',zlib.crc32(b[:128])&0xffffffff)

def plugin(file):
    spec=importlib.util.spec_from_file_location('test_'+file.stem,file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def recorded(folder,count=1000,skip=None):
    s=EEGStream();s.connected=True;s.status=STATUS;s.start_recording(Path(folder)/'raw_eeg.bin')
    for i in range(count):
        if i==skip:continue
        vals=[int(80000*np.sin(2*np.pi*(10+k*.05)*i/FS)+1000*np.cos(i*.333+k)) for k in range(16)]
        b=frame(i,values=vals);f=FRAME.unpack(b)
        s.accept(b,f,1_000_000_000+f[2]*1000)  # Explicit synthetic, clock-aligned fixture.
    s.stop_recording();return s

class ProtocolTests(unittest.TestCase):
    def test_old_revision_rejected(self):
        with self.assertRaises(ValueError):check_device(dict(STATUS,fw_revision='20261019_RC3'))
    def test_213hz_not_mislabeled_as_250(self):
        with tempfile.TemporaryDirectory() as d:
            s=EEGStream();s.connected=True;s.status=STATUS;s.start_recording(Path(d)/'raw_eeg.bin')
            for i in range(1000):
                b=frame(i,t=1000000+round(i*1e6/213),flags=1);f=FRAME.unpack(b)
                s.accept(b,f,1_000_000_000+f[2]*1000)
            s.stop_recording();report,_=timing_report(d,1000)
            self.assertAlmostEqual(report['received_hz'],213,places=3)
            self.assertEqual(report['decision'],'REJECT')
            self.assertFalse(report['checks']['target_rate_within_1pct'])
    def test_fragmentation_and_extremes(self):
        b=frame(0,values=[-8388608,8388607]+[0]*14);p=Parser();out=[]
        for v in b:out+=p.feed(bytes([v]))
        self.assertEqual(len(out),1);self.assertEqual(out[0][1][15:17],(-8388608,8388607))
    def test_crc_recovery(self):
        b=bytearray(frame(1));b[90]^=1;p=Parser()
        out=p.feed(b'junk'+bytes(b)+frame(2))
        self.assertEqual([r[1][1] for r in out],[2]);self.assertEqual(p.crc_errors,1)
    def test_sequence_rollover(self):
        s=EEGStream()
        for i,seq in enumerate([0xfffffffe,0xffffffff,0,1]):
            b=frame(seq,t=1000000+i*4000);s.accept(b,FRAME.unpack(b),0)
        self.assertEqual(s.gaps,0)
    def test_duplicate_rejected(self):
        s=EEGStream();b=frame(1);s.accept(b,FRAME.unpack(b),0)
        with self.assertRaises(ValueError):s.accept(b,FRAME.unpack(b),0)
    def test_device_reset_rejected(self):
        s=EEGStream();b=frame(20);s.accept(b,FRAME.unpack(b),0);b=frame(0)
        with self.assertRaises(ValueError):s.accept(b,FRAME.unpack(b),0)
    def test_wrong_firmware_rejected(self):
        with self.assertRaises(ValueError):check_device(dict(STATUS,fw_id='EEG_LH001_V23_DIAG'))
    def test_wrong_rate_rejected(self):
        with self.assertRaises(ValueError):check_device(dict(STATUS,target_hz=200))
    def test_roundtrip_recording(self):
        with tempfile.TemporaryDirectory() as d:
            s=recorded(d);report,t=timing_report(d,1000)
            self.assertEqual(report['decision'],'PASS');self.assertEqual(decode52(Path(d)/'raw_eeg.bin').shape,(1000,16))
            self.assertAlmostEqual(t[-1],3.996);self.assertFalse(s.recording_status()['active'])
    def test_gap_rejects_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            recorded(d,skip=501);report,_=timing_report(d,999)
            self.assertEqual(report['decision'],'REJECT');self.assertEqual(report['sequence_gaps'],1)
    def test_receive_backlog_rejected_without_packet_loss(self):
        with tempfile.TemporaryDirectory() as d:
            recorded(d)
            path=Path(d)/'sample_timestamps.csv'
            import csv
            with path.open(newline='') as fp:rows=list(csv.reader(fp))
            rows[501][4]=str(int(rows[501][4])+200_000_000)
            with path.open('w',newline='') as fp:csv.writer(fp).writerows(rows)
            report,_=timing_report(d,1000)
            self.assertEqual(report['sequence_gaps'],0)
            self.assertFalse(report['checks']['relative_receive_delay_le_100ms'])
    def test_disk_queue_full_is_error(self):
        s=EEGStream();s.connected=True
        with tempfile.TemporaryDirectory() as d:
            s.start_recording(Path(d)/'raw_eeg.bin')
            with patch.object(s.record.q,'put_nowait',side_effect=__import__('queue').Full):
                b=frame(0)
                with self.assertRaises(IOError):s.accept(b,FRAME.unpack(b),0)
            info=s.stop_recording();self.assertTrue(info['error'])
    def test_live_socket_no_http_poll(self):
        server=socket.socket();server.bind(('127.0.0.1',0));server.listen(1)
        done=threading.Event()
        def feed():
            c,_=server.accept()
            try:
                for i in range(200):c.sendall(frame(i));time.sleep(.001)
                done.wait(1)
            finally:c.close();server.close()
        th=threading.Thread(target=feed);th.start()
        with patch('eeg_v20_transport.get_status',return_value=STATUS) as http:
            s=EEGStream(host='127.0.0.1',port=server.getsockname()[1]);s.start()
            until=time.monotonic()+3
            while s.total_frames<200 and time.monotonic()<until:time.sleep(.01)
            s.stop();done.set();s.thread.join(2);th.join(2)
            self.assertEqual(s.total_frames,200);self.assertEqual(http.call_count,1);self.assertEqual(s.gaps,0)

class ValidationModeTests(unittest.TestCase):
    def test_operator_confirmation_is_not_hardware_certification(self):
        from EEG_PLATFORM_V20_CAPTURE import LegacyEEGPlatformV20 as EEGPlatformV20
        fake=SimpleNamespace(stream=SimpleNamespace(snapshot=lambda:dict(connected=True)),
            subject_id=SimpleNamespace(get=lambda:'TEST'),ref_confirm_var=SimpleNamespace(get=lambda:True),rld_confirm_var=SimpleNamespace(get=lambda:True),
            bench_var=SimpleNamespace(get=lambda:False),poller=SimpleNamespace(get=lambda:(STATUS,'')),_validation_ack=None)
        with patch('EEG_PLATFORM_V20_CAPTURE.messagebox.askyesno',return_value=False):
            self.assertFalse(EEGPlatformV20._v191_check_device_human_mode(fake))
        with patch('EEG_PLATFORM_V20_CAPTURE.messagebox.askyesno',return_value=True):
            self.assertTrue(EEGPlatformV20._v191_check_device_human_mode(fake))
        self.assertFalse(STATUS['human_use_allowed'])
        self.assertFalse(fake._validation_ack['hardware_safety_verified_by_software'])
        fake._bench_run=False
        self.assertEqual(EEGPlatformV20._capture_source(fake),'HUMAN_VALIDATION')
    def test_changed_rld_rejected_for_this_validation_release(self):
        from EEG_PLATFORM_V20_CAPTURE import LegacyEEGPlatformV20 as EEGPlatformV20
        fake=SimpleNamespace(stream=SimpleNamespace(snapshot=lambda:dict(connected=True)),
            subject_id=SimpleNamespace(get=lambda:'TEST'),ref_confirm_var=SimpleNamespace(get=lambda:True),rld_confirm_var=SimpleNamespace(get=lambda:True),
            bench_var=SimpleNamespace(get=lambda:False),poller=SimpleNamespace(get=lambda:(dict(STATUS,rld_drive_enabled=True),'')),_validation_ack=None)
        with patch('EEG_PLATFORM_V20_CAPTURE.messagebox.showerror'):
            self.assertFalse(EEGPlatformV20._v191_check_device_human_mode(fake))

class PluginTests(unittest.TestCase):
    def test_missing_cpt_display_does_not_shift_identity(self):
        m=plugin(ROOT/'eeg_plugins'/'PLUGIN_MusicAttention_CPT_V3_FIELD.py')
        m.RUN['tasks']={'CPT_PRE':[
            {'offset_s':0,'payload':{'letter':'X','is_target':1}},
            {'offset_s':1.6,'payload':{'letter':'A','is_target':0}}]}
        ctx=SimpleNamespace(app=SimpleNamespace(presentation_log=[
            {'phase_code':'CPT_PRE','stimulus':'A','stim_index':2,'dispatch_mono_ns':2000000000,'frame':200}]))
        rows,_=m._match_stimuli(ctx,'CPT_PRE')
        self.assertEqual(rows[0]['display_mono_ns'],0)
        self.assertEqual(rows[1]['display_letter'],'A')
        self.assertIsNone(m._behavior_metrics(rows)['dprime'])

    def test_seven_manifest_identities(self):
        from EEG_PLATFORM_V20_CAPTURE import verified_plugin
        files=list((ROOT/'eeg_plugins').glob('*.py'));self.assertEqual(len(files),7)
        ids=set()
        for p in files:
            obj=verified_plugin(p);ids.add(obj['info']['id'])
            self.assertIn(obj['info']['layout'],('广域脑电','运动意图'))
        self.assertEqual(len(ids),7)
    def test_mixed_plugin_rejected(self):
        from EEG_PLATFORM_V20_CAPTURE import verified_plugin
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'PLUGIN_MusicAttention_CPT_V3_FIELD.py';p.write_text('print("wrong")')
            with self.assertRaises(ValueError):verified_plugin(p)
    def test_all_plugin_analysis_250hz(self):
        for file in sorted((ROOT/'eeg_plugins').glob('*.py')):
            with self.subTest(plugin=file.name), tempfile.TemporaryDirectory() as d:
                m=plugin(file)
                if hasattr(m,'_participant_id'):m._participant_id=lambda:'P99999'
                if hasattr(m,'_generate_test_audio'):
                    old=m._generate_test_audio;m._generate_test_audio=lambda p:old(Path(d)/'TEST_ONLY.wav')
                if hasattr(m,'CONFIG_FILE'):m.CONFIG_FILE=Path(d)/'settings.json'
                if hasattr(m,'make_protocol'):proto,m.RUN=m.make_protocol(dict(m.settings(),seed=123),True)
                else:proto=m.build_protocol(True)
                events=[];offset=0
                for phase in proto:
                    dur=max(12,float(phase['duration_s']));n=int(dur*FS)
                    events.append(dict(phase,start_frame=offset,end_frame=offset+n));offset+=n
                x=np.arange(offset)/FS
                data=np.stack([np.asarray(20000*np.sin(2*np.pi*(10+c*.01)*x)+1000*np.sin(2*np.pi*23*x+c),dtype=np.int32) for c in range(16)],axis=1)
                ctx=SimpleNamespace(session_dir=Path(d),is_simulation=True,
                    app=SimpleNamespace(extra_markers=[],presentation_log=[]))
                if m.PLUGIN_INFO['id']=='ankle_mi_v1':
                    # New ankle protocol persists these at MI_SETUP before offline analysis.
                    (Path(d)/'mi_run.json').write_text(json.dumps(m.RUN),encoding='utf-8')
                    (Path(d)/'metadata.json').write_text(json.dumps(dict(source='SIMULATED',subject_id='SYNTHETIC_ONLY')),encoding='utf-8')
                result=m.analyze(ctx,data,events,FS,CHANNELS)
                self.assertIsInstance(result,dict)
    def test_complete_export_and_gap_suppression(self):
        for skip in (None,450):
            with self.subTest(skip=skip),tempfile.TemporaryDirectory() as d:
                s=recorded(d,count=2000,skip=skip)
                calls=[]
                mod=SimpleNamespace(analyze=lambda *a:calls.append(1) or {'ok':True})
                job=dict(folder=d,plugin={'module':mod,'info':{'id':'test'}},
                    events=[dict(code='TEST',start_frame=0,end_frame=2000,analyze=True)],
                    source='DEVICE_BENCH',markers=[],presentation=[],recorder=s,aborted=False,reason='')
                result=export_session(job)
                self.assertTrue(Path(result['zip']).exists());Path(result['zip']).unlink()
                self.assertEqual(len(calls),1 if skip is None else 0)

if __name__=='__main__':unittest.main(verbosity=2)
