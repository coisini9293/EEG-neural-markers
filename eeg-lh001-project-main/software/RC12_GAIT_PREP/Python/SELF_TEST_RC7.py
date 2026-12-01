"""Hardware-free regression fixtures; never writes research recordings."""
import json,tempfile,unittest,wave,subprocess,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from eeg_v191_schedule import allocate
from eeg_rc7_support import recorded_tasks,next_music_session,upgrade_plan,wear_key
from eeg_audio import prepare_audio,wav_seconds,portable_audio_path,resolve_audio_path
from eeg_v20_export import export_session
from eeg_v20_transport import CHANNELS,check_device
from SELF_TEST_V20 import STATUS,recorded,plugin
ROOT=Path(__file__).resolve().parent
MOTOR=['C3','C4','Cz','FC3','FC4','CP3','CP4','FCz','CPz','Fz','P3','Pz','P4','O1','Oz','O2']

class RC7Tests(unittest.TestCase):
 def test_many_people_and_daily_visits(self):
  for sid in ['P001','P005','P006','P099']:
   for run in [1,2,3,10,9999]:
    a=allocate(sid,'2026-10-20',run,seed=71);b=allocate(sid,'2026-10-20',run,seed=71)
    self.assertEqual(a['task_order'],b['task_order']);self.assertEqual(a['music_order'],b['music_order'])
 def test_live_psd_uses_measured_rate(self):
  from EEG_PLATFORM_V19_1_RESEARCH import analyze_interference
  fs=221.2;t=np.arange(int(fs*5))/fs
  a=analyze_interference(10000*np.sin(2*np.pi*50*t),fs=fs)
  self.assertIsNotNone(a);self.assertAlmostEqual(float(a["f"][np.argmax(a["pxx"])]),50,delta=.2)
 def test_bad_round(self):
  for n in [0,-1,10000,True,'3']:
   with self.assertRaises(ValueError):allocate('P001',run_number=n)
 def test_music_requires_both_sessions(self):
  p=upgrade_plan(allocate('P006',seed=1));p['validation_recorded']={'music_attention_cpt_v3':[{}]}
  self.assertNotIn('music_attention_cpt_v3',recorded_tasks(p));self.assertEqual(next_music_session(p),1)
  p['music_completed_sessions']['1']=[{'condition':p['music_order'][0]}]
  self.assertNotIn('music_attention_cpt_v3',recorded_tasks(p));self.assertEqual(next_music_session(p),2)
  p['music_completed_sessions']['2']=[{'condition':p['music_order'][1]}]
  self.assertIn('music_attention_cpt_v3',recorded_tasks(p))
 def test_wear_not_shared_across_people_days_or_layouts(self):
  a=wear_key('P005','广域脑电',[36,38,57],'2026-10-20')
  for args in [('P006','广域脑电',[36,38,57],'2026-10-20'),('P005','运动意图',[36,38,57],'2026-10-20'),('P005','广域脑电',[36,38,58],'2026-10-20'),('P005','广域脑电',[36,38,57],'2026-10-21')]:self.assertNotEqual(a,wear_key(*args))
 def test_rc7_device(self):
  self.assertEqual(check_device(dict(STATUS,fw_revision='20261020_RC7_CAPTURE'))['target_hz'],250)
 def test_all_plugin_ids_and_layouts(self):
  from EEG_PLATFORM_V20_CAPTURE import verified_plugin
  found=set()
  for path in (ROOT/'eeg_plugins').glob('PLUGIN_*.py'):
   p=verified_plugin(path);found.add(p['info']['id'])
   layouts=[('广域脑电',CHANNELS)] if p['info']['id']=='ankle_mi_v1' else [('广域脑电',CHANNELS),('运动意图',MOTOR)]
   if p['info']['id']=='ankle_mi_v1':self.assertEqual(p['info']['supported_layouts'],['广域脑电'])
   for layout,names in layouts:
    self.assertIn(layout,p['info']['supported_layouts']);self.assertTrue(set(p['info']['required_channels'])<=set(names))
  self.assertEqual(len(found),7)
 def test_motor_export_labels_are_not_wide_labels(self):
  from types import SimpleNamespace
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);s=recorded(root);(root/'metadata.json').write_text(json.dumps({'actual_channel_names':MOTOR}))
   r=export_session(dict(folder=d,plugin={'info':{'id':'manual'},'module':SimpleNamespace()},events=[dict(code='TEST',start_frame=0,end_frame=1000,analyze=False)],source='DEVICE_BENCH',markers=[],presentation=[],recorder=s,aborted=False,reason='SOFTWARE_FIXTURE'))
   self.assertEqual(r['summary']['channels'],MOTOR)
   header=(root/'labeled_eeg.csv').read_text(encoding='utf-8-sig').splitlines()[0];self.assertIn('CH0_C3',header);self.assertNotIn('CH0_Fp1',header)
 def test_decode_mp3_when_tag_reader_unavailable(self):
  import imageio_ffmpeg
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);src=d/'输入音频.wav';x=(np.sin(np.arange(44100*2)*2*np.pi*440/44100)*5000).astype('<i2')
   with wave.open(str(src),'wb')as f:f.setparams((1,2,44100,0,'NONE','not compressed'));f.writeframes(x.tobytes())
   mp3=d/'中文测试.mp3';subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(src),str(mp3)],check=True,capture_output=True)
   with patch.dict(sys.modules,{'mutagen':None}):path,sec=prepare_audio(mp3,d/'prepared')
   self.assertAlmostEqual(sec,2,delta=.05);self.assertTrue(path.is_file());self.assertAlmostEqual(wav_seconds(path),sec)
   relative=portable_audio_path(path,d/'plugins');self.assertEqual(resolve_audio_path(relative,d/'plugins'),path)
 def test_invalid_audio_not_assigned_fake_duration(self):
  with tempfile.TemporaryDirectory()as d:
   path=Path(d)/'broken.mp3';path.write_bytes(b'not an mp3')
   with self.assertRaises(ValueError):prepare_audio(path,Path(d)/'prepared')
 def test_test_stimulus_rejected_for_real_audio(self):
  with tempfile.TemporaryDirectory()as d:
   path=Path(d)/'AUDIO_TEST_ONLY.wav';path.write_bytes(b'x')
   with self.assertRaises(ValueError):prepare_audio(path,Path(d)/'prepared')
 def test_sleep_analysis_handles_motor_montage(self):
  mod=plugin(ROOT/'eeg_plugins/PLUGIN_SleepRest_V2_FIELD.py');x=np.random.default_rng(19).normal(0,100,(8000,16))
  with tempfile.TemporaryDirectory()as d:
   r=mod.export_analysis(d,x,[dict(code='SLEEP_OBSERVE',start_frame=0,end_frame=8000)],250,MOTOR)
   self.assertEqual(r['actual_channels'],MOTOR);self.assertIn('FC3',r['region_channels']['frontal'])

if __name__=='__main__':unittest.main(verbosity=2)
