"""Software-only mocked board checks; no physiological validation data."""
import json
import sys
from pathlib import Path
from unittest.mock import patch
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Python'))
from test_bridge_capture import MockBoard
import EEG_Gait_Preparation as gait


class FastStop:
    def __init__(self):self.stopped=False
    def set(self):self.stopped=True
    def is_set(self):return self.stopped
    def wait(self,seconds):return self.stopped


def settings(**changes):
    value=dict(subject_id='SYNTHETIC',day_id='SOFTWARE_ONLY',reference_site='左耳垂',
        side='right',mode='short',purpose='development',mapping_id='wide16_v1')
    value.update(changes);return value


def run(tmp_path,board,kind='GAIT',stop=None,display=None,gate=None,**kw):
    # Synthetic QA only: this precheck is an explicit injected test fixture.
    prechecks=dict(gait_ready=True,qc_result=dict(gait_ready=True,gain=12))
    def factory(*args,**kwargs):
        receiver=board.receiver_factory(*args,**kwargs)
        close=receiver.close
        def finish():
            close();receiver.report.update(resync_bytes=0,invalid_frames=0)
            gait.save(receiver.folder/'transport.json',receiver.report)
        receiver.close=finish;return receiver
    with patch.multiple(gait,request=board.request,apply_command=board.command,
        apply_profile=board.profile,Receiver=factory):
        return gait.run_capture(kind,kw.pop('setting',settings()),tmp_path,stop or FastStop(),lambda x:None,
            display or (lambda *args:dict(host_render_ack_ns=42,physical_screen_onset_measured=False)),
            gate or (lambda name,trial,monitor:dict(operator_confirmed=True)),prechecks=kw.pop('prechecks',prechecks),**kw)


def test_complete_short_preserves_data_and_independent_windows(tmp_path):
    board=MockBoard();seen=[];gates=[]
    out=run(tmp_path,board,display=lambda name,s,t:seen.append(name) or dict(host_render_ack_ns=42),
        gate=lambda name,t,monitor:gates.append(name) or dict(operator_confirmed=True))
    p=out['protocol']
    assert p['complete'],p['error']
    assert len(p['trials'])==8
    assert p['planned_minimum_seconds']==160
    assert gates.count('STAND_READY')==1 and gates.count('RESET_READY')==7 and gates[-1]=='END_SAFE'
    assert seen.count('SEATED_REST')==0
    for t in p['trials']:
        assert t['complete'] and t['role']=='practice'
        assert t['baseline_end_us']-t['baseline_start_us']==3_000_000
        assert t['preparation_start_us']>t['baseline_end_us']
        assert t['go_start_us']>=t['preparation_end_us']
        assert t['device_before']['afe_pga_gain']==12
    assert p['status_samples'] and p['transport']['frames']>0
    assert board.commands==['off','off'] and board.profiles==[2]
    assert Path(out['zip']).is_file()
    assert Path(out['folder'],'capture','raw_eg23.bin').is_file()
    assert not p['feet_recorded'] and not p['cue_actuator_control']


def test_formal_capture_analysis_schema_and_calibration_test_separation(tmp_path):
    board=MockBoard()
    out=run(tmp_path,board,setting=settings(mode='formal',purpose='validation'))
    p=out['protocol'];result=out['result']
    assert p['complete'],p['error']
    assert [t['role'] for t in p['trials']]==['daily_calibration']*8+['locked_test']*24
    assert p['planned_minimum_seconds']==820
    assert p['longitudinal_model_config']['calibration_shift_fraction']==.5
    assert result is not None,p.get('analysis_error')
    assert not result['capture_issues'],result['capture_issues']
    assert not result['protocol_issues'],result['protocol_issues']
    assert result['decision']['primary_included_trials']==0  # Human review never defaulted to clean.


@pytest.mark.parametrize('gain',[None,24])
def test_unknown_or_wrong_gain_rejected_without_fabricated_raw(tmp_path,gain):
    board=MockBoard();board.state['afe_pga_gain']=gain
    out=run(tmp_path,board)
    assert not out['protocol']['complete']
    assert '增益' in out['protocol']['error']
    assert not Path(out['folder'],'capture','raw_eg23.bin').exists()
    assert Path(out['folder'],'protocol.json').is_file()


def test_gain_change_during_preparation_preserves_partial(tmp_path):
    board=MockBoard()
    def display(name,*args):
        if name=='PREPARATION':board.state['afe_pga_gain']=24
        return dict(host_render_ack_ns=42)
    out=run(tmp_path,board,display=display)
    assert not out['protocol']['complete']
    assert Path(out['folder'],'capture','raw_eg23.bin').stat().st_size>0
    assert not out['protocol']['trials'][0]['complete']


def test_stop_while_waiting_for_operator_saves_partial(tmp_path):
    stop=FastStop();board=MockBoard()
    def gate(name,trial,monitor):stop.set();monitor()
    out=run(tmp_path,board,stop=stop,gate=gate)
    assert not out['protocol']['complete'] and Path(out['zip']).exists()
    assert '操作者停止' in out['protocol']['error']


def test_missing_display_ack_stops_before_analysis_window(tmp_path):
    out=run(tmp_path,MockBoard(),display=lambda *args:{})
    assert not out['protocol']['complete']
    assert not any('baseline_start_us' in t for t in out['protocol']['trials'])


def test_qc_labels_are_actual_hardware_mapping_and_cz_only():
    rows=[dict(channel=i,usable=i==2) for i in range(16)]
    motor=gait.MAPPINGS['motor16_gaitprep_v1']['channels']
    result=gait.qc_for_mapping(dict(channels=rows,issues=[]),motor)
    assert result['gait_ready'] and result['channels'][2]['electrode']=='Cz'
    assert not result['support_ready']['C3']
    result=gait.qc_for_mapping(dict(channels=rows,issues=[]),gait.MAPPINGS['wide16_v1']['channels'])
    assert not result['gait_ready']


def test_neural_phase_screens_identical_both_conditions():
    for phase in ('BASELINE','PREPARATION','SETTLE'):
        assert gait.participant_text(phase,{'label':'prepare_step'},'right')==gait.participant_text(phase,{'label':'quiet_stand'},'right')==('+','')
    assert gait.participant_text('GO',{'label':'prepare_step'},'right')==gait.participant_text('GO',{'label':'quiet_stand'},'right')


def test_no_qc_no_task(tmp_path):
    out=run(tmp_path,MockBoard(),prechecks={})
    assert not out['protocol']['complete'] and '质控' in out['protocol']['error']


def test_review_backup_preserves_unknown_and_original(tmp_path):
    path=tmp_path/'trial_reviews.csv'
    rows=gait.blank_reviews(gait.make_plan(1,'short','development'))
    gait.write_reviews(path,rows);original=path.read_bytes()
    rows[0]['decision']='exclude';gait.write_reviews(path,rows)
    assert next((tmp_path/'review_history').glob('*.csv')).read_bytes()==original
    assert rows[1]['early_movement']=='unknown'


def test_review_export_is_separate_and_keeps_original_files(tmp_path):
    folder=tmp_path/'SYNTHETIC';folder.mkdir()
    (folder/'protocol.json').write_text('{}')
    (folder/'manifest.json').write_text('{"original":true}')
    original=(folder/'manifest.json').read_bytes()
    one=gait.export_review_bundle(folder);two=gait.export_review_bundle(folder)
    assert one!=two and one.exists() and two.exists()
    assert (folder/'manifest.json').read_bytes()==original


def test_zip_failure_returns_saved_raw_folder(tmp_path):
    with patch.object(gait,'archive',side_effect=OSError('synthetic archive failure')):
        out=run(tmp_path,MockBoard(),kind='QC')
    assert out['zip'] is None
    assert Path(out['folder'],'capture','raw_eg23.bin').exists()
    assert out['protocol']['archive_error']=='synthetic archive failure'


def test_review_gui_handles_spreadsheet_reordering_by_trial_index(tmp_path):
    trials=gait.make_plan(3,'short','development')
    rows=gait.blank_reviews(trials);rows[3]['notes']='trial3only'
    path=tmp_path/'trial_reviews.csv';gait.write_reviews(path,list(reversed(rows)))
    result=gait.load_reviews_for_gui(dict(trials=trials),path)
    assert [int(x['index']) for x in result]==list(range(8))
    assert result[3]['notes']=='trial3only' and result[0]['notes']==''


def test_review_gui_rejects_duplicate_or_empty_trial_list(tmp_path):
    trials=gait.make_plan(3,'short','development');rows=gait.blank_reviews(trials)
    rows[0]['index']=1;path=tmp_path/'trial_reviews.csv';gait.write_reviews(path,rows)
    with pytest.raises(ValueError):gait.load_reviews_for_gui(dict(trials=trials),path)
    with pytest.raises(ValueError):gait.load_reviews_for_gui(dict(trials=[]),path)
