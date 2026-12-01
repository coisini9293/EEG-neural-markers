"""Safety gate regressions, metadata isolation and invariant task contrasts."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Python'))
from eeg_gaitprep_ui import FreshPressGate,load_preferences,save_preferences,step_geometry,teaching_pages
from EEG_Gait_Preparation import participant_text
from eeg_gaitprep_protocol import make_plan,planned_duration_seconds

def test_fresh_release_once_no_held_key_or_timed_phase_skip():
    now=[0.];g=FreshPressGate(lambda:now[0])
    g.press('space');g.arm();now[0]=1;g.press('space')
    assert not g.release('space')  # Held before gate; repeat is not approval.
    g.press('space');assert g.release('space')
    assert not g.release('space')
    g.press('space');g.disarm();assert not g.release('space')
    g.arm();g.press('Return');assert not g.release('Return')  # New gate paint guard.
    now[0]+=1;g.press('Return');g.lose_focus();assert not g.release('Return')
    g.press('Return');assert g.release('Return')

def test_preferences_never_share_subject_wiring_consent_or_qc(tmp_path):
    p=tmp_path/'preferences.json';s=dict(subject_id='P008',mapping_id='motor16_gaitprep_v1',side='right',
        step_distance_cm='12',stance_width_cm='20',floor_mark_id='A',reference_site='左耳垂',qc='PASS',understood=True)
    save_preferences(p,s)
    loaded=load_preferences(p,s)
    assert loaded['step_distance_cm']=='12' and loaded['side']=='right'
    assert not {'qc','reference_site','understood'} & loaded.keys()
    assert load_preferences(p,dict(s,subject_id='P009'))=={}
    assert load_preferences(p,dict(s,mapping_id='wide16_v1'))=={}

def test_target_geometry_never_invents_actual_step_distance():
    assert step_geometry({})['step_distance_cm'] is None
    a=step_geometry(dict(step_distance_cm='12.5'))
    assert a['step_distance_cm']==12.5 and a['target_is_measured_movement'] is False
    for bad in ['nan','inf','-1','0','abc']:
        with pytest.raises(ValueError):step_geometry(dict(step_distance_cm=bad))

def test_pre_go_pixels_and_duration_unchanged_recovery_condition_specific():
    for phase in ('SETTLE','BASELINE','PREPARATION','GO'):
        assert participant_text(phase,dict(label='prepare_step'),'right')==participant_text(phase,dict(label='quiet_stand'),'right')
    assert participant_text('RECOVERY',dict(label='quiet_stand'),'right')[0]=='放松静站'
    assert participant_text('RECOVERY',dict(label='prepare_step'),'left')[0]=='返回起点'
    assert '左脚' in participant_text('RECOVERY',dict(label='prepare_step'),'left')[1]
    assert planned_duration_seconds(make_plan(24,'short'),True)==195
    assert planned_duration_seconds(make_plan(24,'formal'),True)==855
    assert len(teaching_pages('right'))==4
