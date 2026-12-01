"""Rest cadence is separate from condition randomization; legacy data stay legacy."""
import sys
from pathlib import Path
from copy import deepcopy
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Python'))
import eeg_gaitprep_protocol as p
import eeg_gaitprep_analysis as a
from test_gaitprep_capture import run, settings, MockBoard
from test_gaitprep_longitudinal import dataset
from eeg_gaitprep_longitudinal import evaluate_records

@pytest.mark.parametrize('mode,cadence,seconds,rests',[('short',8,160,0),('short',4,220,1),('formal',8,820,3),('formal',4,1060,7)])
def test_exact_timing_and_actual_rest_events(tmp_path,mode,cadence,seconds,rests):
    out=run(tmp_path,MockBoard(),setting=settings(mode=mode,rest_every_trials=cadence))
    protocol=out['protocol']
    assert protocol['complete'],protocol['error']
    assert protocol['planned_minimum_seconds']==seconds
    assert len([c for c in protocol['cues'] if c['name']=='SEATED_REST'])==rests
    assert len([g for g in protocol['gates'] if g['name']=='STAND_READY'])==rests+1
    assert protocol['version']=='1.2.0' and protocol['randomization_block_trials']==4
    for start in range(0,len(protocol['trials']),4):
        assert sorted(t['label'] for t in protocol['trials'][start:start+4])==['prepare_step']*2+['quiet_stand']*2
    assert not out['result']['protocol_issues']

@pytest.mark.parametrize('value',[0,1,3,12,None,True,'unknown'])
def test_invalid_cadence_never_defaults_silently(value):
    with pytest.raises(ValueError):p.validate_settings(settings(rest_every_trials=value))

def test_mixed_cadence_or_geometry_cannot_be_pooled():
    for field in ('acquisition_schedule','step_geometry'):
        records=dataset()
        for row in records:row['result'][field]={'stable':'same'}
        records[-1]['result'][field]={'different':'value'}
        with pytest.raises(ValueError):evaluate_records(records)

def test_legacy_has_own_schedule_and_window_configuration_is_unchanged():
    before={'version':'1.1.0','instruction_revision':'2026-11-12.1'}
    original=deepcopy(before)
    assert p.rest_signature(before)['rest_every_trials']==4
    assert before==original
    assert a.ANALYSIS_CONFIG['version']=='1.1.0'
    assert a.ANALYSIS_CONFIG['baseline_window_s']==[.5,2.5]
    assert a.ANALYSIS_CONFIG['preparation_window_s']==[1.,3.]
