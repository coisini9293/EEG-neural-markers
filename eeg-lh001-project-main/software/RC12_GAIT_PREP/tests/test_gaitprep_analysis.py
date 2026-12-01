"""Synthetic numerical/contract tests. No fixture is a participant recording."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Python'))
import eeg_gaitprep_analysis as a
from eeg_timing_analysis import DTYPE
from eeg_timing_control import FIXED_KEYS
from eeg_rld_control import DEVICE_ERROR_KEYS

WIDE = ['Fp1', 'F3', 'F7', 'C3', 'T7', 'P3', 'O1', 'Fz',
        'Fp2', 'F4', 'F8', 'C4', 'T8', 'P4', 'O2', 'Cz']
MOTOR = ['C3', 'C4', 'Cz', 'FC3', 'FC4', 'CP3', 'CP4', 'FCz',
         'CPz', 'Fz', 'P3', 'Pz', 'P4', 'O1', 'Oz', 'O2']


def status(gain=12):
    s = {key: 0 for key in FIXED_KEYS}
    s.update({key: 0 for key in DEVICE_ERROR_KEYS})
    s.update(boot_id='SYNTHETIC_NOT_A_DEVICE', fw_revision='20261108_RC12_TIMING_DIAG_V1',
             afe_pga_gain=gain, timing_profile=2, rld_drive_enabled=False,
             rld_requested_on=False, rld_fault=False, rld_head_readback=1,
             control_requested_id=1, control_applied_id=1, timing_requested_id=2,
             timing_applied_id=2, test_pattern=0, startup_config_ok=True,
             acquisition_enabled=True, uptime_us=1000000)
    return s


def review(index):
    return dict(index=index, decision='keep', task_compliance='yes', early_movement='not_observed',
                eye_head_jaw_motion='not_observed', signal_issue='no_concern',
                reviewer='SYNTHETIC_TEST_ONLY', notes='Numerical fixture, never human results.')


def raw_array(seconds=3, gain=12, offset=True):
    times = np.arange(1000000, 1000000 + int(seconds * 1e6), 4386, dtype=np.uint64)
    raw = np.zeros(len(times), dtype=DTYPE)
    raw['magic'] = b'EG23'
    raw['seq'] = np.arange(len(raw), dtype=np.uint32)
    raw['start'] = times
    raw['end'] = times + 4300
    raw['flags'] = 512 | 1  # NOTIFY; expected >4 ms scan budget is not a failure.
    raw['offset'] = np.arange(8) * 500 + 500 if offset else 0
    for ch in range(16):
        t = (times.astype(float) + raw['offset'][:, ch % 8]) / 1e6
        uv = 10 * np.sin(2 * np.pi * 20 * t) + 5 * np.sin(2 * np.pi * 10 * t)
        raw['code'][:, ch] = np.rint(uv * gain * 8388607 / 2.5e6).astype(np.int32)
    return raw


def save_raw(path, raw):
    for i, row in enumerate(raw):
        raw['crc'][i] = zlib.crc32(row.tobytes()[:128]) & 0xffffffff
    path.write_bytes(raw.tobytes())


def fixture(folder, *, channels=None, reviewed=False, go_uv=10):
    channels = list(channels or WIDE)
    folder.mkdir()
    (folder / 'capture').mkdir()
    trials = []
    for i in range(8):
        b0 = 2000000 + i * 20000000
        trials.append(dict(index=i, label=a.LABELS[i % 2], role='practice', block=i // 4 + 1,
            complete=True, baseline_start_us=b0, baseline_end_us=b0 + 3000000,
            preparation_start_us=b0 + 5000000, preparation_end_us=b0 + 10000000,
            go_start_us=b0 + 10000000, go_end_us=b0 + 13000000,
            device_before=status(), device_after=status(),
            review=review(i) if reviewed else a.blank_review(i)))
    raw = raw_array(160)
    cz = channels.index('Cz')
    slot_t = raw['start'].astype(np.int64) + raw['offset'][:, cz % 8]
    for item in trials:
        if item['label'] == 'prepare_step':
            mask = (slot_t >= item['preparation_start_us']) & (slot_t < item['preparation_end_us'])
            t = slot_t[mask] / 1e6
            uv = 5 * np.sin(2 * np.pi * 20 * t) + 5 * np.sin(2 * np.pi * 10 * t)
            raw['code'][mask, cz] = np.rint(uv * 12 * 8388607 / 2.5e6)
        go = (raw['start'] >= item['go_start_us']) & (raw['start'] < item['go_end_us'])
        t = raw['start'][go].astype(float) / 1e6
        raw['code'][go, :] = np.rint(go_uv * np.sin(2 * np.pi * 20 * t) * 12 * 8388607 / 2.5e6)[:, None]
    save_raw(folder / 'capture/raw_eg23.bin', raw)
    transport = dict(frames=len(raw), error='', **{key: 0 for key in a.TRANSPORT_KEYS})
    protocol = dict(version=a.VERSION, task='GAIT', gain=12, expected_profile=2,
        mode='short', purpose='development', complete=True, source='SYNTHETIC_TEST',
        subject_id='SYNTHETIC_NOT_A_PERSON', date='2099-01-01', side='right',
        channels=channels, mapping_id='wide16_v1' if channels == WIDE else 'motor16_gaitprep_v1',
        reference=dict(reference_location='synthetic_ear_REF', rld_location='synthetic_AFz', rld_active=False),
        analysis_config=copy.deepcopy(a.ANALYSIS_CONFIG), analysis_config_sha256=a.config_hash(),
        device_initial=status(), device_final=status(), last_capture_status=status(),
        status_samples=[dict(phase=phase, trial_index=i, position=position, status=status())
                        for i in range(8) for phase in ('BASELINE', 'PREPARATION')
                        for position in ('before', 'after_display', 'end')],
        trials=trials, transport=transport)
    (folder / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
    (folder / 'capture/transport.json').write_text(json.dumps(transport), encoding='utf-8')
    return protocol, raw


def rewrite(folder, protocol):
    (folder / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')


def named(result, index=1, electrode='Cz'):
    return next(r for r in result['trial_metrics'] if r['index'] == index and r['electrode'] == electrode)


def test_actual_slot_rate_and_gain_units():
    x12 = a._window(raw_array(gain=12), 1100000, 3100000, 15, 12)
    x24 = a._window(raw_array(gain=24), 1100000, 3100000, 15, 24)
    assert not x12['issues'] and not x24['issues']
    assert x12['actual_hz'] == pytest.approx(1e6 / 4386)
    assert x12['actual_hz'] != 250
    assert x12['powers']['beta'] == pytest.approx(50, rel=.06)
    assert x12['powers']['beta'] == pytest.approx(x24['powers']['beta'], rel=.002)


def test_unknown_gain_never_defaults_to12():
    out = a._window(raw_array(), 1100000, 3100000, 15, None)
    assert not out['powers'] and any('增益' in x for x in out['issues'])
    assert a._actual_gain({}, {})[0] is None
    assert a._actual_gain(dict(device_before=status(12), device_after=status(24)),
                          dict(device_initial=status(), device_final=status(), last_capture_status=status()))[0] is None


@pytest.mark.parametrize('kind', ['rail', 'step', 'amplitude', 'flat', 'gap', 'flags', 'offset'])
def test_independent_window_qc_rejects_known_artifacts(kind):
    raw = raw_array()
    if kind == 'rail': raw['code'][100, 15] = 8388607
    if kind == 'step': raw['code'][100, 15] += 10000
    if kind == 'amplitude': raw['code'][:, 15] *= 30
    if kind == 'flat': raw['code'][:, 15] = 0
    if kind == 'gap': raw['seq'][100:] += 1
    if kind == 'flags': raw['flags'][100] |= 16
    if kind == 'offset': raw['offset'][100, 7] += 10000
    out = a._window(raw, 1100000, 3100000, 15, 12)
    assert out['issues']


def test_clean_automatic_numeric_result_is_not_human_success(tmp_path):
    session = tmp_path / 'synthetic'
    fixture(session)
    before = {p.relative_to(session): p.read_bytes() for p in session.rglob('*') if p.is_file()}
    result = a.analyze(session)
    row = named(result)
    assert result['raw_crc_verified'] and not result['capture_issues'] and not result['protocol_issues']
    assert row['automatic_qc_pass']
    assert row['beta_db'] == pytest.approx(-6.0206, abs=.10)
    assert row['mu_db'] == pytest.approx(0, abs=.10)
    assert not row['manual_review_pass'] and not row['research_included']
    assert row['hardware_channel_zero_based'] == 15
    assert result['decision']['code'] == 'SOFTWARE_OR_UNKNOWN_SOURCE'
    assert result['decision']['primary_included_trials'] == 0
    for relative, value in before.items(): assert (session / relative).read_bytes() == value
    second = a.analyze(session)
    assert result['output_dir'] != second['output_dir']
    assert Path(result['output_dir'], 'manifest.json').is_file()
    json.dumps(result, allow_nan=False)


def test_channel_map_is_actual_saved_order_not_plugin_name(tmp_path):
    session = tmp_path / 'synthetic_motor'
    fixture(session, channels=MOTOR, reviewed=True)
    result = a.analyze(session)
    assert named(result)['hardware_channel_zero_based'] == 2
    assert named(result)['beta_db'] == pytest.approx(-6.0206, abs=.1)
    assert named(result, electrode='C3')['beta_db'] == pytest.approx(0, abs=.1)
    assert not result['protocol_issues']


def test_go_movement_never_leaks_into_preparation(tmp_path):
    a_dir, b_dir = tmp_path / 'a', tmp_path / 'b'
    fixture(a_dir, go_uv=10)
    fixture(b_dir, go_uv=10000)
    x, y = a.analyze(a_dir), a.analyze(b_dir)
    assert [r['beta_db'] for r in x['trial_metrics']] == [r['beta_db'] for r in y['trial_metrics']]


def test_non_target_bad_channel_does_not_reject_cz(tmp_path):
    session = tmp_path / 'synthetic'
    _, raw = fixture(session, reviewed=True)
    raw['code'][:, WIDE.index('C3')] = 8388607
    save_raw(session / 'capture/raw_eg23.bin', raw)
    result = a.analyze(session)
    assert named(result)['automatic_qc_pass']
    assert not named(result, electrode='C3')['automatic_qc_pass']


def test_missing_and_changed_states_fail_closed_but_keep_numeric(tmp_path):
    session = tmp_path / 'synthetic'
    protocol, _ = fixture(session, reviewed=True)
    del protocol['last_capture_status']
    protocol['status_samples'][2]['status']['afe_pga_gain'] = 24
    rewrite(session, protocol)
    result = a.analyze(session)
    assert result['capture_issues']
    assert named(result)['beta_db'] is not None
    assert not named(result)['automatic_qc_pass']
    assert not named(result)['research_included']


def test_crc_corruption_reports_failure_without_numbers(tmp_path):
    session = tmp_path / 'synthetic'
    fixture(session, reviewed=True)
    path = session / 'capture/raw_eg23.bin'
    payload = bytearray(path.read_bytes()); payload[64] ^= 1; path.write_bytes(payload)
    result = a.analyze(session)
    assert not result['raw_crc_verified']
    assert result['decision']['code'] == 'INVALID_OR_INCOMPLETE_CAPTURE'
    assert all(r['beta_db'] is None for r in result['trial_metrics'])


def write_reviews(path, rows, fields=a.REVIEW_FIELDS):
    with path.open('w', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def test_review_override_strict_ids_fields_audit_and_never_promotes_synthetic(tmp_path):
    session = tmp_path / 'synthetic'
    fixture(session)
    review_file = tmp_path / 'review.csv'
    write_reviews(review_file, [review(i) for i in range(8)])
    result = a.analyze(session, review_file)
    assert named(result)['manual_review_pass']
    assert not named(result)['research_included']
    provenance = json.loads(Path(result['output_dir'], 'provenance.json').read_text(encoding='utf-8'))
    assert provenance['review_sha256'] == hashlib.sha256(review_file.read_bytes()).hexdigest()
    write_reviews(review_file, [review(i) for i in range(7)])
    with pytest.raises(ValueError, match='集合'): a.analyze(session, review_file)
    write_reviews(review_file, [review(i) for i in range(7)] + [review(0)])
    with pytest.raises(ValueError, match='编号'): a.analyze(session, review_file)
    write_reviews(review_file, [{k: v for k, v in review(i).items() if k != 'signal_issue'} for i in range(8)],
                  [k for k in a.REVIEW_FIELDS if k != 'signal_issue'])
    with pytest.raises(ValueError, match='字段'): a.analyze(session, review_file)


def test_changed_analysis_config_does_not_silently_reinterpret(tmp_path):
    session = tmp_path / 'synthetic'
    protocol, _ = fixture(session)
    protocol['analysis_config']['preparation_window_s'] = [0, 2]
    rewrite(session, protocol)
    result = a.analyze(session)
    assert result['protocol_issues'] and not named(result)['automatic_qc_pass']


def test_mapping_name_and_saved_columns_cannot_disagree(tmp_path):
    session = tmp_path / 'synthetic'
    protocol, _ = fixture(session)
    protocol['mapping_id'] = 'motor16_gaitprep_v1'
    rewrite(session, protocol)
    result = a.analyze(session)
    assert any('通道顺序' in x for x in result['protocol_issues'])
    assert not named(result)['automatic_qc_pass']


def test_online_mark_cannot_be_cleared_by_keep_review(tmp_path):
    session = tmp_path / 'synthetic'
    protocol, _ = fixture(session, reviewed=True)
    protocol['trials'][1]['operator_marks'] = [{'type': 'early_motion', 'note': 'SYNTHETIC_TEST'}]
    rewrite(session, protocol)
    result = a.analyze(session)
    assert named(result)['manual_review_pass'] and not named(result)['automatic_qc_pass']
    assert '观察员' in named(result)['exclusion_reasons']


def test_partial_record_keeps_planned_trial_rows_and_accepts_full_review_ids(tmp_path):
    session = tmp_path / 'synthetic'
    protocol, _ = fixture(session, reviewed=True)
    protocol['complete'] = False
    protocol['trials'][-1]['complete'] = False
    del protocol['trials'][-1]['preparation_start_us']
    rewrite(session, protocol)
    write_reviews(session / 'trial_reviews.csv', [review(i) for i in range(8)])
    result = a.analyze(session)
    assert len(result['trial_metrics']) == 24
    assert named(result, index=7)['beta_db'] is None
    assert named(result, index=1)['beta_db'] is not None
    assert not any(r['research_included'] for r in result['trial_metrics'])


def test_role_summary_never_pools_calibration_with_locked_test():
    rows = []
    for role, difference in [('daily_calibration', 20), ('locked_test', -2)]:
        for label in a.LABELS:
            for electrode in a.ELECTRODES:
                rows.append(dict(role=role, electrode=electrode, instruction_label=label,
                    research_included=True, beta_db=difference if label == 'prepare_step' else 0, mu_db=0))
    _, contrasts = a._summary(rows)
    assert next(r for r in contrasts if r['role'] == 'locked_test' and r['electrode'] == 'Cz' and r['band'] == 'beta')['prepare_minus_quiet_mean_db'] == -2
    assert next(r for r in contrasts if r['role'] == 'daily_calibration' and r['electrode'] == 'Cz' and r['band'] == 'beta')['prepare_minus_quiet_mean_db'] == 20


def test_aggregate_rejects_synthetic_and_tampered_results(tmp_path):
    session = tmp_path / 'synthetic'
    fixture(session)
    result = a.analyze(session)
    with pytest.raises(ValueError, match='模拟'): a.aggregate([result['output_dir']], tmp_path / 'aggregate')
    path = Path(result['output_dir']) / 'trial_neural_metrics.csv'
    path.write_text(path.read_text(encoding='utf-8-sig') + '\ntampered', encoding='utf-8')
    with pytest.raises(ValueError, match='修改'): a.aggregate([result['output_dir']], tmp_path / 'aggregate')
