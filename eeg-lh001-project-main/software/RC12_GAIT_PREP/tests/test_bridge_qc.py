"""Independent numerical screening checks; no network or live hardware required."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Python'))
from eeg_bridge_qc import live_metrics, summarize
from eeg_timing_analysis import CHANNELS, DTYPE, read_raw


BEGIN = 1_000_000
END = BEGIN + 30_000_000


def clean_raw(seconds=30):
    times = np.arange(0, int(seconds * 1e6), 4386, dtype=np.uint64)
    raw = np.zeros(len(times), dtype=DTYPE)
    raw['magic'] = b'EG23'
    raw['seq'] = np.arange(len(raw), dtype=np.uint32)
    raw['start'] = BEGIN + times
    raw['end'] = raw['start'] + 4300
    raw['flags'] = 512 | 1  # NOTIFY plus expected >4ms scan flag is allowed.
    raw['offset'] = np.arange(8) * 500 + 500
    uv = 10 * np.sin(2 * np.pi * 10 * times.astype(float) / 1e6)
    code = np.rint(uv / (2.5e6 / (12 * 8388607))).astype(np.int32)
    raw['code'] = code[:, None]
    return raw


def named(result, electrode):
    return next(r for r in result['channels'] if r['electrode'] == electrode)


def tuples(raw):
    return [(bytes(r['magic']), int(r['seq']), int(r['start']), int(r['end']), int(r['flags']),
             0, 0, *map(int, r['offset']), *map(int, r['code']), int(r['crc'])) for r in raw]


def test_clean_data_can_pass_but_no_physiology_claim():
    out = summarize(clean_raw(), BEGIN, END)
    assert out['mi_ready'] and out['alpha_ready']
    assert out['purpose'] == 'screening_not_physiology'
    assert out['omitted_tail_seconds'] == 2
    assert all(r['clean_windows'] == 7 for r in out['channels'])
    assert named(out, 'C3')['rms_uv'] == pytest.approx(7.07, rel=.04)
    json.dumps(out, allow_nan=False)


def test_dc_is_not_removed_before_near_rail_check_including_tail():
    raw = clean_raw()
    raw['code'][:, CHANNELS.index('C3')] += 8_100_000
    out = summarize(raw, BEGIN, END)
    assert not out['mi_ready'] and out['alpha_ready']
    assert named(out, 'C3')['dc_median_mv'] > 200
    assert named(out, 'C3')['near_rail_count'] == len(raw)
    raw = clean_raw()
    raw['code'][-1, CHANNELS.index('C3')] = 8388607
    out = summarize(raw, BEGIN, END)
    assert named(out, 'C3')['clean_windows'] == 7
    assert named(out, 'C3')['exact_rail_count'] == 1
    assert not out['mi_ready']


def test_no_new_eighty_percent_gate_and_non_target_does_not_veto():
    raw = clean_raw()
    raw['code'][:, CHANNELS.index('C3')] += 7_000_000
    raw['code'][:, CHANNELS.index('O1')] += 8_100_000
    out = summarize(raw, BEGIN, END)
    assert .8 < named(out, 'C3')['peak_fraction'] < .95
    assert out['mi_ready'] and out['alpha_ready']
    assert not named(out, 'O1')['usable']


@pytest.mark.parametrize('bit', [2, 4, 8, 16, 32])
def test_bad_frame_flags_in_tail_reject_both(bit):
    raw = clean_raw()
    raw['flags'][-1] |= bit
    out = summarize(raw, BEGIN, END)
    assert not out['mi_ready'] and not out['alpha_ready']
    assert out['issues']


def test_profile_gap_flatline_and_missing_edges():
    raw = clean_raw()
    raw['flags'][-1] = 1
    assert not summarize(raw, BEGIN, END)['mi_ready']
    raw = clean_raw()
    raw['seq'][-1] += 1
    assert not summarize(raw, BEGIN, END)['mi_ready']
    raw = clean_raw()
    raw['code'][:, CHANNELS.index('C4')] = 12345
    out = summarize(raw, BEGIN, END)
    assert not out['mi_ready'] and out['alpha_ready']
    assert named(out, 'C4')['clean_windows'] == 0
    assert not summarize(clean_raw()[30:], BEGIN, END)['mi_ready']


def test_large_timestamp_gap_with_consecutive_sequence_in_tail_rejected():
    raw = clean_raw()
    raw['start'][-1] += 15000
    raw['end'][-1] += 15000
    # Last frame then lies outside requested interval; move earlier frame instead.
    raw['start'][-5] -= 13000
    raw['end'][-5] -= 13000
    out = summarize(raw, BEGIN, END)
    assert not out['mi_ready'] and not out['alpha_ready']


def test_only_five_clean_windows_needed_and_full_segment_step_is_reported():
    raw = clean_raw()
    index = CHANNELS.index('C3')
    for second in (1, 5):
        sample = np.searchsorted(raw['start'], BEGIN + second * 1_000_000)
        raw['code'][sample, index] += 100000
    raw['code'][-1, index] += 100000
    out = summarize(raw, BEGIN, END)
    assert named(out, 'C3')['clean_windows'] == 5
    assert named(out, 'C3')['step_uv'] > 2000
    assert out['mi_ready']
    sample = np.searchsorted(raw['start'], BEGIN + 9_000_000)
    raw['code'][sample, index] += 100000
    assert not summarize(raw, BEGIN, END)['mi_ready']


def test_live_latest_four_seconds_and_no_formal_ready():
    raw = clean_raw(6)
    out = live_metrics(tuples(raw))
    assert out['window_ready'] and out['live_only']
    assert not out['mi_ready'] and not out['alpha_ready']
    assert out['end_us'] == int(raw['start'][-1])
    assert out['begin_us'] == out['end_us'] - 4_000_000
    assert all(r['clean_windows'] == 1 for r in out['channels'])
    assert not live_metrics(tuples(raw[:400]))['window_ready']
    assert not live_metrics([])['window_ready']


def test_invalid_fields_and_empty_input_do_not_claim_ready():
    raw = clean_raw()
    raw['end'][4] = raw['start'][4] - 1
    assert not summarize(raw, BEGIN, END)['mi_ready']
    raw = clean_raw()
    raw['offset'][5, 7] = 10000
    assert not summarize(raw, BEGIN, END)['mi_ready']
    raw = clean_raw()
    raw['code'][5, 0] = 1 << 23
    assert not summarize(raw, BEGIN, END)['alpha_ready']
    out = summarize(np.zeros(0, dtype=DTYPE), BEGIN, END)
    assert not out['mi_ready'] and not out['alpha_ready']
    json.dumps(out, allow_nan=False)
    with pytest.raises(ValueError):
        summarize(raw, BEGIN, END, gain=0)
    with pytest.raises(ValueError):
        summarize(np.zeros(10), BEGIN, END)


def test_actual_old_alpha_main_channels_fail_screening():
    workspace = Path(__file__).resolve().parents[3]
    folder = workspace / 'work/analysis_alpha_20261109/source/ALPHA_P001_20261109_174248_778873'
    if not folder.is_dir():
        pytest.skip('Local reference recording is not bundled for distribution.')
    raw = read_raw(folder / 'capture/raw_eg23.bin')
    protocol = json.loads((folder / 'protocol.json').read_text(encoding='utf-8'))
    results = [summarize(raw, s['analysis_start_us'], s['analysis_end_us']) for s in protocol['stages']]
    assert not any(r['mi_ready'] for r in results)
    print('Old Alpha MI clean windows:', [
        {c: named(r, c)['clean_windows'] for c in ('C3', 'C4', 'Cz', 'O2')} for r in results])
