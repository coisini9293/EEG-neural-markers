"""Offline synthetic tests only; never contacts EEG hardware or the network."""
from pathlib import Path
import json
import math
import tempfile
import unittest
import zlib

import numpy as np

from eeg_mi_pilot_analysis import analyze, _power_change
from eeg_timing_analysis import CHANNELS, DTYPE
from eeg_timing_control import FIXED_KEYS
from eeg_rld_control import DEVICE_ERROR_KEYS


def synthetic_capture():
    rng = np.random.default_rng(982711)
    trials = []
    begin = 2_000_000
    schedules = [(0, True, ['LEFT', 'RIGHT', 'LEFT', 'RIGHT'])]
    for block in (1, 2):
        labels = ['LEFT'] * 10 + ['RIGHT'] * 10
        rng.shuffle(labels)
        schedules.append((block, False, labels))
    for block, practice, labels in schedules:
        for label in labels:
            trials.append(dict(index=len(trials), label=label, practice=practice, block=block,
                               complete=True, baseline_start_us=begin,
                               baseline_end_us=begin + 4_000_000,
                               imagery_start_us=begin + 5_000_000,
                               imagery_end_us=begin + 9_000_000))
            begin += 10_000_000
    times = np.arange(0, begin, 4386, dtype=np.uint64)
    raw = np.zeros(len(times), dtype=DTYPE)
    raw['magic'] = b'EG23'
    raw['seq'] = np.arange(len(times), dtype=np.uint32)
    raw['start'] = times
    raw['end'] = times + 4200
    raw['flags'] = 2 << 8
    raw['offset'] = np.arange(8) * 500
    t = (times[:, None] + raw['offset'][:, np.arange(16) % 8]) / 1e6
    amplitudes = np.full((len(times), 16), 12.)
    for trial in trials:
        mask = (times >= trial['imagery_start_us']) & (times < trial['imagery_end_us'])
        channel = 'C3' if trial['label'] == 'RIGHT' else 'C4'
        amplitudes[mask, CHANNELS.index(channel)] = 6.
    uv = amplitudes * np.sin(2 * np.pi * 10 * t)
    uv += 6 * np.sin(2 * np.pi * 20 * t) + rng.normal(0, .35, uv.shape)
    uv += np.arange(16)[None, :] * 100.
    raw['code'] = np.rint(uv * 12 * 8388607 / 2.5e6).astype(np.int32)
    status = {key: 1 for key in FIXED_KEYS}
    status.update({key: 0 for key in DEVICE_ERROR_KEYS})
    status.update(afe_pga_gain=12, timing_profile=2, rld_drive_enabled=False,
                  rld_requested_on=False, rld_fault=False, rld_head_readback=1,
                  control_requested_id=1, control_applied_id=1,
                  timing_requested_id=1, timing_applied_id=1,
                  test_pattern=0, startup_config_ok=True, acquisition_enabled=True)
    transport = dict(crc_errors=0, resync_bytes=0, invalid_frames=0, sequence_gaps=0,
                     duplicates=0, backwards=0, error='', frames=len(raw))
    protocol = dict(complete=True, trials=trials, gain=12, expected_profile=2,
                    channels=CHANNELS, device_initial=status, device_final=dict(status),
                    transport=transport, timing_limitation='synthetic marker test only')
    return raw, protocol


def write_capture(folder, raw, protocol):
    folder = Path(folder)
    (folder / 'capture').mkdir(parents=True, exist_ok=True)
    # Verify the real public raw parser, including its CRC implementation.
    packet = bytearray(raw.tobytes())
    for pos in range(0, len(packet), 132):
        crc = zlib.crc32(packet[pos:pos + 128]) & 0xffffffff
        packet[pos + 128:pos + 132] = crc.to_bytes(4, 'little')
    (folder / 'capture' / 'raw_eg23.bin').write_bytes(packet)
    (folder / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False), encoding='utf-8')


class MotorImageryAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_raw, cls.source_protocol = synthetic_capture()

    def execute(self, mutate=None):
        raw = self.source_raw.copy()
        protocol = json.loads(json.dumps(self.source_protocol))
        if mutate:
            mutate(raw, protocol)
        with tempfile.TemporaryDirectory(prefix='eeg_mi_analysis_') as folder:
            write_capture(folder, raw, protocol)
            result = analyze(folder)
            for name in ('mi_analysis.json', 'report.txt', 'report.html'):
                self.assertTrue((Path(folder) / name).is_file())
            disk = (Path(folder) / 'mi_analysis.json').read_text(encoding='utf-8')
            self.assertNotIn('NaN', disk)
            self.assertNotIn('Infinity', disk)
            self.assertEqual(json.loads(disk)['decision'], result['decision'])
            return result

    def test_valid_shared_cohort_and_predeclared_band_change(self):
        result = self.execute()
        self.assertEqual(result['decision']['code'], 'OPERATIONAL_MINIMUM_MET')
        self.assertEqual(result['shared_clean_counts'], dict(LEFT=20, RIGHT=20))
        self.assertEqual(len(result['trials']), 44)
        self.assertTrue(result['raw_crc_verified'])
        self.assertAlmostEqual(result['raw_audit']['device_hz'], 1e6 / 4386, places=8)
        self.assertFalse(result['decision']['physiological_effect_confirmed'])
        self.assertFalse(result['decision']['classification_validated'])
        row = next(s for s in result['summaries'] if s['label'] == 'RIGHT' and
                   s['electrode'] == 'C3' and s['block'] is None)
        self.assertEqual(row['channel_paired_trials'], 20)
        self.assertAlmostEqual(row['bands']['mu_8_13']['percent_change']['median'], -75., delta=1.)
        self.assertAlmostEqual(row['bands']['mu_8_13']['change_db']['median'], -6.02, delta=.1)
        # Practice data cannot increase the 20-trial formal class count.
        self.assertEqual(sum(t['included_in_formal_comparison'] for t in result['trials']), 40)

    def test_missing_sequence_is_global_failure(self):
        def mutate(raw, protocol):
            raw['seq'][len(raw) // 2:] += 1
        result = self.execute(mutate)
        self.assertEqual(result['decision']['code'], 'INVALID_CAPTURE')
        self.assertEqual(result['raw_audit']['sequence_gaps'], 1)
        self.assertFalse(result['summary_inference_eligible'])

    def test_high_noise_requires_both_primary_channels_clean(self):
        def mutate(raw, protocol):
            bad = [t for t in protocol['trials'] if not t['practice'] and t['label'] == 'LEFT'][:10]
            ch = CHANNELS.index('C3')
            for t in bad:
                mask = (raw['start'] >= t['imagery_start_us']) & (raw['start'] < t['imagery_end_us'])
                raw['code'][mask, ch] = np.rint(1000 * np.sin(
                    2 * np.pi * 3 * raw['start'][mask] / 1e6) * 12 * 8388607 / 2.5e6)
        result = self.execute(mutate)
        self.assertEqual(result['decision']['code'], 'INSUFFICIENT_CLEAN_TRIALS')
        self.assertEqual(result['shared_clean_counts'], dict(LEFT=10, RIGHT=20))
        # Although C4 itself remains clean, C3 failures exclude the same trials.
        row = next(s for s in result['summaries'] if s['label'] == 'LEFT' and
                   s['electrode'] == 'C4' and s['block'] is None)
        self.assertEqual(row['channel_paired_trials'], 10)

    def test_partial_never_passes_with_good_available_data(self):
        def mutate(raw, protocol):
            protocol['complete'] = False
            protocol['stop_reason'] = 'USER_STOP'
            protocol['trials'] = protocol['trials'][:8]
        result = self.execute(mutate)
        self.assertEqual(result['decision']['code'], 'INCOMPLETE')
        self.assertFalse(result['decision']['operational_minimum_met'])

    def test_operator_mark_excluded_without_hiding_automatic_qc(self):
        def mutate(raw, protocol):
            trial = next(t for t in protocol['trials'] if not t['practice'])
            trial['operator_marked'] = True
            trial['operator_marks'] = [dict(observed_phase='IMAGERY', host_mark_ns=12345)]
        result = self.execute(mutate)
        self.assertEqual(sum(result['shared_clean_counts'].values()), 39)
        self.assertEqual(result['operator_excluded_formal_trials'], 1)
        trial = next(t for t in result['trials'] if t['operator_marked'])
        self.assertFalse(trial['shared_primary_clean'])
        c3 = next(c for c in trial['channels'] if c['electrode'] == 'C3')
        self.assertTrue(c3['paired_qc_clean'])
        self.assertFalse(c3['paired_clean'])

    def test_rld_and_profile_mismatch_fail_full_capture(self):
        def mutate(raw, protocol):
            raw['flags'][100] = 16
        result = self.execute(mutate)
        self.assertEqual(result['decision']['code'], 'INVALID_CAPTURE')
        self.assertEqual(result['raw_audit']['rld_on_frames'], 1)
        self.assertEqual(result['raw_audit']['profile_mismatch_frames'], 1)

    def test_crc_failure_still_writes_reports_and_escapes_html(self):
        with tempfile.TemporaryDirectory(prefix='eeg_mi_crc_') as folder:
            protocol = json.loads(json.dumps(self.source_protocol))
            protocol['transport']['error'] = '<script>bad()</script>'
            write_capture(folder, self.source_raw, protocol)
            raw_path = Path(folder) / 'capture' / 'raw_eg23.bin'
            data = bytearray(raw_path.read_bytes())
            data[72] ^= 1
            raw_path.write_bytes(data)
            result = analyze(folder)
            self.assertEqual(result['decision']['code'], 'INVALID_CAPTURE')
            self.assertFalse(result['raw_crc_verified'])
            html = (Path(folder) / 'report.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>bad()', html)
            self.assertIn('&lt;script&gt;bad()', html)
            self.assertTrue((Path(folder) / 'report.txt').is_file())

    def test_zero_power_has_no_ratio_or_nan(self):
        for baseline, imagery in ((0., 1.), (1., 0.), (0., 0.)):
            result = _power_change(baseline, imagery)
            self.assertFalse(result['valid'])
            self.assertIsNone(result['percent_change'])
            self.assertIsNone(result['log_ratio'])
            json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
