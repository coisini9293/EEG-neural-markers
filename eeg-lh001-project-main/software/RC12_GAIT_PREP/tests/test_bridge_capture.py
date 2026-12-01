"""Runner orchestration tests with an in-process clock/device, never a real board."""
import ast
import json
import queue
from pathlib import Path
import struct
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
import zipfile
import zlib

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Python'))
import EEG_MI_Bridge as bridge
from eeg_rld_control import DEVICE_ERROR_KEYS
from eeg_timing_analysis import CHANNELS, DTYPE
from eeg_timing_control import FIXED_KEYS


FRAME = struct.Struct('<4sIQQIHH8I16iI')


class MockBoard:
    """Advances device microseconds on snapshots; real guards still run."""
    def __init__(self, lag_us=0):
        self.now = 10_000_000
        self.start = self.now
        self.lag = lag_us
        self.commands = []
        self.profiles = []
        self.events = []
        self.receiver = None
        self.close_counter_increment = False
        self.inject_transport_error = ''
        self.on_close = None
        self.state = {key: 0 for key in FIXED_KEYS}
        self.state.update(boot_id=1234, fw_revision=bridge.REVISION, afe_pga_gain=12,
            timing_control_version=1, startup_config_ok=True, acquisition_enabled=True,
            rld_drive_enabled=False, rld_requested_on=False, rld_fault=False,
            rld_head_readback=1, control_requested_id=1, control_applied_id=1,
            control_client_token=1, timing_profile=2, timing_requested_profile=2,
            timing_requested_id=1, timing_applied_id=1, timing_client_token=1,
            target_hz=250, mux_settle_us=20, spi_hz=8000000, register_spi_hz=1000000,
            single_shot=True)
        self.state.update({key: 0 for key in DEVICE_ERROR_KEYS})

    def request(self, *args, **kwargs):
        self.now += 100_000
        result = dict(self.state, uptime_us=self.now)
        self.events.append(('status', self.now))
        return result

    def command(self, device, action, *args, **kwargs):
        self.commands.append(action)
        assert action == 'off', 'This workflow must never request ON.'
        for key in ('control_requested_id', 'control_applied_id', 'control_client_token'):
            self.state[key] += 1
        return self.request()

    def profile(self, host, value, *args, **kwargs):
        self.profiles.append(value)
        assert value == 2
        for key in ('timing_requested_id', 'timing_applied_id', 'timing_client_token'):
            self.state[key] += 1
        return self.request()

    def receiver_factory(self, host, port, folder, emit, frame_guard=None):
        board = self
        class MockReceiver:
            def __init__(self):
                self.folder = Path(folder)
                self.guard = frame_guard
                self.latest = None
                self.closed = False
                self.report = {}
                self.ready = SimpleNamespace(wait=lambda _: True)
                self.thread = SimpleNamespace(start=lambda: self.snapshot())

            def snapshot(self):
                board.now += 1_000_000
                timestamp = board.now - board.lag
                seq = max(0, (timestamp - board.start) // 4386)
                self.latest = (b'EG23', seq, timestamp, timestamp + 4300, 513, 0, 0,
                               *[500 + k * 500 for k in range(8)], *([123] * 16), 0)
                if self.guard:
                    self.guard(self.latest)
                board.events.append(('frame', timestamp))
                return self.latest, board.inject_transport_error

            def close(self):
                board.events.append(('close', board.now))
                self.closed = True
                last = self.latest[2] if self.latest else board.now
                times = np.arange(board.start, last + 4386, 4386, dtype=np.uint64)
                raw = np.zeros(len(times), dtype=DTYPE)
                raw['magic'] = b'EG23'
                raw['seq'] = np.arange(len(times))
                raw['start'] = times
                raw['end'] = times + 4300
                raw['flags'] = 513
                raw['offset'] = 500 + np.arange(8) * 500
                uv = 10 * np.sin(2 * np.pi * 10 * (times.astype(float) - board.start) / 1e6)
                raw['code'] = np.rint(uv / (2.5e6 / (12 * 8388607))).astype(np.int32)[:, None]
                for record in raw:
                    record['crc'] = zlib.crc32(record.tobytes()[:128]) & 0xffffffff
                (self.folder / 'raw_eg23.bin').write_bytes(raw.tobytes())
                self.report = dict(error=board.inject_transport_error, frames=len(raw),
                    crc_errors=0, sequence_gaps=0, duplicates=0, backwards=0)
                bridge.save(self.folder / 'transport.json', self.report)
                if board.close_counter_increment:
                    board.state['tcp_errors'] += 1
                    board.state['send_fatal_count'] += 1
                if board.on_close:
                    board.on_close()
        self.receiver = MockReceiver()
        return self.receiver


def run(tmp_path, board, stop=None, display=None, kind='QC', **kwargs):
    stop = stop or threading.Event()
    display = display or (lambda name, seconds: dict(host_render_ack_ns=42, physical_screen_onset_measured=False))
    with patch.multiple(bridge, request=board.request, apply_command=board.command,
                        apply_profile=board.profile, Receiver=board.receiver_factory):
        return bridge.run_capture(kind, '127.0.0.1', 'P001', 'mock only', tmp_path,
                                  stop, lambda _: None, display, **kwargs)


def assert_archived(out):
    folder = Path(out['folder'])
    assert (folder / 'protocol.json').is_file()
    assert (folder / 'outcome.json').is_file()
    assert Path(out['zip']).is_file()
    with zipfile.ZipFile(out['zip']) as archive:
        assert any(n.endswith('/protocol.json') for n in archive.namelist())
    saved = json.loads((folder / 'protocol.json').read_text(encoding='utf-8'))
    assert saved['complete'] == out['protocol']['complete']


def test_qc_complete_off_only_and_real_device_anchor(tmp_path):
    board = MockBoard(lag_us=3_000_000)
    delivered = []
    out = run(tmp_path, board, metrics=delivered.append)
    assert out['protocol']['complete']
    assert out['result']['mi_ready'] and out['result']['alpha_ready']
    assert board.commands == ['off', 'off'] and board.profiles == [2]
    assert out['protocol']['off_confirmed']
    for cue in out['protocol']['cues']:
        assert cue['analysis_start_us'] >= cue['device_after_us']
        assert cue['analysis_end_us'] - cue['analysis_start_us'] == cue['seconds'] * 1_000_000
        # With a lagging receiver, the post-display HTTP timestamp must win.
        assert cue['analysis_start_us'] == cue['device_after_us']
    assert out['result']['end_us'] - out['result']['begin_us'] == 30_000_000
    assert delivered[-1] is out['result']
    assert set(delivered[-1]['channels'][0]) >= {
        'electrode', 'usable', 'clean_windows', 'total_windows', 'dc_median_mv',
        'peak_fraction', 'rms_uv', 'step_uv', 'issues'}
    assert_archived(out)


def test_stop_in_qc_saves_partial_and_does_not_pass(tmp_path):
    board = MockBoard(); stop = threading.Event()
    def display(name, seconds):
        if seconds == 30:
            stop.set()
        return {}
    out = run(tmp_path, board, stop, display)
    assert not out['protocol']['complete']
    assert 'InterruptedError' in out['protocol']['error']
    assert not out['result'] or not out['result']['mi_ready']
    assert board.commands == ['off', 'off'] and board.receiver.closed
    assert (Path(out['folder']) / 'capture/raw_eg23.bin').stat().st_size > 0
    assert_archived(out)


def test_display_error_saves_raw_and_confirms_off(tmp_path):
    board = MockBoard()
    def display(name, seconds):
        raise RuntimeError('mock display failed')
    out = run(tmp_path, board, display=display)
    assert not out['protocol']['complete']
    assert 'mock display failed' in out['protocol']['error']
    assert out['protocol']['off_confirmed']
    assert board.receiver.closed and board.commands == ['off', 'off']
    assert_archived(out)


def test_stop_before_any_command_still_archives(tmp_path):
    board = MockBoard(); stop = threading.Event(); stop.set()
    out = run(tmp_path, board, stop)
    assert not out['protocol']['complete']
    assert board.commands == [] and board.profiles == [] and board.receiver is None
    assert_archived(out)


def test_boot_change_aborts_and_not_qc_ready(tmp_path):
    board = MockBoard()
    def display(name, seconds):
        board.state['boot_id'] += 1
        return {}
    out = run(tmp_path, board, display=display)
    assert not out['protocol']['complete']
    assert '重启' in out['protocol']['error']
    assert not out['result'] or not out['result']['mi_ready']
    assert board.receiver.closed
    assert_archived(out)


def test_close_induced_network_counters_do_not_invalidate_complete_qc(tmp_path):
    board = MockBoard(); board.close_counter_increment = True
    out = run(tmp_path, board)
    assert out['protocol']['complete'] and out['result']['mi_ready']
    assert out['protocol']['device_final']['tcp_errors'] == 0
    assert board.state['tcp_errors'] == 1
    assert board.events[-1][0] == 'close'


def test_final_transport_failure_revokes_ready_but_keeps_summary(tmp_path):
    board = MockBoard()
    board.on_close = lambda: board.receiver.report.update(error='mock final CRC error')
    out = run(tmp_path, board)
    assert not out['protocol']['complete']
    assert not out['result']['mi_ready'] and not out['result']['alpha_ready']
    assert 'mock final CRC error' in out['protocol']['error']
    assert_archived(out)


def test_plan_is_reproducible_balanced_with_bounded_runs():
    assert bridge.make_plan(42) == bridge.make_plan(42)
    for seed in (0, 1, 42, 1234):
        plan = bridge.make_plan(seed)
        assert len(plan) == 44
        assert [t['label'] for t in plan[:4]] == ['LEFT', 'RIGHT', 'RIGHT', 'LEFT']
        assert all(t['practice'] for t in plan[:4])
        for block in (1, 2):
            rows = [t for t in plan if t['block'] == block]
            labels = [t['label'] for t in rows]
            assert labels.count('LEFT') == labels.count('RIGHT') == 10
            assert not any(len(set(labels[i:i+4])) == 1 for i in range(17))
            assert not any(t['practice'] for t in rows)


def test_mi_phase_order_persists_baseline_imagery_and_off(tmp_path):
    board = MockBoard()
    short = [dict(index=0, label='LEFT', practice=True, block=0, complete=False),
             dict(index=4, label='RIGHT', practice=False, block=1, complete=False)]
    analyzer = SimpleNamespace(analyze=lambda folder: {'test_stub': True})
    seen = []
    with patch.object(bridge, 'make_plan', return_value=short), patch.dict(sys.modules, {'eeg_mi_pilot_analysis': analyzer}):
        out = run(tmp_path, board, kind='MI', display=lambda name, seconds: seen.append((name, seconds)) or {})
    assert out['protocol']['complete'] and out['protocol']['formal_completed'] == 1
    assert [x[0] for x in seen[1:]] == ['REST', 'LEFT', 'IMAGINE', 'RELAX', 'REST', 'RIGHT', 'IMAGINE', 'RELAX']
    for trial in out['protocol']['trials']:
        assert trial['complete']
        assert trial['baseline_end_us'] - trial['baseline_start_us'] == 4_000_000
        assert trial['imagery_end_us'] - trial['imagery_start_us'] == 4_000_000
        assert trial['imagery_start_us'] > trial['baseline_end_us']
    assert board.commands == ['off', 'off'] and board.profiles == [2]
    assert_archived(out)


def gui_start_logic(identity=('P001', '127.0.0.1', 'same contact')):
    """Execute the actual nested GUI gate without creating a desktop window.

    This exercises gate logic, not Tk rendering. The thread is recorded but not
    executed; runner behavior is covered independently above.
    """
    source = ast.parse(Path(bridge.__file__).read_text(encoding='utf-8'))
    app = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'create_app')
    start = next(n for n in app.body if isinstance(n, ast.FunctionDef) and n.name == 'start')
    code = ast.fix_missing_locations(ast.Module(body=[start], type_ignores=[]))
    state = dict(busy=False, kind=None, qc={'mi_ready': True, 'alpha_ready': True},
        qc_capture=None, alpha={'old_success': True}, identity=identity, checked_at=999.)
    messages = []; threads = []
    class Thread:
        def __init__(self, target, daemon): self.target = target
        def start(self): threads.append(self)
    env = dict(state=state, identity=lambda: identity, buttons=[], marker_queue=queue.Queue(),
        confirmed=SimpleNamespace(get=lambda: True), heard=SimpleNamespace(get=lambda: True),
        time=SimpleNamespace(monotonic=lambda: 1000.), stop=threading.Event(),
        threading=SimpleNamespace(Thread=Thread), Path=Path,
        messagebox=SimpleNamespace(showinfo=lambda *x: messages.append(x),
                                   askyesno=lambda *x: messages.append(x) or True))
    exec(compile(code, bridge.__file__, 'exec'), env)
    return env['start'], state, messages, threads


@pytest.mark.parametrize('different', [
    ('P002', '127.0.0.1', 'same contact'),
    ('P001', '192.168.4.1', 'same contact'),
    ('P001', '127.0.0.1', 'changed electrode contact'),
])
def test_gui_rejects_qc_from_different_identity(different):
    start, state, messages, threads = gui_start_logic()
    state['identity'] = different
    start('ALPHA')
    assert messages and not threads and not state['busy']


def test_gui_rejects_expired_or_bad_target_qc():
    start, state, messages, threads = gui_start_logic()
    state['checked_at'] = -1000.
    start('ALPHA')
    assert messages and not threads
    start, state, messages, threads = gui_start_logic()
    state['qc']['mi_ready'] = False
    start('MI')
    assert messages and not threads


def test_restarting_alpha_invalidates_previous_alpha_gate():
    start, state, messages, threads = gui_start_logic()
    start('ALPHA')
    assert threads and state['busy']
    assert state['alpha'] is None
