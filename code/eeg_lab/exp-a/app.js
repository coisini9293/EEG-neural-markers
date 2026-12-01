import { SerialManager } from '../shared/serial.js';
import { SignalAnalyzer, SNRGate } from '../shared/signal.js';
import { saveRun, makeRunId } from '../shared/storage.js';
import { CalmPad } from '../shared/audio.js';
import { mountSTAIForm } from '../shared/stai.js';
import {
  $, formatTime, formatSNR, formatBA, Logger, drawSparkline,
  PhaseTimer, latinHint, suggestOrder, isTestMode,
} from '../shared/ui.js';

const MUSIC_CODE = 'T1R3B1D2';
const TEST = isTestMode();

const state = {
  phase: 'idle',
  running: false,
  subject_id: '',
  order: 'MS',
  snrLogs: [],
  stai: {},
  segments: {},
  phases: [],
  startedAt: null,
  aborted: false,
  runId: null,
};

const log = new Logger($('#logBox'));
const analyzer = new SignalAnalyzer({ fs: 250, windowSec: 4 });
const gate = new SNRGate({ thresholdDb: 8, holdSec: 3 });
const pad = new CalmPad();
const timer = new PhaseTimer({
  onTick: (left, dur) => {
    $('#timerReadout').textContent = formatTime(left);
    const pct = dur > 0 ? ((dur - left) / dur) * 100 : 0;
    $('#progressFill').style.width = `${pct}%`;
  },
  onDone: () => {},
});

let staiMount = null;
let snrTick = null;
let waitResolve = null;

const serial = new SerialManager({
  onSample: ({ channels }) => {
    analyzer.pushChannels(channels);
  },
  onStatus: ({ connected, mocking, info }) => {
    const dot = $('#connDot');
    const text = $('#connText');
    const pill = $('#statusConn');
    if (connected) {
      dot.className = 'dot on';
      text.textContent = '串口';
      pill.className = 'pill ok';
    } else if (mocking) {
      dot.className = 'dot on pulse';
      text.textContent = '模拟';
      pill.className = 'pill accent';
    } else {
      dot.className = 'dot off';
      text.textContent = '未连接';
      pill.className = 'pill';
    }
    $('#portInfo').textContent = `端口：${info || '—'}`;
    $('#btnDisconnect').disabled = !connected;
    $('#btnStopMock').disabled = !mocking;
    updateStartEnabled();
  },
  onLog: (msg, kind) => log.log(msg, kind),
});

function durations() {
  if (TEST) {
    return { baseline: 2, segment: 2, rest: 2, snrHold: 1 };
  }
  return {
    baseline: Number($('#baselineSec').value) || 30,
    segment: Number($('#segmentSec').value) || 60,
    rest: Number($('#restSec').value) || 150,
    snrHold: Number($('#snrHold').value) || 3,
  };
}

function setPhase(name, instr) {
  state.phase = name;
  $('#phaseName').textContent = name;
  $('#phaseInstr').textContent = instr;
  $('#statusPhase').textContent = name;
  state.phases.push({ name, at: new Date().toISOString() });
  log.log(`阶段 → ${name}`);
}

function showTimer(show) {
  $('#timerPanel').classList.toggle('hidden', !show);
}

function showForm(show) {
  $('#formHost').classList.toggle('hidden', !show);
}

function showSummary(show) {
  $('#summaryHost').classList.toggle('hidden', !show);
}

function setConditionBadge(kind, code) {
  const badge = $('#conditionBadge');
  if (!kind) {
    badge.classList.add('hidden');
    return;
  }
  badge.classList.remove('hidden');
  if (kind === 'silent') {
    badge.className = 'condition-badge silent';
    badge.textContent = '静默 · S';
  } else {
    badge.className = 'condition-badge music';
    badge.textContent = `音乐 · ${code}`;
  }
}

function updateStartEnabled() {
  const streaming = serial.isStreaming();
  const ok = streaming && gate.passed && !state.running && !!($('#subjectId').value || '').trim();
  $('#btnStart').disabled = !ok;
  if (!streaming) {
    $('#startHint').textContent = '需连接串口或开启模拟数据。';
  } else if (!gate.passed) {
    $('#startHint').textContent = `等待 SNR ≥ ${gate.thresholdDb} dB 连续 ${gate.holdSec} s（当前连续 ${gate.passStreak} s）。`;
  } else if (!($('#subjectId').value || '').trim()) {
    $('#startHint').textContent = '请填写被试编号。';
  } else {
    $('#startHint').textContent = '门控已通过，可以开始。';
  }
}

function refreshMetrics() {
  analyzer.refreshSNR();
  const snr = analyzer.lastSnr;
  $('#metricSnr').textContent = formatSNR(snr);
  $('#statusSnr').textContent = `${formatSNR(snr)} dB`;
  $('#metricBA').textContent = formatBA(analyzer.lastBetaAlpha);
  drawSparkline($('#snrSpark'), analyzer.snrHistory, { threshold: gate.thresholdDb });

  gate.setParams({
    thresholdDb: (() => { const v = Number($('#snrThreshold').value); return Number.isFinite(v) ? v : 8; })(),
    holdSec: TEST ? 1 : Number($('#snrHold').value) || 3,
  });
  if (serial.isStreaming() && !state.running) {
    gate.update(snr);
  }
  const pill = $('#snrGatePill');
  if (gate.passed) {
    pill.textContent = '门控通过';
    pill.className = 'pill ok';
  } else if (Number.isFinite(snr) && snr >= gate.thresholdDb) {
    pill.textContent = `${gate.passStreak}/${gate.holdSec}s`;
    pill.className = 'pill warn';
  } else {
    pill.textContent = '未达标';
    pill.className = 'pill bad';
  }
  if (serial.isStreaming()) {
    state.snrLogs.push({ t: Date.now(), snr, ba: analyzer.lastBetaAlpha, phase: state.phase });
    if (state.snrLogs.length > 5000) state.snrLogs.shift();
  }
  updateStartEnabled();
}

function waitTimer(sec, { sub = '', badge = null } = {}) {
  return new Promise((resolve) => {
    waitResolve = resolve;
    $('#timerSub').textContent = sub;
    if (badge) setConditionBadge(badge.kind, badge.code);
    else setConditionBadge(null);
    showTimer(true);
    timer.onDone = () => {
      waitResolve = null;
      resolve('done');
    };
    timer.start(sec);
  });
}

function waitSTAI(title, key) {
  return new Promise((resolve) => {
    waitResolve = null;
    timer.stop();
    pad.stop();
    setConditionBadge(null);
    showTimer(false);
    showForm(true);
    setPhase(title, '请完成量表后继续。计时已暂停。');
    $('#formHost').innerHTML = '';
    staiMount = mountSTAIForm($('#formHost'), { title });
    const bar = document.createElement('div');
    bar.className = 'row';
    bar.style.marginTop = '12px';
    bar.style.justifyContent = 'flex-end';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn primary';
    btn.textContent = '提交并继续';
    btn.addEventListener('click', () => {
      if (!staiMount.isComplete()) {
        log.log('请完成全部量表题目', 'err');
        return;
      }
      const scored = staiMount.getScore();
      state.stai[key] = {
        total: scored.total,
        detail: scored.detail,
        at: new Date().toISOString(),
      };
      staiMount.destroy();
      staiMount = null;
      showForm(false);
      resolve(scored);
    });
    // In test mode auto-fill
    if (TEST) {
      for (let i = 1; i <= 6; i++) {
        const input = $(`input[name="stai_${i}"][value="3"]`, $('#formHost'));
        if (input) {
          input.checked = true;
          input.dispatchEvent(new Event('change', { bubbles: true }));
        }
      }
      setTimeout(() => btn.click(), 80);
    }
    bar.appendChild(btn);
    $('#formHost').appendChild(bar);
  });
}

async function runCondition(cond, key) {
  const dur = durations().segment;
  const isMusic = cond === 'M';
  setPhase(
    isMusic ? `条件 M（${MUSIC_CODE}）` : '条件 S（静默）',
    isMusic ? '保持安静，聆听平静音色。' : '保持安静，静默对照，屏幕显示「静默」。'
  );
  const onset = Date.now();
  if (isMusic) {
    pad.setVolume(Number($('#volume').value) / 100);
    await pad.play(MUSIC_CODE);
  } else {
    pad.stop();
  }
  await waitTimer(dur, {
    sub: isMusic ? `音乐条件 · ${MUSIC_CODE}` : '静默条件',
    badge: isMusic ? { kind: 'music', code: MUSIC_CODE } : { kind: 'silent' },
  });
  pad.stop();
  const offset = Date.now();
  // β/α average 10–40s after onset (or full window in test)
  const winStart = TEST ? onset : onset + 10000;
  const winEnd = TEST ? offset : onset + 40000;
  const ba = analyzer.meanBAInWindow(winStart, Math.min(winEnd, offset));
  state.segments[key] = {
    condition: cond,
    code: isMusic ? MUSIC_CODE : 'SILENT',
    onset: new Date(onset).toISOString(),
    offset: new Date(offset).toISOString(),
    beta_alpha_mean: ba,
    window: TEST ? 'full' : '10-40s',
  };
  log.log(`${key}: β/α = ${formatBA(ba)}`, 'ok');
}

function buildPayload() {
  return {
    id: state.runId,
    experiment: 'A',
    subject_id: state.subject_id,
    order: state.order,
    arm: null,
    started_at: state.startedAt,
    saved_at: new Date().toISOString(),
    aborted: state.aborted,
    params: {
      baseline_sec: durations().baseline,
      segment_sec: durations().segment,
      rest_sec: durations().rest,
      snr_threshold_db: gate.thresholdDb,
      snr_hold_sec: gate.holdSec,
      music_code: MUSIC_CODE,
      test_mode: TEST,
    },
    phases: state.phases,
    snr_logs: state.snrLogs.slice(-500),
    metrics: {
      segments: state.segments,
    },
    stai: state.stai,
    audio_conditions: {
      M: MUSIC_CODE,
      S: 'SILENT',
    },
    delta: null,
  };
}

function renderSummary(payload) {
  showTimer(false);
  showForm(false);
  showSummary(true);
  const segs = payload.metrics.segments;
  $('#summaryHost').innerHTML = `
    <div class="form-panel">
      <h3>实验完成</h3>
      <p class="form-desc">结果已写入 IndexedDB，并触发 JSON 下载。</p>
      <dl class="summary-grid">
        <div><dt>被试</dt><dd>${payload.subject_id}</dd></div>
        <div><dt>顺序</dt><dd>${payload.order}</dd></div>
        <div><dt>前测 STAI</dt><dd>${payload.stai.pre?.total ?? '—'}</dd></div>
        <div><dt>段1后 STAI</dt><dd>${payload.stai.post1?.total ?? '—'}</dd></div>
        <div><dt>段2后 STAI</dt><dd>${payload.stai.post2?.total ?? '—'}</dd></div>
        <div><dt>段1 β/α</dt><dd>${formatBA(segs.seg1?.beta_alpha_mean)}</dd></div>
        <div><dt>段2 β/α</dt><dd>${formatBA(segs.seg2?.beta_alpha_mean)}</dd></div>
        <div><dt>Run ID</dt><dd style="font-size:12px">${payload.id}</dd></div>
      </dl>
      <div class="row" style="margin-top:12px">
        <button type="button" class="btn" id="btnRedownload">重新下载 JSON</button>
        <button type="button" class="btn ghost" id="btnReset">复位</button>
      </div>
    </div>
  `;
  $('#btnRedownload').onclick = () => {
    import('../shared/storage.js').then(({ downloadJSON }) => downloadJSON(payload));
  };
  $('#btnReset').onclick = () => location.reload();
}

async function runProtocol() {
  state.running = true;
  state.aborted = false;
  state.snrLogs = [];
  state.stai = {};
  state.segments = {};
  state.phases = [];
  state.runId = makeRunId('expA');
  state.startedAt = new Date().toISOString();
  state.subject_id = ($('#subjectId').value || '').trim();
  state.order = $('#orderSelect').value;
  $('#btnStart').disabled = true;
  $('#btnAbort').disabled = false;
  $('#subjectId').disabled = true;
  $('#orderSelect').disabled = true;
  showSummary(false);

  try {
    await waitSTAI('前测 · 状态焦虑简表', 'pre');
    if (state.aborted) throw new Error('aborted');

    setPhase('基线', '睁眼安静静息，尽量减少动作与眨眼。');
    await waitTimer(durations().baseline, { sub: '基线 · 睁眼安静' });
    if (state.aborted) throw new Error('aborted');
    const baselineBA = analyzer.meanBAInWindow(Date.now() - durations().baseline * 1000, Date.now());
    state.segments.baseline = { beta_alpha_mean: baselineBA };

    const first = state.order[0];
    const second = state.order[1];

    await runCondition(first, 'seg1');
    if (state.aborted) throw new Error('aborted');
    await waitSTAI('段1后 · 状态焦虑简表', 'post1');
    if (state.aborted) throw new Error('aborted');

    setPhase('休息', '中间休息，可轻微活动，保持电极接触。');
    await waitTimer(durations().rest, { sub: '休息' });
    if (state.aborted) throw new Error('aborted');

    await runCondition(second, 'seg2');
    if (state.aborted) throw new Error('aborted');
    await waitSTAI('段2后 · 状态焦虑简表', 'post2');
    if (state.aborted) throw new Error('aborted');

    setPhase('汇总', '正在保存数据…');
    const payload = buildPayload();
    await saveRun(payload, { download: true });
    log.log(`已保存 ${payload.id}`, 'ok');
    renderSummary(payload);

    if (TEST) runSelfTest(payload);
  } catch (e) {
    if (e.message === 'aborted') {
      setPhase('已中止', '实验被操作者中止。可保存部分数据或复位。');
      log.log('实验中止', 'err');
      state.aborted = true;
      const payload = buildPayload();
      try {
        await saveRun(payload, { download: true });
        log.log(`部分数据已保存 ${payload.id}`, 'ok');
      } catch (err) {
        log.log(`保存失败: ${err.message}`, 'err');
      }
      showTimer(false);
    } else {
      log.log(`错误: ${e.message}`, 'err');
      console.error(e);
      setPhase('错误', e.message);
    }
  } finally {
    pad.stop();
    timer.stop();
    state.running = false;
    $('#btnAbort').disabled = true;
    $('#subjectId').disabled = false;
    $('#orderSelect').disabled = false;
    updateStartEnabled();
  }
}

function runSelfTest(payload) {
  const req = [
    'id', 'experiment', 'subject_id', 'order', 'started_at', 'saved_at',
    'params', 'phases', 'snr_logs', 'metrics', 'stai', 'audio_conditions',
  ];
  const missing = req.filter((k) => payload[k] == null);
  const staiOk = payload.stai?.pre?.total != null && payload.stai?.post1?.total != null && payload.stai?.post2?.total != null;
  const segsOk = payload.metrics?.segments?.seg1 && payload.metrics?.segments?.seg2;
  const ok = missing.length === 0 && staiOk && segsOk && payload.experiment === 'A';
  const msg = ok
    ? 'SELFTEST PASS: payload fields OK'
    : `SELFTEST FAIL: missing=${missing.join(',')} stai=${staiOk} segs=${segsOk}`;
  log.log(msg, ok ? 'ok' : 'err');
  console.log(msg, payload);
  window.__EEG_SELFTEST__ = { ok, payload, msg };
  $('#testBanner').textContent = msg;
  $('#testBanner').classList.toggle('hidden', false);
}


// —— Wire UI ——
if (!SerialManager.supported()) {
  $('#serialUnsupported').classList.remove('hidden');
}

if (TEST) {
  $('#testBanner').classList.remove('hidden');
  $('#subjectId').value = 'TEST01';
  $('#baselineSec').value = 2;
  $('#segmentSec').value = 2;
  $('#restSec').value = 2;
  $('#snrHold').value = 1;
  $('#snrThreshold').value = 0;
  gate.setParams({ thresholdDb: 0, holdSec: 1 });
}

$('#subjectId').addEventListener('input', () => {
  const id = $('#subjectId').value.trim();
  $('#statusSubject').textContent = id || '—';
  $('#latinHint').textContent = latinHint(id);
  const sug = suggestOrder(id);
  if (sug && !state.running) $('#orderSelect').value = sug;
  updateStartEnabled();
});

$('#btnConnect').addEventListener('click', async () => {
  try {
    serial.setBaud($('#baud').value);
    await serial.connect();
  } catch (e) {
    log.log(e.message, 'err');
  }
});
$('#btnDisconnect').addEventListener('click', () => serial.disconnect());
$('#btnMock').addEventListener('click', () => {
  gate.reset();
  analyzer.clear();
  serial.startMock({ hz: 250, channels: 4 });
});
$('#btnStopMock').addEventListener('click', () => serial.stopMock());
$('#volume').addEventListener('input', () => {
  $('#volLabel').textContent = `${$('#volume').value}%`;
  pad.setVolume(Number($('#volume').value) / 100);
});
$('#btnStart').addEventListener('click', () => runProtocol());
$('#btnAbort').addEventListener('click', () => {
  state.aborted = true;
  pad.stop();
  timer.stop();
  log.log('操作者请求中止', 'err');
  // Soft abort: stop timers; protocol loops check flag between awaits
  location.hash = '#aborted';
  // If in timer, resolve early by stopping and manually advancing isn't trivial —
  // force stop remaining by reload of stage message
  setPhase('中止中', '正在结束当前阶段…');
  // Harder abort: stop mock/audio and mark; next await completion will see flag
  // For immediate: if timer running, trigger onDone after stop with abort
  const wasRunning = timer.running;
  timer.stop();
  if (wasRunning && waitResolve) {
    const r = waitResolve;
    waitResolve = null;
    // don't resolve as done — set aborted and resolve
    r('aborted');
  }
  // Forms: leave user to submit or we auto-bail on next check
  if (staiMount && TEST) {
    /* ignore */
  }
});

snrTick = setInterval(refreshMetrics, 1000);
refreshMetrics();
updateStartEnabled();
log.log('实验 A 控制台就绪');

// Auto-run test mode
if (TEST) {
  serial.startMock({ hz: 250, channels: 4 });
  setTimeout(() => {
    gate.passed = true;
    gate.passStreak = 99;
    updateStartEnabled();
    $('#btnStart').click();
  }, 1200);
}

window.addEventListener('beforeunload', () => {
  pad.stop();
  serial.stopMock();
});
