import { SerialManager } from '../shared/serial.js';
import { SignalAnalyzer, SNRGate } from '../shared/signal.js';
import { saveRun, makeRunId, downloadJSON } from '../shared/storage.js';
import { CalmPad, ALL_TRACK_CODES, BRIGHT_FAST_CODES } from '../shared/audio.js';
import { mountSTAIForm } from '../shared/stai.js';
import {
  $, formatTime, formatSNR, formatBA, Logger, drawSparkline,
  PhaseTimer, isTestMode,
} from '../shared/ui.js';

const PROBE_CODE = 'T1R3B1D2';
const TEST = isTestMode();

const state = {
  phase: 'idle',
  running: false,
  subject_id: '',
  arm: 'I',
  snrLogs: [],
  stai: {},
  segments: {},
  phases: [],
  delta: {},
  selection: null,
  startedAt: null,
  aborted: false,
  runId: null,
};

const log = new Logger($('#logBox'));
const analyzer = new SignalAnalyzer({ fs: 250, windowSec: 4 });
const gate = new SNRGate({ thresholdDb: 8, holdSec: 3 });
const pad = new CalmPad();
let waitResolve = null;
let staiMount = null;

const timer = new PhaseTimer({
  onTick: (left, dur) => {
    $('#timerReadout').textContent = formatTime(left);
    const pct = dur > 0 ? ((dur - left) / dur) * 100 : 0;
    $('#progressFill').style.width = `${pct}%`;
  },
});

const serial = new SerialManager({
  onSample: ({ channels }) => analyzer.pushChannels(channels),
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
  if (TEST) return { baseline: 2, segment: 2, rest: 2, snrHold: 1 };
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

function setConditionBadge(code) {
  const badge = $('#conditionBadge');
  if (!code) {
    badge.classList.add('hidden');
    return;
  }
  badge.classList.remove('hidden');
  badge.className = 'condition-badge music';
  badge.textContent = code;
}

function updateStartEnabled() {
  const streaming = serial.isStreaming();
  const ok = streaming && gate.passed && !state.running && !!($('#subjectId').value || '').trim();
  $('#btnStart').disabled = !ok;
  if (!streaming) $('#startHint').textContent = '需连接串口或开启模拟数据。';
  else if (!gate.passed) {
    $('#startHint').textContent = `等待 SNR ≥ ${gate.thresholdDb} dB 连续 ${gate.holdSec} s（当前 ${gate.passStreak} s）。`;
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
  if (serial.isStreaming() && !state.running) gate.update(snr);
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

function waitTimer(sec, { sub = '', code = null } = {}) {
  return new Promise((resolve) => {
    waitResolve = resolve;
    $('#timerSub').textContent = sub;
    setConditionBadge(code);
    $('#timerPanel').classList.remove('hidden');
    timer.onDone = () => {
      waitResolve = null;
      resolve('done');
    };
    timer.start(sec);
  });
}

function waitSTAI(title, key) {
  return new Promise((resolve) => {
    timer.stop();
    pad.stop();
    setConditionBadge(null);
    $('#timerPanel').classList.add('hidden');
    $('#decisionHost').classList.add('hidden');
    $('#formHost').classList.remove('hidden');
    setPhase(title, '请完成量表后继续。');
    $('#formHost').innerHTML = '';
    staiMount = mountSTAIForm($('#formHost'), { title });
    const bar = document.createElement('div');
    bar.className = 'row';
    bar.style.cssText = 'margin-top:12px;justify-content:flex-end';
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
      state.stai[key] = { total: scored.total, detail: scored.detail, at: new Date().toISOString() };
      staiMount.destroy();
      staiMount = null;
      $('#formHost').classList.add('hidden');
      resolve(scored);
    });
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

/**
 * Arm I selection:
 * - if Δ0 < 0 → T1R3B1D2 (or T1R3B1D1 if force-change)
 * - if Δ0 ≥ 0 → T1R3B1D1 then fallbacks T1R3B1D2 / T2R2B2D2
 * Never pick bright/fast list.
 */
function selectTrackI(delta0, forceChange) {
  const rows = [];
  let chosen;
  let reason;

  if (delta0 < 0) {
    chosen = forceChange ? 'T1R3B1D1' : 'T1R3B1D2';
    reason = forceChange
      ? 'Δ0 < 0 且勾选强制换曲 → T1R3B1D1'
      : 'Δ0 < 0 → 保持探针曲 T1R3B1D2';
    rows.push(
      { rule: 'I / 有效', cond: 'Δ0 < 0', pick: chosen, active: true },
      { rule: 'I / 无效路径', cond: 'Δ0 ≥ 0', pick: 'T1R3B1D1 → fallbacks', active: false },
    );
  } else {
    const primary = 'T1R3B1D1';
    const fallbacks = ['T1R3B1D2', 'T2R2B2D2'];
    chosen = primary;
    // avoid bright/fast (none of these are in BRIGHT_FAST, but enforce)
    if (BRIGHT_FAST_CODES.has(chosen)) chosen = fallbacks.find((c) => !BRIGHT_FAST_CODES.has(c)) || 'T1R3B1D2';
    reason = `Δ0 ≥ 0 → 首选 ${primary}；备选 ${fallbacks.join(' / ')}；已选 ${chosen}`;
    rows.push(
      { rule: 'I / 无效', cond: 'Δ0 ≥ 0', pick: chosen, active: true },
      { rule: 'I / 有效路径', cond: 'Δ0 < 0', pick: 'T1R3B1D2 (或强制 D1)', active: false },
      { rule: '禁止', cond: '明亮/快速曲', pick: [...BRIGHT_FAST_CODES].join(', '), active: false },
    );
  }

  if (BRIGHT_FAST_CODES.has(chosen)) {
    chosen = 'T1R3B1D2';
    reason += '；纠正：避开明亮/快速列表';
  }

  return { chosen, reason, rows, arm: 'I', delta0, forceChange: !!forceChange };
}

function selectTrackR() {
  const pool = ALL_TRACK_CODES.slice();
  const chosen = pool[Math.floor(Math.random() * pool.length)];
  const rows = pool.map((c) => ({
    rule: 'R 随机池',
    cond: '等概率',
    pick: c,
    active: c === chosen,
  }));
  return { chosen, reason: `R 臂随机选中 ${chosen}`, rows, arm: 'R' };
}

function selectTrackF() {
  const chosen = 'T1R3B1D2';
  const rows = [
    { rule: 'F 固定', cond: '始终', pick: chosen, active: true },
  ];
  return { chosen, reason: 'F 臂固定探针曲 T1R3B1D2', rows, arm: 'F' };
}

function showDecision(sel) {
  $('#decisionHost').classList.remove('hidden');
  $('#decisionDesc').textContent = sel.reason;
  $('#decisionResult').textContent = `第二曲 → ${sel.chosen}`;
  const tbody = $('#decisionTable tbody');
  tbody.innerHTML = '';
  for (const r of sel.rows) {
    const tr = document.createElement('tr');
    if (r.active) tr.className = 'active';
    tr.innerHTML = `<td>${r.rule}</td><td>${r.cond}</td><td><code>${r.pick}</code></td>`;
    tbody.appendChild(tr);
  }
}

async function playSegment(code, key) {
  const dur = durations().segment;
  setPhase(`曲目 ${key} · ${code}`, '保持安静聆听。');
  const onset = Date.now();
  pad.setVolume(Number($('#volume').value) / 100);
  await pad.play(code);
  await waitTimer(dur, { sub: code, code });
  pad.stop();
  const offset = Date.now();
  const winStart = TEST ? onset : onset + 10000;
  const winEnd = TEST ? offset : onset + 40000;
  const ba = analyzer.meanBAInWindow(winStart, Math.min(winEnd, offset));
  state.segments[key] = {
    code,
    onset: new Date(onset).toISOString(),
    offset: new Date(offset).toISOString(),
    beta_alpha_mean: ba,
    window: TEST ? 'full' : '10-40s',
  };
  log.log(`${key} ${code}: β/α = ${formatBA(ba)}`, 'ok');
  return ba;
}

function buildPayload() {
  return {
    id: state.runId,
    experiment: 'B',
    subject_id: state.subject_id,
    order: null,
    arm: state.arm,
    started_at: state.startedAt,
    saved_at: new Date().toISOString(),
    aborted: state.aborted,
    params: {
      baseline_sec: durations().baseline,
      segment_sec: durations().segment,
      rest_sec: durations().rest,
      snr_threshold_db: gate.thresholdDb,
      snr_hold_sec: gate.holdSec,
      probe_code: PROBE_CODE,
      force_change: !!$('#forceChange').checked,
      test_mode: TEST,
    },
    phases: state.phases,
    snr_logs: state.snrLogs.slice(-500),
    metrics: { segments: state.segments },
    stai: state.stai,
    audio_conditions: {
      probe: PROBE_CODE,
      second: state.selection?.chosen || null,
      selection: state.selection,
    },
    delta: state.delta,
  };
}

function renderSummary(payload) {
  $('#timerPanel').classList.add('hidden');
  $('#formHost').classList.add('hidden');
  $('#summaryHost').classList.remove('hidden');
  $('#summaryHost').innerHTML = `
    <div class="form-panel">
      <h3>实验完成</h3>
      <p class="form-desc">结果已写入 IndexedDB，并触发 JSON 下载。</p>
      <dl class="summary-grid">
        <div><dt>被试</dt><dd>${payload.subject_id}</dd></div>
        <div><dt>臂</dt><dd>${payload.arm}</dd></div>
        <div><dt>探针曲</dt><dd>${PROBE_CODE}</dd></div>
        <div><dt>第二曲</dt><dd>${payload.audio_conditions.second || '—'}</dd></div>
        <div><dt>Δ0</dt><dd>${formatBA(payload.delta?.d0)}</dd></div>
        <div><dt>Δ1</dt><dd>${formatBA(payload.delta?.d1)}</dd></div>
        <div><dt>前测 STAI</dt><dd>${payload.stai.pre?.total ?? '—'}</dd></div>
        <div><dt>后测 STAI</dt><dd>${payload.stai.post?.total ?? '—'}</dd></div>
        <div><dt>Run ID</dt><dd style="font-size:12px">${payload.id}</dd></div>
      </dl>
      <div class="row" style="margin-top:12px">
        <button type="button" class="btn" id="btnRedownload">重新下载 JSON</button>
        <button type="button" class="btn ghost" id="btnReset">复位</button>
      </div>
    </div>
  `;
  $('#btnRedownload').onclick = () => downloadJSON(payload);
  $('#btnReset').onclick = () => location.reload();
}

async function runProtocol() {
  state.running = true;
  state.aborted = false;
  state.snrLogs = [];
  state.stai = {};
  state.segments = {};
  state.phases = [];
  state.delta = {};
  state.selection = null;
  state.runId = makeRunId('expB');
  state.startedAt = new Date().toISOString();
  state.subject_id = ($('#subjectId').value || '').trim();
  state.arm = $('#armSelect').value;
  $('#statusArm').textContent = state.arm;
  $('#btnStart').disabled = true;
  $('#btnAbort').disabled = false;
  $('#subjectId').disabled = true;
  $('#armSelect').disabled = true;
  $('#summaryHost').classList.add('hidden');
  $('#decisionHost').classList.add('hidden');
  $('#metricD0').textContent = '—';
  $('#metricD1').textContent = '—';

  try {
    await waitSTAI('前测 · 状态焦虑简表', 'pre');
    if (state.aborted) throw new Error('aborted');

    setPhase('基线', '睁眼安静静息。');
    const baseStart = Date.now();
    await waitTimer(durations().baseline, { sub: '基线 · 睁眼安静' });
    if (state.aborted) throw new Error('aborted');
    const baseEnd = Date.now();
    const baselineBA = analyzer.meanBAInWindow(baseStart, baseEnd);
    state.segments.baseline = { beta_alpha_mean: baselineBA };
    log.log(`基线 β/α = ${formatBA(baselineBA)}`);

    // Probe
    const probeBA = await playSegment(PROBE_CODE, 'probe');
    if (state.aborted) throw new Error('aborted');
    const d0 = (Number.isFinite(probeBA) ? probeBA : 0) - (Number.isFinite(baselineBA) ? baselineBA : 0);
    state.delta.d0 = d0;
    state.delta.baseline_ba = baselineBA;
    state.delta.probe_ba = probeBA;
    $('#metricD0').textContent = formatBA(d0);
    log.log(`Δ0 = ${formatBA(d0)}`, 'ok');

    // Select second track
    let sel;
    if (state.arm === 'I') sel = selectTrackI(d0, $('#forceChange').checked);
    else if (state.arm === 'R') sel = selectTrackR();
    else sel = selectTrackF();
    state.selection = sel;
    showDecision(sel);
    setPhase('选曲', sel.reason);
    // brief pause to show decision table (1s test / 3s live)
    await waitTimer(TEST ? 1 : 3, { sub: `已选 ${sel.chosen}`, code: sel.chosen });
    if (state.aborted) throw new Error('aborted');

    setPhase('休息', '中间休息。');
    $('#decisionHost').classList.add('hidden');
    await waitTimer(durations().rest, { sub: '休息' });
    if (state.aborted) throw new Error('aborted');

    const secondBA = await playSegment(sel.chosen, 'second');
    if (state.aborted) throw new Error('aborted');
    const d1 = (Number.isFinite(secondBA) ? secondBA : 0) - (Number.isFinite(baselineBA) ? baselineBA : 0);
    state.delta.d1 = d1;
    state.delta.second_ba = secondBA;
    $('#metricD1').textContent = formatBA(d1);
    log.log(`Δ1 = ${formatBA(d1)}`, 'ok');

    await waitSTAI('后测 · 状态焦虑简表', 'post');
    if (state.aborted) throw new Error('aborted');

    setPhase('汇总', '正在保存数据…');
    const payload = buildPayload();
    await saveRun(payload, { download: true });
    log.log(`已保存 ${payload.id}`, 'ok');
    renderSummary(payload);
    if (TEST) runSelfTest(payload);
  } catch (e) {
    if (e.message === 'aborted') {
      setPhase('已中止', '实验被操作者中止。');
      log.log('实验中止', 'err');
      state.aborted = true;
      const payload = buildPayload();
      try {
        await saveRun(payload, { download: true });
        log.log(`部分数据已保存 ${payload.id}`, 'ok');
      } catch (err) {
        log.log(`保存失败: ${err.message}`, 'err');
      }
      $('#timerPanel').classList.add('hidden');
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
    $('#armSelect').disabled = false;
    updateStartEnabled();
  }
}

function runSelfTest(payload) {
  const req = [
    'id', 'experiment', 'subject_id', 'arm', 'started_at', 'saved_at',
    'params', 'phases', 'snr_logs', 'metrics', 'stai', 'audio_conditions', 'delta',
  ];
  const missing = req.filter((k) => payload[k] == null);
  const staiOk = payload.stai?.pre?.total != null && payload.stai?.post?.total != null;
  const deltaOk = payload.delta && 'd0' in payload.delta && 'd1' in payload.delta;
  const selOk = !!payload.audio_conditions?.second;
  const ok = missing.length === 0 && staiOk && deltaOk && selOk && payload.experiment === 'B';
  const msg = ok
    ? 'SELFTEST PASS: payload fields OK'
    : `SELFTEST FAIL: missing=${missing.join(',')} stai=${staiOk} delta=${deltaOk} sel=${selOk}`;
  log.log(msg, ok ? 'ok' : 'err');
  console.log(msg, payload);
  window.__EEG_SELFTEST__ = { ok, payload, msg };
  $('#testBanner').textContent = msg;
  $('#testBanner').classList.remove('hidden');
}

// —— UI ——
if (!SerialManager.supported()) $('#serialUnsupported').classList.remove('hidden');

if (TEST) {
  $('#testBanner').classList.remove('hidden');
  $('#subjectId').value = 'TEST01';
  $('#baselineSec').value = 2;
  $('#segmentSec').value = 2;
  $('#restSec').value = 2;
  $('#snrHold').value = 1;
  $('#snrThreshold').value = 0;
  gate.setParams({ thresholdDb: 0, holdSec: 1 });
  const armQ = new URLSearchParams(location.search).get('arm');
  if (armQ && ['I', 'R', 'F'].includes(armQ.toUpperCase())) {
    $('#armSelect').value = armQ.toUpperCase();
    $('#statusArm').textContent = armQ.toUpperCase();
  }
  if (new URLSearchParams(location.search).get('force') === '1') {
    $('#forceChange').checked = true;
  }
}

$('#subjectId').addEventListener('input', () => {
  $('#statusSubject').textContent = $('#subjectId').value.trim() || '—';
  updateStartEnabled();
});
$('#armSelect').addEventListener('change', () => {
  $('#statusArm').textContent = $('#armSelect').value;
});
$('#btnRandomArm').addEventListener('click', () => {
  const arms = ['I', 'R', 'F'];
  const a = arms[Math.floor(Math.random() * arms.length)];
  $('#armSelect').value = a;
  $('#statusArm').textContent = a;
  log.log(`随机分配臂 → ${a}`);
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
  log.log('操作者请求中止', 'err');
  setPhase('中止中', '正在结束当前阶段…');
  const wasRunning = timer.running;
  timer.stop();
  if (wasRunning && waitResolve) {
    const r = waitResolve;
    waitResolve = null;
    r('aborted');
  }
});

setInterval(refreshMetrics, 1000);
refreshMetrics();
updateStartEnabled();
log.log('实验 B 控制台就绪');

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
