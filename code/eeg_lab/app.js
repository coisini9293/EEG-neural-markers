/**
 * 单一主实验控制器：L9 正交代表曲 × 静默对照（4 轮/人）
 *
 * 完整支持：
 *  - ESP32-S3 52 字节二进制串口采集（921600 bps, 64KB buffer, DTR 拉高）与实时诊断
 *  - 16 通道实时 50 Hz 陷波 + 坏/削顶通道自动剔除 + 在线 SNR / β/α / α_rel
 *  - 开跑前自动 HEAD 校验当前排班 3 首归一化 mp3，缺失阻断
 *  - 4 轮完整状态机（induce → pre_baseline → stai_pre → stimulus → stai_post → washout）
 *  - 完整记录 16 通道原始 EEG 与阶段标签，结束同时导出 JSON + 原始 16 通道 CSV
 *  - ?test=1 全自动端到端自检模式
 */

import { SerialManager } from './shared/serial.js';
import { MultiChannelAnalyzer, SNRGate } from './shared/signal.js';
import { AudioEngine } from './shared/audio.js';
import { mountSTAIForm } from './shared/stai.js';
import { saveRun, downloadJSON, downloadCSV, makeRunId } from './shared/storage.js';
import { $, formatTime, formatSNR, formatBA, Logger, drawSparkline, PhaseTimer, isTestMode } from './shared/ui.js';
import {
  SUBJECT_SCHEDULES,
  DEFAULT_DURATIONS,
  TEST_DURATIONS,
  resolveSlot,
} from './l9_config.js';

const TEST_MODE = isTestMode();
const DUR = TEST_MODE ? TEST_DURATIONS : DEFAULT_DURATIONS;

// —— DOM refs ——
const dom = {
  testBanner: $('#test-banner'),
  serialDot: $('#serial-dot'),
  serialStatus: $('#serial-status'),
  topHz: $('#top-hz'),
  topRound: $('#top-round'),
  topPhase: $('#top-phase'),
  topSnr: $('#top-snr'),

  slotSelect: $('#slot-select'),
  subjectId: $('#subject-id'),
  subjectAge: $('#subject-age'),
  subjectSex: $('#subject-sex'),
  eyeState: $('#eye-state'),
  volumeSlider: $('#volume-slider'),
  volLabel: $('#vol-label'),
  induceMode: $('#induce-mode'),
  preflightBox: $('#preflight-box'),

  baudSelect: $('#baud-select'),
  protoSelect: $('#proto-select'),
  btnSerial: $('#btn-serial'),
  btnMock: $('#btn-mock'),
  btnDisconnect: $('#btn-disconnect'),

  btnStart: $('#btn-start'),
  btnPause: $('#btn-pause'),
  btnSkip: $('#btn-skip'),
  btnAbort: $('#btn-abort'),

  roundStepper: $('#round-stepper'),
  phaseTitle: $('#phase-title'),
  phaseDesc: $('#phase-desc'),
  windowBadge: $('#window-badge'),
  snrAlert: $('#snr-alert'),

  timerPanel: $('#timer-panel'),
  fixationCross: $('#fixation-cross'),
  timerReadout: $('#timer-readout'),
  timerSub: $('#timer-sub'),
  conditionBadge: $('#condition-badge'),
  progressFill: $('#progress-fill'),

  induceCard: $('#induce-card'),
  inducePrompt: $('#induce-prompt'),
  btnInduceNext: $('#btn-induce-next'),

  staiPanel: $('#stai-panel'),
  staiMount: $('#stai-mount'),
  btnStaiSubmit: $('#btn-stai-submit'),

  summaryPanel: $('#summary-panel'),
  summaryMeta: $('#summary-meta'),
  summaryCompare: $('#summary-compare'),
  summaryTbody: $('#summary-tbody'),
  btnDlJson: $('#btn-dl-json'),
  btnDlCsv: $('#btn-dl-csv'),
  btnRestart: $('#btn-restart'),

  scheduleDetailPanel: $('#schedule-detail-panel'),
  scheduleTbody: $('#schedule-tbody'),

  diagHz: $('#diag-hz'),
  diagFrames: $('#diag-frames'),
  diagBytes: $('#diag-bytes'),
  diagBad: $('#diag-bad'),
  chGrid: $('#ch-grid'),
  hexPreview: $('#hex-preview'),

  mSnr: $('#m-snr'),
  snrSpark: $('#snr-spark'),
  mBa: $('#m-ba'),
  mArel: $('#m-arel'),
  mRawCount: $('#m-raw-count'),

  logBox: $('#log-box'),
  btnClearLog: $('#btn-clear-log'),
};

const logger = new Logger(dom.logBox);

// —— Core engines ——
const analyzer = new MultiChannelAnalyzer({ fs: 250, maxChannels: 16, windowSec: 2 });
const snrGate = new SNRGate({ thresholdDb: 4, holdSec: 5 });
const audio = new AudioEngine({
  baseUrl: 'music/',
  strictMp3: !TEST_MODE,
  onLog: (m, k) => logger.log(m, k),
});

// —— App state ——
const state = {
  running: false,
  paused: false,
  runId: null,
  startedAtIso: null,
  scheduleSlot: 'S01',
  schedule: [], // array of 4 resolved track objects
  preflightOk: false,
  preflightMap: {},

  roundIdx: -1, // 0..3
  phase: 'idle', // 'idle' | 'induce' | 'pre_baseline' | 'stai_pre' | 'stimulus' | 'stai_post' | 'washout' | 'done'
  phaseStartPerf: 0,
  rounds: [], // collected round records
  currentRound: null,

  // Raw 16-ch sample recording during active run: each row is CSV line string to keep GC low
  rawCsvRows: [],
  rawSampleCount: 0,

  // Active STAI form controller
  staiCtrl: null,

  // Latest saved payload for re-download
  lastPayload: null,

  // Induction math state
  mathVal: 100,
};

// Initialize 16 channel dots
function initChannelDots() {
  dom.chGrid.innerHTML = '';
  for (let i = 1; i <= 16; i++) {
    const d = document.createElement('div');
    d.className = 'ch-dot';
    d.id = `ch-dot-${i}`;
    d.textContent = String(i);
    dom.chGrid.appendChild(d);
  }
}
initChannelDots();

// —— Serial Manager ——
const serial = new SerialManager({
  baud: Number(dom.baudSelect.value) || 921600,
  protocol: dom.protoSelect.value || 'binary_52_le',
  onLog: (msg, kind) => logger.log(msg, kind),
  onStatus: (mode, label) => {
    dom.serialStatus.textContent = label;
    dom.serialDot.className = 'dot ' + (mode === 'idle' ? 'off' : 'on pulse');
    dom.btnDisconnect.disabled = mode === 'idle';
  },
  onStats: (st) => {
    dom.topHz.textContent = `${st.hzActual.toFixed(1)} Hz`;
    dom.diagHz.textContent = `${st.hzActual.toFixed(1)} Hz`;
    dom.diagFrames.textContent = st.framesOk.toLocaleString();
    dom.diagBytes.textContent = st.bytesRx.toLocaleString();
    dom.diagBad.textContent = st.badSyncBytes.toLocaleString();
    if (st.lastHex) {
      dom.hexPreview.textContent = st.lastHex;
    }
  },
  onSample: (channels, tsMs) => {
    analyzer.push(channels);

    // Record raw 16-ch EEG rows whenever an experiment run is active and not paused
    if (state.running && !state.paused && state.roundIdx >= 0) {
      const condCode = state.currentRound ? state.currentRound.condition_code : 'NONE';
      // Ensure 16 columns in CSV
      const vals = new Array(16);
      for (let i = 0; i < 16; i++) {
        vals[i] = i < channels.length ? Math.round(channels[i]) : '';
      }
      state.rawCsvRows.push(`${tsMs},${state.roundIdx + 1},${state.phase},${condCode},${vals.join(',')}`);
      state.rawSampleCount++;
    }
  },
});

// —— Periodic 2 Hz metrics & recording loop ——
setInterval(() => {
  dom.mRawCount.textContent = state.rawSampleCount.toLocaleString();
  if (serial.mode === 'idle') return;

  const m = analyzer.computeMetrics();
  if (!m.ready) return;

  // Update 16 channel dots
  for (const ch of m.channelHealth) {
    const dot = document.getElementById(`ch-dot-${ch.ch}`);
    if (!dot) continue;
    dot.className = 'ch-dot ' + (ch.isClipped ? 'clip' : ch.isFlat ? 'flat' : 'ok');
  }

  // Update SNR + sparkline
  const gate = snrGate.update(m.snrDb);
  dom.mSnr.textContent = formatSNR(m.snrDb);
  dom.topSnr.textContent = `${formatSNR(m.snrDb)} dB`;
  dom.topSnr.className = 'pill ' + (!Number.isFinite(m.snrDb) ? '' : gate.ok ? 'ok' : 'warn');
  drawSparkline(dom.snrSpark, snrGate.history, { threshold: snrGate.thresholdDb });

  dom.mBa.textContent = formatBA(m.betaAlpha);
  dom.mArel.textContent = Number.isFinite(m.alphaRel) ? `${(m.alphaRel * 100).toFixed(1)}%` : '—';

  // Alert only during active baseline/stimulus
  const checkAlert = state.running && (state.phase === 'pre_baseline' || state.phase === 'stimulus');
  dom.snrAlert.classList.toggle('hidden', !(checkAlert && (gate.triggered || m.activeChannels < 4)));

  // Collect online feature epoch during active baseline / stimulus
  if (state.running && !state.paused && state.currentRound && Number.isFinite(m.betaAlpha)) {
    const elapsed = (performance.now() - state.phaseStartPerf) / 1000;
    const rec = {
      t_sec: Number(elapsed.toFixed(2)),
      beta_alpha: Number(m.betaAlpha.toFixed(4)),
      alpha_rel: Number(m.alphaRel.toFixed(4)),
      snr_db: Number.isFinite(m.snrDb) ? Number(m.snrDb.toFixed(2)) : null,
      active_channels: m.activeChannels,
      clipped_channels: m.clippedChannels,
    };

    if (state.phase === 'pre_baseline') {
      state.currentRound.baseline_epochs.push(rec);
    } else if (state.phase === 'stimulus') {
      state.currentRound.stimulus_epochs.push(rec);
      const inPrimary = elapsed >= DUR.primary_window_start && elapsed <= DUR.primary_window_end;
      dom.windowBadge.classList.toggle('hidden', !inPrimary);
    }
  }
}, 500);

// —— Phase Timer ——
const timer = new PhaseTimer({
  onTick: (left, total) => {
    dom.timerReadout.textContent = formatTime(left);
    const pct = total > 0 ? ((total - left) / total) * 100 : 0;
    dom.progressFill.style.width = `${Math.min(100, Math.max(0, pct)).toFixed(1)}%`;
  },
  onDone: () => {
    advancePhase();
  },
});

// —— Schedule & Preflight ——
function renderStepper() {
  dom.roundStepper.innerHTML = '';
  state.schedule.forEach((tr, idx) => {
    const chip = document.createElement('div');
    let cls = 'round-chip';
    if (state.running && idx === state.roundIdx) cls += ' current';
    else if (idx < state.rounds.length) cls += ' done';
    chip.className = cls;
    chip.innerHTML = `
      <span class="r-idx">第 ${idx + 1} 轮</span>
      <span class="r-code">${tr.id === 'SIL' ? 'SIL (静默)' : `${tr.id} · ${tr.code}`}</span>
      <span class="r-sub">${tr.title}</span>
    `;
    dom.roundStepper.appendChild(chip);
  });
}

function renderScheduleTable() {
  dom.scheduleTbody.innerHTML = '';
  state.schedule.forEach((tr, idx) => {
    const trEl = document.createElement('tr');
    const pf = tr.id === 'SIL' ? { ok: true, label: '静默无需音频' } : state.preflightMap[tr.code];
    const pfBadge =
      tr.id === 'SIL'
        ? '<span class="pill">静默</span>'
        : pf?.ok
          ? '<span class="pill ok">就绪</span>'
          : '<span class="pill bad">缺失</span>';

    trEl.innerHTML = `
      <td>第 ${idx + 1} 轮</td>
      <td><code>${tr.id}</code> / <code>${tr.code}</code></td>
      <td>${tr.title}</td>
      <td>${tr.acoustic ? tr.acoustic.bpm.toFixed(1) : '—'}</td>
      <td>${tr.acoustic ? tr.acoustic.centroid_hz.toFixed(1) : '—'}</td>
      <td>${tr.acoustic ? tr.acoustic.dr_db.toFixed(1) : '—'}</td>
      <td>${pfBadge}</td>
    `;
    dom.scheduleTbody.appendChild(trEl);
  });
}

async function loadSchedule(slotKey, syncSubjectInput = true) {
  state.scheduleSlot = slotKey;
  const slots = SUBJECT_SCHEDULES[slotKey] || SUBJECT_SCHEDULES.S01;
  state.schedule = slots.map(resolveSlot);
  if (syncSubjectInput) {
    dom.subjectId.value = slotKey;
  }
  renderStepper();

  // Preflight check the 3 required mp3 files
  dom.preflightBox.className = 'alert info';
  dom.preflightBox.textContent = '正在校验本排班 3 首归一化音频...';
  const codes = state.schedule.map((t) => t.code);
  const checks = await audio.checkFiles(codes);
  state.preflightMap = {};
  const missing = [];
  for (const c of checks) {
    state.preflightMap[c.code] = c;
    if (!c.ok) missing.push(c.code);
  }

  state.preflightOk = missing.length === 0;
  if (state.preflightOk) {
    dom.preflightBox.className = 'alert ok';
    dom.preflightBox.textContent = `音频预检通过：本排班 3 首归一化 MP3 均已就绪（${checks.map((c) => c.code).join(' / ')}）。`;
  } else {
    dom.preflightBox.className = 'alert bad';
    dom.preflightBox.textContent = `音频缺失阻断：未找到 ${missing.join(', ')}.mp3，请确认 code/eeg_lab/music/ 目录。`;
  }
  renderScheduleTable();
  updateStartButton();
}

function updateStartButton() {
  if (state.running) {
    dom.btnStart.disabled = true;
    return;
  }
  dom.btnStart.disabled = !state.preflightOk && !TEST_MODE;
}

// —— Mild built-in induction task (serial-7 subtraction) ——
function nextMathPrompt() {
  if (state.mathVal < 20) {
    state.mathVal = 85 + Math.floor(Math.random() * 14);
  }
  const cur = state.mathVal;
  dom.inducePrompt.textContent = `${cur} − 7 = ?`;
  state.mathVal = cur - 7;
}

dom.btnInduceNext.addEventListener('click', nextMathPrompt);
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && state.running && state.phase === 'induce' && dom.induceMode.value === 'builtin_math') {
    e.preventDefault();
    nextMathPrompt();
  }
});

// —— Experiment State Machine ——
function lockSetupInputs(locked) {
  dom.slotSelect.disabled = locked;
  dom.subjectId.disabled = locked;
  dom.subjectAge.disabled = locked;
  dom.subjectSex.disabled = locked;
  dom.eyeState.disabled = locked;
  dom.induceMode.disabled = locked;
  dom.btnStart.disabled = locked;
  dom.btnPause.disabled = !locked;
  dom.btnSkip.disabled = !locked;
  dom.btnAbort.disabled = !locked;
}

function startExperiment() {
  if (!state.preflightOk && !TEST_MODE) {
    logger.log('音频文件预检未通过，已阻断开始。', 'err');
    return;
  }
  if (serial.mode === 'idle') {
    if (TEST_MODE) {
      serial.startMock({ hz: 250, channels: 16 });
    } else {
      const ok = window.confirm('尚未连接硬件脑电串口！是否先启动「16 通道模拟数据流」用于演示/试跑？点取消返回连接硬件串口。');
      if (!ok) return;
      serial.startMock({ hz: 250, channels: 16 });
    }
  }

  state.running = true;
  state.paused = false;
  state.runId = makeRunId(`l9-${(dom.subjectId.value || state.scheduleSlot).trim()}`);
  state.startedAtIso = new Date().toISOString();
  state.rounds = [];
  state.rawCsvRows = [];
  state.rawSampleCount = 0;
  state.roundIdx = -1;
  state.lastPayload = null;

  dom.summaryPanel.classList.add('hidden');
  dom.scheduleDetailPanel.classList.add('hidden');
  dom.timerPanel.classList.remove('hidden');
  lockSetupInputs(true);

  logger.log(`开始实验：runId=${state.runId}，被试=${dom.subjectId.value}，排班=${state.scheduleSlot}`, 'ok');
  startNextRound();
}

function startNextRound() {
  state.roundIdx += 1;
  if (state.roundIdx >= state.schedule.length) {
    finishExperiment(false);
    return;
  }

  const track = state.schedule[state.roundIdx];
  state.currentRound = {
    round_index: state.roundIdx + 1,
    slot_id: track.id,
    condition_code: track.code,
    condition_type: track.id === 'SIL' ? 'silence' : 'music',
    track_title: track.title,
    acoustic: track.acoustic,
    started_at: new Date().toISOString(),
    induce_mode: dom.induceMode.value,
    stai_pre: null,
    stai_post: null,
    baseline_epochs: [],
    stimulus_epochs: [],
    summary: null,
  };

  dom.topRound.textContent = `${state.roundIdx + 1} / ${state.schedule.length}`;
  renderStepper();

  if (dom.induceMode.value === 'skip') {
    enterPhase('pre_baseline');
  } else {
    enterPhase('induce');
  }
}

function setStageUI({ title, desc, showTimer, showFixation, showInduce, showStai, badgeText, badgeType }) {
  dom.phaseTitle.textContent = title;
  dom.phaseDesc.textContent = desc;
  dom.timerPanel.classList.toggle('hidden', !showTimer);
  dom.fixationCross.classList.toggle('hidden', !showFixation);
  dom.induceCard.classList.toggle('hidden', !showInduce);
  dom.staiPanel.classList.toggle('hidden', !showStai);
  dom.windowBadge.classList.add('hidden');

  if (badgeText) {
    dom.conditionBadge.textContent = badgeText;
    dom.conditionBadge.className = `condition-badge ${badgeType || ''}`;
    dom.conditionBadge.classList.remove('hidden');
  } else {
    dom.conditionBadge.classList.add('hidden');
  }
}

async function enterPhase(phase) {
  state.phase = phase;
  state.phaseStartPerf = performance.now();
  dom.topPhase.textContent = phase;
  const tr = state.schedule[state.roundIdx];
  const rLabel = `第 ${state.roundIdx + 1}/4 轮`;

  audio.stop();
  serial.setMockStimulus(false);

  if (phase === 'induce') {
    const isMath = dom.induceMode.value === 'builtin_math';
    if (isMath) {
      state.mathVal = 91 + Math.floor(Math.random() * 9);
      nextMathPrompt();
    }
    setStageUI({
      title: `${rLabel} · 轻度唤醒诱发（${DUR.induce} s）`,
      desc: isMath
        ? '请被试在心里连续做减 7 心算并按空格切换下一题，使大脑处于轻度警觉状态。'
        : '请被试完成外部轻度认知任务，倒计时结束后自动进入静息基线。',
      showTimer: true,
      showFixation: false,
      showInduce: isMath,
      showStai: false,
      badgeText: `待测条件已锁定（盲态）`,
      badgeType: 'silent',
    });
    dom.timerSub.textContent = '诱发倒计时';
    logger.log(`${rLabel} 进入 induce (${DUR.induce}s)`);
    timer.start(DUR.induce);
    return;
  }

  if (phase === 'pre_baseline') {
    setStageUI({
      title: `${rLabel} · 诱发后静息基线（${DUR.pre_baseline} s）`,
      desc:
        dom.eyeState.value === 'closed'
          ? '请被试轻闭双眼、放松肩颈与下颌、保持静止不动。'
          : '请被试安静注视屏幕中央十字“+”，放松肩颈与下颌，减少眨眼和吞咽。',
      showTimer: true,
      showFixation: dom.eyeState.value !== 'closed',
      showInduce: false,
      showStai: false,
      badgeText: '基线采集 (Baseline)',
      badgeType: 'silent',
    });
    dom.timerSub.textContent = '正在采集基线 β/α 与 α 相对功率';
    logger.log(`${rLabel} 进入 pre_baseline (${DUR.pre_baseline}s)`);
    timer.start(DUR.pre_baseline);
    return;
  }

  if (phase === 'stai_pre' || phase === 'stai_post') {
    const isPre = phase === 'stai_pre';
    setStageUI({
      title: `${rLabel} · ${isPre ? '刺激前' : '刺激后'}状态焦虑简表（STAI-6）`,
      desc: '请受试者根据此刻的真实感受勾选 6 个条目。',
      showTimer: false,
      showFixation: false,
      showInduce: false,
      showStai: true,
    });
    dom.btnStaiSubmit.disabled = true;
    state.staiCtrl = mountSTAIForm(dom.staiMount, {
      title: `${rLabel} · ${isPre ? '听前' : '听后'} STAI-6`,
      onChange: (scored) => {
        dom.btnStaiSubmit.disabled = !scored.complete;
      },
    });
    logger.log(`${rLabel} 进入 ${phase}`);

    // In ?test=1 selftest mode, auto-fill STAI after 250ms
    if (TEST_MODE) {
      setTimeout(() => autoFillStai(isPre ? 3 : 2), 250);
    }
    return;
  }

  if (phase === 'stimulus') {
    const isSil = tr.id === 'SIL';
    setStageUI({
      title: `${rLabel} · ${isSil ? '静默对照' : '音乐安抚刺激'}（${DUR.stimulus} s）`,
      desc: isSil
        ? '本轮为等长静默对照（无音频），请保持同样坐姿与眼态安静休息。'
        : '正在播放归一化音乐，请保持安静放松、减少头部与下颌动作。',
      showTimer: true,
      showFixation: dom.eyeState.value !== 'closed',
      showInduce: false,
      showStai: false,
      badgeText: isSil ? 'SIL · 静默对照' : `${tr.id} · ${tr.code}（${tr.title}）`,
      badgeType: isSil ? 'silent' : 'music',
    });
    dom.timerSub.textContent = `主分析窗：第 ${DUR.primary_window_start}–${DUR.primary_window_end} 秒`;
    serial.setMockStimulus(!isSil);

    try {
      audio.setVolume(Number(dom.volumeSlider.value) / 100);
      await audio.play(tr.code, { fadeInMs: TEST_MODE ? 0 : 800 });
    } catch (err) {
      logger.log(`音频播放阻断：${err.message}`, 'err');
      alert(`音频无法播放：${err.message}\n实验已暂停，请检查音频文件后重试。`);
      return;
    }

    logger.log(`${rLabel} 进入 stimulus (${tr.id} ${tr.code}, ${DUR.stimulus}s)`, 'ok');
    timer.start(DUR.stimulus);
    return;
  }

  if (phase === 'washout') {
    setStageUI({
      title: `${rLabel} · 轮间洗脱休息（${DUR.washout} s）`,
      desc: '请摘下或放松注意力自由休息，消除上一轮残留效应，倒计时结束后进入下一轮。',
      showTimer: true,
      showFixation: false,
      showInduce: false,
      showStai: false,
      badgeText: 'Washout 洗脱期',
      badgeType: 'silent',
    });
    dom.timerSub.textContent = '洗脱倒计时（可轻度活动颈肩）';
    logger.log(`${rLabel} 进入 washout (${DUR.washout}s)`);
    timer.start(DUR.washout);
  }
}

function autoFillStai(val) {
  if (!state.staiCtrl) return;
  const inputs = state.staiCtrl.el.querySelectorAll(`input[type="radio"][value="${val}"]`);
  inputs.forEach((inp) => {
    inp.checked = true;
    inp.dispatchEvent(new Event('change', { bubbles: true }));
  });
  setTimeout(() => {
    if (!dom.btnStaiSubmit.disabled) dom.btnStaiSubmit.click();
  }, 150);
}

function summarizeRound(round) {
  const meanOf = (arr, key) => {
    const vals = arr.map((x) => x[key]).filter(Number.isFinite);
    if (!vals.length) return null;
    return vals.reduce((a, b) => a + b, 0) / vals.length;
  };

  const baseBA = meanOf(round.baseline_epochs, 'beta_alpha');
  const baseArel = meanOf(round.baseline_epochs, 'alpha_rel');

  const primEpochs = round.stimulus_epochs.filter(
    (e) => e.t_sec >= DUR.primary_window_start && e.t_sec <= DUR.primary_window_end
  );
  const targetEpochs = primEpochs.length ? primEpochs : round.stimulus_epochs;

  const stimBA = meanOf(targetEpochs, 'beta_alpha');
  const stimArel = meanOf(targetEpochs, 'alpha_rel');
  const meanSnr = meanOf([...round.baseline_epochs, ...round.stimulus_epochs], 'snr_db');

  return {
    baseline_beta_alpha: baseBA != null ? Number(baseBA.toFixed(4)) : null,
    stim_primary_beta_alpha: stimBA != null ? Number(stimBA.toFixed(4)) : null,
    delta_beta_alpha: baseBA != null && stimBA != null ? Number((stimBA - baseBA).toFixed(4)) : null,
    baseline_alpha_rel: baseArel != null ? Number(baseArel.toFixed(4)) : null,
    stim_primary_alpha_rel: stimArel != null ? Number(stimArel.toFixed(4)) : null,
    delta_alpha_rel: baseArel != null && stimArel != null ? Number((stimArel - baseArel).toFixed(4)) : null,
    delta_stai:
      round.stai_pre?.total != null && round.stai_post?.total != null
        ? round.stai_post.total - round.stai_pre.total
        : null,
    mean_snr_db: meanSnr != null ? Number(meanSnr.toFixed(2)) : null,
    n_baseline_epochs: round.baseline_epochs.length,
    n_stimulus_epochs: round.stimulus_epochs.length,
  };
}

function advancePhase() {
  if (!state.running) return;
  const p = state.phase;

  if (p === 'induce') {
    enterPhase('pre_baseline');
  } else if (p === 'pre_baseline') {
    enterPhase('stai_pre');
  } else if (p === 'stai_pre') {
    enterPhase('stimulus');
  } else if (p === 'stimulus') {
    audio.stop({ fadeOutMs: TEST_MODE ? 0 : 400 });
    serial.setMockStimulus(false);
    enterPhase('stai_post');
  } else if (p === 'stai_post') {
    // Finalize current round record
    state.currentRound.finished_at = new Date().toISOString();
    state.currentRound.summary = summarizeRound(state.currentRound);
    state.rounds.push(state.currentRound);
    renderStepper();

    // Rounds 1-3 have washout; round 4 goes straight to finish
    if (state.roundIdx < state.schedule.length - 1) {
      enterPhase('washout');
    } else {
      finishExperiment(false);
    }
  } else if (p === 'washout') {
    startNextRound();
  }
}

dom.btnStaiSubmit.addEventListener('click', () => {
  if (!state.staiCtrl || !state.staiCtrl.isComplete()) return;
  const scored = state.staiCtrl.getScore();
  if (state.phase === 'stai_pre') {
    state.currentRound.stai_pre = scored;
    logger.log(`STAI-前 提交完成，总分 ${scored.total}`);
  } else if (state.phase === 'stai_post') {
    state.currentRound.stai_post = scored;
    logger.log(`STAI-后 提交完成，总分 ${scored.total}`);
  }
  state.staiCtrl.destroy();
  state.staiCtrl = null;
  advancePhase();
});

function buildRawCsv() {
  const header = 'timestamp_ms,round_index,phase,condition_code,' + Array.from({ length: 16 }, (_, i) => `CH${i + 1}`).join(',');
  return [header, ...state.rawCsvRows].join('\n');
}

async function finishExperiment(aborted) {
  timer.stop();
  audio.stop();
  serial.setMockStimulus(false);

  if (aborted && state.currentRound && !state.rounds.includes(state.currentRound)) {
    state.currentRound.aborted = true;
    state.currentRound.finished_at = new Date().toISOString();
    state.currentRound.summary = summarizeRound(state.currentRound);
    state.rounds.push(state.currentRound);
  }

  state.running = false;
  state.paused = false;
  state.phase = 'done';
  dom.topPhase.textContent = aborted ? '已中止' : '已完成';
  lockSetupInputs(false);
  updateStartButton();

  // Build final JSON payload
  const payload = {
    id: state.runId,
    experiment: 'l9_orthogonal_vs_silence',
    schema_version: '2.0',
    aborted: Boolean(aborted),
    started_at: state.startedAtIso,
    finished_at: new Date().toISOString(),
    subject: {
      subject_id: dom.subjectId.value.trim() || state.scheduleSlot,
      schedule_slot: state.scheduleSlot,
      age: dom.subjectAge.value ? Number(dom.subjectAge.value) : null,
      sex: dom.subjectSex.value || null,
      eye_state: dom.eyeState.value,
      volume_pct: Number(dom.volumeSlider.value),
      induce_mode: dom.induceMode.value,
    },
    acquisition: {
      source_mode: serial.mode,
      baud: serial.baud,
      protocol: serial.protocol,
      fs_nominal_hz: 250,
      raw_samples_recorded: state.rawSampleCount,
      serial_stats: { ...serial.stats },
    },
    durations_sec: { ...DUR },
    rounds: state.rounds,
  };
  state.lastPayload = payload;

  try {
    await saveRun(payload, { download: !TEST_MODE });
    logger.log(`汇总 JSON 已存入 IndexedDB（id=${payload.id}）`, 'ok');
  } catch (err) {
    logger.log(`IndexedDB 存储失败：${err.message || err}`, 'err');
  }

  renderSummary(payload);

  if (TEST_MODE) {
    runSelftestAssertions(payload);
  }
}

function renderSummary(payload) {
  setStageUI({
    title: payload.aborted ? '实验已中止（数据已保留）' : '4 轮实验全部完成',
    desc: '请下载下方「汇总 JSON」与「16 通道原始 EEG CSV」两份文件并归档。',
    showTimer: false,
    showFixation: false,
    showInduce: false,
    showStai: false,
  });

  dom.summaryPanel.classList.remove('hidden');
  dom.summaryMeta.textContent = `运行编号 ${payload.id} · 被试 ${payload.subject.subject_id}（排班 ${payload.subject.schedule_slot}）· 共采集 16 通道原始脑电 ${payload.acquisition.raw_samples_recorded.toLocaleString()} 帧`;

  dom.summaryTbody.innerHTML = '';
  const musicDeltas = [];
  let silDelta = null;

  for (const r of payload.rounds) {
    const s = r.summary || {};
    if (r.condition_type === 'music' && Number.isFinite(s.delta_beta_alpha)) {
      musicDeltas.push(s.delta_beta_alpha);
    } else if (r.condition_type === 'silence' && Number.isFinite(s.delta_beta_alpha)) {
      silDelta = s.delta_beta_alpha;
    }

    const tr = document.createElement('tr');
    const staiText =
      r.stai_pre?.total != null && r.stai_post?.total != null
        ? `${r.stai_pre.total}→${r.stai_post.total} (${s.delta_stai >= 0 ? '+' : ''}${s.delta_stai})`
        : '—';
    tr.innerHTML = `
      <td>R${r.round_index}</td>
      <td>${r.slot_id === 'SIL' ? 'SIL' : `${r.slot_id} (${r.condition_code})`}</td>
      <td>${s.baseline_beta_alpha != null ? s.baseline_beta_alpha.toFixed(3) : '—'}</td>
      <td>${s.stim_primary_beta_alpha != null ? s.stim_primary_beta_alpha.toFixed(3) : '—'}</td>
      <td>${s.delta_beta_alpha != null ? (s.delta_beta_alpha >= 0 ? '+' : '') + s.delta_beta_alpha.toFixed(3) : '—'}</td>
      <td>${s.delta_alpha_rel != null ? (s.delta_alpha_rel >= 0 ? '+' : '') + (s.delta_alpha_rel * 100).toFixed(1) + '%' : '—'}</td>
      <td>${staiText}</td>
      <td>${s.mean_snr_db != null ? s.mean_snr_db.toFixed(1) + ' dB' : '—'}</td>
    `;
    dom.summaryTbody.appendChild(tr);
  }

  const meanMusic = musicDeltas.length
    ? musicDeltas.reduce((a, b) => a + b, 0) / musicDeltas.length
    : null;
  if (meanMusic != null && silDelta != null) {
    const diff = meanMusic - silDelta;
    dom.summaryCompare.className = 'alert ' + (diff < 0 ? 'ok' : 'info');
    dom.summaryCompare.textContent = `受试者即时对照：音乐均值 Δ(β/α) = ${meanMusic >= 0 ? '+' : ''}${meanMusic.toFixed(3)} vs 静默 Δ(β/α) = ${silDelta >= 0 ? '+' : ''}${silDelta.toFixed(3)}（差值 ${diff >= 0 ? '+' : ''}${diff.toFixed(3)}，负值代表音乐更显著降低唤醒）。`;
  } else {
    dom.summaryCompare.className = 'alert info';
    dom.summaryCompare.textContent = '在线汇总已生成，最终统计请以导出的 16 通道原始 CSV 离线 Python 复算为准。';
  }
}

function runSelftestAssertions(payload) {
  const checks = [
    ['4 轮完整记录', payload.rounds.length === 4],
    ['包含 1 轮静默 + 3 轮音乐', payload.rounds.filter((r) => r.condition_type === 'silence').length === 1 && payload.rounds.filter((r) => r.condition_type === 'music').length === 3],
    ['全部轮次含 STAI 前/后分', payload.rounds.every((r) => r.stai_pre?.complete && r.stai_post?.complete)],
    ['16 通道原始样本 > 500 帧', payload.acquisition.raw_samples_recorded > 500],
    ['CSV 生成首行合法', buildRawCsv().startsWith('timestamp_ms,round_index,phase,condition_code,CH1,')],
  ];
  const failed = checks.filter(([, ok]) => !ok);
  const banner = dom.testBanner;
  if (failed.length === 0) {
    banner.style.background = 'var(--success-tint)';
    banner.style.color = 'var(--success)';
    banner.textContent = `SELFTEST PASS · 4 轮完整 · 采集 ${payload.acquisition.raw_samples_recorded} 帧 · JSON+CSV 断言全通过！`;
    logger.log('SELFTEST PASS', 'ok');
    window.__SELFTEST_RESULT__ = { pass: true, payload };
  } else {
    banner.style.background = 'var(--danger-tint)';
    banner.style.color = 'var(--danger)';
    banner.textContent = `SELFTEST FAIL: ${failed.map((x) => x[0]).join('; ')}`;
    logger.log(`SELFTEST FAIL: ${failed.map((x) => x[0]).join('; ')}`, 'err');
    window.__SELFTEST_RESULT__ = { pass: false, failed, payload };
  }
}

// —— Event bindings ——
dom.slotSelect.addEventListener('change', () => loadSchedule(dom.slotSelect.value, true));
dom.volumeSlider.addEventListener('input', () => {
  dom.volLabel.textContent = `${dom.volumeSlider.value}%`;
  audio.setVolume(Number(dom.volumeSlider.value) / 100);
});

dom.btnSerial.addEventListener('click', async () => {
  try {
    await serial.connect({
      baud: Number(dom.baudSelect.value),
      protocol: dom.protoSelect.value,
    });
    analyzer.reset();
    snrGate.reset();
  } catch (err) {
    logger.log(`连接串口取消或失败：${err.message || err}`, 'warn');
  }
});

dom.btnMock.addEventListener('click', () => {
  analyzer.reset();
  snrGate.reset();
  serial.startMock({ hz: 250, channels: 16 });
});

dom.btnDisconnect.addEventListener('click', () => {
  serial.disconnect();
});

dom.btnStart.addEventListener('click', startExperiment);

dom.btnPause.addEventListener('click', () => {
  if (!state.running) return;
  if (!state.paused) {
    state.paused = true;
    timer.pause();
    audio.pause();
    dom.btnPause.textContent = '继续';
    logger.log('实验已暂停。', 'warn');
  } else {
    state.paused = false;
    timer.resume();
    audio.resume();
    dom.btnPause.textContent = '暂停';
    logger.log('实验已恢复。', 'ok');
  }
});

dom.btnSkip.addEventListener('click', () => {
  if (!state.running) return;
  timer.stop();
  audio.stop();
  if (state.phase === 'stai_pre' || state.phase === 'stai_post') {
    if (state.staiCtrl) {
      state.staiCtrl.destroy();
      state.staiCtrl = null;
    }
  }
  logger.log(`手动跳过阶段：${state.phase}`, 'warn');
  advancePhase();
});

dom.btnAbort.addEventListener('click', () => {
  if (!state.running) return;
  if (!window.confirm('确认中止当前实验并导出已采集的数据吗？')) return;
  finishExperiment(true);
});

dom.btnDlJson.addEventListener('click', () => {
  if (!state.lastPayload) return;
  downloadJSON(state.lastPayload, `${state.lastPayload.id}.json`);
});

dom.btnDlCsv.addEventListener('click', () => {
  if (!state.lastPayload) return;
  downloadCSV(buildRawCsv(), `${state.lastPayload.id}_raw16ch.csv`);
});

dom.btnRestart.addEventListener('click', () => {
  dom.summaryPanel.classList.add('hidden');
  dom.scheduleDetailPanel.classList.remove('hidden');
  dom.timerPanel.classList.remove('hidden');
  dom.phaseTitle.textContent = '实验待机';
  dom.phaseDesc.textContent = '请选择下一位受试者的排班槽位（S01–S09），确认串口正常后点击开始。';
  dom.timerReadout.textContent = '00:00';
  dom.timerSub.textContent = '等待开始';
  dom.progressFill.style.width = '0%';
  dom.topRound.textContent = '— / 4';
  dom.topPhase.textContent = '待机';
  state.rounds = [];
  state.roundIdx = -1;
  renderStepper();
});

dom.btnClearLog.addEventListener('click', () => logger.clear());

// —— Bootstrap ——
(async function init() {
  if (TEST_MODE) {
    dom.testBanner.classList.remove('hidden');
  }
  await loadSchedule(dom.slotSelect.value, true);
  logger.log('实验台已就绪：默认 921600 bps · 52 字节 ESP32 二进制帧协议。', 'ok');

  if (TEST_MODE) {
    serial.startMock({ hz: 250, channels: 16 });
    setTimeout(() => startExperiment(), 600);
  }
})();
