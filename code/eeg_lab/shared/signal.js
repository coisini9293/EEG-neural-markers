/**
 * Real-time 16-channel EEG signal processing & quality control.
 *
 * Upgraded for 24-bit ESP32-S3 hardware:
 *   - Per-channel 24-bit rail/clipping detection (|val| >= 8388600) & flatline check
 *   - Per-channel online 2nd-order IIR 50 Hz notch + DC removal
 *   - Band power aligned with offline Python pipeline:
 *       delta: 1–4 Hz, theta: 4–8 Hz, alpha: 8–14 Hz, beta: 14–30 Hz, gamma: 30–47 Hz
 *   - Online SNR (8–14 Hz alpha signal vs 35–47 Hz high-freq noise, avoiding 50 Hz mains)
 *   - Auto-excludes dead/clipped channels when computing online β/α and α_rel
 */

export const RAIL_LIMIT_24BIT = 8388600; // near ±2^23 (8,388,608)

export class RingBuffer {
  constructor(capacity = 512) {
    this.capacity = capacity;
    this.buf = new Float64Array(capacity);
    this.head = 0;
    this.count = 0;
  }

  push(v) {
    this.buf[this.head] = v;
    this.head = (this.head + 1) % this.capacity;
    if (this.count < this.capacity) this.count++;
  }

  toArray() {
    const out = new Float64Array(this.count);
    const start = (this.head - this.count + this.capacity) % this.capacity;
    for (let i = 0; i < this.count; i++) {
      out[i] = this.buf[(start + i) % this.capacity];
    }
    return out;
  }

  clear() {
    this.head = 0;
    this.count = 0;
  }
}

/**
 * 2nd-order IIR biquad notch filter (default 50 Hz, Q = 30, fs = 250 Hz).
 */
export class BiquadNotch {
  constructor(fs = 250, f0 = 50, Q = 30) {
    const w0 = (2 * Math.PI * f0) / fs;
    const alpha = Math.sin(w0) / (2 * Q);
    const cosw0 = Math.cos(w0);
    const a0 = 1 + alpha;
    this.b0 = 1 / a0;
    this.b1 = (-2 * cosw0) / a0;
    this.b2 = 1 / a0;
    this.a1 = (-2 * cosw0) / a0;
    this.a2 = (1 - alpha) / a0;
    this.x1 = 0;
    this.x2 = 0;
    this.y1 = 0;
    this.y2 = 0;
  }

  process(x) {
    const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2;
    this.x2 = this.x1;
    this.x1 = x;
    this.y2 = this.y1;
    this.y1 = y;
    return y;
  }

  reset() {
    this.x1 = 0;
    this.x2 = 0;
    this.y1 = 0;
    this.y2 = 0;
  }
}

/**
 * Multi-channel real-time EEG analyzer.
 * Stores per-channel rolling windows (2 s @ 250 Hz = 500 samples) after DC/50 Hz notch,
 * tracks channel health, and computes clean online band powers & β/α.
 */
export class MultiChannelAnalyzer {
  constructor({ fs = 250, maxChannels = 16, windowSec = 2 } = {}) {
    this.fs = fs;
    this.maxChannels = maxChannels;
    this.winLen = Math.round(fs * windowSec);
    this.nChannels = 0;

    this.rawBufs = [];
    this.cleanBufs = [];
    this.notches = [];
    this.dcEst = [];
    this.clipCounts = [];
    this.totalSamples = 0;

    this._initChannels(maxChannels);
  }

  _initChannels(n) {
    this.rawBufs = [];
    this.cleanBufs = [];
    this.notches = [];
    this.dcEst = [];
    this.clipCounts = [];
    for (let c = 0; c < n; c++) {
      this.rawBufs.push(new RingBuffer(this.winLen));
      this.cleanBufs.push(new RingBuffer(this.winLen));
      this.notches.push(new BiquadNotch(this.fs, 50, 30));
      this.dcEst.push(null);
      this.clipCounts.push(0);
    }
  }

  reset() {
    this.nChannels = 0;
    this.totalSamples = 0;
    this._initChannels(this.maxChannels);
  }

  push(channels) {
    const n = Math.min(channels.length, this.maxChannels);
    if (n === 0) return;
    if (n > this.nChannels) this.nChannels = n;
    this.totalSamples++;

    // Exponential moving average DC tracker (tau ~ 1s @ 250 Hz -> alpha = 0.004)
    const dcAlpha = 1 / this.fs;
    for (let c = 0; c < n; c++) {
      const raw = channels[c];
      this.rawBufs[c].push(raw);
      if (Math.abs(raw) >= RAIL_LIMIT_24BIT) {
        this.clipCounts[c]++;
      }
      if (this.dcEst[c] === null) {
        this.dcEst[c] = raw;
      } else {
        this.dcEst[c] += dcAlpha * (raw - this.dcEst[c]);
      }
      const ac = raw - this.dcEst[c];
      const notched = this.notches[c].process(ac);
      this.cleanBufs[c].push(notched);
    }
  }

  /**
   * Compute channel quality and aggregate spectral metrics across valid channels.
   */
  computeMetrics() {
    const n = this.nChannels;
    if (n === 0 || this.cleanBufs[0].count < 128) {
      return {
        ready: false,
        activeChannels: 0,
        totalChannels: n,
        clippedChannels: 0,
        flatChannels: 0,
        snrDb: NaN,
        alphaPower: NaN,
        betaPower: NaN,
        totalPower: NaN,
        alphaRel: NaN,
        betaAlpha: NaN,
        channelHealth: [],
      };
    }

    let active = 0;
    let clippedCh = 0;
    let flatCh = 0;
    const channelHealth = [];

    let sumAlpha = 0;
    let sumBeta = 0;
    let sumTotal = 0;
    let sumNoise = 0;

    for (let c = 0; c < n; c++) {
      const rawArr = this.rawBufs[c].toArray();
      const cleanArr = this.cleanBufs[c].toArray();

      // Check clipping in current 2s window
      let clipInWin = 0;
      let mean = 0;
      for (let i = 0; i < rawArr.length; i++) {
        if (Math.abs(rawArr[i]) >= RAIL_LIMIT_24BIT) clipInWin++;
        mean += cleanArr[i];
      }
      mean /= cleanArr.length;

      let varSum = 0;
      for (let i = 0; i < cleanArr.length; i++) {
        const d = cleanArr[i] - mean;
        varSum += d * d;
      }
      const std = Math.sqrt(varSum / cleanArr.length);
      const clipRatio = clipInWin / rawArr.length;

      const isClipped = clipRatio > 0.05;
      const isFlat = !isClipped && std < 1e-3;
      const ok = !isClipped && !isFlat;

      if (isClipped) clippedCh++;
      if (isFlat) flatCh++;

      channelHealth.push({
        ch: c + 1,
        ok,
        isClipped,
        isFlat,
        clipRatio,
        std,
      });

      if (ok) {
        const bp = computeBandPowers(cleanArr, this.fs);
        if (Number.isFinite(bp.alpha) && Number.isFinite(bp.beta) && bp.total > 0) {
          sumAlpha += bp.alpha;
          sumBeta += bp.beta;
          sumTotal += bp.total;
          sumNoise += bp.noise;
          active++;
        }
      }
    }

    if (active === 0) {
      return {
        ready: true,
        activeChannels: 0,
        totalChannels: n,
        clippedChannels: clippedCh,
        flatChannels: flatCh,
        snrDb: NaN,
        alphaPower: NaN,
        betaPower: NaN,
        totalPower: NaN,
        alphaRel: NaN,
        betaAlpha: NaN,
        channelHealth,
      };
    }

    const alphaPower = sumAlpha / active;
    const betaPower = sumBeta / active;
    const totalPower = sumTotal / active;
    const noisePower = sumNoise / active;
    const snrDb = 10 * Math.log10((alphaPower + 1e-12) / (noisePower + 1e-12));
    const alphaRel = alphaPower / (totalPower + 1e-12);
    const betaAlpha = betaPower / (alphaPower + 1e-12);

    return {
      ready: true,
      activeChannels: active,
      totalChannels: n,
      clippedChannels: clippedCh,
      flatChannels: flatCh,
      snrDb,
      alphaPower,
      betaPower,
      totalPower,
      alphaRel,
      betaAlpha,
      channelHealth,
    };
  }
}

/** Goertzel single-frequency power on Hann-windowed DC-removed samples. */
export function goertzelPower(samples, fs, freq) {
  const N = samples.length;
  if (N < 16) return 0;
  let mean = 0;
  for (let i = 0; i < N; i++) mean += samples[i];
  mean /= N;

  const k = Math.round((N * freq) / fs);
  const w = (2 * Math.PI * k) / N;
  const coeff = 2 * Math.cos(w);
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < N; i++) {
    const win = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
    const x = (samples[i] - mean) * win;
    const s0 = x + coeff * s1 - s2;
    s2 = s1;
    s1 = s0;
  }
  const p = s1 * s1 + s2 * s2 - coeff * s1 * s2;
  return Math.max(0, p) / (N * N);
}

/** Band power via Goertzel grid at 1 Hz step. */
export function bandPower(samples, fs, fLow, fHigh, step = 1) {
  let sum = 0;
  let cnt = 0;
  for (let f = fLow; f <= fHigh; f += step) {
    sum += goertzelPower(samples, fs, f);
    cnt++;
  }
  return cnt > 0 ? sum / cnt : 0;
}

/**
 * Compute aligned band powers:
 *   delta (1-4), theta (4-8), alpha (8-14), beta (14-30), gamma (30-47),
 *   noise (35-47 Hz, avoids 50 Hz mains).
 */
export function computeBandPowers(samples, fs = 250) {
  const delta = bandPower(samples, fs, 1, 4, 1);
  const theta = bandPower(samples, fs, 4, 8, 1);
  const alpha = bandPower(samples, fs, 8, 14, 1);
  const beta = bandPower(samples, fs, 14, 30, 2);
  const gamma = bandPower(samples, fs, 30, 46, 2);
  const noise = bandPower(samples, fs, 35, 46, 2);
  // Integrate roughly proportional to bandwidth
  const total = delta * 3 + theta * 4 + alpha * 6 + beta * 16 + gamma * 16;
  return {
    delta: delta * 3,
    theta: theta * 4,
    alpha: alpha * 6,
    beta: beta * 16,
    gamma: gamma * 16,
    total,
    noise: noise * 11,
  };
}

/** Legacy-compatible helpers. */
export function computeSNR(samples, fs = 250) {
  if (samples.length < 64) return NaN;
  const sig = bandPower(samples, fs, 8, 14, 1);
  const noise = bandPower(samples, fs, 35, 46, 2);
  return 10 * Math.log10((sig + 1e-12) / (noise + 1e-12));
}

export function computeAlphaBeta(samples, fs = 250) {
  if (samples.length < 64) return { alpha: NaN, beta: NaN, ratio: NaN };
  const bp = computeBandPowers(samples, fs);
  return { alpha: bp.alpha, beta: bp.beta, ratio: bp.beta / (bp.alpha + 1e-12) };
}

/**
 * SNR gate: triggers after `holdSec` consecutive seconds below `thresholdDb`.
 */
export class SNRGate {
  constructor({ thresholdDb = 6, holdSec = 5 } = {}) {
    this.thresholdDb = thresholdDb;
    this.holdSec = holdSec;
    this._lowSince = null;
    this.history = [];
    this.maxHistory = 60;
    this.lastDb = NaN;
  }

  update(db, nowMs = performance.now()) {
    this.lastDb = db;
    this.history.push(db);
    if (this.history.length > this.maxHistory) this.history.shift();
    if (!Number.isFinite(db) || db < this.thresholdDb) {
      if (this._lowSince === null) this._lowSince = nowMs;
      const lowFor = (nowMs - this._lowSince) / 1000;
      return { ok: false, triggered: lowFor >= this.holdSec, lowFor, db };
    }
    this._lowSince = null;
    return { ok: true, triggered: false, lowFor: 0, db };
  }

  reset() {
    this._lowSince = null;
    this.history = [];
    this.lastDb = NaN;
  }
}
