/**
 * Small UI helpers for EEG lab consoles.
 */

export function $(sel, root = document) {
  return root.querySelector(sel);
}

export function $all(sel, root = document) {
  return [...root.querySelectorAll(sel)];
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'className') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'html') node.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
    else if (v === false || v == null) continue;
    else node.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of [].concat(children)) {
    if (c == null) continue;
    node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  }
  return node;
}

export function formatTime(sec) {
  const s = Math.max(0, Math.ceil(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

export function formatSNR(db) {
  if (!Number.isFinite(db)) return '—';
  return db.toFixed(1);
}

export function formatBA(v) {
  if (!Number.isFinite(v)) return '—';
  return v.toFixed(3);
}

export class Logger {
  constructor(box) {
    this.box = box;
  }
  log(msg, kind = '') {
    const t = new Date();
    const ts = [t.getHours(), t.getMinutes(), t.getSeconds()]
      .map((n) => String(n).padStart(2, '0'))
      .join(':');
    const line = document.createElement('div');
    if (kind) line.className = kind;
    line.textContent = `[${ts}] ${msg}`;
    this.box.appendChild(line);
    this.box.scrollTop = this.box.scrollHeight;
  }
  clear() {
    this.box.innerHTML = '';
  }
}

/** Draw SNR history sparkline on canvas. */
export function drawSparkline(canvas, values, { threshold = 8 } = {}) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 260;
  const h = canvas.clientHeight || 48;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#F3F5F7';
  ctx.fillRect(0, 0, w, h);

  if (!values.length) return;

  const min = Math.min(-5, ...values.filter(Number.isFinite));
  const max = Math.max(threshold + 5, ...values.filter(Number.isFinite), 20);
  const span = max - min || 1;

  // threshold line
  const ty = h - ((threshold - min) / span) * (h - 4) - 2;
  ctx.strokeStyle = '#A35B00';
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(0, ty);
  ctx.lineTo(w, ty);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = '#0F766E';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  values.forEach((v, i) => {
    if (!Number.isFinite(v)) return;
    const x = (i / Math.max(1, values.length - 1)) * (w - 2) + 1;
    const y = h - ((v - min) / span) * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

export class PhaseTimer {
  constructor({ onTick, onDone } = {}) {
    this.onTick = onTick || (() => {});
    this.onDone = onDone || (() => {});
    this.duration = 0;
    this.remaining = 0;
    this._raf = null;
    this._endAt = 0;
    this.running = false;
    this.paused = false;
    this._pausedLeft = 0;
  }

  start(durationSec) {
    this.stop();
    this.duration = durationSec;
    this.remaining = durationSec;
    this.running = true;
    this.paused = false;
    this._endAt = performance.now() + durationSec * 1000;
    const loop = () => {
      if (!this.running || this.paused) return;
      const left = Math.max(0, (this._endAt - performance.now()) / 1000);
      this.remaining = left;
      this.onTick(left, this.duration);
      if (left <= 0) {
        this.running = false;
        this.onDone();
        return;
      }
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  pause() {
    if (!this.running || this.paused) return;
    this.paused = true;
    this._pausedLeft = this.remaining;
    if (this._raf) cancelAnimationFrame(this._raf);
  }

  resume() {
    if (!this.paused) return;
    this.paused = false;
    this._endAt = performance.now() + this._pausedLeft * 1000;
    const loop = () => {
      if (!this.running || this.paused) return;
      const left = Math.max(0, (this._endAt - performance.now()) / 1000);
      this.remaining = left;
      this.onTick(left, this.duration);
      if (left <= 0) {
        this.running = false;
        this.onDone();
        return;
      }
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }

  stop() {
    this.running = false;
    this.paused = false;
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
  }
}

/** Suggest MS/SM from subject id parity (Latin square hint). */
export function suggestOrder(subjectId) {
  const n = parseInt(String(subjectId).replace(/\D/g, ''), 10);
  if (!Number.isFinite(n)) return null;
  return n % 2 === 1 ? 'MS' : 'SM';
}

export function latinHint(subjectId) {
  const s = suggestOrder(subjectId);
  if (!s) return '输入被试编号后，按奇偶建议顺序（奇数 MS / 偶数 SM）。';
  return `拉丁方提示：被试编号${subjectId} → 建议顺序 ${s}（奇数 MS，偶数 SM）。`;
}

export function isTestMode() {
  return new URLSearchParams(location.search).get('test') === '1';
}
