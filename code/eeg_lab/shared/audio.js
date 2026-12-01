/**
 * Audio playback controller for L9 normalized mp3 tracks.
 *
 * - Strictly prefers normalized local mp3 files in `music/<CODE>.mp3`.
 * - In formal experiment mode (`strictMp3 = true`), missing mp3 throws an error
 *   instead of silently falling back to synthesized tones.
 * - Loops seamlessly with gentle fade-in/out so 53-60s tracks smoothly fill a 60s stimulus window.
 */

export class AudioEngine {
  constructor({ baseUrl = 'music/', onLog, strictMp3 = true } = {}) {
    this.baseUrl = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    this.onLog = onLog || (() => {});
    this.strictMp3 = strictMp3;

    this._audio = null;
    this._fadeTimer = null;
    this._playing = false;
    this._currentCode = null;
    this._volume = 0.85;
  }

  setVolume(vol) {
    this._volume = Math.max(0.05, Math.min(1.0, Number(vol) || 0.85));
    if (this._audio) this._audio.volume = this._volume;
  }

  /** Verify all required condition mp3 files exist via HTTP HEAD. */
  async checkFiles(codes) {
    const results = [];
    for (const code of codes) {
      if (code === 'SIL') continue;
      const url = `${this.baseUrl}${code}.mp3`;
      try {
        const res = await fetch(url, { method: 'HEAD', cache: 'no-cache' });
        results.push({ code, url, ok: res.ok, status: res.status });
      } catch (err) {
        results.push({ code, url, ok: false, status: 0, error: String(err) });
      }
    }
    return results;
  }

  /** Play normalized mp3 for condition code (or silent wait for 'SIL'). */
  async play(code, { fadeInMs = 800 } = {}) {
    this.stop();
    this._currentCode = code;

    if (code === 'SIL') {
      this._playing = true;
      this.onLog('刺激条件：SIL（静默对照，无音频输出）。');
      return { source: 'silence', code };
    }

    const url = `${this.baseUrl}${code}.mp3`;
    const audio = new Audio();
    audio.src = url;
    audio.loop = true; // ensures 53–59s tracks seamlessly span 60s window
    audio.preload = 'auto';
    audio.volume = fadeInMs > 0 ? 0.01 : this._volume;
    this._audio = audio;

    try {
      await audio.play();
      this._playing = true;
      if (fadeInMs > 0) {
        this._fadeTo(this._volume, fadeInMs);
      }
      this.onLog(`开始播放归一化音频：${url}`);
      return { source: 'mp3', code, url };
    } catch (err) {
      this._audio = null;
      this._playing = false;
      const msg = `音频播放失败（${url}）：${err.message || err}`;
      this.onLog(msg, 'err');
      if (this.strictMp3) {
        throw new Error(msg);
      }
      return { source: 'skipped', code, error: msg };
    }
  }

  _fadeTo(targetVol, durationMs, onDone) {
    if (this._fadeTimer) clearInterval(this._fadeTimer);
    if (!this._audio) {
      onDone?.();
      return;
    }
    const startVol = this._audio.volume;
    const steps = Math.max(1, Math.round(durationMs / 40));
    let i = 0;
    this._fadeTimer = setInterval(() => {
      i++;
      if (!this._audio) {
        clearInterval(this._fadeTimer);
        this._fadeTimer = null;
        return;
      }
      const ratio = Math.min(1, i / steps);
      this._audio.volume = Math.max(0, Math.min(1, startVol + (targetVol - startVol) * ratio));
      if (i >= steps) {
        clearInterval(this._fadeTimer);
        this._fadeTimer = null;
        onDone?.();
      }
    }, 40);
  }

  pause() {
    if (this._audio && !this._audio.paused) {
      this._audio.pause();
    }
  }

  resume() {
    if (this._audio && this._audio.paused && this._playing) {
      this._audio.play().catch(() => {});
    }
  }

  stop({ fadeOutMs = 0 } = {}) {
    if (this._fadeTimer) {
      clearInterval(this._fadeTimer);
      this._fadeTimer = null;
    }
    this._playing = false;
    this._currentCode = null;
    if (this._audio) {
      const a = this._audio;
      if (fadeOutMs > 0 && !a.paused) {
        this._fadeTo(0, fadeOutMs, () => {
          try {
            a.pause();
            a.currentTime = 0;
          } catch {
            // ignore
          }
        });
      } else {
        try {
          a.pause();
          a.currentTime = 0;
        } catch {
          // ignore
        }
      }
      this._audio = null;
    }
  }
}
