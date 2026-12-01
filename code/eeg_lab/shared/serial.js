/**
 * Web Serial EEG stream manager + 16-channel mock fallback.
 *
 * Default hardware protocol (`binary_52`, ESP32-S3 EEG dongle):
 *   - UART: 921600 baud, 8N1, raw binary stream (Serial.write)
 *   - Frame length: 52 bytes
 *   - Header:  [0xAB, 0xCD] (bytes 0..1)
 *   - Payload: 16 channels x 24-bit signed little-endian integer (bytes 2..49)
 *   - Footer:  [0xDC, 0xBA] (bytes 50..51)
 *
 * Also supports legacy `csv` line-delimited numeric text mode.
 */

export const FRAME_HEADER_0 = 0xAB;
export const FRAME_HEADER_1 = 0xCD;
export const FRAME_FOOTER_0 = 0xDC;
export const FRAME_FOOTER_1 = 0xBA;
export const FRAME_CHANNELS = 16;
export const FRAME_SIZE = 52; // 2 + 16*3 + 2

/**
 * Decode one 24-bit signed little-endian integer from bytes[offset..offset+2].
 */
export function decodeInt24LE(bytes, offset) {
  const raw = bytes[offset] | (bytes[offset + 1] << 8) | (bytes[offset + 2] << 16);
  return raw >= 0x800000 ? raw - 0x1000000 : raw;
}

/**
 * Decode one 24-bit signed big-endian integer from bytes[offset..offset+2].
 */
export function decodeInt24BE(bytes, offset) {
  const raw = (bytes[offset] << 16) | (bytes[offset + 1] << 8) | bytes[offset + 2];
  return raw >= 0x800000 ? raw - 0x1000000 : raw;
}

/**
 * Stateful streaming parser for 52-byte ESP32-S3 EEG frames.
 * Handles arbitrary USB/BLE chunk splits and byte-level resynchronization.
 */
export class BinaryFrameParser {
  constructor({ endian = 'le' } = {}) {
    this.endian = endian; // 'le' | 'be'
    this._buf = new Uint8Array(4096);
    this._len = 0;
    this.bytesRx = 0;
    this.framesOk = 0;
    this.badSyncBytes = 0;
    this.lastHex = '';
  }

  setEndian(endian) {
    this.endian = endian === 'be' ? 'be' : 'le';
  }

  reset() {
    this._len = 0;
    this.bytesRx = 0;
    this.framesOk = 0;
    this.badSyncBytes = 0;
    this.lastHex = '';
  }

  /**
   * Append a Uint8Array chunk and return an array of decoded Float64Array(16) frames.
   */
  push(chunk) {
    if (!chunk || chunk.length === 0) return [];
    this.bytesRx += chunk.length;

    // Keep short hex preview of latest incoming bytes for field debugging
    const previewStart = Math.max(0, chunk.length - 24);
    const hexParts = [];
    for (let i = previewStart; i < chunk.length; i++) {
      hexParts.push(chunk[i].toString(16).toUpperCase().padStart(2, '0'));
    }
    this.lastHex = hexParts.join(' ');

    // Ensure buffer capacity
    const needed = this._len + chunk.length;
    if (needed > this._buf.length) {
      let nextCap = this._buf.length * 2;
      while (nextCap < needed) nextCap *= 2;
      const grown = new Uint8Array(nextCap);
      grown.set(this._buf.subarray(0, this._len), 0);
      this._buf = grown;
    }
    this._buf.set(chunk, this._len);
    this._len = needed;

    const frames = [];
    let pos = 0;

    while (this._len - pos >= FRAME_SIZE) {
      if (this._buf[pos] === FRAME_HEADER_0 && this._buf[pos + 1] === FRAME_HEADER_1) {
        if (
          this._buf[pos + FRAME_SIZE - 2] === FRAME_FOOTER_0 &&
          this._buf[pos + FRAME_SIZE - 1] === FRAME_FOOTER_1
        ) {
          const ch = new Float64Array(FRAME_CHANNELS);
          const decode = this.endian === 'be' ? decodeInt24BE : decodeInt24LE;
          let off = pos + 2;
          for (let c = 0; c < FRAME_CHANNELS; c++) {
            ch[c] = decode(this._buf, off);
            off += 3;
          }
          frames.push(ch);
          this.framesOk++;
          pos += FRAME_SIZE;
          continue;
        }
      }
      // Header or footer mismatch: advance 1 byte to resync
      pos += 1;
      this.badSyncBytes++;
    }

    // Compact remaining trailing bytes (< FRAME_SIZE) to start of buffer
    if (pos > 0) {
      const rem = this._len - pos;
      if (rem > 0) {
        this._buf.copyWithin(0, pos, this._len);
      }
      this._len = rem;
    }

    return frames;
  }
}

export class SerialManager {
  constructor({
    onSample,
    onStatus,
    onLog,
    onStats,
    baud = 921600,
    protocol = 'binary_52_le',
    bufferSize = 65536,
  } = {}) {
    this.onSample = onSample || (() => {});
    this.onStatus = onStatus || (() => {});
    this.onLog = onLog || (() => {});
    this.onStats = onStats || (() => {});
    this.baud = baud;
    this.protocol = protocol; // 'binary_52_le' | 'binary_52_be' | 'csv'
    this.bufferSize = bufferSize;

    this.port = null;
    this.reader = null;
    this.mode = 'idle'; // 'idle' | 'serial' | 'mock'
    this._stopFlag = false;
    this._mockTimer = null;
    this._mockPhase = 0;
    this._mockStimulusBoost = false;
    this._statsTimer = null;

    this._binParser = new BinaryFrameParser();
    this._csvBuf = '';
    this._csvDecoder = new TextDecoder();

    // Rolling rate & diagnostics
    this._framesInWindow = 0;
    this._lastStatsAt = 0;
    this.stats = {
      mode: 'idle',
      protocol: this.protocol,
      baud: this.baud,
      bytesRx: 0,
      framesOk: 0,
      badSyncBytes: 0,
      hzActual: 0,
      channelCount: 0,
      lastHex: '',
    };
  }

  static isSupported() {
    return typeof navigator !== 'undefined' && 'serial' in navigator;
  }

  /** Optional hint for mock generator: calm alpha boost during music stimulus. */
  setMockStimulus(active) {
    this._mockStimulusBoost = Boolean(active);
  }

  _resetStats() {
    this._binParser.reset();
    this._csvBuf = '';
    this._framesInWindow = 0;
    this._lastStatsAt = performance.now();
    this.stats = {
      mode: this.mode,
      protocol: this.protocol,
      baud: this.baud,
      bytesRx: 0,
      framesOk: 0,
      badSyncBytes: 0,
      hzActual: 0,
      channelCount: 0,
      lastHex: '',
    };
  }

  _startStatsLoop() {
    this._stopStatsLoop();
    this._lastStatsAt = performance.now();
    this._statsTimer = setInterval(() => {
      const now = performance.now();
      const dt = Math.max(0.001, (now - this._lastStatsAt) / 1000);
      this.stats.mode = this.mode;
      this.stats.protocol = this.protocol;
      this.stats.baud = this.baud;
      this.stats.hzActual = this._framesInWindow / dt;
      if (this.protocol.startsWith('binary_52') && this.mode === 'serial') {
        this.stats.bytesRx = this._binParser.bytesRx;
        this.stats.framesOk = this._binParser.framesOk;
        this.stats.badSyncBytes = this._binParser.badSyncBytes;
        this.stats.lastHex = this._binParser.lastHex;
      }
      this._framesInWindow = 0;
      this._lastStatsAt = now;
      this.onStats({ ...this.stats });
    }, 500);
  }

  _stopStatsLoop() {
    if (this._statsTimer) {
      clearInterval(this._statsTimer);
      this._statsTimer = null;
    }
  }

  async connect({ baud = this.baud, protocol = this.protocol } = {}) {
    if (!SerialManager.isSupported()) {
      const msg = '当前浏览器不支持 Web Serial（请使用最新版 Chrome 或 Edge）。';
      this.onLog(msg, 'err');
      throw new Error(msg);
    }

    await this.disconnect();
    this.baud = Number(baud) || 921600;
    this.protocol = protocol || 'binary_52_le';
    this._binParser.setEndian(this.protocol === 'binary_52_be' ? 'be' : 'le');

    this.onLog(`请求选择串口（${this.baud} bps，协议 ${this.protocol}）...`);
    this.port = await navigator.serial.requestPort();

    // Crucial: large bufferSize (64KB) avoids dropping bytes at 921600 bps (13 KB/s)
    await this.port.open({
      baudRate: this.baud,
      dataBits: 8,
      stopBits: 1,
      parity: 'none',
      bufferSize: this.bufferSize,
    });

    // Crucial for ESP32-S3 native USB-CDC: assert DTR so firmware's Serial.availableForWrite() > 0
    try {
      await this.port.setSignals({ dataTerminalReady: true, requestToSend: false });
      this.onLog('已拉高 DTR 信号（兼容 ESP32-S3 USB-CDC 串口）。');
    } catch (e) {
      this.onLog(`DTR 信号设置被驱动忽略（通常无影响）：${e.message || e}`, 'warn');
    }

    this._stopFlag = false;
    this.mode = 'serial';
    this._resetStats();
    this._startStatsLoop();
    const protoTag =
      this.protocol === 'binary_52_le'
        ? '52B小端LE'
        : this.protocol === 'binary_52_be'
          ? '52B大端BE'
          : 'CSV';
    this.onStatus('serial', `串口已连接 @ ${this.baud} (${protoTag})`);
    this.onLog(`串口打开成功：baud=${this.baud}, bufferSize=${this.bufferSize}, protocol=${this.protocol}`);

    this._readLoop().catch((err) => {
      if (!this._stopFlag) {
        this.onLog(`串口读取异常：${err.message || err}`, 'err');
        this.disconnect();
      }
    });
  }

  async _readLoop() {
    while (this.port && this.port.readable && !this._stopFlag) {
      this.reader = this.port.readable.getReader();
      try {
        while (!this._stopFlag) {
          const { value, done } = await this.reader.read();
          if (done) break;
          if (!value || value.length === 0) continue;

          if (this.protocol.startsWith('binary_52')) {
            this._handleBinaryChunk(value);
          } else {
            this._handleCsvChunk(value);
          }
        }
      } finally {
        try {
          this.reader.releaseLock();
        } catch {
          // ignore
        }
        this.reader = null;
      }
    }
  }

  _handleBinaryChunk(chunk) {
    const frames = this._binParser.push(chunk);
    if (frames.length === 0) return;

    const nowMs = Date.now();
    // Spread timestamps evenly across burst frames (4 ms per sample @ 250 Hz)
    const n = frames.length;
    for (let i = 0; i < n; i++) {
      const ch = frames[i];
      const ts = nowMs - Math.round((n - 1 - i) * 4);
      this._framesInWindow++;
      this.stats.channelCount = ch.length;
      this.onSample(ch, ts);
    }
  }

  _handleCsvChunk(chunk) {
    this.stats.bytesRx += chunk.length;
    const text = this._csvDecoder.decode(chunk, { stream: true });
    this._csvBuf += text;
    let nl;
    while ((nl = this._csvBuf.indexOf('\n')) >= 0) {
      const line = this._csvBuf.slice(0, nl).trim();
      this._csvBuf = this._csvBuf.slice(nl + 1);
      if (!line) continue;
      const parts = line.split(/[,;\s]+/).map(Number).filter((v) => Number.isFinite(v));
      if (parts.length > 0) {
        const ch = Float64Array.from(parts);
        this.stats.framesOk++;
        this._framesInWindow++;
        this.stats.channelCount = ch.length;
        this.onSample(ch, Date.now());
      } else {
        this.stats.badSyncBytes += line.length;
      }
    }
  }

  /**
   * 16-channel mock EEG generator (250 Hz, realistic ADC scale + alpha/beta modulation).
   */
  startMock({ hz = 250, channels = 16 } = {}) {
    this.disconnect();
    this.mode = 'mock';
    this._resetStats();
    this._mockPhase = 0;
    this._startStatsLoop();
    this.onStatus('mock', `模拟数据 (${hz} Hz · ${channels} 通道)`);
    this.onLog(`启动模拟 EEG 数据流：${hz} Hz，${channels} 通道。`);

    const stepMs = 20; // 50 ticks/s -> 5 samples per tick at 250 Hz
    const samplesPerTick = Math.max(1, Math.round((hz * stepMs) / 1000));
    const dt = 1 / hz;

    this._mockTimer = setInterval(() => {
      const nowMs = Date.now();
      for (let s = 0; s < samplesPerTick; s++) {
        this._mockPhase += dt;
        const t = this._mockPhase;
        const alphaAmp = this._mockStimulusBoost ? 34 : 22;
        const betaAmp = this._mockStimulusBoost ? 10 : 16;
        const ch = new Float64Array(channels);
        for (let c = 0; c < channels; c++) {
          const phaseOff = c * 0.25;
          const dcOffset = 120000 + c * 3500; // realistic 24-bit DC offset
          const alpha = alphaAmp * Math.sin(2 * Math.PI * 10.2 * t + phaseOff);
          const beta = betaAmp * Math.sin(2 * Math.PI * 20.5 * t + phaseOff * 1.7);
          const theta = 10 * Math.sin(2 * Math.PI * 6.0 * t + phaseOff * 0.5);
          const hum50 = 15 * Math.sin(2 * Math.PI * 50.0 * t); // test 50 Hz notch rejection
          const noise = (Math.random() - 0.5) * 4;
          // Scale roughly to 24-bit ADC counts (~100 counts/uV)
          ch[c] = Math.round(dcOffset + (alpha + beta + theta + hum50 + noise) * 100);
        }
        const ts = nowMs - Math.round((samplesPerTick - 1 - s) * (1000 / hz));
        this.stats.framesOk++;
        this.stats.bytesRx += FRAME_SIZE;
        this.stats.channelCount = channels;
        this._framesInWindow++;
        this.onSample(ch, ts);
      }
    }, stepMs);
  }

  async disconnect() {
    this._stopFlag = true;
    this._stopStatsLoop();

    if (this._mockTimer) {
      clearInterval(this._mockTimer);
      this._mockTimer = null;
    }

    if (this.reader) {
      try {
        await this.reader.cancel();
      } catch {
        // ignore
      }
      try {
        this.reader.releaseLock();
      } catch {
        // ignore
      }
      this.reader = null;
    }

    if (this.port) {
      try {
        await this.port.close();
      } catch {
        // ignore
      }
      this.port = null;
    }

    if (this.mode !== 'idle') {
      this.mode = 'idle';
      this.stats.mode = 'idle';
      this.stats.hzActual = 0;
      this.onStatus('idle', '未连接');
      this.onStats({ ...this.stats });
      this.onLog('已断开数据源。');
    }
  }
}
