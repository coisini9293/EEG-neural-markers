# -*- coding: utf-8 -*-
# EEG_PLATFORM_V18_CLEAR_CONTROLS.py
# V18: clearer custom checkbox indicators and live SIM/REAL + FAST/FORMAL state.
# Retains V17 EEG stream, full preflight, plugin API, and subject display.
import os
from pathlib import Path
import importlib.util
import hashlib
import sys
import math
import traceback
import random
import json
import socket
import threading
import time
import urllib.request
import csv
import shutil
from datetime import datetime
from collections import deque

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from scipy import signal

import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ============================================================
# Network / EEG constants
# ============================================================
HOST = "192.168.4.1"
PORT = 9001
STATUS_URL = "http://192.168.4.1"

CAPTURE_BASE_RELEASE = "R20261022-V20-RC8"
FS = 250
WINDOW_SEC = 5
BUFFER_SAMPLES = FS * WINDOW_SEC
FRAME_SIZE = 52
HEADER = b"\xAB\xCD"
FOOTER = b"\xDC\xBA"
ADC_MIN = -8388608
ADC_MAX = 8388607
RAIL_LIMIT = int(ADC_MAX * 0.98)  # 进入满量程前的近轨区，不能当作有效脑电

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILE_FILE = os.path.join(BASE_DIR, "eeg_subject_profiles.json")
SESSION_ROOT = os.path.join(BASE_DIR, "eeg_sessions")
MIN_ENV_CHANNELS = 4  # 环境综合判断至少需要的可分析通道数

# Current processing baseline: 0.5-40 Hz, 4th order Butterworth
BANDPASS_SOS = signal.butter(
    4, [0.5, 40.0], btype="bandpass", fs=FS, output="sos"
)

# ============================================================
# Task definitions
# ============================================================
TASKS = {
    "广域脑电": {
        "subtitle": "专注 / 情绪 / 通用脑电",
        "desc": "覆盖额、中央、颞、顶、枕区，适合通用脑电采集与后续频谱分析。",
        "channels": [
            "Fp1", "F3", "F7", "C3", "T7", "P3", "O1", "Fz",
            "Fp2", "F4", "F8", "C4", "T8", "P4", "O2", "Cz",
        ],
        "core": {"Fp1", "Fp2", "F3", "F4", "Fz", "C3", "C4", "Cz"},
    },
    "运动意图": {
        "subtitle": "运动想象 / 迈步意图",
        "desc": "运动区密集布局，以 C3 / Cz / C4 为核心，并覆盖 FC/CP/P/O 区域。",
        "channels": [
            "C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4", "FCz",
            "CPz", "Fz", "P3", "Pz", "P4", "O1", "Oz", "O2",
        ],
        "core": {"C3", "Cz", "C4"},
    },
}

# Head-view schematic coordinates (for guidance / wiring verification)
POS = {
    "Fp1": (-0.32, -0.76), "Fp2": (0.32, -0.76),
    "F7": (-0.72, -0.48), "F3": (-0.34, -0.46), "Fz": (0.00, -0.52),
    "F4": (0.34, -0.46), "F8": (0.72, -0.48),
    "FC3": (-0.53, -0.27), "FCz": (0.00, -0.29), "FC4": (0.53, -0.27),
    "T7": (-0.90, 0.00), "C3": (-0.53, 0.00), "Cz": (0.00, 0.00),
    "C4": (0.53, 0.00), "T8": (0.90, 0.00),
    "CP3": (-0.53, 0.29), "CPz": (0.00, 0.30), "CP4": (0.53, 0.29),
    "P3": (-0.47, 0.51), "Pz": (0.00, 0.53), "P4": (0.47, 0.51),
    "O1": (-0.34, 0.78), "Oz": (0.00, 0.81), "O2": (0.34, 0.78),
}

STEP_NAMES = ["1 任务", "2 受试者", "3 佩戴", "4 信号质量", "5 频谱 / 干扰", "6 实验插件"]

# Current PCB/cap wiring baseline confirmed by continuity test:
# REF and REF2 are the same net; RLD and RLD2 are the same net; REF and RLD are separate.
REFERENCE_WIRING = {
    "ref": "耳夹电极 → PCB REF；记录本次左/右耳及具体位置（使用H2时接REF2）",
    "rld": "帽子 AFz/GND 电极 → PCB RLD（使用H2时接RLD2）；当前正式实验保持RLD OFF",
    "rld_options": ["帽上 GND(AFz)", "锁骨下方", "小腿/脚踝附近"],
    "warning": "REF 与 RLD 不能外部短接；RLD 是共模驱动/偏置电极，不是第二个测量参考。",
}


# ============================================================
# Guided preflight protocol
# ============================================================
# These labels are written to event_markers.csv and align directly
# with raw_eeg.bin frame numbers. They are engineering validation
# actions, not a clinical diagnostic protocol.
PREFLIGHT_STAGES = [
    {
        "code": "REST_EYES_OPEN",
        "name": "静坐睁眼",
        "duration": 30,
        "instruction": "身体放松，睁眼注视前方；不要说话、不要咬牙、尽量不要移动头部和线束。",
    },
    {
        "code": "BLINK_5X",
        "name": "眨眼 5 次",
        "duration": 15,
        "instruction": "自然眨眼 5 次，每次间隔约 2~3 秒；不要刻意用力挤眼。",
    },
    {
        "code": "JAW_CLENCH_3X",
        "name": "咬牙 3 次",
        "duration": 15,
        "instruction": "轻度咬紧牙约 2 秒，再完全放松约 2 秒；重复 3 次，不要持续用力。",
    },
    {
        "code": "HEAD_TURN_LR_2X",
        "name": "缓慢左右转头",
        "duration": 20,
        "instruction": "缓慢左转→回中→右转→回中，重复 2 次；动作不要突然，主要用于记录运动伪迹特征。",
    },
    {
        "code": "REST_EYES_CLOSED",
        "name": "闭眼静坐",
        "duration": 30,
        "instruction": "闭眼、保持清醒和放松，不说话不移动；用于观察枕区 alpha 及静息稳定性。",
    },
    {
        "code": "REST_RECOVERY",
        "name": "睁眼恢复",
        "duration": 20,
        "instruction": "重新睁眼，继续放松静坐；不要说话和移动，作为恢复基线。",
    },
]

# ============================================================
# Helpers
# ============================================================
def int24_le(data):
    value = data[0] | (data[1] << 8) | (data[2] << 16)
    if value & 0x800000:
        value -= 0x1000000
    return value


def profile_load_all():
    if not os.path.exists(PROFILE_FILE):
        return {}
    try:
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def profile_save_all(data):
    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def channel_quality(arr):
    """Engineering-level dry-electrode screening, not impedance."""
    if arr is None or len(arr) < 50:
        return {"state": "WAIT", "sat": 0.0, "span": 0, "current": 0}
    x = np.asarray(arr, dtype=np.float64)
    recent = x[-min(len(x), FS * 2):]
    current = int(recent[-1])
    span = int(np.max(recent) - np.min(recent))
    sat_mask = np.logical_or(recent <= ADC_MIN + 5, recent >= ADC_MAX - 5)
    sat_rate = float(np.mean(sat_mask) * 100.0)
    rail_mask = np.abs(recent) >= RAIL_LIMIT
    rail_rate = float(np.mean(rail_mask) * 100.0)
    if sat_rate >= 1.0:
        state = "SAT"
    elif rail_rate >= 50.0:
        # 长时间贴近±满量程，例如 -8.31M，虽然不是精确 -8388608，
        # 也不应误判为“可分析脑电”。
        state = "RAIL"
    elif span <= 10:
        state = "FLAT"
    else:
        # 这里只能说明“有变化”，不能直接证明是有效脑电或接触良好。
        # 浮空高阻输入也可能因为工频/人体/板上耦合而出现平滑波动。
        state = "VARY"
    return {"state": state, "sat": sat_rate, "rail": rail_rate, "span": span, "current": current}


def band_power(f, pxx, lo, hi):
    mask = (f >= lo) & (f <= hi)
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(pxx[mask], f[mask]))


def band_power_excluding(f, pxx, lo, hi, excludes=()):
    """Band power with narrow interference bands removed."""
    mask = (f >= lo) & (f <= hi)
    for ex_lo, ex_hi in excludes:
        mask &= ~((f >= ex_lo) & (f <= ex_hi))
    if not np.any(mask):
        return 0.0
    return float(np.trapezoid(pxx[mask], f[mask]))


def narrow_prominence_db(f, pxx, center, half_width=0.6):
    sig = (f >= center - half_width) & (f <= center + half_width)
    left = (f >= center - 4.0) & (f <= center - 2.0)
    right = (f >= center + 2.0) & (f <= center + 4.0)
    ref = left | right
    if not np.any(sig) or not np.any(ref):
        return 0.0
    sig_power = float(np.mean(pxx[sig]))
    ref_power = float(np.mean(pxx[ref]))
    tiny = np.finfo(float).tiny
    return 10.0 * np.log10(max(sig_power, tiny) / max(ref_power, tiny))


def classify_prominence(db):
    if db >= 10.0:
        return "HIGH"
    if db >= 5.0:
        return "CHECK"
    return "GOOD"


def classify_ratio(ratio, check, high):
    if ratio >= high:
        return "HIGH"
    if ratio >= check:
        return "CHECK"
    return "GOOD"


def analyze_interference(arr, fs=FS):
    """
    Engineering interference screening on a channel with measurable variation.
    This is NOT a medical signal-quality judgment and NOT impedance.
    """
    if not np.isfinite(fs) or fs <= 0:
        return None
    required = int(round(fs * 4))
    if arr is None or len(arr) < required:
        return None
    x = np.asarray(arr[-required:], dtype=np.float64)
    q = channel_quality(x)
    if q["state"] != "VARY":
        return None

    x = signal.detrend(x, type="linear")
    nperseg = min(512, len(x))
    noverlap = nperseg // 2
    f, pxx = signal.welch(
        x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
        nfft=2048, detrend=False, scaling="density",
    )

    # Narrow-band prominence relative to nearby frequencies.
    p27 = narrow_prominence_db(f, pxx, 27.7, 0.6)
    p50 = narrow_prominence_db(f, pxx, 50.0, 0.7)
    p60 = narrow_prominence_db(f, pxx, 60.0, 0.7)

    # Slow drift: very-low-frequency power relative to 0.2-40 Hz.
    base_0_40 = band_power(f, pxx, 0.2, 40.0)
    drift = band_power(f, pxx, 0.2, 0.8) / max(base_0_40, np.finfo(float).tiny)

    # High-frequency activity/noise: 40-100 Hz, excluding 50/60 Hz mains bands.
    # This avoids counting a strong power-line peak twice.
    excludes = ((48.0, 52.0), (58.0, 62.0))
    base_1_100 = band_power_excluding(f, pxx, 1.0, 100.0, excludes)
    hf = band_power_excluding(f, pxx, 40.0, 100.0, excludes) / max(base_1_100, np.finfo(float).tiny)

    return {
        "f": f, "pxx": pxx,
        "p27": p27, "p50": p50, "p60": p60,
        "drift": drift, "hf": hf,
        "s27": classify_prominence(p27),
        "s50": classify_prominence(p50),
        "s60": classify_prominence(p60),
        "sdrift": classify_ratio(drift, 0.25, 0.50),
        "shf": classify_ratio(hf, 0.20, 0.35),
    }



def decode_raw_eeg_file(path):
    """Decode validated 52-byte frames saved by EEGStream into int32 [N,16]."""
    if not path or not os.path.exists(path):
        return np.empty((0, 16), dtype=np.int32)

    raw = Path(path).read_bytes()
    n = len(raw) // FRAME_SIZE
    out = np.empty((n, 16), dtype=np.int32)

    valid = 0
    for frame_idx in range(n):
        frame = raw[frame_idx * FRAME_SIZE:(frame_idx + 1) * FRAME_SIZE]
        if len(frame) != FRAME_SIZE or frame[:2] != HEADER or frame[50:52] != FOOTER:
            continue
        for ch in range(16):
            i = 2 + ch * 3
            out[valid, ch] = int24_le(frame[i:i+3])
        valid += 1

    return out[:valid]


def stage_quality_state(arr):
    """Quality state using the whole stage window, for preflight reporting."""
    x = np.asarray(arr, dtype=np.float64)
    if x.size < FS * 2:
        return "WAIT"

    sat_rate = np.mean((x <= ADC_MIN + 5) | (x >= ADC_MAX - 5)) * 100.0
    rail_rate = np.mean(np.abs(x) >= RAIL_LIMIT) * 100.0
    span = float(np.max(x) - np.min(x))

    if sat_rate >= 1.0:
        return "SAT"
    if rail_rate >= 50.0:
        return "RAIL"
    if span <= 10:
        return "FLAT"
    return "VARY"


def band_ratio_from_array(arr, lo, hi, base_lo=1.0, base_hi=30.0):
    x = np.asarray(arr, dtype=np.float64)
    if x.size < FS * 4:
        return None
    x = signal.detrend(x, type="linear")
    nperseg = min(512, len(x))
    f, pxx = signal.welch(
        x, fs=FS, window="hann",
        nperseg=nperseg, noverlap=nperseg//2,
        nfft=2048, detrend=False, scaling="density",
    )
    num = band_power(f, pxx, lo, hi)
    den = band_power(f, pxx, base_lo, base_hi)
    return float(num / max(den, np.finfo(float).tiny))


def hf_ratio_from_array(arr):
    x = np.asarray(arr, dtype=np.float64)
    if x.size < FS * 4:
        return None
    x = signal.detrend(x, type="linear")
    nperseg = min(512, len(x))
    f, pxx = signal.welch(
        x, fs=FS, window="hann",
        nperseg=nperseg, noverlap=nperseg//2,
        nfft=2048, detrend=False, scaling="density",
    )
    excludes = ((48.0, 52.0), (58.0, 62.0))
    base = band_power_excluding(f, pxx, 1.0, 100.0, excludes)
    high = band_power_excluding(f, pxx, 40.0, 100.0, excludes)
    return float(high / max(base, np.finfo(float).tiny))


# ============================================================
# Network stream
# ============================================================
class LegacyEEGStream:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.connected = False
        self.error = ""
        self.total_frames = 0
        self.resync_bytes = 0
        self.frame_times = deque(maxlen=3000)
        self.buffers = [deque(maxlen=BUFFER_SAMPLES) for _ in range(16)]

        # Offline raw recorder:
        # valid 52-byte frames are written unchanged to raw_eeg.bin.
        self.record_fp = None
        self.record_path = ""
        self.record_frames = 0
        self.record_started_at = None
        self.record_error = ""

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.error = ""
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def clear(self):
        with self.lock:
            for b in self.buffers:
                b.clear()
            self.total_frames = 0
            self.resync_bytes = 0
            self.frame_times.clear()

    def start_recording(self, path):
        with self.lock:
            if self.record_fp is not None:
                try:
                    self.record_fp.flush()
                    self.record_fp.close()
                except Exception:
                    pass
            self.record_fp = open(path, "wb")
            self.record_path = path
            self.record_frames = 0
            self.record_started_at = time.time()
            self.record_error = ""

    def stop_recording(self):
        with self.lock:
            fp = self.record_fp
            self.record_fp = None
            if fp is not None:
                try:
                    fp.flush()
                    fp.close()
                except Exception as e:
                    self.record_error = str(e)
            return {
                "path": self.record_path,
                "frames": self.record_frames,
                "started_at": self.record_started_at,
                "error": self.record_error,
            }

    def recording_status(self):
        with self.lock:
            return {
                "active": self.record_fp is not None,
                "path": self.record_path,
                "frames": self.record_frames,
                "started_at": self.record_started_at,
                "error": self.record_error,
            }

    def snapshot(self):
        with self.lock:
            now = time.perf_counter()
            while self.frame_times and self.frame_times[0] < now - 1.0:
                self.frame_times.popleft()
            return {
                "connected": self.connected,
                "error": self.error,
                "total_frames": self.total_frames,
                "resync_bytes": self.resync_bytes,
                "fps": len(self.frame_times),
                "data": [np.asarray(b, dtype=np.float64) for b in self.buffers],
            }

    def worker(self):
        sock = None
        rx = bytearray()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(3.0)
            sock.connect((HOST, PORT))
            sock.settimeout(1.0)
            with self.lock:
                self.connected = True
                self.error = ""

            while not self.stop_event.is_set():
                try:
                    chunk = sock.recv(8192)
                except socket.timeout:
                    continue

                if not chunk:
                    raise ConnectionError("ESP32关闭TCP连接")

                rx.extend(chunk)

                while True:
                    pos = rx.find(HEADER)
                    if pos < 0:
                        if len(rx) > 1:
                            lost = len(rx) - 1
                            with self.lock:
                                self.resync_bytes += lost
                            del rx[:-1]
                        break

                    if pos > 0:
                        with self.lock:
                            self.resync_bytes += pos
                        del rx[:pos]

                    if len(rx) < FRAME_SIZE:
                        break

                    frame = bytes(rx[:FRAME_SIZE])

                    if frame[50:52] != FOOTER:
                        with self.lock:
                            self.resync_bytes += 1
                        del rx[0]
                        continue

                    vals = []
                    for ch in range(16):
                        i = 2 + ch * 3
                        vals.append(int24_le(frame[i:i + 3]))

                    now = time.perf_counter()

                    with self.lock:
                        for ch, value in enumerate(vals):
                            self.buffers[ch].append(value)
                        self.total_frames += 1
                        self.frame_times.append(now)

                        # Write the exact validated frame. At 250 Hz this is only
                        # ~13 kB/s, so it is much smaller than CSV logging.
                        if self.record_fp is not None:
                            try:
                                self.record_fp.write(frame)
                                self.record_frames += 1
                                if self.record_frames % 250 == 0:
                                    self.record_fp.flush()
                            except Exception as e:
                                self.record_error = str(e)
                                try:
                                    self.record_fp.close()
                                except Exception:
                                    pass
                                self.record_fp = None

                    del rx[:FRAME_SIZE]

        except Exception as e:
            with self.lock:
                self.error = str(e)
        finally:
            with self.lock:
                self.connected = False
                fp = self.record_fp
                self.record_fp = None
                if fp is not None:
                    try:
                        fp.flush()
                        fp.close()
                    except Exception:
                        pass
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass


from eeg_v20_transport import EEGStream, StatusCache as StatusPoller


# ============================================================
# Main application
# ============================================================
class EEGPlatform(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("16CH EEG Platform V14 - Full Platform + Separate Stimulus View")
        self.configure(bg="#f5f7fb")

        # ----------------------------------------------------
        # Adaptive layout for desktop + laptop screens
        # ----------------------------------------------------
        self.update_idletasks()
        self.screen_w = self.winfo_screenwidth()
        self.screen_h = self.winfo_screenheight()
        self.compact_ui = (self.screen_w < 1500 or self.screen_h < 900)

        # On compact laptop screens shrink Tk's logical scaling a little.
        # This changes only the GUI size, not the EEG calculations.
        try:
            current_scale = float(self.tk.call("tk", "scaling"))
            if self.compact_ui and current_scale > 1.15:
                self.tk.call("tk", "scaling", max(1.0, current_scale * 0.82))
        except Exception:
            pass

        win_w = min(1500, max(1050, self.screen_w - 40))
        win_h = min(920, max(680, self.screen_h - 90))
        x = max(0, (self.screen_w - win_w) // 2)
        y = max(0, (self.screen_h - win_h) // 3)
        self.geometry(f"{win_w}x{win_h}+{x}+{y}")
        self.minsize(min(1000, win_w), min(620, win_h))
        try:
            # Windows: use the actual work area, avoiding the taskbar.
            self.state("zoomed")
        except Exception:
            pass

        self.stream = EEGStream()
        self.poller = StatusPoller()
        self.profiles = profile_load_all()

        self.selected_task = "广域脑电"
        self.subject_id = tk.StringVar(value="P001")
        self.subject_name = tk.StringVar(value="")
        self.nz_iz = tk.StringVar(value="36.0")
        self.lpa_rpa = tk.StringVar(value="38.0")
        self.head_circ = tk.StringVar(value="57.0")

        # Manual confirmation only. Lead-off/true impedance is not yet enabled.
        self.ref_confirm_var = tk.BooleanVar(value=False)
        self.rld_confirm_var = tk.BooleanVar(value=False)

        self.conn_text = tk.StringVar(value="设备未连接")
        self.signal_text = tk.StringVar(value="采样 -- Hz｜丢帧 --")
        self.record_text = tk.StringVar(value="离线记录：未开始")
        self.current_page = "task"
        self.current_step = 0
        self.last_env_update = 0.0
        self.quality_lines = []

        self.session_dir = None
        self.session_started_at = None

        # Guided preflight validation state
        self.preflight_window = None
        self.preflight_stage_index = -1
        self.preflight_remaining = 0
        self.preflight_prepare_remaining = 0
        self.preflight_events = []
        self.preflight_scene = "办公室"
        self.preflight_rld_site = "帽上 GND(AFz)"
        self.preflight_note = ""
        self.preflight_status_start = {}
        self.preflight_resync_start = 0
        self.preflight_active = False
        self.preflight_after_id = None
        self.preflight_report = None

        self.setup_style()
        self.build_shell()
        self.show_task_page()
        self.after(100, self.refresh_ui)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # --------------------------------------------------------
    def setup_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        if self.compact_ui:
            base = 9
            title = 15
            sub = 9
            button_pad = (10, 5)
            accent_pad = (12, 6)
        else:
            base = 10
            title = 18
            sub = 10
            button_pad = (14, 8)
            accent_pad = (18, 10)

        style.configure("TButton", font=("Microsoft YaHei", base), padding=button_pad)
        style.configure("Accent.TButton", font=("Microsoft YaHei", base + 1, "bold"), padding=accent_pad)
        style.configure("TLabel", font=("Microsoft YaHei", base))
        style.configure("Title.TLabel", font=("Microsoft YaHei", title, "bold"), background="#f5f7fb")
        style.configure("Sub.TLabel", font=("Microsoft YaHei", sub), background="#f5f7fb", foreground="#5f6368")

    # --------------------------------------------------------
    def build_shell(self):
        px = 10 if self.compact_ui else 24
        py_top = 6 if self.compact_ui else 16

        top = tk.Frame(self, bg="#f5f7fb")
        top.pack(fill="x", padx=px, pady=(py_top, 3))

        left = tk.Frame(top, bg="#f5f7fb")
        left.pack(side="left")
        ttk.Label(left, text="16通道脑电实验平台", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            left,
            text="干电极采集 · 佩戴向导 · 信号质量 · 频谱干扰 · 离线记录",
            style="Sub.TLabel"
        ).pack(anchor="w", pady=(1, 0))

        status = tk.Frame(top, bg="#f5f7fb")
        status.pack(side="right", pady=1)

        tk.Label(
            status, textvariable=self.conn_text,
            bg="#f5f7fb",
            font=("Microsoft YaHei", 8 if self.compact_ui else 10, "bold")
        ).pack(anchor="e")

        tk.Label(
            status, textvariable=self.signal_text,
            bg="#f5f7fb", fg="#5f6368",
            font=("Microsoft YaHei", 8 if self.compact_ui else 9)
        ).pack(anchor="e")

        tk.Label(
            status, textvariable=self.record_text,
            bg="#f5f7fb", fg="#137333",
            font=("Microsoft YaHei", 8 if self.compact_ui else 9, "bold")
        ).pack(anchor="e", pady=(1, 2))

        toolrow = tk.Frame(status, bg="#f5f7fb")
        toolrow.pack(anchor="e")

        ttk.Button(
            toolrow, text="离线预览频谱页",
            command=self.preview_environment_page
        ).pack(side="left", padx=(0, 4))

        ttk.Button(
            toolrow, text="一键开机验收",
            style="Accent.TButton",
            command=self.open_preflight_dialog
        ).pack(side="left", padx=(0, 4))

        ttk.Button(
            toolrow, text="开始离线记录",
            command=self.start_offline_recording
        ).pack(side="left", padx=(0, 4))

        ttk.Button(
            toolrow, text="停止并导出",
            command=self.stop_and_export_session
        ).pack(side="left")

        # Progress bar: now actually clickable.
        # Steps 1/2 can always be revisited; Step 5 can always be opened as PREVIEW.
        # Steps 3/4 keep the experiment-flow checks.
        self.stepbar = tk.Frame(self, bg="#f5f7fb")
        self.stepbar.pack(fill="x", padx=px, pady=(0, 5 if self.compact_ui else 9))
        self.step_labels = []

        step_font = 8 if self.compact_ui else 9
        step_padx = 8 if self.compact_ui else 14
        step_pady = 4 if self.compact_ui else 7

        for i, name in enumerate(STEP_NAMES):
            btn = tk.Button(
                self.stepbar,
                text=name,
                bg="#e8eaed",
                fg="#5f6368",
                activebackground="#dfe3e8",
                activeforeground="#202124",
                relief="flat",
                bd=0,
                cursor="hand2",
                font=("Microsoft YaHei", step_font, "bold"),
                padx=step_padx,
                pady=step_pady,
                command=lambda idx=i: self.on_step_clicked(idx),
            )
            btn.pack(side="left", padx=(0, 5))
            self.step_labels.append(btn)

        tk.Label(
            self.stepbar,
            text="提示：第5步可离线预览；实际诊断仍需连接EEG并满足有效通道条件。",
            bg="#f5f7fb", fg="#777",
            font=("Microsoft YaHei", 8)
        ).pack(side="left", padx=8)

        self.body = tk.Frame(self, bg="#f5f7fb")
        self.body.pack(fill="both", expand=True, padx=px, pady=(0, 6))

    def on_step_clicked(self, idx):
        if idx == 0:
            self.show_task_page()
            return
        if idx == 1:
            self.show_subject_page()
            return
        if idx == 4:
            self.preview_environment_page()
            return

        if idx == 2:
            if not self.validate_subject():
                return
            self.show_wear_page()
            return

        if idx == 3:
            # Keep Step 4 inside the formal flow.
            if self.current_step < 2:
                messagebox.showinfo(
                    "先完成佩戴定位",
                    "正式实验流程中，第4步需要先完成第3步佩戴定位确认。\n"
                    "如果只是想看最后一页，请直接点击“5 频谱 / 干扰”或右上角“离线预览频谱页”。"
                )
                return
            if hasattr(self, "wear_checks") and not all(v.get() for v in self.wear_checks):
                messagebox.showinfo(
                    "佩戴确认未完成",
                    "请先完成第3步的4项定位确认，再进入信号质量检查。"
                )
                return
            self.show_quality_page()

    def preview_environment_page(self):
        # Explicit UI preview. This does NOT mean the experiment has passed
        # signal-quality checks and does not produce a valid interference conclusion.
        self.show_environment_page(preview=True)

    # --------------------------------------------------------
    def set_step(self, idx):
        self.current_step = idx
        for i, lbl in enumerate(self.step_labels):
            if i < idx:
                lbl.configure(bg="#d7f0df", fg="#137333")
            elif i == idx:
                lbl.configure(bg="#1a73e8", fg="white")
            else:
                lbl.configure(bg="#e8eaed", fg="#5f6368")

    def clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()

    # ========================================================
    # Step 1: Task cards
    # ========================================================
    def show_task_page(self):
        self.current_page = "task"
        self.set_step(0)
        self.clear_body()

        wrap = tk.Frame(self.body, bg="#f5f7fb")
        wrap.pack(fill="both", expand=True)

        tk.Label(
            wrap,
            text="选择本次脑电任务",
            bg="#f5f7fb",
            font=("Microsoft YaHei", 16 if self.compact_ui else 22, "bold")
        ).pack(pady=(18 if self.compact_ui else 60, 6))
        tk.Label(
            wrap,
            text="任务决定16通道映射与重点脑区；REF / RLD 公共接法保持一致。",
            bg="#f5f7fb", fg="#5f6368",
            font=("Microsoft YaHei", 9 if self.compact_ui else 11)
        ).pack()

        cards = tk.Frame(wrap, bg="#f5f7fb")
        cards.pack(fill="both", expand=True, pady=16 if self.compact_ui else 36)

        compact_stack = self.compact_ui or self.winfo_screenheight() < 850
        for idx, name in enumerate(TASKS):
            info = TASKS[name]
            card = tk.Frame(
                cards, bg="white",
                highlightthickness=1, highlightbackground="#d9dce1"
            )
            if compact_stack:
                card.pack(fill="x", padx=max(40, self.winfo_screenwidth()//8), pady=7)
            else:
                card.grid(row=0, column=idx, padx=24, sticky="nsew")
                cards.grid_columnconfigure(idx, weight=1)

            inner = tk.Frame(card, bg="white")
            inner.pack(fill="both", expand=True, padx=20 if compact_stack else 28, pady=14 if compact_stack else 24)
            tk.Label(
                inner, text=name, bg="white",
                font=("Microsoft YaHei", 15 if compact_stack else 20, "bold")
            ).pack(pady=(2, 3))
            tk.Label(
                inner, text=info["subtitle"], bg="white", fg="#1a73e8",
                font=("Microsoft YaHei", 9 if compact_stack else 11, "bold")
            ).pack()
            tk.Label(
                inner, text=info["desc"], bg="white", fg="#5f6368",
                wraplength=520 if compact_stack else 360,
                justify="center", font=("Microsoft YaHei", 9 if compact_stack else 10)
            ).pack(pady=10 if compact_stack else 18)

            ref_line = (
                "公共电极：耳夹 → PCB REF；帽上 GND(AFz) → PCB RLD。"
            )
            tk.Label(
                inner, text=ref_line, bg="#eef5ff", fg="#294e7a",
                wraplength=520 if compact_stack else 340,
                justify="center", font=("Microsoft YaHei", 8)
            ).pack(fill="x", pady=(0, 8))

            ttk.Button(
                inner, text="选择此任务", style="Accent.TButton",
                command=lambda n=name: self.choose_task(n)
            ).pack(pady=(2, 0))

    def choose_task(self, name):
        self.selected_task = name
        self.ref_confirm_var.set(False)
        self.rld_confirm_var.set(False)
        self.show_subject_page()

    # ========================================================
    # Step 2: Subject
    # ========================================================
    def show_subject_page(self):
        self.current_page = "subject"
        self.set_step(1)
        self.clear_body()

        # Fixed outer shell; only the content scrolls.
        # The navigation buttons remain visible at the bottom on 1366x768 laptops.
        shell = tk.Frame(
            self.body, bg="white",
            highlightthickness=1, highlightbackground="#d9dce1"
        )
        shell.pack(fill="both", expand=True, padx=4 if self.compact_ui else 40, pady=4 if self.compact_ui else 14)

        header = tk.Frame(shell, bg="white")
        header.pack(fill="x", padx=12, pady=(8 if self.compact_ui else 18, 5))
        tk.Label(
            header, text="受试者与头部测量",
            bg="white",
            font=("Microsoft YaHei", 15 if self.compact_ui else 19, "bold")
        ).pack()
        tk.Label(
            header, text=f"当前任务：{self.selected_task}",
            bg="white", fg="#1a73e8",
            font=("Microsoft YaHei", 9 if self.compact_ui else 11, "bold")
        ).pack(pady=(2, 0))

        nav = tk.Frame(shell, bg="white")
        nav.pack(side="bottom", fill="x", padx=12, pady=(6, 8))
        nav_inner = tk.Frame(nav, bg="white")
        nav_inner.pack()
        ttk.Button(nav_inner, text="← 返回任务", command=self.show_task_page).pack(side="left", padx=6)
        ttk.Button(
            nav_inner, text="保存并进入佩戴指导 →",
            style="Accent.TButton",
            command=self.subject_continue
        ).pack(side="left", padx=6)

        # Scrollable center area.
        scroll_wrap = tk.Frame(shell, bg="white")
        scroll_wrap.pack(fill="both", expand=True, padx=8, pady=2)

        sc = tk.Canvas(scroll_wrap, bg="white", highlightthickness=0)
        sb = ttk.Scrollbar(scroll_wrap, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        sc.pack(side="left", fill="both", expand=True)

        content = tk.Frame(sc, bg="white")
        window_id = sc.create_window((0, 0), window=content, anchor="nw")

        def sync_scrollregion(_=None):
            sc.configure(scrollregion=sc.bbox("all"))

        def sync_width(event):
            sc.itemconfigure(window_id, width=event.width)

        content.bind("<Configure>", sync_scrollregion)
        sc.bind("<Configure>", sync_width)

        from eeg_v20_ui_support import install_scrolling
        install_scrolling(self,sc)

        # On short laptop screens, use a single-column form/guide stack.
        compact_stack = self.compact_ui or self.winfo_screenheight() < 850

        if compact_stack:
            content.grid_columnconfigure(0, weight=1)
            form = tk.Frame(content, bg="white")
            form.grid(row=0, column=0, sticky="ew", padx=18, pady=(8, 6))
            guide = tk.Frame(
                content, bg="#f8f9fa",
                highlightthickness=1, highlightbackground="#e0e3e7"
            )
            guide.grid(row=1, column=0, sticky="ew", padx=18, pady=(6, 14))
        else:
            content.grid_columnconfigure(0, weight=5)
            content.grid_columnconfigure(1, weight=7)
            form = tk.Frame(content, bg="white")
            form.grid(row=0, column=0, sticky="new", padx=(20, 14), pady=8)
            guide = tk.Frame(
                content, bg="#f8f9fa",
                highlightthickness=1, highlightbackground="#e0e3e7"
            )
            guide.grid(row=0, column=1, sticky="new", padx=(14, 20), pady=8)

        # ---------------- subject form ----------------
        existing = self.profile_display_values()
        self.profile_combo_var = tk.StringVar(
            value=self.profile_display_label(self.subject_id.get())
        )

        tk.Label(
            form, text="选择已保存受试者",
            bg="white", font=("Microsoft YaHei", 9)
        ).grid(row=0, column=0, sticky="e", padx=8, pady=5)

        combo = ttk.Combobox(
            form, textvariable=self.profile_combo_var,
            values=existing, width=24, state="readonly"
        )
        combo.grid(row=0, column=1, sticky="ew", pady=5)

        btns = tk.Frame(form, bg="white")
        btns.grid(row=0, column=2, sticky="w", padx=6)
        ttk.Button(btns, text="加载", command=self.load_selected_profile).pack(side="left", padx=(0, 4))
        ttk.Button(btns, text="新建", command=self.new_subject).pack(side="left")

        form.grid_columnconfigure(1, weight=1)

        fields = [
            ("受试者编号", self.subject_id, "", "唯一编号，例如 P001、P002。"),
            ("显示名称 / 备注", self.subject_name, "", "用于现场辨认；不建议强制填写真实姓名。"),
            ("Nz → Iz", self.nz_iz, "cm", "鼻根点 → 枕外隆凸，软尺贴头皮走正中弧。"),
            ("LPA → RPA", self.lpa_rpa, "cm", "左耳前点 → 右耳前点，软尺跨头顶。"),
            ("头围", self.head_circ, "cm", "水平绕头一周，用于帽体尺寸和重复佩戴记录。"),
        ]

        row = 1
        for label, var, unit, hint in fields:
            tk.Label(
                form, text=label, bg="white",
                font=("Microsoft YaHei", 9, "bold" if "→" in label else "normal")
            ).grid(row=row, column=0, sticky="e", padx=8, pady=(6, 1))
            ttk.Entry(form, textvariable=var, width=22).grid(row=row, column=1, sticky="ew", pady=(6, 1))
            tk.Label(form, text=unit, bg="white", fg="#5f6368").grid(row=row, column=2, sticky="w", padx=5)
            row += 1
            tk.Label(
                form, text=hint, bg="white", fg="#777",
                font=("Microsoft YaHei", 8),
                justify="left", wraplength=440
            ).grid(row=row, column=0, columnspan=3, sticky="w", padx=18, pady=(0, 2))
            row += 1

        mini = tk.Frame(
            form, bg="#eef5ff",
            highlightthickness=1, highlightbackground="#c9daf8"
        )
        mini.grid(row=row, column=0, columnspan=3, sticky="ew", padx=8, pady=(8, 0))
        tk.Label(
            mini, text="推荐测量顺序",
            bg="#eef5ff", fg="#294e7a",
            font=("Microsoft YaHei", 9, "bold")
        ).pack(anchor="w", padx=10, pady=(6, 2))
        tk.Label(
            mini,
            text="① 找 Nz / Iz / LPA / RPA → ② 量 Nz-Iz → ③ 量 LPA-RPA → ④ 量头围",
            bg="#eef5ff", fg="#294e7a",
            justify="left", wraplength=520,
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=10, pady=(0, 6))

        # ---------------- measurement guide ----------------
        tk.Label(
            guide, text="四个基准点与测量方法",
            bg="#f8f9fa",
            font=("Microsoft YaHei", 11, "bold")
        ).pack(anchor="w", padx=14, pady=(10, 6))

        help_text = tk.Text(
            guide, wrap="word",
            bg="#f8f9fa", relief="flat", borderwidth=0,
            font=("Microsoft YaHei", 8 if compact_stack else 9),
            padx=10, pady=6,
            height=18 if compact_stack else 24
        )
        help_text.pack(fill="both", expand=True, padx=8, pady=(0, 5))

        help_text.tag_configure("term", foreground="#1a73e8", font=("Microsoft YaHei", 9, "bold"))
        help_text.tag_configure("cn", foreground="#202124", font=("Microsoft YaHei", 9, "bold"))
        help_text.tag_configure("body", foreground="#3c4043", spacing1=1, spacing3=4)
        help_text.tag_configure("note", foreground="#5f6368", font=("Microsoft YaHei", 8))

        blocks = [
            ("Nz", "Nasion", "鼻根点", "鼻梁与额头交界处的正中点。"),
            ("Iz", "Inion", "枕外隆凸", "后脑正中最明显的骨性凸起。"),
            ("LPA", "Left preauricular point", "左耳前点", "左耳屏/耳道开口前方的凹陷附近；不是耳垂。"),
            ("RPA", "Right preauricular point", "右耳前点", "右耳屏/耳道开口前方的凹陷附近，与LPA左右对称。"),
        ]
        for abbr, eng, cn, body in blocks:
            help_text.insert("end", f"{abbr}  ", "term")
            help_text.insert("end", f"{eng}  ", "body")
            help_text.insert("end", f"｜{cn}\n", "cn")
            help_text.insert("end", f"{body}\n\n", "body")

        help_text.insert("end", "Nz → Iz：", "cn")
        help_text.insert("end", "软尺贴头皮沿正中线从Nz跨头顶到Iz；记录头皮弧长。\n\n", "body")
        help_text.insert("end", "LPA → RPA：", "cn")
        help_text.insert("end", "软尺贴头皮从左耳前点跨头顶到右耳前点；Cz是两条50%弧的交点。\n\n", "body")
        help_text.insert("end", "头围：", "cn")
        help_text.insert("end", "软尺水平绕头一周，用于帽体尺寸与重复佩戴。\n\n", "body")
        help_text.insert(
            "end",
            "提示：下一步会把这些参数转成实际电极定位，不需要在本页记住全部10-20规则。",
            "note"
        )
        help_text.configure(state="disabled")

        tk.Label(
            guide,
            text=f"受试者资料保存位置：{PROFILE_FILE}",
            bg="#f8f9fa", fg="#137333",
            justify="left", wraplength=600,
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=14, pady=(2, 8))

        tk.Label(
            content,
            text="小屏幕提示：本页可用鼠标滚轮上下滚动；底部“保存并进入佩戴指导”按钮始终固定可见。",
            bg="white", fg="#777",
            font=("Microsoft YaHei", 8)
        ).grid(
            row=2 if compact_stack else 1,
            column=0,
            columnspan=2 if not compact_stack else 1,
            pady=(0, 10)
        )

    def profile_display_label(self, sid):
        sid = (sid or "").strip()
        if not sid:
            return ""
        p = self.profiles.get(sid, {})
        name = str(p.get("display_name", "")).strip()
        return f"{sid}｜{name}" if name else sid

    def profile_display_values(self):
        return [self.profile_display_label(sid) for sid in sorted(self.profiles.keys())]

    def parse_profile_sid(self, label):
        return (label or "").split("｜", 1)[0].strip()

    def new_subject(self):
        nums = []
        for sid in self.profiles.keys():
            if sid.startswith("P") and sid[1:].isdigit():
                nums.append(int(sid[1:]))
        next_id = (max(nums) + 1) if nums else 1
        sid = f"P{next_id:03d}"
        self.subject_id.set(sid)
        self.subject_name.set("")
        self.nz_iz.set("")
        self.lpa_rpa.set("")
        self.head_circ.set("")
        self.profile_combo_var.set("")
        messagebox.showinfo("新建受试者", f"已创建新的空白受试者编号：{sid}\n请填写显示名称和三项头部测量后保存。")

    def load_selected_profile(self):
        sid = self.parse_profile_sid(self.profile_combo_var.get())
        p = self.profiles.get(sid)
        if not p:
            messagebox.showwarning("未找到", "没有找到该受试者记录。")
            return
        self.subject_id.set(sid)
        self.subject_name.set(str(p.get("display_name", "")))
        self.nz_iz.set(str(p.get("nz_iz", 36.0)))
        self.lpa_rpa.set(str(p.get("lpa_rpa", 38.0)))
        self.head_circ.set(str(p.get("head_circ", 57.0)))
        if p.get("task") in TASKS:
            self.selected_task = p["task"]

    def validate_subject(self):
        sid = self.subject_id.get().strip()
        if not sid:
            messagebox.showerror("参数错误", "请填写受试者ID。")
            return False
        try:
            nz = float(self.nz_iz.get())
            lr = float(self.lpa_rpa.get())
            hc = float(self.head_circ.get())
        except ValueError:
            messagebox.showerror("参数错误", "Nz-Iz、LPA-RPA和头围必须为数字。")
            return False
        if min(nz, lr, hc) <= 0:
            messagebox.showerror("参数错误", "头部测量值必须大于0。")
            return False
        return True

    def subject_continue(self):
        if not self.validate_subject():
            return
        sid = self.subject_id.get().strip()
        self.profiles[sid] = {
            "display_name": self.subject_name.get().strip(),
            "nz_iz": float(self.nz_iz.get()),
            "lpa_rpa": float(self.lpa_rpa.get()),
            "head_circ": float(self.head_circ.get()),
            "task": self.selected_task,
        }
        profile_save_all(self.profiles)
        self.profile_combo_var.set(self.profile_display_label(sid))
        self.show_wear_page()

    # ========================================================
    # Step 3: Wear guide (locked)
    # ========================================================
    def show_wear_page(self):
        self.current_page = "wear"
        self.set_step(2)
        self.clear_body()

        # v1.1：佩戴页改成“少量关键锚点 + 单电极逐点导航”，
        # 不再一次堆满16个点的长说明。
        split = tk.PanedWindow(
            self.body, orient="horizontal", bg="#f5f7fb",
            sashwidth=5, relief="flat"
        )
        split.pack(fill="both", expand=True)

        left = tk.Frame(
            split, bg="white",
            highlightthickness=1, highlightbackground="#d9dce1"
        )
        right = tk.Frame(
            split, bg="white",
            highlightthickness=1, highlightbackground="#d9dce1"
        )
        split.add(left, stretch="always", minsize=400 if self.compact_ui else 580)
        split.add(right, stretch="always", minsize=340 if self.compact_ui else 450)

        # ---------------- 左侧：只保留真正需要看的头图 ----------------
        tk.Label(
            left,
            text=f"{self.selected_task} · 佩戴定位",
            bg="white",
            font=("Microsoft YaHei", 17, "bold")
        ).pack(pady=(14, 3))

        tk.Label(
            left,
            text="先把脑电帽整体对准，再逐个核对当前16个采集点。蓝色外圈 = 当前正在定位的电极。",
            bg="white", fg="#5f6368",
            font=("Microsoft YaHei", 9)
        ).pack(pady=(0, 3))

        diagram=tk.Frame(left,bg="white");diagram.pack(fill="both",expand=True)
        self.wear_canvas = tk.Canvas(diagram,bg="white",highlightthickness=0)
        diagram_bar=ttk.Scrollbar(diagram,orient="vertical",command=self.wear_canvas.yview)
        diagram_bar.pack(side="right",fill="y")
        self.wear_canvas.configure(yscrollcommand=diagram_bar.set)
        self.wear_canvas.pack(side="left",fill="both",expand=True,padx=8,pady=4)
        from eeg_v20_ui_support import install_scrolling
        install_scrolling(self,self.wear_canvas)
        self.wear_canvas.bind("<Configure>", lambda e: self.draw_montage())

        # ---------------- 右侧：滚动 ----------------
        outer_canvas = tk.Canvas(right, bg="white", highlightthickness=0)
        scrollbar = ttk.Scrollbar(right, orient="vertical", command=outer_canvas.yview)
        scroll = tk.Frame(outer_canvas, bg="white")
        scroll.bind(
            "<Configure>",
            lambda e: outer_canvas.configure(scrollregion=outer_canvas.bbox("all"))
        )
        win = outer_canvas.create_window((0, 0), window=scroll, anchor="nw")
        outer_canvas.bind(
            "<Configure>",
            lambda e: outer_canvas.itemconfigure(win, width=e.width)
        )
        outer_canvas.configure(yscrollcommand=scrollbar.set)
        install_scrolling(self,outer_canvas)
        outer_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # ====================================================
        # 1. 三个关键步骤
        # ====================================================
        keybox = tk.Frame(
            scroll, bg="#eef5ff",
            highlightthickness=1, highlightbackground="#c9daf8"
        )
        keybox.pack(fill="x", padx=14, pady=(14, 7))

        tk.Label(
            keybox, text="先完成 3 个关键定位",
            bg="#eef5ff", fg="#153e75",
            font=("Microsoft YaHei", 11, "bold")
        ).pack(anchor="w", padx=12, pady=(9, 4))

        nz = float(self.nz_iz.get())
        lr = float(self.lpa_rpa.get())

        key_text = (
            f"① 前额中心：从 Nz 沿头皮正中向后量 10% = {nz*0.10:.2f} cm，标记 Fpz。\n"
            "   戴帽时让 Fp1 与 Fp2 的中点对准这个位置。\n\n"
            f"② 头顶中心：Cz = Nz→Iz 的 50%（{nz*0.50:.2f} cm）"
            f"与 LPA→RPA 的 50%（{lr*0.50:.2f} cm）交点。\n\n"
            f"③ 左右中央弧：T7/C3/Cz/C4/T8 = 10/30/50/70/90%。"
        )
        tk.Label(
            keybox, text=key_text,
            bg="#eef5ff", fg="#294e7a",
            justify="left", wraplength=500,
            font=("Microsoft YaHei", 9)
        ).pack(fill="x", padx=12, pady=(0, 9))

        # ====================================================
        # 2. 单电极逐点导航
        # ====================================================
        navbox = tk.Frame(
            scroll, bg="#fffdf5",
            highlightthickness=1, highlightbackground="#eadca6"
        )
        navbox.pack(fill="x", padx=14, pady=7)

        tk.Label(
            navbox, text="逐点定位",
            bg="#fffdf5",
            font=("Microsoft YaHei", 11, "bold")
        ).pack(anchor="w", padx=12, pady=(9, 5))

        names = TASKS[self.selected_task]["channels"]
        options = [f"CH{i:02d}  {name}" for i, name in enumerate(names)]

        if not hasattr(self, "wear_target_var"):
            self.wear_target_var = tk.StringVar(value=options[0])
        elif self.wear_target_var.get() not in options:
            self.wear_target_var.set(options[0])

        row = tk.Frame(navbox, bg="#fffdf5")
        row.pack(fill="x", padx=12, pady=(0, 5))

        ttk.Button(
            row, text="← 上一个",
            command=lambda: self.move_wear_target(-1)
        ).pack(side="left")

        combo = ttk.Combobox(
            row, textvariable=self.wear_target_var,
            values=options, state="readonly", width=19
        )
        combo.pack(side="left", padx=8)
        combo.bind("<<ComboboxSelected>>", lambda e: self.on_wear_target_changed())

        ttk.Button(
            row, text="下一个 →",
            command=lambda: self.move_wear_target(1)
        ).pack(side="left")

        self.wear_target_title = tk.Label(
            navbox, text="",
            bg="#fffdf5", fg="#202124",
            font=("Microsoft YaHei", 11, "bold")
        )
        self.wear_target_title.pack(anchor="w", padx=12, pady=(7, 2))

        self.wear_target_mode = tk.Label(
            navbox, text="",
            bg="#fffdf5", fg="#b06000",
            font=("Microsoft YaHei", 9, "bold")
        )
        self.wear_target_mode.pack(anchor="w", padx=12, pady=(0, 3))

        self.wear_target_text = tk.Text(
            navbox, height=9, wrap="word",
            bg="#fffdf5", relief="flat", borderwidth=0,
            font=("Microsoft YaHei", 9),
            padx=4, pady=3
        )
        self.wear_target_text.pack(fill="x", padx=8, pady=(0, 8))
        self.wear_target_text.configure(state="disabled")

        # ====================================================
        # 3. 当前任务CH映射：只做快速核对，不重复长解释
        # ====================================================
        mapbox = tk.Frame(
            scroll, bg="#f8f9fa",
            highlightthickness=1, highlightbackground="#e0e3e7"
        )
        mapbox.pack(fill="x", padx=14, pady=7)

        tk.Label(
            mapbox, text="当前16通道映射",
            bg="#f8f9fa",
            font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor="w", padx=12, pady=(8, 4))

        left_map = "   ".join(
            f"CH{i:02d} {names[i]}" for i in range(0, 8)
        )
        right_map = "   ".join(
            f"CH{i:02d} {names[i]}" for i in range(8, 16)
        )
        tk.Label(
            mapbox,
            text=left_map + "\n" + right_map,
            bg="#f8f9fa", fg="#3c4043",
            justify="left", wraplength=500,
            font=("Consolas", 8)
        ).pack(fill="x", padx=12, pady=(0, 8))

        # ====================================================
        # 4. REF / RLD + cable management
        # ====================================================
        refbox = tk.Frame(
            scroll, bg="#eef5ff",
            highlightthickness=1, highlightbackground="#c9daf8"
        )
        refbox.pack(fill="x", padx=14, pady=7)
        tk.Label(
            refbox, text="公共参考 / 驱动接线（两个任务都一样）",
            bg="#eef5ff", fg="#153e75",
            font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor="w", padx=12, pady=(8, 4))
        tk.Label(
            refbox,
            text=(
                "① " + REFERENCE_WIRING["ref"] + "\n"
                "② " + REFERENCE_WIRING["rld"] + "\n"
                "③ " + REFERENCE_WIRING["warning"]
            ),
            bg="#eef5ff", fg="#294e7a",
            justify="left", wraplength=500,
            font=("Microsoft YaHei", 8 if self.compact_ui else 9)
        ).pack(fill="x", padx=12, pady=(0, 5))
        ttk.Button(
            refbox, text="查看线束整理原则",
            command=self.show_cable_help
        ).pack(anchor="w", padx=12, pady=(0, 8))

        # ====================================================
        # 5. 关键确认
        # ====================================================
        confirm = tk.Frame(scroll, bg="white")
        confirm.pack(fill="x", padx=14, pady=8)

        tk.Label(
            confirm, text="定位完成确认",
            bg="white",
            font=("Microsoft YaHei", 11, "bold")
        ).pack(anchor="w", pady=(0, 5))

        self._restore_wear_state()
        self.wear_check_buttons = []

        check_texts = [
            "已确认 Nz / Iz / LPA / RPA 四个基准点",
            "已确认 Fpz、Cz 与两条主测量弧位置",
            "已逐个核对当前任务 CH0~CH15 的帽体孔位",
            "已确认 REF / RLD 接线规则（实际连接在下一步完成）",
        ]

        for idx, (var, text) in enumerate(zip(self.wear_checks, check_texts)):
            row = tk.Frame(confirm, bg="white")
            row.pack(fill="x", anchor="w", pady=2)
            btn = tk.Button(
                row, text="☐", width=2,
                relief="flat", bd=0,
                bg="white", fg="#5f6368",
                activebackground="white",
                font=("Segoe UI Symbol", 14, "bold"),
                command=lambda i=idx: self.toggle_wear_check(i)
            )
            btn.pack(side="left", padx=(0, 5))
            tk.Label(
                row, text=text,
                bg="white", fg="#202124",
                font=("Microsoft YaHei", 9),
                justify="left", wraplength=470
            ).pack(side="left", anchor="w")
            self.wear_check_buttons.append(btn)

        tk.Label(
            scroll,
            text=(
                "说明：只有主轴上的部分点能由 Nz-Iz / LPA-RPA 直接算出厘米位置。"
                "Fp1/Fp2、F3/F4、FC/CP 等侧向点在标准脑电帽上应以帽体预标10-20/10-10孔位为准；"
                "平台不会用“头围×某个百分比”伪造一个并不可靠的厘米值。"
            ),
            bg="white", fg="#5f6368",
            justify="left", wraplength=500,
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=14, pady=(2, 7))

        bottom = tk.Frame(scroll, bg="white")
        bottom.pack(fill="x", padx=14, pady=(4, 16))
        ttk.Button(
            bottom, text="← 返回受试者",
            command=self.show_subject_page
        ).pack(side="left")
        self.wear_continue_btn = ttk.Button(
            bottom,
            text="完成定位，进入设备 / 信号检查 →",
            style="Accent.TButton",
            command=self.show_quality_page,
            state="disabled"
        )
        self.wear_continue_btn.pack(side="right")

        self.update_wear_target_detail()
        self.update_wear_continue()
        for i,v in enumerate(self.wear_checks):
            self.wear_check_buttons[i].configure(text="☑" if v.get() else "☐",fg="#137333" if v.get() else "#5f6368")
        ttk.Button(bottom,text="保存佩戴确认",command=self.save_wear_state).pack(side="left",padx=8)
        ttk.Button(bottom,text="重新佩戴",command=self.reset_wear_state).pack(side="left",padx=4)
        self.after(100, self.draw_montage)

    def show_cable_help(self):
        win = tk.Toplevel(self)
        win.title("脑电线束整理原则")
        try:
            win.state("zoomed" if self.compact_ui else "normal")
        except Exception:
            pass
        win.geometry("760x520")
        textw = tk.Text(
            win, wrap="word", font=("Microsoft YaHei", 10),
            padx=18, pady=16
        )
        textw.pack(fill="both", expand=True)
        content = (
            "线束可以整理，但不要把‘所有东西’都绑成一束。\n\n"
            "推荐做法\n"
            "1. 16路EEG输入线可以用柔软网管/螺旋管做松散整理，束线本身还能减少线缆摆动造成的运动伪迹。\n"
            "2. 如果条件允许，按左/右或4路一组分成2~4小束，比16路长距离紧贴并行更稳妥。\n"
            "3. 不要把EEG线束和USB、电池电源线、充电线、显示器电源、适配器线、ESP32天线附近的线一起扎。\n"
            "4. RLD是主动驱动/偏置线，板端最后一段尽量不要和16路高阻输入紧贴并行；REF可以随输入束走，但也要避免电源/数字线。\n"
            "5. 多余线不要绕成很大的线圈，采用松散S形回折并固定；避免测试中线束晃动、拉扯电极。\n"
            "6. 正式A/B干扰实验时，线束走向、板子位置、受试者姿势、REF/RLD位置都保持一致，否则环境比较会混入布线变量。\n\n"
            "第一次测试建议\n"
            "只用电池给EEG板供电；PC通过AP/Wi-Fi收数据；不要边采集边USB连接板子。"
        )
        textw.insert("1.0", content)
        textw.configure(state="disabled")

    def toggle_wear_check(self, idx):
        new_value = not self.wear_checks[idx].get()
        self.wear_checks[idx].set(new_value)
        self.wear_check_buttons[idx].configure(
            text="☑" if new_value else "☐",
            fg="#137333" if new_value else "#5f6368"
        )
        self.update_wear_continue()
        self.save_wear_state()

    def update_wear_continue(self):
        ok = all(v.get() for v in self.wear_checks)
        self.wear_continue_btn.configure(
            state="normal" if ok else "disabled"
        )

    def current_wear_target(self):
        label = self.wear_target_var.get().strip()
        if not label:
            return TASKS[self.selected_task]["channels"][0]
        parts = label.split()
        return parts[-1]

    def move_wear_target(self, delta):
        names = TASKS[self.selected_task]["channels"]
        current = self.current_wear_target()
        try:
            idx = names.index(current)
        except ValueError:
            idx = 0
        idx = (idx + delta) % len(names)
        self.wear_target_var.set(f"CH{idx:02d}  {names[idx]}")
        self.on_wear_target_changed()

    def on_wear_target_changed(self):
        self.update_wear_target_detail()
        self.draw_montage()

    def wear_target_guide(self, name):
        nz = float(self.nz_iz.get())
        lr = float(self.lpa_rpa.get())

        # 直接由当前两条主弧可量化的位置
        direct = {
            "Fz": (
                "直接测量",
                f"从 Nz 沿头皮正中线向后累计 Nz→Iz 的 30%：{nz*0.30:.2f} cm。"
                "该点就在头部正中线上。"
            ),
            "Cz": (
                "直接测量",
                f"先在 Nz→Iz 上取 50%：{nz*0.50:.2f} cm；"
                f"再在 LPA→RPA 上取 50%：{lr*0.50:.2f} cm。"
                "两条弧线的交点就是 Cz。"
            ),
            "Pz": (
                "直接测量",
                f"从 Nz 沿头皮正中线累计 70%：{nz*0.70:.2f} cm。"
            ),
            "Oz": (
                "直接测量",
                f"从 Nz 沿头皮正中线累计 90%：{nz*0.90:.2f} cm，"
                f"也就是距 Iz 约 {nz*0.10:.2f} cm。"
            ),
            "T7": (
                "直接测量",
                f"从 LPA 沿头皮跨头顶向 RPA 测量，累计 10%：{lr*0.10:.2f} cm。"
            ),
            "C3": (
                "直接测量",
                f"从 LPA 沿中央弧累计 30%：{lr*0.30:.2f} cm。"
            ),
            "C4": (
                "直接测量",
                f"从 LPA 沿中央弧累计 70%：{lr*0.70:.2f} cm；"
                f"等价于从 RPA 向左量 30%：{lr*0.30:.2f} cm。"
            ),
            "T8": (
                "直接测量",
                f"从 LPA 沿中央弧累计 90%：{lr*0.90:.2f} cm；"
                f"等价于距 RPA 10%：{lr*0.10:.2f} cm。"
            ),
            "FCz": (
                "10-10正中插值",
                f"在 Fz 与 Cz 之间的正中线上，约对应 Nz→Iz 的 40%：{nz*0.40:.2f} cm。"
            ),
            "CPz": (
                "10-10正中插值",
                f"在 Cz 与 Pz 之间的正中线上，约对应 Nz→Iz 的 60%：{nz*0.60:.2f} cm。"
            ),
        }

        if name in direct:
            return direct[name]

        # 需要先把脑电帽整体对准后，再用帽体预标孔位
        if name in ("Fp1", "Fp2"):
            side = "左" if name == "Fp1" else "右"
            return (
                "帽体定位（推荐）",
                f"先标记 Fpz：从 Nz 沿正中线向后 10% = {nz*0.10:.2f} cm。"
                f"戴标准10-20脑电帽时，让 Fp1 与 Fp2 的中点对准 Fpz；"
                f"{name} 就是前额最前一行的{side}侧预标孔位。"
                "这比直接拿“普通头围”横向乘百分比更可靠，因为你记录的头围主要用于帽体尺寸，"
                "不一定等同于10-20构造所需的头皮周线。"
            )

        if name in ("O1", "O2"):
            side = "左" if name == "O1" else "右"
            return (
                "帽体定位（推荐）",
                f"先标记 Oz：Nz→Iz 的 90% = {nz*0.90:.2f} cm（距 Iz 约 {nz*0.10:.2f} cm）。"
                f"再使用标准帽上 Oz 两侧的{side}枕区 {name} 预标孔位；"
                "保持 O1/O2 左右对称。"
            )

        relational = {
            "F7": "先定 Fpz/Fz 与 T7；F7 是左额区最外侧的10-20预标点，位于前额行靠左颞侧。",
            "F8": "先定 Fpz/Fz 与 T8；F8 是右额区最外侧的10-20预标点，位于前额行靠右颞侧。",
            "F3": "先定 Fz、F7 与 C3。F3 位于额区左内侧；标准帽上直接使用 F3 预标孔位，并核对左右对称。",
            "F4": "先定 Fz、F8 与 C4。F4 位于额区右内侧；标准帽上直接使用 F4 预标孔位，并核对左右对称。",
            "FC3": "先定 F3 与 C3；FC3 位于两者之间的额-中央行，使用10-10帽上的 FC3 预标孔位。",
            "FC4": "先定 F4 与 C4；FC4 位于两者之间的额-中央行，使用10-10帽上的 FC4 预标孔位。",
            "CP3": "先定 C3 与 P3；CP3 位于两者之间的中央-顶行，使用10-10帽上的 CP3 预标孔位。",
            "CP4": "先定 C4 与 P4；CP4 位于两者之间的中央-顶行，使用10-10帽上的 CP4 预标孔位。",
            "P3": "先定 Pz、C3 与 O1；P3 是左顶区点，使用标准帽 P3 预标孔位并检查与 P4 左右对称。",
            "P4": "先定 Pz、C4 与 O2；P4 是右顶区点，使用标准帽 P4 预标孔位并检查与 P3 左右对称。",
        }

        return (
            "帽体网格定位",
            relational.get(
                name,
                "先完成 Fpz、Cz 与左右中央弧定位，再按标准10-20/10-10脑电帽的预标孔位核对。"
            )
        )

    def update_wear_target_detail(self):
        if not hasattr(self, "wear_target_text"):
            return

        name = self.current_wear_target()
        names = TASKS[self.selected_task]["channels"]
        try:
            ch = names.index(name)
        except ValueError:
            ch = 0

        mode, body = self.wear_target_guide(name)

        self.wear_target_title.configure(
            text=f"CH{ch:02d} · {name}"
        )
        self.wear_target_mode.configure(
            text=f"定位方式：{mode}"
        )

        text = (
            body
            + "\n\n"
            + f"名称含义：{self.electrode_name_meaning(name)}"
            + "\n"
            + "完成后：看左侧蓝色外圈是否与帽体该孔位一致，再切到下一个通道。"
        )

        self.wear_target_text.configure(state="normal")
        self.wear_target_text.delete("1.0", "end")
        self.wear_target_text.insert("1.0", text)
        self.wear_target_text.configure(state="disabled")

    def electrode_name_meaning(self, name):
        if name.startswith("Fp"):
            area = "额极/前额最前方"
        elif name.startswith("FC"):
            area = "额-中央区"
        elif name.startswith("CP"):
            area = "中央-顶区"
        elif name.startswith("F"):
            area = "额区"
        elif name.startswith("C"):
            area = "中央区"
        elif name.startswith("P"):
            area = "顶区"
        elif name.startswith("O"):
            area = "枕区"
        elif name.startswith("T"):
            area = "颞区"
        else:
            area = "标准脑电点位"

        if name.endswith("z"):
            side = "正中线"
        else:
            digits = "".join(ch for ch in name if ch.isdigit())
            if digits:
                side = "左侧" if int(digits) % 2 else "右侧"
            else:
                side = ""
        return f"{area}，{side}" if side else area

    def draw_montage(self):
        if not hasattr(self, "wear_canvas") or not self.wear_canvas.winfo_exists():
            return

        c = self.wear_canvas
        c.delete("all")

        w = max(c.winfo_width(), 400)
        h = max(c.winfo_height(), 540)
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.38

        def xy(name):
            nx, ny = POS[name]
            return cx + nx * r, cy + ny * r

        # 头部轮廓
        c.create_oval(
            cx-r, cy-r, cx+r, cy+r,
            width=2, outline="#202124", fill="#fffaf3"
        )
        c.create_polygon(
            cx-18, cy-r+3, cx+18, cy-r+3, cx, cy-r-30,
            outline="#555", fill="#f5ddc5"
        )
        c.create_oval(cx-r-18, cy-28, cx-r+5, cy+28, outline="#777")
        c.create_oval(cx+r-5, cy-28, cx+r+18, cy+28, outline="#777")

        # 两条主轴
        c.create_line(
            cx, cy-r, cx, cy+r,
            dash=(6, 4), width=2, fill="#6b7280"
        )
        c.create_line(
            cx-r, cy, cx+r, cy,
            dash=(6, 4), width=2, fill="#6b7280"
        )

        # 四个解剖基准点
        c.create_text(
            cx, cy-r-44,
            text="Nz\n鼻根点",
            fill="#b3261e",
            font=("Microsoft YaHei", 9, "bold")
        )
        c.create_text(
            cx, cy+r+34,
            text="Iz\n枕外隆凸",
            fill="#137333",
            font=("Microsoft YaHei", 9, "bold")
        )
        c.create_text(
            cx-r-42, cy,
            text="LPA\n左耳前点",
            fill="#1a73e8",
            font=("Microsoft YaHei", 8, "bold"),
            justify="center"
        )
        c.create_text(
            cx+r+42, cy,
            text="RPA\n右耳前点",
            fill="#1a73e8",
            font=("Microsoft YaHei", 8, "bold"),
            justify="center"
        )

        selected_names = TASKS[self.selected_task]["channels"]
        selected = set(selected_names)
        target = self.current_wear_target()

        # Fpz：只作为前额帽体对准锚点，不是当前采集通道
        fpz_x, fpz_y = cx, cy - 0.86*r
        c.create_oval(
            fpz_x-4, fpz_y-4, fpz_x+4, fpz_y+4,
            fill="#6b7280", outline=""
        )
        c.create_text(
            fpz_x+8, fpz_y,
            text="Fpz 10%（帽体前额中心锚点）",
            anchor="w",
            fill="#6b7280",
            font=("Microsoft YaHei", 7)
        )

        # 主轴百分比：只展示直接可量化点
        for name, pct in [("T7","10%"),("C3","30%"),("Cz","50%"),("C4","70%"),("T8","90%")]:
            if name in POS:
                x, y = xy(name)
                c.create_text(
                    x, y+29, text=pct,
                    fill="#1a73e8",
                    font=("Microsoft YaHei", 7, "bold")
                )

        for name, pct in [("Fz","30%"),("Cz","50%"),("Pz","70%"),("Oz","90%")]:
            if name in POS:
                x, y = xy(name)
                c.create_text(
                    x+34, y-16, text=pct,
                    fill="#8a8f98",
                    font=("Microsoft YaHei", 7)
                )

        # V14: always show faint orientation guides, not merely the active
        # electrode's neighbouring connections. These are schematic 10-10
        # reference paths, NOT additional physical channels or centimeter claims.
        def guide_path(names, color="#b9cfe4", width=1, dash=(4, 5)):
            coords = [xy(name) for name in names if name in POS]
            if len(coords) >= 2:
                flat = []
                for point in coords:
                    flat.extend(point)
                c.create_line(*flat, fill=color, width=width, dash=dash, smooth=True)

        if self.selected_task == "运动意图":
            guide_path(["Fz", "FCz", "Cz", "CPz", "Pz", "Oz"], "#94b8d8", 2, (5, 4))
            guide_path(["T7", "C3", "Cz", "C4", "T8"], "#94b8d8", 2, (5, 4))
            for line in [
                ["F3", "FC3", "C3", "CP3", "P3", "O1"],
                ["F4", "FC4", "C4", "CP4", "P4", "O2"],
                ["FC3", "FCz", "FC4"],
                ["CP3", "CPz", "CP4"],
                ["P3", "Pz", "P4"],
                ["O1", "Oz", "O2"],
            ]:
                guide_path(line)
        else:
            guide_path(["Fz", "Cz", "O1"], "#e0e8f0", 1)
            guide_path(["T7", "C3", "Cz", "C4", "T8"], "#b7cde1", 2)

        # 与当前目标相关的少量关系线，避免全图网格太乱
        neighbors = {
            "Fp1": ["Fp1", "Fp2"],
            "Fp2": ["Fp1", "Fp2"],
            "F3": ["F7", "F3", "Fz"],
            "F4": ["Fz", "F4", "F8"],
            "F7": ["Fp1", "F7", "T7"],
            "F8": ["Fp2", "F8", "T8"],
            "FC3": ["F3", "FC3", "C3"],
            "FC4": ["F4", "FC4", "C4"],
            "C3": ["T7", "C3", "Cz"],
            "C4": ["Cz", "C4", "T8"],
            "CP3": ["C3", "CP3", "P3"],
            "CP4": ["C4", "CP4", "P4"],
            "P3": ["C3", "P3", "O1"],
            "P4": ["C4", "P4", "O2"],
            "O1": ["P3", "O1"],
            "O2": ["P4", "O2"],
            "Fz": ["Fz", "Cz"],
            "FCz": ["Fz", "FCz", "Cz"],
            "Cz": ["Fz", "Cz", "Pz"],
            "CPz": ["Cz", "CPz", "Pz"],
            "Pz": ["Cz", "Pz", "Oz"],
            "Oz": ["Pz", "Oz"],
        }

        rel = [n for n in neighbors.get(target, []) if n in POS]
        if len(rel) >= 2:
            pts = [xy(n) for n in rel]
            for a, b in zip(pts, pts[1:]):
                c.create_line(
                    *a, *b,
                    dash=(3, 3), width=2,
                    fill="#8ab4f8"
                )

        # Fp1/Fp2时，把Fpz与前额两点连起来
        if target in ("Fp1", "Fp2"):
            for n in ("Fp1", "Fp2"):
                if n in POS:
                    x, y = xy(n)
                    c.create_line(
                        fpz_x, fpz_y, x, y,
                        dash=(3, 3), width=2,
                        fill="#8ab4f8"
                    )

        # 当前16个采集电极
        info = TASKS[self.selected_task]
        for ch, name in enumerate(selected_names):
            x, y = xy(name)
            core = name in info["core"]

            fill = "#ff8a78" if core else "#ffffff"
            outline = "#c5221f" if core else "#4a5560"

            # 当前点额外蓝色外圈
            if name == target:
                c.create_oval(
                    x-31, y-26, x+31, y+26,
                    fill="", outline="#1a73e8", width=3
                )

            c.create_oval(
                x-24, y-19, x+24, y+19,
                fill=fill, outline=outline,
                width=2 if core else 1
            )
            c.create_text(
                x, y-4,
                text=name,
                font=("Microsoft YaHei", 9, "bold")
            )
            c.create_text(
                x, y+10,
                text=f"CH{ch}",
                font=("Microsoft YaHei", 7)
            )

        # 图例
        lx, ly = 18, 18
        c.create_oval(lx, ly, lx+16, ly+16, fill="#ff8a78", outline="#c5221f")
        c.create_text(lx+24, ly+8, text="重点采集点", anchor="w", font=("Microsoft YaHei", 8))
        c.create_oval(lx, ly+25, lx+16, ly+41, fill="#ffffff", outline="#4a5560")
        c.create_text(lx+24, ly+33, text="其他采集点", anchor="w", font=("Microsoft YaHei", 8))
        c.create_oval(lx-4, ly+48, lx+20, ly+70, fill="", outline="#1a73e8", width=3)
        c.create_text(lx+28, ly+59, text="当前正在定位", anchor="w", fill="#1a73e8", font=("Microsoft YaHei", 8, "bold"))

        c.create_text(
            lx, ly+99,
            text="蓝色虚线：参考路径\n（非实际测量距离）",
            anchor="nw", justify="left",
            fill="#5f6368", font=("Microsoft YaHei", 8)
        )
        c.configure(scrollregion=c.bbox("all"))

    # ========================================================
    # Step 4: Device / dry-electrode quality
    # ========================================================
    def show_quality_page(self):
        self.current_page = "quality"
        self.set_step(3)
        self.clear_body()

        top = tk.Frame(self.body, bg="#f5f7fb")
        top.pack(fill="x", pady=(0, 6))
        ttk.Button(top, text="← 返回佩戴", command=self.show_wear_page).pack(side="left")
        tk.Label(
            top, text=f"任务：{self.selected_task}", bg="#f5f7fb",
            font=("Microsoft YaHei", 9 if self.compact_ui else 11, "bold")
        ).pack(side="left", padx=10)
        ttk.Button(top, text="连接设备", style="Accent.TButton", command=self.connect_device).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="断开", command=self.disconnect_device).pack(side="right")

        main = tk.PanedWindow(self.body, orient="horizontal", bg="#f5f7fb", sashwidth=5, relief="flat")
        main.pack(fill="both", expand=True)
        plot_panel = tk.Frame(main, bg="white", highlightthickness=1, highlightbackground="#d9dce1")
        side = tk.Frame(main, bg="white", highlightthickness=1, highlightbackground="#d9dce1")
        main.add(plot_panel, stretch="always", minsize=560 if self.compact_ui else 720)
        main.add(side, stretch="always", minsize=340 if self.compact_ui else 420)

        self.quality_fig = Figure(figsize=(9, 6), dpi=90 if self.compact_ui else 100)
        self.quality_ax = self.quality_fig.add_subplot(111)
        self.quality_ax.set_title(f"16通道实时原始波形｜{self.selected_task}", fontsize=11 if self.compact_ui else 14, pad=8)
        self.quality_ax.set_xlabel("时间（最近5秒）")
        self.quality_ax.set_xlim(-WINDOW_SEC, 0)
        self.quality_ax.set_ylim(-0.8, 15.8)
        self.quality_ax.grid(True, axis="x", alpha=0.2)
        names = TASKS[self.selected_task]["channels"]
        self.quality_ax.set_yticks([15-i for i in range(16)])
        self.quality_ax.set_yticklabels([f"CH{i} {names[i]}" for i in range(16)], fontsize=7 if self.compact_ui else 9)
        self.quality_lines = []
        for _ in range(16):
            line, = self.quality_ax.plot([], [], linewidth=0.8)
            self.quality_lines.append(line)
        self.quality_canvas = FigureCanvasTkAgg(self.quality_fig, master=plot_panel)
        self.quality_canvas.get_tk_widget().pack(fill="both", expand=True, padx=5, pady=5)

        # Scrollable diagnostic side: avoids clipping on 1366x768 laptops.
        sc = tk.Canvas(side, bg="white", highlightthickness=0)
        sb = ttk.Scrollbar(side, orient="vertical", command=sc.yview)
        panel = tk.Frame(sc, bg="white")
        win = sc.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: sc.configure(scrollregion=sc.bbox("all")))
        sc.bind("<Configure>", lambda e: sc.itemconfigure(win, width=e.width))
        sc.configure(yscrollcommand=sb.set)
        sc.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        tk.Label(panel, text="干电极通道状态", bg="white", font=("Microsoft YaHei", 11 if self.compact_ui else 13, "bold")).pack(pady=(10, 6))

        if hasattr(self,"build_rld_controls"):self.build_rld_controls(panel)

        # REF/RLD manual confirmation box
        refbox = tk.Frame(panel, bg="#eef5ff", highlightthickness=1, highlightbackground="#c9daf8")
        refbox.pack(fill="x", padx=8, pady=(0, 7))
        tk.Label(refbox, text="正式干扰判断前，先确认公共电极", bg="#eef5ff", fg="#153e75", font=("Microsoft YaHei", 9, "bold")).pack(anchor="w", padx=9, pady=(6, 3))
        tk.Label(
            refbox,
            text=REFERENCE_WIRING["ref"] + "\n" + REFERENCE_WIRING["rld"],
            bg="#eef5ff", fg="#294e7a", justify="left", wraplength=390,
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=9, pady=(0, 4))

        self.ref_confirm_button = tk.Button(
            refbox, relief="flat", bd=0, bg="#eef5ff", activebackground="#eef5ff",
            anchor="w", command=lambda: self.toggle_reference_confirmation("ref")
        )
        self.ref_confirm_button.pack(fill="x", padx=7, pady=1)
        self.rld_confirm_button = tk.Button(
            refbox, relief="flat", bd=0, bg="#eef5ff", activebackground="#eef5ff",
            anchor="w", command=lambda: self.toggle_reference_confirmation("rld")
        )
        self.rld_confirm_button.pack(fill="x", padx=7, pady=(1, 6))
        self.update_reference_buttons()

        table_wrap = tk.Frame(panel, bg="white")
        table_wrap.pack(fill="x", padx=7)
        cols = ("ch", "elec", "current", "span", "sat", "state")
        self.quality_tree = ttk.Treeview(table_wrap, columns=cols, show="headings", height=11 if self.compact_ui else 15)
        heads = {"ch":"CH", "elec":"电极", "current":"当前值", "span":"2秒幅度", "sat":"饱和率", "state":"状态"}
        widths = {"ch":40, "elec":48, "current":76, "span":70, "sat":58, "state":68}
        for c in cols:
            self.quality_tree.heading(c, text=heads[c])
            self.quality_tree.column(c, width=widths[c], anchor="center")
        self.quality_tree.pack(fill="x")
        for ch in range(16):
            self.quality_tree.insert("", "end", iid=str(ch), values=(f"CH{ch}", names[ch], "-", "-", "-", "-"))

        self.quality_summary = tk.StringVar(value="第四步已打开：连接EEG后开始检查；REF/RLD未确认时只能做预览。")
        tk.Label(
            panel, textvariable=self.quality_summary, bg="white", fg="#202124",
            wraplength=390, justify="left", font=("Microsoft YaHei", 8 if self.compact_ui else 9, "bold")
        ).pack(fill="x", padx=9, pady=7)

        state_box = tk.Frame(panel, bg="#f8f9fa", highlightthickness=1, highlightbackground="#e0e3e7")
        state_box.pack(fill="x", padx=8, pady=6)
        tk.Label(state_box, text="状态说明", bg="#f8f9fa", font=("Microsoft YaHei", 9, "bold")).pack(anchor="w", padx=9, pady=(6, 2))
        state_lines = [
            ("满量程", "撞到ADC上下限，不能用于分析。"),
            ("近满量程", "贴近量程边缘，常见于浮空/参考异常/接触差。"),
            ("近乎平线", "变化太小，检查电极和接线。"),
            ("有变化", "有波动，但不等同于有效脑电。"),
            ("待数据", "样本不足或设备尚未连接。"),
        ]
        for title, body in state_lines:
            tk.Label(
                state_box, text=f"{title}：{body}", bg="#f8f9fa", fg="#5f6368",
                justify="left", anchor="w", wraplength=390,
                font=("Microsoft YaHei", 8)
            ).pack(fill="x", padx=9, pady=1)

        prebox = tk.Frame(
            panel, bg="#eef8ee",
            highlightthickness=1, highlightbackground="#b7ddb8"
        )
        prebox.pack(fill="x", padx=8, pady=(7, 5))
        tk.Label(
            prebox, text="建议：正式脑电实验前先做一次自动开机验收",
            bg="#eef8ee", fg="#215c2d",
            font=("Microsoft YaHei", 9, "bold")
        ).pack(anchor="w", padx=9, pady=(7, 2))
        tk.Label(
            prebox,
            text="程序会依次提示：睁眼静息→眨眼→咬牙→转头→闭眼静息→恢复；"
                 "同时自动记录原始EEG和动作标签，最后生成可直接上传分析的ZIP。",
            bg="#eef8ee", fg="#35633d",
            wraplength=390, justify="left",
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=9, pady=(0, 5))
        ttk.Button(
            prebox, text="开始一键开机验收",
            style="Accent.TButton",
            command=self.open_preflight_dialog
        ).pack(pady=(2, 8))

        self.env_next_btn = ttk.Button(
            panel, text="查看频谱 / 干扰诊断 →", style="Accent.TButton",
            command=self.show_environment_page, state="normal"
        )
        self.env_next_btn.pack(pady=10)
        tk.Label(
            panel,
            text="第5页始终可以打开；只有 REF+RLD 已确认、设备已连接、至少4路有变化并积累足够数据时，综合结论才标记为有效。",
            bg="white", fg="#5f6368", wraplength=390, justify="left",
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=9, pady=(0, 10))

    def toggle_reference_confirmation(self, which):
        if which == "ref":
            self.ref_confirm_var.set(not self.ref_confirm_var.get())
        else:
            self.rld_confirm_var.set(not self.rld_confirm_var.get())
        self.update_reference_buttons()

    def update_reference_buttons(self):
        if hasattr(self, "ref_confirm_button"):
            ok = self.ref_confirm_var.get()
            self.ref_confirm_button.configure(
                text=("☑ REF 已实际接好" if ok else "☐ REF 尚未确认"),
                fg=("#137333" if ok else "#5f6368"),
                font=("Microsoft YaHei", 9, "bold" if ok else "normal")
            )
        if hasattr(self, "rld_confirm_button"):
            ok = self.rld_confirm_var.get()
            self.rld_confirm_button.configure(
                text=("☑ RLD 已实际接好" if ok else "☐ RLD 尚未确认"),
                fg=("#137333" if ok else "#5f6368"),
                font=("Microsoft YaHei", 9, "bold" if ok else "normal")
            )

    def connect_device(self):
        self.stream.stop()
        self.poller.stop()
        time.sleep(0.05)
        self.stream = EEGStream()
        self.poller = StatusPoller()
        self.stream.start()
        self.poller.start()
        self.conn_text.set("正在连接 192.168.4.1:9001")

    def disconnect_device(self):
        self.stream.stop()
        self.poller.stop()
        self.conn_text.set("设备已断开")
        self.signal_text.set("采样 -- Hz｜丢帧 --")

    # ========================================================
    # Step 5: Spectrum / interference
    # ========================================================
    def show_environment_page(self, preview=False):
        snap = self.stream.snapshot()
        usable = sum(
            1 for ch in range(16)
            if channel_quality(snap["data"][ch])["state"] == "VARY"
        )

        # v1.1：允许先进入第5页查看界面，不再把页面本身锁死。
        # 只有诊断结果是否“有效”受设备连接、VARY通道数和数据长度限制。
        self.env_ready_on_entry = bool(
            snap["connected"]
            and self.ref_confirm_var.get()
            and self.rld_confirm_var.get()
            and usable >= MIN_ENV_CHANNELS
        )

        self.current_page = "environment"
        self.environment_preview_mode = bool(preview or not snap["connected"])
        self.set_step(4)
        self.clear_body()

        top = tk.Frame(self.body, bg="#f5f7fb")
        top.pack(fill="x", pady=(0, 8))
        ttk.Button(top, text="← 返回", command=self.return_from_environment).pack(side="left")
        tk.Label(top, text="频谱与干扰诊断（工程筛查）", bg="#f5f7fb", font=("Microsoft YaHei", 11 if self.compact_ui else 14, "bold")).pack(side="left", padx=18)
        tk.Label(top, text="阈值用于本平台调试，不是医学判定标准", bg="#f5f7fb", fg="#b06000", font=("Microsoft YaHei", 8 if self.compact_ui else 9)).pack(side="left")

        self.env_gate_var = tk.StringVar()
        gate = tk.Label(
            self.body,
            textvariable=self.env_gate_var,
            bg="#fff8e1", fg="#8a4b00",
            justify="left", anchor="w",
            font=("Microsoft YaHei", 9, "bold"),
            padx=10, pady=7
        )
        gate.pack(fill="x", pady=(0, 8))

        metrics = tk.Frame(self.body, bg="#f5f7fb")
        metrics.pack(fill="x", pady=(0, 6 if self.compact_ui else 10))
        self.env_vars = {}
        metric_defs = [
            ("27.7 Hz窄带", "p27"), ("50 Hz工频", "p50"), ("60 Hz工频", "p60"),
            ("低频漂移", "drift"), ("高频噪声/肌电", "hf"), ("综合质量", "overall")
        ]
        cols_n = 3 if self.compact_ui else 6
        for i, (title, key) in enumerate(metric_defs):
            rr, cc = divmod(i, cols_n)
            card = tk.Frame(metrics, bg="white", highlightthickness=1, highlightbackground="#d9dce1")
            card.grid(row=rr, column=cc, padx=3, pady=2, sticky="nsew")
            metrics.grid_columnconfigure(cc, weight=1)
            tk.Label(card, text=title, bg="white", fg="#5f6368", font=("Microsoft YaHei", 8 if self.compact_ui else 9)).pack(pady=(5, 1))
            var = tk.StringVar(value="等待有效数据")
            self.env_vars[key] = var
            tk.Label(card, textvariable=var, bg="white", font=("Microsoft YaHei", 9 if self.compact_ui else 11, "bold")).pack(pady=(0,5))

        control = tk.Frame(self.body, bg="#f5f7fb")
        control.pack(fill="x", pady=(0, 4))
        leftctl = tk.Frame(control, bg="#f5f7fb")
        leftctl.pack(side="left", fill="x", expand=True)
        tk.Label(leftctl, text="PSD显示通道：", bg="#f5f7fb", font=("Microsoft YaHei", 8 if self.compact_ui else 9)).pack(side="left")
        names = TASKS[self.selected_task]["channels"]
        values = [f"CH{i} {names[i]}" for i in range(16)]
        self.env_channel_var = tk.StringVar(value=values[0])
        self.env_channel_combo = ttk.Combobox(leftctl, textvariable=self.env_channel_var, values=values, state="readonly", width=16)
        self.env_channel_combo.pack(side="left", padx=4)
        ttk.Button(control, text="指标说明", command=self.show_metric_help).pack(side="right")
        tk.Label(
            self.body,
            text="有效综合判断条件：REF + RLD已确认、EEG已连接、至少4路‘有变化’且积累≥4秒数据。",
            bg="#f5f7fb", fg="#5f6368", anchor="w",
            font=("Microsoft YaHei", 8)
        ).pack(fill="x", pady=(0,4))

        explain = tk.Frame(self.body, bg="#fffdf5", highlightthickness=1, highlightbackground="#eadca6")
        explain.pack(fill="x", pady=(0, 8))
        explain_text = (
            "这页只做工程信号质量筛查：50/60Hz看工频耦合；低频漂移看接触/运动；高频项看肌电/快速噪声。"
            if self.compact_ui else
            "这一页不是在判断脑电状态，而是在判断信号里是否混入明显窄带工频、慢漂移或快速肌电/电子噪声。"
            " 27.7Hz是现有处理流程保留的历史窄带监测项；50/60Hz主要看市电/设备耦合；"
            "低频漂移主要看接触和运动稳定性；高频项主要看肌电和快速噪声。"
        )
        tk.Label(
            explain, text=explain_text,
            bg="#fffdf5", fg="#66551b", justify="left",
            wraplength=1200, font=("Microsoft YaHei", 8)
        ).pack(fill="x", padx=8, pady=4 if self.compact_ui else 7)

        charts = tk.PanedWindow(self.body, orient="horizontal", bg="#f5f7fb", sashwidth=5, relief="flat")
        charts.pack(fill="both", expand=True)
        left = tk.Frame(charts, bg="white", highlightthickness=1, highlightbackground="#d9dce1")
        right = tk.Frame(charts, bg="white", highlightthickness=1, highlightbackground="#d9dce1")
        charts.add(left, stretch="always")
        charts.add(right, stretch="always")

        self.psd_fig = Figure(figsize=(6, 4), dpi=85 if self.compact_ui else 100)
        self.psd_ax = self.psd_fig.add_subplot(111)
        self.psd_ax.set_title("原始信号 PSD（未做陷波）")
        self.psd_ax.set_xlabel("频率 (Hz)")
        self.psd_ax.set_ylabel("PSD (dB/Hz)")
        self.psd_ax.set_xlim(0, 100)
        self.psd_ax.grid(True, alpha=0.2)
        self.psd_line, = self.psd_ax.plot([], [], linewidth=1.0)
        for freq, label in [(27.7, "27.7"), (50.0, "50"), (60.0, "60")]:
            self.psd_ax.axvline(freq, linestyle="--", linewidth=0.9)
            self.psd_ax.text(freq + 0.5, 0.95, label, transform=self.psd_ax.get_xaxis_transform(), va="top", fontsize=8)
        self.psd_canvas = FigureCanvasTkAgg(self.psd_fig, master=left)
        self.psd_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        self.filtered_fig = Figure(figsize=(6, 4), dpi=85 if self.compact_ui else 100)
        self.filtered_ax = self.filtered_fig.add_subplot(111)
        self.filtered_ax.set_title("0.5–40 Hz 实时滤波波形")
        self.filtered_ax.set_xlabel("时间（最近5秒）")
        self.filtered_ax.grid(True, alpha=0.2)
        self.filtered_line, = self.filtered_ax.plot([], [], linewidth=1.0)
        self.filtered_canvas = FigureCanvasTkAgg(self.filtered_fig, master=right)
        self.filtered_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        bottom = tk.Frame(self.body, bg="#f5f7fb")
        bottom.pack(fill="x", pady=(8, 0))
        self.env_detail_var = tk.StringVar(value="等待至少4秒可分析数据。")
        tk.Label(bottom, textvariable=self.env_detail_var, bg="#f5f7fb", fg="#5f6368", justify="left", wraplength=1200, font=("Microsoft YaHei", 9)).pack(side="left")
        tk.Label(bottom, text="真实阻抗：尚未启用｜Lead-off：下一步硬件验证", bg="#f5f7fb", fg="#b06000", font=("Microsoft YaHei", 9, "bold")).pack(side="right")

        self.last_env_update = 0.0

    def return_from_environment(self):
        # If the page was opened only as an offline preview, return to the
        # previous logical step instead of forcing the user into Step 4.
        if getattr(self, "environment_preview_mode", False):
            if self.current_step >= 2:
                try:
                    self.show_wear_page()
                except Exception:
                    self.show_subject_page()
            else:
                self.show_subject_page()
        else:
            self.show_quality_page()

    def show_metric_help(self):
        win = tk.Toplevel(self)
        win.title("频谱 / 干扰指标说明")
        win.geometry("780x620")
        win.transient(self)
        text = tk.Text(win, wrap="word", font=("Microsoft YaHei", 10), padx=16, pady=14)
        text.pack(fill="both", expand=True)
        content = (
            "正式干扰判断的前提\n"
            "必须实际接好测量参考REF和共模驱动RLD/GND(AFz)。如果缺任意一个，输入容易浮空、贴轨或拾取很强50/60Hz，"
            "此时数值只能用于排查硬件，不能拿来评价房间环境。RLD不是第二个测量参考。\n\n"
            "PSD（Power Spectral Density，功率谱密度）\n"
            "把一段随时间变化的EEG拆成频率成分，横轴是Hz，纵轴表示每个频率附近包含多少信号功率。"
            "因此PSD回答的是：‘这段信号主要集中在哪些频率？’当前页面故意使用未做27.7/50/60Hz陷波的原始信号，便于看干扰峰。\n\n"
            "27.7 Hz窄带\n"
            "这是你现有处理代码里历史上专门做过陷波的固定频率，因此平台先保留为系统特征监测项。"
            "它不是通用EEG标准干扰频率。如果后续多环境实测都没有稳定27.7Hz峰，可以删除或改成自动窄带峰检测。\n\n"
            "50 Hz工频\n"
            "常见于50Hz市电环境。明显升高通常提示电源线/适配器/灯具耦合、电极接触差、REF/RLD不稳或导线悬空。"
            "数值显示为相对邻近频率的突出度dB，越高说明50Hz像一根尖峰一样更明显。\n\n"
            "60 Hz工频\n"
            "同理监测60Hz市电或部分电子设备的固定频率耦合。不同地区可能以50Hz或60Hz之一为主。\n\n"
            "低频漂移\n"
            "看很慢的基线变化。常见来源是干电极接触变化、头部/导线移动、皮肤极化、REF不稳。"
            "它更多反映‘佩戴与接触稳定性’，不等同于房间电磁干扰。\n\n"
            "高频噪声 / 肌电\n"
            "看40–100Hz快速成分，并尽量排除50/60Hz附近。明显升高常见于咬牙、额肌/颈肌紧张、线缆摩擦、快速电子噪声。"
            "真实EEG也可能存在高频成分，因此这里只做工程筛查。\n\n"
            "综合质量\n"
            "只有至少4个通道处于可分析状态时才给综合提示。GOOD/CHECK/HIGH只是本平台当前工程阈值，"
            "用于同一设备在不同房间、佩戴和供电条件下做A/B比较，不是医学诊断或通用临床标准。\n\n"
            "页面其他参数\n"
            "采样Hz：PC实际每秒收到的EEG帧数，目标约250Hz。\n"
            "丢帧：ESP32调度无法追回的采样帧，理想为0。\n"
            "resync：PC解析52Byte帧时跳过的异常字节，理想为0。\n"
            "当前值：24位ADC原始计数，不是μV。\n"
            "2秒幅度：最近2秒最大值减最小值的原始计数跨度。\n"
            "SAT：撞到ADC满量程；RAIL：长期贴近满量程；FLAT：几乎不变化；VARY：有变化，但还不能单独证明是有效脑电。"
        )
        text.insert("1.0", content)
        text.configure(state="disabled")



    # ========================================================
    # Guided preflight validation
    # ========================================================
    def open_preflight_dialog(self):
        snap = self.stream.snapshot()
        if not snap["connected"]:
            messagebox.showwarning(
                "EEG未连接",
                "请先让电脑连接 EEG_BENCH_RLD_AUDIT，并在第4步点击“连接设备”。\n\n"
                "一键验收需要真实EEG数据，但整个过程不需要互联网。"
            )
            return

        if not self.ref_confirm_var.get() or not self.rld_confirm_var.get():
            messagebox.showwarning(
                "REF / RLD 未确认",
                "正式开机验收前，请先在第4步确认 REF 与 RLD 已实际接好。\n"
                "缺少参考链时，50Hz、漂移和动作响应都无法可靠解释。"
            )
            return

        if self.stream.recording_status()["active"]:
            messagebox.showwarning(
                "已有记录正在进行",
                "请先点击“停止并导出”结束当前手动记录，再启动一键验收。\n"
                "这样每个验收ZIP都会对应一次完整、独立的测试。"
            )
            return

        if self.preflight_window is not None and self.preflight_window.winfo_exists():
            self.preflight_window.lift()
            return

        win = tk.Toplevel(self)
        self.preflight_window = win
        win.title("EEG 开机验收")
        win.geometry("640x560")
        win.minsize(560, 500)
        win.transient(self)
        win.grab_set()

        body = tk.Frame(win, bg="white")
        body.pack(fill="both", expand=True, padx=16, pady=14)

        tk.Label(
            body, text="正式脑电实验前的 2~3 分钟自动验收",
            bg="white", font=("Microsoft YaHei", 16, "bold")
        ).pack(anchor="w")

        tk.Label(
            body,
            text="程序会自动记录原始EEG，并把每个动作的开始/结束帧写入 event_markers.csv。"
                 "之后你只需要把ZIP给我，我可以准确知道哪一段是睁眼、眨眼、咬牙、转头和闭眼。",
            bg="white", fg="#5f6368",
            wraplength=590, justify="left",
            font=("Microsoft YaHei", 9)
        ).pack(fill="x", pady=(4, 12))

        form = tk.Frame(body, bg="#f8f9fa", highlightthickness=1, highlightbackground="#e0e3e7")
        form.pack(fill="x", pady=(0, 10))

        self.preflight_scene_var = tk.StringVar(value="办公室")
        self.preflight_rld_var = tk.StringVar(value="帽上 GND(AFz)")
        self.preflight_note_var = tk.StringVar(value="")

        tk.Label(form, text="测试场景", bg="#f8f9fa").grid(row=0, column=0, sticky="e", padx=8, pady=7)
        ttk.Combobox(
            form, textvariable=self.preflight_scene_var,
            values=["办公室", "屏蔽房", "其他"],
            state="readonly", width=18
        ).grid(row=0, column=1, sticky="w", pady=7)

        tk.Label(form, text="RLD位置", bg="#f8f9fa").grid(row=1, column=0, sticky="e", padx=8, pady=7)
        ttk.Combobox(
            form, textvariable=self.preflight_rld_var,
            values=REFERENCE_WIRING["rld_options"],
            state="readonly", width=18
        ).grid(row=1, column=1, sticky="w", pady=7)

        tk.Label(form, text="备注", bg="#f8f9fa").grid(row=2, column=0, sticky="e", padx=8, pady=7)
        ttk.Entry(form, textvariable=self.preflight_note_var, width=40).grid(
            row=2, column=1, sticky="ew", padx=(0,8), pady=7
        )
        form.grid_columnconfigure(1, weight=1)

        protocol_text = "\n".join(
            f"{i+1}. {s['name']}  {s['duration']}秒"
            for i, s in enumerate(PREFLIGHT_STAGES)
        )
        tk.Label(
            body, text=protocol_text,
            bg="#eef5ff", fg="#294e7a",
            justify="left", anchor="w",
            font=("Microsoft YaHei", 9),
            padx=10, pady=8
        ).pack(fill="x", pady=(0, 10))

        tk.Label(
            body,
            text="开始前：保持脑电板电池供电；电脑不要接充电器；线束保持固定；测试期间不要临时更换REF/RLD位置。",
            bg="#fff8e1", fg="#8a4b00",
            wraplength=590, justify="left",
            font=("Microsoft YaHei", 9, "bold")
        ).pack(fill="x", pady=(0, 10))

        buttons = tk.Frame(body, bg="white")
        buttons.pack(fill="x", pady=(4, 0))
        ttk.Button(
            buttons, text="取消",
            command=self.close_preflight_dialog
        ).pack(side="left")
        ttk.Button(
            buttons, text="开始验收",
            style="Accent.TButton",
            command=self.begin_preflight
        ).pack(side="right")

        win.protocol("WM_DELETE_WINDOW", self.close_preflight_dialog)

    def close_preflight_dialog(self):
        if self.preflight_active:
            if not messagebox.askyesno(
                "中止验收",
                "当前验收正在进行。确定中止吗？已记录数据仍会保留，但结果会标记为ABORTED。"
            ):
                return
            self.abort_preflight()
            return

        if self.preflight_window is not None and self.preflight_window.winfo_exists():
            self.preflight_window.grab_release()
            self.preflight_window.destroy()
        self.preflight_window = None

    def begin_preflight(self):
        snap = self.stream.snapshot()
        if not snap["connected"]:
            messagebox.showerror("连接丢失", "EEG连接已经断开，请重新连接后再开始。")
            return

        self.preflight_scene = self.preflight_scene_var.get().strip() or "未标注"
        self.preflight_rld_site = self.preflight_rld_var.get().strip() or "未标注"
        self.preflight_note = self.preflight_note_var.get().strip()

        # Create a clean independent session.
        os.makedirs(SESSION_ROOT, exist_ok=True)
        sid = self.safe_name(self.subject_id.get())
        task = self.safe_name(self.selected_task)
        scene = self.safe_name(self.preflight_scene)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.session_dir = os.path.join(
            SESSION_ROOT, f"{stamp}_{sid}_{task}_{scene}_PREFLIGHT"
        )
        os.makedirs(self.session_dir, exist_ok=True)
        self.session_started_at = datetime.now().isoformat(timespec="seconds")

        raw_path = os.path.join(self.session_dir, "raw_eeg.bin")
        self.stream.start_recording(raw_path)

        status, _ = self.poller.get()
        self.preflight_status_start = dict(status)
        self.preflight_resync_start = self.stream.snapshot()["resync_bytes"]
        self.preflight_events = []
        self.preflight_stage_index = -1
        self.preflight_active = True
        self.preflight_report = None

        metadata = {
            "format_version": "EEG_PLATFORM_V11_PREFLIGHT",
            "started_at": self.session_started_at,
            "subject_id": self.subject_id.get().strip(),
            "subject_name": self.subject_name.get().strip(),
            "task": self.selected_task,
            "scene": self.preflight_scene,
            "rld_site": self.preflight_rld_site,
            "note": self.preflight_note,
            "ref_confirmed": bool(self.ref_confirm_var.get()),
            "rld_confirmed": bool(self.rld_confirm_var.get()),
            "reference_wiring": REFERENCE_WIRING,
            "channels": TASKS[self.selected_task]["channels"],
            "fs_hz": FS,
            "protocol": PREFLIGHT_STAGES,
        }
        with open(os.path.join(self.session_dir, "preflight_protocol.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        # Rebuild dialog into run screen.
        win = self.preflight_window
        for child in win.winfo_children():
            child.destroy()

        body = tk.Frame(win, bg="white")
        body.pack(fill="both", expand=True, padx=18, pady=16)

        self.preflight_stage_var = tk.StringVar(value="准备开始")
        self.preflight_count_var = tk.StringVar(value="")
        self.preflight_instruction_var = tk.StringVar(value="")
        self.preflight_progress_var = tk.StringVar(value="")

        tk.Label(
            body, textvariable=self.preflight_progress_var,
            bg="white", fg="#5f6368",
            font=("Microsoft YaHei", 10)
        ).pack(anchor="w")

        tk.Label(
            body, textvariable=self.preflight_stage_var,
            bg="white", fg="#1a73e8",
            font=("Microsoft YaHei", 22, "bold")
        ).pack(pady=(25, 8))

        tk.Label(
            body, textvariable=self.preflight_count_var,
            bg="white", fg="#202124",
            font=("Microsoft YaHei", 36, "bold")
        ).pack(pady=6)

        tk.Label(
            body, textvariable=self.preflight_instruction_var,
            bg="#eef5ff", fg="#294e7a",
            wraplength=560, justify="center",
            font=("Microsoft YaHei", 12, "bold"),
            padx=14, pady=14
        ).pack(fill="x", pady=12)

        self.preflight_quality_var = tk.StringVar(
            value="验收过程中保持线束、REF/RLD和坐姿不变。"
        )
        tk.Label(
            body, textvariable=self.preflight_quality_var,
            bg="white", fg="#5f6368",
            wraplength=560, justify="left",
            font=("Microsoft YaHei", 9)
        ).pack(fill="x", pady=8)

        ttk.Button(
            body, text="中止验收",
            command=self.abort_preflight
        ).pack(side="bottom", pady=6)

        self.record_text.set("开机验收：● 正在记录")
        self.start_next_preflight_stage()

    def start_next_preflight_stage(self):
        self.preflight_stage_index += 1

        if self.preflight_stage_index >= len(PREFLIGHT_STAGES):
            self.finish_preflight()
            return

        stage = PREFLIGHT_STAGES[self.preflight_stage_index]
        self.preflight_prepare_remaining = 3

        self.preflight_progress_var.set(
            f"场景：{self.preflight_scene}｜"
            f"阶段 {self.preflight_stage_index + 1}/{len(PREFLIGHT_STAGES)}"
        )
        self.preflight_stage_var.set(stage["name"])
        self.preflight_instruction_var.set(stage["instruction"])

        self.preflight_prepare_tick()

    def preflight_prepare_tick(self):
        if not self.preflight_active:
            return

        if self.preflight_prepare_remaining > 0:
            self.preflight_count_var.set(f"准备 {self.preflight_prepare_remaining}")
            self.preflight_prepare_remaining -= 1
            self.preflight_after_id = self.after(1000, self.preflight_prepare_tick)
            return

        stage = PREFLIGHT_STAGES[self.preflight_stage_index]
        rec = self.stream.recording_status()

        event = {
            "index": self.preflight_stage_index + 1,
            "code": stage["code"],
            "label": stage["name"],
            "instruction": stage["instruction"],
            "planned_duration_s": stage["duration"],
            "start_frame": int(rec["frames"]),
            "start_time_iso": datetime.now().isoformat(timespec="milliseconds"),
            "scene": self.preflight_scene,
            "rld_site": self.preflight_rld_site,
        }
        self.preflight_events.append(event)

        self.preflight_remaining = int(stage["duration"])
        self.preflight_count_var.set(f"{self.preflight_remaining} s")
        self.preflight_stage_tick()

    def preflight_stage_tick(self):
        if not self.preflight_active:
            return

        snap = self.stream.snapshot()
        if not snap["connected"]:
            messagebox.showerror(
                "EEG连接中断",
                "验收过程中EEG连接断开。当前测试会标记为ABORTED，请检查后重新测试。"
            )
            self.abort_preflight(reason="EEG_DISCONNECTED")
            return

        # Live engineering hints; not a clinical judgment.
        data = snap["data"]
        states = [channel_quality(data[ch])["state"] for ch in range(16)]
        vary = sum(s == "VARY" for s in states)
        bad = sum(s in ("SAT", "RAIL") for s in states)
        self.preflight_quality_var.set(
            f"实时链路：{snap['fps']} Hz｜有变化 {vary}/16｜满/近满量程 {bad}｜"
            f"resync {snap['resync_bytes']}。"
            "这里仅用于提醒明显硬件异常，最终结果以导出的完整ZIP分析为准。"
        )

        if self.preflight_remaining <= 0:
            rec = self.stream.recording_status()
            event = self.preflight_events[-1]
            event["end_frame"] = int(rec["frames"])
            event["end_time_iso"] = datetime.now().isoformat(timespec="milliseconds")
            event["actual_frames"] = int(event["end_frame"] - event["start_frame"])
            event["actual_duration_by_frames_s"] = event["actual_frames"] / FS

            self.start_next_preflight_stage()
            return

        self.preflight_count_var.set(f"{self.preflight_remaining} s")
        self.preflight_remaining -= 1
        self.preflight_after_id = self.after(1000, self.preflight_stage_tick)

    def write_preflight_events(self, aborted=False, reason=""):
        if not self.session_dir:
            return

        csv_path = os.path.join(self.session_dir, "event_markers.csv")
        cols = [
            "index", "code", "label", "instruction",
            "planned_duration_s", "start_frame", "end_frame",
            "actual_frames", "actual_duration_by_frames_s",
            "start_time_iso", "end_time_iso",
            "scene", "rld_site",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for event in self.preflight_events:
                row = {k: event.get(k, "") for k in cols}
                w.writerow(row)

        with open(os.path.join(self.session_dir, "preflight_state.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "completed": not aborted,
                    "aborted": aborted,
                    "abort_reason": reason,
                    "scene": self.preflight_scene,
                    "rld_site": self.preflight_rld_site,
                    "note": self.preflight_note,
                    "events": self.preflight_events,
                },
                f, ensure_ascii=False, indent=2
            )

    def analyze_preflight_result(self, raw_path, rec_info):
        data = decode_raw_eeg_file(raw_path)
        names = TASKS[self.selected_task]["channels"]
        core_names = TASKS[self.selected_task]["core"]

        result = {
            "analysis_type": "engineering_preflight",
            "scene": self.preflight_scene,
            "rld_site": self.preflight_rld_site,
            "task": self.selected_task,
            "recorded_frames": int(len(data)),
            "events": self.preflight_events,
            "decision": "CHECK",
            "decision_reasons": [],
            "action_responses": {},
        }

        if len(data) == 0:
            result["decision"] = "NO_GO"
            result["decision_reasons"].append("raw_eeg.bin为空或无法解析")
            return result

        stage_data = {}
        for event in self.preflight_events:
            s = max(0, int(event.get("start_frame", 0)))
            e = min(len(data), int(event.get("end_frame", s)))
            if e > s:
                stage_data[event["code"]] = data[s:e]

        rest = stage_data.get("REST_EYES_OPEN")
        if rest is None or len(rest) < FS * 10:
            result["decision"] = "NO_GO"
            result["decision_reasons"].append("睁眼静息阶段数据不足")
            return result

        # Channel states on eyes-open rest.
        states = []
        for ch in range(16):
            states.append(stage_quality_state(rest[:, ch]))

        vary_count = sum(s == "VARY" for s in states)
        core_indices = [i for i, n in enumerate(names) if n in core_names]
        core_states = {names[i]: states[i] for i in core_indices}
        core_good = all(v == "VARY" for v in core_states.values()) if core_states else False

        result["rest_open_quality"] = {
            "states": {f"CH{i}_{names[i]}": states[i] for i in range(16)},
            "vary_count": vary_count,
            "core_states": core_states,
            "core_good": core_good,
        }

        # Rest interference medians.
        rest_analyses = []
        for ch in range(16):
            if states[ch] != "VARY":
                continue
            a = analyze_interference(rest[:, ch])
            if a is not None:
                rest_analyses.append(a)

        if rest_analyses:
            med = {
                key: float(np.median([a[key] for a in rest_analyses]))
                for key in ["p27", "p50", "p60", "drift", "hf"]
            }
            med["s27"] = classify_prominence(med["p27"])
            med["s50"] = classify_prominence(med["p50"])
            med["s60"] = classify_prominence(med["p60"])
            med["sdrift"] = classify_ratio(med["drift"], 0.25, 0.50)
            med["shf"] = classify_ratio(med["hf"], 0.20, 0.35)
            result["rest_open_interference_median"] = med
        else:
            med = None

        # GUI stage timing can slip under OS load; marker-based stage FPS
        # is informational and must not be interpreted as true dropped EEG frames.
        event_rates = []
        for event in self.preflight_events:
            frames = int(event.get("actual_frames", 0))
            dur = float(event.get("planned_duration_s", 0))
            if frames > 0 and dur > 0:
                event_rates.append(frames / dur)

        status_end, _ = self.poller.get()
        delta_keys = ["scheduler_drops", "ring_overflow", "tcp_errors"]
        deltas = {}
        for key in delta_keys:
            deltas[key] = (
                int(status_end.get(key, 0))
                - int(self.preflight_status_start.get(key, 0))
            )

        resync_delta = int(self.stream.snapshot()["resync_bytes"]) - int(self.preflight_resync_start)
        result["link"] = {
            "stage_rate_median_hz": float(np.median(event_rates)) if event_rates else None,
            "stage_rate_min_hz": float(np.min(event_rates)) if event_rates else None,
            "stage_rate_max_hz": float(np.max(event_rates)) if event_rates else None,
            "resync_delta": resync_delta,
            "esp32_delta": deltas,
            "stage_rate_is_diagnostic": False,
            "note": "Stage rates include GUI callback jitter; only unrecovered loss counters are used for link failure.",
        }

        # Behavior-response ratios are informative only.
        blink = stage_data.get("BLINK_5X")
        jaw = stage_data.get("JAW_CLENCH_3X")
        closed = stage_data.get("REST_EYES_CLOSED")

        frontal_names = {"Fp1","Fp2","F3","F4","F7","F8","Fz","FC3","FC4","FCz"}
        frontal_idx = [i for i,n in enumerate(names) if n in frontal_names]
        if blink is not None and frontal_idx:
            ratios = []
            for ch in frontal_idx:
                base = np.percentile(rest[:,ch], 95) - np.percentile(rest[:,ch], 5)
                act = np.percentile(blink[:,ch], 95) - np.percentile(blink[:,ch], 5)
                if base > 0:
                    ratios.append(float(act/base))
            if ratios:
                result["action_responses"]["blink_frontal_range_ratio_median"] = float(np.median(ratios))

        if jaw is not None:
            ratios = []
            for ch in range(16):
                b = hf_ratio_from_array(rest[:,ch])
                j = hf_ratio_from_array(jaw[:,ch])
                if b is not None and j is not None and b > 0:
                    ratios.append(float(j/b))
            if ratios:
                result["action_responses"]["jaw_hf_ratio_median"] = float(np.median(ratios))

        occ_names = {"O1","O2","Oz"}
        occ_idx = [i for i,n in enumerate(names) if n in occ_names]
        if closed is not None and occ_idx:
            ratios = []
            for ch in occ_idx:
                open_alpha = band_ratio_from_array(rest[:,ch], 8.0, 13.0, 1.0, 30.0)
                closed_alpha = band_ratio_from_array(closed[:,ch], 8.0, 13.0, 1.0, 30.0)
                if open_alpha is not None and closed_alpha is not None and open_alpha > 0:
                    ratios.append(float(closed_alpha/open_alpha))
            if ratios:
                result["action_responses"]["eyes_closed_alpha_ratio_median"] = float(np.median(ratios))

        # V19: completion refers to every planned physiological phase, not just
        # the fact that the GUI advanced to its final stage.
        incomplete_stages = []
        for ev in self.preflight_events:
            actual = float(ev.get('actual_duration_by_frames_s') or 0)
            planned = float(ev.get('planned_duration_s') or 0)
            if planned > 0 and actual < planned * 0.90:
                incomplete_stages.append(dict(code=ev.get('code'),
                    planned_s=planned, actual_s=actual))
        result['incomplete_stages'] = incomplete_stages
        if incomplete_stages:
            result['decision_reasons'].append(
                '存在未达到计划时长90%的验收阶段：' +
                '、'.join(str(e['code']) for e in incomplete_stages))

        # Conservative engineering readiness decision.
        link_ok = (
            not incomplete_stages
            and resync_delta == 0
            and deltas.get("scheduler_drops", 0) == 0
            and deltas.get("ring_overflow", 0) == 0
            and deltas.get("tcp_errors", 0) == 0
            and len(data) >= int(0.95 * FS * sum(float(x.get("planned_duration_s",0)) for x in self.preflight_events))
        )

        if not link_ok:
            result["decision_reasons"].append("采集/传输链路未达到250Hz附近稳定且零真实丢帧的工程要求")

        if not core_good:
            result["decision_reasons"].append("任务核心通道存在满量程、近满量程或平线")

        if vary_count < 12:
            result["decision_reasons"].append(f"睁眼静息阶段仅 {vary_count}/16 路达到‘有变化’，低于建议的12路")

        interference_high = False
        if med is not None:
            if med["s50"] == "HIGH" or med["s60"] == "HIGH" or med["sdrift"] == "HIGH":
                interference_high = True
                result["decision_reasons"].append("静息阶段存在明显工频或低频漂移，需要先检查电极/参考/环境")

        hard_fail = (not link_ok) or (not core_good) or (vary_count < 8)

        if hard_fail:
            result["decision"] = "NO_GO"
        elif vary_count >= 12 and not interference_high:
            result["decision"] = "ENGINEERING_GO"
            if not result["decision_reasons"]:
                result["decision_reasons"].append("链路、核心通道、总体通道数与静息干扰均达到当前工程预实验门槛")
        else:
            result["decision"] = "CHECK"

        return result

    def finish_preflight(self):
        if not self.preflight_active:
            return

        self.preflight_active = False
        if self.preflight_after_id is not None:
            try:
                self.after_cancel(self.preflight_after_id)
            except Exception:
                pass
            self.preflight_after_id = None

        rec = self.stream.stop_recording()
        self.write_preflight_events(aborted=False)

        try:
            self.preflight_report = self.analyze_preflight_result(rec["path"], rec)
            with open(os.path.join(self.session_dir, "preflight_report.json"), "w", encoding="utf-8") as f:
                json.dump(self.preflight_report, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.preflight_report = {
                "decision": "CHECK",
                "decision_reasons": [f"自动分析异常：{e}"],
            }

        try:
            zip_path = self.export_diagnostic_package(rec)
        except Exception as e:
            messagebox.showerror("导出失败", str(e))
            zip_path = ""

        decision = self.preflight_report.get("decision", "CHECK")
        reasons = self.preflight_report.get("decision_reasons", [])
        reason_text = "\n".join(f"• {r}" for r in reasons[:6])

        if self.preflight_window is not None and self.preflight_window.winfo_exists():
            for child in self.preflight_window.winfo_children():
                child.destroy()

            body = tk.Frame(self.preflight_window, bg="white")
            body.pack(fill="both", expand=True, padx=18, pady=18)

            color = {
                "ENGINEERING_GO": "#137333",
                "CHECK": "#b06000",
                "NO_GO": "#b3261e",
            }.get(decision, "#5f6368")

            title = {
                "ENGINEERING_GO": "工程验收：可以进入短时 Pilot",
                "CHECK": "工程验收：建议调整后再复测",
                "NO_GO": "工程验收：暂不建议进入正式脑电实验",
            }.get(decision, decision)

            tk.Label(
                body, text=title,
                bg="white", fg=color,
                font=("Microsoft YaHei", 17, "bold")
            ).pack(pady=(12, 10))

            tk.Label(
                body, text=reason_text or "已完成记录。",
                bg="#f8f9fa", fg="#3c4043",
                justify="left", wraplength=560,
                font=("Microsoft YaHei", 10),
                padx=12, pady=12
            ).pack(fill="x")

            tk.Label(
                body,
                text=(
                    "这个结论只是工程预实验门槛，不代表临床或算法有效性。\n"
                    "event_markers.csv 已记录每个动作对应的精确EEG帧范围。"
                ),
                bg="white", fg="#5f6368",
                justify="left", wraplength=560,
                font=("Microsoft YaHei", 9)
            ).pack(fill="x", pady=10)

            if zip_path:
                tk.Label(
                    body, text=f"ZIP：\n{zip_path}",
                    bg="#eef5ff", fg="#294e7a",
                    justify="left", wraplength=560,
                    font=("Consolas", 8),
                    padx=10, pady=8
                ).pack(fill="x", pady=6)

            ttk.Button(
                body, text="完成",
                command=self.close_preflight_dialog
            ).pack(pady=12)

        self.record_text.set("开机验收：已导出")

    def abort_preflight(self, reason="USER_ABORT"):
        if not self.preflight_active:
            self.close_preflight_dialog()
            return

        self.preflight_active = False
        if self.preflight_after_id is not None:
            try:
                self.after_cancel(self.preflight_after_id)
            except Exception:
                pass
            self.preflight_after_id = None

        # Close an active event at the current recorded frame.
        if self.preflight_events:
            last = self.preflight_events[-1]
            if "end_frame" not in last:
                rec_now = self.stream.recording_status()
                last["end_frame"] = int(rec_now["frames"])
                last["end_time_iso"] = datetime.now().isoformat(timespec="milliseconds")
                last["actual_frames"] = int(last["end_frame"] - last["start_frame"])
                last["actual_duration_by_frames_s"] = last["actual_frames"] / FS

        rec = self.stream.stop_recording()
        self.write_preflight_events(aborted=True, reason=reason)

        try:
            with open(os.path.join(self.session_dir, "preflight_report.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "decision": "ABORTED",
                        "decision_reasons": [reason],
                        "events": self.preflight_events,
                    },
                    f, ensure_ascii=False, indent=2
                )
            zip_path = self.export_diagnostic_package(rec)
        except Exception:
            zip_path = ""

        self.record_text.set("开机验收：已中止")
        if self.preflight_window is not None and self.preflight_window.winfo_exists():
            try:
                self.preflight_window.grab_release()
            except Exception:
                pass
            self.preflight_window.destroy()
        self.preflight_window = None

        messagebox.showinfo(
            "验收已中止",
            "已保存当前已记录的数据和动作标签。"
            + (f"\n\nZIP：\n{zip_path}" if zip_path else "")
        )

    # ========================================================
    # Offline recording / export package
    # ========================================================
    def safe_name(self, value):
        s = str(value).strip()
        for ch in '<>:"/\\|?* ':
            s = s.replace(ch, "_")
        return s or "unknown"

    def start_offline_recording(self):
        snap = self.stream.snapshot()
        if not snap["connected"]:
            messagebox.showwarning(
                "设备未连接",
                "请先让电脑连接 EEG_BENCH_RLD_AUDIT，并在平台中点击“连接设备”。\n"
                "离线记录不会依赖互联网，但必须先有EEG TCP数据。"
            )
            return

        if self.stream.recording_status()["active"]:
            messagebox.showinfo("正在记录", "当前已经在进行离线记录。")
            return

        os.makedirs(SESSION_ROOT, exist_ok=True)

        sid = self.safe_name(self.subject_id.get())
        task = self.safe_name(self.selected_task)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.session_dir = os.path.join(SESSION_ROOT, f"{stamp}_{sid}_{task}")
        os.makedirs(self.session_dir, exist_ok=True)
        self.session_started_at = datetime.now().isoformat(timespec="seconds")

        raw_path = os.path.join(self.session_dir, "raw_eeg.bin")
        self.stream.start_recording(raw_path)

        metadata = {
            "format_version": "EEG_PLATFORM_V13",
            "started_at": self.session_started_at,
            "subject_id": self.subject_id.get().strip(),
            "subject_name": self.subject_name.get().strip(),
            "task": self.selected_task,
            "nz_iz_cm": self.nz_iz.get(),
            "lpa_rpa_cm": self.lpa_rpa.get(),
            "head_circ_cm": self.head_circ.get(),
            "fs_hz": FS,
            "channels": TASKS[self.selected_task]["channels"],
            "reference_wiring": REFERENCE_WIRING,
            "ref_confirmed": bool(self.ref_confirm_var.get()),
            "rld_confirmed": bool(self.rld_confirm_var.get()),
            "rld_site": "manual_recording_not_specified",
            "frame_format": "52 bytes = AB CD + 16 x int24 little-endian + DC BA",
            "network": {"host": HOST, "tcp_port": PORT},
            "note": "raw_eeg.bin contains only validated 52-byte EEG frames exactly as received.",
        }

        with open(os.path.join(self.session_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        if os.path.exists(PROFILE_FILE):
            try:
                shutil.copy2(PROFILE_FILE, os.path.join(self.session_dir, "eeg_subject_profiles.json"))
            except Exception:
                pass

        self.record_text.set("离线记录：● 正在记录")
        messagebox.showinfo(
            "开始记录",
            "已开始离线保存完整EEG原始帧。\n\n"
            f"目录：\n{self.session_dir}\n\n"
            "测试过程中不需要互联网。完成后点击“停止并导出”。"
        )

    def stop_and_export_session(self):
        rec = self.stream.recording_status()

        # If the user did not start a full recording, still allow exporting
        # the current 5-second diagnostic snapshot.
        if not rec["active"] and not self.session_dir:
            os.makedirs(SESSION_ROOT, exist_ok=True)
            sid = self.safe_name(self.subject_id.get())
            task = self.safe_name(self.selected_task)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.session_dir = os.path.join(SESSION_ROOT, f"{stamp}_{sid}_{task}_snapshot")
            os.makedirs(self.session_dir, exist_ok=True)
            self.session_started_at = datetime.now().isoformat(timespec="seconds")

        if rec["active"]:
            rec = self.stream.stop_recording()

        try:
            zip_path = self.export_diagnostic_package(rec)
        except Exception as e:
            messagebox.showerror("导出失败", str(e))
            return

        self.record_text.set("离线记录：已导出")
        messagebox.showinfo(
            "诊断包已生成",
            "测试完成后可以断开 EEG_BENCH_RLD_AUDIT，重新连接正常互联网，"
            "然后把下面这个ZIP直接上传给我分析：\n\n"
            f"{zip_path}"
        )

    def export_diagnostic_package(self, rec_info):
        if not self.session_dir:
            raise RuntimeError("没有可导出的会话目录。")

        snap = self.stream.snapshot()
        status, status_error = self.poller.get()
        names = TASKS[self.selected_task]["channels"]

        # ---------------- last 5 s CSV ----------------
        csv_path = os.path.join(self.session_dir, "last_5s_snapshot.csv")
        max_n = max((len(a) for a in snap["data"]), default=0)
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["sample_index"] + [f"CH{i}_{names[i]}" for i in range(16)])
            for i in range(max_n):
                row = [i]
                for ch in range(16):
                    arr = snap["data"][ch]
                    idx = i - (max_n - len(arr))
                    row.append(int(arr[idx]) if idx >= 0 else "")
                w.writerow(row)

        # ---------------- quality snapshot ----------------
        quality_rows = []
        analyses = []
        for ch in range(16):
            q = channel_quality(snap["data"][ch])
            a = analyze_interference(snap["data"][ch])
            if a is not None:
                analyses.append((ch, a))
            quality_rows.append({
                "ch": ch,
                "electrode": names[ch],
                "state": q["state"],
                "current": q["current"],
                "span_2s": q["span"],
                "sat_percent": q["sat"],
                "rail_percent": q.get("rail", 0.0),
                "p27_db": None if a is None else a["p27"],
                "p50_db": None if a is None else a["p50"],
                "p60_db": None if a is None else a["p60"],
                "drift_ratio": None if a is None else a["drift"],
                "hf_ratio": None if a is None else a["hf"],
            })

        with open(os.path.join(self.session_dir, "quality_snapshot.csv"), "w", newline="", encoding="utf-8-sig") as f:
            cols = [
                "ch", "electrode", "state", "current", "span_2s",
                "sat_percent", "rail_percent", "p27_db", "p50_db",
                "p60_db", "drift_ratio", "hf_ratio"
            ]
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(quality_rows)

        summary = {
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "started_at": self.session_started_at,
            "subject_id": self.subject_id.get().strip(),
            "subject_name": self.subject_name.get().strip(),
            "task": self.selected_task,
            "ref_confirmed": bool(self.ref_confirm_var.get()),
            "rld_confirmed": bool(self.rld_confirm_var.get()),
            "reference_wiring": REFERENCE_WIRING,
            "screen": {
                "width": self.screen_w,
                "height": self.screen_h,
                "compact_ui": self.compact_ui,
            },
            "pc_stream": {
                "connected": snap["connected"],
                "fps_now": snap["fps"],
                "total_frames": snap["total_frames"],
                "resync_bytes": snap["resync_bytes"],
                "error": snap["error"],
            },
            "esp32_status": status,
            "esp32_status_error": status_error,
            "recording": rec_info,
            "quality": quality_rows,
            "preflight": self.preflight_report,
            "scene": self.preflight_scene if self.preflight_report is not None else None,
            "rld_site": self.preflight_rld_site if self.preflight_report is not None else None,
        }

        if analyses:
            keys = ["p27", "p50", "p60", "drift", "hf"]
            summary["environment_median"] = {
                key: float(np.median([a[key] for _, a in analyses]))
                for key in keys
            }
            summary["environment_valid_channels"] = [ch for ch, _ in analyses]

        with open(os.path.join(self.session_dir, "session_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # Save any Matplotlib views that currently exist.
        try:
            if hasattr(self, "quality_fig"):
                self.quality_fig.savefig(
                    os.path.join(self.session_dir, "quality_waveform.png"),
                    dpi=140, bbox_inches="tight"
                )
        except Exception:
            pass

        try:
            if hasattr(self, "psd_fig"):
                self.psd_fig.savefig(
                    os.path.join(self.session_dir, "psd.png"),
                    dpi=140, bbox_inches="tight"
                )
        except Exception:
            pass

        try:
            if hasattr(self, "filtered_fig"):
                self.filtered_fig.savefig(
                    os.path.join(self.session_dir, "filtered_waveform.png"),
                    dpi=140, bbox_inches="tight"
                )
        except Exception:
            pass

        readme = (
            "16CH EEG Platform v1.1 offline diagnostic package\n\n"
            "Recommended upload files for analysis:\n"
            "1) session_summary.json      - session / link / quality / interference summary\n"
            "2) quality_snapshot.csv      - per-channel quality and interference metrics\n"
            "3) last_5s_snapshot.csv      - latest 5 seconds of 16-channel raw ADC counts\n"
            "4) raw_eeg.bin               - full session, if 'Start offline recording' was used\n"
            "5) PNG plots                 - available plots captured at export time\n"
            "6) event_markers.csv          - exact frame ranges for guided actions (if preflight was used)\n"
            "7) preflight_report.json      - engineering GO/CHECK/NO_GO summary (if preflight was used)\n\n"
            "raw_eeg.bin protocol:\n"
            "52 bytes/frame: AB CD + CH0..CH15 each 3-byte signed little-endian + DC BA\n"
            "Nominal complete-frame rate: 250 Hz\n\n"
            "Workflow while the EEG AP has no Internet:\n"
            "Collect and export locally first. After the test, disconnect EEG_BENCH_RLD_AUDIT, "
            "reconnect normal Internet, then upload the generated ZIP for analysis.\n"
        )
        with open(os.path.join(self.session_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(readme)

        # Make a single ZIP beside the session folder.
        zip_base = self.session_dir.rstrip("\\/")
        zip_path = shutil.make_archive(zip_base, "zip", self.session_dir)
        return zip_path

    # ========================================================
    # UI refresh
    # ========================================================
    def refresh_ui(self):
        self.after(100,self.refresh_ui)  # Schedule before rendering: a widget error cannot kill health updates.
        snap = self.stream.snapshot()
        status, _ = self.poller.get()

        rec = self.stream.recording_status()
        if rec["active"]:
            secs = 0
            if rec["started_at"]:
                secs = int(max(0, time.time() - rec["started_at"]))
            self.record_text.set(f"离线记录：● {rec['frames']}帧｜{secs}s")
        elif self.session_dir and self.record_text.get().startswith("离线记录：●"):
            self.record_text.set("离线记录：已停止")

        if snap["connected"]:
            self.conn_text.set("设备 ● 已连接")
        elif snap["error"]:
            self.conn_text.set(f"设备断开：{snap['error']}")
        else:
            self.conn_text.set("设备未连接")

        drops = snap.get("sequence_gaps", "--")
        self.signal_text.set(f"采样 {snap['fps']} Hz｜丢帧 {drops}｜resync {snap['resync_bytes']}")

        if self.current_page == "quality":
            self.refresh_quality(snap, status)
        elif self.current_page == "environment":
            now = time.perf_counter()
            if now - self.last_env_update >= 1.0:
                self.last_env_update = now
                self.refresh_environment(snap)


    def refresh_quality(self, snap, status):
        if not hasattr(self, "quality_tree") or not self.quality_tree.winfo_exists():
            return
        data = snap["data"]
        live_fs = float(snap.get("fps") or FS)
        if not np.isfinite(live_fs) or live_fs <= 0:
            live_fs = float(FS)
        names = TASKS[self.selected_task]["channels"]
        vary = sat = rail = flat = wait = 0
        for ch in range(16):
            arr = data[ch]
            q = channel_quality(arr)
            if q["state"] == "VARY": vary += 1
            elif q["state"] == "SAT": sat += 1
            elif q["state"] == "RAIL": rail += 1
            elif q["state"] == "FLAT": flat += 1
            else: wait += 1
            state_cn = {
                "WAIT": "待数据",
                "SAT": "满量程",
                "RAIL": "近满量程",
                "FLAT": "近乎平线",
                "VARY": "有变化",
            }.get(q["state"], q["state"])
            self.quality_tree.item(str(ch), values=(
                f"CH{ch}", names[ch],
                q["current"] if q["state"] != "WAIT" else "-",
                q["span"] if q["state"] != "WAIT" else "-",
                f"{q['sat']:.1f}%" if q["state"] != "WAIT" else "-",
                state_cn,
            ))
            if len(arr) > 0:
                n = len(arr)
                x = np.arange(-n + 1, 1, dtype=np.float64) / live_fs
                center = np.median(arr)
                dev = arr - center
                scale = np.percentile(np.abs(dev), 95)
                if scale < 1:
                    scale = 1.0
                y = dev / scale * 0.33 + (15 - ch)
                self.quality_lines[ch].set_data(x, y)
            else:
                self.quality_lines[ch].set_data([], [])
        if snap["connected"]:
            drop = status.get("scheduler_drops", 0) if status else "--"
            ring = status.get("ring_overflow", 0) if status else "--"
            quality_tail = (
                f"当前还不足 {MIN_ENV_CHANNELS} 个有变化通道：第5页可预览，但诊断结果暂不生效。"
                if vary < MIN_ENV_CHANNELS
                else "已达到频谱/干扰工程筛查的最小通道数，可以进行诊断。"
            )
            ref_state = "REF✓" if self.ref_confirm_var.get() else "REF未确认"
            rld_state = "RLD✓" if self.rld_confirm_var.get() else "RLD未确认"
            self.quality_summary.set(
                f"有变化 {vary}/16；满量程 {sat}；近满量程 {rail}；近乎平线 {flat}；待数据 {wait}\n"
                f"参考链：{ref_state}；{rld_state}\n"
                f"链路：{snap['fps']} Hz；drop {drop}；ring {ring}；resync {snap['resync_bytes']}\n"
                + quality_tail
            )
            self.env_next_btn.configure(state="normal")
        else:
            self.quality_summary.set("设备未连接。请先让PC连接 EEG_BENCH_RLD_AUDIT，然后点击“连接设备”。")
            self.env_next_btn.configure(state="normal")
        self.quality_canvas.draw_idle()

    def refresh_environment(self, snap):
        if not hasattr(self, "env_vars"):
            return

        data = snap["data"]
        live_fs = float(snap.get("fps") or FS)
        if not np.isfinite(live_fs) or live_fs <= 0:
            live_fs = float(FS)
        vary_now = sum(
            1 for ch in range(16)
            if channel_quality(data[ch])["state"] == "VARY"
        )

        refs_ok = self.ref_confirm_var.get() and self.rld_confirm_var.get()

        if hasattr(self, "env_gate_var"):
            if not snap["connected"]:
                self.env_gate_var.set(
                    "离线预览：未连接EEG。可以完整查看界面，但不会生成有效PSD/干扰结论。"
                )
            elif not refs_ok:
                self.env_gate_var.set(
                    "仅预览：EEG已连接，但REF/RLD尚未同时确认。浮空/缺参考时的50Hz和漂移不能代表真实环境干扰。"
                )
            elif vary_now < MIN_ENV_CHANNELS:
                self.env_gate_var.set(
                    f"等待信号质量：当前“有变化”通道 {vary_now}/{MIN_ENV_CHANNELS}；继续调整电极并静止采集。"
                )
            else:
                self.env_gate_var.set(
                    f"诊断条件已满足：REF/RLD已确认，当前“有变化”通道 {vary_now} 路。继续静止采集，指标每秒更新。"
                )

        analyses = []
        for ch in range(16):
            a = analyze_interference(data[ch], fs=live_fs)
            if a is not None:
                analyses.append(a)

        if analyses:
            med = {}
            for key in ["p27", "p50", "p60", "drift", "hf"]:
                med[key] = float(np.median([a[key] for a in analyses]))
            s27 = classify_prominence(med["p27"])
            s50 = classify_prominence(med["p50"])
            s60 = classify_prominence(med["p60"])
            sd = classify_ratio(med["drift"], 0.25, 0.50)
            sh = classify_ratio(med["hf"], 0.20, 0.35)
            self.env_vars["p27"].set(f"{med['p27']:+.1f} dB  {s27}")
            self.env_vars["p50"].set(f"{med['p50']:+.1f} dB  {s50}")
            self.env_vars["p60"].set(f"{med['p60']:+.1f} dB  {s60}")
            self.env_vars["drift"].set(f"{med['drift']*100:.1f}%  {sd}")
            self.env_vars["hf"].set(f"{med['hf']*100:.1f}%  {sh}")

            if not snap["connected"] or not refs_ok:
                self.env_vars["overall"].set("仅预览；参考链未满足")
            elif len(analyses) >= MIN_ENV_CHANNELS:
                states = [s27, s50, s60, sd, sh]
                overall = "HIGH" if "HIGH" in states else ("CHECK" if "CHECK" in states else "GOOD")
                self.env_vars["overall"].set(f"{overall}；可分析通道 {len(analyses)}")
            else:
                self.env_vars["overall"].set(f"数据不足；{len(analyses)}/{MIN_ENV_CHANNELS} 通道")
        else:
            for key in self.env_vars:
                self.env_vars[key].set("等待VARY数据")

        try:
            selected = int(self.env_channel_var.get().split()[0].replace("CH", ""))
        except Exception:
            selected = 0
        arr = data[selected]
        a = analyze_interference(arr, fs=live_fs)
        if a is None:
            self.psd_line.set_data([], [])
            self.filtered_line.set_data([], [])
            self.env_detail_var.set("当前选择通道尚未达到 VARY 或不足4秒数据；请先实际连接干电极并检查 REF/RLD，再观察。")
            self.psd_canvas.draw_idle()
            self.filtered_canvas.draw_idle()
            return

        f = a["f"]
        pxx = a["pxx"]
        mask = (f >= 0.2) & (f <= 100)
        ydb = 10.0 * np.log10(np.maximum(pxx[mask], np.finfo(float).tiny))
        self.psd_line.set_data(f[mask], ydb)
        if len(ydb):
            lo, hi = float(np.min(ydb)), float(np.max(ydb))
            if hi - lo < 10:
                hi = lo + 10
            self.psd_ax.set_ylim(lo - 3, hi + 3)

        xraw = np.asarray(arr[-min(len(arr), BUFFER_SAMPLES):], dtype=np.float64)
        try:
            filtered = signal.sosfiltfilt(signal.butter(4, [0.5, 40.0], btype="bandpass", fs=live_fs, output="sos"), xraw)
        except Exception:
            filtered = xraw - np.median(xraw)
        t = np.arange(-len(filtered) + 1, 1, dtype=np.float64) / live_fs
        self.filtered_line.set_data(t, filtered)
        self.filtered_ax.set_xlim(-WINDOW_SEC, 0)
        if len(filtered):
            p1, p99 = np.percentile(filtered, [1, 99])
            if p99 <= p1:
                p1, p99 = p1 - 1, p99 + 1
            pad = (p99 - p1) * 0.15
            self.filtered_ax.set_ylim(p1 - pad, p99 + pad)

        names = TASKS[self.selected_task]["channels"]
        validity = "有效筛查" if (snap["connected"] and refs_ok and vary_now >= MIN_ENV_CHANNELS) else "仅预览/未满足参考条件"
        self.env_detail_var.set(
            f"{validity}；CH{selected} {names[selected]}；"
            f"27.7Hz {a['p27']:+.1f}dB {a['s27']}；50Hz {a['p50']:+.1f}dB {a['s50']}；"
            f"60Hz {a['p60']:+.1f}dB {a['s60']}；低频漂移 {a['drift']*100:.1f}% {a['sdrift']}；"
            f"高频噪声/肌电 {a['hf']*100:.1f}% {a['shf']}。\n"
            f"频率轴按设备窗口平均 {live_fs:.2f} Hz计算；掉帧或剧烈抖动时仅作预览，250Hz达标需另行验收。"
        )
        self.psd_canvas.draw_idle()
        self.filtered_canvas.draw_idle()

    # --------------------------------------------------------
    def on_close(self):
        self.preflight_active = False
        if self.preflight_after_id is not None:
            try:
                self.after_cancel(self.preflight_after_id)
            except Exception:
                pass
            self.preflight_after_id = None
        try:
            self.stream.stop_recording()
        except Exception:
            pass
        self.stream.stop()
        self.poller.stop()
        self.destroy()





# ============================================================
# V18 explicit checkbox control
# The previously used ttk indicator could be displayed as an X by themes.
# This widget draws its own square and checkmark consistently on Windows.
# ============================================================
class ClearCheckbox(tk.Frame):
    def __init__(self, master, text, variable, bg=None, **kwargs):
        bg = bg or master.cget('bg')
        super().__init__(master, bg=bg, **kwargs)
        self.variable = variable
        self.label_text = text
        self._bg_color = bg
        self.indicator = tk.Canvas(self, width=23, height=23,
                                   bg=bg, highlightthickness=0, bd=0,
                                   cursor='hand2', takefocus=True)
        self.indicator.pack(side='left', padx=(1, 4))
        self.text_label = tk.Label(self, text='', bg=bg, anchor='w',
                                   font=('Microsoft YaHei', 10), cursor='hand2')
        self.text_label.pack(side='left')
        for control in (self, self.indicator, self.text_label):
            control.bind('<Button-1>', self._toggle)
        self.indicator.bind('<space>', self._toggle)
        self._trace_token = variable.trace_add('write', self._refresh)
        self._refresh()

    def _toggle(self, event=None):
        self.variable.set(not bool(self.variable.get()))
        return 'break'

    def _refresh(self, *_):
        checked = bool(self.variable.get())
        c = self.indicator
        c.delete('all')
        if checked:
            c.create_rectangle(2, 2, 20, 20, fill='#16a34a',
                               outline='#15803d', width=2)
            c.create_line(6, 11, 10, 15, 17, 7, fill='white',
                          width=2.5, capstyle='round', joinstyle='round')
            self.text_label.config(text=f'{self.label_text}  [已开启]', fg='#14532d')
        else:
            c.create_rectangle(2, 2, 20, 20, fill='white',
                               outline='#64748b', width=2)
            self.text_label.config(text=f'{self.label_text}  [已关闭]', fg='#475569')

    def destroy(self):
        try:
            self.variable.trace_remove('write', self._trace_token)
        except Exception:
            pass
        super().destroy()


# ============================================================
# V13 integrated experiment plugin layer
# Continues the full V11 shell, wear guidance, plots, PSD,
# guided preflight, offline recording and export unchanged.
# ============================================================
PLUGIN_DIR = Path(BASE_DIR) / "eeg_plugins"
PLUGIN_API_SUPPORTED = (1, 2)


def pack_sim_frame(values):
    buf = bytearray(52)
    buf[:2] = HEADER
    buf[-2:] = FOOTER
    for i, value in enumerate(values):
        x = int(max(ADC_MIN, min(ADC_MAX, int(value)))) & 0xFFFFFF
        j = 2 + i*3
        buf[j:j+3] = bytes((x & 255, (x>>8) & 255, (x>>16) & 255))
    return bytes(buf)


class PluginSimulationStream(LegacyEEGStream):
    """Runs the exact EEGStream recorder interface with explicitly simulated frames."""
    def __init__(self, state_source, channel_source):
        super().__init__()
        self.state_source = state_source
        self.channel_source = channel_source
        self.rng = np.random.default_rng(20261012)

    def worker(self):
        t0 = time.perf_counter()
        n = 0
        self.connected = True
        try:
            while not self.stop_event.is_set():
                due = t0 + n / FS
                now = time.perf_counter()
                if now < due:
                    time.sleep(min(due-now, 0.003))
                    continue
                # Limit catch-up after host GUI stalls.
                if now-due > 0.2:
                    t0 = now-n/FS
                t = n / FS
                phase = self.state_source() or {}
                names = self.channel_source() or TASKS['广域脑电']['channels']
                eyes = phase.get('eyes', 'open')
                code = str(phase.get('code',''))
                v = self.rng.normal(0, 550, 16) + 170*np.sin(2*np.pi*2.4*t)
                v += 35*np.sin(2*np.pi*50*t)
                for ch, name in enumerate(names):
                    if name in ('O1','Oz','O2'):
                        a = 4500 if eyes == 'closed' else 950
                        v[ch] += a*np.sin(2*np.pi*10.1*t + .2*ch)
                    if name in ('C3','C4','Cz','FCz'):
                        v[ch] += 1300*np.sin(2*np.pi*10.8*t + .08*ch)
                    if 'BLINK' in code and name in ('Fp1','Fp2'):
                        v[ch] += 4500*max(0,math.sin(2*np.pi*.8*t))
                    if 'JAW' in code:
                        v[ch] += 750*np.sin(2*np.pi*70*t)
                frame = pack_sim_frame(v)
                with self.lock:
                    for ch, value in enumerate(v):
                        self.buffers[ch].append(int(value))
                    self.total_frames += 1
                    self.frame_times.append(time.perf_counter())
                    if self.record_fp is not None:
                        self.record_fp.write(frame)
                        self.record_frames += 1
                        if self.record_frames % 250 == 0:
                            self.record_fp.flush()
                n += 1
        except Exception as ex:
            self.error = f'SIMULATION: {type(ex).__name__}: {ex}'
        finally:
            self.connected = False
            with self.lock:
                if self.record_fp is not None:
                    self.record_fp.flush()
                    self.record_fp.close()
                    self.record_fp = None


class IntegratedPluginContext:
    """Compatible with the existing V5/V6 PLUGIN_API 1/2 interface."""
    def __init__(self, app, plugin):
        self.app = app
        self.plugin = plugin

    @property
    def fs(self): return FS
    @property
    def channel_names(self): return list(TASKS[self.app.selected_task]['channels'])
    @property
    def session_dir(self): return Path(self.app.plugin_session_dir)
    @property
    def base_dir(self): return Path(BASE_DIR)
    @property
    def is_simulation(self):
        return (self.app.plugin_source == 'SIMULATED' if self.app.plugin_source
                else bool(self.app.plugin_sim_var.get()))

    def get_data(self):
        # During recording this returns the last 5s only; in analyze() the
        # full recorded data is passed separately as the data parameter.
        rec = self.app.plugin_receiver
        if rec is None: return np.empty((0,16), dtype=np.int32)
        snap = rec.snapshot()
        n = min((len(arr) for arr in snap['data']), default=0)
        if not n: return np.empty((0,16), dtype=np.int32)
        return np.stack([np.asarray(a[-n:],dtype=np.int32) for a in snap['data']],axis=1)

    def get_events(self): return [dict(e) for e in self.app.plugin_events]

    def add_marker(self, event, note='', payload=None):
        self.app.plugin_add_marker(event, note, payload)


def import_eeg_plugin(path):
    path = Path(path)
    name = 'eeg_ext_' + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, str(path))
    if not spec or not spec.loader:
        raise RuntimeError('无法读取插件模块')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    api = getattr(module, 'PLUGIN_API', None)
    info = getattr(module, 'PLUGIN_INFO', None)
    if api not in PLUGIN_API_SUPPORTED:
        raise RuntimeError(f'PLUGIN_API={api} 不兼容，支持 API1/API2')
    if not isinstance(info, dict) or any(not info.get(k) for k in ('id','name','version')):
        raise RuntimeError('PLUGIN_INFO 必须包含 id/name/version')
    if not callable(getattr(module, 'build_protocol', None)):
        raise RuntimeError('插件缺少 build_protocol(fast_mode=False)')
    return dict(path=path, module=module, info=info, api=api)



# ============================================================
# V14 Participant Presentation: no operator chrome within EEG stimuli
# ============================================================
class ParticipantStimulusWindow:
    """A movable participant display; F11 fullscreen, Escape windowed.

    No operator progress bar, task statistics, EEG widgets or countdown are
    shown during analyzed stages. For an external projector, drag the window
    to the second display and press F11.
    """
    def __init__(self, app):
        self.app = app
        self.win = tk.Toplevel(app)
        self.win.title('EEG受试者刺激窗口 - F11全屏 / Esc退出全屏')
        self.win.geometry('1120x720+95+75')
        self.win.minsize(640, 420)
        self.win.configure(bg='#101722')
        self.fullscreen = False
        self.phase = {}
        self.text = '+'
        self.active = False
        self.win.bind('<F11>', self.toggle_fullscreen)
        self.win.bind('<Escape>', self.exit_fullscreen)
        self.win.protocol('WM_DELETE_WINDOW', self.hide)
        self.canvas = tk.Canvas(self.win, bg='#101722', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda event:self.paint())
        self.paint()

    def exists(self):
        try:
            return bool(self.win.winfo_exists())
        except tk.TclError:
            return False

    def show(self):
        self.win.deiconify()
        self.win.lift()
        self.paint()

    def hide(self):
        self.win.withdraw()
        try:self.app.plugin_present_status.set('刺激窗口已隐藏。实验继续采集；可重新打开。')
        except Exception:pass

    def toggle_fullscreen(self, event=None):
        self.fullscreen = not self.fullscreen
        self.win.attributes('-fullscreen', self.fullscreen)
        self.paint()
        return 'break'

    def exit_fullscreen(self, event=None):
        if self.fullscreen:
            self.fullscreen=False
            self.win.attributes('-fullscreen', False)
            self.paint()
        else:
            self.hide()
        return 'break'

    def render(self, phase, text, active=False):
        self.phase = dict(phase or {})
        self.text = str(text or '')
        self.active = bool(active)
        self.paint()
        # This timestamps HOST-side display-command dispatch, not the
        # physical screen photon onset. Precise ERP work requires a photodiode.
        self.canvas.update_idletasks()
        return time.perf_counter_ns()

    def paint(self):
        if not self.exists():return
        c=self.canvas
        c.delete('all')
        w=max(500,c.winfo_width())
        h=max(330,c.winfo_height())
        c.create_rectangle(0,0,w,h,fill='#101722',outline='')
        if not self.active:
            title='脑电实验刺激窗口'
            c.create_text(w/2,h*.38,text=title,fill='#e8edf5',
                          font=('Microsoft YaHei',max(21,int(min(w,h)*.047)),'bold'))
            c.create_text(w/2,h*.58,text='等待开始  |  F11全屏  |  Esc退出',fill='#a9bacd',
                          font=('Microsoft YaHei',max(14,int(min(w,h)*.026))))
            return

        p=self.phase
        center=self.text
        code=str(p.get('code','')).upper()
        instruction_phase=(not bool(p.get('analyze',False)) and
                           (code in ('SETTLE','FOCUS_PREP','FEEDBACK','REST','TRANS_CLOSE1',
                                     'TRANS_OPEN1') or code.startswith('TRANS_') or code.endswith('_PREP')))
        # Never display the operator status / remaining countdown in an
        # analyzed phase: it can introduce additional visual ERP cues.
        font_size=int(min(w*.19, h*.27))
        if len(center)>4:font_size=int(min(w*.10,h*.18))
        font_size=max(32,font_size)
        c.create_text(w/2,h*(.47 if instruction_phase else .50),text=center or '',
                      fill='#f3f7fc',font=('Microsoft YaHei',font_size,'bold'),
                      justify='center',width=w*.86)
        if instruction_phase:
            phase_title=str(p.get('name',''))
            c.create_text(w/2,h*.15,text=phase_title,fill='#b6cae3',
                          font=('Microsoft YaHei',max(18,int(min(w,h)*.039)),'bold'))
            instruction=str(p.get('instruction',''))
            c.create_text(w/2,h*.80,text=instruction,fill='#d4dfef',
                          font=('Microsoft YaHei',max(14,int(min(w,h)*.029))),
                          width=w*.79,justify='center')

class EEGPlatformV13(EEGPlatform):
    def __init__(self):
        self.plugin_sim_var = None
        super().__init__()
        self.plugin_sim_var = tk.BooleanVar(value=False)
        self.plugin_fast_var = tk.BooleanVar(value=False)
        self._v18_capture_mode = tk.StringVar(value='')
        self._v18_mode_status_label = None
        self.plugin_sim_var.trace_add('write', self._v18_update_capture_mode)
        self.plugin_fast_var.trace_add('write', self._v18_update_capture_mode)
        self._v18_update_capture_mode()
        self.plugin_name_var = tk.StringVar(value='')
        self.plugin_stage_var = tk.StringVar(value='等待开始')
        self.plugin_timer_var = tk.StringVar(value='')
        self.plugin_stimulus_var = tk.StringVar(value='+')
        self.plugin_instruction_var = tk.StringVar(value='请选择一个已导入的实验插件，直接开始真人采集；软件演练使用单独入口。')
        self.plugin_status_var = tk.StringVar(value='主平台的原有 5 步保持不变。')
        self.plugin_stream_var = tk.StringVar(value='没有正在运行的插件实验')
        self.plugin_files = []
        self.plugin_selected = None
        self.plugin_running = False
        self.plugin_receiver = None
        self.plugin_session_dir = None
        self.plugin_protocol = []
        self.plugin_idx = -1
        self.plugin_events = []
        self.extra_markers = []
        self.plugin_state = {}
        self.plugin_phase_start_ns = None
        self.plugin_phase_end_ns = None
        self.plugin_timeline_done = set()
        self.plugin_after_id = None
        self.plugin_start_ns = None
        self.plugin_source = ''
        self.plugin_abort_reason = ''
        self.plugin_result = {}
        self.scan_plugin_files()

    def on_step_clicked(self, idx):
        if self.plugin_running:
            messagebox.showinfo('实验正在运行', '请先完成或中止当前插件实验，再切换到其他页面。')
            return
        if idx == 5:
            self.show_plugin_page()
            return
        if self.plugin_running:
            messagebox.showinfo('实验正在运行', '请先完成或中止当前插件实验，再切换到其他页面。')
            return
        return super().on_step_clicked(idx)

    def _v18_update_capture_mode(self, *_):
        if not hasattr(self, 'plugin_fast_var') or self.plugin_fast_var is None:
            return
        sim = bool(self.plugin_sim_var.get())
        fast = bool(self.plugin_fast_var.get())
        if sim:
            origin = '采集来源：模拟 EEG（不是真实脑电）'
            bg, fg = '#fff2e6', '#9a3412'
        else:
            origin = '采集来源：真实 ESP32-S3 / LH001（Wi-Fi TCP）'
            bg, fg = '#e9f8f0', '#166534'
        speed = ('快速软件验收流程' if sim and fast else
                 '正式完整实验流程' if not fast else
                 '正式完整实验流程（真实采集自动忽略快速勾选）')
        self._v18_capture_mode.set(origin + '。' + speed)
        label = self._v18_mode_status_label
        if label is not None:
            try:
                if label.winfo_exists():
                    label.config(bg=bg, fg=fg)
            except tk.TclError:
                pass

    def show_plugin_page(self):
        self.clear_body()
        self.set_step(5)
        self.current_page = 'plugins'
        root = tk.Frame(self.body,bg='white',padx=18,pady=14)
        root.pack(fill='both',expand=True)
        tk.Label(root,text='实验插件中心',bg='white',fg='#172b4d',
                 font=('Microsoft YaHei',20,'bold')).pack(anchor='w')
        tk.Label(root,text='统一使用主平台的16通道布局、250Hz采集、原始帧记录及Session。插件仅负责实验流程、刺激事件和分析。',
                 bg='white',fg='#64748b',font=('Microsoft YaHei',10),wraplength=1050,justify='left').pack(anchor='w',pady=(3,13))
        controls = tk.Frame(root,bg='white')
        controls.pack(fill='x',pady=(0,7))
        tk.Label(controls,text='已安装插件',bg='white',font=('Microsoft YaHei',10)).pack(side='left')
        self.plugin_combo = ttk.Combobox(controls,state='readonly',width=34,textvariable=self.plugin_name_var)
        self.plugin_combo.pack(side='left',padx=7)
        self.plugin_combo.bind('<<ComboboxSelected>>',self.plugin_selected_changed)
        ttk.Button(controls,text='导入插件 .py',command=self.import_plugin_dialog).pack(side='left',padx=3)
        ttk.Button(controls,text='批量导入',command=self.import_plugin_batch).pack(side='left',padx=3)
        ttk.Button(controls,text='刷新插件',command=self.scan_plugin_files).pack(side='left',padx=3)

        mode = tk.Frame(root,bg='#f3f6fc',padx=10,pady=8)
        mode.pack(fill='x',pady=5)
        capture_state_bar=tk.Frame(root,bg='white')
        capture_state_bar.pack(fill='x',after=mode)
        self._v18_mode_status_label=tk.Label(
            capture_state_bar, textvariable=self._v18_capture_mode,
            font=('Microsoft YaHei',10,'bold'), anchor='w', padx=12,pady=6)
        self._v18_mode_status_label.pack(fill='x')
        self._v18_update_capture_mode()
        ttk.Button(mode,text='切回真人采集',command=lambda:self.set_capture_mode(False)).pack(side='left',padx=4)
        ttk.Button(mode,text='软件演练…',command=self.enter_simulation).pack(side='left',padx=4)
        ttk.Button(mode,text='开始所选实验',command=self.start_plugin_protocol).pack(side='right',padx=4)
        ttk.Button(mode,text='中止并保存',command=self.abort_plugin_protocol).pack(side='right',padx=4)
        self.plugin_meta_label=tk.Label(root,bg='white',fg='#475569',wraplength=1080,
                                        font=('Microsoft YaHei',10),justify='left',anchor='w')
        self.plugin_meta_label.pack(fill='x',pady=9)

        cue = tk.Frame(root,bg='#f7faff',highlightbackground='#dfe9f8',highlightthickness=1)
        cue.pack(fill='both',expand=True,pady=(5,10))
        tk.Label(cue,textvariable=self.plugin_stage_var,bg='#f7faff',fg='#2563eb',
                 font=('Microsoft YaHei',21,'bold')).pack(pady=(20,5))
        tk.Label(cue,textvariable=self.plugin_timer_var,bg='#f7faff',fg='#0f172a',
                 font=('Microsoft YaHei',26,'bold')).pack(pady=(0,3))
        tk.Label(cue,textvariable=self.plugin_stimulus_var,bg='#f7faff',fg='#1e293b',
                 font=('Microsoft YaHei',42,'bold')).pack(expand=True)
        tk.Label(cue,textvariable=self.plugin_instruction_var,bg='#eaf2ff',fg='#334155',
                 wraplength=950,justify='center',padx=14,pady=11,
                 font=('Microsoft YaHei',12,'bold')).pack(fill='x',padx=14,pady=(3,14))
        tk.Label(root,textvariable=self.plugin_stream_var,bg='white',fg='#0f766e',
                 font=('Microsoft YaHei',10)).pack(anchor='w')
        tk.Label(root,textvariable=self.plugin_status_var,bg='white',fg='#475569',
                 font=('Microsoft YaHei',9),wraplength=1080,justify='left').pack(anchor='w',pady=(3,0))
        self.plugin_selected_changed()

    def scan_plugin_files(self):
        if self.plugin_running: return self.plugin_files
        PLUGIN_DIR.mkdir(parents=True,exist_ok=True)
        loaded=[]; errors=[]; ids=set()
        for p in sorted(PLUGIN_DIR.glob('*.py')):
            if p.name.startswith('_'):continue
            try:
                plugin=import_eeg_plugin(p)
                if plugin['info']['id'] in ids:
                    errors.append(f'{p.name}: ID重复'); continue
                ids.add(plugin['info']['id']); loaded.append(plugin)
            except Exception as ex:
                errors.append(f'{p.name}: {ex}')
        oldid = self.plugin_selected['info']['id'] if self.plugin_selected else None
        self.plugin_files = loaded
        self.plugin_selected = next((p for p in loaded if p['info']['id']==oldid),loaded[0] if loaded else None)
        if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():
            self.plugin_combo['values']=[p['info']['name']+' v'+str(p['info']['version']) for p in loaded]
            if self.plugin_selected:
                self.plugin_combo.current(loaded.index(self.plugin_selected))
            else:
                self.plugin_name_var.set('')
            self.plugin_selected_changed()
        if self.plugin_status_var:
            self.plugin_status_var.set(f'已识别 {len(loaded)} 个插件；目录：{PLUGIN_DIR}' + (f'；错误：{errors[:2]}' if errors else ''))
        return loaded

    def plugin_selected_changed(self, event=None):
        if self.plugin_running: return
        if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():
            idx=self.plugin_combo.current()
            if 0 <= idx < len(self.plugin_files): self.plugin_selected=self.plugin_files[idx]
        p=self.plugin_selected
        if p is None:
            text='没有插件。可以导入之前已验证的 Alpha、SleepMusic、FocusRelax 三个插件。'
        else:
            meta=p['info']
            text=(f"{meta.get('name')}  |  API {p['api']}  |  任务布局：{meta.get('layout','未声明')}\n"
                  f"关键通道：{', '.join(meta.get('required_channels',[])) or '未指定'}  |  文件：{p['path'].name}\n"
                  f"{meta.get('description','')}")
        if hasattr(self,'plugin_meta_label') and self.plugin_meta_label.winfo_exists():
            self.plugin_meta_label.config(text=text)

    def _install_plugins(self, paths):
        if self.plugin_running:
            messagebox.showwarning('运行中','请先完成当前实验。');return
        PLUGIN_DIR.mkdir(parents=True,exist_ok=True)
        success=[]; errors=[]
        for item in paths:
            try:
                source=Path(item)
                candidate=import_eeg_plugin(source)
                destination=PLUGIN_DIR / source.name
                if source.resolve()!=destination.resolve():
                    if destination.exists() and not messagebox.askyesno('覆盖插件',f'{destination.name} 已存在，是否更新？'):
                        continue
                    shutil.copy2(source,destination)
                success.append(candidate['info']['name'])
            except Exception as e: errors.append(f'{Path(item).name}: {e}')
        self.scan_plugin_files()
        messagebox.showinfo('插件导入',f'成功：{len(success)}\n'+ '\n'.join(success[:10]) +
                            (('\n错误：\n'+'\n'.join(errors[:5])) if errors else ''))

    def import_plugin_dialog(self):
        p=filedialog.askopenfilename(title='导入实验插件',filetypes=[('Python plugin','*.py')])
        if p:self._install_plugins([p])

    def import_plugin_batch(self):
        paths=filedialog.askopenfilenames(title='批量导入实验插件',filetypes=[('Python plugins','*.py')])
        if paths:self._install_plugins(paths)

    def plugin_add_marker(self, event, note='', payload=None):
        rec = self.plugin_receiver
        frame = rec.recording_status()['frames'] if rec else 0
        self.extra_markers.append(dict(
            event=str(event),note=str(note),frame=int(frame),elapsed_s=frame/FS,
            mono_ns=time.perf_counter_ns(),wall_time=datetime.now().isoformat(timespec='milliseconds'),
            phase_code=self.plugin_state.get('code',''),payload=payload or {}
        ))

    def start_plugin_protocol(self):
        if self.plugin_running:
            return messagebox.showwarning('正在运行','当前插件实验尚未结束。')
        if self.preflight_active:
            return messagebox.showwarning('预检中','请先完成一键开机验收。')
        if not self.plugin_selected:
            return messagebox.showwarning('没有插件','请先导入插件。')
        p=self.plugin_selected
        info=p['info']
        required_layout=str(info.get('layout','') or '').strip()
        if required_layout:
            if required_layout not in TASKS:
                return messagebox.showerror('布局错误',f'未知任务布局：{required_layout}')
            if self.selected_task not in info.get('supported_layouts',[required_layout]):
                return messagebox.showerror('布局不兼容','插件未声明支持当前实际电极布局，请核对插件说明。')
        missing=[x for x in info.get('required_channels',[]) if x not in TASKS[self.selected_task]['channels']]
        if missing:
            return messagebox.showerror('通道错误','插件需要而布局缺少：'+', '.join(missing))
        is_sim=bool(self.plugin_sim_var.get())
        if not is_sim:
            snap=self.stream.snapshot()
            if not snap['connected']:
                return messagebox.showwarning('无法启动正式采集','请先连接 EEG_BENCH_RLD_AUDIT (192.168.4.1:9001)。')
            if self.stream.recording_status()['active']:
                return messagebox.showwarning('仍有记录正在接收','请点击停止并保存；若设备已断开，平台将先封存中断记录。')
            if not (self.ref_confirm_var.get() and self.rld_confirm_var.get()):
                return messagebox.showwarning('REF/RLD未确认','正式采集须在信号质量页确认 REF、RLD，且不要与屏蔽铜皮或PE相连。')
        fast = bool(self.plugin_fast_var.get()) and is_sim
        try:
            proto=p['module'].build_protocol(fast_mode=fast)
            if not isinstance(proto,list) or not proto:
                raise ValueError('build_protocol 必须返回非空列表')
            for i,step in enumerate(proto):
                for key in ('code','name','duration_s','instruction'):
                    if key not in step: raise ValueError(f'阶段{i+1}缺少{key}')
                if float(step['duration_s'])<=0:raise ValueError('阶段时长必须 > 0')
                if step.get('timeline') and not isinstance(step['timeline'],list):
                    raise ValueError('timeline 必须为列表')
        except Exception as ex:
            return messagebox.showerror('插件协议错误',str(ex))
        if not is_sim and not getattr(self,'_managed_confirmations',False):
            if not messagebox.askyesno('开始真实采集',
                    f"插件：{info['name']}\n受试者：{self.subject_id.get()}\n布局：{self.selected_task}\n"
                    '是否确认已在屏蔽室完成佩戴、REF/RLD、采样质量与安全准备？'):
                return
        try:
            stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            sid=self.safe_name(self.subject_id.get().strip() or 'P001')
            name=self.safe_name(info['id'])
            folder=Path(self.capture_session_root(is_sim))/f'{stamp}_{sid}_{self.selected_task}_{name}_{"SIM" if is_sim else "BENCH" if getattr(self,"_bench_run",False) else "HUMAN_VALIDATION"}'
            folder.mkdir(parents=True,exist_ok=False)
            self.plugin_session_dir=folder
            self.plugin_start_ns=time.perf_counter_ns()
            self.plugin_events=[];self.extra_markers=[]
            self.plugin_idx=-1
            self.plugin_state={}
            self.plugin_protocol=[dict(st) for st in proto]
            self.plugin_timeline_done=set()
            self.plugin_source='SIMULATED' if is_sim else 'REAL_EEG'
            self.plugin_abort_reason=''
            self.plugin_result={}
            self.plugin_receiver=(PluginSimulationStream(
                lambda:self.plugin_state,lambda:TASKS[self.selected_task]['channels']
            ) if is_sim else self.stream)
            shutil.copy2(p['path'],folder/'plugin_snapshot.py')
            metadata=dict(
                platform='EEG_PLATFORM_V13_FULL_PLUGIN_INTEGRATED',source=self.plugin_source,
                protocol='EEG_BENCH_RLD_AUDIT TCP 192.168.4.1:9001' if not is_sim else 'SYNTHETIC_250Hz',
                fs_hz=FS,channels=TASKS[self.selected_task]['channels'],subject_id=self.subject_id.get(),
                subject_name=self.subject_name.get(),nz_iz_cm=self.nz_iz.get(),
                lpa_rpa_cm=self.lpa_rpa.get(),head_circ_cm=self.head_circ.get(),
                ref_confirmed=bool(self.ref_confirm_var.get()),rld_confirmed=bool(self.rld_confirm_var.get()),
                plugin_info=info,plugin_api=p['api'],fast_mode=fast,
                started_at=datetime.now().isoformat(timespec='seconds'),
                frame_format='52 bytes = AB CD + 16 x signed int24 LE + DC BA',
                simulation_disclosure='Software-only demonstration, not actual EEG.' if is_sim else None,
            )
            (folder/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
            if is_sim:
                self.plugin_receiver.start()
                # Require simulator connection before recorder starts.
                for _ in range(40):
                    if self.plugin_receiver.snapshot()['connected']:break
                    time.sleep(.025)
            self.plugin_receiver.start_recording(str(folder/'raw_eeg.bin'))
            self.plugin_running=True
            if hasattr(self,'plugin_combo'): self.plugin_combo.configure(state='disabled')
            self.plugin_status_var.set(f"已启动：{info['name']}｜{self.plugin_source}｜{folder}")
            self.plugin_next_phase()
        except Exception as ex:
            self.plugin_running=False
            try:
                if self.plugin_receiver and is_sim:self.plugin_receiver.stop()
            except Exception:pass
            return messagebox.showerror('启动失败',traceback.format_exc())

    def plugin_next_phase(self):
        if not self.plugin_running:return
        if self.plugin_idx>=0 and self.plugin_events:
            if hasattr(self.plugin_selected['module'],'on_phase_end'):
                try:self.plugin_selected['module'].on_phase_end(
                    IntegratedPluginContext(self,self.plugin_selected),dict(self.plugin_state))
                except Exception as ex:return self.plugin_fail(f'on_phase_end错误：{ex}')
            self.plugin_events[-1]['end_frame']=self.plugin_receiver.recording_status()['frames']
            self.plugin_events[-1]['end_wall']=datetime.now().isoformat(timespec='milliseconds')
            self.plugin_events[-1]['end_mono_ns']=time.perf_counter_ns()
        self.plugin_idx+=1
        if self.plugin_idx>=len(self.plugin_protocol):
            return self.plugin_finish()
        phase=dict(self.plugin_protocol[self.plugin_idx])
        self.plugin_state=phase
        self.plugin_timeline_done=set()
        self.plugin_phase_start_ns=time.perf_counter_ns()
        self.plugin_phase_end_ns=self.plugin_phase_start_ns+int(float(phase['duration_s'])*1e9)
        start_frame=self.plugin_receiver.recording_status()['frames']
        self.plugin_events.append(dict(
            type='phase',phase_index=self.plugin_idx,code=phase['code'],name=phase['name'],
            eyes=phase.get('eyes',''),model_label=phase.get('model_label',phase['code']),
            cycle=phase.get('cycle',0),analyze=bool(phase.get('analyze',False)),
            start_frame=start_frame,end_frame=None,
            start_wall=datetime.now().isoformat(timespec='milliseconds'),end_wall='',
            start_mono_ns=self.plugin_phase_start_ns,end_mono_ns=None,
            planned_duration_s=float(phase['duration_s']),instruction=phase['instruction']
        ))
        self.plugin_stage_var.set(f"{self.plugin_idx+1}/{len(self.plugin_protocol)}  {phase['name']}")
        self.plugin_stimulus_var.set(str(phase.get('center_text','+')))
        self.plugin_instruction_var.set(str(phase['instruction']))
        if hasattr(self.plugin_selected['module'],'on_phase_start'):
            try:self.plugin_selected['module'].on_phase_start(
                IntegratedPluginContext(self,self.plugin_selected),phase)
            except Exception as ex:return self.plugin_fail(f'on_phase_start错误：{ex}')
        self.plugin_tick()

    def plugin_tick(self):
        self.plugin_after_id=None
        if not self.plugin_running:return
        rec=self.plugin_receiver
        snap=rec.snapshot()
        if not snap['connected'] or snap.get('error') or rec.recording_status().get('error'):
            return self.plugin_fail(snap.get('error') or rec.recording_status().get('error') or '采集链路已断开')
        now=time.perf_counter_ns()
        elapsed=max(0,(now-self.plugin_phase_start_ns)/1e9)
        remaining=max(0,(self.plugin_phase_end_ns-now)/1e9)
        p=self.plugin_state
        for idx,item in enumerate(p.get('timeline',[]) or []):
            if idx in self.plugin_timeline_done:continue
            try:offset=float(item.get('offset_s',0.0))
            except (TypeError,ValueError):continue
            if elapsed+1e-6<offset:continue
            self.plugin_timeline_done.add(idx)
            if 'display_text' in item:self.plugin_stimulus_var.set(str(item['display_text']))
            self.plugin_add_marker(item.get('event','timeline_event'),item.get('note',''),dict(item.get('payload',{}), scheduled_offset_s=offset, actual_dispatch_offset_s=elapsed, dispatch_lateness_ms=max(0,elapsed-offset)*1000))
        clear_delay=p.get('clear_stimulus_after_s')
        if clear_delay is not None and self.plugin_timeline_done:
            timeline=p.get('timeline',[])
            last=max((float(timeline[i].get('offset_s',0)) for i in self.plugin_timeline_done),default=-1)
            if last>=0 and elapsed >= last+float(clear_delay):self.plugin_stimulus_var.set('')
        self.plugin_timer_var.set(f'{math.ceil(remaining)} s')
        self.plugin_stream_var.set(
            f"{self.plugin_source}  |  Raw frames: {rec.recording_status()['frames']:,}  |  "
            f"FPS≈{snap['fps']}  |  Resync={snap['resync_bytes']}  |  "
            f"Layout: {self.selected_task}"
        )
        if remaining<=0:return self.plugin_next_phase()
        self.plugin_after_id=self.after(16,self.plugin_tick)

    def plugin_save_events(self):
        folder=Path(self.plugin_session_dir)
        fields=['type','phase_index','code','name','eyes','model_label','cycle','analyze',
                'start_frame','end_frame','start_wall','end_wall','start_mono_ns','end_mono_ns',
                'planned_duration_s','instruction']
        with (folder/'events.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for row in self.plugin_events: writer.writerow({k:row.get(k,'') for k in fields})
        (folder/'markers.json').write_text(json.dumps(self.extra_markers,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        marker_fields=['event','note','frame','elapsed_s','mono_ns','wall_time','phase_code','payload']
        with (folder/'plugin_markers.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=marker_fields);writer.writeheader()
            for row in self.extra_markers:
                writer.writerow({**{k:row.get(k,'') for k in marker_fields},'payload':json.dumps(row.get('payload',{}),ensure_ascii=False,default=str)})

    def plugin_save_labeled_eeg(self,data):
        folder=Path(self.plugin_session_dir)
        n=len(data)
        ph=np.full(n,'UNLABELED',dtype=object)
        eyes=np.full(n,'',dtype=object)
        model_labels=np.full(n,'exclude',dtype=object)
        cycles=np.zeros(n,dtype=np.int16)
        for e in self.plugin_events:
            s=max(0,int(e.get('start_frame',0)))
            end=min(n,int(e.get('end_frame') or n))
            if end <= s:continue
            ph[s:end]=e['code'];eyes[s:end]=e.get('eyes','')
            model_labels[s:end]=e.get('model_label',e['code'])
            cycles[s:end]=int(e.get('cycle',0))
        channels=TASKS[self.selected_task]['channels']
        with (folder/'labeled_eeg.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['sample_index','time_s','phase','eyes','model_label','cycle']+
                            [f'CH{i}_{name}' for i,name in enumerate(channels)])
            for i,row in enumerate(data):
                writer.writerow([i,f'{i/FS:.6f}',ph[i],eyes[i],model_labels[i],int(cycles[i])]+
                                [int(v) for v in row])

    def plugin_finish(self,aborted=False,reason=''):
        if not self.plugin_running:return
        self.plugin_running=False
        if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():
            self.plugin_combo.configure(state='readonly')
        if self.plugin_after_id:
            try:self.after_cancel(self.plugin_after_id)
            except Exception:pass
            self.plugin_after_id=None
        rec=self.plugin_receiver
        recinfo=rec.stop_recording()
        if self.plugin_source == 'SIMULATED':
            rec.stop()
        # Save marker and event log even after interruption or failed analysis.
        self.plugin_save_events()
        raw=Path(self.plugin_session_dir)/'raw_eeg.bin'
        data=decode_raw_eeg_file(str(raw))
        analysis_err=''
        result={}
        if not aborted:
            try:
                self.plugin_save_labeled_eeg(data)
                analyzer=getattr(self.plugin_selected['module'],'analyze',None)
                if callable(analyzer):
                    result=analyzer(
                        ctx=IntegratedPluginContext(self,self.plugin_selected),data=data,
                        events=self.plugin_events,fs=FS,
                        channel_names=TASKS[self.selected_task]['channels']
                    ) or {}
            except Exception as ex:
                analysis_err=traceback.format_exc()
                (Path(self.plugin_session_dir)/'analysis_error.txt').write_text(analysis_err,encoding='utf-8')
        self.plugin_result=result
        summary=dict(
            plugin=self.plugin_selected['info'],data_source=self.plugin_source,
            status='ABORTED' if aborted else ('ANALYSIS_FAILED' if analysis_err else 'COMPLETED'),
            reason=reason,frames=len(data),duration_s=len(data)/FS,
            connected=bool(rec.snapshot()['connected']) if rec else False,
            resync_bytes=rec.snapshot()['resync_bytes'] if rec else None,
            record_error=recinfo.get('error',''),analysis_error=analysis_err,
            plugin_result=result
        )
        folder=Path(self.plugin_session_dir)
        (folder/'host_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        manifest=[]
        for file in sorted(folder.iterdir()):
            if file.is_file():
                manifest.append(dict(name=file.name,bytes=file.stat().st_size))
        (folder/'session_manifest.json').write_text(json.dumps(dict(
            platform='EEG_PLATFORM_V13',data_source=self.plugin_source,layout=self.selected_task,
            channels=TASKS[self.selected_task]['channels'],fs_hz=FS,
            plugin_id=self.plugin_selected['info']['id'],files=manifest,
        ),ensure_ascii=False,indent=2),encoding='utf-8')
        zip_path=shutil.make_archive(str(folder),'zip',str(folder))
        self.plugin_stage_var.set('实验已中止' if aborted else '实验完成')
        self.plugin_timer_var.set('')
        self.plugin_stimulus_var.set('✓' if not aborted else '—')
        self.plugin_instruction_var.set('数据和事件标签已保存。' if not aborted else f'已保存中止前的数据：{reason}')
        self.plugin_stream_var.set(f'Frames={len(data):,}  |  已导出 ZIP')
        self.plugin_status_var.set('输出：'+zip_path+'\n'+str(result.get('summary_cn','')))
        if not aborted and analysis_err:
            messagebox.showwarning('实验完成但分析失败',f'原始数据和标签已保存。\n分析异常详情：{folder / "analysis_error.txt"}')
        else:
            getattr(self,'_show_finish_message',messagebox.showinfo)('实验保存完成',f"状态：{summary['status']}\n"
                                f'已录制：{len(data):,} 帧\n\n导出：\n{zip_path}')

    def plugin_fail(self,reason):
        if self.plugin_running:self.plugin_finish(aborted=True,reason=str(reason))

    def abort_plugin_protocol(self):
        if not self.plugin_running:return
        if messagebox.askyesno('中止实验','将停止当前插件流程并保存已经采集到的数据。确定中止？'):
            self.plugin_finish(aborted=True,reason='USER_ABORT')

    def on_close(self):
        if getattr(self,'plugin_running',False):
            if not messagebox.askyesno('退出','插件实验正在进行，确定中止并退出？'):
                return
            self.plugin_finish(aborted=True,reason='WINDOW_CLOSED')
        return super().on_close()


# ============================================================
# V14 integration: full V13 platform + distraction-free subject projection
# ============================================================
class EEGPlatformV14(EEGPlatformV13):
    def __init__(self):
        super().__init__()
        self.plugin_present_enabled=tk.BooleanVar(value=True)
        self.plugin_present_status=tk.StringVar(value='刺激窗口未打开；可移动至投影屏幕后按 F11 全屏')
        self.participant_window=None
        self.presentation_log=[]
        self.presentation_last_key=None
        self.title('16CH EEG Platform V14 - Full Platform + Distraction-Free Plugins')

    def show_plugin_page(self):
        super().show_plugin_page()
        root=self.body.winfo_children()[0]
        # Keep the original plugin controls for the operator, add a separate
        # participant display switch without breaking old API1/API2 plugins.
        display_bar=tk.Frame(root,bg='#ebf3fa',padx=10,pady=6)
        display_bar.pack(fill='x',after=root.winfo_children()[3],pady=(4,6))
        ClearCheckbox(display_bar,text='使用独立受试者刺激窗口',
                        variable=self.plugin_present_enabled).pack(side='left',padx=(2,15))
        ttk.Button(display_bar,text='打开 / 预览刺激窗口',
                   command=self.open_participant_window).pack(side='left',padx=5)
        tk.Label(display_bar,textvariable=self.plugin_present_status,
                 bg='#ebf3fa',fg='#415f79',font=('Microsoft YaHei',9)).pack(side='left',padx=10)
        self.plugin_status_var.set('V14：原有采集与插件接口未变；独立刺激窗口可拖到第二屏，按F11全屏。')

    def open_participant_window(self):
        try:
            if self.participant_window is None or not self.participant_window.exists():
                self.participant_window=ParticipantStimulusWindow(self)
            self.participant_window.show()
            self.plugin_present_status.set('刺激窗口已开启｜F11全屏｜Esc退出全屏｜关闭窗口不停止实验')
            return self.participant_window
        except Exception as e:
            messagebox.showerror('刺激窗口错误',str(e))
            return None

    def start_plugin_protocol(self):
        # Do not change the V13 receiver, 250Hz recording, or plugin API.
        if self.plugin_present_enabled.get() and self.plugin_selected is not None:
            win=self.open_participant_window()
            if win:
                win.render({},'+',False)
        self.presentation_log=[]
        self.presentation_last_key=None
        return super().start_plugin_protocol()

    def plugin_tick(self):
        # Base V13 tick handles timeline, phases, and proper sample recording.
        super().plugin_tick()
        if not self.plugin_running or not self.plugin_present_enabled.get():
            return
        win=self.participant_window
        if not win or not win.exists():return
        phase=dict(self.plugin_state or {})
        text=self.plugin_stimulus_var.get()
        latest=max(self.plugin_timeline_done,default=-1)
        scheduled=(phase.get('timeline') or [])[latest] if latest>=0 else {}
        stimulus_index=scheduled.get('payload',{}).get('stim_index') if scheduled.get('display_text')==text else None
        key=(self.plugin_idx,phase.get('code',''),text,stimulus_index)
        if key==self.presentation_last_key:return
        self.presentation_last_key=key
        display_ns=win.render(phase,text,True)
        receiver=self.plugin_receiver
        frame=receiver.recording_status()['frames'] if receiver else 0
        event=dict(phase_index=self.plugin_idx,phase_code=phase.get('code',''),
                   stimulus=text,frame=int(frame),elapsed_s=frame/FS,
                   dispatch_mono_ns=int(display_ns),
                   dispatch_wall=datetime.now().isoformat(timespec='milliseconds'),
                   timestamp_kind='host_ui_dispatch_not_photon_onset')
        event.update(stim_index=stimulus_index, dispatch_lateness_ms=max(0,(display_ns-self.plugin_phase_start_ns)/1e6-float(scheduled.get('offset_s',0))*1000) if stimulus_index is not None else None)
        self.presentation_log.append(event)
        # Unified label timeline for experiment plugins including digital count.
        self.plugin_add_marker('presentation_display_update',note=text,payload={
            'display_mono_ns':int(display_ns),'display_frame':int(frame),
            'timing_note':'host_ui_dispatch_no_photodiode'
        })

    def plugin_save_events(self):
        super().plugin_save_events()
        if not self.plugin_session_dir:return
        path=Path(self.plugin_session_dir)/'presentation_events.csv'
        cols=['phase_index','phase_code','stimulus','frame','elapsed_s',
              'dispatch_mono_ns','dispatch_wall','timestamp_kind','stim_index','dispatch_lateness_ms']
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=cols)
            writer.writeheader()
            for entry in self.presentation_log:
                writer.writerow({k:entry.get(k,'') for k in cols})

    def plugin_finish(self,aborted=False,reason=''):
        # Save presentation log BEFORE the original V13 ZIP export.
        if self.participant_window and self.participant_window.exists():
            try:self.participant_window.render({},'+',False)
            except Exception:pass
        return super().plugin_finish(aborted=aborted,reason=reason)

    def on_close(self):
        if self.participant_window and self.participant_window.exists():
            try:self.participant_window.win.destroy()
            except Exception:pass
        return super().on_close()





# ============================================================
# V15：原有V14完整平台不变，追加两类专注实验的图形呈现支持。
# EEG: 主平台唯一TCP接收者 192.168.4.1:9001，52B/250Hz/16ch。
# 插件只描述刺激/阶段；新图形渲染不接串口，也不新开EEG连接。
# ============================================================

class FocusParticipantWindow(ParticipantStimulusWindow):
    """受试者屏幕：数字只显示中央刺激；红球带有逐帧轨迹与标称闪烁。

    V14已有画面完全保留，只有阶段 visual_mode=red_ball 时绘制球。
    """
    def paint(self):
        phase=getattr(self,'phase',{}) or {}
        if not getattr(self,'active',False) or phase.get('visual_mode')!='red_ball':
            return super().paint()
        if not self.exists():return
        c=self.canvas
        c.delete('all')
        w=max(500,c.winfo_width());h=max(330,c.winfo_height())
        c.create_rectangle(0,0,w,h,fill='#101722',outline='')
        state=getattr(self.app,'ball_state',None)
        if not state:return
        mode=str(phase.get('ball_mode','pursuit'))
        if mode=='ssvep':
            # This is covert visual attention, NOT eye tracking.
            cx=w*.5;cy=h*.5;arm=max(13,int(min(w,h)*.025))
            c.create_line(cx-arm,cy,cx+arm,cy,fill='#e6edf7',width=3)
            c.create_line(cx,cy-arm,cx,cy+arm,fill='#e6edf7',width=3)
        if state.get('visible',True):
            x=float(state['x'])*w;y=float(state['y'])*h
            r=max(7,int(float(state['radius'])*min(w,h)))
            # Focus stimulus only: no labels, operator status, timers, or borders.
            c.create_oval(x-r-4,y-r-4,x+r+4,y+r+4,fill='#731d29',outline='')
            c.create_oval(x-r,y-r,x+r,y+r,fill='#e3485a',outline='#f66f7d',width=2)
            c.create_oval(x-r*.48,y-r*.52,x-r*.08,y-r*.12,fill='#ff9a9e',outline='')


class EEGPlatformV15(EEGPlatformV14):
    """Full V14 + native Focus digit / Red ball plugin integration."""
    def __init__(self):
        self.ball_after_id=None
        self.ball_state=None
        self.ball_key=None
        self.ball_trajectory=[]
        super().__init__()
        self.ball_mode_var=tk.StringVar(value='pursuit')
        self.title('16CH EEG Platform V15 - Focus Experiments + Plugin Presentation')

    def open_participant_window(self):
        try:
            win=self.participant_window
            if win is None or not win.exists():
                self.participant_window=FocusParticipantWindow(self)
            elif not isinstance(win,FocusParticipantWindow):
                try:win.win.destroy()
                except Exception:pass
                self.participant_window=FocusParticipantWindow(self)
            self.participant_window.show()
            self.plugin_present_status.set('独立受试者窗口已开启｜F11全屏｜Esc退出全屏')
            return self.participant_window
        except Exception as e:
            messagebox.showerror('刺激窗口错误',str(e))
            return None

    def show_plugin_page(self):
        super().show_plugin_page()
        root=self.body.winfo_children()[0]
        if not hasattr(self,'ball_mode_var'):
            self.ball_mode_var=tk.StringVar(value='pursuit')
        controls=tk.Frame(root,bg='#ecf5f6',padx=12,pady=8)
        bars=[x for x in root.winfo_children()
              if isinstance(x,tk.Frame) and x.cget('bg')=='#ebf3fa']
        if bars:
            controls.pack(fill='x',after=bars[0],pady=(0,6))
        else:
            controls.pack(fill='x',pady=6)
        tk.Label(controls,text='红球实验视觉模式',bg='#ecf5f6',fg='#315160',
                 font=('Microsoft YaHei',10,'bold')).pack(side='left',padx=(0,10))
        self.ball_combo=ttk.Combobox(controls,state='readonly',width=38,
                                    values=['平滑追踪（眼睛跟随红球）','中央注视＋外周闪烁（隐性注意）'])
        self.ball_combo.current(0 if self.ball_mode_var.get()=='pursuit' else 1)
        self.ball_combo.pack(side='left',padx=(0,12))
        self.ball_combo.bind('<<ComboboxSelected>>',self._ball_mode_changed)
        tk.Label(controls,text='闪烁模式标称10Hz；未经显示器/光电测量不可用于精确SSVEP定时。',
                 bg='#ecf5f6',fg='#56717c',font=('Microsoft YaHei',9)).pack(side='left')
        self._refresh_ball_controls()

    def _ball_mode_changed(self,event=None):
        if self.plugin_running:return
        self.ball_mode_var.set('pursuit' if self.ball_combo.current()==0 else 'ssvep')
        self.plugin_status_var.set('已选择红球模式：'+('平滑追踪' if self.ball_mode_var.get()=='pursuit' else '中央注视＋外周闪烁'))

    def _refresh_ball_controls(self):
        if not hasattr(self,'ball_combo') or not self.ball_combo.winfo_exists():return
        red=bool(self.plugin_selected and str(self.plugin_selected['info']['id']).startswith('focus_redball'))
        self.ball_combo.configure(state='readonly' if (red and not self.plugin_running) else 'disabled')

    def plugin_selected_changed(self,event=None):
        super().plugin_selected_changed(event)
        self._refresh_ball_controls()

    def start_plugin_protocol(self):
        red=bool(self.plugin_selected and str(self.plugin_selected['info']['id']).startswith('focus_redball'))
        if red:
            if not self.plugin_present_enabled.get():
                return messagebox.showwarning('红球需要独立显示窗口',
                     '请勾选“使用独立受试者刺激窗口”，并在受试者屏幕打开该窗口。')
            self.plugin_selected['module'].set_mode(self.ball_mode_var.get())
        self.ball_trajectory=[]
        self.ball_state=None
        self.ball_key=None
        result=super().start_plugin_protocol()
        self._refresh_ball_controls()
        if self.plugin_running and self.ball_after_id is None:
            self.ball_after_id=self.after(16,self._ball_tick)
        return result

    def _ball_initialize(self,phase):
        cfg=phase.get('ball_config') or {}
        rng=random.Random(int(cfg.get('seed',12345)))
        mode=phase.get('ball_mode','pursuit')
        xmin,xmax=.10,.90
        ymin,ymax=.12,.88
        radius=float(cfg.get('radius_norm',.035))
        # x/y are normalized by canvas W/H; radius is normalized by min(W,H).
        x=rng.uniform(.18,.82);y=rng.uniform(.22,.78)
        if mode=='ssvep':
            # Start away from central fixation, to reduce chance of central capture.
            for _ in range(200):
                if (x-.5)**2+(y-.5)**2>.18**2:break
                x=rng.uniform(.15,.85);y=rng.uniform(.18,.82)
        angle=rng.uniform(0,math.pi*2)
        speed=float(cfg.get('speed_norm',.15))
        self.ball_state=dict(x=x,y=y,vx=speed*math.cos(angle),
                             vy=speed*math.sin(angle),radius=radius,
                             visible=True,t_last=time.perf_counter_ns(),
                             xmin=xmin,xmax=xmax,ymin=ymin,ymax=ymax)
        self.ball_key=self.plugin_idx
        self.plugin_add_marker('redball_visual_start',phase.get('code',''),{
            'mode':mode,'nominal_flicker_hz':10.0 if mode=='ssvep' else 0.0,
            'config':dict(cfg),
        })

    def _ball_tick(self):
        self.ball_after_id=None
        if not self.plugin_running:return
        phase=self.plugin_state or {}
        if phase.get('visual_mode')=='red_ball':
            win=self.participant_window
            if win is not None and win.exists():
                if self.ball_state is None or self.ball_key!=self.plugin_idx:
                    self._ball_initialize(phase)
                self._ball_advance_and_record(win,phase)
        self.ball_after_id=self.after(16,self._ball_tick)

    def _ball_advance_and_record(self,win,phase):
        z=self.ball_state
        now=time.perf_counter_ns()
        dt=max(.0,min(.1,(now-z['t_last'])/1e9))
        z['t_last']=now
        x=z['x']+z['vx']*dt;y=z['y']+z['vy']*dt
        if x<z['xmin']:
            x=z['xmin']+(z['xmin']-x);z['vx']=abs(z['vx'])
        elif x>z['xmax']:
            x=z['xmax']-(x-z['xmax']);z['vx']=-abs(z['vx'])
        if y<z['ymin']:
            y=z['ymin']+(z['ymin']-y);z['vy']=abs(z['vy'])
        elif y>z['ymax']:
            y=z['ymax']-(y-z['ymax']);z['vy']=-abs(z['vy'])
        mode=phase.get('ball_mode','pursuit')
        if mode=='ssvep':
            dx=x-.5;dy=y-.5;d=math.hypot(dx,dy)
            safe=.18
            if d<safe:
                if d<1e-8:dx,dy,d=1.0,0.0,1.0
                nx,ny=dx/d,dy/d
                x=.5+nx*safe;y=.5+ny*safe
                dot=z['vx']*nx+z['vy']*ny
                if dot<0:
                    z['vx']-=2*dot*nx;z['vy']-=2*dot*ny
            elapsed=max(0.,(now-self.plugin_phase_start_ns)/1e9)
            z['visible']=(int(elapsed*10.0*2.0)%2==0)
        else:
            z['visible']=True
        z['x']=x;z['y']=y
        win.paint()
        # Do not claim actual photon timestamp; use host draw dispatch time.
        render_ns=time.perf_counter_ns()
        rec=self.plugin_receiver
        frame=int(rec.recording_status()['frames']) if rec else 0
        w=max(500,win.canvas.winfo_width());h=max(330,win.canvas.winfo_height())
        self.ball_trajectory.append(dict(
            phase_code=phase.get('code',''),block=int(phase.get('cycle',0)),
            model_label=phase.get('model_label','exclude'),
            ball_mode=mode,x_norm=round(x,6),y_norm=round(y,6),
            x_px=int(x*w),y_px=int(y*h),
            radius_px=round(z['radius']*min(w,h),2),
            canvas_w=w,canvas_h=h,visible=int(z['visible']),
            display_host_ns=render_ns,
            eeg_frame_nearest_host=int(frame),
            nominal_freq_hz=10.0 if mode=='ssvep' else 0.0,
            timestamp_kind='host_ui_dispatch_not_photon_onset'
        ))

    def _save_ball_trajectory(self):
        if not self.plugin_session_dir or not Path(self.plugin_session_dir).exists():return
        path=Path(self.plugin_session_dir)/'target_trajectory.csv'
        fields=['phase_code','block','model_label','ball_mode','x_norm','y_norm',
                'x_px','y_px','radius_px','canvas_w','canvas_h','visible',
                'display_host_ns','eeg_frame_nearest_host',
                'nominal_freq_hz','timestamp_kind']
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            for r in self.ball_trajectory:writer.writerow({k:r.get(k,'') for k in fields})

    def plugin_save_events(self):
        super().plugin_save_events()
        if self.plugin_selected and str(self.plugin_selected['info']['id']).startswith('focus_redball'):
            self._save_ball_trajectory()

    def plugin_finish(self,aborted=False,reason=''):
        if self.ball_after_id is not None:
            try:self.after_cancel(self.ball_after_id)
            except Exception:pass
            self.ball_after_id=None
        out=super().plugin_finish(aborted=aborted,reason=reason)
        self._refresh_ball_controls()
        return out

    def on_close(self):
        if self.ball_after_id is not None:
            try:self.after_cancel(self.ball_after_id)
            except Exception:pass
            self.ball_after_id=None
        return super().on_close()


# ============================================================
# V16: Subject-facing instruction / countdown, full experimental timing
# ============================================================
class FocusParticipantWindowV16(FocusParticipantWindow):
    """Formal research display.

    Subject-facing instructions/countdown: ONLY in non-analysis phases.
    During analysis: stable fixation, centered digit, or moving red-ball alone.
    Does not derive physical light onset from GUI dispatch time.
    """
    def paint(self):
        if not self.exists():
            return
        phase=getattr(self,'phase',{}) or {}
        if self.active and phase.get('visual_mode')=='red_ball':
            return super().paint()
        c=self.canvas
        c.delete('all')
        w=max(500,self.canvas.winfo_width())
        h=max(330,self.canvas.winfo_height())
        sc=min(w,h)
        bg='#101924'
        c.create_rectangle(0,0,w,h,fill=bg,outline='')
        if not getattr(self,'active',False):
            c.create_text(w*.5,h*.39,text='脑电实验 · 受试者屏幕',
                          fill='#eef4fb',font=('Microsoft YaHei',max(24,int(sc*.049)),'bold'))
            c.create_text(w*.5,h*.53,text='请先听取实验说明，保持舒适坐姿',
                          fill='#c4d1e0',font=('Microsoft YaHei',max(14,int(sc*.028))))
            c.create_text(w*.5,h*.80,text='F11 全屏    ·    Esc 退出全屏',
                          fill='#7f96ac',font=('Microsoft YaHei',max(12,int(sc*.021))))
            return
        code=str(phase.get('code','')).upper()
        center=str(getattr(self,'text','') or '')
        analyzed=bool(phase.get('analyze',False))
        # NOTE: A practice red-ball phase is drawn by the red-ball renderer above.
        if analyzed:
            if center in ('+','＋'):
                # Fixed, non-animated fixation target in the analyzed window.
                cx,cy=w*.5,h*.5
                rr=max(27,int(sc*.049));line=max(3,int(sc*.005))
                c.create_oval(cx-rr,cy-rr,cx+rr,cy+rr,outline='#56768b',width=2)
                a=max(13,int(sc*.024))
                c.create_line(cx-a,cy,cx+a,cy,fill='#f2f6fb',width=line)
                c.create_line(cx,cy-a,cx,cy+a,fill='#f2f6fb',width=line)
            elif center.strip():
                # Focus task: no title, no countdown, no hints, no operator metadata.
                c.create_text(w*.5,h*.5,text=center,fill='#f3f7fa',
                              font=('Microsoft YaHei',max(70,int(sc*.27)),'bold'))
            # eyes closed / stimulus blank: intentionally blank screen.
            return
        # Non-analyzed transitions/instructions. These are excluded from training.
        title=str(phase.get('name','实验说明'))
        detail=str(phase.get('instruction','')).strip()
        remain=self._seconds_remaining()
        c.create_text(w*.5,h*.12,text=title,fill='#d5e5f6',
                      font=('Microsoft YaHei',max(24,int(sc*.048)),'bold'),
                      width=w*.86)
        c.create_line(w*.20,h*.22,w*.80,h*.22,fill='#39526c',width=2)
        title_overrides={'TRANS_INTRO':'请先熟悉实验要求',
                         'FOCUS_PREP':'记住本次目标数字',
                         'FEEDBACK':'任务结果反馈'}
        label=title_overrides.get(code,center)
        if code=='FOCUS_PREP':
            label='目标数字  '+center
        elif code=='FEEDBACK':
            label='请记住自己的计数结果' if center=='计数完成' else '真实出现次数  '+center
        elif label=='+' or len(str(label))>20:
            label='请保持准备姿势'
        c.create_text(w*.5,h*.39,text=label,fill='#93d5ff',
                      font=('Microsoft YaHei',max(28,int(sc*.065)),'bold'),width=w*.88)
        c.create_text(w*.5,h*.61,text=detail,fill='#e5edf8',
                      font=('Microsoft YaHei',max(18,int(sc*.031))),
                      width=w*.78,justify='center')
        # Clear countdown at the end of every instructional/rest transition.
        if remain is not None:
            remaining=max(0,remain)
            count=math.ceil(remaining)
            if count<=3:
                num=str(max(1,count))
                c.create_oval(w*.5-sc*.058,h*.79-sc*.058,
                              w*.5+sc*.058,h*.79+sc*.058,
                              outline='#87c9ef',width=3)
                c.create_text(w*.5,h*.79,text=num,fill='#f5f9ff',
                              font=('Microsoft YaHei',max(27,int(sc*.055)),'bold'))
                c.create_text(w*.5,h*.93,text='秒后进入下一阶段',fill='#92a8bc',
                              font=('Microsoft YaHei',max(14,int(sc*.023))))
            else:
                c.create_text(w*.5,h*.83,text=f'请做好准备   ·   {count} 秒',
                              fill='#8ebedb',font=('Microsoft YaHei',max(19,int(sc*.031))))

    def _seconds_remaining(self):
        if not getattr(self.app,'plugin_running',False):
            return None
        t=getattr(self.app,'plugin_phase_end_ns',None)
        if t is None:return None
        return max(0.0,(t-time.perf_counter_ns())/1e9)


class EEGPlatformV16(EEGPlatformV15):
    """V15 preserved + formal/quick modes separated + subject guidance.

    Real acquisition still uses the existing EEG_BENCH_RLD_AUDIT TCP receiver.
    """
    def __init__(self):
        super().__init__()
        # Use full-length protocol by default, including when simulating.
        self.plugin_fast_var.set(False)
        self._v16_countdown_events=set()
        self._v16_last_paint_ns=0
        self.title('16CH EEG Platform V17 - Focus Research + Reliable Presentation')

    def show_plugin_page(self):
        super().show_plugin_page()
        # Populate drop-down even when plug-ins were found during __init__.
        # V15 required a manual refresh after opening the page in some cases.
        self.scan_plugin_files()
        root=self.body.winfo_children()[0]
        bar=tk.Frame(root,bg='#fff6e8',padx=12,pady=8)
        bar.pack(fill='x',pady=(2,8))
        tk.Label(bar,text='运行方式：',bg='#fff6e8',fg='#6c4c20',
                 font=('Microsoft YaHei',10,'bold')).pack(side='left')
        tk.Label(bar,text='默认完整正式流程。勾选「快速流程」只做软件验收，不用于分析专注准确率。',
                 bg='#fff6e8',fg='#705630',font=('Microsoft YaHei',10)).pack(side='left')
        self.v16_protocol_label=tk.Label(bar,text='',bg='#fff6e8',fg='#8a5a18',
                                         font=('Microsoft YaHei',10,'bold'))
        self.v16_protocol_label.pack(side='right')
        self._update_v16_protocol_hint()

    def _update_v16_protocol_hint(self):
        if not hasattr(self,'v16_protocol_label') or not self.v16_protocol_label.winfo_exists():return
        pid=self.plugin_selected['info']['id'] if self.plugin_selected else ''
        if pid.startswith('focus_digit_count'):
            desc='数字计数：完整248秒｜快速52秒'
        elif pid=='focus_redball' or pid.startswith('focus_redball'):
            desc='红球：完整456秒｜快速42秒'
        else:
            desc='请查看插件协议说明'
        self.v16_protocol_label.config(text=desc)

    def plugin_selected_changed(self,event=None):
        super().plugin_selected_changed(event)
        self._update_v16_protocol_hint()

    def open_participant_window(self):
        try:
            win=self.participant_window
            if win is None or not win.exists() or not isinstance(win,FocusParticipantWindowV16):
                if win is not None and win.exists():
                    win.win.destroy()
                self.participant_window=FocusParticipantWindowV16(self)
            self.participant_window.show()
            self.plugin_present_status.set('受试者窗口就绪：F11全屏；过渡阶段有说明与倒数；采集阶段只有刺激。')
            return self.participant_window
        except Exception as ex:
            messagebox.showerror('受试者屏幕异常',str(ex))
            return None

    def start_plugin_protocol(self):
        self._v16_countdown_events=set()
        self._v16_last_paint_ns=0
        return super().start_plugin_protocol()

    def plugin_tick(self):
        # V15 manages acquisition, schedule, EEG data, digit markers, and ball.
        super().plugin_tick()
        if not self.plugin_running or not self.plugin_present_enabled.get():return
        win=self.participant_window
        if win is None or not win.exists() or not isinstance(win,FocusParticipantWindowV16):return
        phase=self.plugin_state or {}
        if phase.get('visual_mode')=='red_ball':return
        if bool(phase.get('analyze',False)):return
        now=time.perf_counter_ns()
        remain=max(0.,(self.plugin_phase_end_ns-now)/1e9)
        count=math.ceil(remain)
        if 1<=count<=3:
            key=(self.plugin_idx,count)
            if key not in self._v16_countdown_events:
                self._v16_countdown_events.add(key)
                self.plugin_add_marker('subject_countdown',str(count),{
                    'remaining_seconds_displayed':count,
                    'visual_phase':phase.get('code',''),
                    'timing_kind':'host_ui_dispatch_only'
                })
        if now-self._v16_last_paint_ns>=100_000_000:
            self._v16_last_paint_ns=now
            win.paint()



# ============================================================
# V17: Research-oriented subject window and focus experiment controls
# ============================================================
from tkinter import simpledialog

class FocusParticipantWindowV17(FocusParticipantWindowV16):
    """F11 toggles fullscreen; Esc only EXITS fullscreen (never hides).

    Closing the stimulus window mid-recording is treated as interruption:
    researcher may cancel closing or abort-and-save the current session.
    """
    def __init__(self,app):
        super().__init__(app)
        self.windowed_geometry='1120x720+95+75'
        self.win.title('EEG 受试者显示 | F11 全屏 | Esc 返回窗口')
        self.win.protocol('WM_DELETE_WINDOW',self.hide)

    def toggle_fullscreen(self,event=None):
        if not self.fullscreen:
            self.windowed_geometry=self.win.geometry()
        self.fullscreen=not self.fullscreen
        self.win.attributes('-fullscreen',self.fullscreen)
        if not self.fullscreen:
            self._restore_normal_geometry()
        self.win.deiconify()
        self.win.lift()
        try:self.win.focus_force()
        except Exception:pass
        self.paint()
        return 'break'

    def _restore_normal_geometry(self):
        geo=self.windowed_geometry
        if geo:
            try:self.win.after(50,lambda:self.win.geometry(geo) if self.exists() else None)
            except Exception:pass

    def exit_fullscreen(self,event=None):
        # V16 inherited "Escape when windowed => hide". This was the bug.
        if self.fullscreen:
            self.fullscreen=False
            self.win.attributes('-fullscreen',False)
            self._restore_normal_geometry()
        # When windowed, Escape must NEVER hide or stop the stimulus.
        self.win.deiconify()
        self.win.lift()
        self.paint()
        return 'break'

    def show(self):
        try:
            if self.win.state()=='iconic':self.win.state('normal')
        except Exception:pass
        super().show()
        try:self.win.focus_force()
        except Exception:pass

    def hide(self):
        # Explicit X close is unsafe during formal visual stimulation:
        # do not leave a recording running invisibly.
        if getattr(self.app,'plugin_running',False):
            leave=messagebox.askyesno(
                '实验刺激正在进行',
                '受试者刺激窗口正在显示实验内容。\n\n'
                '如果关闭，刺激将丢失，本次实验不能继续作为完整数据。\n'
                '是否中止实验并保存已采集数据？\n\n'
                '选择“否”将继续显示刺激窗口。',
                parent=self.win
            )
            if not leave:
                self.show()
                return
            try:self.app.plugin_add_marker('stimulus_window_interrupted','CLOSE_REQUEST',
                                           {'policy':'abort_and_save'})
            except Exception:pass
            try:self.app.plugin_finish(aborted=True,reason='STIMULUS_WINDOW_CLOSED')
            except Exception as exc:
                messagebox.showerror('记录中止异常',str(exc),parent=self.win)
        self.fullscreen=False
        try:self.win.attributes('-fullscreen',False)
        except Exception:pass
        self.win.withdraw()
        try:self.app.plugin_present_status.set('刺激窗口已隐藏｜点“恢复受试者窗口”即可重新打开')
        except Exception:pass

    def paint(self):
        super().paint()
        phase=getattr(self,'phase',{}) or {}
        if not getattr(self,'active',False) or not bool(phase.get('analyze',False)):
            return
        # Optional operator choice; off by default for formal EEG analysis.
        if not getattr(self.app,'focus_show_task_timer',None):return
        if not self.app.focus_show_task_timer.get():return
        remain=self._seconds_remaining()
        if remain is None:return
        w=max(500,self.canvas.winfo_width());h=max(330,self.canvas.winfo_height())
        c=self.canvas
        c.delete('v17_optional_timer')
        c.create_text(w*.88,h*.91,text=f'剩余 {math.ceil(remain)} 秒',
                      fill='#8a9baa',font=('Microsoft YaHei',max(14,int(min(w,h)*.023))),
                      tags='v17_optional_timer')


class EEGPlatformV17(EEGPlatformV16):
    """Preserves all V16 hardware, QC, preflight, session, and plugin APIs."""
    def __init__(self):
        super().__init__()
        self.focus_digit_mode=tk.StringVar(value='matched')
        self.focus_show_task_timer=tk.BooleanVar(value=False)
        self.focus_research_note=tk.StringVar(value='实验中显示时间默认关闭，阶段说明有3、2、1倒数。')
        self.title('16CH EEG Platform V18 | Full EEG + Focus Plugins')
        # Operator shortcut works even when the stimulus window was hidden.
        self.bind_all('<Control-Shift-P>',self._operator_restore_window,add='+')

    def _operator_restore_window(self,event=None):
        self.open_participant_window()
        return 'break'

    def show_plugin_page(self):
        super().show_plugin_page()
        root=self.body.winfo_children()[0]
        bar=tk.Frame(root,bg='#e7f1fb',padx=12,pady=7)
        bar.pack(fill='x',pady=(1,6))
        ttk.Button(bar,text='恢复受试者窗口  Ctrl+Shift+P',
                   command=self.open_participant_window).pack(side='left',padx=(0,10))
        ClearCheckbox(bar,text='分析阶段显示剩余秒数（仅演示，正式实验建议关闭）',
                        variable=self.focus_show_task_timer).pack(side='left',padx=(2,12))
        tk.Label(bar,text='Esc：退出全屏但保留窗口；F11：切换全屏；关闭刺激窗口会提示中止保存。',
                 bg='#e7f1fb',fg='#315d81',font=('Microsoft YaHei',9)).pack(side='left')

        protocols=tk.Frame(root,bg='#eef7ef',padx=12,pady=7)
        protocols.pack(fill='x',pady=(1,5))
        tk.Label(protocols,text='数字专注实验方案',bg='#eef7ef',fg='#326047',
                 font=('Microsoft YaHei',10,'bold')).pack(side='left',padx=(0,8))
        self.focus_digit_combo=ttk.Combobox(protocols,state='readonly',width=31,
            values=['增强版：被动看数字 vs 主动计数','经典版：放松 vs 主动计数'])
        self.focus_digit_combo.current(0 if self.focus_digit_mode.get()=='matched' else 1)
        self.focus_digit_combo.pack(side='left',padx=(0,12))
        self.focus_digit_combo.bind('<<ComboboxSelected>>',self._digit_mode_changed)
        ttk.Button(protocols,text='补录受试者计数结果',command=self.save_focus_behavior_report).pack(side='left',padx=8)
        tk.Label(protocols,text='被动数字对照可减少“有数字/无数字”的视觉混杂。',
                 bg='#eef7ef',fg='#557966',font=('Microsoft YaHei',9)).pack(side='left')
        self._update_v17_controls()

    def _digit_mode_changed(self,event=None):
        if self.plugin_running:return
        self.focus_digit_mode.set('matched' if self.focus_digit_combo.current()==0 else 'classic')
        self._update_v17_controls()

    def _update_v17_controls(self):
        p=self.plugin_selected
        pid=str(p['info']['id']) if p else ''
        if hasattr(self,'focus_digit_combo') and self.focus_digit_combo.winfo_exists():
            self.focus_digit_combo.config(state=('readonly' if pid.startswith('focus_digit_count_v')
                                                 and not self.plugin_running else 'disabled'))
        if hasattr(self,'v16_protocol_label') and self.v16_protocol_label.winfo_exists():
            if pid.startswith('focus_digit_count_v'):
                self.v16_protocol_label.config(text=('增强数字对照：约5分半' if self.focus_digit_mode.get()=='matched'
                                                        else '经典计数：约4分钟'))

    def plugin_selected_changed(self,event=None):
        super().plugin_selected_changed(event)
        self._update_v17_controls()

    def open_participant_window(self):
        try:
            win=self.participant_window
            if win is None or not win.exists() or not isinstance(win,FocusParticipantWindowV17):
                if win is not None and win.exists():
                    try:win.win.destroy()
                    except Exception:pass
                self.participant_window=FocusParticipantWindowV17(self)
            self.participant_window.show()
            self.plugin_present_status.set('刺激窗口已开启；Esc仅退出全屏｜Ctrl+Shift+P可恢复')
            return self.participant_window
        except Exception as ex:
            messagebox.showerror('刺激窗口错误',str(ex))
            return None

    def start_plugin_protocol(self):
        if self.plugin_running:return super().start_plugin_protocol()
        p=self.plugin_selected
        if p and str(p['info']['id']).startswith('focus_digit_count_v'):
            p['module'].set_protocol_mode(self.focus_digit_mode.get())
        if p and str(p['info']['id']).startswith('focus_redball') and self.ball_mode_var.get()=='ssvep' and not self.plugin_sim_var.get():
            if not messagebox.askyesno('闪烁实验安全提示',
                    '外周闪烁属于探索性视觉刺激，目前显示时序未经光学验证。\n'
                    '对闪烁敏感、有光敏性癫痫风险者不应参与。\n'
                    '已确认受试者符合条件且愿意进行闪烁任务吗？'):
                return
        result=super().start_plugin_protocol()
        if self.plugin_running:
            self.plugin_add_marker('participant_presentation_policy','startup',{
                'timer_during_analysis':bool(self.focus_show_task_timer.get()),
                'display': 'independent_Tk_subject_window',
                'countdown_in_excluded_transitions':True,
                'warning':'host UI dispatch timestamps are not verified screen photon onsets'
            })
        self._update_v17_controls()
        return result

    def plugin_tick(self):
        super().plugin_tick()
        if not self.plugin_running:return
        win=self.participant_window
        if win is None or not win.exists():return
        if self.focus_show_task_timer.get() and bool((self.plugin_state or {}).get('analyze',False)):
            # Enough for human timer; no rapid animated countdown in formal mode.
            now=time.perf_counter_ns()
            if now-getattr(self,'_v17_last_timer_ns',0)>250_000_000:
                self._v17_last_timer_ns=now
                if (self.plugin_state or {}).get('visual_mode')!='red_ball':win.paint()

    def save_focus_behavior_report(self):
        folder=Path(self.plugin_session_dir) if self.plugin_session_dir else None
        p=self.plugin_selected
        if self.plugin_running:
            return messagebox.showwarning('实验仍在进行','请等实验结束再补录受试者计数结果。')
        if not folder or not folder.exists() or not p or not str(p['info']['id']).startswith('focus_digit_count_v'):
            return messagebox.showwarning('未找到数字实验','请先完成数字计数V4实验。')
        info=getattr(p['module'],'_RUN_INFO',{})
        actual=info.get('true_count')
        target=info.get('target_digit')
        if actual is None:
            summ=folder/'focus_plugin_summary.json'
            if summ.exists():
                try:
                    saved=json.loads(summ.read_text(encoding='utf-8'))
                    actual=saved.get('run_info',{}).get('true_count')
                    target=saved.get('run_info',{}).get('target_digit')
                except Exception:pass
        if actual is None:
            return messagebox.showerror('缺少标签','没有找到本次专注目标的真实出现次数。')
        reported=simpledialog.askinteger('补录专注计数','请记录受试者本人回报的目标数字出现次数：\n'
                    '不要提前告诉被试真实次数。',parent=self,minvalue=0,maxvalue=999)
        if reported is None:return
        actual=int(actual);reported=int(reported)
        row=dict(target_digit=target,reported_count=reported,true_count=actual,
                 absolute_error=abs(actual-reported),exact_match=int(actual==reported),
                 source='participant_self_report_after_experiment',
                 session_folder=folder.name)
        with (folder/'digit_behavior_report.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(row.keys()))
            writer.writeheader();writer.writerow(row)
        (folder/'digit_behavior_report.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
        # Update the previous session summary and manifest before re-zipping.
        host=folder/'host_summary.json'
        if host.exists():
            try:
                old=json.loads(host.read_text(encoding='utf-8'))
                old['digit_behavior_report']=row
                host.write_text(json.dumps(old,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
            except Exception:pass
        manifest_path=folder/'session_manifest.json'
        if manifest_path.exists():
            try:
                meta=json.loads(manifest_path.read_text(encoding='utf-8'))
                meta['files']=[dict(name=q.name,bytes=q.stat().st_size) for q in sorted(folder.iterdir())
                               if q.is_file() and q.name!='session_manifest.json']
                manifest_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
            except Exception:pass
        # Update ZIP after the post-session report was collected.
        zip_path=shutil.make_archive(str(folder),'zip',str(folder))
        self.plugin_status_var.set(f'已补录：受试者报告{reported}次，实际{actual}次，误差{abs(actual-reported)}次。\n已更新ZIP：{zip_path}')
        messagebox.showinfo('行为结果已记录',f'受试者报告：{reported} 次\n实际出现：{actual} 次\n绝对误差：{abs(actual-reported)} 次\n\n已更新ZIP。')

    def plugin_finish(self,aborted=False,reason=''):
        out=super().plugin_finish(aborted=aborted,reason=reason)
        self._update_v17_controls()
        if not aborted and self.plugin_selected and str(self.plugin_selected['info']['id']).startswith('focus_digit_count_v'):
            self.plugin_status_var.set(self.plugin_status_var.get()+
                '\n正式数字实验已完成；请让受试者独立回报目标数字次数，再点击“补录受试者计数结果”。')
        return out





# ============================================================
# V19 - Real/simulation safety + robust red ball view.
# Legacy V18 quality / preflight / TCP / API2 code stays unchanged.
# ============================================================
class FocusParticipantWindowV19(FocusParticipantWindowV17):
    def paint(self):
        phase=dict(getattr(self,'phase',{}) or {})
        if getattr(self,'active',False) and phase.get('visual_mode')=='red_ball':
            if not self.exists():return
            c=self.canvas
            c.delete('all')
            w=max(500,c.winfo_width());h=max(330,c.winfo_height())
            c.create_rectangle(0,0,w,h,fill='#101924',outline='')
            z=getattr(self.app,'ball_state',None)
            if phase.get('ball_mode','pursuit')=='ssvep':
                cx,cy=w*.5,h*.5
                c.create_line(cx-18,cy,cx+18,cy,fill='#e6efff',width=3)
                c.create_line(cx,cy-18,cx,cy+18,fill='#e6efff',width=3)
            if not z:
                # A clear visible target even before the first motion callback.
                x,y,r=w*.70,h*.50,max(12,int(min(w,h)*.035))
                visible=True
            else:
                x=float(z['x'])*w;y=float(z['y'])*h
                r=max(12,int(float(z['radius'])*min(w,h)))
                visible=bool(z.get('visible',True))
            if visible:
                c.create_oval(x-r-3,y-r-3,x+r+3,y+r+3,fill='#7d2431',outline='')
                c.create_oval(x-r,y-r,x+r,y+r,fill='#f14358',outline='#ff95a0',width=2)
                c.create_oval(x-.45*r,y-.52*r,x-.09*r,y-.14*r,fill='#ffc4cb',outline='')
            return
        super().paint()


class EEGPlatformV19(EEGPlatformV17):
    def __init__(self):
        self._v19_last_ball_ns=0
        self._v19_last_ball_phase=None
        super().__init__()
        # Fail-safe: default to real acquisition, not a silently running simulator.
        self.plugin_sim_var.set(False)
        self.plugin_fast_var.set(False)
        self.title('16CH EEG Platform V19 | REAL-first + Focus / Music')

    def show_plugin_page(self):
        super().show_plugin_page()
        root=self.body.winfo_children()[0]
        warning=tk.Frame(root,bg='#fff5e9',padx=12,pady=7)
        warning.pack(fill='x',pady=(3,6))
        tk.Label(warning,text='采集保护：真实实验必须关闭“模拟250Hz”，并确认 ESP32-S3 正在连续发送真实数据。',
            bg='#fff5e9',fg='#974012',font=('Microsoft YaHei',11,'bold')).pack(side='left')
        ttk.Button(warning,text='测试红球画面',command=self.preview_redball_10s).pack(side='right',padx=7)

    def open_participant_window(self):
        try:
            win=self.participant_window
            if win is None or not win.exists() or not isinstance(win,FocusParticipantWindowV19):
                if win is not None and win.exists():
                    try:win.win.destroy()
                    except Exception:pass
                self.participant_window=FocusParticipantWindowV19(self)
            self.participant_window.show()
            self.plugin_present_status.set('受试者窗口已打开：F11全屏；Esc退出全屏；Ctrl+Shift+P恢复')
            return self.participant_window
        except Exception as exc:
            messagebox.showerror('受试者显示错误',str(exc))
            return None

    def preview_redball_10s(self):
        if self.plugin_running:
            return messagebox.showinfo('正在采集','请先结束当前实验。')
        win=self.open_participant_window()
        if not win:return
        phase={'code':'PREVIEW_REDBALL','visual_mode':'red_ball','ball_mode':'pursuit',
               'ball_config':{'seed':1234,'speed_norm':.20,'radius_norm':.047},
               'name':'红球预览','analyze':False}
        self.ball_state=None
        self._ball_initialize(phase)
        win.render(phase,'',True)
        end=time.perf_counter()+10
        def update():
            if self.plugin_running or not win.exists():return
            if time.perf_counter()>=end:
                win.render({},'+',False)
                self.ball_state=None
                return
            z=self.ball_state
            now=time.perf_counter_ns()
            dt=min(.06,max(0,(now-z['t_last'])/1e9));z['t_last']=now
            z['x']+=z['vx']*dt;z['y']+=z['vy']*dt
            for axis in ('x','y'):
                mn,mx=z[axis+'min'],z[axis+'max']
                if z[axis]<mn or z[axis]>mx:
                    z[axis]=max(mn,min(mx,z[axis]));z['v'+axis]*=-1
            win.paint()
            self.after(33,update)
        self.after(33,update)

    def _ball_tick(self):
        # V15's separate animation timer is replaced by the main plugin tick.
        # This prevents a Tk callback exception from silently stopping the ball.
        self.ball_after_id=None

    def plugin_tick(self):
        super().plugin_tick()
        if not self.plugin_running:return
        phase=dict(self.plugin_state or {})
        if phase.get('visual_mode')!='red_ball':return
        if not self.plugin_present_enabled.get():
            return self.plugin_fail('REDBALL_DISPLAY_NOT_ENABLED')
        win=self.participant_window
        if win is None or not win.exists():
            return self.plugin_fail('REDBALL_DISPLAY_NOT_FOUND')
        try:
            if not win.active or win.phase.get('code')!=phase.get('code'):
                win.render(phase,'',True)
            if self.ball_state is None or self.ball_key!=self.plugin_idx:
                self._ball_initialize(phase)
            # Main platform GUI at ~20Hz is sufficient for exploratory eye tracking,
            # but not for precision SSVEP. GUI timestamps are NOT physical photon onsets.
            self._ball_advance_and_record(win,phase)
        except Exception as exc:
            self.plugin_fail('REDBALL_RENDER_ERROR: '+str(exc))

    def start_plugin_protocol(self):
        if self.plugin_running:return
        sim=bool(self.plugin_sim_var.get())
        if sim:
            if not getattr(self,'_managed_confirmations',False) and not messagebox.askyesno('SIMULATED EEG / 仅软件验证',
                '当前采集源是【模拟 EEG】！\n\n'
                '即使完整运行音乐或数字实验，也不会记录来自头戴设备的真实脑电。\n'
                '本次只用于测试插件、刺激与行为日志。仍要继续吗？'):
                return
        else:
            snap=self.stream.snapshot()
            if not snap.get('connected') or snap.get('error'):
                return messagebox.showerror('真实设备未连接',
                    '选择 REAL EEG 但没有连接到 EEG_BENCH_RLD_AUDIT。\n'
                    '请先连接 192.168.4.1:9001；不要切回模拟模式来代替真实采集。')
            # Verify frame counter is advancing; connected TCP alone is insufficient.
            before=int(snap.get('total_frames',snap.get('frame_count',0)) or 0)
            
            later=self.stream.snapshot()
            after=int(later.get('total_frames',later.get('frame_count',0)) or 0)
            if after<=before and not later.get('fps',0):
                return messagebox.showerror('真实帧检查失败','设备已经连接，但没有检测到持续传输的脑电帧。禁止启动正式实验。')
            if not getattr(self,'_managed_confirmations',False) and not messagebox.askyesno('最终确认：REAL EEG',
                '本次会保存【真实设备采集的 EEG】，不是模拟波形。\n'
                '请确认：采集板电池供电、16通道佩戴正确、信号质量检查完成。\n\n'
                '本次真实实验要开始了吗？'):
                return
        result=super().start_plugin_protocol()
        if self.plugin_running and self.plugin_session_dir:
            path=Path(self.plugin_session_dir)/'metadata.json'
            if path.exists():
                try:
                    meta=json.loads(path.read_text(encoding='utf-8'))
                    meta['platform']='EEG_PLATFORM_V19_REAL_SAFE'
                    meta['verified_source_mode']='SIMULATED' if sim else 'REAL_EEG'
                    meta['user_confirmed_data_source']=True
                    path.write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
                except Exception:pass
        return result






# ============================================================
# V19 integrated in-plugin feedback and field quality.
# Single main platform; no external post-session Python program.
# 250 Hz / 16 ch / 52-byte raw frame and hardware protocol unchanged.
# ============================================================
from tkinter import messagebox, ttk

class EEGPlatformIntegratedV19(EEGPlatformV19):
    def __init__(self):
        super().__init__()
        self.title('16CH EEG Platform V19 | 六插件 · 实验后自动核对')
        self._field_counter_base={}
        self._field_last_warning=''
        self._field_events=[]
        self._field_last_checked=0.0
        self._latest_feedback_folder=None
        self._latest_feedback_plugin=None
        self._latest_feedback_simulation=False

    def show_plugin_page(self):
        super().show_plugin_page()
        # Operator can reopen or correct the LAST session without a separate tool.
        root=self.body.winfo_children()[0]
        bar=tk.Frame(root,bg='#eff5fd',padx=8,pady=4)
        bar.pack(fill='x',pady=(3,5))
        tk.Label(bar,text='任务内回答自动保存；其他主观反馈可在此补录/修改。',
                 bg='#eff5fd',fg='#24476b',font=('Microsoft YaHei',9)).pack(side='left')
        ttk.Button(bar,text='核对/修改最近一次实验反馈',command=self.reopen_last_feedback).pack(side='right')

    def start_plugin_protocol(self):
        rv=super().start_plugin_protocol()
        if self.plugin_running:
            self._field_events=[]
            self._field_last_warning=''
            self._field_last_checked=0.0
            status,_=self.poller.get()
            self._field_counter_base={k:status.get(k) for k in ('ring_overflow','scheduler_drops','tcp_errors')}
        return rv

    def plugin_tick(self):
        super().plugin_tick()
        if not self.plugin_running or self.plugin_source!='REAL_EEG':return
        if time.monotonic()-self._field_last_checked<3.0:return
        self._field_last_checked=time.monotonic()
        try:
            snap=self.plugin_receiver.snapshot()
            status,_=self.poller.get()
            issues=[]
            for ch,arr in enumerate(snap['data']):
                if len(arr)<125:continue
                recent=arr[-min(len(arr),500):]
                ratio95=float(np.mean(np.abs(recent)>=8388607*.95))
                ratio90=float(np.mean(np.abs(recent)>=8388607*.90))
                if ratio95>=.05:issues.append(f'CH{ch} 超过95%量程 {ratio95*100:.1f}%')
                elif ratio90>=.10:issues.append(f'CH{ch} 超过90%量程 {ratio90*100:.1f}%')
            for key in ('ring_overflow','scheduler_drops','tcp_errors'):
                before=self._field_counter_base.get(key)
                now=status.get(key)
                if isinstance(before,(int,float)) and isinstance(now,(int,float)) and now>before:
                    issues.append(f'{key} +{now-before}')
            warn='；'.join(issues)
            if warn:
                self.plugin_stream_var.set(self.plugin_stream_var.get()+' | 质控: '+warn)
                if warn!=self._field_last_warning:
                    self._field_events.append(dict(wall=datetime.now().isoformat(),
                         phase=self.plugin_state.get('code',''),
                         frame=self.plugin_receiver.recording_status().get('frames',0),warning=warn))
                    self.plugin_add_marker('field_quality_warning',warn,dict(warning=warn))
                    self._field_last_warning=warn
        except Exception as exc:
            self._field_events.append(dict(wall=datetime.now().isoformat(),error=str(exc)))

    def _write_feedback_files(self, folder, plugin, values, derived, feedback_status):
        folder=Path(folder)
        info=plugin['info']
        payload={
            'schema_version':'integrated_feedback_v1',
            'plugin_id':info['id'],
            'plugin_name':info['name'],
            'feedback_status':feedback_status,
            'captured_at':datetime.now().isoformat(timespec='seconds'),
            'source':'participant_or_operator_post_experiment_form',
            'answers':values,
            'derived':derived or {},
            'note':'未填字段保留为null；主观值不是自动采集的脑电指标。',
        }
        (folder/'participant_feedback.json').write_text(
            json.dumps(payload,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        # Backward-compatible, separately named behavior summaries.
        # Never rewrite original in-task key events or raw EEG frames.
        pid=str(info.get('id',''))
        if feedback_status=='COMPLETED' and pid.startswith('focus_digit_count'):
            report={key:(derived or {}).get(key) for key in
                ('target_digit','true_count','reported_count','absolute_error','exact_match','protocol_mode')}
            report.update(feedback_source='participant_self_report_after_experiment',
                          timestamp=payload['captured_at'])
            (folder/'digit_behavior_report.json').write_text(
                json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
            with (folder/'digit_behavior_report.csv').open('w',newline='',encoding='utf-8-sig') as df:
                dw=csv.DictWriter(df,fieldnames=list(report));dw.writeheader();dw.writerow(report)
        if feedback_status=='COMPLETED' and pid.startswith('music_attention'):
            # In-task ratings stay unchanged in music_cpt_audio_ratings.csv.
            # Revised/confirmed values live in a new unambiguous file.
            row=dict(participant=self.subject_id.get(),
                     music_condition=(derived or {}).get('music_condition'),
                     session_number=(derived or {}).get('session_number'),
                     pleasantness_1_7=values.get('pleasantness'),
                     familiarity_1_7=values.get('familiarity'),
                     arousal_1_7=values.get('arousal'),
                     source='operator_confirmed_post_session',
                     original_in_task_scores_preserved=True)
            with (folder/'music_cpt_audio_ratings_confirmed.csv').open(
                    'w',newline='',encoding='utf-8-sig') as rf:
                rw=csv.DictWriter(rf,fieldnames=list(row));rw.writeheader();rw.writerow(row)
        flat={'plugin_id':info['id'],'feedback_status':feedback_status,'captured_at':payload['captured_at']}
        flat.update(values)
        for k,v in (derived or {}).items():
            flat['derived_'+k]=v if isinstance(v,(int,float,str,bool)) or v is None else json.dumps(v,ensure_ascii=False,default=str)
        with (folder/'participant_feedback.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat.keys()))
            writer.writeheader();writer.writerow({k:'' if v is None else v for k,v in flat.items()})
        host=folder/'host_summary.json'
        if host.exists():
            try:
                d=json.loads(host.read_text(encoding='utf-8'))
                d['participant_feedback']=payload
                host.write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
            except Exception:
                (folder/'feedback_update_warning.txt').write_text(traceback.format_exc(),encoding='utf-8')
        self._archive_session(folder)
        return payload

    def _archive_session(self, folder):
        folder=Path(folder)
        manifest=folder/'session_manifest.json'
        if manifest.exists():
            try: d=json.loads(manifest.read_text(encoding='utf-8'))
            except Exception: d={}
            d['files']=[{'name':q.name,'bytes':q.stat().st_size} for q in sorted(folder.iterdir())
                        if q.is_file() and q.name!='session_manifest.json']
            manifest.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        # Rebuild the SAME named session ZIP as the normal V19 workflow.
        # EEG raw frames are not altered.
        return shutil.make_archive(str(folder),'zip',str(folder))

    def _feedback_dialog(self, folder, plugin):
        folder=Path(folder)
        module=plugin['module']
        spec_fn=getattr(module,'feedback_spec',None)
        if not callable(spec_fn):
            return self._write_feedback_files(folder,plugin,{}, {},'NOT_IMPLEMENTED')
        spec=spec_fn()
        fields=spec.get('fields',[])
        previous={}
        dest=folder/'participant_feedback.json'
        if dest.exists():
            try: previous=json.loads(dest.read_text(encoding='utf-8')).get('answers',{})
            except Exception: previous={}
        win=tk.Toplevel(self)
        win.title(str(spec.get('title') or '实验结束｜信息核对'))
        win.geometry('640x'+str(min(670,250+55*len(fields))))
        win.minsize(580,400)
        win.transient(self)
        win.grab_set()
        panel=tk.Frame(win,bg='white',padx=16,pady=12)
        panel.pack(fill='both',expand=True)
        tk.Label(panel,text=str(spec.get('title','实验反馈')),
                 font=('Microsoft YaHei',16,'bold'),bg='white').pack(anchor='w',pady=(0,5))
        tk.Label(panel,text=str(spec.get('intro','')),
                 wraplength=585,justify='left',bg='white',fg='#445269',
                 font=('Microsoft YaHei',10)).pack(fill='x',anchor='w',pady=(0,12))
        ctl={}
        form=tk.Frame(panel,bg='white');form.pack(fill='both',expand=True)
        for i,fd in enumerate(fields):
            kind=fd.get('kind','text')
            default=previous.get(fd['id'],fd.get('default'))
            row=tk.Frame(form,bg='white');row.pack(fill='x',pady=5)
            tk.Label(row,text=fd['label']+(' *' if fd.get('required') else ''),
                     width=29,anchor='w',bg='white',font=('Microsoft YaHei',9)).pack(side='left')
            if kind=='choice':
                var=tk.StringVar(value='' if default is None else str(default))
                w=ttk.Combobox(row,textvariable=var,values=fd.get('choices',[]),state='readonly',width=25)
            elif kind=='scale':
                var=tk.StringVar(value='' if default is None else str(default))
                w=ttk.Combobox(row,textvariable=var,values=[str(x) for x in range(1,8)],state='readonly',width=25)
            else:
                var=tk.StringVar(value='' if default is None else str(default))
                w=ttk.Entry(row,textvariable=var,width=28)
            w.pack(side='left',fill='x',expand=True,padx=(8,0))
            ctl[fd['id']]=(fd,var)
        note=tk.Label(panel,text='“稍后补录”会记录为未完成，不会伪造主观评分。',
                      fg='#6c7887',bg='white',font=('Microsoft YaHei',9))
        note.pack(fill='x',pady=(8,4))
        btnrow=tk.Frame(panel,bg='white');btnrow.pack(fill='x',pady=5)
        decision={'action':'DEFERRED','values':{}}
        def save():
            answers={}
            for key,(fd,var) in ctl.items():
                raw=var.get().strip()
                if fd.get('required') and not raw:
                    messagebox.showwarning('缺少必填反馈',f"请填写：{fd['label']}",parent=win);return
                if not raw: answers[key]=None;continue
                try:
                    if fd.get('kind') in ('scale','integer'):
                        val=int(raw)
                        lo=fd.get('min',1 if fd.get('kind')=='scale' else None)
                        hi=fd.get('max',7 if fd.get('kind')=='scale' else None)
                        if lo is not None and val<lo:raise ValueError()
                        if hi is not None and val>hi:raise ValueError()
                        answers[key]=val
                    else:answers[key]=raw
                except (ValueError,TypeError):
                    messagebox.showwarning('格式错误',f"请检查：{fd['label']}",parent=win);return
            decision.update(action='COMPLETED',values=answers)
            win.destroy()
        def defer():
            # Preserve partial responses but mark them explicitly incomplete.
            decision.update(action='DEFERRED',values={key: (var.get().strip() or None) for key,(_,var) in ctl.items()})
            win.destroy()
        ttk.Button(btnrow,text='稍后补录',command=defer).pack(side='left')
        ttk.Button(btnrow,text='提交并更新Session ZIP',command=save).pack(side='right')
        win.protocol('WM_DELETE_WINDOW',defer)
        try: win.lift();win.focus_force()
        except Exception:pass
        self.wait_window(win)
        values=decision['values']
        if decision['action']=='COMPLETED':
            extra=getattr(module,'feedback_postprocess',None)
            derived=extra(values) if callable(extra) else {}
        else: derived={}
        result=self._write_feedback_files(folder,plugin,values,derived,decision['action'])
        if getattr(self,'_managed_confirmations',False):return result
        if decision['action']=='COMPLETED':
            comparison=derived or {}
            digit_msg=''
            if comparison.get('true_count') is not None:
                digit_msg=(f"\n受试者报告={comparison.get('reported_count')} 次，"
                           f"真实出现={comparison.get('true_count')} 次，"
                           f"误差={comparison.get('absolute_error')} 次。")
            messagebox.showinfo('已记录并归档',
                '实验反馈已写入 participant_feedback.json / .csv，'
                '并更新本次Session ZIP。'+digit_msg,parent=self)
        else:
            messagebox.showinfo('反馈待补录',
                '脑电原始记录已保存。反馈明确标记为 DEFERRED。'
                '\n可在第6步点击“核对/修改最近一次实验反馈”重新填写。',parent=self)
        return result

    def reopen_last_feedback(self):
        if self.plugin_running:
            return messagebox.showwarning('实验运行中','请先完成或中止当前实验。',parent=self)
        if not self._latest_feedback_folder or not Path(self._latest_feedback_folder).exists():
            return messagebox.showinfo('没有最近记录','请先执行并完成至少一轮插件实验。',parent=self)
        try:
            self._feedback_dialog(self._latest_feedback_folder,self._latest_feedback_plugin)
        except Exception as exc:
            messagebox.showerror('核对失败',traceback.format_exc(),parent=self)

    def save_focus_behavior_report(self):
        # Override the old V17 manual digit-only button with integrated review.
        return self.reopen_last_feedback()

    def plugin_finish(self,aborted=False,reason=''):
        if not self.plugin_running:return
        folder=Path(self.plugin_session_dir) if self.plugin_session_dir else None
        current_plugin=self.plugin_selected
        origin=self.plugin_source
        rv=super().plugin_finish(aborted=aborted,reason=reason)
        if not folder or not folder.exists():return rv
        try:
            (folder/'field_quality_events.json').write_text(json.dumps({
                'schema_version':'field_quality_integrated_v1',
                'result':'ABORTED' if aborted else 'COMPLETED',
                'events':self._field_events,
                'initial_counters':self._field_counter_base,
                'note':'Quality warnings only; not an electrical safety clearance.'},
                 ensure_ascii=False,indent=2),encoding='utf-8')
            self._latest_feedback_folder=folder
            self._latest_feedback_plugin=current_plugin
            self._latest_feedback_simulation=(origin=='SIMULATED')
            self._archive_session(folder)
            if not aborted:
                self._feedback_dialog(folder,current_plugin)
            self.plugin_status_var.set('Session已归档：'+str(folder)+'.zip'
                                       + ('\n反馈可在本页修改' if not aborted else '\n实验中止，未弹出评分'))
        except Exception:
            error=traceback.format_exc()
            (folder/'integrated_feedback_error.txt').write_text(error,encoding='utf-8')
            self._archive_session(folder)
            messagebox.showwarning('反馈界面异常',
                '原始EEG和实验阶段标记已保存。反馈窗口发生错误：\n'+error[-1800:],parent=self)
        return rv



# ========================================================================
# V19 Field refinement: participant-first counting + safe plugin manager
# ========================================================================
import re

class EEGPlatformV19Managed(EEGPlatformIntegratedV19):
    """Keep V19 sampling, TCP, EEG and plugins unchanged; improve UI workflows."""
    def __init__(self):
        super().__init__()
        self.title('16CH EEG Platform V19 | 受试者直接计数 · 插件版本管理')
        self._digit_direct_answer=None
        self._digit_answer_window=None
        self._digit_feedback_pending=False
        self._manager_window=None

    @staticmethod
    def _plugin_family(info):
        pid=str(info.get('id','')).lower().strip()
        pid=re.sub(r'(?:_v\d+)(?=_|$)','',pid)
        pid=re.sub(r'(?:_field|_autoplay|_latest|_updated)(?=_|$)','',pid)
        return pid or 'unknown'

    @staticmethod
    def _plugin_rank(info):
        vers=str(info.get('version',''))
        nums=[int(n) for n in re.findall(r'\d+',vers)[:3]]
        nums=(nums+[0,0,0])[:3]
        # For legacy plugins without version, use their identity if possible.
        pidnums=re.findall(r'_v(\d+)(?=_|$)',str(info.get('id','')))
        if pidnums and nums[0] < int(pidnums[-1]):nums[0]=int(pidnums[-1])
        return tuple(nums)

    def _installed_plugin_candidates(self):
        entries=[]
        PLUGIN_DIR.mkdir(parents=True,exist_ok=True)
        for path in sorted(PLUGIN_DIR.glob('*.py')):
            if path.name.startswith('_'):continue
            try:
                plug=import_eeg_plugin(path)
                entries.append(dict(path=path,plugin=plug,info=plug['info'],
                                    family=self._plugin_family(plug['info']),error=''))
            except Exception as exc:
                entries.append(dict(path=path,plugin=None,info=dict(name=path.stem,
                         id='INVALID',version='?'),family='INVALID:'+path.name,
                         error=str(exc)))
        return entries

    def scan_plugin_files(self):
        if self.plugin_running:return self.plugin_files
        # Inspect EVERY plugin file rather than skipping a duplicate ID on first
        # sight. Different source versions sometimes keep the same plugin ID.
        previous=getattr(self,'plugin_selected',None)
        previous_family=self._plugin_family(previous['info']) if previous else ''
        entries=self._installed_plugin_candidates()
        chosen={}
        for e in entries:
            if e['error']:continue
            plug=e['plugin'];fam=e['family'];old=chosen.get(fam)
            if old is None or (self._plugin_rank(plug['info']),plug['path'].name)> (
                    self._plugin_rank(old['info']),old['path'].name):chosen[fam]=plug
        self.plugin_files=sorted(chosen.values(),key=lambda p:self._plugin_family(p['info']))
        self.plugin_selected=next((p for p in self.plugin_files
            if self._plugin_family(p['info'])==previous_family),
            self.plugin_files[0] if self.plugin_files else None)
        cb=getattr(self,'plugin_combo',None)
        if cb is not None and cb.winfo_exists():
            cb['values']=[p['info']['name']+' v'+str(p['info'].get('version',''))
                           for p in self.plugin_files]
            if self.plugin_selected:cb.current(self.plugin_files.index(self.plugin_selected))
            else:self.plugin_name_var.set('')
            self.plugin_selected_changed()
        if getattr(self,'plugin_status_var',None) is not None:
            bad=[e for e in entries if e['error']]
            hidden=max(0,len(entries)-len(bad)-len(self.plugin_files))
            self.plugin_status_var.set(f'可用实验 {len(self.plugin_files)} 项，已隐藏旧版本 {hidden} 项。'
                  + (f' 无法加载 {len(bad)} 项，可在插件管理中备份移出。' if bad else '')
                  +' 刷新不会删除任何文件。')
        return self.plugin_files

    def show_plugin_page(self):
        super().show_plugin_page()
        # Keep plugin management next to Import/Refresh; avoid consuming extra
        # vertical space on 1366x768 Windows laptops.
        if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():
            self.plugin_combo.config(width=38)
            controls=self.plugin_combo.master
            ttk.Button(controls,text='插件管理｜删/整理/覆盖',
                       command=self.open_plugin_manager).pack(side='left',padx=3)
        # The old V17 button suggested asking an operator for the digit count.
        # Disable that misleading entry; self-entry now occurs in participant view.
        def update_old_controls(widget):
            for child in widget.winfo_children():
                if isinstance(child,ttk.Button):
                    label=str(child.cget('text'))
                    if '补录受试者计数结果' in label:
                        child.config(text='计数：受试者自行填写',state='disabled')
                    elif '核对/修改最近一次实验反馈' in label:
                        child.config(text='管理员修正最后一次反馈（可选）')
                update_old_controls(child)
        update_old_controls(self.body)
        self.scan_plugin_files()

    def _backup_one(self,path,why):
        path=Path(path)
        if not path.exists():return None
        backup=Path(BASE_DIR)/'eeg_plugin_backups'/datetime.now().strftime('%Y%m%d')
        backup.mkdir(parents=True,exist_ok=True)
        target=backup/(datetime.now().strftime('%H%M%S_%f')+'_'+path.name)
        shutil.move(str(path),str(target))
        manifest=backup/'backup_actions.jsonl'
        with manifest.open('a',encoding='utf-8') as f:
            f.write(json.dumps({'when':datetime.now().isoformat(),'action':why,
                 'from':str(path),'backup':str(target)},ensure_ascii=False)+'\n')
        return target

    def _install_plugins(self,paths):
        if self.plugin_running:
            messagebox.showwarning('实验进行中','实验结束后才能管理插件。');return
        PLUGIN_DIR.mkdir(parents=True,exist_ok=True)
        ok=[];bad=[]
        for candidate_path in paths:
            source=Path(candidate_path)
            try:
                new=import_eeg_plugin(source)
                family=self._plugin_family(new['info'])
                destination=PLUGIN_DIR/source.name
                old=[e for e in self._installed_plugin_candidates()
                     if not e['error'] and e['family']==family]
                # Existing active version is compared to avoid silent downgrade.
                biggest=max((self._plugin_rank(e['info']) for e in old),default=(-1,-1,-1))
                if biggest>self._plugin_rank(new['info']):
                    if not messagebox.askyesno('可能降级',f'{new["info"]["name"]} 的版本低于现有版本。\n确认使用旧版替换吗？'):
                        continue
                if source.resolve()==destination.resolve() and len(old)==1:
                    ok.append(source.name+'（已经安装）');continue
                if old:
                    names='\n'.join('• '+e['path'].name+'  v'+str(e['info'].get('version')) for e in old)
                    if not messagebox.askyesno('同实验版本替换',
                        f'检测到同一实验项目【{family}】已安装：\n{names}\n\n'
                        '是否先将旧文件移动到 eeg_plugin_backups，再安装新插件？'
                        '\n不会删除以前的Session数据。'):
                        continue
                # Byte snapshot for self-file updates when source is same path.
                samefile=source.resolve()==destination.resolve()
                file_bytes=source.read_bytes()
                for e in old:self._backup_one(e['path'],'import_replace_same_family')
                destination.write_bytes(file_bytes)
                # Validate actual installed destination. Rollback on exception is
                # outside this step but previous versions remain in backups.
                import_eeg_plugin(destination)
                ok.append(new['info']['name'])
            except Exception as exc:
                bad.append(f'{source.name}: {exc}')
        self.scan_plugin_files()
        messagebox.showinfo('插件导入结果',f'成功 {len(ok)} 项：\n'+ '\n'.join(ok[:12])+(
                '\n失败：\n'+'\n'.join(bad[:7]) if bad else '')+
                '\n\n旧版文件保留在 eeg_plugin_backups 文件夹。')

    def _plugin_manager_rows(self):
        candidates=self._installed_plugin_candidates()
        best={}
        for c in candidates:
            if c['error']:continue
            fam=c['family'];old=best.get(fam)
            if old is None or self._plugin_rank(c['info'])>self._plugin_rank(old['info']):best[fam]=c
        return [(c, '不可加载' if c['error'] else
                   '当前版本' if c is best.get(c['family']) else '旧版/重复')
                for c in candidates]

    def open_plugin_manager(self):
        if self.plugin_running:
            return messagebox.showwarning('实验进行中','结束实验后才能管理插件。')
        win=getattr(self,'_manager_window',None)
        if win is not None and win.winfo_exists():win.lift();return
        win=tk.Toplevel(self);self._manager_window=win
        win.title('插件管理｜自动识别版本·可恢复备份')
        win.geometry('1120x580');win.minsize(800,450)
        win.transient(self)
        top=tk.Frame(win,padx=12,pady=8);top.pack(fill='x')
        tk.Label(top,text='同一实验项目的多个版本会自动归类；“整理”只移动旧版到备份，不删除任何Session。',
                 font=('Microsoft YaHei',10),anchor='w').pack(fill='x')
        frm=tk.Frame(win,padx=10);frm.pack(fill='both',expand=True)
        cols=('name','family','version','status','file')
        tree=ttk.Treeview(frm,columns=cols,show='headings',selectmode='extended')
        for key,label,width in [('name','实验名称',250),('family','归属项目',190),
             ('version','版本',95),('status','状态',115),('file','文件名',320)]:
            tree.heading(key,text=label);tree.column(key,width=width,stretch=(key!='status'))
        bar=ttk.Scrollbar(frm,orient='vertical',command=tree.yview)
        tree.configure(yscrollcommand=bar.set);bar.pack(side='right',fill='y')
        tree.pack(side='left',fill='both',expand=True)
        rows={}
        def refresh():
            rows.clear()
            for x in tree.get_children():tree.delete(x)
            for i,(entry,status) in enumerate(self._plugin_manager_rows()):
                code=f'r{i}'; rows[code]=entry
                info=entry['info']
                tree.insert('', 'end',iid=code,values=(info.get('name',''),entry['family'],
                        info.get('version',''),status,entry['path'].name))
            self.scan_plugin_files()
        actions=tk.Frame(win,padx=12,pady=11);actions.pack(fill='x')
        def archive_selected():
            chosen=[rows[x] for x in tree.selection() if x in rows]
            if not chosen:return messagebox.showinfo('未选择','请在上方列表选择需要移至备份的插件。',parent=win)
            text='\n'.join('• '+e['path'].name for e in chosen[:18])
            if not messagebox.askyesno('确认备份并移出',f'这 {len(chosen)} 项将从已安装插件中移走：\n{text}\n\n'
                            '旧源码将移动到 eeg_plugin_backups，可手动导回。历史Session不变。',parent=win):return
            for e in chosen:self._backup_one(e['path'],'user_archive_selected')
            refresh()
        def tidy():
            olds=[e for e,status in self._plugin_manager_rows() if status=='旧版/重复']
            if not olds:return messagebox.showinfo('无需整理','当前没有识别到需要整理的重复旧版本。',parent=win)
            text='\n'.join('• '+e['path'].name for e in olds[:25])
            if not messagebox.askyesno('一键整理旧版本',
                     f'找到 {len(olds)} 个旧版本/重复插件：\n{text}\n\n'
                     '确认移动到备份目录？最新版本将继续可用。',parent=win):return
            for e in olds:self._backup_one(e['path'],'tidy_older_versions')
            refresh()
        def import_new():
            paths=filedialog.askopenfilenames(title='选择最新版插件PY（自动归类并备份旧版）',
                  filetypes=[('Python实验插件','*.py')],parent=win)
            if paths:self._install_plugins(paths);refresh()
        ttk.Button(actions,text='导入新版｜自动备份覆盖同系列',command=import_new).pack(side='left',padx=4)
        ttk.Button(actions,text='整理重复/旧版本',command=tidy).pack(side='left',padx=4)
        ttk.Button(actions,text='删除所选（移入备份）',command=archive_selected).pack(side='left',padx=4)
        ttk.Button(actions,text='刷新',command=refresh).pack(side='right',padx=4)
        ttk.Button(actions,text='关闭',command=win.destroy).pack(side='right',padx=4)
        tk.Label(win,text='备份目录：'+str(Path(BASE_DIR)/'eeg_plugin_backups'),
                 anchor='w',fg='#57637a',font=('Microsoft YaHei',9),padx=15,pady=5).pack(fill='x')
        refresh()

    def start_plugin_protocol(self):
        self._digit_direct_answer=None
        self._digit_feedback_pending=False
        self._close_digit_input()
        return super().start_plugin_protocol()

    def plugin_next_phase(self):
        # Insert participant response IMMEDIATELY after active target counting.
        # Raw EEG continues and this phase is labeled 'exclude'.
        next_idx=self.plugin_idx+1
        entering=(self.plugin_running and self.plugin_selected and
            str(self.plugin_selected['info'].get('id','')).startswith('focus_digit_count') and
            next_idx<len(self.plugin_protocol) and
            self.plugin_protocol[next_idx].get('code')=='FEEDBACK')
        rv=super().plugin_next_phase()
        if entering and self.plugin_running and self.plugin_state.get('code')=='FEEDBACK':
            self._digit_feedback_pending=True
            self.plugin_phase_end_ns=time.perf_counter_ns()+int(300e9)
            self.plugin_timer_var.set('等待受试者输入')
            self.after_idle(self._show_digit_entry)
        return rv

    def plugin_tick(self):
        rv=super().plugin_tick()
        if self.plugin_running and self._digit_feedback_pending and self.plugin_state.get('code')=='FEEDBACK':
            self.plugin_timer_var.set('请受试者自己填写刚才的次数（本阶段不用于EEG分析）')
        return rv

    def _close_digit_input(self):
        win=getattr(self,'_digit_answer_window',None)
        self._digit_answer_window=None
        if win is not None:
            try:
                if win.winfo_exists():win.grab_release();win.destroy()
            except tk.TclError:pass

    def _show_digit_entry(self):
        if not self.plugin_running or self.plugin_state.get('code')!='FEEDBACK':return
        # Response is collected on the PARTICIPANT stimulus display, not the
        # operator dashboard. If hidden, force the participant window open.
        part=self.open_participant_window()
        if part is None or not part.exists():
            return messagebox.showerror('受试者屏幕未就绪',
                    '未能打开受试者窗口。当前仍停留在反馈阶段，请恢复受试者窗口后填写。')
        owner=part.win
        win=tk.Toplevel(owner);self._digit_answer_window=win
        win.title('受试者本人填写｜数字计数结果')
        win.configure(bg='#f8fbff');win.resizable(False,False)
        owner.update_idletasks()
        width,height=660,390
        x=owner.winfo_rootx()+max(0,(owner.winfo_width()-width)//2)
        y=owner.winfo_rooty()+max(0,(owner.winfo_height()-height)//2)
        win.geometry(f'{width}x{height}+{x}+{y}')
        win.transient(owner)
        tk.Label(win,text='请自己输入刚才数到的次数',bg='#f8fbff',fg='#102b49',
               font=('Microsoft YaHei',21,'bold')).pack(pady=(23,7))
        tk.Label(win,text='只填写刚刚的主动计数阶段，不需要询问操作员。\n提交后系统自动核对，正确次数将在本次EEG实验结束后显示。',
                 bg='#f8fbff',fg='#44576f',justify='center',
                 font=('Microsoft YaHei',11)).pack(pady=(0,14))
        count_var=tk.StringVar(value='')
        entry=ttk.Entry(win,textvariable=count_var,justify='center',font=('Arial',25),width=10)
        entry.pack(pady=8)
        def submit():
            raw=count_var.get().strip()
            if not raw.isdigit() or int(raw)>999:
                return messagebox.showwarning('请输入次数','请填写0到999之间的整数。',parent=win)
            self._record_digit_answer(int(raw),None)
            self._close_digit_input()
            self.plugin_stimulus_var.set('已记录')
            self.plugin_instruction_var.set('答案已保存。请准备随后闭眼验证阶段。')
            self.plugin_phase_end_ns=time.perf_counter_ns()+int(1.7e9)
        def skip():
            self._record_digit_answer(None,'PARTICIPANT_SKIPPED')
            self._close_digit_input()
            self.plugin_stimulus_var.set('未填写')
            self.plugin_phase_end_ns=time.perf_counter_ns()+int(1.7e9)
        row=tk.Frame(win,bg='#f8fbff');row.pack(pady=13)
        ttk.Button(row,text='本人确认提交',command=submit).pack(side='left',padx=9)
        ttk.Button(row,text='未数清/跳过',command=skip).pack(side='left',padx=9)
        entry.bind('<Return>',lambda e:submit())
        entry.bind('<KP_Enter>',lambda e:submit())
        win.protocol('WM_DELETE_WINDOW',skip)
        win.lift();win.grab_set();entry.focus_set()

    def _record_digit_answer(self,answer,skip_reason=None):
        if self._digit_direct_answer is not None:return
        info=getattr(self.plugin_selected['module'],'_RUN_INFO',{})
        emitted=[m for m in self.extra_markers if m.get('event')=='focus_stimulus' and
                 m.get('phase_code')=='FOCUS']
        true_count=sum(bool(m.get('payload',{}).get('is_target')) for m in emitted)
        phase=self.plugin_state or {}
        focus_phase=next((p for p in self.plugin_protocol if p.get('code')=='FOCUS'),{})
        total_planned=len(focus_phase.get('timeline',[]))
        dispatched_complete=len(emitted)==total_planned and total_planned>0
        # The source of truth is the actual stimulus event log, not merely
        # the pre-generated intended count. Display event is a host command
        # dispatch, not a photodiode-confirmed physical onset.
        match=(int(answer)==int(true_count) if answer is not None and
                 dispatched_complete else None)
        payload=dict(report_time=datetime.now().isoformat(timespec='milliseconds'),
            source='PARTICIPANT_DIRECT_ENTRY_DURING_FEEDBACK_PHASE',
            reported_count=answer,actual_count=int(true_count),
            planned_count=info.get('true_count'),
            stimuli_dispatched=len(emitted),stimuli_planned=total_planned,
            sequence_complete=dispatched_complete,
            exact_match=match,
            abs_error=abs(int(answer)-int(true_count)) if match is not None else None,
            skip_reason=skip_reason,phase_code='FEEDBACK',
            count_basis='FOCUS focus_stimulus markers emitted by host display dispatcher')
        self._digit_direct_answer=payload
        self._digit_feedback_pending=False
        self.plugin_add_marker('digit_count_subject_entered',
                  'submitted' if answer is not None else 'skipped',payload)
        folder=Path(self.plugin_session_dir)
        (folder/'digit_participant_direct_entry.json').write_text(
            json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        self.plugin_status_var.set('受试者在刺激屏幕直接输入完毕；正确次数将在实验整体结束后显示。')

    def _show_digit_result(self):
        response=self._digit_direct_answer
        if not response:return
        subject=self.open_participant_window()
        if subject is None:return
        w=tk.Toplevel(subject.win);w.title('数字计数｜本次结果')
        w.geometry('590x330');w.configure(bg='white')
        w.transient(subject.win)
        actual=response.get('actual_count')
        given=response.get('reported_count')
        if given is None:line=f'本次未填写计数结果；实际出现 {actual} 次。'
        elif not response.get('sequence_complete'):
            line=f'已记录：{given} 次。刺激序列不完整，无法给出有效的准确性判定。'
        else:line=(f'你数到 {given} 次，实际出现 {actual} 次。\n'+
                    ('计数完全正确。' if response['exact_match'] else
                     f'计数不一致，相差 {response["abs_error"]} 次。'))
        tk.Label(w,text='实验完成 · 数字计数结果',bg='white',
                 font=('Microsoft YaHei',17,'bold')).pack(pady=(25,16))
        tk.Label(w,text=line,bg='white',fg='#233750',justify='center',
                 font=('Microsoft YaHei',17)).pack(pady=9)
        tk.Label(w,text='该结果反映本次数数字任务表现，不等于脑电专注分类准确率。',
                 bg='white',fg='#637081',font=('Microsoft YaHei',10)).pack(pady=12)
        ttk.Button(w,text='完成',command=w.destroy).pack(pady=(2,14))
        w.lift()

    def _show_finish_message(self,title,text):
        # Do not block the next participant feedback/results UI on an operator
        # modal requiring a click. The session location remains shown on page 6.
        self.plugin_status_var.set(str(text))
        return None

    def _feedback_dialog(self,folder,plugin):
        pid=str(plugin['info'].get('id',''))
        if pid.startswith('focus_digit_count'):
            response=self._digit_direct_answer
            if response is None:
                # If participant display failed or 300s timed out, do not
                # use operator recollection to fabricate a completed count.
                response={'reported_count':None,'skip_reason':'NOT_SUBMITTED'}
            val={'reported_count':response.get('reported_count')}
            if val['reported_count'] is not None:
                derived=dict(target_digit=getattr(plugin['module'],'_RUN_INFO',{}).get('target_digit'),
                    true_count=response.get('actual_count'),reported_count=val['reported_count'],
                    absolute_error=response.get('abs_error'),exact_match=response.get('exact_match'),
                    protocol_mode=getattr(plugin['module'],'_RUN_INFO',{}).get('protocol_mode'),
                    stimuli_dispatched=response.get('stimuli_dispatched'),
                    stimuli_planned=response.get('stimuli_planned'),
                    sequence_complete=response.get('sequence_complete'))
                status='COMPLETED' if response.get('sequence_complete') else 'INCOMPLETE_SEQUENCE'
            else:
                derived={};status='DEFERRED'
            result=self._write_feedback_files(folder,plugin,val,derived,status)
            # Explicitly distinguish direct participant entry from operator edit.
            fb=Path(folder)/'participant_feedback.json'
            if fb.exists():
                content=json.loads(fb.read_text(encoding='utf-8'))
                content['source']='PARTICIPANT_DIRECT_ON_STIMULUS_SCREEN'
                content['phase_code']='FEEDBACK'
                fb.write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
                self._archive_session(folder)
            self._show_digit_result()
            return result
        return super()._feedback_dialog(folder,plugin)

    def plugin_finish(self,aborted=False,reason=''):
        self._close_digit_input()
        self._digit_feedback_pending=False
        return super().plugin_finish(aborted=aborted,reason=reason)




# ============================================================
# V19.1 Research Stable: verified session IDs, preplanned task
# allocations, immutable physical layout, ADC rail QC annotations.
# EEG transport and exact raw frame bytes remain unchanged.
# ============================================================
from eeg_v191_qc import evaluate_session as v191_evaluate_session, write_qc_files as v191_write_qc_files
from eeg_v191_schedule import allocate as v191_allocate, save_plan as v191_save_plan
from eeg_v191_features import collect_features as v191_collect_features, write_features as v191_write_features

class EEGPlatformV191Research(EEGPlatformV19Managed):
    PHYSICAL_LAYOUT='广域脑电'

    def __init__(self):
        super().__init__()
        self.title('EEG V19.1 | 16通道广域脑电 · 质量审计 · 研究顺序计划')
        self._v191_plan=None
        self._v191_plan_file=None
        self._v191_active_snapshot=None
        self._v191_live_rail_last=0.0
        self._v191_live_rail_warning=''
        self._v191_manual_folder=None
        self._v191_plan_path_var=tk.StringVar(value='尚未生成任务计划（先做环境预检，再按计划执行三个注意任务）')
        self._v191_random_mode=tk.StringVar(value='平衡随机（推荐）')
        self._v191_run_number=tk.StringVar(value='1')
        # Physical connections are fixed across all V19.1 research sessions.
        self.selected_task=self.PHYSICAL_LAYOUT

    def _v191_check_device_human_mode(self):
        status,error=self.poller.get()
        if status.get('human_use_allowed') is not True:
            messagebox.showerror('固件声明不允许真人采集｜已阻止',
                '设备状态未明确允许人体使用（human_use_allowed != true）。\n'
                '已知RLD_OFF V2为离体测试固件。完成独立电气安全和固件验收前，'
                '不能继续人体连接测试。本平台没有跳过该限制的开关。')
            return False
        return True

    def begin_preflight(self):
        if not self._v191_check_device_human_mode():return
        if self.selected_task!=self.PHYSICAL_LAYOUT:
            return messagebox.showerror('实际电极布局未确认','本版研究统一使用广域脑电16通道。')
        return super().begin_preflight()

    def start_offline_recording(self):
        if not self._v191_check_device_human_mode():return
        rv=super().start_offline_recording()
        if self.stream.recording_status().get('active'):
            self._v191_manual_folder=Path(self.session_dir)
        return rv

    def stop_and_export_session(self):
        # Isolate manual runs from PREVIOUS preflight/plugin folders. The old
        # V19 method reused self.session_dir/stream.record_path and could export
        # a stale recording path against a different subject/session.
        rec=self.stream.recording_status()
        if rec.get('active') and self._v191_manual_folder is not None:
            self.session_dir=str(self._v191_manual_folder)
            info=self.stream.stop_recording()
        else:
            stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            sid=self.safe_name(self.subject_id.get())
            folder=Path(SESSION_ROOT)/f'{stamp}_{sid}_{self.PHYSICAL_LAYOUT}_SNAPSHOT'
            folder.mkdir(parents=True,exist_ok=False)
            self.session_dir=str(folder)
            self.session_started_at=datetime.now().isoformat(timespec='seconds')
            info={'path':'','frames':0,'started_at':None,'error':'NO_ACTIVE_RECORDING_SNAPSHOT_ONLY'}
        try:
            zip_path=self.export_diagnostic_package(info)
            (Path(self.session_dir)/'session_identity_v191.json').write_text(
                json.dumps({'subject_id':self.subject_id.get(),'layout':self.PHYSICAL_LAYOUT,
                            'record_path':info.get('path'),'record_frames':info.get('frames'),
                            'manual_session':bool(info.get('path'))},ensure_ascii=False,indent=2),encoding='utf-8')
            self._archive_session(Path(self.session_dir))
            self.record_text.set('离线记录：已导出')
            messagebox.showinfo('归档已保存',f'独立Session导出：\n{zip_path}\n原始EEG不被覆盖。')
        except Exception as ex:
            messagebox.showerror('导出失败',str(ex))
        finally:
            self._v191_manual_folder=None

    def finish_preflight(self):
        folder=Path(self.session_dir) if self.session_dir else None
        rv=super().finish_preflight()
        if folder and folder.exists():
            self._v191_write_register(folder,'PREFLIGHT','COMPLETED',
                str((self.preflight_report or {}).get('decision','UNKNOWN')),
                behavior='N/A')
        return rv

    def _v191_write_register(self,folder,plugin_id,status,qc,behavior=''):
        path=Path(BASE_DIR)/'eeg_research_session_register.csv'
        fields=['date','subject_id','run_number','session_folder','plugin_id',
                'execution_status','qc_status','behavior_status','relative_zip','plan_file']
        row=dict(date=datetime.now().date().isoformat(),subject_id=self.subject_id.get().strip(),
            run_number=self._v191_plan.get('run_number') if self._v191_plan else '',
            session_folder=Path(folder).name,plugin_id=plugin_id,execution_status=status,
            qc_status=qc,behavior_status=behavior,
            relative_zip=str(Path('eeg_sessions')/(Path(folder).name+'.zip')),
            plan_file=Path(self._v191_plan_file).name if self._v191_plan_file else '')
        import csv as _csv
        new=not path.exists() or path.stat().st_size==0
        with path.open('a',newline='',encoding='utf-8-sig' if new else 'utf-8') as f:
            w=_csv.DictWriter(f,fieldnames=fields)
            if new:w.writeheader()
            w.writerow(row)

    def show_plugin_page(self):
        super().show_plugin_page()
        if not hasattr(self,'plugin_combo') or not self.plugin_combo.winfo_exists():return
        root=self.plugin_combo.master.master
        plan_frame=tk.Frame(root,bg='#f2f5f8',padx=9,pady=6)
        # Small bar without restructuring the legacy signal display.
        plan_frame.pack(fill='x',before=self.plugin_combo.master,pady=(3,5))
        tk.Label(plan_frame,text='每日任务计划',bg='#f2f5f8',font=('Microsoft YaHei',10,'bold')).pack(side='left')
        ttk.Combobox(plan_frame,textvariable=self._v191_random_mode,
            values=['平衡随机（推荐）','随机顺序','固定顺序'],state='readonly',width=16).pack(side='left',padx=4)
        tk.Label(plan_frame,text='本受试者当日第',bg='#f2f5f8').pack(side='left')
        ttk.Spinbox(plan_frame,textvariable=self._v191_run_number,from_=1,to=9999,width=5).pack(side='left',padx=3)
        tk.Label(plan_frame,text='轮',bg='#f2f5f8').pack(side='left')
        ttk.Button(plan_frame,text='生成/读取计划',command=self.v191_prepare_plan).pack(side='left',padx=5)
        ttk.Button(plan_frame,text='选择下一任务',command=self.v191_select_next_task).pack(side='left',padx=5)
        label=tk.Label(root,textvariable=self._v191_plan_path_var,bg='white',fg='#24476b',
            wraplength=1030,justify='left',anchor='w',font=('Microsoft YaHei',9))
        label.pack(fill='x',before=self.plugin_combo.master)

    def v191_prepare_plan(self):
        if self.plugin_running or self.preflight_active:
            return messagebox.showwarning('有采集正在运行','先完成或中止当前采集。')
        sid=self.subject_id.get().strip().upper()
        if not re.fullmatch(r'P\d{3,5}',sid):
            return messagebox.showerror('编号不规范','先选择唯一受试者编号，例如P005；不要将不同真人共用同一编号。')
        try:
            n=int(self._v191_run_number.get())
            if not 1<=n<=9999:raise ValueError()
        except ValueError:return messagebox.showerror('轮次填写错误','轮次请输入1到9999的整数；不同受试者各自从第1轮开始。')
        day=datetime.now().date().isoformat()
        folder=Path(BASE_DIR)/('simulation_plans' if self.plugin_sim_var.get() else 'eeg_research_plans')
        file=folder/f'{day}_{sid}_Run{n:02d}_plan.json'
        if file.exists():
            plan=json.loads(file.read_text(encoding='utf-8'))
            if plan.get('subject_id')!=sid:raise ValueError('计划与受试者ID冲突')
        else:
            folder.mkdir(parents=True,exist_ok=True)
            block_file=folder/f'_cohort_random_seed_{day}_Run{n:02d}.json'
            if block_file.exists():
                block=json.loads(block_file.read_text(encoding='utf-8'))
            else:
                import secrets
                block={'day':day,'run_number':n,'cohort_seed':secrets.randbits(32),
                       'note':'Same day/run cohort random seed is shared across participants.'}
                block_file.write_text(json.dumps(block,ensure_ascii=False,indent=2),encoding='utf-8')
            plan=v191_allocate(sid,day,n,{'平衡随机（推荐）':'BALANCED_RANDOM','随机顺序':'RANDOM','固定顺序':'FIXED'}.get(self._v191_random_mode.get(),self._v191_random_mode.get()),seed=block['cohort_seed'])
            v191_save_plan(folder,plan)
        from eeg_rc7_support import upgrade_plan
        plan=upgrade_plan(plan)
        self._v191_plan=plan
        self._v191_plan_file=file
        self.v191_show_plan_text()
        return plan

    def _v191_recorded_tasks(self, plan):
        return {**plan.get('completed',{}), **plan.get('validation_recorded',{})}

    def v191_show_plan_text(self):
        plan=self._v191_plan
        if not plan:return
        cn={'focus_digit_count_v5':'数字计数','focus_redball_v4':'红球视觉注意',
            'music_attention_cpt_v3':'音乐CPT'}
        digit_cn={'PASSIVE_FIRST':'先被动→后主动','ACTIVE_FIRST':'先主动→后被动'}
        seq=' → '.join(cn.get(x,x) for x in plan['task_order'])
        done=self._v191_recorded_tasks(plan)
        self._v191_plan_path_var.set(
            f"{plan['subject_id']} | {plan['day']} Run{plan['run_number']:02d} | "
            f"预检先做；顺序：{seq} | 数字：{digit_cn.get(plan['digit_task_order'], plan['digit_task_order'])} | "
            f"红球镜像 | 音乐{plan['music_condition']} | 已记录 {len(done)}/3项（含验证，合格另审）"
        )

    def v191_select_next_task(self):
        plan=self._v191_plan or self.v191_prepare_plan()
        if not plan:return
        next_id=next((i for i in plan['task_order'] if i not in self._v191_recorded_tasks(plan)),None)
        if not next_id:
            return messagebox.showinfo('全部任务已登记','本轮三个注意任务已记录。环境预检需单独检查。')
        def matches(info):
            return str(info.get('id','')).startswith(next_id)
        for i,p in enumerate(self.plugin_files):
            if matches(p['info']):
                self.plugin_selected=p
                if hasattr(self,'plugin_combo') and self.plugin_combo.winfo_exists():
                    self.plugin_combo.current(i)
                    self.plugin_selected_changed()
                return
        return messagebox.showerror('插件缺失','未能定位计划任务对应的插件：'+next_id)

    def _v191_configure_for_plan(self):
        plan=self._v191_plan
        if not plan:return
        if str(plan['subject_id']).upper()!=self.subject_id.get().strip().upper():
            raise RuntimeError('当前受试者与已生成研究计划不一致。请新建/读取该受试者的计划。')
        p=self.plugin_selected
        if not p:return
        mod=p['module'];pid=str(p['info'].get('id',''))
        if pid.startswith('focus_digit_count'):
            if hasattr(mod,'set_task_order'):
                mod.set_task_order(plan['digit_task_order'],plan['digit_order_seed'])
        if pid.startswith('focus_redball'):
            if hasattr(mod,'set_task_order'):
                mod.set_task_order(plan['redball_seed'],plan['redball_scheme'])
        if pid.startswith('music_attention'):
            config=PLUGIN_DIR/'music_cpt_settings.json'
            if config.exists():
                d=json.loads(config.read_text(encoding='utf-8-sig'))
                d['participant_id']=''
                # A/B one-condition-per-run allocation with full provenance.
                from eeg_rc7_support import next_music_session
                d['session_number']=next_music_session(plan)
                d['condition_order_override']=plan.get('music_order','AB' if plan['music_condition']=='A' else 'BA')
                d['ask_session_on_real_run']=False
                d['show_assignment_dialog']=False
                config.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        # No plan? Existing plugin behavior remains; never silently invent labels.

    def start_plugin_protocol(self):
        if self.plugin_running:return
        pid=self.subject_id.get().strip().upper()
        if not re.fullmatch(r'P\d{3,5}',pid):
            return messagebox.showerror('受试者编号错误','请使用P001等唯一编号，不可空白或省略。')
        if self.selected_task != self.PHYSICAL_LAYOUT:
            return messagebox.showerror('实际接线布局未锁定',
               'V19.1研究配置只支持本次确认的广域16通道真实物理接线。\n'
               '请返回任务页选择广域脑电；不得用软件名称模拟不存在的Pz。')
        plug=self.plugin_selected
        if plug and self.PHYSICAL_LAYOUT not in plug['info'].get('supported_layouts',[plug['info'].get('layout')]):
            return messagebox.showerror('插件电极映射错误',
                f"插件 {plug['info'].get('id')} 声明布局不是广域脑电，禁止本轮采集。")
        if plug and self._v191_plan is None:
            return messagebox.showwarning('尚未生成研究计划',
                 '请在插件页先生成本次研究计划，之后按随机化顺序执行；环境预检必须另外完成。')
        if self._v191_plan and plug:
            family=str(plug['info'].get('id',''))
            expected=next((i for i in self._v191_plan['task_order']
                           if i not in self._v191_recorded_tasks(self._v191_plan)),None)
            if expected and any(family.startswith(x) for x in self._v191_plan['task_order']) and not family.startswith(expected):
                if not getattr(self,'_managed_confirmations',False) and not messagebox.askyesno('偏离随机任务顺序',
                    f'计划下一项：{expected}\n当前选择：{family}\n'
                    '继续会记录顺序偏离；不建议为提高某项结果随意更换顺序。是否继续？'):
                    return
        if not self.plugin_sim_var.get() and not self._v191_check_device_human_mode():return
        try:self._v191_configure_for_plan()
        except Exception as exc:return messagebox.showerror('任务配置失败',str(exc))
        planned_order=(self._v191_plan or {}).get('task_order') or []
        current_family=next((x for x in planned_order
                             if plug and str(plug['info'].get('id','')).startswith(x)),None)
        completed_keys=set(self._v191_recorded_tasks(self._v191_plan or {}))
        next_expected=next((x for x in planned_order if x not in completed_keys),None)
        deviation=(current_family is not None and next_expected is not None
                   and current_family!=next_expected)
        snapshot={
            'schema_version':'eeg_v191_frozen_run_snapshot',
            'task_family':current_family,
            'planned_next_task':next_expected,
            'actual_task_out_of_order':bool(deviation),
            'order_deviation_reason':'MANUAL_OPERATOR_OVERRIDE' if deviation else None,
            'subject_id':pid,
            'subject_name':self.subject_name.get(),
            'actual_physical_layout':self.PHYSICAL_LAYOUT,
            'actual_channel_names':list(TASKS[self.PHYSICAL_LAYOUT]['channels']),
            'plugin_id':plug['info']['id'] if plug else None,
            'plugin_version':plug['info'].get('version') if plug else None,
            'plugin_release_id':plug['info'].get('release_id') if plug else None,
            'plugin_released_at_beijing':plug['info'].get('released_at_beijing') if plug else None,
            'plugin_source_sha256':hashlib.sha256(Path(plug['path']).read_bytes()).hexdigest() if plug else None,
            'plan_file':str(self._v191_plan_file) if self._v191_plan_file else None,
            'plan':json.loads(json.dumps(self._v191_plan)) if self._v191_plan else None,
            'recording_mode':'SIMULATED' if self.plugin_sim_var.get() else 'REAL_EEG',
            'physical_onset_verified_by_photodiode':False,
            'human_safety_clearance_from_software':False,
            'captured_wall_iso':datetime.now().isoformat(timespec='milliseconds')}
        self._v191_active_snapshot=snapshot
        result=super().start_plugin_protocol()
        if self.plugin_running and self.plugin_session_dir:
            folder=Path(self.plugin_session_dir)
            (folder/'research_run_v191.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
            # Strictly session-local identity/layout; never use a live global
            # variable as source-of-truth while exporting later.
            metadata=folder/'metadata.json'
            if metadata.exists():
                m=json.loads(metadata.read_text(encoding='utf-8'))
                m['research_version']='V19.1'
                m['frozen_subject_id']=pid
                m['physical_electrode_layout']=self.PHYSICAL_LAYOUT
                m['physical_channels']=snapshot['actual_channel_names']
                m['randomization_plan']=snapshot['plan']
                metadata.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
        return result

    def plugin_tick(self):
        rv=super().plugin_tick()
        if not self.plugin_running:return rv
        if time.monotonic()-self._v191_live_rail_last < 1.0:return rv
        self._v191_live_rail_last=time.monotonic()
        try:
            snap=self.plugin_receiver.snapshot()
            data=snap.get('data',[])
            problematic=[]
            for ch,x in enumerate(data):
                if len(x)<FS*2:continue
                x=np.asarray(x[-FS*2:],dtype=np.float64)
                near=float(np.mean(np.abs(x)>=(2**23)*.95))
                if near >= .01:problematic.append(f'CH{ch}({TASKS[self.PHYSICAL_LAYOUT]["channels"][ch]}) {near*100:.0f}%')
            if problematic:
                hint='采集过载：'+', '.join(problematic[:6])
                self._v191_live_rail_warning=hint
                self.plugin_status_var.set('⚠ '+hint+'。本时段EEG不得用于频谱结论；应排查公共参考与电极。')
        except Exception:pass
        return rv

    def plugin_finish(self,aborted=False,reason=''):
        if not self.plugin_running:return
        folder=Path(self.plugin_session_dir) if self.plugin_session_dir else None
        freeze=self._v191_active_snapshot
        pluginid=freeze.get('plugin_id','') if freeze else ''
        rv=super().plugin_finish(aborted=aborted,reason=reason)
        if folder and folder.exists():
            try:
                raw=folder/'raw_eeg.bin'
                data=decode_raw_eeg_file(str(raw)) if raw.exists() else np.empty((0,16),dtype=np.int32)
                qc=v191_evaluate_session(data,self.plugin_events,FS,TASKS[self.PHYSICAL_LAYOUT]['channels'])
                v191_write_qc_files(folder,qc)
                features=v191_collect_features(data,qc,TASKS[self.PHYSICAL_LAYOUT]['channels'],FS)
                v191_write_features(folder,features)
                summary_file=folder/'host_summary.json' 
                if summary_file.exists():
                    summary=json.loads(summary_file.read_text(encoding='utf-8'))
                    summary['v191_qc']=dict(decision=qc['overall_engineering_decision'],
                        rejected_stages=qc['rejected_stages'],
                        limitation='ADC overload screening is not comprehensive EEG quality or clinical validation')
                    summary['behavior_data_status']=('MISSING_PARTICIPANT_COUNT' if pluginid.startswith('focus_digit_count')
                         and self._digit_direct_answer is None else
                         'PARTICIPANT_COUNT_SKIPPED' if pluginid.startswith('focus_digit_count')
                         and self._digit_direct_answer.get('reported_count') is None else
                         'RECORDED_OR_PLUGIN_SPECIFIC')
                    summary['suitability_for_neuromarker_training']='EXCLUDE' if qc['overall_engineering_decision'] in ('REJECT','NOT_EVALUABLE') else 'REQUIRES_MANUAL_ARTIFACT_REVIEW'
                    summary_file.write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
                # As part of every export, maintain explicit refusal to use
                # scientific results from saturated analyzed stages.
                (folder/'RESEARCH_VALIDITY_README.txt').write_text(
                    f"V19.1 rail QC: {qc['overall_engineering_decision']}\n"
                    f"Rejected analyzed stages: {qc['rejected_stages']}\n"
                    'A completed experiment is not necessarily scientifically usable.\n'
                    'Reject spectral conclusions for saturated analyzed stages.\n'
                    'Behavior records have separate validity from EEG quality.\n'
                    'This tool does not establish safety for electrode contact with humans.\n',encoding='utf-8')
                if freeze:
                    (folder/'research_run_v191.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2),encoding='utf-8')
                self._archive_session(folder)
                if self._v191_plan and pluginid:
                    family=next((i for i in self._v191_plan['task_order'] if pluginid.startswith(i)),None)
                    if family:
                        record={'session':folder.name,'status':'ABORTED' if aborted else 'COMPLETED',
                            'qc':qc['overall_engineering_decision'],
                            'recorded_at':datetime.now().isoformat(timespec='seconds')}
                        self._v191_plan.setdefault('attempts',{}).setdefault(family,[]).append(record)
                        if not aborted:
                            self._v191_plan.setdefault('completed',{}).setdefault(family,[]).append(record)
                        if self._v191_plan_file:
                            self._v191_plan_file.write_text(json.dumps(self._v191_plan,ensure_ascii=False,indent=2),encoding='utf-8')
                        self.v191_show_plan_text()
                fb=folder/'participant_feedback.json'
                fb_status='NOT_COLLECTED'
                if fb.exists():
                    try:
                        fb_status=json.loads(fb.read_text(encoding='utf-8')).get('feedback_status','UNKNOWN')
                    except Exception:fb_status='UNREADABLE'
                behavior=('MISSING_PARTICIPANT_COUNT' if pluginid.startswith('focus_digit_count')
                          and (self._digit_direct_answer is None or self._digit_direct_answer.get('reported_count') is None)
                          else fb_status)
                persisted_summary=json.loads((folder/'host_summary.json').read_text(encoding='utf-8')) if (folder/'host_summary.json').exists() else {}
                final_status=persisted_summary.get('status') or ('ABORTED' if aborted else 'UNKNOWN')
                self._v191_write_register(folder,pluginid,final_status,
                         qc['overall_engineering_decision'],behavior)
                if qc['overall_engineering_decision'] in ('REJECT','NOT_EVALUABLE'):
                    self.plugin_status_var.set(self.plugin_status_var.get()+
                           '\n⚠ V19.1离线质控：'+qc['overall_engineering_decision']+'；部分任务脑电不得用于研究推断。')
            except Exception:
                (folder/'v191_qc_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                self._archive_session(folder)
        self._v191_active_snapshot=None
        return rv


    # ======= V19.1 release identification on the experiment page =======
    @staticmethod
    def _v191_release_label(plugin):
        info=plugin.get('info',{})
        short=info.get('display_short') or info.get('name','插件')
        stamp=info.get('released_at_beijing','')
        version=info.get('version','?')
        if stamp:
            # Use month-day in the narrow selector; full year appears in details.
            return f'{short}｜更{stamp[5:]}｜v{version}'
        return f'{short}｜未标注更新时间（旧版）｜v{version}'

    def scan_plugin_files(self):
        plugins=super().scan_plugin_files()
        combo=getattr(self,'plugin_combo',None)
        if combo is not None and combo.winfo_exists():
            combo['values']=[self._v191_release_label(p) for p in plugins]
            chosen=getattr(self,'plugin_selected',None)
            if chosen in plugins: combo.current(plugins.index(chosen))
        return plugins

    def plugin_selected_changed(self,event=None):
        rv=super().plugin_selected_changed(event)
        plugin=getattr(self,'plugin_selected',None)
        label=getattr(self,'plugin_meta_label',None)
        if plugin is not None and label is not None and label.winfo_exists():
            info=plugin.get('info',{})
            src=Path(plugin['path'])
            digest=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
            time_text=info.get('released_at_beijing') or '旧版：没有可信的源码时间戳'
            release=info.get('release_id') or '未知'
            original=str(label.cget('text'))
            original=original.split('\n【版本核验】')[0]
            label.config(text=original +
                f'\n【版本核验】更新时间(北京时间)：{time_text} | 版本：{info.get("version","?")} | '
                f'发布编号：{release} | 源码SHA256前12位：{digest}',
                wraplength=1200)
        return rv


if __name__=='__main__':
    from EEG_PLATFORM_V20_CAPTURE import main
    main()
