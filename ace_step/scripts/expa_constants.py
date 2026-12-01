"""Experiment A starting constants. Formal tolerances are written only after pre-test freeze."""

from __future__ import annotations

PROJECT_ROOT = r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
ACE_STEP_OUT = PROJECT_ROOT + r"\ace_step"
CODE_ROOT = r"E:\python_project\ACE-Step-1.5"
CHECKPOINTS_DIR = r"E:\models\ace-step\checkpoints"
VARIANT = "acestep-v15-xl-turbo"
LM_MODEL = "acestep-5Hz-lm-1.7B"
CONDA_PYTHON = r"E:\conda_envs\ace_step\python.exe"
MEASURE_PYTHON = r"E:\conda_envs\expa_measure_venv\Scripts\python.exe"
GPU_NAME = "NVIDIA GeForce RTX 4080 (16GB)"
MACHINE = "coisini"
BACKEND = "ace_step"

SCRIPT_VERSION = "expa_ace_pipeline_v1.0"

# Call freeze (clause 15). guidance_scale is the value we pass; turbo rewrites to 1.0.
CALL = {
    "task_type": "text2music",
    "batch_size": 1,
    "duration": 60,
    "timesignature": "4",
    "keyscale": "A minor",
    "lyrics": "[Instrumental]",
    "instrumental": True,
    "thinking": False,
    "use_cot_metas": False,
    "use_cot_caption": False,
    "use_cot_language": False,
    "use_cot_lyrics": False,
    "use_random_seed": False,
    "audio_format": "wav",
    "inference_steps": 8,
    "guidance_scale_requested": 1.0,
    "guidance_scale_effective_expected": 1.0,
    "shift": 1.0,
    "enable_normalization": False,
    "fade_in_duration": 0.0,
    "fade_out_duration": 0.0,
    "offload_to_cpu": True,
    "dcw_enabled": None,  # let turbo config resolve (True for turbo)
}

CAPTION_TEMPLATE = (
    "This is a calm instrumental piece for quiet recovery. "
    "No vocals. Instrumentation: {instrumentation}. "
    "Motive: {motive}. The texture is simple and uncluttered."
)

# Formal A left these as pre-test freeze items; wording is fixed here before generation.
INSTRUMENTATION = "soft piano and warm pads"
INSTRUMENT_SHORTLIST = [
    "piano",
    "soft piano",
    "acoustic piano",
    "warm pad",
    "pads",
    "synth pad",
]
MOTIVE_FAMILY = "calm_piano_motives_v1"
MOTIVE_LIBRARY = [
    "gentle ascending arpeggio",
    "a short stepwise descending figure",
    "a repeated narrow-range ostinato",
    "a circling neighbor-note motif",
    "a sparse held tone with simple stepwise neighbors",
    "a compact pentatonic fragment",
]

# Clause starting points; official T/D boxes and LUFS are filled after pre-test.
P90_WIN_SEC = 0.400
P90_HOP_SEC = 0.200  # 50% overlap
P90_P10_GAIN_CHANGE_LIMIT_DB = 0.2
NEAR_ENVELOPE_LIMIT_DB = 2.0
ATTEMPT_LIMIT_PER_CELL = 18
DURATION_TOL_SEC = 0.5
TARGET_SR = 48000
RESAMPLE_ALGO = "none_if_sr_matches_else_soxr_hq_or_scipy_polyphase"
MONO_REDUCE = "mean_of_channels"

# Envelope shape family (time-only, not signal-dependent). Depths adjusted in pre-test.
ENVELOPE_PERIOD_SEC = 12.0  # 3 bars at 60 BPM, 4 bars at 80 BPM, 4/4
ENVELOPE_PHASE_RAD = 0.0
D1_DEPTH_DB_START = 1.5   # sine peak; peak-to-peak = 3 dB
D2_DEPTH_DB_START = 8.0   # sine peak; peak-to-peak = 16 dB

# Measurement helpers (frozen after pre-test if changed)
SILENCE_FLOOR_DBFS = -70.0
ACTIVE_RMS_DBFS_START = -60.0
PYIN_FMIN_HZ = 65.406  # C2
PYIN_FMAX_HZ = 2093.0  # C7
HALF_DOUBLE_REL_TOL = 0.08  # screening only; official T box comes from pre-test

FAIL_REASONS = [
    "duration_out_of_range",
    "bpm_out_of_band",
    "half_or_double_time",
    "d_out_of_band",
    "lufs_out_of_band",
    "vocal_or_speech",
    "instrumentation_out_of_list",
    "splice_or_loop",
    "generation_error",
]

COST_NOTE = (
    "本次在 coisini 本机跑，单价是否按 AutoDL 同配置尚未冻结，"
    "先记 gen_wall_time_sec / GPU 型号，不猜人民币"
)

