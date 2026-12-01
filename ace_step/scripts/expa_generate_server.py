"""Persistent ACE-Step 1.5 worker with frozen Experiment A call flags.

Runs in the ace_step conda env. Does not load the 5Hz LM. All CoT / thinking
flags are false. Native duration=60, no splice, no built-in loudness norm.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Environment must be set before importing acestep.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("ACESTEP_CHECKPOINTS_DIR", r"E:\models\ace-step\checkpoints")
os.environ.setdefault("ACESTEP_CONFIG_PATH", "acestep-v15-xl-turbo")
os.environ.setdefault("ACESTEP_LM_MODEL_PATH", "acestep-5Hz-lm-1.7B")
os.environ.setdefault("ACESTEP_INIT_LLM", "false")
os.environ.setdefault("ACESTEP_LM_BACKEND", "pt")
os.environ.setdefault("ACESTEP_DOWNLOAD_SOURCE", "modelscope")
os.environ.setdefault("ACESTEP_DEVICE", "cuda")
os.environ.setdefault("ACESTEP_OFFLOAD_TO_CPU", "true")
os.environ.setdefault("ACESTEP_USE_FLASH_ATTENTION", "false")
os.environ.setdefault("ACESTEP_NO_INIT", "false")

CODE_ROOT = os.environ.get("ACESTEP_CODE_ROOT", r"E:\python_project\ACE-Step-1.5")
if CODE_ROOT not in sys.path:
    sys.path.insert(0, CODE_ROOT)

from loguru import logger  # noqa: E402

from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402

HOST = "127.0.0.1"
PORT = 8002
STATE = {"dit": None, "ready": False, "error": None, "loaded_model": None}


def load_model() -> None:
    logger.info("Initializing AceStepHandler acestep-v15-xl-turbo (no LLM)...")
    dit = AceStepHandler()
    status_msg, success = dit.initialize_service(
        project_root=CODE_ROOT,
        config_path="acestep-v15-xl-turbo",
        device="cuda",
        offload_to_cpu=True,
    )
    if not success:
        raise RuntimeError(f"DiT init failed: {status_msg}")
    STATE["dit"] = dit
    STATE["ready"] = True
    STATE["loaded_model"] = "acestep-v15-xl-turbo"
    STATE["init_status"] = status_msg
    logger.info(f"Model ready: {status_msg}")


def build_caption(instrumentation: str, motive: str) -> str:
    return (
        "This is a calm instrumental piece for quiet recovery. "
        "No vocals. Instrumentation: "
        + instrumentation
        + ". Motive: "
        + motive
        + ". The texture is simple and uncluttered."
    )


def generate_one(req: dict) -> dict:
    if not STATE["ready"]:
        raise RuntimeError("model not ready")
    seed = int(req["seed"])
    bpm = int(req["bpm"])
    duration = float(req.get("duration", 60))
    instrumentation = req.get("instrumentation", "soft piano and warm pads")
    motive = req["motive"]
    caption = req.get("caption") or build_caption(instrumentation, motive)
    if len(caption) > 512:
        raise ValueError(f"caption length {len(caption)} > 512")
    out_dir = Path(req["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    params = GenerationParams(
        task_type="text2music",
        caption=caption,
        lyrics="[Instrumental]",
        instrumental=True,
        bpm=bpm,
        keyscale=req.get("keyscale", "A minor"),
        timesignature=str(req.get("timesignature", "4")),
        duration=duration,
        vocal_language="en",
        inference_steps=int(req.get("inference_steps", 8)),
        guidance_scale=float(req.get("guidance_scale", 1.0)),
        shift=float(req.get("shift", 1.0)),
        seed=seed,
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_language=False,
        use_cot_lyrics=False,
        enable_normalization=False,
        fade_in_duration=0.0,
        fade_out_duration=0.0,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=False,
        seeds=[seed],
        audio_format="wav",
    )

    t0 = time.perf_counter()
    result = generate_music(
        STATE["dit"],
        None,  # no LLM
        params=params,
        config=config,
        save_dir=str(out_dir),
    )
    wall = time.perf_counter() - t0

    raw_params = params.to_dict()
    # Record flags actually sitting on the params object after the call.
    flags = {
        "thinking": params.thinking,
        "use_cot_metas": params.use_cot_metas,
        "use_cot_caption": params.use_cot_caption,
        "use_cot_language": params.use_cot_language,
        "use_cot_lyrics": params.use_cot_lyrics,
        "enable_normalization": params.enable_normalization,
        "inference_steps": params.inference_steps,
        "guidance_scale": params.guidance_scale,
        "shift": params.shift,
        "bpm": params.bpm,
        "keyscale": params.keyscale,
        "timesignature": params.timesignature,
        "duration": params.duration,
        "caption": params.caption,
        "cot_bpm": params.cot_bpm,
        "cot_keyscale": params.cot_keyscale,
        "cot_timesignature": params.cot_timesignature,
        "cot_duration": params.cot_duration,
        "cot_caption": params.cot_caption,
    }
    caption_unrewritten = params.caption == caption
    metas_unrewritten = (
        int(params.bpm) == bpm
        and str(params.keyscale) == str(req.get("keyscale", "A minor"))
        and str(params.timesignature) == str(req.get("timesignature", "4"))
        and float(params.duration) == float(duration)
        and caption_unrewritten
    )

    audios = result.audios if result is not None else []
    audio_path = None
    if audios:
        first = audios[0]
        if isinstance(first, dict):
            audio_path = first.get("path") or first.get("file")
        else:
            audio_path = str(first)

    return {
        "success": bool(getattr(result, "success", False) and audio_path),
        "error": getattr(result, "error", None) if result is not None else "no_result",
        "status_message": getattr(result, "status_message", ""),
        "wav_path": audio_path,
        "gen_wall_time_sec": wall,
        "seed": seed,
        "bpm_requested": bpm,
        "caption": caption,
        "flags": flags,
        "params_dump": {k: raw_params[k] for k in raw_params if k not in {"audio_codes"}},
        "caption_unrewritten": caption_unrewritten,
        "metas_unrewritten": metas_unrewritten,
        "loaded_model": STATE.get("loaded_model"),
        "gpu": "NVIDIA GeForce RTX 4080 (16GB)",
        "machine": "coisini",
        "cost_note": "本次在 coisini 本机跑，单价是否按 AutoDL 同配置尚未冻结，先记 gen_wall_time_sec / GPU 型号，不猜人民币",
    }


class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            self._json(200, {"ready": STATE["ready"], "loaded_model": STATE["loaded_model"], "error": STATE["error"]})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._json(400, {"success": False, "error": f"bad json: {exc}"})
            return
        if self.path.startswith("/generate"):
            try:
                out = generate_one(req)
                self._json(200 if out.get("success") else 500, out)
            except Exception as exc:
                self._json(500, {"success": False, "error": str(exc), "traceback": traceback.format_exc()})
            return
        self._json(404, {"error": "not found"})

    def log_message(self, fmt: str, *args) -> None:
        logger.info("http " + fmt, *args)


def main() -> None:
    try:
        load_model()
    except Exception as exc:
        STATE["error"] = str(exc)
        logger.exception("model load failed")
        raise
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    logger.info(f"Generate server on http://{HOST}:{PORT}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
