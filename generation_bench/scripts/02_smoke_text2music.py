"""Experiment A smoke: ACE-Step text2music with frozen call params (60s instrumental)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import soundfile as sf

API_BASE = "http://127.0.0.1:8001"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "smoke"
TIMEOUT_SEC = 1200
POLL_SEC = 3.0


def build_request(model: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "task_type": "text2music",
        "batch_size": 1,
        "duration": 60,
        "bpm": 60,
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
        "seed": 42,
        "audio_format": "wav",
        "caption": (
            "This is a calm instrumental piece for quiet recovery. "
            "No vocals. Instrumentation: soft piano and warm pads. "
            "Motive: gentle ascending arpeggio. "
            "The texture is simple and uncluttered."
        ),
    }
    if model:
        body["model"] = model
    return body


def _post_json(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = Request(
        urljoin(API_BASE + "/", path.lstrip("/")),
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(path: str) -> dict[str, Any]:
    req = Request(urljoin(API_BASE + "/", path.lstrip("/")), method="GET")
    with urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download(url: str, dest: Path) -> None:
    if url.startswith("/"):
        url = urljoin(API_BASE + "/", url.lstrip("/"))
    req = Request(url, method="GET")
    with urlopen(req, timeout=300) as resp, dest.open("wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_result_payload(item: dict[str, Any]) -> dict[str, Any]:
    raw = item.get("result")
    if isinstance(raw, str):
        parsed = json.loads(raw)
    else:
        parsed = raw
    if isinstance(parsed, list) and parsed:
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    raise RuntimeError(f"Unexpected result payload: {raw!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A ACE-Step frozen-param smoke")
    parser.add_argument(
        "--model",
        default="acestep-v15-xl-turbo",
        help="DiT model name (empty string = server default)",
    )
    parser.add_argument("--tag", default="xl_turbo", help="Output filename tag")
    args = parser.parse_args()
    model = args.model.strip() or None
    request_body = build_request(model)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    health = _get_json("/health")
    models = _get_json("/v1/models")
    print("health:", health)
    print("models:", models)
    print("request model:", model)

    t0 = time.perf_counter()
    created = _post_json("/release_task", request_body)
    if created.get("code") != 200:
        raise RuntimeError(f"release_task failed: {created}")
    task_id = created["data"]["task_id"]
    print("task_id:", task_id)

    result_item: dict[str, Any] | None = None
    deadline = time.time() + TIMEOUT_SEC
    while time.time() < deadline:
        queried = _post_json("/query_result", {"task_id_list": [task_id]})
        rows = queried.get("data") or []
        if not rows:
            time.sleep(POLL_SEC)
            continue
        row = rows[0]
        status = row.get("status")
        if status == 1:
            result_item = row
            break
        if status == 2:
            raise RuntimeError(f"generation failed: {row}")
        time.sleep(POLL_SEC)
    else:
        raise TimeoutError(f"task {task_id} not finished within {TIMEOUT_SEC}s")

    payload = _parse_result_payload(result_item)
    file_field = payload.get("file")
    if not file_field:
        raise RuntimeError(f"no file in result: {payload}")

    wav_path = OUT_DIR / f"smoke_{args.tag}_T1_seed42_{task_id}.wav"
    _download(str(file_field), wav_path)
    gen_wall_time_sec = time.perf_counter() - t0

    info = sf.info(str(wav_path))
    duration = float(info.duration)
    sample_rate = int(info.samplerate)
    sha = _sha256(wav_path)
    duration_ok = abs(duration - 60.0) <= 0.5

    log = {
        "request": request_body,
        "task_id": task_id,
        "api_health": health,
        "api_models": models,
        "result_metas": payload.get("metas"),
        "dit_model": payload.get("dit_model"),
        "lm_model": payload.get("lm_model"),
        "seed_value": payload.get("seed_value"),
        "generation_info": payload.get("generation_info"),
        "wav_path": str(wav_path),
        "wav_sha256": sha,
        "duration_sec": duration,
        "sample_rate_hz": sample_rate,
        "duration_ok_60pm0_5": duration_ok,
        "gen_wall_time_sec": gen_wall_time_sec,
        "prompt_used": payload.get("prompt"),
        "lyrics_used": payload.get("lyrics"),
    }
    log_path = OUT_DIR / f"smoke_log_{args.tag}_{task_id}.json"
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(log, ensure_ascii=False, indent=2))
    if not duration_ok:
        raise SystemExit(
            f"DURATION FAIL: {duration:.3f}s not in 60.0±0.5; see {log_path}"
        )
    print(f"SMOKE_OK duration={duration:.3f}s sr={sample_rate} log={log_path}")


if __name__ == "__main__":
    main()
