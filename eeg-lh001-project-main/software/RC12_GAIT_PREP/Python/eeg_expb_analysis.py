"""实验B · 离线重算 θ/α（正式口径）：对会话文件夹的 raw_eg23.bin 按设备时标重算，不改任何原始文件。

用法：  python eeg_expb_analysis.py <会话文件夹>
输出：  <会话文件夹>/offline_analysis_<时间>/ 下的
        theta_alpha_epochs.csv   每个 2 s 历元的 θ/α 与质量指标
        rounds_offline.csv       每轮离线 z（主窗口/敏感性窗口）与在线 z 的对照
        offline_report.json      脚本 SHA256、配置、汇总
特征函数与在线版完全相同（eeg_expb_features），因此离线与在线的差异只来自
输入帧（在线用内存缓存，离线用已落盘原始帧）。冻结清单要求把本脚本的 SHA256 写入冻结配置。
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
import zlib

import numpy as np

import eeg_expb_export as export
from eeg_expb_features import FrameStore, compute_epochs, round_eeg

SCRIPT = Path(__file__).resolve()


DTYPE = np.dtype({"names": ["magic", "seq", "start", "end", "flags", "offset", "code", "crc"],
                  "formats": ["S4", "<u4", "<u8", "<u8", "<u4", ("<u4", 8), ("<i4", 16), "<u4"],
                  "offsets": [0, 4, 8, 16, 24, 32, 64, 128], "itemsize": 132})


def read_raw(path: Path) -> np.ndarray:
    """读 raw_eg23.bin 并校验帧头/CRC/字段范围；与 eeg_timing_analysis.read_raw 同一格式。

    故意不导入设备控制模块：离线分析电脑不需要装平台的全部依赖。
    """
    raw = Path(path).read_bytes()
    if not raw or len(raw) % 132:
        raise ValueError("原始帧为空或有不完整尾帧")
    r = np.frombuffer(raw, dtype=DTYPE)
    if not np.all(r["magic"] == b"EG23"):
        raise ValueError("原始帧头损坏")
    if any(zlib.crc32(raw[i:i + 128]) & 0xFFFFFFFF != int(r["crc"][i // 132]) for i in range(0, len(raw), 132)):
        raise ValueError("原始文件 CRC 校验失败")
    if np.any(r["end"] < r["start"]) or np.any((r["code"] < -(1 << 23)) | (r["code"] >= (1 << 23))):
        raise ValueError("原始帧字段越界")
    return r


def load_store(raw_path: Path) -> FrameStore:
    """读 raw_eg23.bin（含 CRC 校验）到帧缓存；文件损坏直接报错。"""
    rows = read_raw(raw_path)
    store = FrameStore()
    for r in rows:
        store.append(int(r["start"]), [int(x) for x in r["offset"]], [int(x) for x in r["code"]])
    return store


def analyze_folder(folder: Path | str) -> dict[str, Any]:
    folder = Path(folder)
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    if session.get("simulated_data"):
        raise ValueError("这是画面演练（模拟数据），没有原始脑电可重算。")
    cfg, dur = session["freeze"]["eeg"], session["durations_sec"]
    store = load_store(folder / "capture" / "raw_eg23.bin")
    out = folder / ("offline_analysis_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    epoch_rows, round_rows = [], []
    for r in session["rounds"]:
        ts = r["timestamps"]
        flags = {"invalid": r.get("invalid"), "makeup_of": r.get("makeup_of"), "superseded_by": r.get("superseded_by")}
        if not all(k in ts for k in ("baseline_start", "baseline_end", "stimulus_start", "stimulus_end")):
            round_rows.append({"round_id": r["round_id"], "note": "本轮时标不完整，未重算", **flags})
            continue
        base = compute_epochs(store, ts["baseline_start"]["device_us"], ts["baseline_end"]["device_us"], cfg)
        stim = compute_epochs(store, ts["stimulus_start"]["device_us"], ts["stimulus_end"]["device_us"], cfg)
        res = round_eeg(base, stim, float(dur["pre_baseline"]), dur["sensitivity_windows"], dur["primary_window"], cfg)
        for stage, eps in (("baseline", base), ("stimulus", stim)):
            epoch_rows.extend({"round_id": r["round_id"], "stage": stage, **e} for e in eps)
        online = (r.get("eeg") or {}).get("z")
        row = {"round_id": r["round_id"], "z_offline_primary": res["z"], "z_online_primary": online,
               "z_diff": None if res["z"] is None or online is None else res["z"] - online,
               "baseline_valid_ratio": res["baseline"]["valid_ratio"], **flags}
        for w in res["windows"]:
            row[f"z_offline_{w['window'][0]:g}_{w['window'][1]:g}"] = w["z"]
        round_rows.append(row)
    fields = sorted({k for r in round_rows for k in r}, key=lambda k: (k != "round_id", k))
    export.write_csv(out / "theta_alpha_epochs.csv", export.EPOCH_FIELDS, epoch_rows)
    export.write_csv(out / "rounds_offline.csv", fields, round_rows)
    report = {"script": SCRIPT.name, "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
              "eeg_config": cfg, "rounds": len(round_rows), "raw_modified": False,
              "note": "离线重算只读原始帧；在线值仅为近似，主分析以本输出为准。"}
    export.write_json(out / "offline_report.json", report)
    return {"output_dir": str(out), **report}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    print(json.dumps(analyze_folder(argv[1]), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
