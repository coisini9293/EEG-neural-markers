"""
打包实验二（54 条件）所需的 Suno 生成音乐：108 首（54 条件 × 2 轨）。

数据来源：
- 音频：data/stage2/<条件码>/a/*.mp3（b/、c/ 目前为空，旧版 _legacy / _pre_makeup 目录不打包）
- 逐曲清单：zzz/results/results_pack_20261122_L9_and_acoustic/02_Suno声学审计_108轨/all_108_tracks_acoustic_features.csv
  （条件码、轨号、文件名、md5、T/R/B/D 档位、目标 BPM、时长等）

输出：
- data/archives/实验二_Suno音乐_108首_20261129.zip
  ├─ README.txt       中文说明（打包范围、文件口径、未完成事项）
  ├─ manifest.csv     逐曲清单（条件码 ↔ 文件 ↔ md5 一一对应）
  └─ 音乐/<条件码>/<文件名>.mp3

注意：
- 本脚本只打包原始文件，不做响度归一化（方案要求播放前归一到 -22.5 dBFS，需另行处理，
  处理后 md5 会变化，届时应另生成清单）。
- 旧版实验二分析表中 T1R1B2D2、T2R2B1D1、T2R3B3D2 被标记为「未纳入」，
  这是 EEG 侧的口径，音乐文件本身完好，实验二仍需要这 3 个条件的音乐，因此照常打包。

用法（仅用标准库，无需额外依赖）：
    python3 code/analysis/pack_exp2_suno_music.py
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = ROOT / "data" / "stage2"
SOURCE_CSV = (
    ROOT
    / "zzz"
    / "results"
    / "results_pack_20261122_L9_and_acoustic"
    / "02_Suno声学审计_108轨"
    / "all_108_tracks_acoustic_features.csv"
)
OUT_ZIP = ROOT / "data" / "archives" / "实验二_Suno音乐_108首_20261129.zip"
PACK_ROOT = "实验二_Suno音乐_108首"
EXPECTED_TRACKS = 108
EXPECTED_CONDITIONS = 54

MANIFEST_FIELDS = [
    "cond",
    "track_slot",
    "filename",
    "zip_path",
    "md5",
    "duration_sec",
    "target_bpm",
    "T_level",
    "R_level",
    "B_level",
    "D_level",
    "in_ab_pack",
    "in_L9_library",
    "old_exp2_analysis_included",
]

README_TEXT = """实验二 Suno 生成音乐（54 条件 × 2 轨 = 108 首）
==========================================

打包日期：2026-11-29

一、目录
  manifest.csv   逐曲清单。每一行对应一首 mp3，列出条件码、轨号、文件名、zip 内路径和 md5。
  音乐/<条件码>/  每个条件目录下两首（_1 与 _2，同一次 Prompt 生成的两条音轨）。

二、条件码含义（以 T1R1B2D2 为例）
  T 速度：T1 = 60 BPM，T2 = 80 BPM
  R 节奏规律性：1 = 20，2 = 50，3 = 80
  B 音色明亮度：1 = 20，2 = 50，3 = 80
  D 动态变化幅度：1 = 20，2 = 50，3 = 80

三、必须知道的事项
  1. 本包只含原始 Suno 文件，未做响度归一化。方案要求播放前统一归一到 -22.5 dBFS，
     归一化后文件会变化，需重新生成清单，不能直接用本包的 md5 去比对。
  2. 方案尚未规定每个条件用 _1 还是 _2，两首都放入包中，由随机种子（方案待定第 5 项）决定。
  3. 旧版实验二分析表（manifest 中 old_exp2_analysis_included 列）把 T1R1B2D2、T2R2B1D1、
     T2R3B3D2 标为「未纳入」，原因是这 3 个条件的 EEG 曾补采。音乐文件本身完好，实验二仍需要。
  4. 声学数据（manifest 中 duration_sec、target_bpm 等）来自审计表，测量时是归一化前的文件。
"""


def setup_logger() -> logging.Logger:
    """配置日志，输出到控制台，便于定位打包过程中的错误。"""
    logger = logging.getLogger("pack_exp2_suno_music")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    return logger


def md5_of(path: Path) -> str:
    """计算文件 md5，用于确认打包前后文件一致。"""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_rows(logger: logging.Logger) -> list[dict[str, str]]:
    """读取审计清单，并检查条数与文件是否齐全。"""
    if not SOURCE_CSV.exists():
        raise FileNotFoundError(f"找不到审计清单: {SOURCE_CSV}")
    with SOURCE_CSV.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    logger.info("读取审计清单 %d 行", len(rows))
    if len(rows) != EXPECTED_TRACKS:
        raise ValueError(f"清单行数应为 {EXPECTED_TRACKS}，实际 {len(rows)}")
    if len({r["cond"] for r in rows}) != EXPECTED_CONDITIONS:
        raise ValueError("条件数不是 54")
    return rows


def verify_row(row: dict[str, str], logger: logging.Logger) -> Path:
    """逐首核对：文件存在、位于 stage2/<条件>/a/ 下、md5 与清单一致。"""
    src = ROOT / row["rel_path"]
    expected_dir = STAGE2_DIR / row["cond"] / "a"
    if src.parent != expected_dir:
        raise ValueError(f"路径不在 {expected_dir} 下: {src}")
    if not src.is_file():
        raise FileNotFoundError(f"文件缺失: {src}")
    actual_md5 = md5_of(src)
    if actual_md5 != row["md5"]:
        raise ValueError(f"md5 不一致: {src} 清单={row['md5']} 实际={actual_md5}")
    return src


def build_manifest(rows: list[dict[str, str]], sources: list[Path]) -> list[dict[str, str]]:
    """生成打包后的逐曲清单，zip_path 与实际写入 zip 的路径一致。"""
    manifest: list[dict[str, str]] = []
    for row, src in zip(rows, sources):
        zip_path = f"音乐/{row['cond']}/{src.name}"
        manifest.append(
            {
                "cond": row["cond"],
                "track_slot": row["track_slot"],
                "filename": src.name,
                "zip_path": zip_path,
                "md5": row["md5"],
                "duration_sec": row["duration_sec"],
                "target_bpm": row["target_bpm"],
                "T_level": row["T_level"],
                "R_level": row["R_level"],
                "B_level": row["B_level"],
                "D_level": row["D_level"],
                "in_ab_pack": row["in_ab_pack"],
                "in_L9_library": row["in_L9_library"],
                "old_exp2_analysis_included": row["is_valid_exp2"],
            }
        )
    manifest.sort(key=lambda r: (r["cond"], r["track_slot"]))
    return manifest


def write_zip(manifest: list[dict[str, str]], logger: logging.Logger) -> None:
    """把 mp3、清单和说明写入 zip，写完后用 testzip 校验。"""
    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()
        logger.info("已删除旧压缩包，重新生成")

    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in manifest:
            src = STAGE2_DIR / item["cond"] / "a" / item["filename"]
            zf.write(src, arcname=f"{PACK_ROOT}/{item['zip_path']}")

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
        zf.writestr(
            f"{PACK_ROOT}/manifest.csv",
            buf.getvalue().encode("utf-8-sig"),
        )
        zf.writestr(f"{PACK_ROOT}/README.txt", README_TEXT.encode("utf-8"))

    with zipfile.ZipFile(OUT_ZIP) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"压缩包校验失败，损坏条目: {bad}")
        mp3_count = sum(1 for n in zf.namelist() if n.endswith(".mp3"))
    if mp3_count != EXPECTED_TRACKS:
        raise RuntimeError(f"压缩包内 mp3 数量应为 {EXPECTED_TRACKS}，实际 {mp3_count}")
    logger.info("压缩包已生成: %s（%d 首 mp3）", OUT_ZIP, mp3_count)


def main() -> int:
    """入口：读取清单 → 逐首核对 → 生成清单 → 写入 zip。"""
    logger = setup_logger()
    try:
        rows = load_source_rows(logger)
        sources = [verify_row(r, logger) for r in rows]
        logger.info("逐首核对通过：文件存在且 md5 与清单一致")
        manifest = build_manifest(rows, sources)
        write_zip(manifest, logger)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("打包失败: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
