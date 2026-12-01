"""Generate Experiment A ACE-Step stage report (python-docx)."""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "实验报告"
ATTACH = OUT_DIR / "附件"
OUT_PATH = OUT_DIR / "实验A_ACE-Step台架阶段性报告_20261201.docx"
LOGS = ROOT / "zzz" / "ace_step" / "logs"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


CELL = _load(ATTACH / "cell_stats.json")
PASS = _load(ATTACH / "official_tech_pass.json")
SUMMARY = _load(ATTACH / "formal_summary.json")
FREEZE = _load(LOGS / "freeze.json") if (LOGS / "freeze.json").exists() else {}
DRIFT = _load(ATTACH / "drift_summary.json")
METRICS = _load(ATTACH / "report_metrics.json")
COST = _load(ATTACH / "cost_summary.json")
COST_SUMMARY = COST.get("summary", {})
AUTODL_HOURLY = float(COST_SUMMARY.get("autodl_hourly_cny") or CELL.get("T1D1", {}).get("autodl_hourly_cny") or 2.88)


def set_doc_font(doc: Document) -> None:
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for i in range(1, 4):
        h = doc.styles[f"Heading {i}"]
        h.font.name = "Times New Roman"
        h.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        h.font.color.rgb = None


def add_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(18)
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_center(doc: Document, text: str, size: int = 12) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(size)


def p(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], col_cm: list[float] | None = None) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            table.rows[r_i + 1].cells[c_i].text = str(val)
    if col_cm:
        for row in table.rows:
            for i, w in enumerate(col_cm):
                row.cells[i].width = Cm(w)


def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pct(x):
    if x is None:
        return "—"
    return f"{100 * x:.1f}%"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    set_doc_font(doc)
    sec = doc.sections[0]
    sec.top_margin = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)

    add_title(doc, "实验A生成控制台架阶段性报告")
    add_center(doc, "（ACE-Step 1.5 臂 · 正式技术验收阶段）")
    add_center(doc, "依据：docs/实验A_Suno与ACE-Step生成控制台架技术规定.docx（V2.1）")
    add_center(doc, "报告日期：2026-12-01　　机器：coisini　　GPU：NVIDIA GeForce RTX 4080（16GB）")
    add_center(doc, "变体：acestep-v15-xl-turbo　　脚本：expa_ace_pipeline_v1.0")
    p(doc, "")

    doc.add_heading("一、阶段性范围与结论边界", level=1)
    p(
        doc,
        "本报告对应实验A技术规定第十七节交付物，覆盖 ACE-Step 1.5 本地部署、预试冻结、正式台架技术合格与配对汇总。"
        "Suno 臂尚未开跑，因此本报告是「单后端阶段性交付」，不得当作双后端对比的最终台架结论"
        "（规定第二节：不得只报告单一后端作为台架结论）。"
    )
    bullet(doc, "已完成：ACE-Step 部署与冒烟；预试冻结；正式技术合格曲包；同源/近包络配对补齐；AutoDL 2.88元/小时成本核算；听感勾选表。")
    bullet(doc, "未完成：Suno 对照臂；人工听感终检（人声/配器勾选仍待填写）。")
    bullet(doc, "当前技术结论：ACE-Step 四格均达到「每格≥6个综合合格播放文件」，配对最低线已满足并补齐；人听终检前不得升级为最终入库结论。")

    doc.add_heading("二、交付物对照（第十七节）", level=1)
    add_table(
        doc,
        ["交付物", "本阶段状态", "位置/说明"],
        [
            ["冻结配置一份", "已完成", "zzz/ace_step/logs/freeze.json；本文第三节摘要"],
            ["每格6个综合合格播放文件及失败/母版", "已完成（ACE-Step）", "accept/、reject/、raw/、pre_d/；zip包 ace_step_tech_pass_music_*.zip"],
            ["配对集（同源D对、近包络速度对）", "已达标并补齐", "同源D：T1=6、T2=6；近包络：D1=7、D2=5（均≥3对/档；已含补跑 master 3020）"],
            ["分后端六项表+并列对照", "ACE-Step已填；并列对照缺Suno", "本文第四节；金额列留空"],
            ["漂移表", "已完成（合格集）", "本文第五节"],
        ],
    )

    doc.add_heading("三、冻结配置摘要（正式前勾选）", level=1)
    doc.add_heading("3.1 调用与模型", level=2)
    bullet(doc, f"后端/变体：ace_step / {FREEZE['variant']}")
    bullet(doc, f"代码根：{FREEZE['code_root']}；权重目录：{FREEZE['checkpoints_dir']}")
    bullet(doc, "task_type=text2music，batch_size=1，duration=60，bpm∈{60,80}，timesignature=4，keyscale=A minor")
    bullet(doc, "thinking 与全部 use_cot_*=false；instrumental=true；lyrics=[Instrumental]；audio_format=wav")
    bullet(doc, "inference_steps=8；guidance_scale 请求/期望生效=1.0；shift=1.0；use_random_seed=false")
    bullet(doc, "配器：soft piano and warm pads；动机族 calm_piano_motives_v1（6条冻结句）")
    bullet(doc, f"测量脚本版本 {FREEZE['script_version']}；SHA256={FREEZE['script_sha256']}")

    doc.add_heading("3.2 预试与容差（冻结时刻 2026-12-01 09:06 +0800）", level=2)
    bullet(doc, "预试每速度请求5个可用母版；T1实测BPM中位59.84（59.84–60.48）；T2中位80.36（恒定）")
    bullet(doc, "正式T盒（含组内2 BPM边距且不重叠）：T1=[57.84, 62.48]，T2=[78.36, 82.36]，间隔≈15.87 BPM")
    bullet(doc, "包络：时间正弦，周期12 s；深度 D1=1.5 dB，D2=10.0 dB（预试后选定）")
    bullet(doc, "正式D盒（P90−P10）：D1=[4.982, 18.947]，D2=[18.947, 27.258]，间隔≈1.57 dB；两档不重叠")
    bullet(doc, "LUFS目标 −23.5 ±0.5（ITU-R BS.1770）；增益引起的 P90−P10 变化上限 0.2 dB；禁止压缩/限制")
    bullet(doc, "时长 60.0±0.5 s；采样率 48000 Hz；近包络上限 2.0 dB；每格尝试上限 18")
    bullet(doc, "P90窗长0.4 s、hop 0.2 s（50%重叠）；拍间隔CV只作速度稳定性；节奏规律主指标 onset_to_beat_median_ms")
    bullet(
        doc,
        f"AutoDL 同价位核算单价：{AUTODL_HOURLY:.2f} 元/小时（本机 RTX 4080 16GB 对照价；"
        "用于把 gen_wall_time_sec / post_wall_time_sec 换算成人民币）。",
    )
    bullet(doc, "预算上限：本阶段未设定（budget=无）。只做事后成本核算，不按预算截断实验。")

    doc.add_heading("3.3 第十九节勾选状态", level=2)
    checks = [
        ("□ Suno版本与计费三参数", "未做（本阶段无Suno）"),
        ("☑ ACE-Step变体、权重路径与哈希", "已写入 freeze.json / checkpoint_hashes"),
        ("☑ duration=60 抽样验长；无拼接通过", "冒烟与正式播放文件均为60.0 s"),
        ("☑ CoT开关全关，抽查未改写bpm/caption", "日志 flags 与 cot_* 为空/false"),
        ("☑ inference_steps/实际guidance/shift/batch/wav", "见冻结配置"),
        ("☑ gen/post 自动计时；母版费用只计一次", "master JSON 与 play JSON 已记"),
        ("☑ 预试曲、样本量、T/D容差", "见3.2；未触发停表"),
        ("☑ P90窗与D包络；两档不重叠", "已冻结"),
        ("☑ LUFS与增益规则", "已冻结"),
        ("☑ 漂移规则与近包络上限", "mean±2SD（预试n可能<8）；近包络2 dB"),
        ("☑ 采样率/单声道/重采样", "48000；mean channels"),
        ("☑ 音高/起音/打击乐检测器", "pyin / onset_detect / HPSS"),
        ("☑ 节奏规律主指标", "onset_to_beat_median_ms"),
        ("☑ 每格尝试上限", "18"),
        ("☑ 配器短名单/调性/动机库/近包络", "已冻结"),
        ("□ 人声与配器人工听评栏", "pending（human_listening_pending=true）"),
        ("☑ AutoDL同配置单价", f"{AUTODL_HOURLY:.2f} 元/小时（核算用）；预算上限未设"),
        ("☑ 测量脚本版本与fail_reason词表", "expa_ace_pipeline_v1.0"),
    ]
    add_table(doc, ["条款", "状态"], [[a, b] for a, b in checks])

    doc.add_heading("四、命中、通过率、重试与成本（六项分列）", level=1)
    p(
        doc,
        "下列六项按技术规定第二节分列，禁止合成一个综合分。"
        "ACE-Step 的力度来自同源包络后处理，故「原始力度命中」可以为很低/为0，但仍须上报。"
        f"人民币按 AutoDL 同价位 {AUTODL_HOURLY:.2f} 元/小时换算："
        "费用(元)=耗时(秒)/3600×2.88。"
        "同一母版的 gen_wall_time_sec 只计一次；格成本中，同速度 D1/D2 对半分摊母版生成费，再加本格全部播放文件的 post_wall_time_sec。"
        "预算上限本阶段未设。",
    )
    rows = []
    for cond in ("T1D1", "T1D2", "T2D1", "T2D2"):
        c = CELL[cond]
        rows.append(
            [
                cond,
                fmt(c["raw_tempo_hit_rate"], 3),
                fmt(c["raw_d_hit_rate"], 3),
                pct(c["final_pass_rate"]),
                str(c["attempts_at_tempo"]),
                str(c["candidates"]),
                str(c["tech_pass"]),
                fmt(c["unit_candidate_gpu_sec"], 2),
                fmt(c["unit_pass_gpu_sec"], 2),
                fmt(c.get("unit_candidate_cny"), 4),
                fmt(c.get("unit_pass_cny"), 4),
            ]
        )
    add_table(
        doc,
        [
            "条件格",
            "原始速度命中率",
            "原始力度命中率",
            "最终通过率",
            "该速度尝试次数",
            "候选播放文件数",
            "综合合格数",
            "单位候选成本(GPU秒)",
            "单位通过成本(GPU秒)",
            "单位候选(元)",
            "单位通过(元)",
        ],
        rows,
    )
    p(
        doc,
        f"正式阶段合计：速度级尝试 T1={SUMMARY['attempts']['T1']}、T2={SUMMARY['attempts']['T2']}；"
        f"母版生成耗时合计 {METRICS['gen_wall']['sum_sec']:.2f} s"
        f"（中位 {METRICS['gen_wall']['median']:.2f} s，范围 {METRICS['gen_wall']['min']:.2f}–{METRICS['gen_wall']['max']:.2f}）。"
        f"综合合格计数：T1D1={SUMMARY['tech_pass_counts']['T1D1']}，T1D2={SUMMARY['tech_pass_counts']['T1D2']}，"
        f"T2D1={SUMMARY['tech_pass_counts']['T2D1']}，T2D2={SUMMARY['tech_pass_counts']['T2D2']}（目标每格≥6，均已达到）。",
    )

    doc.add_heading("4.1 单曲成本与预算（按生成时间换算）", level=2)
    cs = COST_SUMMARY
    p(
        doc,
        "「一首歌」口径：综合合格播放文件。母版生成费按该母版产出的合格播放文件数均摊，再加该文件 post_wall_time_sec。"
        "另单列「仅生成」口径，便于对照用户关心的生成耗时本身。",
    )
    add_table(
        doc,
        ["项目", "数值"],
        [
            ["AutoDL 单价", f"{AUTODL_HOURLY:.2f} 元/小时"],
            ["预算上限", "未设定"],
            ["正式母版生成总耗时", f"{cs.get('formal_gen_sum_sec', 0):.2f} s"],
            ["正式后处理总耗时", f"{cs.get('formal_post_sum_sec', 0):.2f} s"],
            ["正式合计耗时", f"{cs.get('formal_total_sec', 0):.2f} s"],
            ["正式合计费用（生成+后处理）", f"{cs.get('formal_total_cny', 0):.4f} 元"],
            ["仅生成费用（全部尝试）", f"{cs.get('formal_gen_sum_sec', 0)/3600*AUTODL_HOURLY:.4f} 元"],
            ["合格曲数", str(cs.get("n_pass_songs", "—"))],
            ["单曲成本中位（生成分摊+后处理）", f"{cs.get('cost_per_pass_song_median_cny', 0):.4f} 元/首"],
            ["单曲成本均值（生成分摊+后处理）", f"{cs.get('cost_per_pass_song_mean_cny', 0):.4f} 元/首"],
            ["单曲成本范围（生成分摊+后处理）", f"{cs.get('cost_per_pass_song_min_cny', 0):.4f}–{cs.get('cost_per_pass_song_max_cny', 0):.4f} 元/首"],
            ["单曲成本中位（仅生成分摊）", f"{cs.get('cost_per_pass_song_gen_only_median_cny', 0):.4f} 元/首"],
            ["单曲成本均值（仅生成分摊）", f"{cs.get('cost_per_pass_song_gen_only_mean_cny', 0):.4f} 元/首"],
            ["一次生成尝试费用中位", f"{cs.get('per_attempt_gen_median_cny', 0):.4f} 元/次"],
        ],
    )
    p(
        doc,
        "说明：当前 post_wall_time_sec 含包络、响度对齐与测量，中位约百秒量级，因此「生成+后处理」单曲成本"
        "显著高于「仅生成」。若只按生成墙钟时间对外报价/对照，采用仅生成分摊列；台架正式六项表仍按条款计入后处理。",
    )
    p(
        doc,
        "非目标漂移不并入上表通过率；见第五节。Suno 列与双后端并列对照表待 Suno 臂完成后补齐。",
    )

    doc.add_heading("4.1 失败原因（正式，fail_reason 词表）", level=2)
    fail_rows = []
    for f in SUMMARY["failed"]:
        detail = f.get("fail_reason")
        if f.get("play_fails"):
            detail = f"{detail}; play_fails={json.dumps(f['play_fails'], ensure_ascii=False)}"
        bpm = f.get("bpm")
        fail_rows.append([f["master_id"], f["t_label"], detail, fmt(bpm, 2) if bpm is not None else "—"])
    add_table(doc, ["母版ID", "速度", "fail_reason", "实测BPM"], fail_rows)
    p(doc, "主要失败模式：半拍/倍拍误检或真实倍速、BPM出盒、包络后 D 出盒。未使用放宽容差或拼接凑时长。")

    doc.add_heading("五、漂移表（合格集分布）", level=1)
    p(
        doc,
        "对象：official_tech_pass.json 中的综合合格播放文件。"
        "漂移不进入综合合格合取；近包络配对另用 |Δ(P90−P10)|≤2.0 dB。"
        "下表给出各条件格中位数（P25–P75）。",
    )
    drift_rows = []
    for cond in ("T1D1", "T1D2", "T2D1", "T2D2"):
        d = DRIFT[cond]
        def cell(key):
            s = d[key]
            return f"{s['median']:.3f} ({s['p25']:.3f}–{s['p75']:.3f})"

        drift_rows.append(
            [
                cond,
                cell("centroid_median"),
                cell("register_hz"),
                cell("percussion_ratio"),
                cell("onsets_per_beat"),
                cell("onsets_per_sec"),
                cell("beat_interval_cv"),
                cell("syncopation_score"),
                f"{100 * d['key_match_rate']:.0f}%",
            ]
        )
    add_table(
        doc,
        [
            "条件格",
            "质心中位Hz",
            "音区中位Hz",
            "打击乐比例",
            "每拍起音数",
            "每秒起音数",
            "拍间隔CV(稳速)",
            "切分/规律辅指标",
            "调性匹配率",
        ],
        drift_rows,
    )
    p(
        doc,
        "速度配对解读提醒：同时看每拍起音数与每秒起音数，避免把「BPM更高导致每秒音符更多」直接写成织体变密。"
        "合格集 BPM：T1 格均为 59.840；T2 格通过样本为 80.357。"
        "合格集 LUFS 中位均为 −23.5。P90−P10 中位约 D1≈8.3/8.1、D2≈21.7/19.9（T1/T2）。",
    )

    doc.add_heading("六、配对集", level=1)
    bullet(
        doc,
        f"同源力度对（同一母版 D1↔D2）：T1={SUMMARY['homologous_d_pairs']['T1']} 对，"
        f"T2={SUMMARY['homologous_d_pairs']['T2']} 对（规定：两速度各至少3对；合计目标表述为至少6对）。",
    )
    bullet(
        doc,
        f"近包络速度对（同D档、|ΔP90−P10|≤2 dB）：D1={SUMMARY['near_envelope_pairs']['D1']}，"
        f"D2={SUMMARY['near_envelope_pairs']['D2']}（规定：两力度档各至少3对）。",
    )
    p(
        doc,
        "明细见 zzz/ace_step/paired/pairing_manifest.json 与 docs/实验报告/附件/pairing_manifest.json。"
        "T2 同源已于 2026-12-01 补跑 master Mformal_T2_s3020_e5b251ead1，现为 6 对。"
        "人工听感勾选表见 docs/实验报告/人工听感勾选表.csv。",
    )

    doc.add_heading("七、综合合格文件清单", level=1)
    pass_rows = []
    for r in PASS:
        pass_rows.append(
            [
                r["condition"],
                r["file_id"],
                fmt(r["bpm"], 3),
                fmt(r["p90_p10"], 3),
                fmt(r["lufs"], 2),
                fmt(r["duration_sec"], 1),
            ]
        )
    add_table(doc, ["条件", "file_id", "BPM", "P90−P10", "LUFS", "时长s"], pass_rows)

    doc.add_heading("八、部署与可复现备注", level=1)
    bullet(doc, "conda 环境 ace_step（自 caries 克隆；torch 2.14.0+cu130，禁止再 pip 装 torch）")
    bullet(doc, "启动/冒烟：generation_bench/scripts/01_start_ace_api.ps1 与 02_smoke_text2music.py")
    bullet(doc, "正式编排：ace_step/scripts/run_expa.py；测量/包络：expa_measure.py / expa_envelope.py")
    bullet(doc, "环境模板：generation_bench/configs/ace_step_local.env.example")
    bullet(doc, "合格音乐打包：ace_step_tech_pass_music_20261201_104943.zip（25首+meta）")
    bullet(doc, "目录约定：ace_step/{raw,pre_d,reject,accept,paired,logs,measures}")

    doc.add_heading("九、禁止事项自检（第十八节，本阶段）", level=1)
    for t in [
        "未把本阶段单后端结果写成双后端最终结论。",
        "未用60秒播放时长代替 gen_wall_time_sec。",
        "未把同一母版生成耗时计入 D1 与 D2 各一次（分摊记账）。",
        "未用循环/拼接凑60秒。",
        "未放宽容差或改测量定义凑满6首。",
        "未把漂移超阈写入 fail_reason。",
        "未把平均响度差当作力度差；LUFS仅整体增益。",
        "未隐瞒后处理：原始力度命中单独报告且为0。",
        "未混入 Suno 样本（本阶段无Suno）。",
        "正式台架期间未更换权重/CoT/测量脚本/容差；CoT保持关闭。",
    ]:
        bullet(doc, t)

    doc.add_heading("十、下一步", level=1)
    bullet(doc, "冻结并跑通 Suno 臂，补齐六项表的并列对照。")
    bullet(doc, "补齐人工听感：人声、配器短名单勾选；必要时更新综合合格集。")
    bullet(doc, "若后续需要预算控制，再单独设定预算上限；当前仅按 2.88 元/小时做事后核算。")
    bullet(doc, "完成人工听感勾选（vocal_human / instrumentation_human）后回写日志并更新合格集。")
    bullet(doc, "实验B/C 仅在选定正式后端后启动；不得混用未验收后端。")

    doc.add_heading("十一、附件索引", level=1)
    for t in [
        "docs/实验A_Suno与ACE-Step生成控制台架技术规定.docx",
        "zzz/ace_step/logs/freeze.json / freeze.md",
        "zzz/ace_step/logs/formal_summary.json",
        "zzz/ace_step/logs/official_tech_pass.json",
        "zzz/ace_step/paired/pairing_manifest.json",
        "generation_bench/configs/ace_step_freeze_stub.yaml",
        "ace_step_tech_pass_music_20261201_104943.zip",
    ]:
        bullet(doc, t)

    p(doc, "")
    p(doc, "（完）本阶段性报告满足技术规定第十七节对 ACE-Step 臂可交付内容的条目覆盖；双后端闭环结论待 Suno 完成后升级版本。")

    doc.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
