"""Fixed two-feature, two-development-day, held-out-day EEG comparison.

This is offline instruction classification. It does not estimate foot-event
lead, online false alarms per minute, cue need, or clinical freezing.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, timezone
import csv
import hashlib
import html
import json
from pathlib import Path
import uuid

import numpy as np

VERSION = "1.1.0"
LABELS = ("quiet_stand", "prepare_step")
FEATURES = ("beta_db", "mu_db")
MODEL_CONFIG = {
    "version": VERSION, "electrode": "Cz", "features": list(FEATURES),
    "development_dates": 2, "target_validation_dates": 6,
    "development_minimum_per_class_per_date": 8,
    "calibration_minimum_per_class": 3,
    "locked_test_minimum_per_class": 8,
    "standardization": "development_only_sample_mean_and_sample_sd",
    "classifier": "equal_prior_pooled_covariance_shrinkage_LDA",
    "covariance_shrinkage": 0.2,
    "covariance_target": "trace_over_dimension_times_identity",
    "calibration": "class_balanced_feature_midpoint_shift_only",
    "calibration_shift_fraction": 0.5,
    "threshold": 0.0,
    "hyperparameter_search": False,
    "statistical_significance_test": False,
}


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def config_hash():
    return _hash_json(MODEL_CONFIG)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("JSON顶层必须为对象：" + str(path))
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _load_folder(source):
    """Require verified provenance; editing copied result rows is not accepted."""
    from eeg_gaitprep_analysis import analyze, config_hash as neural_hash
    folder = Path(source).expanduser().resolve()
    if folder.is_file() and folder.name == "protocol.json":
        folder = folder.parent
    if not (folder / "gaitprep_analysis.json").is_file():
        folder = Path(analyze(folder)["output_dir"]).resolve()
    manifest = _read(folder / "manifest.json")
    files = manifest.get("files", {})
    required = {"gaitprep_analysis.json", "provenance.json", "trial_neural_metrics.csv"}
    if manifest.get("version") != VERSION or not required.issubset(files):
        raise ValueError("分析版本或校验清单不完整，请用本版重新分析。")
    for name, digest in files.items():
        target = (folder / name).resolve()
        if folder not in target.parents or not target.is_file() or _sha(target) != digest:
            raise ValueError("分析文件已改动或缺失，请重新分析：" + name)
    result = _read(folder / "gaitprep_analysis.json")
    provenance = _read(folder / "provenance.json")
    if result.get("version") != VERSION or result.get("analysis_config_sha256") != neural_hash():
        raise ValueError("神经分析配置与本版冻结配置不同。")
    original = Path(provenance.get("original_folder", "")).expanduser().resolve()
    originals = provenance.get("original_files", {})
    for name in ("protocol.json", "capture/raw_eg23.bin"):
        digest = originals.get(name, {}).get("sha256")
        target = original / name
        if not digest or not target.is_file() or _sha(target) != digest:
            raise ValueError("原始会话文件缺失或已改动，不能核实跨日来源：" + str(target))
    protocol = _read(original / "protocol.json")
    if (protocol.get("longitudinal_model_config") != MODEL_CONFIG or
            protocol.get("longitudinal_model_config_sha256") != config_hash()):
        raise ValueError("采集前未冻结本版跨日模型配置，或模型配置已变化；不能作为本版预定分类验证。")
    for key in ("date", "subject_id", "side", "mapping_id", "channels", "reference", "purpose", "mode"):
        if result.get(key) != protocol.get(key):
            raise ValueError("分析与原始协议字段不一致：" + key)
    from eeg_gaitprep_protocol import rest_signature
    result = dict(result, acquisition_schedule=rest_signature(protocol), step_geometry=protocol.get("step_geometry"))
    return {"result": result, "provenance": provenance, "analysis_folder": str(folder),
            "raw_sha256": originals["capture/raw_eg23.bin"]["sha256"],
            "protocol_sha256": originals["protocol.json"]["sha256"],
            "manifest_sha256": _sha(folder / "manifest.json")}


def fit_fixed_lda(features, labels):
    """No test data and no hyperparameter or sign selection enter this function."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("固定模型需要每轮两个有限值特征。")
    if set(y.tolist()) != {0, 1} or min(np.sum(y == 0), np.sum(y == 1)) < 2:
        raise ValueError("训练需要两个条件的有效试次。")
    mean = x.mean(axis=0)
    scale = x.std(axis=0, ddof=1)
    if np.any(scale < 1e-9):
        raise ValueError("开发数据特征方差不足；不能形成可评估模型。")
    z = (x - mean) / scale
    means = np.asarray([z[y == group].mean(axis=0) for group in (0, 1)])
    residuals = np.vstack([z[y == group] - means[group] for group in (0, 1)])
    covariance = residuals.T @ residuals / (len(x) - 2)
    target_scale = float(np.trace(covariance) / x.shape[1])
    if not np.isfinite(target_scale) or target_scale < 1e-12:
        raise ValueError("开发数据类内方差不足；不将退化数据报告为成功。")
    shrinkage = MODEL_CONFIG["covariance_shrinkage"]
    regularized = (1 - shrinkage) * covariance + shrinkage * target_scale * np.eye(2)
    weight = np.linalg.solve(regularized, means[1] - means[0])
    intercept = -0.5 * float((means[1] + means[0]) @ weight)
    return {"features": list(FEATURES), "electrode": "Cz", "mean": mean.tolist(),
            "scale": scale.tolist(), "weight": weight.tolist(), "intercept": intercept,
            "class_midpoint": means.mean(axis=0).tolist(),
            "configuration_sha256": config_hash(), "threshold": 0.0,
            "class_encoding": {"0": "quiet_stand", "1": "prepare_step"}}


def calibrate_intercept(model, features, labels):
    """Use only first-eight calibration trials; do not refit orientation/weights."""
    x, y = np.asarray(features, float), np.asarray(labels, int)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("校准特征无效。")
    if set(y.tolist()) != {0, 1}:
        raise ValueError("校准缺少一个条件。")
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    midpoint = (z[y == 0].mean(axis=0) + z[y == 1].mean(axis=0)) / 2
    shift = MODEL_CONFIG["calibration_shift_fraction"] * (midpoint - np.asarray(model["class_midpoint"]))
    intercept = model["intercept"] - float(shift @ np.asarray(model["weight"]))
    return {"intercept": intercept, "applied_standardized_midpoint_shift": shift.tolist(),
            "shift_fraction": MODEL_CONFIG["calibration_shift_fraction"],
            "weights_refit": False, "test_trials_used": 0}


def predict(model, features, intercept=None):
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("预测特征无效。")
    scores = ((x - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ np.asarray(model["weight"])
    scores += model["intercept"] if intercept is None else float(intercept)
    return (scores >= 0).astype(int), scores


def _metrics(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    tp = int(np.sum((y == 1) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    tn = int(np.sum((y == 0) & (prediction == 0)))
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {"trials": len(y), "true_prepare": tp + fn, "true_quiet": tn + fp,
            "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sensitivity + specificity) / 2,
            "prepare_recall": sensitivity, "quiet_false_positive_proportion": fp / (fp + tn),
            "false_positive_unit": "quiet_trials_not_minutes_or_online_triggers"}


def _manual_ok(row):
    r = row.get("review", {})
    expected = {"decision": "keep", "task_compliance": "yes", "early_movement": "not_observed",
                "eye_head_jaw_motion": "not_observed", "signal_issue": "no_concern"}
    return all(r.get(k) == v for k, v in expected.items()) and bool(str(r.get("reviewer", "")).strip())


def _selected_rows(record, role):
    result = record["result"]
    rows, excluded = [], []
    seen = set()
    for row in result.get("trial_metrics", []):
        if row.get("electrode") != "Cz" or row.get("role") != role:
            continue
        index = row.get("index")
        if type(index) is not int or index in seen:
            raise ValueError("Cz逐轮结果编号重复或无效。")
        seen.add(index)
        if row.get("instruction_label") not in LABELS:
            raise ValueError("逐轮指令标签无效。")
        if role == "daily_calibration" and not 0 <= index < 8:
            raise ValueError("校准试次必须来自当日前8轮。")
        if role == "locked_test" and not 8 <= index < 32:
            raise ValueError("锁定测试试次必须来自当日后24轮。")
        reasons = []
        if row.get("research_included") is not True or row.get("automatic_qc_pass") is not True:
            reasons.append(row.get("exclusion_reasons") or "自动质量或研究纳入未通过")
        if row.get("manual_review_pass") is not True or not _manual_ok(row):
            reasons.append("人工复核未完成或不合格；未知不能当作无问题")
        if any(row.get(name) is None or not np.isfinite(row.get(name)) for name in FEATURES):
            reasons.append("固定特征缺失或非有限值")
        if reasons:
            excluded.append({"index": index, "role": role, "instruction_label": row["instruction_label"],
                             "reasons": list(dict.fromkeys(reasons))})
        else:
            rows.append(row)
    return sorted(rows, key=lambda r: r["index"]), excluded


def _xy(rows):
    return [[r[k] for k in FEATURES] for r in rows], [LABELS.index(r["instruction_label"]) for r in rows]


def _counts(rows):
    counts = Counter(r["instruction_label"] for r in rows)
    return {label: counts[label] for label in LABELS}


def _validate_records(records):
    if not records:
        raise ValueError("请选择开发与验证会话。")
    identities, raw_seen, protocol_seen = set(), set(), set()
    for record in records:
        result = record["result"]
        if result.get("source") not in ("HUMAN_VALIDATION", "REAL_EEG"):
            raise ValueError("模拟或未知来源不能进入真人跨日分类。")
        if result.get("mode") != "formal" or result.get("purpose") not in ("development", "validation"):
            raise ValueError("只接受明确标记用途的正式会话，短版不纳入。")
        if not result.get("subject_id") or result.get("side") not in ("left", "right"):
            raise ValueError("受试者或侧别不明确。")
        try:
            d = date.fromisoformat(result["date"])
        except (ValueError, KeyError, TypeError):
            raise ValueError("每个会话必须记录真实采集日期。") from None
        if d.isoformat() != result["date"]:
            raise ValueError("日期格式须为YYYY-MM-DD。")
        identity = {key: result.get(key) for key in ("subject_id", "side", "mapping_id", "channels", "reference", "analysis_config_sha256", "acquisition_schedule", "step_geometry")}
        identities.add(_hash_json(identity))
        for field, seen in (("raw_sha256", raw_seen), ("protocol_sha256", protocol_seen)):
            digest = record.get(field)
            if not isinstance(digest, str) or len(digest) != 64 or digest in seen:
                raise ValueError("原始数据或协议SHA缺失/重复，同一会话不能重复当作不同天。")
            seen.add(digest)
    if len(identities) != 1:
        raise ValueError("跨日会话的受试者、侧别、映射、参考、分析配置、休息/画面协议或地贴不一致；请分开研究。")


def evaluate_records(records):
    """Pure calculation over verified analysis records, also used in tests."""
    _validate_records(records)
    records = sorted(records, key=lambda r: (r["result"]["date"], r["protocol_sha256"]))
    by_date = {}
    for record in records:
        by_date.setdefault(record["result"]["date"], []).append(record)
    development = sorted({r["result"]["date"] for r in records if r["result"]["purpose"] == "development"})
    validation = sorted({r["result"]["date"] for r in records if r["result"]["purpose"] == "validation"})
    result = {"version": VERSION, "model_config": MODEL_CONFIG, "model_config_sha256": config_hash(),
              "status": "not_evaluated", "subject_id": records[0]["result"]["subject_id"],
              "subject_count": 1, "development_dates": development, "validation_dates": validation,
              "pending_reasons": [], "model": None, "daily_results": [], "predictions": [],
              "excluded_trials": [], "date_audit": [],
              "foot_comparison_computed": False, "fusion_computed": False,
              "temporal_lead_computed": False, "online_trigger_per_minute_computed": False,
              "clinical_claim": False, "significance_test_performed": False}
    development_rows = []
    for day, entries in by_date.items():
        reasons = []
        if len(entries) != 1:
            reasons.append("同一日期提供多个正式会话；本固定方案每日期仅1会话，不能挑选最好者")
        for r in entries:
            a = r["result"]
            if not a.get("complete") or a.get("capture_issues") or a.get("protocol_issues"):
                reasons.append("会话不完整或采集/协议核验未通过")
        audit = {"date": day, "sessions": len(entries), "reasons": list(dict.fromkeys(reasons))}
        result["date_audit"].append(audit)
    if len(development) != 2:
        result["pending_reasons"].append("必须有恰好2个预先指定开发日期，不能按测试结果增删训练日期")
    if not validation:
        result["pending_reasons"].append("尚无独立验证日期")
    if development and validation and max(development) >= min(validation):
        result["pending_reasons"].append("所有验证日期必须晚于两个开发日期；同日不算独立测试")
    audit_by_day = {a["date"]: a for a in result["date_audit"]}
    for day in development:
        entries = by_date[day]
        if audit_by_day[day]["reasons"]:
            result["pending_reasons"].append(day + "开发日期核验未通过")
            continue
        rows, excluded = _selected_rows(entries[0], "development")
        result["excluded_trials"] += [dict(e, date=day) for e in excluded]
        counts = _counts(rows)
        audit_by_day[day]["included_counts"] = counts
        if min(counts.values()) < MODEL_CONFIG["development_minimum_per_class_per_date"]:
            result["pending_reasons"].append(day + "开发数据不足：每条件至少8轮完整合格Cz数据")
        development_rows.extend(rows)
    if result["pending_reasons"]:
        for day in validation:
            result["daily_results"].append({"date": day, "status": "not_evaluated", "reasons": ["开发/日期条件尚未满足"]})
        return result
    try:
        model = fit_fixed_lda(*_xy(development_rows))
    except ValueError as ex:
        result["pending_reasons"].append(str(ex))
        return result
    result["model"] = model
    result["model_sha256"] = _hash_json(model)
    for day in validation:
        daily = {"date": day, "status": "not_evaluated", "reasons": list(audit_by_day[day]["reasons"])}
        result["daily_results"].append(daily)
        if daily["reasons"]:
            continue
        record = by_date[day][0]
        cal, cal_excluded = _selected_rows(record, "daily_calibration")
        test, test_excluded = _selected_rows(record, "locked_test")
        result["excluded_trials"] += [dict(e, date=day) for e in cal_excluded + test_excluded]
        daily.update(calibration_included_counts=_counts(cal), test_included_counts=_counts(test))
        if min(_counts(cal).values()) < MODEL_CONFIG["calibration_minimum_per_class"]:
            daily["reasons"].append("前8轮日校准不足：每条件至少3轮合格Cz数据")
        if min(_counts(test).values()) < MODEL_CONFIG["locked_test_minimum_per_class"]:
            daily["reasons"].append("后24轮锁定测试不足：每条件至少8轮合格Cz数据")
        if daily["reasons"]:
            continue
        calibration = calibrate_intercept(model, *_xy(cal))
        x, y = _xy(test)
        original, original_scores = predict(model, x)
        calibrated, calibrated_scores = predict(model, x, calibration["intercept"])
        before, after = _metrics(y, original), _metrics(y, calibrated)
        daily.update(status="evaluated", calibration=calibration,
                     original_model=before, calibrated_model=after,
                     balanced_accuracy_change=after["balanced_accuracy"] - before["balanced_accuracy"],
                     paired_same_trials=True, test_trial_indices=[r["index"] for r in test])
        for i, row in enumerate(test):
            result["predictions"].append({"date": day, "index": row["index"], "role": "locked_test",
                "instruction_label": row["instruction_label"], "beta_db": row["beta_db"], "mu_db": row["mu_db"],
                "original_prediction": LABELS[int(original[i])], "original_score": float(original_scores[i]),
                "calibrated_prediction": LABELS[int(calibrated[i])], "calibrated_score": float(calibrated_scores[i]),
                "model_sha256": result["model_sha256"], "protocol_sha256": record["protocol_sha256"]})
    passed = [d for d in result["daily_results"] if d["status"] == "evaluated"]
    result["evaluated_validation_dates"] = len(passed)
    result["excluded_or_pending_validation_dates"] = len(validation) - len(passed)
    if not passed:
        result["pending_reasons"].append("没有满足固定质量与数量门槛的独立验证日")
        return result
    result["status"] = "evaluated_preliminary" if len(passed) < 6 else "evaluated"
    if len(passed) < 6:
        result["pending_reasons"].append("不足6个合格验证日期；结果仅为阶段性跨日评估，未完成研究计划")
    if len(passed) != len(validation):
        result["pending_reasons"].append("部分日期未评估；须连同失败日期和原因一起报告，不能仅展示成功日期")
    result["day_equal_weight_summary"] = {
        "dates": len(passed),
        "original_mean_balanced_accuracy": float(np.mean([d["original_model"]["balanced_accuracy"] for d in passed])),
        "calibrated_mean_balanced_accuracy": float(np.mean([d["calibrated_model"]["balanced_accuracy"] for d in passed])),
        "mean_paired_change": float(np.mean([d["balanced_accuracy_change"] for d in passed])),
    }
    return result


def evaluate(folders, output):
    records = [_load_folder(folder) for folder in folders]
    root = Path(output).expanduser().resolve()
    for record in records:
        for name in (record["analysis_folder"], record["provenance"]["original_folder"]):
            source = Path(name).expanduser().resolve()
            if root == source or source in root.parents:
                raise ValueError("跨日输出须在各原始会话和分析目录之外。")
    result = evaluate_records(records)
    out = root / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True, exist_ok=False)
    result.update(output_dir=str(out), report_path=str(out / "longitudinal_report.html"),
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  inputs=[{k: r[k] for k in ("analysis_folder", "raw_sha256", "protocol_sha256", "manifest_sha256")} for r in records])
    _write(out / "longitudinal_results.json", result)
    if result.get("model"):
        _write(out / "frozen_model.json", {"model": result["model"], "model_sha256": result["model_sha256"],
              "model_config": MODEL_CONFIG, "development_dates": result["development_dates"],
              "training_inputs": [i for i, r in zip(result["inputs"], records) if r["result"]["purpose"] == "development"],
              "live_deployment_permitted": False, "note": "离线分类模型，未经实时/足部/提示闭环验证。"})
    predictions = result["predictions"]
    with (out / "locked_test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        fields = list(predictions[0]) if predictions else ["date", "index", "instruction_label", "original_prediction", "calibrated_prediction"]
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    lines = ["单人跨日固定脑电分类评估", "状态：" + result["status"],
        "仅使用Cz Beta/Mu两特征，训练与日校准均不使用锁定测试轮。",
        "开发日期：" + ", ".join(result["development_dates"]),
        "验证日期：" + ", ".join(result["validation_dates"]), *result["pending_reasons"], ""]
    for d in result["daily_results"]:
        lines.append(d["date"] + "：" + d["status"])
        lines += d["reasons"]
        if d["status"] == "evaluated":
            lines.append("同批测试轮平衡准确率：原模型{:.3f}；日校准后{:.3f}；变化{:+.3f}".format(
                d["original_model"]["balanced_accuracy"], d["calibrated_model"]["balanced_accuracy"], d["balanced_accuracy_change"]))
            lines.append("静站误判比例（每轮）：原模型{:.3f}；日校准后{:.3f}".format(
                d["original_model"]["quiet_false_positive_proportion"], d["calibrated_model"]["quiet_false_positive_proportion"]))
    lines += ["", "解释范围：", "这是已知时窗内准备迈步/静站指令分类，不是在线误触发率或每分钟误报。",
              "本结果未计算足部对照、融合增益、脑电领先足部时间、外部提示收益或临床冻结诊断。",
              "单人多日期重复不等于多个受试者。校准改善可以为零或负，未做自动显著性检验。",
              "未通过日期、逐轮排除、固定模型和配对预测均保存在同目录，不应按结果删改。"]
    text = "\n".join(lines)
    (out / "longitudinal_report.txt").write_text(text, encoding="utf-8-sig")
    (out / "longitudinal_report.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>跨日固定脑电评估</title><style>body{max-width:1050px;margin:32px auto;padding:20px;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#183445}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>单人跨日固定脑电评估</h1><pre>' + html.escape(text) + '</pre></html>', encoding="utf-8")
    _write(out / "manifest.json", {"version": VERSION, "files": {p.name: _sha(p) for p in out.iterdir() if p.is_file()}})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="两开发日训练，后续日期校准/锁定测试配对比较")
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    result = evaluate(args.folders, args.output)
    print(json.dumps({k: result[k] for k in ("status", "output_dir", "report_path")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
