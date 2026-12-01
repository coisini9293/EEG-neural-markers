"""实验B · 会话引擎：每轮 游戏诱导 → 听前STAI → EEG基线 → [出预测] → 刺激 → 听后STAI → 揭示计分 → 休息。

引擎与设备、界面、音频完全解耦：所有外部动作通过 SessionIO 接口完成，因此
- 真实采集：由 eeg_expb_capture.RealIO 对接 EG23 设备/Tk 界面/pygame；
- 软件演练与自动化测试：由 SimIO 对接虚拟时钟与合成帧（结果一律标注 not valid for analysis）。

前瞻协议（规定 §五）落实点
1. 预测在刺激开始前产生，立即写入事件日志（含快照哈希），此后不再修改；
2. 预测历史：校准轮用全部更早轮次；验收轮只用校准轮（不含已做过的验收轮）；
3. 听后问卷提交后才计算实际 y*，再揭示并写 prediction_scored。
时间一律使用设备微秒时标；人工点击（游戏开始）单独标记 manual_mark。
"""
from __future__ import annotations

import secrets
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

import eeg_expb_protocol as proto
from eeg_expb_features import FrameStore, compute_epochs, round_eeg
from eeg_expb_model import predict_all, score_prediction, validate_model
from eeg_expb_observations import (build_history, is_round_predictable, round_y, silence_reference,
                                   summarize_errors, track_to_x)

PHASE_ORDER = ("induce_ready", "induce", "stai_pre", "pre_baseline", "stimulus", "stai_post", "rest", "done")


class SessionIO(Protocol):
    """引擎需要的全部外部能力。"""
    store: FrameStore

    def stamp(self) -> dict[str, Any]: ...                       # {device_us, host_ns, wall_iso}
    def show(self, phase: str, rnd: Mapping[str, Any] | None, duration_sec: float | None) -> None: ...
    def wait_until(self, target_us: int, phase: str) -> bool: ...  # True=到点；False=操作员跳过；停止时抛 InterruptedError
    def operator_gate(self, name: str, rnd: Mapping[str, Any]) -> None: ...
    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int]) -> dict[int, int]: ...
    def choose_makeup(self, block: str, candidates: Sequence[Mapping[str, Any]]) -> list[str]: ...  # 返回要补做的 round_id
    def play(self, track: Mapping[str, Any]) -> None: ...
    def stop_music(self) -> None: ...
    def cue(self) -> None: ...
    def on_predictions_locked(self, rnd: Mapping[str, Any]) -> None: ...
    def on_round_scored(self, rnd: Mapping[str, Any]) -> None: ...
    def event(self, ev: Mapping[str, Any]) -> None: ...
    def log(self, text: str, level: str = "info") -> None: ...


def wall_iso() -> str:
    """带时区的北京时间字符串（与平台其他记录一致，仅作人工对照，不参与对齐）。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def phase_quality(store: FrameStore, begin_us: int, end_us: int) -> dict[str, Any]:
    """一个阶段内的帧数/实测采样率/最大间隔（设备时标）。"""
    start, _, _ = store.slice(begin_us, end_us, pad_us=0)
    if start.size < 2:
        return {"frames": int(start.size), "fs_hz": None, "max_gap_ms": None, "expected_frames": None}
    dts = np.diff(start)
    med = float(np.median(dts))
    return {"frames": int(start.size), "fs_hz": 1e6 / med, "max_gap_ms": float(dts.max()) / 1000.0,
            "expected_frames": int(round((end_us - begin_us) / med))}


class ExpBSession:
    """一次完整场次。run() 返回 payload（含已完成轮次与汇总）；被停止则 aborted=True。"""

    def __init__(self, freeze: Mapping[str, Any], tracks_doc: Mapping[str, Any], settings: Mapping[str, Any],
                 io: SessionIO, *, rehearsal: bool, simulated: bool) -> None:
        validate_model(freeze["model"])
        errors = proto.validate_freeze(freeze, tracks_doc)
        if errors:
            raise ValueError("冻结配置与曲库不一致：" + "；".join(errors))
        self.freeze, self.io = freeze, io
        self.settings = dict(settings)
        self.rehearsal, self.simulated = rehearsal, simulated
        self.durations = freeze["rehearsal_durations_sec" if rehearsal else "durations_sec"]
        self.plan = proto.build_schedule(freeze, tracks_doc, settings["scope"])
        self.completed: list[dict[str, Any]] = []
        self.round: dict[str, Any] | None = None
        self.aborted, self.error = False, None
        self.started_at = wall_iso()
        # 问卷题序随机种子：每场一个，随结果保存；settings 里给定时用给定值（仅测试/复现用）
        self.stai_seed = settings.get("stai_seed", secrets.randbits(48))
        self.shuffle_items = bool((freeze.get("scale") or {}).get("shuffle_items", True))

    # ---------------------------------------------------------- 工具
    def _mark(self, name: str, **extra: Any) -> dict[str, Any]:
        st = self.io.stamp()
        self.round["timestamps"][name] = st
        self.io.event({"type": "round_mark", "mark": name, "round_id": self.round["round_id"],
                       "round_order": self.round["order"], **st, **extra})
        return st

    def _phase_event(self, phase: str) -> None:
        self.io.event({"type": "phase_enter", "phase": phase, "round_id": self.round["round_id"],
                       "round_order": self.round["order"], "condition_code": self.round["cell"] or "SIL"})

    def _invalidate(self, reason: str) -> None:
        """标记本轮失效（保留首个原因，其余写进 deviations）；失效轮不进历史、不进误差汇总。"""
        r = self.round
        if not r.get("invalid"):
            r["invalid"], r["invalid_reason"] = True, reason

    def _timed(self, phase: str, mark_start: str, mark_end: str) -> tuple[int, int]:
        """进入定时阶段 → 到点结束；返回 (起点µs, 终点µs)。操作员跳过记协议偏离。"""
        dur = float(self.durations[phase])
        self._phase_event(phase)
        self.io.show(phase, self.round, dur)
        t0 = self._mark(mark_start)["device_us"]
        completed = self.io.wait_until(t0 + int(dur * 1e6), phase)
        t1 = self._mark(mark_end)["device_us"]
        if not completed:
            self.round["deviations"].append(f"skipped:{phase}")
            self._invalidate(f"skipped:{phase}")      # 规定 §四：基线/刺激窗被缩短，该轮不能进主分析
            self.io.event({"type": "skip_phase", "phase": phase, "round_id": self.round["round_id"]})
        self.round["quality"][phase] = {"planned_sec": dur, "actual_sec": (t1 - t0) / 1e6,
                                       **phase_quality(self.io.store, t0, t1)}
        return t0, t1

    # ---------------------------------------------------------- 主流程
    def run(self) -> dict[str, Any]:
        self.io.event({"type": "session_plan", "mode": self.settings["mode"], "scope": self.settings["scope"],
                       "rehearsal": self.rehearsal, "simulated": self.simulated,
                       "plan": [{k: r[k] for k in ("order", "round_id", "block", "kind", "cell", "file_id")} for r in self.plan]})
        try:
            self._run_plan()
            self.io.show("END", None, None)
        except InterruptedError:
            self.aborted = True
            self._close_partial("aborted")
            self.io.event({"type": "session_aborted", "round_id": (self.round or {}).get("round_id")})
        except Exception as ex:                       # 任何异常：保留已完成轮次并向上抛出
            self.error = f"{type(ex).__name__}: {ex}"
            self.aborted = True
            self._close_partial("error")
            self.io.log("会话异常停止：" + self.error, "err")
            raise
        finally:
            self.io.stop_music()
        return self.payload()

    def _close_partial(self, reason: str) -> None:
        r = self.round
        if r and r not in self.completed:
            r["aborted"], r["finished_at"] = True, wall_iso()
            r["deviations"].append(reason)
            self.completed.append(r)

    def _run_plan(self) -> None:
        """按计划逐轮执行；每个阶段（校准/验收）的最后一轮后，先问操作者是否补做失效轮，再进入下一阶段。

        补做轮排在本阶段末尾，所以“验收一定在校准全部完成之后”（规定 §五）仍然成立。
        """
        pending = list(self.plan)
        while pending:
            item = pending.pop(0)
            self._run_round(item)
            if not pending or pending[0]["block"] != item["block"]:
                pending = self._makeup_items(item["block"]) + pending
            if pending:
                self._rest()

    def _new_round(self, item: Mapping[str, Any]) -> dict[str, Any]:
        # 轮次序号按实际发生的先后顺序动态编号（补做轮排在后面），预测的“只用更早记录”以此为准
        return {**{k: item[k] for k in ("round_id", "block", "kind", "cell", "file_id", "track")},
                "order": len(self.completed) + 1, "plan_order": item["order"],
                "makeup_of": item.get("makeup_of"), "attempt": item.get("attempt", 1), "superseded_by": None,
                "started_at": wall_iso(), "timestamps": {}, "stai_pre": None, "stai_post": None,
                "baseline_epochs": [], "stimulus_epochs": [], "quality": {}, "deviations": [],
                "predictions": [], "prediction_skipped": None, "silence_ref": None,
                "y": None, "y_star": None, "z_star": None, "eeg": None, "invalid": False}

    def _run_round(self, item: Mapping[str, Any]) -> None:
        self.round = r = self._new_round(item)
        io, cfg = self.io, self.freeze["eeg"]
        io.event({"type": "round_start", "round_id": r["round_id"], "round_order": r["order"], "block": r["block"],
                  "kind": r["kind"], "cell": r["cell"], "file_id": r["file_id"]})
        io.show("induce_ready", r, None)
        self._phase_event("induce_ready")
        io.operator_gate("game_start", r)                  # 人工确认游戏已开始：存在标注误差
        self._timed_game()
        self._stai("pre")
        b0, b1 = self._timed("pre_baseline", "baseline_start", "baseline_end")
        r["baseline_epochs"] = compute_epochs(io.store, b0, b1, cfg)
        self._issue_predictions()
        s0, s1 = self._stimulus()
        r["stimulus_epochs"] = compute_epochs(io.store, s0, s1, cfg)
        self._stai("post")
        self._finalize_round()

    def _timed_game(self) -> None:
        r = self.round
        self.io.show("induce", r, float(self.durations["induce"]))
        self._phase_event("induce")
        t0 = self._mark("game_start", manual_mark=True, note="操作员确认游戏已开始，存在人工标注误差")["device_us"]
        if not self.io.wait_until(t0 + int(self.durations["induce"] * 1e6), "induce"):
            r["deviations"].append("skipped:induce")
            self._invalidate("skipped:induce")        # 规定 §四：诱发未完成 → 该轮标记失效
        self._mark("game_end")
        self.io.cue()

    def _stai(self, kind: str) -> None:
        r = self.round
        phase = "stai_" + kind
        self.io.show(phase, r, None)
        self._phase_event(phase)
        attempts = 0
        while True:
            attempts += 1
            # 每次呈现都重新按种子+轮次+听前/听后(+重答次数)生成题序，并随结果保存实际呈现顺序
            order = proto.stai_item_order(self.stai_seed, r["round_id"] + (f"#{attempts}" if attempts > 1 else ""),
                                          kind, self.shuffle_items)
            answers = self.io.ask_stai(kind, r, order)
            scored = proto.score_stai(answers)
            if scored["complete"]:
                break
            self.io.log("问卷未答完整，重新显示。", "warn")
        r[phase] = {**scored, "answers": {str(k): v for k, v in answers.items()},
                    "item_order": order, "shuffled": self.shuffle_items, "presentations": attempts}
        self._mark(phase + "_submit", total=scored["total"])
        self.io.event({"type": "stai_presented", "round_id": r["round_id"], "kind": kind, "item_order": order})

    # ---------------------------------------------------------- 补做（规定 §四）
    def _needs_redo(self, r: Mapping[str, Any]) -> str | None:
        """这一轮是否需要补做；返回原因文字，不需要返回 None。"""
        if r.get("superseded_by") or r.get("aborted"):
            return None
        if r.get("invalid"):
            return str(r.get("invalid_reason") or "invalid")
        if self.freeze["makeup"]["redo_when_eeg_unusable"] and not (r.get("eeg") or {}).get("z_valid"):
            return "eeg_unusable"
        return None

    def _makeup_candidates(self, block: str) -> list[dict[str, Any]]:
        """本阶段可补做的轮次：每个原轮取最新一次尝试，且补做次数未达上限。"""
        policy = self.freeze["makeup"]
        if not policy["enabled"] or policy["max_attempts_per_round"] <= 0:
            return []
        latest: dict[str, dict[str, Any]] = {}
        redo_count: dict[str, int] = {}
        for r in self.completed:
            if r["block"] != block:
                continue
            root = r.get("makeup_of") or r["round_id"]
            latest[root] = r                                  # completed 按时间顺序，后者覆盖前者
            redo_count[root] = redo_count.get(root, 0) + (1 if r.get("makeup_of") else 0)
        cands = []
        for root, r in latest.items():
            reason = self._needs_redo(r)
            left = policy["max_attempts_per_round"] - redo_count[root]
            if reason and left > 0:
                cands.append({"round_id": root, "last_attempt": r["round_id"], "reason": reason, "kind": r["kind"],
                              "cell": r["cell"], "attempts_left": left})
        return cands

    def _makeup_items(self, block: str) -> list[dict[str, Any]]:
        """问操作者要不要补做，返回要插入队列的补做轮（同条件、同曲目）。"""
        cands = self._makeup_candidates(block)
        if not cands:
            return []
        self.io.show("makeup_wait", None, None)
        chosen = list(self.io.choose_makeup(block, [dict(c) for c in cands]))
        valid_ids = {c["round_id"] for c in cands}
        unknown = [c for c in chosen if c not in valid_ids]
        if unknown:
            raise ValueError(f"补做选择包含不可补做的轮次：{unknown}")
        self.io.event({"type": "makeup_decision", "block": block, "candidates": cands, "chosen": chosen,
                       **self.io.stamp()})
        base = {p["round_id"]: p for p in self.plan}
        items = []
        for c in cands:
            if c["round_id"] not in chosen:
                continue
            n_prev = sum(1 for r in self.completed if r.get("makeup_of") == c["round_id"])
            items.append({**deepcopy(base[c["round_id"]]), "round_id": f"{c['round_id']}-M{n_prev + 1}",
                          "makeup_of": c["round_id"], "attempt": n_prev + 2})
        return items

    def _supersede_previous(self) -> None:
        """补做轮合格后，原轮（及更早的补做）标记为被取代：保留在数据里，但不进历史/静默参照/误差汇总。"""
        r = self.round
        root = r.get("makeup_of")
        if not root or self._needs_redo(r):
            return
        for old in self.completed:
            if old is not r and (old["round_id"] == root or old.get("makeup_of") == root):
                old["superseded_by"] = r["round_id"]

    def _stimulus(self) -> tuple[int, int]:
        r, io = self.round, self.io
        dur = float(self.durations["stimulus"])
        self._phase_event("stimulus")
        io.show("stimulus", r, dur)
        if r["kind"] == "music":
            try:
                io.play(r["track"])
            except Exception as ex:                    # 播放失败：本轮失效但会话继续，留痕
                r["deviations"].append("audio_play_failed")
                r["invalid"], r["invalid_reason"] = True, f"audio_play_failed: {ex}"
                io.log(f"音频播放失败，本轮标记失效：{ex}", "err")
        t0 = self._mark("stimulus_start")["device_us"]
        if not io.wait_until(t0 + int(dur * 1e6), "stimulus"):
            r["deviations"].append("skipped:stimulus")
            self._invalidate("skipped:stimulus")
        t1 = self._mark("stimulus_end")["device_us"]
        io.stop_music()
        r["quality"]["stimulus"] = {"planned_sec": dur, "actual_sec": (t1 - t0) / 1e6, **phase_quality(io.store, t0, t1)}
        return t0, t1

    def _rest(self) -> None:
        r = self.round
        self._phase_event("rest")
        self.io.show("rest", r, float(self.durations["rest"]))
        t0 = self.io.stamp()["device_us"]
        if not self.io.wait_until(t0 + int(self.durations["rest"] * 1e6), "rest"):
            r["deviations"].append("skipped:rest")

    # ---------------------------------------------------------- 前瞻预测与计分
    def _history_pool(self) -> list[dict[str, Any]]:
        if self.round["block"] == "acceptance":
            return [x for x in self.completed if x["block"] == "calibration"]
        return list(self.completed)

    def _issue_predictions(self) -> None:
        r = self.round
        if r["kind"] != "music":
            return
        if not is_round_predictable(r):
            r["prediction_skipped"] = "tempo_half_double_flag"
            return
        pre = (r["stai_pre"] or {}).get("total")
        if pre is None:
            r["prediction_skipped"] = "missing_pre_score"
            return
        try:
            pool = self._history_pool()
            sil = silence_reference(pool, r["order"], self.freeze["silence"])
            hist = build_history(pool, r["order"], sil)
            cand = {"round_id": r["round_id"], "order": r["order"], "x": track_to_x(r["track"]), "pre_score": pre}
            preds = predict_all(self.freeze["model"], self.freeze["model"]["version"], hist, cand, sil)
        except Exception as ex:                       # 预测失败不能拖垮采集：留痕并继续
            r["prediction_skipped"] = f"prediction_error: {ex}"
            self.io.log(f"预测失败（本轮无预测）：{ex}", "err")
            return
        r["silence_ref"] = sil
        r["history_scope"] = ("calibration_only" if r["block"] == "acceptance" else
                              "makeup_all_earlier_in_time" if r.get("makeup_of") else "all_earlier_rounds")
        r["predictions"] = [{**p, "score": None} for p in preds]
        r["prediction_issued_at"] = self.io.stamp()
        self.io.event({"type": "prediction_issued", "round_id": r["round_id"], "round_order": r["order"],
                       "block": r["block"], "history_round_ids": [h["round_id"] for h in hist], "silence_ref": sil,
                       "predictions": [{k: p[k] for k in ("variant", "input_version", "mean", "lo", "hi", "raw_mean",
                                                           "mass", "snapshot_hash", "model_version")} for p in preds]})
        self.io.on_predictions_locked(r)

    def _finalize_round(self) -> None:
        r, d, cfg = self.round, self.durations, self.freeze["eeg"]
        r["finished_at"] = wall_iso()
        r["eeg"] = round_eeg(r["baseline_epochs"], r["stimulus_epochs"], float(d["pre_baseline"]),
                             d["sensitivity_windows"], d["primary_window"], cfg)
        p = r["eeg"]["primary"]
        r["eeg"]["quality_weight"] = (min(r["eeg"]["baseline"]["valid_ratio"], p["stim_agg"]["valid_ratio"])
                                      if p and r["eeg"]["z_valid"] else 0.0)
        r["y"] = round_y(r)
        sil = r["silence_ref"] or silence_reference(self._history_pool(), r["order"], self.freeze["silence"])
        r["silence_ref"] = sil
        r["y_star"] = None if r["y"] is None else r["y"] - sil["y"]
        r["z_star"] = r["eeg"]["z"] - sil["z"] if r["eeg"]["z_valid"] else None
        if r["predictions"]:
            r["predictions"] = [{**p, "score": score_prediction(p, r["y_star"])} for p in r["predictions"]]
            self.io.event({"type": "prediction_scored", "round_id": r["round_id"], "round_order": r["order"],
                           "y": r["y"], "y_star": r["y_star"],
                           "scores": [{"variant": p["variant"], "input_version": p["input_version"], **p["score"]}
                                      for p in r["predictions"]]})
        self.completed.append(r)
        self._supersede_previous()
        self.io.on_round_scored(r)

    # ---------------------------------------------------------- 汇总
    def payload(self) -> dict[str, Any]:
        s = self.settings
        valid = not self.rehearsal and not self.simulated and s["mode"] == "formal"
        has_invalid = any(r.get("invalid") and not r.get("superseded_by") for r in self.completed)   # 已被合格补做取代的不算
        if valid and has_invalid:                     # 规定 §十一：有失效轮的听者只进敏感性分析
            valid = False
        return {
            "schema": "expb_session_v1", "experiment": "expb_forward_prediction",
            "plugin_version": proto.VERSION, "protocol_id": proto.PROTOCOL_ID, "spec": proto.SPEC_DOCUMENT,
            "started_at": self.started_at, "finished_at": wall_iso(),
            "aborted": self.aborted, "error": self.error,
            "mode": s["mode"], "scope": s["scope"], "rehearsal": self.rehearsal, "simulated_data": self.simulated,
            "valid_for_analysis": bool(valid and not self.aborted),
            "validity_note": ("正式模式、真实设备、冻结清单全部冻结" if valid else
                              "本场含失效轮：按规定只进敏感性分析，不进主结论表"
                              if (not self.rehearsal and not self.simulated and s["mode"] == "formal" and has_invalid)
                              else "试运行/演练/模拟数据：只用于调试流程，不得作为主结论数据"),
            "settings": s,
            "freeze_version": self.freeze["version"], "freeze_status": self.freeze["status"],
            "freeze_checklist": proto.freeze_status(self.freeze),
            "freeze": self.freeze,                      # 本场实际使用的完整冻结配置（含 EEG 阈值与模型超参）
            "model_version": self.freeze["model"]["version"],
            "model_dev_set_status": self.freeze["model"]["dev_set_status"],
            "stai_seed": self.stai_seed, "stai_shuffled": self.shuffle_items,
            "makeup_policy": self.freeze["makeup"],
            "durations_sec": self.durations, "rounds": self.completed,
            "summary": {"calibration": summarize_errors(self.completed, "calibration"),
                        "acceptance": summarize_errors(self.completed, "acceptance")},
        }
