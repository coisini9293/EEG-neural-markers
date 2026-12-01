"""实验C · 闭环迭代会话引擎：共同校准 C0 → 冻结推荐 C1 → 隔离探索与冻结验收 C2。

依据：《实验C_新曲收益和闭环迭代技术规定.docx》§三–§十四。
要点：
1. 与设备、界面、音频解耦，通过 SessionIO 协议运行（真实采集 RealIO / 画面演练 UiSimIO / 单测 SimIO）；
2. 共同校准 C0 支持「导入实验B冻结交接包（剔除验收标签）」或「现场按等价序列采集」；
3. 防泄漏与阶段隔离：选曲决策、候选核验与定曲均在刺激开始前完成并写 `decision_locked` 事件；
   C1 三版同历史按听者内拉丁方平衡次序执行；C2 的 V1 与 V2 探索/验收各自隔离成块；
4. 失效/EEG不可用轮可在所在阶段块末尾由操作者决定补做，原轮保留并标 `superseded_by`。
"""
from __future__ import annotations

import secrets
from copy import deepcopy
from typing import Any, Mapping, Protocol, Sequence

import eeg_expb_model as model_mod
import eeg_expb_observations as obs
import eeg_expc_policy as policy_mod
import eeg_expc_protocol as proto
import eeg_expc_verify as verify_mod
from eeg_expb_features import FrameStore, compute_epochs, round_eeg
from eeg_expb_session import phase_quality, wall_iso


class SessionIO(Protocol):
    """实验C 会话引擎外部能力接口（与实验B SessionIO 保持一致并扩展定曲回调）。"""
    store: FrameStore

    def stamp(self) -> dict[str, Any]: ...
    def show(self, phase: str, rnd: Mapping[str, Any] | None, duration_sec: float | None) -> None: ...
    def wait_until(self, target_us: int, phase: str) -> bool: ...
    def operator_gate(self, name: str, rnd: Mapping[str, Any]) -> None: ...
    def ask_stai(self, kind: str, rnd: Mapping[str, Any], item_order: Sequence[int]) -> dict[int, int]: ...
    def choose_makeup(self, block: str, candidates: Sequence[Mapping[str, Any]]) -> list[str]: ...
    def play(self, track: Mapping[str, Any]) -> None: ...
    def stop_music(self) -> None: ...
    def cue(self) -> None: ...
    def on_decision_locked(self, rnd: Mapping[str, Any]) -> None: ...
    def on_round_scored(self, rnd: Mapping[str, Any]) -> None: ...
    def event(self, ev: Mapping[str, Any]) -> None: ...
    def log(self, text: str, level: str = "info") -> None: ...


class ExpCSession:
    """实验C 单场执行引擎。"""

    def __init__(
        self,
        freeze: Mapping[str, Any],
        tracks_doc: Mapping[str, Any],
        settings: Mapping[str, Any],
        io: SessionIO,
        *,
        handoff: Mapping[str, Any] | None = None,
        rehearsal: bool,
        simulated: bool,
        check_audio_bytes: bool = True,
    ) -> None:
        model_mod.validate_model(freeze["model"])
        errors = proto.validate_freeze(freeze, tracks_doc)
        if errors:
            raise ValueError("冻结配置与曲库不一致：" + "；".join(errors))
        norm = proto.validate_settings(settings, freeze, tracks_doc, handoff=handoff)
        self.freeze, self.tracks_doc, self.io = freeze, tracks_doc, io
        self.settings = norm
        self.handoff = deepcopy(dict(handoff)) if handoff else None
        self.rehearsal, self.simulated = rehearsal, simulated
        self.check_audio_bytes = check_audio_bytes
        self.durations = freeze["rehearsal_durations_sec" if rehearsal else "durations_sec"]
        self.c1_order, self.c1_latin_index = proto.c1_arm_order(
            freeze, norm.get("c1_latin_index"), norm["subject_id"],
        )
        self.c2_order, self.c2_order_index = proto.c2_arm_order(
            freeze, norm.get("c2_order_index"), norm["subject_id"],
        )
        self.completed: list[dict[str, Any]] = []
        self.heard_file_ids: set[str] = set()
        self.heard_master_ids: set[str] = set()
        self._init_imported_c0()
        self.plan = self._build_plan()
        self.round: dict[str, Any] | None = None
        self.aborted, self.error = False, None
        self.started_at = wall_iso()
        self.stai_seed = norm.get("stai_seed", secrets.randbits(48))
        self.shuffle_items = bool((freeze.get("scale") or {}).get("shuffle_items", True))

    def _init_imported_c0(self) -> None:
        if self.settings["c0_source"] != "import_expb":
            return
        assert self.handoff is not None
        for r in self.handoff["c0_rounds"]:
            cp = deepcopy(r)
            cp.setdefault("stage", "C0")
            cp.setdefault("arm", None)
            cp.setdefault("stage_role", "calibration")
            self.completed.append(cp)
            if cp.get("kind") == "music" and cp.get("file_id"):
                self.heard_file_ids.add(cp["file_id"])
                self.heard_master_ids.add(proto.master_id(cp["file_id"]))
        for fid in self.handoff.get("excluded_heard_file_ids") or ():
            self.heard_file_ids.add(str(fid))
            self.heard_master_ids.add(proto.master_id(str(fid)))
        for mid in self.handoff.get("excluded_heard_master_ids") or ():
            self.heard_master_ids.add(str(mid))

    def _build_plan(self) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        by_id = {t["file_id"]: deepcopy(t) for t in self.tracks_doc["tracks"]}

        def add(item: dict[str, Any]) -> None:
            plan.append({**item, "plan_order": len(plan) + 1})

        if self.settings["c0_source"] == "onsite":
            for step in self.freeze["c0_sequence"]:
                fid = step.get("file_id")
                add({
                    "round_id": step["round_id"], "stage": "C0", "block": "C0", "stage_role": "calibration",
                    "arm": None, "kind": step["kind"], "cell": step.get("cell"),
                    "file_id": fid, "track": by_id[fid] if fid else None,
                })
        if self.freeze["c1_config"].get("include_repeat_silence", True):
            add({
                "round_id": "C1_S1", "stage": "C1", "block": "C1_silence", "stage_role": "silence",
                "arm": None, "kind": "silence", "cell": None, "file_id": None, "track": None,
            })
        for arm in self.c1_order:
            add({
                "round_id": f"C1_{arm}", "stage": "C1", "block": "C1", "stage_role": "c1_frozen_eval",
                "arm": arm, "kind": "music", "cell": None, "file_id": None, "track": None,
            })
        if self.settings["stage_scope"] == "full":
            c2_cfg = self.freeze["c2_config"]
            if c2_cfg.get("include_repeat_silence", True):
                add({
                    "round_id": "C2_S1", "stage": "C2", "block": "C2_silence", "stage_role": "silence",
                    "arm": None, "kind": "silence", "cell": None, "file_id": None, "track": None,
                })
            for arm in self.c2_order:
                for step in range(1, int(c2_cfg["explore_rounds_per_arm"]) + 1):
                    add({
                        "round_id": f"C2_{arm}_E{step}", "stage": "C2", "block": f"C2_{arm}_explore",
                        "stage_role": "explore", "explore_step": step,
                        "arm": arm, "kind": "music", "cell": None, "file_id": None, "track": None,
                    })
                for step in range(1, int(c2_cfg["eval_rounds_per_arm"]) + 1):
                    suffix = "" if int(c2_cfg["eval_rounds_per_arm"]) == 1 else f"_{step}"
                    add({
                        "round_id": f"C2_{arm}_EVAL{suffix}", "stage": "C2", "block": f"C2_{arm}_eval",
                        "stage_role": "c2_frozen_eval", "arm": arm, "kind": "music",
                        "cell": None, "file_id": None, "track": None,
                    })
        return plan

    # ---------------------------------------------------------------- 工具
    def _mark(self, name: str, **extra: Any) -> dict[str, Any]:
        st = self.io.stamp()
        self.round["timestamps"][name] = st
        self.io.event({
            "type": "round_mark", "mark": name, "round_id": self.round["round_id"],
            "round_order": self.round["order"], **st, **extra,
        })
        return st

    def _phase_event(self, phase: str) -> None:
        self.io.event({
            "type": "phase_enter", "phase": phase, "round_id": self.round["round_id"],
            "round_order": self.round["order"], "stage": self.round["stage"],
            "arm": self.round.get("arm"), "condition_code": self.round.get("cell") or "SIL",
        })

    def _invalidate(self, reason: str) -> None:
        r = self.round
        if not r.get("invalid"):
            r["invalid"], r["invalid_reason"] = True, reason

    def _timed(self, phase: str, mark_start: str, mark_end: str) -> tuple[int, int]:
        dur = float(self.durations[phase])
        self._phase_event(phase)
        self.io.show(phase, self.round, dur)
        t0 = self._mark(mark_start)["device_us"]
        ok = self.io.wait_until(t0 + int(dur * 1e6), phase)
        t1 = self._mark(mark_end)["device_us"]
        if not ok:
            self.round["deviations"].append(f"skipped:{phase}")
            self._invalidate(f"skipped:{phase}")
            self.io.event({"type": "skip_phase", "phase": phase, "round_id": self.round["round_id"]})
        self.round["quality"][phase] = {
            "planned_sec": dur, "actual_sec": (t1 - t0) / 1e6, **phase_quality(self.io.store, t0, t1),
        }
        return t0, t1

    # ---------------------------------------------------------------- 主运行
    def run(self) -> dict[str, Any]:
        self.io.event({
            "type": "session_plan", "mode": self.settings["mode"], "stage_scope": self.settings["stage_scope"],
            "c0_source": self.settings["c0_source"], "c1_order": self.c1_order, "c2_order": self.c2_order,
            "rehearsal": self.rehearsal, "simulated": self.simulated,
            "plan": [{k: r.get(k) for k in ("plan_order", "round_id", "stage", "block", "arm", "kind", "cell", "file_id")}
                     for r in self.plan],
        })
        try:
            self._run_plan()
            self.io.show("END", None, None)
        except InterruptedError:
            self.aborted = True
            self._close_partial("aborted")
            self.io.event({"type": "session_aborted", "round_id": (self.round or {}).get("round_id")})
        except Exception as ex:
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
        pending = list(self.plan)
        while pending:
            item = pending.pop(0)
            self._run_round(item)
            if not pending or pending[0]["block"] != item["block"]:
                pending = self._makeup_items(item["block"]) + pending
            if pending:
                self._rest()

    def _new_round(self, item: Mapping[str, Any]) -> dict[str, Any]:
        next_order = max((int(r["order"]) for r in self.completed), default=0) + 1
        return {
            "round_id": item["round_id"], "stage": item["stage"], "block": item["block"],
            "stage_role": item["stage_role"], "explore_step": item.get("explore_step"),
            "arm": item.get("arm"), "kind": item["kind"], "cell": item.get("cell"),
            "selected_cell": item.get("selected_cell") or item.get("cell"),
            "file_id": item.get("file_id"), "track": deepcopy(item.get("track")),
            "order": next_order, "plan_order": item["plan_order"],
            "makeup_of": item.get("makeup_of"), "attempt": item.get("attempt", 1), "superseded_by": None,
            "started_at": wall_iso(), "timestamps": {}, "stai_pre": None, "stai_post": None,
            "baseline_epochs": [], "stimulus_epochs": [], "quality": {}, "deviations": [],
            "decision": deepcopy(item.get("decision")), "same_cell_with": [],
            "generation_attempts": [], "generation_attempts_count": 0,
            "generation_failed": False, "generation_fail_reason": None,
            "silence_ref": None, "y": None, "y_star": None, "z_star": None, "eeg": None,
            "invalid": False, "imported_from_expb": False,
        }

    def _run_round(self, item: Mapping[str, Any]) -> None:
        self.round = r = self._new_round(item)
        io = self.io
        io.event({
            "type": "round_start", "round_id": r["round_id"], "round_order": r["order"],
            "stage": r["stage"], "block": r["block"], "arm": r.get("arm"),
            "kind": r["kind"], "cell": r.get("cell"), "file_id": r.get("file_id"),
        })
        io.show("induce_ready", r, None)
        self._phase_event("induce_ready")
        io.operator_gate("game_start", r)
        self._timed_game()
        self._stai("pre")
        b0, b1 = self._timed("pre_baseline", "baseline_start", "baseline_end")
        r["baseline_epochs"] = compute_epochs(io.store, b0, b1, self.freeze["eeg"])
        self._decide_and_acquire()
        s0, s1 = self._stimulus()
        r["stimulus_epochs"] = compute_epochs(io.store, s0, s1, self.freeze["eeg"])
        self._stai("post")
        self._finalize_round()

    def _timed_game(self) -> None:
        r = self.round
        self.io.show("induce", r, float(self.durations["induce"]))
        self._phase_event("induce")
        t0 = self._mark("game_start", manual_mark=True, note="操作员确认游戏已开始，存在人工标注误差")["device_us"]
        if not self.io.wait_until(t0 + int(self.durations["induce"] * 1e6), "induce"):
            r["deviations"].append("skipped:induce")
            self._invalidate("skipped:induce")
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
            order = proto.stai_item_order(
                self.stai_seed, r["round_id"] + (f"#{attempts}" if attempts > 1 else ""), kind, self.shuffle_items,
            )
            answers = self.io.ask_stai(kind, r, order)
            scored = proto.score_stai(answers)
            if scored["complete"]:
                break
            self.io.log("问卷未答完整，重新显示。", "warn")
        r[phase] = {
            **scored, "answers": {str(k): v for k, v in answers.items()},
            "item_order": order, "shuffled": self.shuffle_items, "presentations": attempts,
        }
        self._mark(phase + "_submit", total=scored["total"])
        self.io.event({"type": "stai_presented", "round_id": r["round_id"], "kind": kind, "item_order": order})

    # ---------------------------------------------------------------- 选曲与核验（刺激前）
    def _decide_and_acquire(self) -> None:
        r = self.round
        if r["kind"] != "music":
            return
        if r["stage"] == "C0":
            if r.get("file_id"):
                self.heard_file_ids.add(r["file_id"])
                self.heard_master_ids.add(proto.master_id(r["file_id"]))
            return
        sil = obs.silence_reference(self.completed, r["order"], self.freeze["silence"])
        r["silence_ref"] = sil
        pre = (r.get("stai_pre") or {}).get("total")
        if pre is None:
            self._invalidate("missing_pre_score")
            return
        if r.get("makeup_of") and r.get("track") is not None and r.get("selected_cell"):
            # 补做轮沿用原轮已决定的条件格与曲目，防止重新选曲泄漏信息
            r["cell"] = r["selected_cell"]
            r["decision_locked_at"] = self.io.stamp()
            self.io.event({
                "type": "decision_locked", "round_id": r["round_id"], "round_order": r["order"],
                "stage": r["stage"], "arm": r.get("arm"), "selected_cell": r["selected_cell"],
                "file_id": r.get("file_id"), "makeup_reuse": True, "makeup_of": r["makeup_of"],
            })
            self.io.on_decision_locked(r)
            return

        dec = policy_mod.decide_next_cell(
            self.freeze, arm=r["arm"], stage=r["stage"], stage_role=r["stage_role"],
            all_rounds=self.completed, silence_ref=sil, pre_score=float(pre),
            candidate_order=r["order"], round_id=r["round_id"],
            include_own_c1=bool(self.freeze["c2_config"].get("include_own_c1_in_history", False)),
        )
        acq = verify_mod.acquire_track(
            dec["selected_cell"], self.tracks_doc, self.freeze,
            heard_file_ids=self.heard_file_ids, heard_master_ids=self.heard_master_ids,
            check_audio_bytes=self.check_audio_bytes,
        )
        r["decision"] = dec
        r["selected_cell"] = r["cell"] = dec["selected_cell"]
        r["generation_attempts"] = acq["attempts"]
        r["generation_attempts_count"] = acq["n_attempts"]
        if r["stage"] == "C1":
            r["same_cell_with"] = [
                x["arm"] for x in self.completed
                if x.get("stage") == "C1" and x.get("kind") == "music"
                and not x.get("superseded_by") and x.get("selected_cell") == dec["selected_cell"]
            ]
        if acq["ok"]:
            r["track"] = acq["track"]
            r["file_id"] = acq["track"]["file_id"]
            self.heard_file_ids.add(r["file_id"])
            self.heard_master_ids.add(proto.master_id(r["file_id"]))
        else:
            r["track"], r["file_id"] = None, None
            r["generation_failed"], r["generation_fail_reason"] = True, acq["fail_reason"]
            r["deviations"].append(f"generation_failed:{acq['fail_reason']}")
            self._invalidate(f"generation_failed:{acq['fail_reason']}")
            self.io.log(f"{r['round_id']} 生成/核验失败：{acq['detail']}", "err")
        r["decision_locked_at"] = self.io.stamp()
        self.io.event({
            "type": "decision_locked", "round_id": r["round_id"], "round_order": r["order"],
            "stage": r["stage"], "stage_role": r["stage_role"], "arm": r["arm"],
            "selected_cell": dec["selected_cell"], "selection_reason": dec["selection_reason"],
            "kappa": dec["kappa"], "history_round_ids": dec["history_round_ids"],
            "snapshot_hash": dec["snapshot_hash"], "requested_a": acq["requested_a"],
            "postprocess_tier": acq["postprocess_tier"], "n_attempts": acq["n_attempts"],
            "generation_ok": acq["ok"], "generation_fail_reason": acq["fail_reason"],
            "file_id": r.get("file_id"), "same_cell_with": r["same_cell_with"],
        })
        self.io.on_decision_locked(r)

    # ---------------------------------------------------------------- 刺激与补做
    def _stimulus(self) -> tuple[int, int]:
        r, io = self.round, self.io
        dur = float(self.durations["stimulus"])
        self._phase_event("stimulus")
        io.show("stimulus", r, dur)
        if r["kind"] == "music":
            if r["track"] is None:
                io.log(f"{r['round_id']} 无合格新曲可播，跳过音频播放并记为失效。", "warn")
            else:
                try:
                    io.play(r["track"])
                except Exception as ex:
                    r["deviations"].append("audio_play_failed")
                    self._invalidate(f"audio_play_failed: {ex}")
                    io.log(f"音频播放失败，本轮标记失效：{ex}", "err")
        t0 = self._mark("stimulus_start")["device_us"]
        if not io.wait_until(t0 + int(dur * 1e6), "stimulus"):
            r["deviations"].append("skipped:stimulus")
            self._invalidate("skipped:stimulus")
        t1 = self._mark("stimulus_end")["device_us"]
        io.stop_music()
        r["quality"]["stimulus"] = {
            "planned_sec": dur, "actual_sec": (t1 - t0) / 1e6, **phase_quality(io.store, t0, t1),
        }
        return t0, t1

    def _rest(self) -> None:
        r = self.round
        self._phase_event("rest")
        self.io.show("rest", r, float(self.durations["rest"]))
        t0 = self.io.stamp()["device_us"]
        if not self.io.wait_until(t0 + int(self.durations["rest"] * 1e6), "rest"):
            r["deviations"].append("skipped:rest")

    def _needs_redo(self, r: Mapping[str, Any]) -> str | None:
        if r.get("superseded_by") or r.get("aborted") or r.get("imported_from_expb"):
            return None
        if r.get("invalid"):
            return str(r.get("invalid_reason") or "invalid")
        if self.freeze["makeup"]["redo_when_eeg_unusable"] and not (r.get("eeg") or {}).get("z_valid"):
            return "eeg_unusable"
        return None

    def _makeup_candidates(self, block: str) -> list[dict[str, Any]]:
        pol = self.freeze["makeup"]
        if not pol["enabled"] or pol["max_attempts_per_round"] <= 0:
            return []
        latest: dict[str, dict[str, Any]] = {}
        redo_count: dict[str, int] = {}
        for r in self.completed:
            if r.get("block") != block or r.get("imported_from_expb"):
                continue
            root = r.get("makeup_of") or r["round_id"]
            latest[root] = r
            redo_count[root] = redo_count.get(root, 0) + (1 if r.get("makeup_of") else 0)
        cands: list[dict[str, Any]] = []
        for root, r in latest.items():
            reason = self._needs_redo(r)
            left = pol["max_attempts_per_round"] - redo_count[root]
            if reason and left > 0 and not r.get("generation_failed"):
                cands.append({
                    "round_id": root, "last_attempt": r["round_id"], "reason": reason,
                    "kind": r["kind"], "cell": r.get("cell"), "attempts_left": left,
                })
        return cands

    def _makeup_items(self, block: str) -> list[dict[str, Any]]:
        cands = self._makeup_candidates(block)
        if not cands:
            return []
        self.io.show("makeup_wait", None, None)
        chosen = list(self.io.choose_makeup(block, [dict(c) for c in cands]))
        valid_ids = {c["round_id"] for c in cands}
        unknown = [c for c in chosen if c not in valid_ids]
        if unknown:
            raise ValueError(f"补做选择包含不可补做的轮次：{unknown}")
        self.io.event({"type": "makeup_decision", "block": block, "candidates": cands, "chosen": chosen, **self.io.stamp()})
        latest_by_root = {
            (r.get("makeup_of") or r["round_id"]): r for r in self.completed
            if r.get("block") == block and not r.get("imported_from_expb")
        }
        items: list[dict[str, Any]] = []
        for c in cands:
            if c["round_id"] not in chosen:
                continue
            orig = latest_by_root[c["round_id"]]
            n_prev = sum(1 for r in self.completed if r.get("makeup_of") == c["round_id"])
            items.append({
                "round_id": f"{c['round_id']}-M{n_prev + 1}", "stage": orig["stage"], "block": orig["block"],
                "stage_role": orig["stage_role"], "explore_step": orig.get("explore_step"),
                "arm": orig.get("arm"), "kind": orig["kind"], "cell": orig.get("cell"),
                "selected_cell": orig.get("selected_cell"), "file_id": orig.get("file_id"),
                "track": deepcopy(orig.get("track")), "decision": deepcopy(orig.get("decision")),
                "plan_order": orig["plan_order"], "makeup_of": c["round_id"], "attempt": n_prev + 2,
            })
        return items

    def _supersede_previous(self) -> None:
        r = self.round
        root = r.get("makeup_of")
        if not root or self._needs_redo(r):
            return
        for old in self.completed:
            if old is not r and (old["round_id"] == root or old.get("makeup_of") == root):
                old["superseded_by"] = r["round_id"]

    # ---------------------------------------------------------------- 结算与汇总
    def _finalize_round(self) -> None:
        r, d, cfg = self.round, self.durations, self.freeze["eeg"]
        r["finished_at"] = wall_iso()
        r["eeg"] = round_eeg(
            r["baseline_epochs"], r["stimulus_epochs"], float(d["pre_baseline"]),
            d["sensitivity_windows"], d["primary_window"], cfg,
        )
        p = r["eeg"]["primary"]
        r["eeg"]["quality_weight"] = (
            min(r["eeg"]["baseline"]["valid_ratio"], p["stim_agg"]["valid_ratio"])
            if p and r["eeg"]["z_valid"] else 0.0
        )
        r["y"] = obs.round_y(r)
        sil = r["silence_ref"] or obs.silence_reference(self.completed, r["order"], self.freeze["silence"])
        r["silence_ref"] = sil
        r["y_star"] = None if r["y"] is None else r["y"] - sil["y"]
        r["z_star"] = r["eeg"]["z"] - sil["z"] if r["eeg"]["z_valid"] else None
        if r.get("decision"):
            chosen_cand = next(
                (c for c in r["decision"]["candidates"] if c["cell"] == r["decision"]["selected_cell"]), None,
            )
            if chosen_cand is not None:
                sc = model_mod.score_prediction(chosen_cand, r["y_star"])
                r["decision"]["score"] = sc
                self.io.event({
                    "type": "decision_scored", "round_id": r["round_id"], "round_order": r["order"],
                    "stage": r["stage"], "arm": r.get("arm"), "selected_cell": r.get("selected_cell"),
                    "y": r["y"], "y_star": r["y_star"], "z_star": r["z_star"], **sc,
                })
        self.completed.append(r)
        self._supersede_previous()
        self.io.on_round_scored(r)

    def payload(self) -> dict[str, Any]:
        s = self.settings
        valid = not self.rehearsal and not self.simulated and s["mode"] == "formal"
        has_invalid = any(r.get("invalid") and not r.get("superseded_by") for r in self.completed)
        if valid and has_invalid:
            valid = False
        return {
            "schema": "expc_session_v1", "experiment": "expc_closed_loop_iteration",
            "plugin_version": proto.VERSION, "protocol_id": proto.PROTOCOL_ID, "spec": proto.SPEC_DOCUMENT,
            "started_at": self.started_at, "finished_at": wall_iso(),
            "aborted": self.aborted, "error": self.error,
            "mode": s["mode"], "stage_scope": s["stage_scope"], "c0_source": s["c0_source"],
            "rehearsal": self.rehearsal, "simulated_data": self.simulated,
            "valid_for_analysis": bool(valid and not self.aborted),
            "validity_note": (
                "正式模式、真实设备、冻结清单全部冻结且无未取代失效轮" if (valid and not self.aborted) else
                "本场含未取代失效轮（或中途停止）：按规定不标为完全有效，只供敏感性核查"
                if (not self.rehearsal and not self.simulated and s["mode"] == "formal" and (has_invalid or self.aborted))
                else "试运行/演练/模拟数据：仅用于调试流程，valid_for_analysis=False，不得作为主结论数据"
            ),
            "settings": s,
            "handoff_summary": None if not self.handoff else {
                "manifest_path": self.handoff.get("manifest_path"),
                "manifest_sha256": self.handoff.get("manifest_sha256"),
                "payload_sha256": self.handoff.get("payload_sha256"),
                "source_mode": self.handoff.get("source_mode"),
                "source_valid_for_analysis": self.handoff.get("source_valid_for_analysis"),
                "excluded_heard_file_ids": self.handoff.get("excluded_heard_file_ids", []),
            },
            "c1_order": self.c1_order, "c1_latin_index": self.c1_latin_index,
            "c2_order": self.c2_order, "c2_order_index": self.c2_order_index,
            "freeze_version": self.freeze["version"], "freeze_status": self.freeze["status"],
            "freeze_checklist": proto.freeze_status(self.freeze),
            "freeze": self.freeze,
            "model_version": self.freeze["model"]["version"],
            "model_dev_set_status": self.freeze["model"]["dev_set_status"],
            "stai_seed": self.stai_seed, "stai_shuffled": self.shuffle_items,
            "makeup_policy": self.freeze["makeup"], "durations_sec": self.durations,
            "rounds": self.completed,
            "summary": policy_mod.summarize_session_endpoints(self.freeze, self.completed),
        }
