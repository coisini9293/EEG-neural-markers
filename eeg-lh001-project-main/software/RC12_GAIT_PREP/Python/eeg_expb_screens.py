"""实验B · 受试者画面（Tk 顶层窗口）：加号 / 说明 / STAI-S 问卷（20 题分页，题序打乱）/ 预测揭示卡 / 继续按钮。

只负责「显示与收集」，不含任何科学逻辑。所有方法都必须在 Tk 主线程调用。
按键确认沿用 FreshPressGate：松开才确认，且必须是新按下，避免长按/连击误触。
"""
from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import eeg_expb_protocol as proto
from eeg_gaitprep_ui import FreshPressGate, screen_fonts

BG, FG, ACCENT = "#101924", "#e5edf8", "#2563eb"
FONT = "Microsoft YaHei"


def format_reveal(rnd: Mapping[str, Any]) -> str:
    """揭示卡文字：四路预测（含区间）与本轮实际 y*。数值保留 1 位小数。"""
    def f(v: Any) -> str:
        return "—" if v is None else f"{v:+.1f}"
    lines = [f"{rnd['round_id']} 揭示：", f"实际（静默校正后）改善 y* = {f(rnd.get('y_star'))}", ""]
    for p in rnd.get("predictions", []):
        sc = p.get("score") or {}
        mark = "" if sc.get("in_interval") is None else ("  ✓区间内" if sc["in_interval"] else "  ✗区间外")
        lines.append(f"{p['variant']}·{'实测' if p['input_version'] == 'measured' else '提示词'}："
                     f"预测 {f(p['mean'])}（{f(p['lo'])} ~ {f(p['hi'])}）{mark}")
    return "\n".join(lines)


class ParticipantScreen:
    """受试者窗口。on_confirm(method) 在操作者/受试者确认当前 gate 时调用；on_stop() 请求停止保存。"""

    def __init__(self, app: Any, on_confirm: Callable[[str], None], on_stop: Callable[[], None],
                 on_mark: Callable[[], None] | None = None) -> None:
        import tkinter as tk
        self.tk, self.app = tk, app
        self.on_confirm, self.on_stop = on_confirm, on_stop
        self.key_gate = FreshPressGate()
        self.win = tk.Toplevel(app)
        w = self.win
        w.title("受试者画面｜空格/回车确认；F11全屏；Ctrl+退格停止保存")
        w.geometry(f"{min(1000, app.winfo_screenwidth() - 60)}x{min(680, app.winfo_screenheight() - 80)}")
        w.minsize(640, 420)
        w.configure(bg=BG)
        self.title = tk.Label(w, bg=BG, fg="#d5e5f6", font=(FONT, -50, "bold"), text="+")
        self.sub = tk.Label(w, bg=BG, fg=FG, font=(FONT, -24), justify="center", wraplength=850)
        self.body = tk.Frame(w, bg=BG)                           # STAI/揭示卡放这里
        self.footer = tk.Frame(w, bg=BG)
        self.hint = tk.Label(self.footer, bg=BG, fg="#93d5ff", font=(FONT, -18), text="")
        self.hint.pack(fill="x")
        actions = tk.Frame(self.footer, bg=BG)
        actions.pack()
        self.gate_button = tk.Button(actions, text="继续", font=(FONT, -24, "bold"), padx=24, pady=10, bg=ACCENT,
                                     fg="#ffffff", relief="flat", state="disabled", command=lambda: self.confirm("mouse"))
        self.gate_button.pack(side="left", padx=8)
        tk.Button(actions, text="停止并保存", font=(FONT, -18), padx=12, pady=8, command=on_stop).pack(side="left", padx=8)
        self._answers: dict[int, Any] = {}
        self._stai_cb: Callable[[dict[int, int]], None] | None = None
        self._submit: Any = None
        self._bind(on_mark)
        self.layout(center_only=True, show_footer=False)

    # ---------------------------------------------------------------- 事件绑定
    def _bind(self, on_mark: Callable[[], None] | None) -> None:
        w = self.win
        w.bind("<Configure>", self._resize)
        w.bind("<F11>", lambda e: w.attributes("-fullscreen", not w.attributes("-fullscreen")))
        w.bind("<Escape>", lambda e: w.attributes("-fullscreen", False))
        w.bind("<Control-BackSpace>", lambda e: self.on_stop())
        w.bind("<FocusOut>", lambda e: self.key_gate.lose_focus())
        if on_mark:
            w.bind("<F8>", lambda e: on_mark())
        pending: dict[str, Any] = {}

        def press(event: Any) -> str:
            if event.keysym in pending:
                w.after_cancel(pending.pop(event.keysym))
            self.key_gate.press(event.keysym)
            return "break"

        def release(event: Any) -> str:
            key = event.keysym

            def finish() -> None:
                pending.pop(key, None)
                if self.key_gate.release(key):
                    self.confirm("keyboard_" + key)
            pending[key] = w.after_idle(finish)
            return "break"
        for key in ("space", "Return", "KP_Enter"):
            w.bind(f"<KeyPress-{key}>", press)
            w.bind(f"<KeyRelease-{key}>", release)

    def _resize(self, event: Any) -> None:
        if event.widget is not self.win:
            return
        a, b = screen_fonts(self.win.winfo_width(), self.win.winfo_height())
        self.title.configure(font=(FONT, -a, "bold"), wraplength=max(300, self.win.winfo_width() - 60))
        self.sub.configure(font=(FONT, -b), wraplength=max(300, self.win.winfo_width() - 65))

    def exists(self) -> bool:
        return bool(self.win.winfo_exists())

    def confirm(self, method: str) -> None:
        self.on_confirm(method)

    # ---------------------------------------------------------------- 布局与内容
    def layout(self, *, center_only: bool, show_footer: bool) -> None:
        for wdg in (self.title, self.sub, self.body, self.footer):
            wdg.place_forget()
            wdg.pack_forget()
        if center_only:
            self.title.place(relx=0.5, rely=0.5, anchor="center", relwidth=0.92)
            return
        self.title.pack(side="top", fill="x", padx=24, pady=(24, 8))
        if show_footer:
            self.footer.pack(side="bottom", fill="x", padx=20, pady=10)
        self.sub.pack(side="top", fill="x", padx=28, pady=4)
        self.body.pack(fill="both", expand=True, padx=28, pady=8)

    def _clear_body(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        self._answers, self._stai_cb, self._submit = {}, None, None

    def set_phase(self, key: str, *, center_only: bool, show_footer: bool = False) -> None:
        self._clear_body()
        title, sub = proto.participant_text(key)
        self.title.configure(text=title)
        self.sub.configure(text=sub)
        self.layout(center_only=center_only, show_footer=show_footer)
        self.key_gate.disarm()
        self.gate_button.configure(state="disabled")
        self.hint.configure(text="" if center_only else "请等待，当前阶段不接受继续按键。")

    def arm_gate(self, label: str, hint: str) -> None:
        self.layout(center_only=False, show_footer=True)
        self.gate_button.configure(state="normal", text=label)
        self.hint.configure(text=hint)
        self.key_gate.arm()
        self.win.lift()
        self.win.focus_set()

    def disarm_gate(self) -> None:
        self.key_gate.disarm()
        self.gate_button.configure(state="disabled")
        self.hint.configure(text="已确认，请松开按键。")

    # ---------------------------------------------------------------- STAI-S（20 题，题序每次打乱）
    STAI_PAGE_SIZE = 10

    def show_stai(self, kind: str, item_order: Sequence[int],
                  on_submit: Callable[[dict[int, int]], None]) -> None:
        """显示 STAI-S：按 item_order（标准题号的呈现顺序）分页，每页答完才能翻页，最后一页提交。

        题目前显示的是“呈现位置”编号（1–20），答案仍按标准题号返回，因此打乱不影响计分。
        """
        ids = [int(i) for i in item_order]
        if sorted(ids) != sorted(int(i["id"]) for i in proto.STAI_ITEMS):
            raise ValueError("问卷题序必须恰好包含 20 个标准题号各一次。")
        self.set_phase("STAI_PRE" if kind == "pre" else "STAI_POST", center_only=False)
        self._stai_cb = on_submit
        self._order, self._page = ids, 0
        self._texts = {int(i["id"]): i["text"] for i in proto.STAI_ITEMS}
        for item_id in ids:
            self._answers[item_id] = self.tk.IntVar(master=self.win, value=0)
        self._render_stai_page()

    def _page_ids(self) -> list[int]:
        size = self.STAI_PAGE_SIZE
        return self._order[self._page * size:(self._page + 1) * size]

    def _last_page(self) -> int:
        return (len(self._order) - 1) // self.STAI_PAGE_SIZE

    def _render_stai_page(self) -> None:
        tk = self.tk
        for child in self.body.winfo_children():
            child.destroy()
        scale_hint = "  ".join(f"{v}={label}" for v, label in proto.LIKERT_LABELS)
        tk.Label(self.body, text=f"{scale_hint}　（第 {self._page + 1}/{self._last_page() + 1} 页）",
                 bg=BG, fg="#93d5ff", font=(FONT, -16)).pack(pady=(0, 6))
        base = self._page * self.STAI_PAGE_SIZE
        for k, item_id in enumerate(self._page_ids(), 1):
            row = tk.Frame(self.body, bg=BG)
            row.pack(fill="x", pady=2)
            tk.Label(row, text=f"{base + k}. {self._texts[item_id]}", bg=BG, fg=FG, font=(FONT, -20),
                     width=26, anchor="w").pack(side="left")
            for v, _ in proto.LIKERT_LABELS:
                tk.Radiobutton(row, text=str(v), variable=self._answers[item_id], value=v, bg=BG, fg=FG,
                               selectcolor="#243247", activebackground=BG, activeforeground=FG, font=(FONT, -20),
                               indicatoron=False, width=4, pady=3, command=self._update_submit).pack(side="left", padx=4)
        nav = tk.Frame(self.body, bg=BG)
        nav.pack(pady=10)
        if self._page > 0:
            tk.Button(nav, text="上一页", font=(FONT, -20), padx=16, pady=6, command=self._prev_page).pack(side="left", padx=8)
        last = self._page == self._last_page()
        self._submit = tk.Button(nav, text="提交" if last else "下一页", font=(FONT, -22, "bold"), bg=ACCENT, fg="#ffffff",
                                 relief="flat", padx=24, pady=8, state="disabled",
                                 command=self._do_submit if last else self._next_page)
        self._submit.pack(side="left", padx=8)
        self._update_submit()

    def _prev_page(self) -> None:
        self._page = max(0, self._page - 1)
        self._render_stai_page()

    def _next_page(self) -> None:
        if self._page_done() and self._page < self._last_page():
            self._page += 1
            self._render_stai_page()

    def _page_done(self) -> bool:
        return all(self._answers[i].get() in range(1, proto.STAI_LEVELS + 1) for i in self._page_ids())

    def _update_submit(self) -> None:
        if self._submit is not None:
            self._submit.configure(state="normal" if self._page_done() else "disabled")

    def _do_submit(self) -> None:
        if not self._stai_cb or not all(v.get() in range(1, proto.STAI_LEVELS + 1) for v in self._answers.values()):
            return                                    # 有题没答完不提交（不补默认值）
        answers = {i: int(v.get()) for i, v in self._answers.items()}
        cb = self._stai_cb
        self._clear_body()
        self.title.configure(text="已提交")
        cb(answers)

    def fill_stai_for_test(self, answers: Mapping[int, int]) -> None:
        """测试专用：像受试者一样从第 1 页起逐页选择并提交（会真的走翻页逻辑）。"""
        self._page = 0
        self._render_stai_page()
        for page in range(self._last_page() + 1):
            for i in self._page_ids():
                self._answers[i].set(answers[i])
            self._update_submit()
            if page < self._last_page():
                self._next_page()
        self._do_submit()

    # ---------------------------------------------------------------- 揭示卡
    def show_reveal(self, text: str) -> None:
        self.set_phase("REST", center_only=False)
        self.title.configure(text="本轮揭示")
        self.sub.configure(text="")
        self.tk.Label(self.body, text=text, bg=BG, fg=FG, font=(FONT, -22), justify="left", anchor="w").pack(anchor="w")
        self.arm_gate("继续", "操作者按 空格 / 回车，或点击蓝色按钮继续。")
