"""Actual Tk geometry checks; no network, raw EEG, or desktop screenshots."""
from pathlib import Path
import sys
import time
import json
import tempfile
import subprocess
import tkinter as tk
from tkinter import ttk
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import EEG_Gait_Preparation as gui


def descendants(widget):
    children = widget.winfo_children()
    return children + [item for child in children for item in descendants(child)]


class NoWorker:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass


class _GuiGeometryCase(unittest.TestCase):
    # Each real Tk lifecycle runs in a fresh interpreter, as the installed
    # application does. Do not collect this implementation class directly.
    __test__ = False

    def setUp(self):
        self.app = gui.create_app(hidden=True)
        self.app.attributes("-alpha", 0.0)
        self.app.geometry("800x600+0+0")
        self.app.deiconify()
        self.settle()

    def settle(self):
        for _ in range(5):
            self.app.update()
            time.sleep(.02)

    def tearDown(self):
        for timer in self.app.tk.call("after", "info"):
            self.app.after_cancel(timer)
        self.app.destroy()

    def test_small_window_configuration_has_vertical_scroll_and_accessible_controls(self):
        self.app.gait_panel.notebook.select(1);self.settle()
        widgets = descendants(self.app)
        canvas = next(w for w in widgets if isinstance(w, tk.Canvas))
        self.assertTrue(canvas.cget("yscrollcommand"))
        self.assertGreater(canvas.bbox("all")[3], 0)
        config = canvas.winfo_children()[0]
        for widget in config.winfo_children():
            if isinstance(widget, (ttk.Entry, ttk.Checkbutton, ttk.Radiobutton)):
                with self.subTest(text=widget.cget("text") if "text" in widget.keys() else "entry"):
                    self.assertLessEqual(widget.winfo_x() + widget.winfo_width(), canvas.winfo_width() + 1,
                                         "配置控件右侧被裁切，竖滚动条不能解决横向裁切")
        for text in ("停止并保存", "1. 35秒质控", "2. 开始任务"):
            button = next(w for w in widgets if isinstance(w, ttk.Button) and w.cget("text") == text)
            self.assertLess(button.winfo_rooty() + button.winfo_height(), self.app.winfo_rooty() + self.app.winfo_height() + 1)

    def test_instructions_are_separate_scrollable_text_not_overlay(self):
        notebook = next(w for w in descendants(self.app) if isinstance(w, ttk.Notebook))
        notebook.select(2)
        self.settle()
        guide = self.app.nametowidget(notebook.tabs()[2])
        body = next(w for w in descendants(guide) if isinstance(w, tk.Text))
        self.assertEqual(str(body.cget("state")), "disabled")
        self.assertEqual(body.cget("wrap"), "word")
        self.assertTrue(body.cget("yscrollcommand"))
        self.assertIn("目标", body.get("1.0", "end"))
        self.assertGreater(body.winfo_height(), 100)

    def test_participant_title_and_instruction_do_not_overlap(self):
        button = next(w for w in descendants(self.app) if isinstance(w, ttk.Button) and w.cget("text") == "全屏任务教学（不采集）")
        with mock.patch.object(gui.threading, "Thread", NoWorker):
            button.invoke()
        screen = next(w for w in self.app.winfo_children() if isinstance(w, tk.Toplevel))
        screen.attributes("-alpha", 0.0)
        screen.geometry("800x600+0+0")
        title = self.app.gait_panel.run_state["title"]
        body = self.app.gait_panel.run_state["sub"]
        for phase in ("STAND_READY", "CUE", "PREPARATION", "GO", "RECOVERY", "SEATED_REST"):
            heading, subtitle = gui.participant_text(phase, {"label": "prepare_step"}, "right")
            title.configure(text=heading)
            body.configure(text=subtitle)
            self.settle()
            with self.subTest(phase=phase):
                self.assertLessEqual(title.winfo_rooty() + title.winfo_height(), body.winfo_rooty())
                self.assertLessEqual(body.winfo_reqheight(), body.winfo_height())
                self.assertLessEqual(title.winfo_reqwidth(), title.winfo_width())
        for width,height in [(800,600),(1024,576),(1366,768),(640,480)]:
            screen.geometry(f'{width}x{height}+0+0')
            for heading,subtitle in gui.teaching_pages('right'):
                title.configure(text=heading);body.configure(text=subtitle);self.settle()
                with self.subTest(size=(width,height),page=heading):
                    self.assertLessEqual(body.winfo_reqheight(),body.winfo_height())
                    self.assertLessEqual(title.winfo_rooty()+title.winfo_height(),body.winfo_rooty())
                    footer=self.app.gait_panel.run_state['footer']
                    self.assertLessEqual(body.winfo_rooty()+body.winfo_height(),footer.winfo_rooty())

    def test_crossday_can_collect_sessions_from_different_folders_without_duplicates(self):
        button = next(w for w in descendants(self.app) if isinstance(w, ttk.Button) and w.cget("text") == "5. 跨日模型比较")
        button.invoke()
        win = next(w for w in self.app.winfo_children() if isinstance(w, tk.Toplevel))
        win.attributes("-alpha", 0.0)
        self.settle()
        listing = next(w for w in descendants(win) if isinstance(w, tk.Listbox))
        all_button = next(w for w in descendants(win) if isinstance(w, ttk.Button) and w.cget("text") == "读取结果总目录")
        with tempfile.TemporaryDirectory() as td:
            for i in range(3):
                folder = Path(td) / f"SESSION_{i}"
                folder.mkdir()
                (folder / "protocol.json").write_text(json.dumps({"task": "GAIT", "mode": "formal", "subject_id": "P001",
                    "date": f"2026-11-0{i+1}", "purpose": "development" if i < 2 else "validation"}), encoding="utf-8")
            with mock.patch("tkinter.filedialog.askdirectory", return_value=td):
                all_button.invoke()
                all_button.invoke()
            self.assertEqual(listing.size(), 3)
            self.assertIn("2026-11-01", listing.get(0))
            self.assertIn("2026-11-03", listing.get(2))
            listing.selection_set(1)
            remove = next(w for w in descendants(win) if isinstance(w, ttk.Button) and w.cget("text") == "移除选中")
            remove.invoke()
            self.assertEqual(listing.size(), 2)


CASES = (
    "test_small_window_configuration_has_vertical_scroll_and_accessible_controls",
    "test_instructions_are_separate_scrollable_text_not_overlay",
    "test_participant_title_and_instruction_do_not_overlap",
    "test_crossday_can_collect_sessions_from_different_folders_without_duplicates",
)


class GuiGeometryTests(unittest.TestCase):
    """A failed child, timeout, or failed assertion remains a failing test."""

    def _run_case(self, case):
        completed = subprocess.run(
            [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--case", case],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.assertEqual(completed.returncode, 0,
                         f"Independent GUI case failed: {case}\n"
                         f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}")


def _wrapper(case):
    def check(self):
        self._run_case(case)
    check.__name__ = case
    return check


for _case in CASES:
    setattr(GuiGeometryTests, _case, _wrapper(_case))


def load_tests(loader, tests, pattern):
    # unittest discovery also sees private TestCase subclasses; explicitly
    # expose only subprocess wrappers. pytest respects __test__ above.
    return loader.loadTestsFromTestCase(GuiGeometryTests)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--case":
        if sys.argv[2] not in CASES:
            raise SystemExit("Unknown GUI case")
        suite = unittest.TestSuite([_GuiGeometryCase(sys.argv[2])])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    unittest.main()
