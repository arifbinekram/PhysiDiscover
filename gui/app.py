"""The test window: one button runs every automated check of the project and shows the result.

Open it from the project folder:

    python -m gui.app            (or double-click Run_Tests.bat on Windows)

What it does: "Run all tests" runs Group 1's physics checks, Group 2's baseline tests and
Group 3's GP tests one after another (see `gui/runner.py` for the exact commands). Each group gets a
row with a coloured badge (WAITING, RUNNING, PASSED, FAILED, SKIPPED, STOPPED) and a one-line result;
the full output scrolls in the log below; the bar at the bottom gives the overall result.

Tkinter comes with Python, so the window needs no extra library. It changes no project file:
it only starts the same commands a person would type in a terminal.
"""

from __future__ import annotations  # allows "str | None" type hints on older Pythons too

import argparse  # command-line options (--autorun, --python)
import queue  # passes events from the background thread to the window safely
import sys  # exit codes and the import path
import time  # the running clock
from datetime import datetime  # date and time in the saved log's file name
from pathlib import Path  # file paths that work on Windows and Linux

if __package__ in (None, ""):  # started as "python gui/app.py" instead of "python -m gui.app"
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make "import gui" work anyway

try:
    import tkinter as tk  # the window toolkit that ships with Python
    from tkinter import filedialog, font as tkfont, messagebox, ttk  # file dialog, fonts, pop-ups, progress bar
    from tkinter.scrolledtext import ScrolledText  # text box with a scroll bar (the log)
except ImportError:  # this Python was installed without Tcl/Tk
    print("Tkinter is not available in this Python, so the test window cannot open.\n"
          "  Windows: run the Python installer again -> Modify -> tick 'tcl/tk and IDLE'.\n"
          "  Linux:   sudo apt install python3-tk\n"
          "Meanwhile the same checks run in the terminal with:  python -m gui.runner")
    sys.exit(1)

from gui.runner import (PROJECT_ROOT, CheckRunner, Step, Verdict,  # the logic, kept free of window code
                        checks_python, default_steps, format_seconds, overall)

# --- look -------------------------------------------------------------------------------------
# Dark background with light text. The status colours are the project's palette (no blue), the same
# greens, reds and ambers as the dark-style figures.
BG = "#15171c"  # window background
PANEL = "#1e2128"  # background of the group rows and the log
LINE = "#2c3039"  # thin separator lines
TEXT = "#e8e6e3"  # main text
MUTED = "#9aa0a8"  # secondary text
GREEN = "#16a372"  # passed
RED = "#c23a35"  # failed
AMBER = "#b88b00"  # running / stopped / skipped tests
STATUS = {  # badge text and colour for each state of a group
    "waiting": ("WAITING", "#3a3f4a"),
    "running": ("RUNNING", AMBER),
    "passed": ("PASSED", GREEN),
    "failed": ("FAILED", RED),
    "skipped": ("SKIPPED", "#3a3f4a"),
    "stopped": ("STOPPED", AMBER),
}


def pick_font(candidates: list[str], fallback: str) -> str:
    """The first installed font family from the list (Windows names first), else a Tk default."""
    installed = set(tkfont.families())  # every font family Tk can use on this computer
    return next((name for name in candidates if name in installed), fallback)


class TestWindow:
    """The whole window: header, buttons, one row per group, progress bar, log and result bar."""

    __test__ = False  # this is not a test case (stops pytest from trying to collect it)

    def __init__(self, root: tk.Tk, steps: list[Step], python: str):
        self.root = root  # the Tk main window
        self.steps = steps  # the groups' checks, in order (from gui.runner.default_steps)
        self.python = python  # shown in the header so a wrong interpreter is easy to spot
        self.events: queue.Queue = queue.Queue()  # events from the background thread
        self.runner: CheckRunner | None = None  # the current run (None before the first click)
        self.started = 0.0  # time.monotonic() when the current run began
        self.rows: dict[str, dict[str, tk.Label]] = {}  # step key -> its badge/summary/time labels
        self.current: Step | None = None  # the step that is running now

        sans = pick_font(["Segoe UI", "DejaVu Sans", "Helvetica"], "TkDefaultFont")  # normal text
        mono = pick_font(["Consolas", "DejaVu Sans Mono", "Menlo", "Courier New"], "TkFixedFont")  # the log
        self.f_title = (sans, 16, "bold")  # window heading
        self.f_text = (sans, 11)  # row text
        self.f_bold = (sans, 11, "bold")  # row titles and buttons
        self.f_small = (sans, 9)  # header details
        self.f_badge = (sans, 9, "bold")  # PASSED / FAILED badges
        self.f_mono = (mono, 10)  # log lines
        self.f_result = (sans, 14, "bold")  # the overall result

        root.title("PhysiDiscover — Test Runner")
        root.configure(bg=BG)
        scale = max(1.0, root.winfo_fpixels("1i") / 96)  # 1.0 at 100 % screen scaling, 1.25 at 125 % ...
        width = min(int(1000 * scale), root.winfo_screenwidth() - 40)  # roomy for pytest's long lines, but on screen
        height = min(int(700 * scale), root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(int(760 * scale), int(540 * scale))  # still readable when made smaller
        root.protocol("WM_DELETE_WINDOW", self.close)  # ask before closing while tests run
        self._build()
        root.after(100, self._poll)  # start reading events from the background thread

    # --- building the window --------------------------------------------------------------------

    def _build(self) -> None:
        """Create every part of the window, top to bottom."""
        head = tk.Frame(self.root, bg=BG)  # heading and project details
        head.pack(fill="x", padx=20, pady=(16, 6))
        tk.Label(head, text="PhysiDiscover — Test Runner", font=self.f_title, bg=BG, fg=TEXT).pack(anchor="w")
        tk.Label(head, text="Runs every automated check of the project: Group 1 (physics), Group 2 (baselines), "
                            "Group 3 (GP).", font=self.f_text, bg=BG, fg=MUTED).pack(anchor="w", pady=(2, 0))
        tk.Label(head, text=f"Project: {PROJECT_ROOT}", font=self.f_small, bg=BG, fg=MUTED).pack(anchor="w", pady=(6, 0))
        tk.Label(head, text=f"Python:  {self.python}", font=self.f_small, bg=BG, fg=MUTED).pack(anchor="w")

        bar = tk.Frame(self.root, bg=BG)  # the buttons
        bar.pack(fill="x", padx=20, pady=(10, 10))
        self.b_run = self._button(bar, "Run all tests", GREEN, self.run_all)  # the main button
        self.b_stop = self._button(bar, "Stop", RED, self.stop, state="disabled")  # only while running
        self.b_save = self._button(bar, "Save log", "#555b66", self.save_log, state="disabled")  # after a run
        self.clock = tk.Label(bar, text="", font=self.f_bold, bg=BG, fg=MUTED)  # elapsed time while running
        self.clock.pack(side="right")

        table = tk.Frame(self.root, bg=PANEL, highlightbackground=LINE, highlightthickness=1)  # one row per group
        table.pack(fill="x", padx=20)
        table.columnconfigure(2, weight=1)  # the result column takes the free width
        for i, step in enumerate(self.steps):
            badge = tk.Label(table, width=9, font=self.f_badge, fg="white", pady=3)  # coloured status badge
            badge.grid(row=i, column=0, padx=(12, 12), pady=8)
            tk.Label(table, text=step.title, font=self.f_bold, bg=PANEL, fg=TEXT, anchor="w",
                     width=36).grid(row=i, column=1, sticky="w")
            summary = tk.Label(table, text="", font=self.f_text, bg=PANEL, fg=MUTED, anchor="w")  # e.g. "42 passed"
            summary.grid(row=i, column=2, sticky="we", padx=(8, 8))
            took = tk.Label(table, text="", font=self.f_text, bg=PANEL, fg=MUTED, width=7, anchor="e")  # duration
            took.grid(row=i, column=3, padx=(0, 12))
            self.rows[step.key] = {"badge": badge, "summary": summary, "time": took}
            self._set_row(step.key, "waiting", "")

        style = ttk.Style(self.root)  # the progress bar is a themed widget
        style.theme_use("clam")  # the one built-in theme whose colours can be changed
        for name, colour in (("Run", AMBER), ("Pass", GREEN), ("Fail", RED)):  # bar colour: running, passed, failed
            style.configure(f"{name}.Horizontal.TProgressbar", troughcolor=PANEL, background=colour,
                            bordercolor=LINE, lightcolor=colour, darkcolor=colour)
        self.progress = ttk.Progressbar(self.root, style="Run.Horizontal.TProgressbar", mode="determinate",
                                        maximum=100)  # pytest's percentage of the running group
        self.progress.pack(fill="x", padx=20, pady=(10, 6))

        self.result = tk.Label(self.root, text="Not run yet", font=self.f_result, bg="#3a3f4a", fg="white",
                               anchor="w", padx=16, pady=10)  # the overall result bar
        self.result.pack(side="bottom", fill="x", padx=20, pady=(10, 16))  # packed before the log: always visible

        self.log = ScrolledText(self.root, font=self.f_mono, bg=PANEL, fg=TEXT, insertbackground=TEXT,
                                relief="flat", borderwidth=0, highlightthickness=1, highlightbackground=LINE,
                                wrap="none", state="disabled", height=12)  # read-only; wrap off keeps pytest lines intact
        self.log.pack(fill="both", expand=True, padx=20)  # takes all the height that is left
        self.log.vbar.configure(bg=LINE, troughcolor=PANEL, activebackground=MUTED, relief="flat",
                                highlightthickness=0, borderwidth=0)  # dark scroll bar (Windows keeps its own)
        self.log.tag_configure("head", foreground=TEXT, font=(self.f_mono[0], 10, "bold"))  # "$ command" lines
        self.log.tag_configure("pass", foreground="#3fcf98")  # lines with PASSED / "All checks passed"
        self.log.tag_configure("fail", foreground="#ff6b63")  # lines with FAILED / ERROR / Traceback
        self.log.tag_configure("skip", foreground="#e0b020")  # lines with SKIPPED
        self.log.tag_configure("dim", foreground=MUTED)  # everything else
        self._write("Press 'Run all tests'. The checks take about 1 minute on a fast computer, "
                    "3-4 minutes on an older laptop.\n", "dim")

    def _button(self, parent: tk.Frame, text: str, colour: str, command, state: str = "normal") -> tk.Button:
        """A flat, coloured button placed from left to right."""
        button = tk.Button(parent, text=text, command=command, font=self.f_bold, fg="white",
                           activeforeground="white", disabledforeground="#8b9099", relief="flat", borderwidth=0,
                           highlightthickness=0, padx=16, pady=6, cursor="hand2")
        button.colour = colour  # its colour when it can be clicked
        button.pack(side="left", padx=(0, 10))
        self._enable(button, state == "normal")
        return button

    @staticmethod
    def _enable(button: tk.Button, on: bool) -> None:
        """Make a button clickable (its own colour) or not (grey)."""
        colour = button.colour if on else "#2c3039"  # grey = cannot be clicked now
        button.configure(state="normal" if on else "disabled", bg=colour, activebackground=colour)

    # --- actions ------------------------------------------------------------------------------

    def run_all(self) -> None:
        """'Run all tests': reset the window and start every group's checks in the background."""
        if self.runner is not None and self.runner.running():  # already running: ignore a second click
            return
        for step in self.steps:
            self._set_row(step.key, "waiting", "")  # every row back to WAITING
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")  # empty log
        self.log.configure(state="disabled")
        self._set_result("Running…", AMBER)
        self.progress.stop()  # in case a moving bar is left from an earlier run
        self.progress.configure(mode="determinate", value=0, style="Run.Horizontal.TProgressbar")
        self._enable(self.b_run, False)
        self._enable(self.b_stop, True)
        self._enable(self.b_save, False)
        self.started = time.monotonic()
        self.runner = CheckRunner(self.steps, on_event=lambda kind, **data: self.events.put((kind, data)))
        self.runner.start()  # returns at once; events arrive through self.events

    def stop(self) -> None:
        """'Stop': end the running check; the remaining groups are not started."""
        if self.runner is not None:
            self.runner.stop()
            self._enable(self.b_stop, False)  # one click is enough
            self._write("\n[Stop pressed]\n", "fail")

    def save_log(self) -> None:
        """'Save log': write the whole log to a text file chosen by the user."""
        name = f"test_log_{datetime.now():%Y-%m-%d_%H%M}.txt"  # e.g. test_log_2026-12-23_2310.txt
        path = filedialog.asksaveasfilename(parent=self.root, title="Save the test log", initialfile=name,
                                            defaultextension=".txt", filetypes=[("Text file", "*.txt")])
        if path:  # empty when the user pressed Cancel
            Path(path).write_text(self.log.get("1.0", "end"), encoding="utf-8")
            self._write(f"\nLog saved to {path}\n", "dim")

    def close(self) -> None:
        """Closing the window: if checks are still running, ask first and stop them."""
        if self.runner is not None and self.runner.running():
            if not messagebox.askyesno("Tests are running", "Stop the tests and close the window?", parent=self.root):
                return  # the user changed their mind
            self.runner.stop()
        self.root.destroy()

    # --- events from the background thread ----------------------------------------------------

    def _poll(self) -> None:
        """Every 0.1 s: show whatever the background thread reported, and tick the clock."""
        try:
            while True:  # handle every waiting event, not just one
                kind, data = self.events.get_nowait()
                self._handle(kind, data)
        except queue.Empty:  # nothing more for now
            pass
        if self.runner is not None and self.runner.running():
            self.clock.configure(text=format_seconds(time.monotonic() - self.started))
        self.root.after(100, self._poll)  # check again soon

    def _handle(self, kind: str, data: dict) -> None:
        """Update the window for one event (see CheckRunner for the event list)."""
        if kind == "step_start":
            step = data["step"]
            self.current = step
            self._set_row(step.key, "running", "running…")
            if step.kind == "pytest":  # pytest prints its own percentage
                self.progress.stop()
                self.progress.configure(mode="determinate", value=0)
            else:  # test_rge.py has no percentage: a moving bar shows it is working
                self.progress.configure(mode="indeterminate")
                self.progress.start(12)
        elif kind == "line":
            self._write(data["text"] + "\n", self._tag_for(data["text"]))
        elif kind == "progress":
            self.progress.configure(value=data["percent"])
            self.rows[data["step"].key]["summary"].configure(text=f"running… {data['percent']}%")
        elif kind == "step_done":
            verdict: Verdict = data["verdict"]
            took = format_seconds(verdict.seconds) if verdict.seconds else ""
            self._set_row(data["step"].key, verdict.status, verdict.summary, took)
            self.progress.stop()
            self.progress.configure(mode="determinate", value=100 if verdict.status == "passed" else 0)
            self._write("\n", "dim")
        elif kind == "all_done":
            status, text = overall(data["verdicts"])
            colour = {"passed": GREEN, "failed": RED}.get(status, AMBER)
            label = {"passed": "ALL TESTS PASSED", "failed": "FAILED", "stopped": "STOPPED"}[status]
            self._set_result(f"{label}  ·  {text}  ·  {format_seconds(data['seconds'])}", colour)
            self.clock.configure(text=format_seconds(data["seconds"]))
            bar = {"passed": "Pass", "failed": "Fail"}.get(status, "Run")  # full bar in the result's colour
            self.progress.configure(value=100, style=f"{bar}.Horizontal.TProgressbar")
            self.b_run.configure(text="Run again")
            self._enable(self.b_run, True)
            self._enable(self.b_stop, False)
            self._enable(self.b_save, True)
            self.current = None

    # --- small helpers ------------------------------------------------------------------------

    def _set_row(self, key: str, status: str, summary: str, took: str = "") -> None:
        """Badge colour/text, result text and duration of one group's row."""
        word, colour = STATUS[status]
        row = self.rows[key]
        row["badge"].configure(text=word, bg=colour)
        text_colour = {"passed": "#3fcf98", "failed": "#ff6b63"}.get(status, MUTED)  # lighter twin of the badge colour
        row["summary"].configure(text=summary, fg=text_colour)
        row["time"].configure(text=took)

    def _set_result(self, text: str, colour: str) -> None:
        """The overall result bar at the bottom."""
        self.result.configure(text=text, bg=colour)

    def _write(self, text: str, tag: str) -> None:
        """Add text to the read-only log and scroll to the end."""
        self.log.configure(state="normal")
        self.log.insert("end", text, tag)
        self.log.configure(state="disabled")
        self.log.see("end")  # always show the newest line

    @staticmethod
    def _tag_for(line: str) -> str:
        """Colour of a log line: green for passes, red for failures, amber for skips."""
        if line.startswith("$ "):
            return "head"
        if line.startswith("Hint: "):  # advice from the runner, e.g. how to install a missing library
            return "skip"
        upper = line.upper()
        if " FAILED" in upper or upper.startswith("FAILED") or " ERROR" in upper or upper.startswith("ERROR") \
                or "TRACEBACK" in upper or "MODULENOTFOUNDERROR" in upper:
            return "fail"
        if " SKIPPED" in upper or upper.startswith("SKIPPED"):
            return "skip"
        if " PASSED" in upper or upper.startswith("PASSED") or "ALL CHECKS PASSED" in upper:
            return "pass"
        return "dim"


def enable_sharp_text() -> None:
    """Windows: tell the system this window handles screen scaling, so text is sharp, not blurry."""
    if sys.platform == "win32":
        try:
            import ctypes  # access to Windows system calls
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # 1 = sharp text at the screen's scaling
        except Exception:  # older Windows versions: blurry but working
            pass


def main(argv: list[str] | None = None) -> int:
    """Open the window. Options: --autorun (start at once), --python PATH (Python that runs the checks)."""
    parser = argparse.ArgumentParser(description="PhysiDiscover test window.")
    parser.add_argument("--autorun", action="store_true", help="start the checks as soon as the window opens")
    parser.add_argument("--python", help="Python that runs the checks (default: the one running this window)")
    args = parser.parse_args(argv)

    enable_sharp_text()
    python = checks_python(args.python)  # normally the project's .venv Python
    root = tk.Tk()
    window = TestWindow(root, default_steps(python), python)
    if args.autorun:
        root.after(400, window.run_all)  # a short pause so the window is drawn first
    root.mainloop()  # runs until the window is closed
    return 0


if __name__ == "__main__":
    sys.exit(main())
