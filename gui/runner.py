"""Runs every automated check of the project, one group at a time, and reads the results.

WHY THIS FILE EXISTS
--------------------
Three groups wrote code, and each has its own automated checks:

    Group 1 (physics and data)   python test_rge.py                    9 physics checks
    Group 2 (baselines)          pytest tests  (without the GP file)   42 tests
    Group 3 (GP)                 pytest tests/test_gp_plugin.py        9 tests

This module starts each one as its own process, with exactly the command a person would type,
streams the output line by line and turns it into a short verdict ("42 passed", "9/9 checks
passed"). It contains no window code, so it can be tested on its own and also used in a terminal:

    python -m gui.runner      # the same checks as the window, printed in the terminal

The window (`gui/app.py`) is only a front end for this module. The checks only read the project:
pytest runs with its cache turned off, no Python cache files are written, and the tests themselves
work in temporary folders.
"""

from __future__ import annotations  # allows "str | None" type hints on older Pythons too

import argparse  # command-line options of the terminal mode
import os  # environment variables and the operating-system name
import re  # regular expressions that read the test output
import subprocess  # starts each check as a separate process
import sys  # the Python that is running this code
import threading  # runs the checks in the background so the window stays responsive
import time  # measures how long each check takes
from dataclasses import dataclass, field  # small record classes (Step, Verdict)
from pathlib import Path  # file paths that work on Windows and Linux
from typing import Callable  # type hint for the event callback

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # the folder with test_rge.py, tests/, models/ ...
GP_TEST_FILE = "tests/test_gp_plugin.py"  # Group 3's test file, relative to the project folder
PYTEST_OPTIONS = ["-v", "-rs", "-p", "no:cacheprovider", "--color=no"]  # one line per test, skip reasons, no cache folder, plain text


@dataclass
class Step:
    """One group's checks: a title for the window, the command, and which reader understands its output."""

    key: str  # short id used by the window, e.g. "group1"
    title: str  # shown in the window, e.g. "Group 1 · Physics checks (test_rge.py)"
    args: list[str]  # the command, e.g. [python, "-u", "test_rge.py"]
    kind: str  # "rge" or "pytest": selects the function that reads the output
    needs: list[str] = field(default_factory=list)  # files that must exist; if one is missing the step is skipped


@dataclass
class Verdict:
    """The outcome of one step."""

    status: str  # "passed", "failed", "skipped" (its files are not in this copy) or "stopped"
    summary: str  # one line for the window, e.g. "41 passed, 1 skipped"
    counts: dict[str, int] = field(default_factory=dict)  # e.g. {"passed": 41, "skipped": 1}
    seconds: float = 0.0  # how long the step took
    hint: str = ""  # advice for the log when the cause is known (e.g. a missing library)


def checks_python(executable: str | None = None) -> str:
    """The Python that runs the checks: the one given, else the one running this code.

    On Windows, pythonw.exe (the windowless Python) is swapped for the python.exe next to it,
    because the window needs to read the checks' printed output.
    """
    exe = Path(executable or sys.executable)  # the requested Python, or this one
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():  # windowless Python on Windows
        exe = exe.with_name("python.exe")  # use its console twin instead
    return str(exe)


def default_steps(python: str | None = None) -> list[Step]:
    """The three groups' checks, in the order they run."""
    py = checks_python(python)  # every step uses the same Python (normally the project's .venv)
    return [
        Step("group1", "Group 1 · Physics checks (test_rge.py)",
             [py, "-u", "test_rge.py"], "rge", needs=["test_rge.py"]),  # Group 1's 9 physics checks
        Step("group2", "Group 2 · Baseline tests (pytest)",
             [py, "-u", "-m", "pytest", "tests", f"--ignore={GP_TEST_FILE}", *PYTEST_OPTIONS], "pytest",
             needs=["tests"]),  # every test file except the GP one
        Step("group3", "Group 3 · GP tests (pytest)",
             [py, "-u", "-m", "pytest", GP_TEST_FILE, *PYTEST_OPTIONS], "pytest",
             needs=[GP_TEST_FILE]),  # only the GP file; skipped in copies without GP
    ]


# --- reading the output -----------------------------------------------------------------------

_MISSING_MODULE = re.compile(r"No module named '?([A-Za-z0-9_.]+)'?")  # a library is not installed (both message forms)
_RGE_CHECK = re.compile(r"^\s*(\d+)\.\s")  # test_rge.py numbers its checks: "3. beta functions ...: ok"
_PYTEST_SUMMARY = re.compile(r"\bin [\d.]+s\b")  # pytest's last line ends like "... 1 skipped in 12.34s"
_PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected|warnings?)\b")  # "41 passed"
_PYTEST_PERCENT = re.compile(r"\[\s*(\d{1,3})%\]\s*$")  # progress at the end of each verbose line: "[ 45%]"
_SHOWN = ("passed", "failed", "errors", "skipped", "xfailed", "xpassed")  # counts shown in the summary, in this order


def _missing_library(output: str) -> str | None:
    """The name of a library the output says is missing (e.g. "numpy"), else None."""
    found = _MISSING_MODULE.search(output)  # the first "No module named ..." message
    return found.group(1) if found else None


def _missing_verdict(name: str) -> Verdict:
    """Verdict for a check that could not run because a library is not installed in this Python."""
    hint = (f"Hint: this Python has no '{name}'. Use the project's .venv (double-click Run_Tests.bat, or "
            f"activate .venv before 'python -m gui.app'), or install the libraries: pip install -r requirements.txt")
    return Verdict("failed", f"missing library: {name}", {"failed": 1}, hint=hint)


def read_rge(output: str, returncode: int) -> Verdict:
    """Verdict for Group 1's `python test_rge.py` (prints numbered checks, then "All checks passed.")."""
    numbers = [int(m.group(1)) for line in output.splitlines() if (m := _RGE_CHECK.match(line))]  # check numbers seen
    total = max(numbers, default=0)  # the last check that printed its line
    if returncode == 0 and "All checks passed." in output:  # the script's own success message and a clean exit
        text = f"{total}/{total} checks passed" if total else "all checks passed"
        return Verdict("passed", text, {"passed": total or 1})
    missing = _missing_library(output)  # the most common cause on a new computer
    if missing:
        return _missing_verdict(missing)
    return Verdict("failed", "a physics check failed, see the log", {"failed": 1})


def read_pytest(output: str, returncode: int) -> Verdict:
    """Verdict for a pytest run, from its exit code and its last summary line."""
    lines = output.splitlines()  # the whole printed output, line by line
    summary = next((line for line in reversed(lines) if _PYTEST_SUMMARY.search(line)), "")  # pytest's final line
    counts: dict[str, int] = {}  # e.g. {"passed": 41, "skipped": 1}
    for number, word in _PYTEST_COUNT.findall(summary):  # every "<number> <word>" pair on that line
        word = {"error": "errors", "warning": "warnings"}.get(word, word)  # one spelling per kind
        counts[word] = counts.get(word, 0) + int(number)
    text = ", ".join(f"{counts[k]} {'error' if k == 'errors' and counts[k] == 1 else k}"
                     for k in _SHOWN if counts.get(k)) or "no tests ran"  # e.g. "41 passed, 1 skipped"
    if counts.get("warnings"):  # warnings do not fail a run, but they are worth seeing
        text += f" ({counts['warnings']} warnings)"
    clean = not counts.get("failed") and not counts.get("errors")  # nothing failed and nothing crashed
    if returncode == 0 and counts.get("passed", 0) > 0 and clean:  # pytest's exit code 0 = everything passed
        return Verdict("passed", text, counts)
    if returncode == 5:  # pytest's exit code 5 = it found no tests at all
        return Verdict("failed", "no tests were found", counts)
    missing = _missing_library(output)  # e.g. pytest or torch not installed
    if missing and not counts:  # pytest could not even start
        return _missing_verdict(missing)
    return Verdict("failed", text if counts else "pytest could not run, see the log", counts or {"failed": 1})


READERS: dict[str, Callable[[str, int], Verdict]] = {"rge": read_rge, "pytest": read_pytest}  # Step.kind -> reader


def overall(verdicts: list[Verdict]) -> tuple[str, str]:
    """Combine the steps' verdicts into one result for the footer: (status, text)."""
    ran = [v for v in verdicts if v.status != "skipped"]  # steps that actually ran
    passed = sum(v.counts.get("passed", 0) for v in ran)  # checks + tests that passed
    skipped = sum(v.counts.get("skipped", 0) for v in ran)  # tests that pytest skipped (e.g. no LaTeX)
    tail = f"{passed} passed" + (f", {skipped} skipped" if skipped else "")  # e.g. "59 passed, 1 skipped"
    failed = [v for v in ran if v.status == "failed"]  # steps with a problem
    if failed:
        return "failed", f"{len(failed)} of {len(ran)} groups failed"
    if any(v.status == "stopped" for v in ran):  # the user pressed Stop
        return "stopped", "stopped before the end"
    if not ran:  # nothing could run (wrong folder?)
        return "failed", "nothing to run: is this the project folder?"
    return "passed", tail  # the window adds "ALL TESTS PASSED" in front


def format_seconds(seconds: float) -> str:
    """Short duration for the window: '8 s' below a minute, '2:54' (minutes:seconds) above."""
    seconds = max(0, int(round(seconds)))  # whole seconds, never negative
    return f"{seconds} s" if seconds < 60 else f"{seconds // 60}:{seconds % 60:02d}"


# --- running ----------------------------------------------------------------------------------

class CheckRunner:
    """Runs the steps one after another and reports what happens through a callback.

    The callback gets an event name and data:
        ("step_start", step=...)            a step begins
        ("line", step=..., text=...)        one printed line
        ("progress", step=..., percent=...) pytest's percentage, when it prints one
        ("step_done", step=..., verdict=...)
        ("all_done", verdicts=[...], seconds=..., stopped=...)
    The window calls `start()`, which runs everything in a background thread, so the callback is
    called from that thread (the window passes the events on through a queue).
    """

    def __init__(self, steps: list[Step], root: Path = PROJECT_ROOT,
                 on_event: Callable[..., None] | None = None):
        self.steps = steps  # what to run, in order
        self.root = Path(root)  # every command runs inside the project folder
        self.on_event = on_event or (lambda kind, **data: None)  # where events go (nowhere by default)
        self.verdicts: dict[str, Verdict] = {}  # step key -> verdict, filled while running
        self._proc: subprocess.Popen | None = None  # the process that is running right now
        self._stop = threading.Event()  # set by stop(); checked between and after steps
        self._thread: threading.Thread | None = None  # the background thread used by start()

    def start(self) -> None:
        """Run all steps in a background thread (returns at once)."""
        self._stop.clear()  # a new run is not stopped
        self._thread = threading.Thread(target=self.run, daemon=True)  # daemon: does not keep Python alive on exit
        self._thread.start()

    def running(self) -> bool:
        """True while the background thread is still working."""
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        """Ask the run to stop: ends the current process and skips the steps after it."""
        self._stop.set()  # later steps will not start
        proc = self._proc  # read once: the background thread may clear it at any moment
        if proc is not None and proc.poll() is None:  # a check is running right now
            proc.terminate()  # end it (the step is reported as "stopped")

    def run(self) -> list[Verdict]:
        """Run every step now and wait for the end (used by start() and by the terminal mode)."""
        began = time.monotonic()  # start of the whole run
        self.verdicts = {}
        for step in self.steps:
            missing = [p for p in step.needs if not (self.root / p).exists()]  # files this step needs
            if self._stop.is_set():  # Stop was pressed earlier: do not start this step
                verdict = Verdict("stopped", "not run (stopped)")
            elif missing:  # e.g. an older copy of the project without the GP tests
                verdict = Verdict("skipped", "not in this copy: " + ", ".join(missing))
            else:
                self._emit("step_start", step=step)
                verdict = self._run_one(step)
            self.verdicts[step.key] = verdict
            self._emit("step_done", step=step, verdict=verdict)
        verdicts = list(self.verdicts.values())  # in the order the steps ran
        self._emit("all_done", verdicts=verdicts, seconds=time.monotonic() - began, stopped=self._stop.is_set())
        return verdicts

    def _emit(self, kind: str, **data) -> None:
        """Send one event to the callback."""
        self.on_event(kind, **data)

    def _run_one(self, step: Step) -> Verdict:
        """Start one step's command, stream its output, and read the verdict from it."""
        env = dict(os.environ, PYTHONUNBUFFERED="1",  # print each line at once (live log)
                   PYTHONDONTWRITEBYTECODE="1",  # no __pycache__ folders appear in the project
                   PYTHONIOENCODING="utf-8", PYTHONUTF8="1",  # same text encoding on every computer (Windows!)
                   MPLBACKEND="Agg")  # figures are drawn to files, never to a window
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # Windows: no extra black console window per check
        shown = " ".join(["python", *step.args[1:]])  # the command as a person would type it
        self._emit("line", step=step, text=f"$ {shown}")
        began = time.monotonic()
        try:
            self._proc = subprocess.Popen(step.args, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,  # errors into the same log
                                          creationflags=flags)
        except OSError as error:  # e.g. the Python path is wrong
            return Verdict("failed", f"could not start: {error}", {"failed": 1})
        lines: list[str] = []  # everything the step printed
        assert self._proc.stdout is not None  # stdout is a pipe (set above)
        for raw in self._proc.stdout:  # one printed line at a time, as soon as it appears
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")  # bytes -> text, never crashes
            lines.append(text)
            self._emit("line", step=step, text=text)
            percent = _PYTEST_PERCENT.search(text)  # pytest's progress, e.g. "[ 45%]"
            if percent:
                self._emit("progress", step=step, percent=int(percent.group(1)))
        returncode = self._proc.wait()  # the exit code: 0 = success
        self._proc.stdout.close()
        self._proc = None  # nothing is running now
        seconds = time.monotonic() - began
        if self._stop.is_set():  # the process ended because Stop was pressed
            return Verdict("stopped", "stopped by the user", seconds=seconds)
        verdict = READERS[step.kind]("\n".join(lines), returncode)  # e.g. read_pytest(...)
        verdict.seconds = seconds
        if verdict.hint:  # a known cause: say what to do, right below the error in the log
            self._emit("line", step=step, text=verdict.hint)
        return verdict


# --- terminal mode ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """`python -m gui.runner`: run all checks in the terminal and print a summary (exit code 0 = all passed)."""
    parser = argparse.ArgumentParser(description="Run all PhysiDiscover checks (Groups 1-3) in the terminal.")
    parser.add_argument("--python", help="Python that runs the checks (default: the one running this command)")
    args = parser.parse_args(argv)

    def show(kind: str, **data) -> None:  # print the events as they happen
        if kind == "step_start":
            print(f"\n=== {data['step'].title} ===", flush=True)
        elif kind == "line":
            print(data["text"], flush=True)

    runner = CheckRunner(default_steps(args.python), on_event=show)
    verdicts = runner.run()  # blocks until every step has finished
    print("\n" + "=" * 70)
    for step in runner.steps:  # one summary line per group
        v = runner.verdicts[step.key]
        print(f"{v.status.upper():8}  {step.title:44}  {v.summary}  ({format_seconds(v.seconds)})")
    status, text = overall(verdicts)
    print(f"\nRESULT: {status.upper()}: {text}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
