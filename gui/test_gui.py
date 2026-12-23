"""Tests for the test window's logic (`gui/runner.py`); no window is opened.

Run them with:  pytest gui -q
(They are kept out of the main suite on purpose: `pytest -q` still runs exactly the project's tests.)
"""

import sys  # the Python that runs these tests, reused for small fake checks
import threading  # waits for an event from the background thread
import time  # measures how quickly Stop works

from gui.runner import (CheckRunner, Step, Verdict, checks_python, default_steps, format_seconds, overall,
                        read_pytest, read_rge)

RGE_OK = "\n".join([f"{i}. check number {i}: ok" for i in range(1, 10)] + ["", "All checks passed."])  # like test_rge.py


# --- reading Group 1's output -----------------------------------------------------------------

def test_rge_success_counts_the_checks():
    verdict = read_rge(RGE_OK, 0)
    assert (verdict.status, verdict.summary, verdict.counts) == ("passed", "9/9 checks passed", {"passed": 9})


def test_rge_failure_is_failed():
    output = "1. first: ok\n2. second\nTraceback (most recent call last):\nAssertionError"  # stopped at check 2
    assert read_rge(output, 1).status == "failed"


def test_rge_success_message_needs_a_clean_exit():
    assert read_rge(RGE_OK, 1).status == "failed"  # printed the message but crashed afterwards


def test_rge_missing_library_gives_a_hint():
    verdict = read_rge("Traceback ...\nModuleNotFoundError: No module named 'scipy'", 1)
    assert (verdict.status, verdict.summary) == ("failed", "missing library: scipy")
    assert "pip install -r requirements.txt" in verdict.hint


# --- reading pytest's output ------------------------------------------------------------------

def test_pytest_all_passed_with_a_skip():
    verdict = read_pytest("...\n================ 41 passed, 1 skipped in 171.21s (0:02:51) ================", 0)
    assert verdict.status == "passed"
    assert verdict.summary == "41 passed, 1 skipped"
    assert verdict.counts == {"passed": 41, "skipped": 1}


def test_pytest_failures_are_counted():
    verdict = read_pytest("FAILED tests/test_x.py::test_a\n== 1 failed, 40 passed, 1 skipped in 3.2s ==", 1)
    assert verdict.status == "failed"
    assert verdict.summary == "40 passed, 1 failed, 1 skipped"


def test_pytest_collection_error():
    verdict = read_pytest("ERROR tests/test_x.py\n!!! Interrupted: 1 error during collection !!!\n== 1 error in 0.5s ==", 2)
    assert verdict.status == "failed" and verdict.summary == "1 error"


def test_pytest_warnings_are_shown_but_do_not_fail():
    verdict = read_pytest("== 41 passed, 1 skipped, 24 warnings in 171.21s ==", 0)
    assert verdict.status == "passed" and verdict.summary == "41 passed, 1 skipped (24 warnings)"


def test_pytest_no_tests_found():
    assert read_pytest("== no tests ran in 0.01s ==", 5).summary == "no tests were found"


def test_pytest_not_installed_gives_a_hint():
    verdict = read_pytest("/usr/bin/python3: No module named pytest", 1)  # what "python -m pytest" prints then
    assert (verdict.status, verdict.summary) == ("failed", "missing library: pytest")


# --- combining and formatting -----------------------------------------------------------------

def test_overall_all_passed():
    verdicts = [Verdict("passed", "", {"passed": 9}), Verdict("passed", "", {"passed": 41, "skipped": 1}),
                Verdict("passed", "", {"passed": 9})]
    assert overall(verdicts) == ("passed", "59 passed, 1 skipped")


def test_overall_one_failure_fails_the_run():
    verdicts = [Verdict("passed", "", {"passed": 9}), Verdict("failed", "", {"failed": 1})]
    assert overall(verdicts) == ("failed", "1 of 2 groups failed")


def test_overall_skipped_groups_are_left_out():
    verdicts = [Verdict("passed", "", {"passed": 9}), Verdict("skipped", "not in this copy")]
    assert overall(verdicts)[0] == "passed"
    assert overall([Verdict("skipped", "")])[0] == "failed"  # nothing ran at all


def test_format_seconds():
    assert [format_seconds(s) for s in (0, 8.4, 59.6, 174, 3725)] == ["0 s", "8 s", "1:00", "2:54", "62:05"]


def test_windowless_python_is_swapped(tmp_path):
    (tmp_path / "pythonw.exe").write_text("")  # stand-ins for the two Windows programs
    (tmp_path / "python.exe").write_text("")
    assert checks_python(str(tmp_path / "pythonw.exe")) == str(tmp_path / "python.exe")
    assert checks_python(str(tmp_path / "python.exe")) == str(tmp_path / "python.exe")


def test_default_steps_cover_the_three_groups():
    steps = default_steps(sys.executable)
    assert [s.key for s in steps] == ["group1", "group2", "group3"]
    assert steps[0].args[1:] == ["-u", "test_rge.py"]
    assert "--ignore=tests/test_gp_plugin.py" in steps[1].args  # Group 2 = every test file except GP's
    assert "tests/test_gp_plugin.py" in steps[2].args and "-p" in steps[2].args  # pytest cache turned off


# --- running (with small fake checks instead of the real ones) --------------------------------

def _fake(key, kind, code, needs=None):
    """A step that runs a short Python snippet instead of a real check."""
    return Step(key, key, [sys.executable, "-c", code], kind, needs=needs or [])


def test_runner_runs_steps_in_order_and_reads_them(tmp_path):
    events = []  # (event name, data) in the order they arrive
    steps = [
        _fake("g1", "rge", "print('1. a: ok'); print('2. b: ok'); print(); print('All checks passed.')"),
        _fake("g2", "pytest", "print('t.py::a PASSED [ 50%]'); print('t.py::b PASSED [100%]'); "
                              "print('== 2 passed in 0.01s ==')"),
        _fake("g3", "pytest", "print('never runs')", needs=["tests/test_gp_plugin.py"]),  # file not in tmp_path
        _fake("g4", "rge", "print('Lotka–Volterra α ok'); print('All checks passed.')"),  # non-ASCII output
    ]
    runner = CheckRunner(steps, root=tmp_path, on_event=lambda kind, **data: events.append((kind, data)))
    verdicts = runner.run()
    assert [v.status for v in verdicts] == ["passed", "passed", "skipped", "passed"]
    assert runner.verdicts["g1"].summary == "2/2 checks passed"
    assert runner.verdicts["g2"].summary == "2 passed"
    assert [d["percent"] for k, d in events if k == "progress"] == [50, 100]  # pytest's percentages
    assert any(k == "line" and "Lotka–Volterra α" in d["text"] for k, d in events)  # text arrives intact
    assert events[-1][0] == "all_done" and events[-1][1]["stopped"] is False


def test_failing_command_is_reported(tmp_path):
    runner = CheckRunner([_fake("g1", "rge", "raise SystemExit(3)")], root=tmp_path)
    assert runner.run()[0].status == "failed"


def test_stop_ends_the_running_step_and_skips_the_rest(tmp_path):
    started = threading.Event()  # set when the slow step has printed its first line

    def on_event(kind, **data):
        if kind == "line" and data["text"] == "working":
            started.set()

    steps = [_fake("slow", "rge", "import time; print('working', flush=True); time.sleep(60)"),
             _fake("next", "rge", "print('All checks passed.')")]
    runner = CheckRunner(steps, root=tmp_path, on_event=on_event)
    began = time.monotonic()
    runner.start()  # background thread, like the window
    assert started.wait(20)  # the slow step is running
    runner.stop()
    runner._thread.join(20)  # the run ends soon after Stop
    assert not runner.running()
    assert time.monotonic() - began < 20  # far less than the 60 s sleep
    assert [runner.verdicts[k].status for k in ("slow", "next")] == ["stopped", "stopped"]
