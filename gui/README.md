# Test window (GUI)

One button runs every automated check of the project and shows the result.

## Open it

| How | Command |
|---|---|
| Windows | Double-click `Run_Tests.bat` in the project folder (it uses `.venv` when it exists). |
| Any system | In the project folder, with the virtual environment active: `python -m gui.app` |
| Start the checks at once | `python -m gui.app --autorun` |
| Terminal only, no window | `python -m gui.runner` (the same checks, printed) |

## What "Run all tests" runs

| Row | Command | Count |
|---|---|---|
| Group 1 · Physics checks | `python test_rge.py` | 9 checks |
| Group 2 · Baseline tests | `pytest tests --ignore=tests/test_gp_plugin.py` | 42 tests |
| Group 3 · GP tests | `pytest tests/test_gp_plugin.py` | 9 tests |

Groups 4–6 work in notebooks and `experiments/group5.py` and have no automated tests of their own.
All checks take about 1 minute on a fast computer and 3–4 minutes on an older laptop. They only read
the project: pytest's cache is off, no Python cache files are written, and the tests work in temporary
folders.

## Reading the window

- Each group has a badge: WAITING, RUNNING, PASSED, FAILED, SKIPPED (its files are not in this copy)
  or STOPPED, and a one-line result such as `42 passed`. Without LaTeX, Group 2 shows
  `41 passed, 1 skipped`: the skipped test only compiles the LaTeX table.
- The log shows the full output: passed tests in green, failures in red, skips and hints in amber.
- The bar at the bottom gives the overall result. **Save log** writes the whole log to a text file.
- **Stop** ends the running group; the groups after it are not started.

## Problems

| Message | Fix |
|---|---|
| `Tkinter is not available in this Python` | Windows: run the Python installer again → Modify → tick "tcl/tk and IDLE". Linux: `sudo apt install python3-tk`. Meanwhile `python -m gui.runner` runs the same checks. |
| A row says `missing library: ...` | The window runs with a Python that lacks the project's libraries. Use `Run_Tests.bat`, or activate `.venv` first; or run `pip install -r requirements.txt`. |
| `No .venv folder here` in the black window | Create the virtual environment as in `HOW_TO_RUN.md`. |
| A row says FAILED | Read the red lines in the log; **Save log** and share the file. |

## Files

| File | What it is |
|---|---|
| `gui/runner.py` | Runs the checks and reads their output; no window code (also the terminal mode). |
| `gui/app.py` | The window, built with Tkinter (part of Python, nothing to install). |
| `gui/test_gui.py` | 19 tests of the runner's logic: `pytest gui -q`. They are kept out of the main `pytest -q`, which still runs exactly the project's tests. |
| `Run_Tests.bat` | The Windows launcher (in the project folder). |
