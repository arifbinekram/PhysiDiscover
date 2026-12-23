@echo off
rem PhysiDiscover: opens the test window (gui\app.py). Double-click this file in File Explorer.
rem It uses the project's virtual environment (.venv) when it exists, else the "python" on PATH.
rem The black console window stays open behind the test window; closing it closes the test window too.

cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%PY%"=="python" echo No .venv folder here, so the python on PATH is used. See HOW_TO_RUN.md to create .venv.

"%PY%" -m gui.app %*
if errorlevel 1 (
    echo.
    echo The test window could not start. Read the message above, or see gui\README.md.
    pause
)
