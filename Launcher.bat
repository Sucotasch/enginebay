@echo off
REM EngineBay GUI launcher: prefer the project's .venv, fall back to pythonw on PATH.
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" /b ".venv\Scripts\pythonw.exe" launcher.py
) else (
    start /b pythonw launcher.py
)
