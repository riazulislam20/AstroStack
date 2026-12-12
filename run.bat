@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo AstroStack environment is missing. See README.md for setup.
  pause
  exit /b 1
)
start "AstroStack" ".venv\Scripts\pythonw.exe" "%~dp0main.py"
