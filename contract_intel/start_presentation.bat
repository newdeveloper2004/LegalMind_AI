@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo The module virtual environment is missing. Run the setup steps in RUNBOOK.md first.
  exit /b 1
)

if not exist "data" mkdir "data"
set "CONTRACT_INTEL_DB_PATH=%CD%\data\presentation.sqlite3"

echo Starting the local presentation dashboard at http://127.0.0.1:8767/
".venv\Scripts\python.exe" -m uvicorn api.main:app --host 127.0.0.1 --port 8767
