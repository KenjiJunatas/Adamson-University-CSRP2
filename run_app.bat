@echo off
REM One-click start for Windows. Needs Python 3.11 or newer (python.org).
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo First run: setting up, this takes a few minutes...
  python -m venv .venv || (echo Python not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
)
.venv\Scripts\python -m pytest -q || (echo Tests failed - see above. & pause & exit /b 1)
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
.venv\Scripts\python -m streamlit run app\streamlit_app.py --server.headless true
pause
