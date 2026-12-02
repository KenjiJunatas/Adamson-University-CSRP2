@echo off
REM Measures how fast the prototype scores and explains one patient.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run run_app.bat once first to set up the environment.
  pause
  exit /b 1
)
echo Running the latency benchmark on 1,022 test patients...
.venv\Scripts\python scripts\benchmark_latency.py > docs\latency_benchmark.txt
type docs\latency_benchmark.txt
echo.
echo Saved to docs\latency_benchmark.txt
pause
