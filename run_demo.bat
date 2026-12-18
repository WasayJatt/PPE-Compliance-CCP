@echo off
cd /d "%~dp0"
set YOLO_AUTOINSTALL=false
echo Starting PPE Compliance dashboard on http://localhost:8501 ...
".venv\Scripts\python.exe" -m streamlit run app\dashboard.py --server.port 8501 --server.headless false --browser.gatherUsageStats false
pause
