@echo off
setlocal
cd /d "%~dp0"
start "" /b python -c "import time,webbrowser; time.sleep(1); webbrowser.open('http://127.0.0.1:8765/')"
python -u "%~dp0server.py" --port 8765
endlocal
