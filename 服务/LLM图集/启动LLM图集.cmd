@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
python -u server.py --port 8769
if errorlevel 1 pause
endlocal
