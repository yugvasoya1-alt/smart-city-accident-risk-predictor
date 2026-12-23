@echo off
cd /d "%~dp0"
echo Starting Smart City Accident Risk Predictor dashboard...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-ScheduledTask -TaskName 'SmartCityAccidentDashboard'"
timeout /t 6 /nobreak >nul
start "" "http://127.0.0.1:8501"
echo.
echo Dashboard: http://localhost:8501
echo The server keeps running in the background even after you close this window.
pause
