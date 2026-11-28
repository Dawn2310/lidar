@echo off
rem Open the main dashboard, or launch the car if it is offline.
rem Optional: chay_xe.bat 10.3.94.32
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0laptop\deploy.ps1" -OpenDashboard %*
if errorlevel 1 pause
