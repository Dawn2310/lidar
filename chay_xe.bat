@echo off
rem Chay xe JetRacer: chep code len Jetson, khoi dong, tu mo bang dieu khien.
rem Cach dung: nhap dup file nay, hoac: chay_xe.bat 10.3.94.32
set "JETSON=%~1"
if "%JETSON%"=="" set "JETSON=10.3.94.32"
cd /d "%~dp0"
echo Xe: %JETSON%   Bang dieu khien se tu mo: http://%JETSON%:8090/
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep 8; for($i=0;$i -lt 180;$i++){try{Invoke-WebRequest ('http://%JETSON%:8090/api/state') -UseBasicParsing -TimeoutSec 2 | Out-Null; Start-Process ('http://%JETSON%:8090/'); break}catch{Start-Sleep 1}}"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0laptop\deploy.ps1" -Jetson %JETSON%
echo.
echo Da dung xe. Nhan phim bat ky de dong cua so.
pause >nul
