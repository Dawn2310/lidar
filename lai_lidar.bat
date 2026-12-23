@echo off
rem Lai bang lidar:  lai_lidar.bat IP        Chi ve ban do, khong lai:  lai_lidar.bat IP xem
set "JETSON=%~1"
if "%JETSON%"=="" set /p "JETSON=Nhap IP cua xe: "
set "MODE=lai"
if /i "%~2"=="xem" set "MODE=xem"
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0laptop\run.ps1" -Jetson %JETSON% -Mode %MODE%
echo.
echo Xong. Nhan phim bat ky de dong cua so.
pause >nul
