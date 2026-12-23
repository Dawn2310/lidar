@echo off
rem Xem camera va lidar, hieu chinh ong kinh:  xem_xe.bat IP
set "JETSON=%~1"
if "%JETSON%"=="" set /p "JETSON=Nhap IP cua xe: "
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0laptop\run.ps1" -Jetson %JETSON% -Mode camera
echo.
echo Xong. Nhan phim bat ky de dong cua so.
pause >nul
