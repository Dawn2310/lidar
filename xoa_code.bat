@echo off
rem Dung va xoa sach code cua du an khoi xe:  xoa_code.bat IP
set "JETSON=%~1"
if "%JETSON%"=="" set /p "JETSON=Nhap IP cua xe: "
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0laptop\run.ps1" -Jetson %JETSON% -Mode xoa
echo.
echo Xong. Nhan phim bat ky de dong cua so.
pause >nul
