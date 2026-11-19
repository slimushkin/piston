@echo off
rem Usage: snap.cmd out.bmp [scale] [WxH]  - renders the debug build into a BMP.
setlocal
set PISTON_SNAPSHOT=%~f1
set PISTON_SNAPSHOT_DEMO=1
set SLINT_SCALE_FACTOR=%~2
if "%SLINT_SCALE_FACTOR%"=="" set SLINT_SCALE_FACTOR=2
if not "%~3"=="" set PISTON_SNAPSHOT_SIZE=%~3
"%~dp0..\target\debug\msst-gui.exe"
