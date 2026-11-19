@echo off
rem Renders the debug build at the sizes used for design review.
call "%~dp0snap.cmd" "%~dp0..\shots\x1.bmp" 1 693x833
call "%~dp0snap.cmd" "%~dp0..\shots\compact.bmp" 1 480x760
call "%~dp0snap.cmd" "%~dp0..\shots\max.bmp" 1 1920x1009
call "%~dp0snap.cmd" "%~dp0..\shots\short.bmp" 1 693x600
