@echo off
rem Builds Piston with the MSVC 2022 toolset (Skia fails to link with MSVC 2019).
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
cargo +1.99.1 build --locked %*
