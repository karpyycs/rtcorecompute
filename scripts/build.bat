@echo off
setlocal
cd /d %~dp0..
rem CUDA toolkit is auto-detected in CMakeLists.txt (override: -DCUDAToolkit_ROOT=...)
cmake -S . -B build
if errorlevel 1 exit /b %errorlevel%
cmake --build build --config Release
exit /b %errorlevel%