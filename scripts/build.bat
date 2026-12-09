@echo off
setlocal
cd /d %~dp0
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DCUDAToolkit_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5"
if errorlevel 1 exit /b %errorlevel%
cmake --build build --config Release
exit /b %errorlevel%