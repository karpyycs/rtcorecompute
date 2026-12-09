@echo off
setlocal
cd /d %~dp0..
set NSYS=C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe
"%NSYS%" profile --trace=cuda --stats=true --force-overwrite=true --output=results\nsys_launch build\Release\rtcc_bench.exe launch
echo --- summary ---
"%NSYS%" stats --report cuda_api_sum --report cuda_gpu_kern_sum results\nsys_launch.nsys-rep
echo Delete results\nsys_launch.nsys-rep and results\nsys_launch.sqlite after use if space matters.
exit /b %errorlevel%