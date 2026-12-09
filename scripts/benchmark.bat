@echo off
setlocal
cd /d %~dp0..
if "%~1"=="" (build\Release\rtcc_bench.exe all) else (build\Release\rtcc_bench.exe %~1)
exit /b %errorlevel%