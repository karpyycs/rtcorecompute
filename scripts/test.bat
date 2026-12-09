@echo off
setlocal
cd /d %~dp0..
build\Release\rtcc_test.exe
exit /b %errorlevel%