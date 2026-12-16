@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Stage 7.1 - GPU retry
set "shell=pwsh.exe"
where pwsh.exe >nul 2>&1 || set "shell=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if /i "%~1"=="--check" goto check
if not "%~1"=="" exit /b 2
echo Stage 7.1 - Resume missing measurements. Keep this window open.
"%shell%" -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "scripts\stage71_recover.ps1"
set "rc=%errorlevel%"
if "%rc%"=="0" (echo Stage 7.1 queue and checks completed.) else (echo Stopped. See artifacts\aptos_lp\stage7_1\run01\recovery.log and *.err)
pause
exit /b %rc%
:check
"%shell%" -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "scripts\stage71_recover.ps1" -CheckOnly
exit /b %errorlevel%
