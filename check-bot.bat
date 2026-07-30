@echo off
REM One-click bot status check from your PC.
REM 1) Replace VPS_USER and VPS_IP below with your VPS login.
REM 2) Double-click this file to see progress toward 3000 markets.
REM While the bot still runs on THIS PC, it shows local status instead.

set VPS_USER=qpx
set VPS_IP=YOUR.VPS.IP.HERE

if "%VPS_IP%"=="YOUR.VPS.IP.HERE" (
    echo [local mode - set VPS_IP inside this file once your VPS is ready]
    cd /d "%~dp0"
    python status.py
) else (
    ssh %VPS_USER%@%VPS_IP% "cd /opt/quant && .venv/bin/python status.py"
)
pause
