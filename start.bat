@echo off
title TeamX - AutoML Workspace
cd /d "%~dp0"
set "PORT=5001"
set "VPY=.venv\Scripts\python.exe"
set "CHECK=import numpy, pandas, sklearn, xgboost, optuna, matplotlib, joblib, reportlab, flask, groq, langgraph, pydantic, yaml, requests, psutil"

rem --- Already running? Just open the interface.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >nul 2>&1
if not errorlevel 1 goto already_running

rem --- A .venv copied from another computer does not work: rebuild it.
if not exist ".venv" goto find_python
"%VPY%" -c "import sys" >nul 2>&1
if not errorlevel 1 goto check_packages
echo The existing .venv does not work on this computer. Rebuilding it...
rmdir /s /q ".venv"
if exist ".venv" goto venv_locked

:find_python
set "PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if defined PY goto make_venv
python -c "import sys; sys.exit(0 if sys.version_info >= (3,12) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY goto no_python

:make_venv
echo [1/3] Creating the virtual environment...
%PY% -m venv .venv
if errorlevel 1 goto venv_failed

:check_packages
"%VPY%" -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto run
echo [2/3] Installing requirements. The first time can take several minutes...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto install_failed

:run
echo [3/3] Starting the server. The interface will open in your browser.
echo Keep this window open. Press Ctrl+C to stop.
"%VPY%" run_server.py
pause
exit /b

:already_running
echo The server is already running. Opening the interface...
start "" "http://127.0.0.1:%PORT%"
exit /b 0

:no_python
echo ERROR: Python 3.12 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
echo Then run this file again.
pause
exit /b 1

:venv_locked
echo ERROR: Could not remove the old .venv folder. Close programs using it, delete it, and try again.
pause
exit /b 1

:venv_failed
echo ERROR: Could not create the virtual environment.
pause
exit /b 1

:install_failed
echo ERROR: Installation failed. Check your internet connection and the messages above, then run this file again.
pause
exit /b 1
