@echo off
setlocal
 title TeamX - CSV Experiment Suite
color 0B

cd /d "%~dp0"
rem Use the project's own Python if start.bat created it
if exist ".venv\Scripts\python.exe" set "PATH=%~dp0.venv\Scripts;%PATH%"

rem ===== CSV test folder: change only this line =====
set "DATASETS=data\csv test"

 echo ==========================================
 echo    TEAMX CSV EXPERIMENT RUNNER
 echo ==========================================
 echo.

if not exist "scripts\run_csv_suite.py" (
    echo ERROR: scripts\run_csv_suite.py not found.
    pause
    exit /b 1
)

if not exist "%DATASETS%" (
    echo ERROR: CSV test folder not found.
    echo Expected: %DATASETS%
    pause
    exit /b 1
)

echo Checking Python...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    pause
    exit /b 1
)

echo.
echo Checking datasets...
python scripts\run_csv_suite.py --datasets-dir "%DATASETS%" --list-only
if errorlevel 1 (
    echo ERROR: Dataset verification failed.
    pause
    exit /b 1
)

echo.
echo Y = run with Docker. Start the server with start_docker.bat first.
echo N = run without Docker. Start the server with start.bat first.
echo Keep the server window open while the experiments run.
echo.
:ask
set "USE_DOCKER="
set /p "USE_DOCKER=Run with Docker? (Y/N): "
if /I "%USE_DOCKER%"=="Y" goto with_docker
if /I "%USE_DOCKER%"=="N" goto without_docker
echo Please type Y or N.
goto ask

:with_docker
echo.
echo Checking Docker Desktop and sandbox image...
docker info >nul 2>&1
if errorlevel 1 (
    echo ERROR: Docker is not running. Start Docker Desktop first.
    pause
    exit /b 1
)
docker image inspect ds-sandbox >nul 2>&1
if errorlevel 1 (
    echo ERROR: ds-sandbox image was not found.
    echo Run start_docker.bat from the TeamX project folder to build it.
    pause
    exit /b 1
)
echo.
echo Starting all CSV experiments with Docker...
python scripts\run_csv_suite.py --datasets-dir "%DATASETS%" --base-url "http://127.0.0.1:5001" --require-docker --docker-image ds-sandbox
set EXITCODE=%ERRORLEVEL%
goto finished

:without_docker
echo.
echo WARNING: without Docker, generated code runs directly on this computer.
echo Starting all CSV experiments without Docker...
python scripts\run_csv_suite.py --datasets-dir "%DATASETS%" --base-url "http://127.0.0.1:5001"
set EXITCODE=%ERRORLEVEL%

:finished
echo.
echo ==========================================
echo Experiment suite finished. Exit code: %EXITCODE%.
echo Check results\csv_suite
 echo ==========================================
pause
exit /b %EXITCODE%
