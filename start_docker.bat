@echo off
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 (echo Start Docker Desktop first. & pause & exit /b 1)
docker build -t ds-sandbox -f docker\sandbox.Dockerfile docker
if errorlevel 1 (echo Image build failed. & pause & exit /b 1)
set AQ_DOCKER=1
call start.bat
