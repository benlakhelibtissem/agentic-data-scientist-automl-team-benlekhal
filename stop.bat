@echo off
echo Stopping the server on port 5001...
powershell -NoProfile -Command "$ids = Get-NetTCPConnection -LocalPort 5001 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique; if (-not $ids) { 'No server is running on port 5001.'; exit }; try { $ids | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction Stop }; 'Server stopped.' } catch { 'Could not stop the server: ' + $_.Exception.Message }"
timeout /t 3 >nul
