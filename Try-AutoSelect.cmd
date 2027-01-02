@echo off
setlocal
if not defined LOCALAPPDATA exit /b 1
set "MANGADECENSOR_PREFS_DIR=%LOCALAPPDATA%\EroMangaDecensor\AutoSelect-v3.1"
if exist "%~dp0EroMangaDecensor-v3.1.exe" goto windows
if exist "%~dp0src\EroMangaDecensor.py" goto source
echo Please extract the complete Windows or source archive first.
exit /b 1
:source
"%~dp0Start.cmd" %*
:windows
"%~dp0EroMangaDecensor-v3.1.exe" %*
exit /b %errorlevel%
