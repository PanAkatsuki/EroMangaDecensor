@echo off
setlocal
if not defined LOCALAPPDATA exit /b 1
set "MANGADECENSOR_PREFS_DIR=%LOCALAPPDATA%\EroMangaDecensor\AutoSelect-v2.0"
if exist "%~dp0EroMangaDecensor-v2.0.exe" goto windows
if exist "%~dp0src\EroMangaDecensor.py" goto source
echo Please extract the complete Windows or source archive first.
exit /b 1
:source
"%~dp0Start.cmd" %*
:windows
"%~dp0EroMangaDecensor-v2.0.exe" %*
exit /b %errorlevel%
