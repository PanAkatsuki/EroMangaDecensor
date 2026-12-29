@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "src\EroMangaDecensor.py" %*
) else (
    python "src\EroMangaDecensor.py" %*
)
if errorlevel 1 (
    echo Please check your Python installation and requirements.txt.
    pause
    exit /b 1
)
endlocal
