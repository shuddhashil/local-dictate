@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo Local Dictate - Windows setup
echo ============================================================
echo.
echo This creates an isolated environment inside this folder.
echo It will download about 3.5 GB of public model files.
echo Allow at least 10 GB of free disk space.
echo.

where py >nul 2>&1
if errorlevel 1 (
    echo Python was not found.
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/
    echo IMPORTANT: enable "Add Python to PATH" during installation.
    pause
    exit /b 1
)

py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 was not found.
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/
    pause
    exit /b 1
)

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo A working NVIDIA graphics driver was not detected.
    echo Install or update the NVIDIA driver, then run this setup again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the private Python environment...
    py -3.11 -m venv .venv
    if errorlevel 1 goto :failed
)

echo Updating the installer...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo Installing Local Dictate...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Downloading and checking the speech and punctuation models...
".venv\Scripts\python.exe" preload_models.py
if errorlevel 1 goto :failed

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0create_shortcut.ps1"
if errorlevel 1 goto :failed

echo.
echo ============================================================
echo Setup finished.
echo Double-click "Local Dictate" on your Desktop.
echo ============================================================
pause
exit /b 0

:failed
echo.
echo Setup did not finish. Nothing outside this folder was replaced.
echo Copy the error shown above when asking for help.
pause
exit /b 1
