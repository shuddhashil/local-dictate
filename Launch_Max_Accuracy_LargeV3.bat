@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo Local Dictate is not installed yet.
    echo Run Setup_Local_Dictate.bat first.
    pause
    exit /b 1
)

set "NVIDIA_DLL_ROOT=%~dp0.venv\Lib\site-packages\nvidia"
set "PATH=%NVIDIA_DLL_ROOT%\cublas\bin;%NVIDIA_DLL_ROOT%\cudnn\bin;%NVIDIA_DLL_ROOT%\cuda_runtime\bin;%PATH%"

start "" ".venv\Scripts\pythonw.exe" "dictate_largev3_final.py"
endlocal
exit /b 0
