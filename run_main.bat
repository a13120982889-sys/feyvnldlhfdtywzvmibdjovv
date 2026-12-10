@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "VIRTUAL_ENV=%CD%\.venv"
if not exist "%VIRTUAL_ENV%\Scripts\python.exe" (
    echo Project Python is missing: .venv\Scripts\python.exe
    pause
    popd
    exit /b 1
)
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
"%VIRTUAL_ENV%\Scripts\python.exe" -u ceshi_latest.py
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
