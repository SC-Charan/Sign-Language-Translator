@echo off
title Vision Pro - Sign Language Translator
cd /d "%~dp0"
echo ============================================================
echo   Starting Vision Pro - Sign Language Translator
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
    echo Using Virtual Environment Python...
    ".venv\Scripts\python.exe" app.py
) else (
    echo Using System Python...
    py app.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Application exited with code %ERRORLEVEL%.
    pause
)
