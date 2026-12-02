@echo off
setlocal
cd /d "%~dp0"
title Early Sepsis Prediction - Project Runner

set "PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"

:menu
cls
echo ==========================================
echo       EARLY SEPSIS PREDICTION PROJECT
echo ==========================================
echo 1. Train or retrain the model
echo 2. Predict for one patient file
echo 3. Exit
echo.
choice /c 123 /n /m "Choose 1, 2, or 3: "
if errorlevel 3 goto :eof
if errorlevel 2 goto predict
if errorlevel 1 goto train

:train
if not exist "%~dp0archive" (
    echo Dataset folder not found: archive
    echo Place the PhysioNet patient .psv files under the archive folder.
    pause
    goto menu
)
if not exist "%~dp0Start-Training.ps1" (
    echo Start-Training.ps1 was not found in the project folder.
    pause
    goto menu
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Training.ps1"
if errorlevel 1 (
    echo Could not start training. Check that PowerShell and Python are installed.
) else (
    echo.
    echo Training was started in the background.
    echo Check the logs folder for its status and log file.
)
pause
goto menu

:predict
if not exist "%~dp0artifacts\sepsis_model.joblib" (
    echo Trained model not found at artifacts\sepsis_model.joblib
    echo Choose option 1 to train the model first.
    pause
    goto menu
)
if not exist "%~dp0.venv\Scripts\python.exe" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python was not found. Install Python or create the project's .venv first.
        pause
        goto menu
    )
)
echo.
set "PATIENT_FILE="
set /p "PATIENT_FILE=Enter one patient .psv file path (full or relative to this folder): "
if not defined PATIENT_FILE goto menu
if not exist "%PATIENT_FILE%" (
    echo File not found: %PATIENT_FILE%
    pause
    goto predict
)
if exist "%PATIENT_FILE%\NUL" (
    echo Please enter the path to one .psv file, not a folder.
    pause
    goto predict
)
"%PYTHON%" src\predict.py --model artifacts\sepsis_model.joblib --input "%PATIENT_FILE%"
if errorlevel 1 (
    echo Prediction failed. Check the input file and installed Python packages.
    pause
    goto menu
)
for %%F in ("%PATIENT_FILE%") do set "BASENAME=%%~nF"
set "RESULT=%~dp0predictions\%BASENAME%_predictions.csv"
if exist "%RESULT%" (
    echo.
    echo Prediction saved to:
    echo %RESULT%
    start "" "%RESULT%"
) else (
    echo Prediction output was not found where expected: %RESULT%
)
pause
goto menu
