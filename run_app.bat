@echo off
rem Starts the Audio2Sheet web app. The Python environment lives outside OneDrive
rem (C:\Users\<you>\.venvs\audio2sheet) so its ~3 GB don't use cloud storage.
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\audio2sheet\Scripts\python.exe"
if not exist "%PY%" (
  echo Python environment not found at %PY%
  echo See README.md, section Install.
  pause
  exit /b 1
)
"%PY%" -m streamlit run app.py
