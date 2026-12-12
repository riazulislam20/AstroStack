@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" py -m venv .venv
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --onedir --name AstroStack --distpath build-star-layers\dist --workpath build-star-layers\work --collect-all rawpy --collect-all astroalign --collect-all sep --hidden-import tifffile main.py
if errorlevel 1 exit /b 1
robocopy "build-star-layers\dist\AstroStack" "dist-star-layers\AstroStack" /E
if errorlevel 8 exit /b 1
echo.
echo Build complete: %~dp0dist-star-layers\AstroStack\AstroStack.exe
pause
