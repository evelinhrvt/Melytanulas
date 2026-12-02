@echo off
chcp 65001 >nul
REM Alkatresz-felismero inditasa nyilvanos linkkel (Gradio share, max. 72 ora).
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo [HIBA] Nincs Python ezen a gepen.
    echo Telepitsd: https://www.python.org/downloads/  ^(3.12^), es pipald be: "Add python.exe to PATH".
    echo Utana inditsd ujra ezt a fajlt.
    pause
    exit /b 1
)

if not exist .venv_laptop\Scripts\python.exe (
    echo Elso inditas: kornyezet letrehozasa es csomagok telepitese, ez 5-10 percig tart...
    python -m venv .venv_laptop
    .venv_laptop\Scripts\python.exe -m pip install --upgrade pip
    .venv_laptop\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv_laptop\Scripts\python.exe -m pip install numpy pandas pillow scikit-learn matplotlib tabulate huggingface_hub gradio
)

echo.
echo ================================================================
echo  A demo indul. Par masodperc mulva megjelenik egy sor:
echo     * Running on public URL: https://xxxx.gradio.live
echo  EZT a linket nyisd meg barmelyik gepen vagy telefonon.
echo  Amig ez az ablak nyitva van, a link mukodik (max. 72 oraig).
echo ================================================================
echo.
.venv_laptop\Scripts\python.exe -m app.app --run results/runs/effnet_finetune --share
pause
