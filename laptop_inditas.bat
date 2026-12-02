@echo off
REM Alkatresz-felismero inditasa egy masik gepen (pl. laptop).
REM Elofeltetel: Python 3.11+ telepitve ("Add python.exe to PATH" bepipalva).
cd /d "%~dp0"
if not exist .venv_laptop (
    echo Elso inditas: kornyezet letrehozasa es csomagok telepitese, ez par percig tart...
    python -m venv .venv_laptop
    .venv_laptop\Scripts\python.exe -m pip install --upgrade pip
    .venv_laptop\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv_laptop\Scripts\python.exe -m pip install numpy pandas pillow scikit-learn matplotlib tabulate huggingface_hub gradio
)
echo A demo indul: http://127.0.0.1:7860  (bezaras: Ctrl+C vagy az ablak bezarasa)
start "" http://127.0.0.1:7860
.venv_laptop\Scripts\python.exe -m app.app --run results/runs/effnet_finetune
pause
