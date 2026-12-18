$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:UV_CACHE_DIR = Join-Path $root ".uv\cache"
$env:PYINSTALLER_CONFIG_DIR = Join-Path $root ".uv\pyinstaller"

uv sync --group ui
if ($LASTEXITCODE -ne 0) { throw "uv sync failed with exit code $LASTEXITCODE" }

$assets = Join-Path $root "src\silver_autopilot\assets"
$srcPath = Join-Path $root "src"
$icon = Join-Path $root "src\silver_autopilot\assets\app.ico"
$entry = Join-Path $root "tools\silver_tactics_entry.py"

uv run --group ui pyinstaller `
    --noconfirm --clean --onedir --windowed `
    --uac-admin `
    --name "SilverTactics" `
    --icon "$icon" `
    --specpath "$root\build" `
    --distpath "$root\dist" `
    --workpath "$root\build" `
    --paths "$srcPath" `
    --add-data "$assets;silver_autopilot\assets" `
    --collect-all rapidocr_onnxruntime `
    --collect-binaries onnxruntime `
    --hidden-import onnxruntime.capi._pybind_state `
    --hidden-import pyclipper `
    --hidden-import shapely `
    --hidden-import yaml `
    "$entry"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

Write-Host "Local unsigned build ready: $(Join-Path $root 'dist\SilverTactics')"
