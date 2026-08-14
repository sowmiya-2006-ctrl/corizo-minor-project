# setup_and_run.ps1
# ==========================================
# One-click setup + launch for PowerShell
# Run: Right-click -> "Run with PowerShell"
# ==========================================

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Signal Pass/Fail Classifier  -  Setup & Launch" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ── Find Python ──────────────────────────────────────────────────────────────
$pythonCmd = $null
foreach ($candidate in @("python", "python3", "py")) {
    try {
        $ver = & $candidate --version 2>&1
        if ($ver -match "Python 3") {
            $pythonCmd = $candidate
            Write-Host "[OK] Found Python: $ver" -ForegroundColor Green
            break
        }
    } catch {}
}

if (-not $pythonCmd) {
    Write-Host "[ERROR] Python 3 not found." -ForegroundColor Red
    Write-Host "  Download from: https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "  Tick 'Add Python to PATH' during install." -ForegroundColor Yellow
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Create / reuse venv ───────────────────────────────────────────────────────
$venvPath = Join-Path $PSScriptRoot "venv"

if (-not (Test-Path "$venvPath\Scripts\Activate.ps1")) {
    Write-Host ""
    Write-Host "[1/3] Creating virtual environment ..." -ForegroundColor Yellow
    & $pythonCmd -m venv $venvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] venv creation failed." -ForegroundColor Red
        Read-Host "Press Enter to exit"; exit 1
    }
    Write-Host "[OK] Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "[OK] Virtual environment already exists." -ForegroundColor Green
}

# ── Activate venv ─────────────────────────────────────────────────────────────
& "$venvPath\Scripts\Activate.ps1"

# ── Install / upgrade deps ────────────────────────────────────────────────────
Write-Host ""
Write-Host "[2/3] Installing / verifying dependencies ..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet
python -m pip install -r "$PSScriptRoot\requirements.txt" --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] pip install failed." -ForegroundColor Red
    Read-Host "Press Enter to exit"; exit 1
}
Write-Host "[OK] All dependencies installed." -ForegroundColor Green

# ── Check dataset ─────────────────────────────────────────────────────────────
Write-Host ""
$csvPath = Join-Path $PSScriptRoot "signal-data.csv"
$csvAlt  = Join-Path $PSScriptRoot "data\signal-data.csv"
if ((Test-Path $csvPath) -or (Test-Path $csvAlt)) {
    Write-Host "[OK] signal-data.csv found." -ForegroundColor Green
} else {
    Write-Host "[WARNING] signal-data.csv NOT found in project root." -ForegroundColor Yellow
    Write-Host "  Place it at: $csvPath" -ForegroundColor Yellow
    Write-Host "  You can also upload it via the dashboard sidebar." -ForegroundColor Yellow
}

# ── Launch app ────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[3/3] Launching dashboard ..." -ForegroundColor Yellow
Write-Host "  Browser URL : http://localhost:8501" -ForegroundColor Cyan
Write-Host "  Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""

python -m streamlit run "$PSScriptRoot\app.py" --server.port 8501 --server.headless false
