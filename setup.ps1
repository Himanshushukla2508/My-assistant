<#
.SYNOPSIS
    One-time setup for MyAssistent on Windows.

.DESCRIPTION
    1. Finds Python 3.10-3.13 (prefers 3.12).
    2. Creates a virtual environment in .venv.
    3. Installs the small CPU-only build of PyTorch, then requirements.txt.
    4. Creates .env from .env.example and the data/logs folders.
    It does NOT install Ollama or download any AI model (see README.md).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Dev
    (also installs pytest, to run the tests)

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Python "C:\Python312\python.exe"
#>
param(
    [string]$Python = "",
    [switch]$Dev
)

$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot

function Get-PythonVersion {
    param([string]$Exe, [string[]]$PreArgs)
    try {
        $output = & $Exe @PreArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return ("$output").Trim()
    } catch {
        return $null
    }
}

function Stop-WithError {
    param([string]$Message)
    Write-Host ""
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

Write-Host "== MyAssistent setup ==" -ForegroundColor Cyan

# --- 1. Find Python ---------------------------------------------------------
$supported = @("3.10", "3.11", "3.12", "3.13")
$pyExe = $null
$pyArgs = @()

if ($Python) {
    $version = Get-PythonVersion -Exe $Python -PreArgs @()
    if (-not $version) { Stop-WithError "Could not run '$Python'." }
    $pyExe = $Python
} else {
    $candidates = @("py -3.12", "py -3.11", "py -3.13", "py -3.10", "python", "python3")
    foreach ($candidate in $candidates) {
        $parts = $candidate -split " "
        $rest = @()
        if ($parts.Count -gt 1) { $rest = $parts[1..($parts.Count - 1)] }
        $version = Get-PythonVersion -Exe $parts[0] -PreArgs $rest
        if ($version -and ($supported -contains $version)) {
            $pyExe = $parts[0]
            $pyArgs = $rest
            break
        }
    }
}
if (-not $pyExe) {
    Stop-WithError "Python 3.10-3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this script again."
}
Write-Host "Using Python $version ($pyExe $($pyArgs -join ' '))"
if (-not ($supported -contains $version)) {
    Write-Host "Warning: Python $version is not tested. 3.12 is recommended." -ForegroundColor Yellow
}

# --- 2. Virtual environment -------------------------------------------------
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating the virtual environment in .venv ..."
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) { Stop-WithError "Could not create the virtual environment." }
} else {
    Write-Host "Virtual environment already exists (.venv)."
}

# --- 3. Packages ------------------------------------------------------------
Write-Host "Upgrading pip ..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Stop-WithError "pip could not be upgraded. Check your internet connection." }

Write-Host "Installing PyTorch (CPU-only build: smaller download, keeps the GPU free for Ollama) ..."
& $venvPython -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { Stop-WithError "PyTorch could not be installed." }

$requirements = "requirements.txt"
if ($Dev) { $requirements = "requirements-dev.txt" }
Write-Host "Installing packages from $requirements ..."
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { Stop-WithError "Some packages could not be installed. See the messages above." }

# --- 4. Settings and folders ------------------------------------------------
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (edit it to change settings)."
}
New-Item -ItemType Directory -Force -Path "data", "logs" | Out-Null

Write-Host ""
Write-Host "Setup finished." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Install Ollama from https://ollama.com/download (if you have not yet)"
Write-Host "  2. Download the chat model:   ollama pull qwen3:4b"
Write-Host "  3. Check everything:          .\.venv\Scripts\python.exe scripts\check_setup.py"
Write-Host "  4. Start the app:             powershell -ExecutionPolicy Bypass -File .\run.ps1"
