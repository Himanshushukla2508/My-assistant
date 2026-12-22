<#
.SYNOPSIS
    Rebuilds docs\PROJECT_GUIDE.docx and docs\PROJECT_GUIDE.pdf from docs\PROJECT_GUIDE.md.

.DESCRIPTION
    Finds a Python and runs docs\build_docs.py, which needs no extra packages.
    The PDF is printed by Microsoft Edge (part of Windows) running without a window.
    Use -NoPdf to make only the Word file.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\docs\build_docs.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\docs\build_docs.ps1 -NoPdf
#>
param([switch]$NoPdf)

$ErrorActionPreference = "Stop"
$docsDir = $PSScriptRoot
$projectDir = Split-Path -Parent $docsDir

# Use the project's virtual environment if it exists, otherwise any installed Python 3.
$python = $null
$pyArgs = @()
$venvPython = Join-Path $projectDir ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $python = $venvPython
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $python = "py"; $pyArgs = @("-3")
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} else {
    Write-Host "Python was not found. Install Python 3.10 or newer." -ForegroundColor Red
    exit 1
}

$scriptArgs = @(Join-Path $docsDir "build_docs.py")
if ($NoPdf) { $scriptArgs += "--no-pdf" }

& $python @pyArgs @scriptArgs
exit $LASTEXITCODE
