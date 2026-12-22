<#
.SYNOPSIS
    Starts MyAssistent. Your browser opens at http://localhost:8501
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\run.ps1
#>
Set-Location -Path $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "The virtual environment is missing. Run setup.ps1 first:" -ForegroundColor Red
    Write-Host "    powershell -ExecutionPolicy Bypass -File .\setup.ps1"
    exit 1
}
& $venvPython -m streamlit run app.py
