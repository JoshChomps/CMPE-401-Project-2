# Resume / reproduce the full Task 2 pipeline. Every finished (config, seed) run is
# cached under results/*/runs/, so re-running skips completed work and continues.
#
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/run_pipeline.ps1 -Only jena
param([ValidateSet("all", "forda", "jena")][string]$Only = "all")

# "Continue": TensorFlow/Keras log to stderr, which Windows PowerShell 5.1 would turn
# into terminating errors under "Stop" when redirected. Failures are caught via exit code.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:KERAS_BACKEND = "torch"
$env:PYTHONUNBUFFERED = "1"
$py = ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\search\logs, results\forecast_search\logs | Out-Null

function Invoke-Step([string]$Name, [string[]]$PyArgs, [string]$Log) {
    Write-Host "[pipeline] $Name"
    # cmd-level redirection keeps the log as the UTF-8 bytes Python writes
    # (PowerShell 5.1's *>> would re-encode it as UTF-16).
    cmd /c "`"$py`" $($PyArgs -join ' ') >> `"$Log`" 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "$Name failed (exit $LASTEXITCODE); see $Log" }
}

if ($Only -in "all", "forda") {
    $log = "results\search\logs\pipeline.log"
    Invoke-Step "FordA greedy search (rounds 1-3)" @("-m", "src.classification.search") "results\search\logs\search.log"
    Invoke-Step "FordA legitimacy controls" @("-m", "src.classification.controls", "--page", "--model") $log
    Invoke-Step "FordA 5-seed final test evaluation" @("-m", "src.classification.final") $log
    Invoke-Step "FordA figures + search log" @("-m", "src.classification.report") $log
}
if ($Only -in "all", "jena") {
    $log = "results\forecast_search\logs\pipeline.log"
    Invoke-Step "Jena greedy search" @("-m", "src.forecasting.search") "results\forecast_search\logs\search.log"
    Invoke-Step "Jena final evaluation + figures" @("-m", "src.forecasting.report", "--final") $log
}
Write-Host "[pipeline] done"
